//! Request-level conditioning with separate projection, refiner-layer and final-norm launches.
//! Runtime prompt padding and distribution supply chip-local text rows for denoising.

use super::{TextRows, denoiser, occupied, request::Text};
use crate::checkpoint::transfer::borrow;
use crate::models::forward;
use crate::tensor::alias;
use crate::{Error, Tensor};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::Denoiser,
    embeddings::{self, Chips, Condition as Encoded, Width},
    packing::{DEFAULT_MAX_TEXT, Modality, PARTS, Packing},
    transformer,
};
use furiosa_opt_kernels::ops::{
    attention::flash,
    index::{
        gather::{Gather, RowStorage},
        packed::Span,
    },
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_kernels::tensor::{live::Rows, scalar::Value};
use furiosa_opt_std::prelude::*;
use std::io;

type Projection<X = Dram> = embeddings::Text<Encoded, Width, Chips, X>;
type Layer<X = Dram> =
    transformer::RefinerLayer<Width, transformer::Attended, transformer::Expanded, X>;
type Norm<X = Dram> = transformer::Norm<Width, X>;
type RefinerKeys = Rows<3>;
type PromptRows = Symbol<Span<DEFAULT_MAX_TEXT, DEFAULT_MAX_TEXT>>;
type Hidden = HbmTensor<bf16, Chips, m![{ PromptRows }, Width]>;
type EncodedRow = HbmTensor<bf16, Chips, m![Encoded]>;
type Offsets = HbmTensor<i32, Chips, m![{ PromptRows }]>;
type Visible = flash::Visible<RefinerKeys, Chips>;
type KeyCount = flash::KeyCount<RefinerKeys, Chips>;

axes![RefinedRows = 2049];

/// Primes the projection, refiner-layer and final-norm entries on `device`.
pub(super) fn prime(device: &Device) -> Result<(), Error> {
    Loadable::<(
        &mut Device,
        &Projection<&Dram>,
        (&RowStorage<Encoded, bf16, Chips>, &Offsets),
    )>::load(forward, device)?;
    Loadable::<(&mut Device, &Layer<&Dram>, (Hidden, &Visible, &KeyCount))>::load(forward, device)?;
    Loadable::<(&mut Device, &Norm<&Dram>, &Hidden)>::load(forward, device)?;
    Ok(())
}

/// Bytes a chip gives up for the longest prompt, counting the encoder rows it reads.
pub(super) fn workspace_bytes(device: &Device, weights: &Denoiser<Dram>) -> usize {
    let rows = [EncodedRow::size(); DEFAULT_MAX_TEXT + 1];
    let metadata = [Offsets::size(), Visible::size(), Value::<Chips>::size()];
    // The projection and every refiner layer write a tensor each, as does the final norm.
    let hidden = vec![Hidden::size(); weights.refiner.blocks.len() + 2];
    occupied(device, rows.into_iter().chain(metadata).chain(hidden))
}

/// Launches the projection, the refiner layers and the final normalization in order. Reads the
/// first output replica, zeroes non-token rows and distributes text to the four parts.
pub(super) async fn refine(
    weights: &Denoiser<Dram>,
    device: &mut Device,
    packing: Packing,
    condition: &Tensor,
) -> Result<Text, Error> {
    match refine_inner(weights, device, packing, condition).await {
        Ok(text) => Ok(text),
        Err(primary) => Err(super::settle_device_after(device, primary).await),
    }
}

async fn refine_inner(
    weights: &Denoiser<Dram>,
    device: &mut Device,
    packing: Packing,
    condition: &Tensor,
) -> Result<Text, Error> {
    condition.ready().await?;
    let inputs = TextInputs::upload(device, packing.text_tokens(), condition).await?;
    let mut hidden = Hidden::alloc(device)?;
    let model = borrow::<Projection>(&weights.embeddings.text);
    let mut works = Vec::with_capacity(weights.refiner.blocks.len() + 2);
    let result = launch(
        forward,
        (&mut *device, &model, (&inputs.rows, &inputs.offsets)),
    )
    .output(&mut hidden)
    .submit()
    .accepted();
    match result {
        Ok(work) => works.push(work),
        Err(error) => {
            return Err(denoiser::settle_after(works, Error::from(error)).await);
        }
    }
    for layer in &weights.refiner.blocks {
        let model = borrow::<Layer>(layer);
        let mut output = match Hidden::alloc(device) {
            Ok(output) => output,
            Err(error) => return Err(denoiser::settle_after(works, Error::from(error)).await),
        };
        let args = (hidden, &inputs.visible, &inputs.bound);
        let result = launch(forward, (&mut *device, &model, args))
            .output(&mut output)
            .submit()
            .accepted();
        match result {
            Ok(work) => works.push(work),
            Err(error) => {
                return Err(denoiser::settle_after(works, Error::from(error)).await);
            }
        }
        hidden = output;
    }
    let model = borrow::<Norm>(&weights.refiner.final_norm);
    let mut refined = match Hidden::alloc(device) {
        Ok(refined) => refined,
        Err(error) => return Err(denoiser::settle_after(works, Error::from(error)).await),
    };
    let result = launch(forward, (&mut *device, &model, &hidden))
        .output(&mut refined)
        .submit()
        .accepted();
    match result {
        Ok(work) => works.push(work),
        Err(error) => {
            return Err(denoiser::settle_after(works, Error::from(error)).await);
        }
    }
    denoiser::settle(works).await?;
    // Each chip's part is a metadata-selected view of the replicated refinement output.
    let mut source: HbmTensor<bf16, Chips, m![RefinedRows, Width]> =
        super::zeros::<bf16, m![RefinedRows, Width]>(device).await?;
    refined.view().to_hbm_view(
        &mut device.tdma,
        source
            .view_mut()
            .tile::<m![RefinedRows], DEFAULT_MAX_TEXT, m![
                RefinedRows = { DEFAULT_MAX_TEXT } # RefinedRows,
                Width
            ]>(0),
    );
    const ROW_BYTES: usize = Width::SIZE * size_of::<bf16>();
    let zero_row = i32::try_from(DEFAULT_MAX_TEXT * ROW_BYTES)
        .expect("the checked H3 text envelope fits I32 offsets");
    let mut offsets = vec![zero_row; PARTS * TextRows::SIZE];
    for chip in 0..PARTS {
        let span = packing
            .part(chip)
            .expect("checked four-part packing")
            .span(Modality::Text);
        for row in span.valid_rows() {
            let token = packing
                .token(chip, row)
                .expect("valid text rows have semantic tokens");
            let source = i32::try_from(token.modality_row() * ROW_BYTES)
                .expect("the checked H3 text envelope fits I32 offsets");
            let destination = chip * TextRows::SIZE + row - span.rows().start;
            offsets[destination] = source;
        }
    }
    let offsets = HostTensor::<i32, m![{ Chips }, TextRows]>::from_vec(offsets)
        .to_hbm(&mut device.pdma)
        .await?;
    Ok(Gather.forward(device, (&source, &offsets)))
}

/// Encoder rows of one prompt and the metadata its refinement reads.
struct TextInputs {
    rows: RowStorage<Encoded, bf16, Chips>,
    offsets: Offsets,
    visible: Visible,
    bound: KeyCount,
}

impl TextInputs {
    /// Borrows the `tokens` rows of `condition` in place, followed by a zero row for padding.
    async fn upload(device: &mut Device, tokens: usize, condition: &Tensor) -> Result<Self, Error> {
        const BYTES: usize = Encoded::SIZE * size_of::<bf16>();
        let mut rows = (0..tokens)
            .map(|row| alias(condition.buffer(), row * BYTES..(row + 1) * BYTES))
            .collect::<io::Result<RowStorage<Encoded, bf16, Chips>>>()?;
        let zero = HostTensor::<bf16, m![Encoded]>::zero();
        let zero: EncodedRow = zero.to_hbm(&mut device.pdma).await?;
        rows.extend([zero]);
        const { assert!(DEFAULT_MAX_TEXT * BYTES <= i32::MAX as usize) }
        let offsets = (0..DEFAULT_MAX_TEXT).map(|row| (row.min(tokens) * BYTES) as i32);
        let offsets = HostTensor::<i32, m![{ PromptRows }]>::from_vec(offsets);
        let offsets = offsets.to_hbm(&mut device.pdma).await?;
        let keys = RefinerKeys::SIZE * flash::Span::SIZE;
        let visible = (0..keys).map(|row| bf16::from_f32(if row < tokens { 1. } else { 0. }));
        let visible =
            HostTensor::<bf16, m![{ Symbol<RefinerKeys> }, { Symbol<flash::Span> }]>::from_vec(
                visible,
            );
        let visible = visible.to_hbm(&mut device.pdma).await?;
        // The refiner repeats its initialized text envelope across three spans. A short prompt
        // changes visibility inside that envelope while the key work extent stays full.
        let bound = KeyCount::upload(device, keys).await?;
        Ok(Self {
            rows,
            offsets,
            visible,
            bound,
        })
    }
}
