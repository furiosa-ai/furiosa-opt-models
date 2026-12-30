//! Request-level conditioning with separate projection, refiner-layer and final-norm launches.
//! Runtime prompt padding and distribution supply chip-local text rows for denoising.

use super::packing::{DEFAULT_MAX_TEXT, Modality, PARTS, Packing};
use super::{TextRows, occupied, request::Text};
use crate::checkpoint::tree::borrow;
use crate::models::forward;
use crate::tensor::alias;
use crate::{Error, Tensor};
use furiosa_opt_kernels::kernels::attention::flash;
use furiosa_opt_kernels::kernels::embedding::gather::RowStorage;
use furiosa_opt_kernels::kernels::shape::packed::Span;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::Denoiser,
    embeddings::{self, Chips, Condition as Encoded, Width},
    transformer,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_kernels::tensor::{live::Rows, scalar::Index};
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
    let metadata = [Offsets::size(), Visible::size(), Index::<Chips>::size()];
    // The projection and every refiner layer write a tensor each, as does the final norm.
    let hidden = vec![Hidden::size(); weights.token_refiner.blocks.len() + 2];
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
    condition.ready().await?;
    let inputs = TextInputs::upload(device, packing.text_tokens(), condition).await?;
    let mut hidden = Hidden::alloc(device)?;
    let model = borrow::<Projection>(&weights.embeddings.condition_proj);
    let mut works = vec![
        launch(
            forward,
            (&mut *device, &model, (&inputs.rows, &inputs.offsets)),
        )
        .output(&mut hidden)
        .submit()
        .accepted()?,
    ];
    for layer in &weights.token_refiner.blocks {
        let model = borrow::<Layer>(layer);
        let mut output = Hidden::alloc(device)?;
        let args = (hidden, &inputs.visible, &inputs.bound);
        works.push(
            launch(forward, (&mut *device, &model, args))
                .output(&mut output)
                .submit()
                .accepted()?,
        );
        hidden = output;
    }
    let model = borrow::<Norm>(&weights.token_refiner.final_norm);
    let mut refined = Hidden::alloc(device)?;
    works.push(
        launch(forward, (&mut *device, &model, &hidden))
            .output(&mut refined)
            .submit()
            .accepted()?,
    );
    for work in works {
        work.await?;
    }
    // Every chip refines the same prompt, so the first replica holds each part's rows.
    let refined = refined.into_buffer();
    let host = refined.slice(0usize, ..)?.to_host(&mut device.pdma).await?;
    let refined = HostTensor::<bf16, m![{ PromptRows }, Width]>::try_from(host)?.into_vec();
    let mut parts = vec![bf16::from_bits(0); PARTS * TextRows::SIZE * Width::SIZE];
    for chip in 0..PARTS {
        let span = packing
            .part(chip)
            .expect("checked four-part packing")
            .span(Modality::Text);
        for row in span.valid_rows() {
            let token = packing
                .token(chip, row)
                .expect("valid text rows have semantic tokens");
            let source = token.modality_row() * Width::SIZE;
            let destination = (chip * TextRows::SIZE + row - span.rows().start) * Width::SIZE;
            parts[destination..destination + Width::SIZE]
                .copy_from_slice(&refined[source..source + Width::SIZE]);
        }
    }
    let parts = HostTensor::<bf16, m![{ Chips }, TextRows, Width]>::from_vec(parts);
    Ok(parts.to_hbm(&mut device.pdma).await?)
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
