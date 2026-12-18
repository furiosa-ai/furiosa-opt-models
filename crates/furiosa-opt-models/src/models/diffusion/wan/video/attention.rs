//! One 384-channel spatial head. Each chip attends its own queries to all four spatial bands.

use super::super::Chips;
use super::convolution::{Projection as Point, spatial_point};
use super::geometry::{Geometry, Latent, Tile, pixels, tile_mut};
use super::normalization::{Norm, spatial_norm};
use super::{C384 as Head, Frame, Qkv};
use crate::Op;
use crate::load::{Context, Load, LoadError};
use crate::ops::collective::AllGather;
use crate::ops::linear::{Projection, rows::grouped::Output};
use crate::ops::pointwise::{add::Add, cast::convert};
use crate::tensor::parallel::Parallel;
use crate::tensor::scalar::register;
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend, Load)]
pub(super) struct Attention {
    #[load(with = spatial_norm)]
    norm: Norm<Head>,
    #[load(rename = "to_qkv", with = spatial_point)]
    qkv: Point<Head, Qkv>,
    #[load(rename = "proj", with = spatial_point)]
    output: Point<Head, Head>,
}

/// The spatial self-attention and the mask for the padded edge of each band.
#[derive(DeviceSend)]
pub struct Attend<'a>(pub(super) &'a Attention, pub(super) &'a Mask);

axes![Spans = 16, Keys = 512, Parts = 4, QkvGroups = 3];
type Joined = super::geometry::Joined<Latent>;
type QkvLayout = m![Latent, QkvGroups, Head];
type Statistic = m![1 # 8];

const SCALE: f32 = 0.051_031_04;

type Scores = Frame<Tile, Joined, f32>;
type KeyRows = Frame<Joined, Head>;
type ValueRows = Frame<Head, Joined>;
type Dm<D, E> = DmTensor<D, Chips, m![1 # 2], m![Tile], E>;
type Stats = HbmTensor<f32, Chips, m![Spans, Tile, { Statistic }]>;
pub(super) type Mask = HbmTensor<f32, Chips, m![Parts, Keys]>;

impl Op<&Frame<Latent, Head>> for Attend<'_> {
    type Output = Frame<Latent, Head>;

    fn forward(&self, device: &mut Device, input: &Frame<Latent, Head>) -> Self::Output {
        let Attend(attention, mask) = *self;
        let normalized = attention.norm.forward(device, input);
        let qkv = attention.qkv.forward(device, &normalized);
        // SAFETY: each projected pixel has Q, K and V in contiguous channel groups.
        let qkv = unsafe { qkv.view().reshape::<Chips, QkvLayout>() };
        let query = select(device, &qkv, 0);
        let key = select(device, &qkv, 1);
        let value = select(device, &qkv, 2);
        let key = AllGather::<Parallel<4>>::default().forward(device, &key);
        let value = AllGather::<Parallel<4>>::default().forward(device, &value);
        const {
            assert!(Joined::SIZE == Spans::SIZE * Keys::SIZE);
        }
        // SAFETY: each chip owns one contiguous band in the gathered row order.
        let key: KeyRows = unsafe { key.reshape() };
        // SAFETY: the value gather has the same consecutive bands as the keys.
        let value: KeyRows = unsafe { value.reshape() };
        let transposed = transpose_values(device, &value);

        let mut attended = Frame::<Latent, Head>::new();
        for block in 0..Latent::SIZE / Tile::SIZE {
            let query: Frame<Tile, Head> = pixels(device, &query, block).to_hbm(&mut device.tdma);
            let tile = attend_tile(device, &query, &key, &transposed, mask);
            tile.view()
                .to_hbm_view(&mut device.tdma, tile_mut(&mut attended, block));
        }
        let projected = attention.output.forward(device, &attended);
        Add.forward(device, (&projected, input))
    }
}

/// Transpose each value tile in SRAM. Consecutive rows read 192 BF16 channels
/// and the channel-major result writes 128 consecutive BF16 key positions.
fn transpose_values(device: &mut Device, values: &KeyRows) -> ValueRows {
    type Bands = m![Joined / 128, Head / 192, 1 # 2];
    type Band<E> = DmTensor<bf16, Chips, m![1 # 2], Bands, E>;
    let rows: Band<m![Joined % 128, Head % 192]> = values.to_dm(&mut device.tdma);
    let columns: Band<m![Head % 192, Joined % 128]> = device
        .sub
        .begin(rows.view())
        .fetch::<m![Head % 192 / 16, Joined % 128], m![Head % 16]>()
        .collect::<m![Head % 192 / 16, Joined % 128], m![Head % 16]>()
        .transpose::<m![Head % 192 / 16, Joined % 128 / 4, Head % 16], m![Joined % 4 # 16]>()
        .commit_trim::<m![Joined % 4]>()
        .commit();
    columns.to_hbm(&mut device.tdma)
}

fn select(
    device: &mut Device,
    qkv: &HbmTensorView<'_, bf16, Chips, QkvLayout>,
    group: usize,
) -> Frame<Latent, Head> {
    let mut selected = Frame::<Latent, Head>::new();
    qkv.tile::<m![QkvGroups], 1, m![Latent, QkvGroups = 1 # QkvGroups, Head]>(group)
        .to_hbm_view(&mut device.tdma, selected.view_mut());
    selected
}

pub(super) fn load_mask(cx: &mut Context<'_>) -> Result<Mask, LoadError> {
    const {
        assert!(Latent::SIZE == Keys::SIZE * Parts::SIZE);
        assert!(Spans::SIZE == Parts::SIZE * 4);
    }
    let mask = (0..Latent::SIZE).map(|row| {
        if row < Latent::LIVE {
            0.0
        } else {
            f32::NEG_INFINITY
        }
    });
    Load::load(cx, HostTensor::<f32, m![Parts, Keys]>::from_vec(mask))
}

fn attend_tile(
    device: &mut Device,
    query: &Frame<Tile, Head>,
    key: &KeyRows,
    value: &ValueRows,
    mask: &Mask,
) -> Dm<bf16, m![Head]> {
    // Keep the projection over the complete key axis. Only the softmax
    // statistics need strips, so no running product competes with the
    // next projection for register space.
    let mut scores = Scores::new();
    Projection::<Head, Joined, Tile, Chips, (), f32>::new(key, &())
        .forward(device, (query, &mut Output(&mut scores)));
    // SAFETY: each query's score vector is a contiguous sequence of key spans.
    let scores = unsafe { scores.reshape::<Chips, m![Tile, Spans, Keys]>() };
    let mut logits = HbmTensor::<f32, Chips, m![Spans, Tile, Keys]>::new();
    let mut peaks = Stats::new();
    for span in 0..Spans::SIZE {
        let chunk = scores
            .view()
            .tile::<m![Spans], 1, m![Tile, Spans = 1 # Spans, Keys]>(span)
            .to_dm(&mut device.tdma);
        let scores = masked(device, &chunk, mask, span % Parts::SIZE);
        peak(device, &scores).view().to_hbm_view(
            &mut device.tdma,
            peaks
                .view_mut()
                .tile::<m![Spans], 1, m![Spans = 1 #{!} Spans, Tile, { Statistic }]>(span),
        );
        scores.view().to_hbm_view(
            &mut device.tdma,
            logits
                .view_mut()
                .tile::<m![Spans], 1, m![Spans = 1 #{!} Spans, Tile, Keys]>(span),
        );
    }

    let top = reduce(device, &peaks, IntraSliceReduceOpF32::Max);
    let mut masses = Stats::new();
    let mut weights = HbmTensor::<bf16, Chips, m![Tile, Spans, Keys]>::new();
    for span in 0..Spans::SIZE {
        let scores: Dm<f32, m![Keys]> = logits
            .view()
            .tile::<m![Spans], 1, m![Spans = 1 # Spans, Tile, Keys]>(span)
            .to_dm(&mut device.tdma);
        let (probabilities, mass) = unnormalized(device, &scores, &top);
        mass.view().to_hbm_view(
            &mut device.tdma,
            masses
                .view_mut()
                .tile::<m![Spans], 1, m![Spans = 1 #{!} Spans, Tile, { Statistic }]>(span),
        );
        probabilities.view().to_hbm_view(
            &mut device.tdma,
            weights
                .view_mut()
                .tile::<m![Spans], 1, m![Tile, Spans = 1 #{!} Spans, Keys]>(span),
        );
    }

    // SAFETY: each query's weights follow the gathered value rows in span order.
    let weights: Frame<Tile, Joined> = unsafe { weights.reshape() };
    let mut product = Frame::<Tile, Head, f32>::new();
    Projection::<Joined, Head, Tile, Chips, (), f32>::new(value, &())
        .forward(device, (&weights, &mut Output(&mut product)));
    let total: Dm<f32, m![Head]> = product.to_dm(&mut device.tdma);
    let mass = reduce(device, &masses, IntraSliceReduceOpF32::Add);
    let mass = register(device, &mass);
    device
        .main
        .begin(total.view())
        .fetch::<m![Head / 8], m![Head % 8]>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 4], m![Head % 4]>()
        .vector_fp_div(&mass)
        .vector_widen_concat::<m![Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit()
}

fn masked(
    device: &mut Device,
    scores: &Dm<f32, m![Keys]>,
    mask: &Mask,
    part: usize,
) -> Dm<f32, m![Keys]> {
    let mask: Dm<f32, m![Keys]> = mask
        .view()
        .tile::<m![Parts], 1, m![Parts = 1 # Parts, Keys]>(part)
        .to_dm(&mut device.tdma);
    let mask: VrfTensor<f32, Chips, m![1 # 2], m![Tile], m![Keys]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![Keys / 8], m![Keys % 8]>()
        .collect::<m![Keys / 8], m![Keys % 8]>()
        .to_vrf();
    device
        .main
        .begin(scores.view())
        .fetch::<m![Keys / 8], m![Keys % 8]>()
        .collect::<m![Keys / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Keys / 4], m![Keys % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask)
        .vector_widen_concat::<m![Keys / 8], m![Keys % 8]>()
        .vector_final()
        .commit_trim::<m![Keys % 8]>()
        .commit()
}

fn peak(device: &mut Device, scores: &Dm<f32, m![Keys]>) -> Dm<f32, Statistic> {
    device
        .main
        .begin(scores.view())
        .fetch::<m![Keys / 8], m![Keys % 8]>()
        .collect::<m![Keys / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Keys / 4], m![Keys % 4]>()
        .vector_intra_slice_reduce::<Keys, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn reduce(device: &mut Device, stats: &Stats, op: IntraSliceReduceOpF32) -> Dm<f32, Statistic> {
    let stats: Dm<f32, m![Spans, { Statistic }]> = stats.to_dm(&mut device.tdma);
    device
        .main
        .begin(stats.view())
        .fetch::<m![Spans], Statistic>()
        .collect::<m![Spans], Statistic>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Spans, m![1], m![1 # 4]>(op)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

// Sum the exponentials in FP32 before rounding the weights for the value projection.
fn unnormalized(
    device: &mut Device,
    scores: &Dm<f32, m![Keys]>,
    top: &Dm<f32, Statistic>,
) -> (Dm<bf16, m![Keys]>, Dm<f32, Statistic>) {
    let top = register(device, top);
    let exponentials: Dm<f32, m![Keys]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Keys / 8], m![Keys % 8]>()
        .collect::<m![Keys / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Keys / 4], m![Keys % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Keys / 8], m![Keys % 8]>()
        .vector_final()
        .commit_trim::<m![Keys % 8]>()
        .commit();
    let mass = device
        .main
        .begin(exponentials.view())
        .fetch::<m![Keys / 8], m![Keys % 8]>()
        .collect::<m![Keys / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Keys / 4], m![Keys % 4]>()
        .vector_intra_slice_reduce::<Keys, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let weights = convert(device, exponentials);
    (weights, mass)
}
