//! Unscaled, bidirectional UMT5 attention with one learned bias per block and head.

use super::{
    Buckets, Chips, DISTANCE, Head, Heads, KeyMask, Keys, LocalAttention, LocalHeads, Rows, Tokens,
};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::{Projection, rows::grouped::Output};
use furiosa_opt_std::prelude::*;

/// Head-local attention with the block's learned relative position bias.
#[derive(DeviceSend)]
pub(super) struct RelativeAttention {
    weight: HbmTensor<bf16, Chips, m![Local, Tokens, Keys]>,
}

impl Load<&Checkpoint> for RelativeAttention {
    fn load(context: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.field("weight", "weight", |cx| {
                cx.compare(from)?;
                let table = from.host::<bf16, m![Buckets, Heads], m![Buckets, Heads]>(cx)?;
                let table = table.into_vec();
                let buckets: Vec<usize> = (1 - Tokens::SIZE as isize..Keys::SIZE as isize)
                    .map(relative_bucket)
                    .collect();
                let dense = (0..Heads::SIZE).flat_map(|head| {
                    let buckets = &buckets;
                    let table = &table;
                    (0..Tokens::SIZE).flat_map(move |query| {
                        let base = Tokens::SIZE - 1 - query;
                        (0..Keys::SIZE)
                            .map(move |key| table[buckets[base + key] * Heads::SIZE + head])
                    })
                });
                type Layout = m![{ Chips }, { Symbol<LocalHeads> }, Tokens, Keys];
                Ok(Self {
                    weight: Load::load(cx, HostTensor::<bf16, Layout>::from_vec(dense))?,
                })
            })
        })
    }
}

type Local = LocalHeads;
type LocalRows<R> = Rows<R, LocalAttention>;
type AttentionInput<'a, 'm, R> = (
    &'a LocalRows<R>,
    &'a LocalRows<R>,
    &'a LocalRows<R>,
    &'m KeyMask,
);
type Packed<R> = HbmTensor<bf16, Chips, m![Local, R, Head]>;

type Cluster<R> = m![R / 256];
type PairSlices<R> = m![R % 256 / 2 # 256];
type Scores<R> = m![R % 2, Keys];
type Packets<R, const N: usize = 8> = m![R % 2, Keys / { N }];
type Lanes<const N: usize = 8> = m![Keys % { N }];
type ScoreTile<D, R> = DmTensor<D, Chips, Cluster<R>, PairSlices<R>, Scores<R>>;
type KeyMaskTile<R> = DmTensor<f32, Chips, Cluster<R>, PairSlices<R>, m![Keys]>;
type Registers<R, E> = VrfTensor<f32, Chips, Cluster<R>, PairSlices<R>, E>;
type RowStats<R> = Registers<R, m![R % 2, 1 # 8]>;

axes![ValueProjection = 128, ValueCopies = 2];
type HeadPairs<D, R> = DmTensor<D, Chips, Cluster<R>, PairSlices<R>, m![R % 2, Head]>;

/// Add the block's BF16 bias to the unscaled QK scores and mask padding before softmax.
impl<'a, 'm, R: AxisName> Op<AttentionInput<'a, 'm, R>> for RelativeAttention {
    type Output = LocalRows<R>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): AttentionInput<'a, 'm, R>,
    ) -> Self::Output {
        const {
            assert!(
                R::SIZE == Tokens::SIZE && LocalHeads::SIZE * Head::SIZE == LocalAttention::SIZE
            )
        };
        // SAFETY: the dense bias has one row per query. R has the same length and order as Tokens.
        let bias = unsafe { self.weight.view().reshape::<Chips, m![Local, R, Keys]>() };
        let mask: KeyMaskTile<R> = mask.to_dm(&mut device.tdma);
        let mut attended = Packed::<R>::new();
        for head in 0..LocalHeads::SIZE {
            let query = select_head(&mut *device, query, head);
            let key = select_head(&mut *device, key, head);
            // SAFETY: the key rows retain the same order and length as the query axis.
            let key = unsafe { key.reshape::<Chips, m![Keys, Head]>() };

            let mut logits = Rows::<R, Keys>::new();
            Projection::<Head, Keys, R, Chips, ()>::new(&key, &())
                .forward(&mut *device, (&query, &mut Output(&mut logits)));
            let bias: ScoreTile<bf16, R> = bias
                .tile::<m![Local], 1, m![Local = 1 # Local, R, Keys]>(head)
                .to_dm(&mut device.tdma);
            let weights = softmax(&mut *device, &logits, &bias, &mask);

            let weight = value_weight(&mut *device, value, head);
            let mut weighted = Rows::<R, ValueProjection>::new();
            Projection::<Keys, ValueProjection, R, Chips, ()>::new(&weight, &())
                .forward(&mut *device, (&weights, &mut Output(&mut weighted)));
            value_head(device, &weighted).view().to_hbm_view(
                &mut device.tdma,
                attended
                    .view_mut()
                    .tile::<m![Local], 1, m![Local = 1 #{!} Local, R, Head]>(head),
            );
        }
        join_heads(device, &attended)
    }
}

fn relative_bucket(key_minus_query: isize) -> usize {
    let half = Buckets::SIZE / 2;
    let exact = half / 2;
    let distance = key_minus_query.unsigned_abs();
    let bucket = if distance < exact {
        distance
    } else {
        let log_fraction =
            (distance as f32 / exact as f32).ln() / (DISTANCE as f32 / exact as f32).ln();
        (exact + (log_fraction * (half - exact) as f32) as usize).min(half - 1)
    };
    bucket + if key_minus_query > 0 { half } else { 0 }
}

/// UMT5 adds the learned relative bias in BF16. Compute softmax in FP32,
/// then round each normalized probability before the value contraction.
fn softmax<R: AxisName>(
    device: &mut Device,
    logits: &Rows<R, Keys>,
    bias: &ScoreTile<bf16, R>,
    mask: &KeyMaskTile<R>,
) -> Rows<R, Keys> {
    let logits: ScoreTile<bf16, R> = logits.to_dm(&mut device.tdma);
    let bias: Registers<R, Scores<R>> = device
        .sub
        .begin(bias.view())
        .fetch::<Packets<R, 16>, Lanes<16>>()
        .fetch_cast::<f32>()
        .collect::<Packets<R>, Lanes>()
        .to_vrf();
    let mask: Registers<R, m![Keys]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![Keys / 8], Lanes>()
        .collect::<m![Keys / 8], Lanes>()
        .to_vrf();
    let biased: ScoreTile<bf16, R> = device
        .main
        .begin(logits.view())
        .fetch::<Packets<R, 16>, Lanes<16>>()
        .fetch_cast::<f32>()
        .collect::<Packets<R>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Packets<R, 4>, Lanes<4>>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias)
        .vector_widen_concat::<Packets<R>, Lanes>()
        .vector_final()
        .cast::<bf16, m![Keys % 8 # 16]>()
        .commit_trim::<Lanes>()
        .commit();
    let masked: ScoreTile<f32, R> = device
        .main
        .begin(biased.view())
        .fetch::<Packets<R, 16>, Lanes<16>>()
        .fetch_cast::<f32>()
        .collect::<Packets<R>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Packets<R, 4>, Lanes<4>>()
        .vector_fp_binary(FpBinaryOp::AddF, &mask)
        .vector_widen_concat::<Packets<R>, Lanes>()
        .vector_final()
        .commit_trim::<Lanes>()
        .commit();
    let top: RowStats<R> = device
        .main
        .begin(masked.view())
        .fetch::<Packets<R>, Lanes>()
        .collect::<Packets<R>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Packets<R, 4>, Lanes<4>>()
        .vector_intra_slice_reduce::<Keys, m![R % 2], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let exponentials: ScoreTile<f32, R> = device
        .main
        .begin(masked.view())
        .fetch::<Packets<R>, Lanes>()
        .collect::<Packets<R>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Packets<R, 4>, Lanes<4>>()
        .vector_fp_binary(FpBinaryOp::SubF, &top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<Packets<R>, Lanes>()
        .vector_final()
        .commit_trim::<Lanes>()
        .commit();
    let mass: RowStats<R> = device
        .main
        .begin(exponentials.view())
        .fetch::<Packets<R>, Lanes>()
        .collect::<Packets<R>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Packets<R, 4>, Lanes<4>>()
        .vector_intra_slice_reduce::<Keys, m![R % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let weights: ScoreTile<bf16, R> = device
        .main
        .begin(exponentials.view())
        .fetch::<Packets<R>, Lanes>()
        .collect::<Packets<R>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Packets<R, 4>, Lanes<4>>()
        .vector_fp_div(&mass)
        .vector_widen_concat::<Packets<R>, Lanes>()
        .vector_final()
        .cast::<bf16, m![Keys % 8 # 16]>()
        .commit_trim::<Lanes>()
        .commit();
    weights.to_hbm(&mut device.tdma)
}

fn select_head<R: AxisName>(
    device: &mut Device,
    input: &LocalRows<R>,
    head: usize,
) -> Rows<R, Head> {
    // SAFETY: each row contains LocalHeads consecutive heads of Head channels.
    let input = unsafe { input.view().reshape::<Chips, m![R, Local, Head]>() };
    let selected: HeadPairs<bf16, R> = input
        .tile::<m![Local], 1, m![R, Local = 1 # Local, Head]>(head)
        .to_dm(&mut device.tdma);
    selected.to_hbm(&mut device.tdma)
}

fn join_heads<R: AxisName>(device: &mut Device, attended: &Packed<R>) -> LocalRows<R> {
    type TwoHeads<R> =
        DmTensor<bf16, Chips, m![R % 16 / 8], m![R % 8, Local / 2 # 32], m![Local % 2, Head]>;
    let mut joined = HbmTensor::<bf16, Chips, m![R, Local, Head]>::new();
    for tile in 0..R::SIZE / 16 {
        // Each DM slice writes two consecutive 64-channel heads as one 256-byte HBM unit.
        let rows: TwoHeads<R> = attended
            .view()
            .tile::<m![R / 16], 1, m![Local, R / 16 = 1 # (R / 16), R % 16, Head]>(tile)
            .to_dm(&mut device.tdma);
        rows.view().to_hbm_view(
            &mut device.tdma,
            joined
                .view_mut()
                .tile::<m![R / 16], 1, m![R / 16 = 1 #{!} (R / 16), R % 16, Local, Head]>(tile),
        );
    }
    // SAFETY: heads and their channels are consecutive within each query row.
    unsafe { joined.reshape() }
}

fn value_weight<R: AxisName>(
    device: &mut Device,
    value: &LocalRows<R>,
    head: usize,
) -> Rows<ValueProjection, Keys> {
    type Clusters = m![Keys / 256];
    type Slices = m![Keys % 256 / 128, Head / 16 # 128];
    type Band<E> = DmTensor<bf16, Chips, Clusters, Slices, E>;
    // SAFETY: R names the same contiguous rows as Keys. Each row holds the local heads in order.
    let value = unsafe { value.view().reshape::<Chips, m![Keys, Local, Head]>() };
    let value: Band<m![Keys % 128, Head % 16]> = value
        .tile::<m![Local], 1, m![Keys, Local = 1 # Local, Head]>(head)
        .to_dm(&mut device.tdma);
    let columns: Band<m![Head % 16, Keys % 128]> = device
        .sub
        .begin(value.view())
        .fetch::<m![Keys % 128], m![Head % 16]>()
        .collect::<m![Keys % 128], m![Head % 16]>()
        .transpose::<m![Keys % 128 / 4, Head % 16], m![Keys % 4 # 16]>()
        .commit_trim::<m![Keys % 4]>()
        .commit();
    // A 256-row projection tile emits at least 128 outputs. Duplicate the 64 channels to
    // fill that tile. Each channel is written in contiguous 128-key (256-byte) chunks.
    let mut transposed = HbmTensor::<bf16, Chips, m![ValueCopies, Head, Keys]>::new();
    columns
        .view()
        .to_hbm_view(&mut device.tdma, transposed.view_mut());
    // SAFETY: ValueProjection flattens the two contiguous copies of Head.
    unsafe { transposed.reshape() }
}

fn value_head<R: AxisName>(
    device: &mut Device,
    weighted: &Rows<R, ValueProjection>,
) -> HeadPairs<bf16, R> {
    // SAFETY: the 128 output channels of each row hold two consecutive copies of the head.
    let weighted = unsafe { weighted.view().reshape::<Chips, m![R, ValueCopies, Head]>() };
    weighted
        .tile::<m![ValueCopies], 1, m![R, ValueCopies = 1 # ValueCopies, Head]>(0)
        .to_dm(&mut device.tdma)
}
