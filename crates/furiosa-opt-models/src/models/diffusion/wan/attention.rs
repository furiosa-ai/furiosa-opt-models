//! Wan attention across video rows and over the prompt conditioning.

use super::{Chips, EPSILON, Head, Heads, Hidden, reordered};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::attention::{
    Attention, flash,
    full::{PackInputs, PackKeys},
};
use crate::ops::collective::{AllGather, Exchange, Owners, Pieces};
use crate::ops::linear::{Affine, rows::grouped::Output};
use crate::ops::normalization::RmsNorm;
use crate::ops::rotary::{Rotation, row_norm};
use crate::specialize::attention::{Flash, Strategy};
use crate::specialize::normalization::RowNorm;
use crate::tensor::axis::Single;
use crate::tensor::form::{
    Weight,
    grouped::{Grouped, Layout},
};
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use crate::tensor::parallel::{Parallel, Part, Shard};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Wan's Q and K normalize over the entire feature vector, including every head.
/// V and the output projection have a bias and no learned norm.
///
/// Source: https://github.com/huggingface/diffusers/blob/f27949dad9f88a34eb22ff80956bbbb940cdbd2b/src/diffusers/models/transformers/transformer_wan.py
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Kv), memory(X))]
pub(super) struct Weights<const ROTATED: bool = false, Kv = Dense, X: Memory = Hbm> {
    #[load(rename = "to_q")]
    query: Projection<ROTATED, GroupedWeight<X>, Bias<X>>,
    #[load(rename = "to_k")]
    key: Projection<ROTATED, Kv, Bias<X>>,
    #[load(rename = "to_v")]
    value: Projection<false, Kv, Bias<X>>,
    #[load(rename = "norm_q")]
    query_norm: Norm<ROTATED, Gain<X>>,
    #[load(rename = "norm_k")]
    key_norm: Norm<ROTATED, Gain<X>>,
    #[load(rename = "to_out.0")]
    output: Projection<false, GroupedWeight<X>, Bias<X>>,
}

/// A projection's result features name a different matrix axis from the input features.
type Projected = crate::ops::linear::Outputs<Hidden>;
type Dense<X = Hbm> = <X as Memory>::Tensor<bf16, Chips, m![Projected, Hidden]>;
type GroupedWeight<X = Hbm> = Grouped<
    Hidden,
    Projected,
    Chips,
    <X as Memory>::Tensor<bf16, Chips, Layout<Hidden, Projected>>,
>;
type Bias<X = Hbm> = <X as Memory>::Tensor<f32, Chips, m![Projected]>;
type Gain<X = Hbm> = <X as Memory>::Tensor<bf16, Chips, m![Hidden]>;
type HostWeight = HostTensor<bf16, m![Projected, Hidden]>;

/// Self-attention keeps all four projections grouped. Cross-attention retains dense prompt K/V.
pub(super) type VideoWeights<X = Hbm> = Weights<true, GroupedWeight<X>, X>;
pub(super) type CrossWeights<X = Hbm> = Weights<false, Dense<X>, X>;

type Rms<T> = RmsNorm<Hidden, { EPSILON.to_bits() as usize }, Chips, Weight<m![Hidden], Chips, T>>;

#[derive(DeviceSend, Load, Residency)]
#[residency(children(W, B))]
#[load(tree)]
struct Projection<const ROTATED: bool, W, B = Bias>(Affine<W, B>);

#[derive(DeviceSend, Load, Residency)]
#[residency(children(T))]
#[load(tree)]
struct Norm<const ROTATED: bool, T>(Rms<T>);

axes![Components = 2];
type PairsPerHead = crate::ops::rotary::Row<Head>;

/// Store adjacent rotary pairs as consecutive even and odd halves of each head. Q and K use
/// the same permutation, so it leaves their dot product unchanged. V keeps checkpoint order.
impl<'a, const ROTATED: bool, W, B> Load<&'a Checkpoint> for Projection<ROTATED, W, B>
where
    W: Load<&'a Checkpoint> + Load<HostWeight>,
    B: Load<&'a Checkpoint> + Load<HostTensor<f32, m![Projected]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        if !ROTATED {
            return Affine::load(context, from).map(Self);
        }
        context.checkpoint(from, |cx| {
            let matrix = cx.field("weight", "weight", |cx| {
                // All chips use the same projection. Pack the reordered matrix once
                // and let the leaf loader replicate it at upload.
                let host: HostWeight = reordered::<
                    bf16,
                    m![Heads, PairsPerHead, Components, Hidden],
                    m![Heads, Components, PairsPerHead, Hidden],
                    _,
                >(cx, from)?;
                W::load(cx, host)
            })?;
            let bias = cx.field("bias", "bias", |cx| {
                let host = reordered::<
                    f32,
                    m![Heads, PairsPerHead, Components],
                    m![Heads, Components, PairsPerHead],
                    m![Projected],
                >(cx, from)?;
                B::load(cx, host)
            })?;
            Ok(Self(Affine::new(matrix, bias)))
        })
    }
}

impl<'a, const ROTATED: bool, T> Load<&'a Checkpoint> for Norm<ROTATED, T>
where
    T: Load<&'a Checkpoint> + Load<HostTensor<bf16, m![Hidden]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        if !ROTATED {
            return Rms::<T>::load(context, from).map(Self);
        }
        context.checkpoint(from, |cx| {
            cx.field("weight", "weight", |cx| {
                let host = reordered::<
                    bf16,
                    m![Heads, PairsPerHead, Components],
                    m![Heads, Components, PairsPerHead],
                    m![Hidden],
                >(cx, from)?;
                T::load(cx, host).map(|weight| Self(Rms::<T>::new(Weight::new(weight))))
            })
        })
    }
}

impl<R: AxisName, const ROTATED: bool, W> Op<&Rows<R>> for Projection<ROTATED, W>
where
    Affine<W, Bias>: for<'x> Op<&'x Rows<R>, Output = HbmTensor<bf16, Chips, m![R, Projected]>>,
{
    type Output = Rows<R>;

    fn forward(&self, device: &mut Device, rows: &Rows<R>) -> Self::Output {
        // SAFETY: Projected and Hidden describe the same row-major feature coordinates.
        unsafe { self.0.forward(device, rows).reshape() }
    }
}

type Local = Part<Hidden, 4>;
type LocalHeads = Part<Heads, 4>;
type Pairs = flash::HeadPairs<Local>;
pub(crate) type Joined<R> = Pieces<R, 4>;
type HeadRows<R> = HbmTensor<bf16, Chips, m![R, { Symbol<Local> }]>;
type KeyValues<S> = flash::Tokens<S, Pairs, Chips>;

/// A chip's consecutive video or conditioning rows, with all features of each row.
pub type Rows<R> = HbmTensor<bf16, Chips, m![R, Hidden]>;

/// The prompt rows each chip projects before replicating the projected prompt.
pub type PromptRows = crate::tensor::axis::Rows<128>;

/// Prompt key and value tensors kept for each block and reused across sampling steps.
type PromptPairs = flash::HeadPairs<Hidden>;
type PromptKeys = flash::Tokens<Single, PromptPairs, Chips>;
pub type Prompt = (PromptKeys, PromptKeys);

/// Video positions before moving from token shards to head shards, and the visible key prefix.
#[derive(DeviceSend)]
pub struct Video<R: AxisName> {
    pub(super) rotation: Rotation<Head, Chips, R>,
    pub(super) visible: flash::Visible<Spans<R>, Chips>,
    pub(super) pack: PackInputs<Joined<R>, Spans<R>, Chips, 1, { flash::MULTI_SPAN_MIN_KEYS }>,
}

impl<R: AxisName> Video<R> {
    /// Whole Flash spans per chip allow blockwise transfers on both sides of attention.
    const WHOLE_SPANS: bool = R::SIZE.is_multiple_of(flash::Span::SIZE);

    /// Apply the reordered Q or K gain and rotate the heads at their video positions.
    fn rotate<const TILING: RowNorm>(
        &self,
        device: &mut Device,
        norm: &Norm<true, Gain>,
        input: &Rows<R>,
    ) -> Rows<R> {
        row_norm::forward::<TILING, _, _, _, _, _>(device, &norm.0, input, &self.rotation)
    }
}

/// The contiguous range of cross-attention key rows projected before a step.
pub type PromptPack = PackInputs<Joined<PromptRows>, Single, Chips, 1>;

/// Spans covering the joined video rows, including the initialized suffix of the final span.
#[derive(Clone, Debug)]
pub struct Spans<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Spans<R> {
    const NAME: Ident = Ident::new("VideoSpans");
    const SIZE: usize = Joined::<R>::SIZE.div_ceil(flash::Span::SIZE);
}

const SCALE: f32 = 0.088_388_346;

/// Rotate the local video queries and keys and attend in head shards.
impl<R: AxisName> crate::Module<&Rows<R>, &Video<R>, &mut ()> for VideoWeights {
    type Output = Rows<R>;

    fn forward(
        &self,
        device: &mut Device,
        video: &Video<R>,
        _: &mut (),
        input: &Rows<R>,
    ) -> Self::Output {
        let query = Op::forward(&self.query, device, input);
        let plan = video.pack.read();
        let (query, mut key, value) = if const { Video::<R>::WHOLE_SPANS } {
            const TILING: RowNorm = RowNorm::Wide;
            let query = video.rotate::<TILING>(device, &self.query_norm, &query);
            let mut joined = HbmTensor::new();
            let key = self.key.project_with(device, input, |device, block| {
                send_queries(device, &query, &mut joined, block);
            });
            let key = video.rotate::<TILING>(device, &self.key_norm, &key);
            let mut landed = HbmTensor::new();
            let value = self.value.project_with(device, input, |device, block| {
                send_keys(device, &key, &mut landed, block);
            });
            (
                joined,
                landed,
                packed_head_shards(device, &value, plan.key_count()),
            )
        } else {
            const TILING: RowNorm = RowNorm::Standard;
            let key = Op::forward(&self.key, device, input);
            let query = video.rotate::<TILING>(device, &self.query_norm, &query);
            let key = video.rotate::<TILING>(device, &self.key_norm, &key);
            let query = query_heads(device, &query);
            let value = Op::forward(&self.value, device, input);
            let work = plan.source_work();
            let pack = PackKeys::<Spans<R>>::default();
            let key = head_shards(device, &key);
            let key = Op::forward(&pack, device, (work.with(&key), &plan));
            let value = head_shards(device, &value);
            let value = Op::forward(&pack, device, (work.with(&value), &plan));
            (query, key, value)
        };
        pad_tail::<true, _, _, _>(device, &mut key, plan.key_count());
        let attention = Attention::<
            PhantomData<LocalHeads>,
            F32<{ SCALE.to_bits() as usize }>,
            { Strategy::Items },
            { Flash::SinglePass },
        >::default();
        let joined = Op::forward(
            &attention,
            device,
            (
                &query,
                &key,
                &value,
                (&video.visible, video.pack.flash_key_count()),
            ),
        );
        self.project(device, &joined)
    }
}

/// Prepare cross-attention keys and values once per prompt and layer.
impl Op<(&Rows<PromptRows>, &PromptPack)> for Weights<false> {
    type Output = Prompt;

    fn forward(
        &self,
        device: &mut Device,
        (prompt, packed): (&Rows<PromptRows>, &PromptPack),
    ) -> Self::Output {
        let key = Op::forward(&self.key, device, prompt);
        let key = self.key_norm.0.forward(device, &key);
        let value = Op::forward(&self.value, device, prompt);
        let gather = AllGather::<Parallel<4>>::default();
        let key = gather.forward(device, &key);
        let value = gather.forward(device, &value);
        let plan = packed.read();
        let work = plan.source_work();
        let pack = PackKeys::<Single>::default();
        (
            Op::forward(&pack, device, (work.with(&key), &plan)),
            Op::forward(&pack, device, (work.with(&value), &plan)),
        )
    }
}

/// Attend local video rows to the cached prompt keys and values without rotation.
impl<R: AxisName> crate::Module<&Rows<R>, &Prompt, &mut ()> for Weights<false> {
    type Output = Rows<R>;

    fn forward(
        &self,
        device: &mut Device,
        prompt: &Prompt,
        _: &mut (),
        input: &Rows<R>,
    ) -> Self::Output {
        let raw_query = Op::forward(&self.query, device, input);
        let query = Op::forward(&self.query_norm.0, device, &raw_query);
        // SAFETY: each local row holds its head pairs consecutively. Every chip
        // caches the whole prompt, so video rows stay on their original chip.
        let query: flash::Queries<R, PromptPairs, Chips> = unsafe { query.reshape() };
        let (key, value) = prompt;
        // All projected positions participate, including the projections of zero-padded UMT5 rows.
        const KEYS: usize = Joined::<PromptRows>::SIZE;
        let attended = flash::span::attend::<KEYS, { flash::span::keys_per_slice(KEYS) }, _, _, _>(
            device, &query, key, value, SCALE,
        );
        // SAFETY: attention preserves each row's pair and feature order.
        let rows: Rows<R> = unsafe { attended.reshape() };
        // The normalization consumed the projected query. Reuse its storage for the output.
        // SAFETY: Projected and Hidden have the same row-major order.
        let mut result = unsafe { raw_query.reshape() };
        self.output
            .0
            .project::<R>(device, &rows, &mut Output(&mut result));
        // SAFETY: restore the original row and feature axes.
        unsafe { result.reshape() }
    }
}

impl<const ROTATED: bool, Kv> Weights<ROTATED, Kv> {
    fn project<R: AxisName>(
        &self,
        device: &mut Device,
        attended: &flash::Queries<Joined<R>, Pairs, Chips>,
    ) -> Rows<R> {
        if const { Video::<R>::WHOLE_SPANS } {
            let output = self
                .output
                .0
                .project_blocks::<R, Local>(device, |device, block| {
                    return_columns::<R>(device, attended, block)
                });
            // SAFETY: Projected and Hidden describe the same row-major feature coordinates.
            return unsafe { output.reshape() };
        }
        // SAFETY: each row holds this chip's consecutive head pairs in feature order.
        let joined = unsafe {
            attended
                .view()
                .reshape::<Chips, m![{ Symbol<Joined<R>> }, { Symbol<Local> }]>()
        };
        let mut local = HbmTensor::new();
        Exchange::<Parallel<4>>::default().write(device, joined, local.view_mut());
        self.output.forward(device, &local)
    }
}

impl<const ROTATED: bool> Projection<ROTATED, GroupedWeight> {
    fn project_with<R: AxisName>(
        &self,
        device: &mut Device,
        input: &Rows<R>,
        send: impl FnMut(&mut Device, usize),
    ) -> Rows<R> {
        let output = self.0.project_with::<R>(device, input, send);
        // SAFETY: Projected and Hidden describe the same row-major feature coordinates.
        unsafe { output.reshape() }
    }
}

type Owner = Owners<4>;
type Source = Shard<4>;
type Received<E> = HbmTensor<bf16, m![Owner], E>;
type BlockRows<R> = Symbol<crate::ops::linear::rows::RowBlock<R>>;
type Blocks<R> = Symbol<crate::ops::linear::rows::RowBlocks<R>>;

/// Return one projection block per row owner. Each source writes a contiguous
/// group of columns, which the projection distributes to its K slices locally.
fn return_columns<R: AxisName>(
    device: &mut Device,
    attended: &flash::Queries<Joined<R>, Pairs, Chips>,
    block: usize,
) -> crate::ops::linear::rows::grouped::ColumnBlock<Hidden, R, Local, Chips> {
    const {
        assert!(R::SIZE.is_multiple_of(<BlockRows<R> as M>::SIZE));
        assert!(Hidden::SIZE == Source::SIZE * Local::SIZE);
        assert!((Local::SIZE * size_of::<bf16>()).is_multiple_of(256));
    }
    // SAFETY: Flash stores consecutive owners' rows, each with this source's
    // head pairs in feature order. The block digit splits only the owner's rows.
    let source = unsafe {
        attended.view().reshape::<Chips, m![
            Owner, { Blocks<R> }, { BlockRows<R> }, { Symbol<Local> }
        ]>()
    };
    let source = source.tile::<m![{ Blocks<R> }], 1, m![
        Owner, { Blocks<R> } = 1 # ({ Blocks<R> }), { BlockRows<R> }, { Symbol<Local> }
    ]>(block);
    let mut columns = Received::<m![Source, { BlockRows<R> }, { Symbol<Local> }]>::new();
    source.to_hbm_view(&mut device.tdma, columns.view_mut());
    // SAFETY: owner t is chip t. Source s contributes exactly the contiguous
    // feature interval starting at s * Local::SIZE, with rows in block order.
    unsafe { columns.reshape() }
}

/// Send the already rotated query rows for one block of the key projection.
fn send_queries<R: AxisName>(
    device: &mut Device,
    rows: &Rows<R>,
    joined: &mut flash::Queries<Joined<R>, Pairs, Chips>,
    block: usize,
) {
    // SAFETY: split the rows into consecutive projection blocks and the features
    // into four contiguous head groups. The joined rows stay in source-chip order.
    let source = unsafe {
        rows.view()
            .reshape::<Chips, m![{ Blocks<R> }, { BlockRows<R> }, Owner, { Symbol<Local> }]>()
    };
    let target = unsafe {
        joined
            .view_mut()
            .reshape::<m![Owner], m![Source, { Blocks<R> }, { BlockRows<R> }, { Symbol<Local> }]>()
    };
    let source = source.tile::<m![{ Blocks<R> }], 1, m![
        { Blocks<R> } = 1 # ({ Blocks<R> }), { BlockRows<R> }, Owner, { Symbol<Local> }
    ]>(block);
    let target = target.tile::<m![{ Blocks<R> }], 1, m![
        Source, { Blocks<R> } = 1 #{!} ({ Blocks<R> }), { BlockRows<R> }, { Symbol<Local> }
    ]>(block);
    source.to_hbm_view(&mut device.tdma, target);
}

/// Send the already rotated keys directly into Flash's final head-major spans.
fn send_keys<R: AxisName>(
    device: &mut Device,
    rows: &Rows<R>,
    packed: &mut KeyValues<Spans<R>>,
    block: usize,
) {
    use flash::Duo;
    const { assert!(Video::<R>::WHOLE_SPANS) };
    // SAFETY: each source owns whole spans. Within a head the full stride
    // between sources is R rows, including blocks written by other transfers.
    let source = unsafe {
        rows.view()
            .reshape::<Chips, m![{ Blocks<R> }, { BlockRows<R> }, Owner, Pairs, Duo, Head]>()
    };
    let target = unsafe {
        packed
            .view_mut()
            .reshape::<m![Owner], m![Pairs, Duo, Source, { Blocks<R> }, { BlockRows<R> }, Head]>()
    };
    let source = source.tile::<m![{ Blocks<R> }], 1, m![
        { Blocks<R> } = 1 # ({ Blocks<R> }), { BlockRows<R> }, Owner, Pairs, Duo, Head
    ]>(block);
    let target = target.tile::<m![{ Blocks<R> }], 1, m![
        Pairs, Duo, Source, { Blocks<R> } = 1 #{!} ({ Blocks<R> }), { BlockRows<R> }, Head
    ]>(block);
    source.to_hbm_view(&mut device.tdma, target);
}

fn query_heads<R: AxisName>(
    device: &mut Device,
    rows: &Rows<R>,
) -> flash::Queries<Joined<R>, Pairs, Chips> {
    let joined = head_shards(device, rows);
    // SAFETY: split consecutive local features into head pairs without changing coordinates.
    unsafe { joined.reshape() }
}

/// Move `(source chip, local row, destination chip, feature)` directly to
/// `(destination chip, source chip, local row, feature)` in one whole TDMA.
fn head_shards<R: AxisName>(device: &mut Device, rows: &Rows<R>) -> HeadRows<Joined<R>> {
    // SAFETY: Hidden is four consecutive groups of Local features in each row.
    let rows = unsafe {
        rows.view()
            .reshape::<Chips, m![R, Owner, { Symbol<Local> }]>()
    };
    let mut joined = Received::<m![Source, R, { Symbol<Local> }]>::new();
    rows.to_hbm_view(&mut device.tdma, joined.view_mut());
    // SAFETY: the destination owns its head group over all rows in source-chip order.
    unsafe { joined.reshape() }
}

/// Move token shards directly into the schedule's head-major key spans. The
/// ordinary Wan caller builds one contiguous valid-key run starting at zero.
fn packed_head_shards<R: AxisName>(
    device: &mut Device,
    rows: &Rows<R>,
    keys: usize,
) -> KeyValues<Spans<R>> {
    use flash::{Duo, Span};
    const { assert!(Video::<R>::WHOLE_SPANS) };
    // SAFETY: each chip owns whole spans, and consecutive groups of heads are
    // moved to their destination chip without changing their feature order.
    let rows = unsafe {
        rows.view()
            .reshape::<Chips, m![R / Span, Span, Owner, Pairs, Duo, Head]>()
    };
    let mut packed = Received::<m![Pairs, Duo, Source, R / Span, Span, Head]>::new();
    rows.to_hbm_view(&mut device.tdma, packed.view_mut());
    // SAFETY: the source chips' spans are consecutive, in global row order.
    let mut packed: KeyValues<Spans<R>> = unsafe { packed.reshape() };
    pad_tail::<false, _, _, _>(device, &mut packed, keys);
    packed
}

/// Flash takes the maximum before it masks out absent values and their mass.
/// Repeat a visible key from the same head so padding cannot raise the maximum
/// and underflow all live weights. Values in the same suffix stay zero.
fn pad_tail<const KEY: bool, S: AxisName, P: AxisName, C: M>(
    device: &mut Device,
    packed: &mut flash::Tokens<S, P, C>,
    keys: usize,
) {
    use flash::{Duo, Head, Span};
    type HeadRow<P, C> = DmTensor<bf16, C, m![Duo], m![P # 256], m![Head]>;

    let last = (keys - 1) / Span::SIZE;
    let live = keys - last * Span::SIZE;
    let row: HeadRow<P, C> = if KEY {
        packed
            .view()
            .tile::<m![S], 1, m![P, Duo, S = 1 # S, Span, Head]>(last)
            .tile::<m![Span], 1, m![P, Duo, S = 1 # S, Span = 1 # Span, Head]>(0)
            .to_dm(&mut device.tdma)
    } else {
        let mut zero = DmTensor::new();
        zero.view_mut()
            .memset(const { bf16::from_f32(0.) }, &mut device.sub);
        zero
    };
    // Flash reads either the first half of the last span or the entire span.
    let half = Span::SIZE / 2;
    let padding = (half - keys % half) % half;
    // Align the remaining suffix so one transfer fills eight consecutive keys.
    let single = padding % 8;
    for offset in 0..single {
        let target = packed
            .view_mut()
            .tile::<m![S], 1, m![P, Duo, S = 1 #{!} S, Span, Head]>(last)
            .tile::<m![Span], 1, m![P, Duo, S = 1 #{!} S, Span = 1 #{!} Span, Head]>(live + offset);
        row.view().to_hbm_view(&mut device.tdma, target);
    }
    for block in 0..padding / 8 {
        let target = packed
            .view_mut()
            .tile::<m![S], 1, m![P, Duo, S = 1 #{!} S, Span, Head]>(last)
            .tile::<m![Span], 8, m![P, Duo, S = 1 #{!} S, Span = 8 #{!} Span, Head]>(
                live + single + block * 8,
            );
        row.view().to_hbm_view(&mut device.tdma, target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::axis::Rows;
    use crate::tests::DEVICE;
    use flash::{Duo, Head, KeyCount, Queries, Rows as QueryRows, Span, Tokens, Visible};
    use furiosa_opt_std::runtime::launch;

    type Three = Rows<3>;
    type Query = Queries<QueryRows, Single>;
    type Packed = Tokens<Three, Single>;

    #[device(chip = 1)]
    fn attend(
        device: &mut Device,
        query: &Query,
        key: &mut Packed,
        value: &Packed,
        visible: &Visible<Three>,
        count: &KeyCount<Three>,
    ) -> Query {
        let keys = count.as_value().extent::<m![Three, Span]>();
        pad_tail::<true, _, _, _>(device, key, keys);
        Attention::<
            PhantomData<Duo>,
            F32<{ SCALE.to_bits() as usize }>,
            { Strategy::Items },
            { Flash::SinglePass },
        >::default()
        .forward(device, (query, &*key, value, (visible, count)))
    }

    /// All visible values are one. A zero key would score zero against a
    /// live score of about -362, underflowing every visible softmax weight.
    #[tokio::test(flavor = "current_thread")]
    async fn invisible_keys_cannot_raise_the_softmax_maximum() {
        type Q = m![QueryRows, Single, Duo, Head];
        type Kv = m![Single, Duo, Three, Span, Head];
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend.topology());
        let capacity = Three::SIZE * Span::SIZE;
        // Opposite signs ensure each head must use its own key.
        let query: Query = HostTensor::<bf16, Q>::from_vec((0..Q::SIZE).map(|i| {
            bf16::from_f32(if (i / Head::SIZE).is_multiple_of(2) {
                8.
            } else {
                -8.
            })
        }))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        // A half-span ending, a full-span ending, and a partial transfer.
        for live in [4680, capacity - 8, capacity - 1] {
            let seen = |i: usize| (i / Head::SIZE) % capacity < live;
            let mut key: Packed = HostTensor::<bf16, Kv>::from_vec((0..Kv::SIZE).map(|i| {
                let k = if i < capacity * Head::SIZE { -4. } else { 4. };
                bf16::from_f32(if seen(i) { k } else { 0. })
            }))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let value: Packed = HostTensor::<bf16, Kv>::from_vec(
                (0..Kv::SIZE).map(|i| bf16::from_f32(u8::from(seen(i)) as f32)),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let visible = HostTensor::<bf16, m![Three, Span]>::from_vec(
                (0..capacity).map(|i| bf16::from_f32(u8::from(i < live) as f32)),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let count = KeyCount::upload(&mut device, live).await.unwrap();
            let output = launch(
                attend,
                (&mut device, &query, &mut key, &value, &visible, &count),
            )
            .await
            .unwrap()
            .to_host::<Q>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            assert!(output.iter().all(|x| x.to_f32() == 1.), "{live} keys");
        }
    }
}
