//! BF16 weights as the family stores them, an output row at a time: how each reaches the slices
//! that multiply it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::layer::rows::{
    DownTrf, GateTrf, KeyTrf, KvStore, Lowered, MlpOut, OutputTrf, Projected, QProduct, QueryTrf,
};
use super::{
    ClInter, ClO, ClQ, DownE, DownWS, Few, GateE, GateS, Groups, HeadGainDm, Hidden, Intermediate,
    KeyE, KeyS, Many, Mode, Multiply, OutputE, OutputS, QueryE, QueryS, Spec,
};
use crate::Module;
use crate::models::decoder::{
    self, Decode, Geometry, Head, KvHeads, form::Affine, qwen3, serve::HiddenHbm,
};
use crate::ops::functional::activation::swiglu::Down as SwiGluDown;
use crate::ops::functional::normalization::RmsNorm;
use crate::tensor::{
    map::ConstMapping,
    memory::{Hbm, Layered},
    parallel::Chip,
};

axes![Term = 2];

/// Tiling and optional head-norm configuration for a BF16 decoder.
pub trait Config<const EPSILON: usize>: Sized + 'static {
    type Size: Geometry<
            Hidden = Self::HiddenAxis,
            Norm<Self::HiddenAxis, Hbm> = decoder::serve::Norm<Self::HiddenAxis, EPSILON>,
        > + qwen3::Front
        + Decode
        + 'static;
    type HiddenAxis: AxisName;

    type HiddenHalf: AxisName;
    type OPart: AxisName;
    type DownPart: AxisName;
    type DownTile: AxisName;
    type InterHalf: AxisName;
    type InterPart: AxisName;
    type InterTile: AxisName;
    type Wide: AxisName;

    type RowsIn: ConstMapping + Count + 'static;
    type RowsPad: ConstMapping + Count + 'static;
    type HeadsIn: ConstMapping + Count + 'static;
    type KeysIn: ConstMapping + Count + 'static;
    type OutputIn: ConstMapping + Count + 'static;
    type MlpIn: ConstMapping + Count + 'static;
    type DownIn: ConstMapping + Count + 'static;
    type HeadsPad: ConstMapping + Count + 'static;
    type KeysPad: ConstMapping + Count + 'static;
    type OutputPad: ConstMapping + Count + 'static;
    type GatePad: ConstMapping + Count + 'static;

    type HeadGain<S: M>;

    fn layer<const L: usize>(
        stack: &qwen3::Layer<Self::Size, Affine, bf16, Layered<L, Hbm>>,
        index: usize,
    ) -> qwen3::Layer<Self::Size, Affine, bf16, Hbm>
    where
        SwiGluDown<<Self::Size as Geometry>::Intermediate>: AxisName;

    fn head_gains<Q: M, K: M>(
        device: &mut Device,
        layer: &qwen3::Layer<Self::Size, Affine, bf16, Hbm>,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        SwiGluDown<<Self::Size as Geometry>::Intermediate>: AxisName;

    fn normalize_head<T, S: M, const E: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>;
}

/// [`Spec`] adapter for any BF16 decoder implementing [`Config`].
pub struct Plain<C, const EPSILON: usize>(PhantomData<fn() -> C>);

/// A weight whose transfer is queued; BF16 is multiplied as it lands.
pub type Staged<C, S, E> = DmTensor<bf16, Chip, C, S, E>;

/// The output projection's weights, which the attention before it loads into their place once its
/// last history read is in flight: the scores that follow need no transfer.
pub struct Guest<'l, C: Config<EPSILON>, const EPSILON: usize>(
    pub &'l qwen3::Layer<C::Size, Affine, bf16, Hbm>,
)
where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName;

impl<C: Config<EPSILON>, const EPSILON: usize>
    Module<
        &mut Staged<ClO<Plain<C, EPSILON>>, OutputS<Plain<C, EPSILON>>, OutputE<Plain<C, EPSILON>>>,
    > for Guest<'_, C, EPSILON>
where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        place: &mut Staged<
            ClO<Plain<C, EPSILON>>,
            OutputS<Plain<C, EPSILON>>,
            OutputE<Plain<C, EPSILON>>,
        >,
    ) {
        let output = self.0.self_attn.output.weight.view();
        output.to_dm_view(&mut device.tdma, place.view_mut());
    }
}

impl<C: Config<EPSILON>, const EPSILON: usize> Spec for Plain<C, EPSILON>
where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
{
    type Size = C::Size;

    type HiddenHalf = C::HiddenHalf;
    type OPart = C::OPart;
    type DownPart = C::DownPart;
    type DownTile = C::DownTile;
    type InterHalf = C::InterHalf;
    type InterPart = C::InterPart;
    type InterTile = C::InterTile;
    type Wide = C::Wide;

    type RowsIn = C::RowsIn;
    type RowsPad = C::RowsPad;
    type HeadsIn = C::HeadsIn;
    type KeysIn = C::KeysIn;
    type OutputIn = C::OutputIn;
    type MlpIn = C::MlpIn;
    type DownIn = C::DownIn;
    type HeadsPad = C::HeadsPad;
    type KeysPad = C::KeysPad;
    type OutputPad = C::OutputPad;
    type GatePad = C::GatePad;

    type QuerySplit = m![KvHeads % 4, { Symbol<Groups<Self>> }];
    type QueryOut = m![Head];
    type HeadRows = m![{ Symbol<Hidden<Self>> } / ({ Self::HeadsIn })];

    type Stack<const L: usize> = qwen3::Layer<C::Size, Affine, bf16, Layered<L, Hbm>>;
    type Layer = qwen3::Layer<C::Size, Affine, bf16, Hbm>;
    type Constants = ();
    type Apart<T> = T;
    type HeadGain<S: M> = C::HeadGain<S>;

    type StagedQuery = Staged<ClQ, QueryS<Self>, QueryE<Self>>;
    type StagedKey = Staged<ClQ, KeyS<Self>, KeyE<Self>>;
    type StagedOutput = Staged<ClO<Self>, OutputS<Self>, OutputE<Self>>;
    type StagedGate = Staged<ClInter<Self>, GateS<Self>, GateE<Self>>;
    type StagedDown = Staged<ClO<Self>, DownWS<Self>, DownE<Self>>;

    type Guest<'l> = Guest<'l, C, EPSILON>;

    #[inline]
    fn layer<const L: usize>(stack: &Self::Stack<L>, index: usize) -> Self::Layer {
        C::layer(stack, index)
    }

    #[inline]
    fn constants<const L: usize>(_: &mut Device, _: &Self::Stack<L>) -> Self::Constants {}

    #[inline]
    fn input_norm(layer: &Self::Layer) -> &HbmTensor<bf16, Chip, m![{ Symbol<Hidden<Self>> }]> {
        &layer.input_layernorm.weight.tensor
    }

    #[inline]
    fn post_norm(layer: &Self::Layer) -> &HbmTensor<bf16, Chip, m![{ Symbol<Hidden<Self>> }]> {
        &layer.post_attention_layernorm.weight.tensor
    }

    #[inline]
    fn guest(layer: &Self::Layer) -> Self::Guest<'_> {
        Guest(layer)
    }

    #[inline]
    fn output_place() -> Self::StagedOutput {
        DmTensor::new()
    }

    #[inline]
    fn head_gains<Q: M, K: M>(
        device: &mut Device,
        layer: &Self::Layer,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>) {
        C::head_gains(device, layer)
    }

    #[inline]
    fn normalize_head<T, S: M, const E: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        C::normalize_head::<T, S, E>(device, rows, gain)
    }

    #[inline]
    fn apart<T>(device: &mut Device, make: impl FnOnce(&mut Device) -> T) -> Self::Apart<T> {
        make(device)
    }

    #[inline]
    fn apart_from<T, U>(
        device: &mut Device,
        from: &Self::Apart<T>,
        make: impl FnOnce(&mut Device, &T) -> U,
    ) -> Self::Apart<U> {
        make(device, from)
    }

    #[inline]
    fn key_register<'a, R: AxisName>(
        _: &'a QueryTrf<Self, R>,
        key: &'a Self::Apart<KeyTrf<Self, R>>,
    ) -> &'a KeyTrf<Self, R> {
        key
    }

    #[inline]
    fn split_heads<S: M, E: M, T: M, F: M>(
        _: &mut Device,
        heads: DmTensor<bf16, Chip, ClQ, S, E>,
    ) -> DmTensor<bf16, Chip, ClQ, T, F> {
        // SAFETY: the projection leaves a head's rows in the slices, and the order, the stores name.
        unsafe { heads.reshape() }
    }

    #[inline]
    fn stage_heads(
        device: &mut Device,
        layer: &Self::Layer,
    ) -> (Self::StagedQuery, Self::StagedKey, Self::StagedKey) {
        let heads = &layer.self_attn.qkv.projection.projection;
        // SAFETY: a query head is its group of its KV head, in the same order.
        let query = unsafe {
            let query = heads.query.weight.view();
            query.reshape::<Chip, m![KvHeads, { Symbol<Groups<Self>> }, Head, { Symbol<Hidden<Self>> }]>()
        };
        (
            query.to_dm(&mut device.tdma),
            heads.key.weight.to_dm(&mut device.tdma),
            heads.value.weight.to_dm(&mut device.tdma),
        )
    }

    #[inline]
    fn stage_output(device: &mut Device, layer: &Self::Layer) -> Self::StagedOutput {
        let output = &layer.self_attn.output.weight;
        output.to_dm(&mut device.tdma)
    }

    #[inline]
    fn stage_gate_up(
        device: &mut Device,
        layer: &Self::Layer,
        tile: usize,
    ) -> (Self::StagedGate, Self::StagedGate) {
        let (weights, _) = layer.mlp.parts();
        let mut term = |term: usize| -> Self::StagedGate {
            // SAFETY: the gate's output rows come first, then the up projection's.
            let weights = unsafe {
                let weights = weights.affine.weight.view();
                weights.reshape::<Chip, m![Term, { Symbol<Intermediate<Self>> }, { Symbol<Hidden<Self>> }]>()
            };
            weights
                .tile::<
                    m![Term],
                    1,
                    m![Term = 1 # Term, { Symbol<Intermediate<Self>> }, { Symbol<Hidden<Self>> }],
                >(term)
                .tile::<
                    m![{ Symbol<Intermediate<Self>> } % ({ Symbol<C::InterPart> }) / ({ Symbol<C::InterTile> })],
                    1,
                    m![
                        Term = 1 # Term,
                        { Symbol<Intermediate<Self>> } / ({ Symbol<C::InterPart> }),
                        { Symbol<Intermediate<Self>> } % ({ Symbol<C::InterPart> }) / ({ Symbol<C::InterTile> })
                            = 1 # ({ Symbol<C::InterPart> } / ({ Symbol<C::InterTile> })),
                        { Symbol<Intermediate<Self>> } % ({ Symbol<C::InterTile> }),
                        { Symbol<Hidden<Self>> }
                    ],
                >(tile)
                .to_dm(&mut device.tdma)
        };
        (term(0), term(1))
    }

    #[inline]
    fn stage_down(device: &mut Device, layer: &Self::Layer, tile: usize) -> Self::StagedDown {
        let (_, down) = layer.mlp.parts();
        down.affine
            .weight
            .view()
            .tile::<
                m![{ Symbol<Hidden<Self>> } % ({ Symbol<C::DownPart> }) / ({ Symbol<C::DownTile> })],
                1,
                m![
                    { Symbol<Hidden<Self>> } / ({ Symbol<C::DownPart> }),
                    { Symbol<Hidden<Self>> } % ({ Symbol<C::DownPart> }) / ({ Symbol<C::DownTile> })
                        = 1 # ({ Symbol<C::DownPart> } / ({ Symbol<C::DownTile> })),
                    { Symbol<Hidden<Self>> } % ({ Symbol<C::DownTile> }),
                    { Symbol<Intermediate<Self>> }
                ],
            >(tile)
            .to_dm(&mut device.tdma)
    }
}

trait PlainMode {}
impl PlainMode for Few {}
impl PlainMode for Many {}

impl<C: Config<EPSILON>, M: PlainMode, const EPSILON: usize> Mode<Plain<C, EPSILON>> for M
where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
{
    type ReadyQuery = <Plain<C, EPSILON> as Spec>::StagedQuery;
    type ReadyKey = <Plain<C, EPSILON> as Spec>::StagedKey;
    type ReadyOutput = <Plain<C, EPSILON> as Spec>::StagedOutput;
    type ReadyGate = <Plain<C, EPSILON> as Spec>::StagedGate;
    type ReadyDown = <Plain<C, EPSILON> as Spec>::StagedDown;

    #[inline]
    fn ready_query(_: &mut Device, (): &(), _: usize, w: Self::ReadyQuery) -> Self::ReadyQuery {
        w
    }
    #[inline]
    fn ready_key(_: &mut Device, (): &(), _: usize, w: Self::ReadyKey) -> Self::ReadyKey {
        w
    }
    #[inline]
    fn ready_output(_: &mut Device, (): &(), _: usize, w: Self::ReadyOutput) -> Self::ReadyOutput {
        w
    }
    #[inline]
    fn ready_gate(_: &mut Device, (): &(), _: usize, w: Self::ReadyGate) -> Self::ReadyGate {
        w
    }
    #[inline]
    fn ready_down(_: &mut Device, (): &(), _: usize, w: Self::ReadyDown) -> Self::ReadyDown {
        w
    }

    #[inline]
    fn mul_query<R: AxisName>(
        device: &mut Device,
        rows: &QueryTrf<Plain<C, EPSILON>, R>,
        weight: &Self::ReadyQuery,
        constants: &(),
        entry: usize,
    ) -> QProduct<Plain<C, EPSILON>, R> {
        Multiply::<QProduct<Plain<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_key<R: AxisName>(
        device: &mut Device,
        rows: &KeyTrf<Plain<C, EPSILON>, R>,
        weight: &Self::ReadyKey,
        constants: &(),
        entry: usize,
    ) -> KvStore<Plain<C, EPSILON>, R> {
        Multiply::<KvStore<Plain<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_output<R: AxisName>(
        device: &mut Device,
        rows: &OutputTrf<Plain<C, EPSILON>, R>,
        weight: &Self::ReadyOutput,
        constants: &(),
        entry: usize,
    ) -> Projected<Plain<C, EPSILON>, R> {
        Multiply::<Projected<Plain<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_gate<R: AxisName>(
        device: &mut Device,
        rows: &GateTrf<Plain<C, EPSILON>, R>,
        weight: &Self::ReadyGate,
        constants: &(),
        entry: usize,
    ) -> MlpOut<Plain<C, EPSILON>, R> {
        Multiply::<MlpOut<Plain<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_down<R: AxisName>(
        device: &mut Device,
        rows: &DownTrf<Plain<C, EPSILON>, R>,
        weight: &Self::ReadyDown,
        constants: &(),
        entry: usize,
    ) -> Lowered<Plain<C, EPSILON>, R> {
        Multiply::<Lowered<Plain<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }
}

/// The state of a launch whose layers run `N` adapters.
type Adapted<'s, 'b, 't, S, const DEPTH: usize, const N: usize, Output> = decoder::State<
    's,
    S,
    decoder::Stack<'b, [decoder::Layer<decoder::Adapted<'t, S, N>>; DEPTH]>,
    Output,
>;

/// A launch that runs adapters takes the family's loop, whose projections add their terms.
impl<'i, 'a, 's, 'b, 't, S, Root, Output, const DEPTH: usize, const N: usize>
    Module<(
        &'i mut decoder::Input<'a, S>,
        Adapted<'s, 'b, 't, S, DEPTH, N, Output>,
    )> for crate::Optimized<Root>
where
    S: Geometry + Decode + 'static,
    Root: Module<
            (
                &'i mut decoder::Input<'a, S>,
                Adapted<'s, 'b, 't, S, DEPTH, N, Output>,
            ),
            Output = (),
        >,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, S>,
            Adapted<'s, 'b, 't, S, DEPTH, N, Output>,
        ),
    ) {
        self.0.forward(device, args);
    }
}

/// Runs a BF16 causal LM through its dense layer stack.
#[inline]
pub fn forward_lm<'i, 'a, 's, 'b, C: Config<EPSILON>, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    model: &decoder::Model<C::Size, Affine>,
    (input, (body, tokens)): (
        &'i mut decoder::Input<'a, C::Size>,
        decoder::State<'s, C::Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    ),
) where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
    <C::Size as Geometry>::Layers<()>: qwen3::depth::Depth<
            C::Size,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                C::Size,
                qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
                EPSILON,
            >,
        >,
    qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>: 'static,
{
    let (head, selected) = decoder::serve::run_body::<
        C::Size,
        qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
        Affine,
        DEPTH,
        EPSILON,
    >(
        device,
        &model.model,
        (input, body),
        |device, stack, hidden, launch| {
            super::layer::forward::<Plain<C, EPSILON>, DEPTH, EPSILON>(
                device, stack, hidden, launch,
            )
        },
    );
    model.lm_head.read(device, &head, selected, tokens);
}

/// Runs a BF16 base model through its dense layer stack.
#[inline]
pub fn forward_base<'i, 'a, 's, 'b, C: Config<EPSILON>, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    base: &decoder::Base<C::Size, Affine>,
    (input, (body, rows)): (
        &'i mut decoder::Input<'a, C::Size>,
        decoder::State<
            's,
            C::Size,
            decoder::Stack<'b, [decoder::Layer; DEPTH]>,
            decoder::Values<C::Size>,
        >,
    ),
) where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
    <C::Size as Geometry>::Layers<()>: qwen3::depth::Depth<
            C::Size,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                C::Size,
                qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
                EPSILON,
            >,
        >,
    qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>: 'static,
{
    let (head, selected) = decoder::serve::run_body::<
        C::Size,
        qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
        Affine,
        DEPTH,
        EPSILON,
    >(
        device,
        base,
        (input, body),
        |device, stack, hidden, launch| {
            super::layer::forward::<Plain<C, EPSILON>, DEPTH, EPSILON>(
                device, stack, hidden, launch,
            )
        },
    );
    selected.hidden(device, &head, rows);
}

/// Runs a BF16 sequence classifier through its dense layer stack.
#[inline]
pub fn forward_classifier<
    'i,
    'a,
    's,
    'b,
    C: Config<EPSILON>,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    classifier: &decoder::Classifier<C::Size, Affine>,
    (input, (body, scores)): (
        &'i mut decoder::Input<'a, C::Size>,
        decoder::State<
            's,
            C::Size,
            decoder::Stack<'b, [decoder::Layer; DEPTH]>,
            decoder::Scores<C::Size>,
        >,
    ),
) where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
    <C::Size as Geometry>::Layers<()>: qwen3::depth::Depth<
            C::Size,
            Affine,
            bf16,
            Hbm,
            Body = decoder::serve::DecoderBody<
                C::Size,
                qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
                EPSILON,
            >,
        >,
    qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>: 'static,
{
    let (head, selected) = decoder::serve::run_body::<
        C::Size,
        qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
        Affine,
        DEPTH,
        EPSILON,
    >(
        device,
        &classifier.model,
        (input, body),
        |device, stack, hidden, launch| {
            super::layer::forward::<Plain<C, EPSILON>, DEPTH, EPSILON>(
                device, stack, hidden, launch,
            )
        },
    );
    classifier.score.read(device, &head, selected, scores);
}

/// Runs a BF16 layer stack alone.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn run_layers<C: Config<EPSILON>, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
    rows: &crate::tensor::scalar::Value,
    input: &HiddenHbm<C::Size>,
    rotation: &crate::ops::functional::rotary::Rotation<Head, Chip, decoder::Capacity<C::Size>>,
    blocks: &mut crate::tensor::cache::Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![{ Symbol<<C::Size as Decode>::Reach> }]>,
    work: &decoder::serve::Work<C::Size>,
) -> HiddenHbm<C::Size>
where
    SwiGluDown<<C::Size as Geometry>::Intermediate>: AxisName,
{
    decoder::serve::run_layers::<
        C::Size,
        qwen3::Layer<C::Size, Affine, bf16, Layered<DEPTH, Hbm>>,
        DEPTH,
    >(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        |device, stack, hidden, launch| {
            super::layer::forward::<Plain<C, EPSILON>, DEPTH, EPSILON>(
                device, stack, hidden, launch,
            )
        },
    )
}
