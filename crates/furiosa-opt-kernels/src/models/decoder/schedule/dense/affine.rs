//! BF16 weights as the family stores them, an output row at a time: how each reaches the slices
//! that multiply it.

use crate::primitives::hardware::layout::ConstMapping;
use crate::primitives::{Transport, contramap};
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
use crate::Scheduled;
use crate::functional::attention::full::head::Scale;
use crate::functional::normalization::{Blocked, RmsNorm};
use crate::models::decoder::schedule::serve;
use crate::models::decoder::schedule::serve::Of;
use crate::models::decoder::{
    self, Head, KvHeads,
    qwen3::{self, Dense},
};
use crate::modules::language::Selected;

use crate::tensor::Chip;
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};

axes![Term = 2];

/// How a BF16 decoder divides over a cluster's 256 slices.
///
/// - `HiddenHalf` and `InterHalf` are a cluster's outputs of the hidden and of the feed-forward's
///   width; a group of slices puts out one `Part` of them, a weight tile holds one `Tile` of that.
/// - `HeadsIn`, `KeysIn`, `OutputIn`, `MlpIn` and `DownIn` are the inputs one slice multiplies: `Wide`
///   rows of them fill at most one register bank.
/// - `RowsIn` are the features of a row one slice holds between two projections.
/// - A `Pad` spreads a projection of few slices over the cluster.
pub(crate) trait Config {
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
}

/// The norm of a layer's query and key heads as the schedule runs it: `()` leaves them as projected.
pub(crate) trait HeadGain: Transfer<In<Dram> = Self> + Sized + 'static {
    /// A norm's gain in the slices `S`.
    type Gain<S: M>;

    fn stage<S: M>(&self, device: &mut Device) -> Self::Gain<S>;

    fn normalize<Rows, S: M, const E: usize>(
        device: &mut Device,
        rows: Rows,
        gain: &Self::Gain<S>,
    ) -> Rows
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a Rows, &'a HeadGainDm<S>), Output = Rows>;
}

impl HeadGain for () {
    type Gain<S: M> = ();

    #[inline]
    fn stage<S: M>(&self, _: &mut Device) {}

    #[inline]
    fn normalize<Rows, S: M, const E: usize>(_: &mut Device, rows: Rows, (): &()) -> Rows
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a Rows, &'a HeadGainDm<S>), Output = Rows>,
    {
        rows
    }
}

impl HeadGain for qwen3::HeadNorm {
    type Gain<S: M> = HeadGainDm<S>;

    #[inline]
    fn stage<S: M>(&self, device: &mut Device) -> HeadGainDm<S> {
        let gain =
            contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, &self.weight.tensor);
        // SAFETY: every slice holds the same gain, whatever its coordinates are called.
        unsafe { gain.reshape() }
    }

    #[inline]
    fn normalize<Rows, S: M, const E: usize>(
        device: &mut Device,
        rows: Rows,
        gain: &HeadGainDm<S>,
    ) -> Rows
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a Rows, &'a HeadGainDm<S>), Output = Rows>,
    {
        RmsNorm::<Head, E, Chip, ()>::new(()).forward(device, (&rows, gain))
    }
}

/// [`Spec`] of a BF16 decoder of dimensions `C` whose heads `H` norms.
struct Plain<const C: decoder::Config, H, const EPSILON: usize>(PhantomData<fn() -> H>);

/// A weight whose transfer is queued; BF16 is multiplied as it lands.
type Staged<C, S, E> = DmTensor<bf16, Chip, C, S, E>;

/// The output projection's weights, which the attention before it loads into their place once its
/// last history read is in flight: the scores that follow need no transfer.
struct Guest<'l, const C: decoder::Config, H: Transfer, const EPSILON: usize>(
    &'l Dense<C, H, EPSILON>,
);

impl<const C: decoder::Config, H: HeadGain, const EPSILON: usize>
    Module<
        &mut Staged<
            ClO<Plain<C, H, EPSILON>>,
            OutputS<Plain<C, H, EPSILON>>,
            OutputE<Plain<C, H, EPSILON>>,
        >,
    > for Guest<'_, C, H, EPSILON>
where
    Of<C>: Config,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        place: &mut Staged<
            ClO<Plain<C, H, EPSILON>>,
            OutputS<Plain<C, H, EPSILON>>,
            OutputE<Plain<C, H, EPSILON>>,
        >,
    ) {
        let output = self.0.self_attn.output.weight.view();
        contramap::<_, { Transport::Tdma }, (), _>(device, (output, place.view_mut()));
    }
}

impl<const C: decoder::Config, H: HeadGain, const EPSILON: usize> Spec for Plain<C, H, EPSILON>
where
    Of<C>: Config,
{
    type Size = Of<C>;

    type HiddenHalf = <Of<C> as Config>::HiddenHalf;
    type OPart = <Of<C> as Config>::OPart;
    type DownPart = <Of<C> as Config>::DownPart;
    type DownTile = <Of<C> as Config>::DownTile;
    type InterHalf = <Of<C> as Config>::InterHalf;
    type InterPart = <Of<C> as Config>::InterPart;
    type InterTile = <Of<C> as Config>::InterTile;
    type Wide = <Of<C> as Config>::Wide;

    type RowsIn = <Of<C> as Config>::RowsIn;
    type RowsPad = <Of<C> as Config>::RowsPad;
    type HeadsIn = <Of<C> as Config>::HeadsIn;
    type KeysIn = <Of<C> as Config>::KeysIn;
    type OutputIn = <Of<C> as Config>::OutputIn;
    type MlpIn = <Of<C> as Config>::MlpIn;
    type DownIn = <Of<C> as Config>::DownIn;
    type HeadsPad = <Of<C> as Config>::HeadsPad;
    type KeysPad = <Of<C> as Config>::KeysPad;
    type OutputPad = <Of<C> as Config>::OutputPad;
    type GatePad = <Of<C> as Config>::GatePad;

    type QuerySplit = m![KvHeads % 4, { Symbol<Groups<Self>> }];
    type QueryOut = m![Head];
    type HeadRows = m![{ Symbol<Hidden<Self>> } / ({ Self::HeadsIn })];

    type Stack<const L: usize> = <Dense<C, H, EPSILON> as Transfer>::In<(Depth<L>, Dram)>;
    type Layer = Dense<C, H, EPSILON>;
    type Constants = ();
    type Apart<Value> = Value;
    type HeadGain<S: M> = H::Gain<S>;

    type StagedQuery = Staged<ClQ, QueryS<Self>, QueryE<Self>>;
    type StagedKey = Staged<ClQ, KeyS<Self>, KeyE<Self>>;
    type StagedOutput = Staged<ClO<Self>, OutputS<Self>, OutputE<Self>>;
    type StagedGate = Staged<ClInter<Self>, GateS<Self>, GateE<Self>>;
    type StagedDown = Staged<ClO<Self>, DownWS<Self>, DownE<Self>>;

    type Guest<'l> = Guest<'l, C, H, EPSILON>;

    #[inline]
    fn layer<const L: usize>(stack: &Self::Stack<L>, index: usize) -> Self::Layer {
        let Ok(layer) = <Self::Layer as Transfer>::map::<(Depth<L>, Dram), Dram, _>(
            stack,
            &mut SliceLayer(index),
        );
        layer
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
        let norms = &layer.self_attn.qkv.projection;
        (norms.query_norm.stage(device), norms.key_norm.stage(device))
    }

    #[inline]
    fn normalize_head<Rows, S: M, const E: usize>(
        device: &mut Device,
        rows: Rows,
        gain: &Self::HeadGain<S>,
    ) -> Rows
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a Rows, &'a HeadGainDm<S>), Output = Rows>,
    {
        H::normalize::<Rows, S, E>(device, rows, gain)
    }

    #[inline]
    fn apart<U>(device: &mut Device, make: impl FnOnce(&mut Device) -> U) -> Self::Apart<U> {
        make(device)
    }

    #[inline]
    fn apart_from<V, U>(
        device: &mut Device,
        from: &Self::Apart<V>,
        make: impl FnOnce(&mut Device, &V) -> U,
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
    fn split_heads<S: M, E: M, D: M, F: M>(
        _: &mut Device,
        heads: DmTensor<bf16, Chip, ClQ, S, E>,
    ) -> DmTensor<bf16, Chip, ClQ, D, F> {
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
        let query = {
            let query = heads.query.weight.view();
            unsafe {
                query.reshape::<Chip, m![KvHeads, { Symbol<Groups<Self>> }, Head, { Symbol<Hidden<Self>> }]>()
            }
        };
        (
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, query),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.key.weight,
            ),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.value.weight,
            ),
        )
    }

    #[inline]
    fn stage_output(device: &mut Device, layer: &Self::Layer) -> Self::StagedOutput {
        let output = &layer.self_attn.output.weight;
        contramap::<Self::StagedOutput, { Transport::Tdma }, (), _>(device, output)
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
            let weights = {
                let weights = weights.affine.weight.view();
                unsafe {
                    weights.reshape::<Chip, m![Term, { Symbol<Intermediate<Self>> }, { Symbol<Hidden<Self>> }]>()
                }
            };
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, weights
                .tile::<
                    m![Term],
                    1,
                    m![Term = 1 # Term, { Symbol<Intermediate<Self>> }, { Symbol<Hidden<Self>> }],
                >(term)
                .tile::<
                    m![{ Symbol<Intermediate<Self>> } % ({ Symbol<<Of<C> as Config>::InterPart> }) / ({ Symbol<<Of<C> as Config>::InterTile> })],
                    1,
                    m![
                        Term = 1 # Term,
                        { Symbol<Intermediate<Self>> } / ({ Symbol<<Of<C> as Config>::InterPart> }),
                        { Symbol<Intermediate<Self>> } % ({ Symbol<<Of<C> as Config>::InterPart> }) / ({ Symbol<<Of<C> as Config>::InterTile> })
                            = 1 # ({ Symbol<<Of<C> as Config>::InterPart> } / ({ Symbol<<Of<C> as Config>::InterTile> })),
                        { Symbol<Intermediate<Self>> } % ({ Symbol<<Of<C> as Config>::InterTile> }),
                        { Symbol<Hidden<Self>> }
                    ],
                >(tile))
        };
        (term(0), term(1))
    }

    #[inline]
    fn stage_down(device: &mut Device, layer: &Self::Layer, tile: usize) -> Self::StagedDown {
        let (_, down) = layer.mlp.parts();
        contramap::<Self::StagedDown, { Transport::Tdma }, (), _>(device, down.affine
            .weight
            .view()
            .tile::<
                m![{ Symbol<Hidden<Self>> } % ({ Symbol<<Of<C> as Config>::DownPart> }) / ({ Symbol<<Of<C> as Config>::DownTile> })],
                1,
                m![
                    { Symbol<Hidden<Self>> } / ({ Symbol<<Of<C> as Config>::DownPart> }),
                    { Symbol<Hidden<Self>> } % ({ Symbol<<Of<C> as Config>::DownPart> }) / ({ Symbol<<Of<C> as Config>::DownTile> })
                        = 1 # ({ Symbol<<Of<C> as Config>::DownPart> } / ({ Symbol<<Of<C> as Config>::DownTile> })),
                    { Symbol<Hidden<Self>> } % ({ Symbol<<Of<C> as Config>::DownTile> }),
                    { Symbol<Intermediate<Self>> }
                ],
            >(tile))
    }
}

trait PlainMode {}
impl PlainMode for Few {}
impl PlainMode for Many {}

impl<const C: decoder::Config, H: HeadGain, M: PlainMode, const EPSILON: usize>
    Mode<Plain<C, H, EPSILON>> for M
where
    Of<C>: Config,
{
    type ReadyQuery = <Plain<C, H, EPSILON> as Spec>::StagedQuery;
    type ReadyKey = <Plain<C, H, EPSILON> as Spec>::StagedKey;
    type ReadyOutput = <Plain<C, H, EPSILON> as Spec>::StagedOutput;
    type ReadyGate = <Plain<C, H, EPSILON> as Spec>::StagedGate;
    type ReadyDown = <Plain<C, H, EPSILON> as Spec>::StagedDown;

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
        rows: &QueryTrf<Plain<C, H, EPSILON>, R>,
        weight: &Self::ReadyQuery,
        constants: &(),
        entry: usize,
    ) -> QProduct<Plain<C, H, EPSILON>, R> {
        Multiply::<QProduct<Plain<C, H, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_key<R: AxisName>(
        device: &mut Device,
        rows: &KeyTrf<Plain<C, H, EPSILON>, R>,
        weight: &Self::ReadyKey,
        constants: &(),
        entry: usize,
    ) -> KvStore<Plain<C, H, EPSILON>, R> {
        Multiply::<KvStore<Plain<C, H, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_output<R: AxisName>(
        device: &mut Device,
        rows: &OutputTrf<Plain<C, H, EPSILON>, R>,
        weight: &Self::ReadyOutput,
        constants: &(),
        entry: usize,
    ) -> Projected<Plain<C, H, EPSILON>, R> {
        Multiply::<Projected<Plain<C, H, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_gate<R: AxisName>(
        device: &mut Device,
        rows: &GateTrf<Plain<C, H, EPSILON>, R>,
        weight: &Self::ReadyGate,
        constants: &(),
        entry: usize,
    ) -> MlpOut<Plain<C, H, EPSILON>, R> {
        Multiply::<MlpOut<Plain<C, H, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_down<R: AxisName>(
        device: &mut Device,
        rows: &DownTrf<Plain<C, H, EPSILON>, R>,
        weight: &Self::ReadyDown,
        constants: &(),
        entry: usize,
    ) -> Lowered<Plain<C, H, EPSILON>, R> {
        Multiply::<Lowered<Plain<C, H, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }
}

/// The layers `Dense<C, H, EPSILON>` of a launch, stacked leaf by leaf.
type Layers<const C: decoder::Config, H, const DEPTH: usize, const EPSILON: usize> =
    <Dense<C, H, EPSILON> as Transfer>::In<(Depth<DEPTH>, Dram)>;

/// The base model's normalized rows and the rows its launch returns.
type Outcome<'a, const C: decoder::Config> = (
    HbmTensor<bf16, Chip, Blocked<decoder::Hidden<C>, decoder::Capacity>>,
    &'a Selected<decoder::Capacity>,
);

/// Runs a BF16 base model through its dense layer stack.
#[inline]
fn run<
    'i,
    'a,
    's,
    'b,
    const C: decoder::Config,
    H: HeadGain,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    base: &decoder::Base<C, Dense<C, H, EPSILON>, DEPTH, EPSILON>,
    args: (
        &'i mut decoder::Input<'a, C>,
        decoder::Body<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    ),
) -> Outcome<'a, C>
where
    Of<C>: Config,
{
    serve::run_body::<Of<C>, Layers<C, H, DEPTH, EPSILON>, DEPTH, EPSILON>(
        device,
        (&base.body, &base.rotary_emb),
        args,
        |device, stack, hidden, launch| {
            super::layer::forward::<Plain<C, H, EPSILON>, DEPTH, EPSILON>(
                device, stack, hidden, launch,
            )
        },
    )
}

impl<
    'i,
    'a,
    's,
    'b,
    const C: decoder::Config,
    H: HeadGain,
    const DEPTH: usize,
    const EPSILON: usize,
    const TIED: bool,
>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<decoder::Model<C, Dense<C, H, EPSILON>, DEPTH, EPSILON, TIED>>
where
    Of<C>: Config,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let (rows, selected) = run(device, &self.0.model, (input, body));
        self.0.lm_head.read(device, &rows, selected, output);
    }
}

impl<
    'i,
    'a,
    's,
    'b,
    const C: decoder::Config,
    H: HeadGain,
    const DEPTH: usize,
    const EPSILON: usize,
>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Values<C>>,
    )> for Scheduled<decoder::Base<C, Dense<C, H, EPSILON>, DEPTH, EPSILON>>
where
    Of<C>: Config,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Values<C>>,
        ),
    ) {
        let (rows, selected) = run(device, &self.0, (input, body));
        selected.hidden(device, &rows, output);
    }
}

impl<
    'i,
    'a,
    's,
    'b,
    const C: decoder::Config,
    H: HeadGain,
    const DEPTH: usize,
    const EPSILON: usize,
>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Scores>,
    )> for Scheduled<decoder::Classifier<C, Dense<C, H, EPSILON>, DEPTH, EPSILON>>
where
    Of<C>: Config,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Scores>,
        ),
    ) {
        let (rows, selected) = run(device, &self.0.model, (input, body));
        self.0.score.read(device, &rows, selected, output);
    }
}
