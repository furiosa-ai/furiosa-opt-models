//! Real-leaf schedule adapters for the MiniMax H3 4-chip joint transformer block.

use std::borrow::Borrow;
use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Named;
use crate::models::diffusion::minimax_h3::{
    denoiser,
    embeddings::{Chips, EPSILON, Time, Width},
    joint::Context,
    packing::{PARTS, ROW_BLOCK},
    request::{BlockCall, Prefix, Transfers},
    transformer::{self, Attended, Expanded, Heads, LiveNormalizedQkv, Rotated, SCALE},
};
use crate::modules::attention::{Full, NormalizedQkv};
use crate::modules::parallel::{Exchanged, Gathered};
use crate::ops::attention::{
    Attention, flash,
    full::{self, HeadNorm, QkvSource},
};
use crate::ops::collective::{AllGather, Exchange, GatherTile, InTiles, Pieces, Tiled};
use crate::ops::index::packed::{self, SpanPlan, Table, Timestep};
use crate::ops::linear::Linear;
use crate::ops::rotary::{Rotary, Rotation};
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::axis::Rows;
use crate::tensor::form::grouped::{Grouped, Layout};
use crate::tensor::live::{BlockPrefix, Extents, Live, PrefixPlan};
use crate::tensor::memory::Hbm;
use crate::tensor::parallel::{Parallel, Parallelism as Placement, Part, Shard};
use crate::tensor::scalar::F32;
use crate::{Module, Op};

axes![Spans = 20];

pub type LocalRows = Rows<10496>;
pub type JoinedRows = Pieces<LocalRows, PARTS>;
pub type JointHidden = Live<Local<LocalRows, Width>, LocalRows>;
pub type Condition = HbmTensor<f32, Chips, m![Timestep, Time]>;

type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
type ExchangeSplit<R, W, const N: usize> =
    HbmTensor<bf16, ChipMap<N>, m![{ Symbol<Pieces<R, N>> }, { Symbol<Part<W, N>> }]>;
type ExchangeLocal<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;
type Local<R, W> = HbmTensor<bf16, Chips, m![R, W]>;
type Joined<R> = Pieces<R, PARTS>;
type Split<R, A> = Local<Joined<R>, Part<A, PARTS>>;
type FlashQueries<R, A> = flash::Queries<Joined<R>, flash::HeadPairs<Part<A, PARTS>>, Chips>;
type FlashTokens<K, A> = flash::Tokens<K, flash::HeadPairs<Part<A, PARTS>>, Chips>;
type PackedQkv<R, K, A> = (
    Live<FlashQueries<R, A>, Joined<R>>,
    FlashTokens<K, A>,
    FlashTokens<K, A>,
);
type RawQkv<R, K, A> = Live<(Split<R, A>, Split<R, A>, FlashTokens<K, A>), Joined<R>>;
type NormSlot<W> = (Table<W, Chips>, Table<W, Chips>);
type GateSlot<W> = Table<W, Chips>;
type ModulationOut = (
    (NormSlot<Width>, GateSlot<Width>),
    (NormSlot<Width>, GateSlot<Width>),
);
type JointBlockRef<'a, 'w> = &'a denoiser::Block<&'w Hbm>;
type SpanHidden<R, W, C> = Live<packed::Rows<R, W, C>, R>;
type GateUpLive = Live<Local<LocalRows, crate::ops::swiglu::GateUp<Expanded>>, LocalRows>;
type ExpandedLive = Live<Local<LocalRows, Expanded>, LocalRows>;

/// A borrowed [`Exchanged`] call for the fixed extent list `G` and runtime compact work.
pub struct ExchangedPrefix<'a, L, G, const N: usize> {
    operation: &'a L,
    work: PhantomData<G>,
}

impl<'a, L, G: Extents, const N: usize> ExchangedPrefix<'a, L, G, N>
where
    Parallel<N>: Placement,
{
    pub fn new(exchanged: &'a Exchanged<L, Parallel<N>>) -> Self {
        Self {
            operation: &exchanged.operation,
            work: PhantomData,
        }
    }
}

impl<I, L, G, const N: usize> !crate::Op<I> for ExchangedPrefix<'_, L, G, N> {}

impl<'i, 'p, R: AxisName, W: AxisName, G: Extents, L, E, State, O, const N: usize>
    Module<&'p PrefixPlan<&'i ExchangeSplit<R, W, N>, R, G, Rows<256>>, E, State>
    for ExchangedPrefix<'_, L, G, N>
where
    Parallel<N>: Placement,
    L: for<'x, 'v> Module<
            &'v BlockPrefix<&'x ExchangeLocal<R, W, N>, R, Rows<256>>,
            E,
            State,
            Output = Live<O, R>,
        >,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: State,
        input: &'p PrefixPlan<&'i ExchangeSplit<R, W, N>, R, G, Rows<256>>,
    ) -> Self::Output {
        let mut exchanged = ExchangeLocal::<R, W, N>::new();
        Exchange::<Parallel<N>>::default().write_prefix::<bf16, R, W, G, Rows<256>>(
            device,
            input,
            &mut exchanged,
        );
        self.operation
            .forward(device, env, state, &input.prefix().with(&exchanged))
    }
}

/// A numerical child's borrowed view holding the decoded span plan for one call.
pub struct BoundSpans<'m, 'p, M, R, const EDGE: usize, const TABLE_ROWS: [usize; 3]> {
    pub module: &'m M,
    pub plan: &'p SpanPlan<R, EDGE, TABLE_ROWS>,
}

impl<I, M, R, const EDGE: usize, const TABLE_ROWS: [usize; 3]> !crate::Op<I>
    for BoundSpans<'_, '_, M, R, EDGE, TABLE_ROWS>
{
}

impl<
    'p,
    R: AxisName,
    W: AxisName,
    C: M,
    N,
    Modulation,
    Env,
    const EDGE: usize,
    const TABLE_ROWS: [usize; 3],
> Module<(&SpanHidden<R, W, C>, &Modulation), Env, &mut ()>
    for BoundSpans<'_, 'p, N, R, EDGE, TABLE_ROWS>
where
    N: for<'x, 'm, 's> Module<
            (
                &'x packed::Rows<R, W, C>,
                &'m Modulation,
                &'p SpanPlan<R, EDGE, TABLE_ROWS>,
            ),
            (),
            &'s mut (),
            Output = SpanHidden<R, W, C>,
        >,
{
    type Output = SpanHidden<R, W, C>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut (),
        (input, modulation): (&SpanHidden<R, W, C>, &Modulation),
    ) -> Self::Output {
        self.module
            .forward(device, (), state, (input.value(), modulation, self.plan))
    }
}

impl<
    'p,
    R: AxisName,
    W: AxisName,
    C: M,
    G,
    Gate,
    Env,
    const EDGE: usize,
    const TABLE_ROWS: [usize; 3],
> Module<(&SpanHidden<R, W, C>, &SpanHidden<R, W, C>, &Gate), Env, &mut ()>
    for BoundSpans<'_, 'p, G, R, EDGE, TABLE_ROWS>
where
    G: for<'x, 'b, 'g, 's> Module<
            (
                &'x packed::Rows<R, W, C>,
                &'b packed::Rows<R, W, C>,
                &'g Gate,
                &'p SpanPlan<R, EDGE, TABLE_ROWS>,
            ),
            (),
            &'s mut (),
            Output = SpanHidden<R, W, C>,
        >,
{
    type Output = SpanHidden<R, W, C>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut (),
        (input, branch, gate): (&SpanHidden<R, W, C>, &SpanHidden<R, W, C>, &Gate),
    ) -> Self::Output {
        self.module.forward(
            device,
            (),
            state,
            (input.value(), branch.value(), gate, self.plan),
        )
    }
}

/// Borrowed view of a MiniMax H3 joint block exposing its 12 real pipeline stages.
pub struct JointBlock<'a, 'w: 'a> {
    pub modulation: ModulationStage<'a, 'w>,
    pub norm1: NormStage<'a, 'w, 0>,
    pub qkv_proj: QkvStage<'a, 'w>,
    pub rotary_pack: RotaryPackStage<'a, 'w>,
    pub attend: FlashStage<'a, 'w>,
    pub out_proj: OutStage<'a, 'w>,
    pub gated_add1: GateStage<'a, 0>,
    pub norm2: NormStage<'a, 'w, 1>,
    pub fc1: Fc1Stage<'a, 'w>,
    pub act: ActStage<'a, 'w>,
    pub fc2: Fc2Stage<'a, 'w>,
    pub gated_add2: GateStage<'a, 1>,
}

impl<'a, 'w: 'a> JointBlock<'a, 'w> {
    pub fn from_block(block: JointBlockRef<'a, 'w>) -> Self {
        Self {
            modulation: ModulationStage(block),
            norm1: NormStage(&block.0.norm.0),
            qkv_proj: QkvStage(block),
            rotary_pack: RotaryPackStage(block),
            attend: FlashStage(block),
            out_proj: OutStage(block),
            gated_add1: GateStage(&block.0.gate),
            norm2: NormStage(&block.0.feedforward_norm.0),
            fc1: Fc1Stage(block),
            act: ActStage(block),
            fc2: Fc2Stage(block),
            gated_add2: GateStage(&block.0.gate),
        }
    }
}

/// Request readers and runtime state passed to `minimax_h3_joint_step`.
pub struct JointState<'c, 'a> {
    pub call: &'c BlockCall<'a, LocalRows, Spans>,
    pub rotation: &'c Rotation<flash::Head, Chips, JoinedRows>,
    pub visible: &'c flash::Visible<Spans, Chips>,
    pub condition: &'c Condition,
}

pub struct ModulationStage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct NormStage<'a, 'w: 'a, const SLOT: usize>(&'a transformer::AdaptiveNorm<Width, &'w Hbm>);
pub struct QkvStage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct RotaryPackStage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct FlashStage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct OutStage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct GateStage<'a, const SLOT: usize>(&'a crate::ops::pointwise::gated::Add);
pub struct Fc1Stage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct ActStage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);
pub struct Fc2Stage<'a, 'w: 'a>(JointBlockRef<'a, 'w>);

impl<'x, 's, 'c, 'a, E, X: Borrow<JointHidden>> Module<&'x X, E, &'s mut JointState<'c, 'a>>
    for ModulationStage<'_, '_>
{
    type Output = ModulationOut;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        _: &'x X,
    ) -> Self::Output {
        Module::forward(&self.0.0.modulation.0, device, (), &mut (), state.condition)
    }
}

impl<'x, 'm, 's, 'c, 'a, E, X: Borrow<JointHidden>, const SLOT: usize>
    Module<(&'x X, &'m ModulationOut), E, &'s mut JointState<'c, 'a>> for NormStage<'_, '_, SLOT>
{
    type Output = JointHidden;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        (input, modulation): (&'x X, &'m ModulationOut),
    ) -> Self::Output {
        let slot = if SLOT == 0 {
            &modulation.0.0
        } else {
            &modulation.1.0
        };
        Module::forward(
            self.0,
            device,
            (),
            &mut (),
            (input.borrow().value(), slot, state.call.spans()),
        )
    }
}

impl<'x, 's, 'c, 'a, E> Module<&'x JointHidden, E, &'s mut JointState<'c, 'a>>
    for QkvStage<'_, '_>
{
    type Output = RawQkv<LocalRows, Spans, Attended>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        input: &'x JointHidden,
    ) -> Self::Output {
        let gathered = Op::forward(
            &AllGather::<Parallel<PARTS>, transformer::GatherTiles>::default(),
            &mut *device,
            &state.call.prefix().with(input.value()),
        );
        self.0
            .0
            .attention
            .0
            .qkv
            .0
            .projection
            .0
            .operation
            .forward_packed_v(device, &gathered, state.call.keys())
    }
}

impl<'s, 'c, 'a, E> Module<RawQkv<LocalRows, Spans, Attended>, E, &'s mut JointState<'c, 'a>>
    for RotaryPackStage<'_, '_>
{
    type Output = PackedQkv<LocalRows, Spans, Attended>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        projected: RawQkv<LocalRows, Spans, Attended>,
    ) -> Self::Output {
        let rows = projected.with(());
        let (raw_query, raw_key, values) = projected.into_value();
        let mut query: Split<LocalRows, Attended> = HbmTensor::new();
        let mut key: Split<LocalRows, Attended> = HbmTensor::new();
        let mut keys: FlashTokens<Spans, Attended> = HbmTensor::new();
        let qkv = &self.0.0.attention.0.qkv.0;
        Rotary::<flash::Head, flash::Head, bf16, Chips>::new().norm_and_rotate_and_pack_live(
            device,
            rows.with((&raw_query, &raw_key)),
            (&qkv.query_norm.0, &qkv.key_norm.0),
            state.rotation,
            state.call.keys(),
            (&mut query, &mut key, &mut keys),
        );
        drop((raw_query, raw_key, key));
        // SAFETY: local attended width is pairs of consecutive 128-wide heads.
        let query: FlashQueries<LocalRows, Attended> = unsafe { query.reshape() };
        (rows.with(query), keys, values)
    }
}

impl<'q, 's, 'c, 'a, E>
    Module<&'q PackedQkv<LocalRows, Spans, Attended>, E, &'s mut JointState<'c, 'a>>
    for FlashStage<'_, '_>
{
    type Output = Split<LocalRows, Attended>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        (query, keys, values): &'q PackedQkv<LocalRows, Spans, Attended>,
    ) -> Self::Output {
        let attended = Op::forward(
            &self.0.0.attention.0.attend,
            device,
            (
                query.with(query.value()),
                keys,
                values,
                (state.visible, state.call.key_count()),
            ),
        );
        // SAFETY: inverse of the query pair view; every row's head pairs remain consecutive.
        unsafe { attended.into_value().reshape() }
    }
}

impl<'x, 's, 'c, 'a, E> Module<&'x Split<LocalRows, Attended>, E, &'s mut JointState<'c, 'a>>
    for OutStage<'_, '_>
{
    type Output = JointHidden;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        attended: &'x Split<LocalRows, Attended>,
    ) -> Self::Output {
        let input = state.call.prefix_plan().with(attended);
        ExchangedPrefix::<_, Transfers, PARTS>::new(&self.0.0.attention.0.output.0).forward(
            device,
            (),
            &mut (),
            &input,
        )
    }
}

impl<'x, 'b, 'g, 's, 'c, 'a, E, X: Borrow<JointHidden>, const SLOT: usize>
    Module<(&'x X, &'b JointHidden, &'g ModulationOut), E, &'s mut JointState<'c, 'a>>
    for GateStage<'_, SLOT>
{
    type Output = JointHidden;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        (hidden, branch, modulation): (&'x X, &'b JointHidden, &'g ModulationOut),
    ) -> Self::Output {
        let gate = if SLOT == 0 {
            &modulation.0.1
        } else {
            &modulation.1.1
        };
        Module::forward(
            self.0,
            device,
            (),
            &mut (),
            (
                hidden.borrow().value(),
                branch.value(),
                gate,
                state.call.spans(),
            ),
        )
    }
}

impl<'x, 's, 'c, 'a, E> Module<&'x JointHidden, E, &'s mut JointState<'c, 'a>>
    for Fc1Stage<'_, '_>
{
    type Output = GateUpLive;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        input: &'x JointHidden,
    ) -> Self::Output {
        Op::forward(
            &self.0.0.feedforward.0.0.0.0,
            device,
            &state.call.prefix().with(input.value()),
        )
    }
}

impl<'x, 's, 'c, 'a, E> Module<&'x GateUpLive, E, &'s mut JointState<'c, 'a>> for ActStage<'_, '_> {
    type Output = ExpandedLive;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        input: &'x GateUpLive,
    ) -> Self::Output {
        Op::forward(
            &self.0.0.feedforward.0.0.1.0,
            device,
            &state.call.prefix().with(input.value()),
        )
    }
}

impl<'x, 's, 'c, 'a, E> Module<&'x ExpandedLive, E, &'s mut JointState<'c, 'a>>
    for Fc2Stage<'_, '_>
{
    type Output = JointHidden;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut JointState<'c, 'a>,
        input: &'x ExpandedLive,
    ) -> Self::Output {
        Op::forward(
            &self.0.0.feedforward.0.0.1.1.0,
            device,
            &state.call.prefix().with(input.value()),
        )
    }
}

type FullJointAttention<
    QkvStorage,
    NormWeight,
    NormEps,
    A,
    W,
    OutStorage,
    const T: usize,
    const TILE_COUNT: usize,
    const HEAD: usize,
> = Full<
    LiveNormalizedQkv<
        NormalizedQkv<
            Named<
                "qkv_proj",
                Gathered<
                    full::Joined<
                        full::Projection<
                            Linear<
                                W,
                                full::Joint<Part<A, PARTS>>,
                                Chips,
                                Grouped<W, full::Joint<Part<A, PARTS>>, Chips, QkvStorage>,
                            >,
                            flash::Head,
                            Rotated,
                            { QkvSource::Sharded },
                        >,
                    >,
                    Parallel<PARTS>,
                    InTiles<T, TILE_COUNT, HEAD>,
                >,
            >,
            Named<"q_norm", HeadNorm<flash::Head, Chips, NormWeight, NormEps, EPSILON, Rotated>>,
            Named<"k_norm", HeadNorm<flash::Head, Chips, NormWeight, NormEps, EPSILON, Rotated>>,
        >,
    >,
    Attention<
        PhantomData<Heads<Part<A, PARTS>>>,
        F32<SCALE>,
        { Strategy::Items },
        { Flash::FixedBase },
    >,
    Named<
        "out_proj",
        Exchanged<Linear<A, W, Chips, Grouped<A, W, Chips, OutStorage>>, Parallel<PARTS>>,
    >,
>;

/// Generic 4-stage joint attention execution delegated from `models/diffusion/minimax_h3/joint.rs`.
pub fn forward_joint_attention<
    'i,
    'p,
    'e,
    'c,
    'a,
    's,
    R,
    K,
    W,
    A,
    QkvStorage,
    NormWeight,
    NormEps,
    OutStorage,
    const T: usize,
    const TILE_COUNT: usize,
    const HEAD: usize,
>(
    full: &FullJointAttention<
        QkvStorage,
        NormWeight,
        NormEps,
        A,
        W,
        OutStorage,
        T,
        TILE_COUNT,
        HEAD,
    >,
    device: &mut Device,
    (prefix, context): (&'p Prefix<R>, &'e Context<'c, 'a, R, K>),
    ((_, _, _), output_state): &'s mut (((), (), ()), ()),
    input: &'i Live<Local<R, W>, R>,
) -> Live<Local<R, W>, R>
where
    R: AxisName,
    K: AxisName,
    W: AxisName,
    A: AxisName,
    QkvStorage: Borrow<HbmTensor<bf16, Chips, Layout<W, full::Joint<Part<A, PARTS>>>>>,
    AllGather<Parallel<PARTS>, InTiles<T, TILE_COUNT, HEAD>>: for<'x, 'v> Op<
            &'v BlockPrefix<&'x Local<R, W>, R, Rows<ROW_BLOCK>>,
            Output = BlockPrefix<
                Tiled<GatherTile<bf16, PARTS, W, T>, Joined<R>, PARTS, T, TILE_COUNT, HEAD>,
                R,
                Rows<ROW_BLOCK>,
            >,
        >,
    NormWeight: Borrow<HbmTensor<f32, Chips, m![{ Symbol<flash::Head> }]>>,
    NormEps: Borrow<HbmTensor<f32, Chips, m![1]>>,
    OutStorage: Borrow<HbmTensor<bf16, Chips, Layout<A, W>>>,
{
    const {
        assert!(
            (PARTS * ROW_BLOCK).is_multiple_of(
                crate::ops::attention::full::heads::Block::<
                    Joined<R>,
                    Part<A, PARTS>,
                    flash::Head,
                >::SIZE
            )
        );
        assert!((PARTS * ROW_BLOCK).is_multiple_of(
            crate::ops::attention::full::heads::tiles::Strip::<Part<A, PARTS>, flash::Head>::SIZE
        ));
    }
    let gathered = Op::forward(
        &AllGather::<Parallel<PARTS>, InTiles<T, TILE_COUNT, HEAD>>::default(),
        &mut *device,
        &prefix.with(input.value()),
    );
    let projected = full.qkv.0.projection.0.operation.forward_packed_v(
        device,
        &gathered,
        context.call().keys(),
    );
    let rows = projected.with(());
    let (raw_query, raw_key, values) = projected.into_value();
    let mut query: Split<R, A> = HbmTensor::new();
    let mut key: Split<R, A> = HbmTensor::new();
    let mut keys: FlashTokens<K, A> = HbmTensor::new();
    Rotary::<flash::Head, flash::Head, bf16, Chips>::new().norm_and_rotate_and_pack_live(
        device,
        rows.with((&raw_query, &raw_key)),
        (&full.qkv.0.query_norm.0, &full.qkv.0.key_norm.0),
        context.rotation(),
        context.call().keys(),
        (&mut query, &mut key, &mut keys),
    );
    drop((raw_query, raw_key, key));
    // SAFETY: local attended width is pairs of consecutive 128-wide heads.
    let query: FlashQueries<R, A> = unsafe { query.reshape() };
    let attended = Op::forward(
        &full.attend,
        device,
        (
            rows.with(&query),
            &keys,
            &values,
            (context.visible(), context.call().key_count()),
        ),
    );
    // SAFETY: inverse of the query view above; every row's head pairs remain consecutive.
    let attended: Split<R, A> = unsafe { attended.into_value().reshape() };
    let input = context.call().prefix_plan().with(&attended);
    ExchangedPrefix::<_, Transfers, PARTS>::new(&full.output.0).forward(
        device,
        (),
        output_state,
        &input,
    )
}
