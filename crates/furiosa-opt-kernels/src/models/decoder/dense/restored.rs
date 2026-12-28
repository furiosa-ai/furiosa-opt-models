//! NVFP4 weights, stored a weight tile of a slice at a time: codes and block scales reach DM as
//! stored, and `Main` restores a tile to BF16 before it is multiplied.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::layer::Kind;
use super::layer::rows::{
    DownTrf, GateTrf, KeyTrf, KvStore, Lowered, MlpOut, OutputTrf, Projected, QProduct, QueryTrf,
};
use super::{
    ClInter, ClO, ClQ, DownE, DownWS, Few, GateE, GateS, Groups, HeadGainDm, Hidden, Intermediate,
    KeyE, KeyS, Many, Mode, Multiply, OutputE, OutputS, QWidth, QueryE, QueryS, Spec,
};
use crate::Module;
use crate::models::decoder::{
    self, Decode,
    catalog::{self, Geometry, Head, KvHeads},
    form, qwen3,
    serve::{HiddenHbm, SCALE},
};
use crate::modules::attention::{Attention, KeyValue, Positioned, Projection};
use crate::modules::feedforward::glu::Glu;
use crate::modules::generic::Named;
use crate::modules::language;
use crate::modules::transformer::PreNorm;
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::Multiply as ElemMul;
use crate::ops::functional::attention::full;
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::dot::blocks::ContractBlocks;
use crate::ops::functional::linear::nvfp4::tiled;
use crate::ops::functional::linear::restore::Restore;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::method::Sub;
use crate::ops::primitives::{Contramap, Ordered, Packets};
use crate::tensor::{
    Weight,
    map::ConstMapping,
    memory::{Depth, Hbm, Layered, Memory, StackedMemory, StackedTensor},
    parallel::Chip,
    quant::{BlockScaled, nvfp4::W4A16},
    scalar::F32,
};

axes![Kinds = 8, Entry = 256];

/// A projection's codes and block scales in HBM: each slice's weight tiles in turn.
pub type Stored<I, O, C, S, T, E, B, X> =
    tiled::Weights<I, O, m![{ C }, { S }, { T }, { E }], m![{ C }, { S }, { T }, { B }], X>;

/// A weight tile whose transfer is queued.
pub struct Staged<C: M, S: M, E: M, B: M> {
    codes: DmTensor<f4e2m1, Chip, C, S, E>,
    scales: DmTensor<f8e4m3, Chip, C, S, B>,
}

/// Every projection's tensor scale of every layer in every slice: a launch lands them once, as
/// a transfer into every slice takes as long for one scale as for a layer's weight tile.
pub type Constants = DmTensor<f32, Chip, m![2], m![256], m![Entry, 1 # 8]>;

/// A value repeated over one packet.
type OfValue = Packets<m![1], m![1 # 8]>;

/// Configuration for a restored-NVFP4 decoder over the shared dense schedule.
pub trait Config<const EPSILON: usize>: Sized + 'static {
    type Size: Geometry + Decode + 'static;
    type KvWidth: AxisName;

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
    type OutputIn: ConstMapping + Count + 'static;
    type MlpIn: ConstMapping + Count + 'static;
    type DownIn: ConstMapping + Count + 'static;
    type HeadsPad: ConstMapping + Count + 'static;
    type OutputPad: ConstMapping + Count + 'static;
    type GatePad: ConstMapping + Count + 'static;
}

/// [`Spec`] adapter for an NVFP4 decoder implementing [`Config`].
pub struct Restored<C, const EPSILON: usize>(PhantomData<fn() -> C>);

pub type QueryB<C, const E: usize> = m![
    { <Restored<C, E> as Spec>::QueryOut },
    { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::HeadsIn }) / 16
];
pub type KeyB<C, const E: usize> =
    m![Head, { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::HeadsIn }) / 16];
pub type OutputB<C, const E: usize> = m![
    { Symbol<Hidden<Restored<C, E>>> } % ({ Symbol<<C as Config<E>>::OPart> }),
    { Symbol<QWidth<Restored<C, E>>> } % ({ <C as Config<E>>::OutputIn }) / 16
];
pub type GateB<C, const E: usize> = m![
    { Symbol<Intermediate<Restored<C, E>>> } % ({ Symbol<<C as Config<E>>::InterTile> }),
    { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::MlpIn }) / 16
];
pub type DownB<C, const E: usize> = m![
    { Symbol<Hidden<Restored<C, E>>> } % ({ Symbol<<C as Config<E>>::DownTile> }),
    { Symbol<Intermediate<Restored<C, E>>> } % ({ <C as Config<E>>::DownIn }) / 16
];
type GateTiles<C, const E: usize> = m![
    { Symbol<Intermediate<Restored<C, E>>> } % ({ Symbol<<C as Config<E>>::InterPart> })
        / ({ Symbol<<C as Config<E>>::InterTile> })
];
type DownTiles<C, const E: usize> = m![
    { Symbol<Hidden<Restored<C, E>>> } % ({ Symbol<<C as Config<E>>::DownPart> })
        / ({ Symbol<<C as Config<E>>::DownTile> })
];

type QueryRowS<C, const E: usize> = m![
    1 # ({ <C as Config<E>>::HeadsPad }),
    { Symbol<QWidth<Restored<C, E>>> } % 2048 / 512,
    { Symbol<Hidden<Restored<C, E>>> } / ({ <C as Config<E>>::HeadsIn })
];
type QueryRowE<C, const E: usize> = m![
    { Symbol<QWidth<Restored<C, E>>> } % 512,
    { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::HeadsIn })
];
type QueryRowB<C, const E: usize> = m![
    { Symbol<QWidth<Restored<C, E>>> } % 512,
    { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::HeadsIn }) / 16
];
type KeyRowS<C, const E: usize> = m![
    1 # ({ <C as Config<E>>::HeadsPad }),
    { Symbol<<C as Config<E>>::KvWidth> } % 512 / 128,
    { Symbol<Hidden<Restored<C, E>>> } / ({ <C as Config<E>>::HeadsIn })
];
type KeyRowE<C, const E: usize> = m![
    { Symbol<<C as Config<E>>::KvWidth> } % 128,
    { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::HeadsIn })
];
type KeyRowB<C, const E: usize> = m![
    { Symbol<<C as Config<E>>::KvWidth> } % 128,
    { Symbol<Hidden<Restored<C, E>>> } % ({ <C as Config<E>>::HeadsIn }) / 16
];

pub type Query<C, const E: usize, X = Hbm> = Stored<
    Hidden<Restored<C, E>>,
    QWidth<Restored<C, E>>,
    m![{ Symbol<QWidth<Restored<C, E>>> } / 2048],
    QueryRowS<C, E>,
    m![1],
    QueryRowE<C, E>,
    QueryRowB<C, E>,
    X,
>;
pub type Key<C, const E: usize, X = Hbm> = Stored<
    Hidden<Restored<C, E>>,
    <C as Config<E>>::KvWidth,
    m![{ Symbol<<C as Config<E>>::KvWidth> } / 512],
    KeyRowS<C, E>,
    m![1],
    KeyRowE<C, E>,
    KeyRowB<C, E>,
    X,
>;
pub type Output<C, const E: usize, X = Hbm> = Stored<
    QWidth<Restored<C, E>>,
    Hidden<Restored<C, E>>,
    ClO<Restored<C, E>>,
    OutputS<Restored<C, E>>,
    m![1],
    OutputE<Restored<C, E>>,
    OutputB<C, E>,
    X,
>;
pub type Gate<C, const E: usize, X = Hbm> = Stored<
    Hidden<Restored<C, E>>,
    Intermediate<Restored<C, E>>,
    ClInter<Restored<C, E>>,
    GateS<Restored<C, E>>,
    GateTiles<C, E>,
    GateE<Restored<C, E>>,
    GateB<C, E>,
    X,
>;
pub type Down<C, const E: usize, X = Hbm> = Stored<
    Intermediate<Restored<C, E>>,
    Hidden<Restored<C, E>>,
    ClO<Restored<C, E>>,
    DownWS<Restored<C, E>>,
    DownTiles<C, E>,
    DownE<Restored<C, E>>,
    DownB<C, E>,
    X,
>;

pub type Norm<C, const E: usize, X = Hbm> = RmsNorm<
    Hidden<Restored<C, E>>,
    E,
    Chip,
    Weight<
        m![{ Symbol<Hidden<Restored<C, E>>> }],
        Chip,
        <X as Memory>::Tensor<bf16, Chip, m![{ Symbol<Hidden<Restored<C, E>>> }]>,
    >,
>;

pub type Qkv<C, const E: usize, X = Hbm> = Projection<
    Named<"q_proj", Query<C, E, X>>,
    Named<"k_proj", Key<C, E, X>>,
    Named<"v_proj", Key<C, E, X>>,
>;

pub type Layer<C, const E: usize, X = Hbm> = catalog::Qwen2Layer<
    Qkv<C, E, X>,
    Rotary<Head, Head, bf16>,
    Scatter,
    Gather,
    full::Attention<PhantomData<(KvHeads, Groups<Restored<C, E>>, Head)>, F32<SCALE>>,
    Named<"o_proj", Output<C, E, X>>,
    Glu<Gate<C, E, X>, Silu, Gate<C, E, X>, ElemMul, Down<C, E, X>>,
    Norm<C, E, X>,
    Add,
>;

pub type Stack<C, const L: usize, const E: usize> = Layer<C, E, Layered<L, Hbm>>;

pub type Catalog<C, const DEPTH: usize, const E: usize, X = Hbm> = language::Decoder<
    Named<
        "embed_tokens",
        Embedding<
            <<C as Config<E>>::Size as Geometry>::Vocabulary,
            <<C as Config<E>>::Size as Geometry>::Hidden,
            Chip,
            Weight<
                m![
                    { Symbol<<<C as Config<E>>::Size as Geometry>::Vocabulary> },
                    { Symbol<<<C as Config<E>>::Size as Geometry>::Hidden> }
                ],
                Chip,
                <X as Memory>::Tensor<
                    bf16,
                    Chip,
                    m![
                        { Symbol<<<C as Config<E>>::Size as Geometry>::Vocabulary> },
                        { Symbol<<<C as Config<E>>::Size as Geometry>::Hidden> }
                    ],
                >,
            >,
        >,
    >,
    Layer<C, E, Layered<DEPTH, X>>,
    Norm<C, E, X>,
    qwen3::LmHead<<C as Config<E>>::Size, X>,
>;

pub type Body<C, const DEPTH: usize, const E: usize, X = Hbm> = Catalog<C, DEPTH, E, X>::Body;

pub type Base<C, const DEPTH: usize, const E: usize> =
    decoder::Over<<C as Config<E>>::Size, Body<C, DEPTH, E, Hbm>, form::Nvfp4BlockScaled<W4A16>>;

/// The output projection's weights, which the attention before it loads into their place once its
/// last history read is in flight: the scores that follow need no transfer.
pub struct Guest<'l, C: Config<E>, const E: usize>(pub &'l Layer<C, E, Hbm>);

impl<C: Config<E>, const E: usize>
    Module<
        &mut Staged<
            ClO<Restored<C, E>>,
            OutputS<Restored<C, E>>,
            OutputE<Restored<C, E>>,
            OutputB<C, E>,
        >,
    > for Guest<'_, C, E>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        place: &mut Staged<
            ClO<Restored<C, E>>,
            OutputS<Restored<C, E>>,
            OutputE<Restored<C, E>>,
            OutputB<C, E>,
        >,
    ) {
        let weights = &self.0.self_attn.output.0;
        let codes = weights.weight.view();
        codes.to_dm_view(&mut device.tdma, place.codes.view_mut());
        let scales = weights.weight_scale.view();
        scales.to_dm_view(&mut device.tdma, place.scales.view_mut());
    }
}

impl<'a, Dst, Rows, C: M, S: M, E: M, B: M>
    Module<(&'a Rows, &'a Staged<C, S, E, B>, &'a Constants, usize)> for Multiply<Dst>
where
    ContractBlocks<Dst>: for<'w> Module<
            (
                &'w Rows,
                (
                    DmTensorView<'w, f4e2m1, Chip, C, S, E>,
                    DmTensorView<'w, f8e4m3, Chip, C, S, B>,
                    &'w DmTensor<f32, Chip, C, S, m![1 # 8]>,
                ),
            ),
            Output = Dst,
        >,
{
    type Output = Dst;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (rows, weight, constants, entry): (&'a Rows, &'a Staged<C, S, E, B>, &'a Constants, usize),
    ) -> Dst {
        let factor =
            Contramap::<DmTensor<f32, Chip, C, S, m![1 # 8]>, Ordered<OfValue, Sub>>::new()
                .forward(&mut *device, factor::<C, S>(constants, entry));
        let weight = (weight.codes.view(), weight.scales.view(), &factor);
        ContractBlocks::<Dst>::new().forward(device, (rows, weight))
    }
}

impl<C: Config<EPSILON>, const EPSILON: usize> Spec for Restored<C, EPSILON> {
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
    type KeysIn = C::HeadsIn;
    type OutputIn = C::OutputIn;
    type MlpIn = C::MlpIn;
    type DownIn = C::DownIn;
    type HeadsPad = C::HeadsPad;
    type KeysPad = C::HeadsPad;
    type OutputPad = C::OutputPad;
    type GatePad = C::GatePad;

    /// A slice multiplies every query head of a key head; their rows then part.
    type QuerySplit = m![KvHeads % 4];
    type QueryOut = m![{ Symbol<Groups<Self>> }, Head];
    type HeadRows = m![16];

    type Stack<const L: usize> = Stack<C, L, EPSILON>;
    type Layer = Layer<C, EPSILON, Hbm>;
    type Constants = Constants;
    type Apart<T> = PhantomData<T>;
    type HeadGain<S: M> = PhantomData<S>;

    type StagedQuery = Staged<ClQ, QueryS<Self>, QueryE<Self>, QueryB<C, EPSILON>>;
    type StagedKey = Staged<ClQ, KeyS<Self>, KeyE<Self>, KeyB<C, EPSILON>>;
    type StagedOutput = Staged<ClO<Self>, OutputS<Self>, OutputE<Self>, OutputB<C, EPSILON>>;
    type StagedGate = Staged<ClInter<Self>, GateS<Self>, GateE<Self>, GateB<C, EPSILON>>;
    type StagedDown = Staged<ClO<Self>, DownWS<Self>, DownE<Self>, DownB<C, EPSILON>>;

    type Guest<'l> = Guest<'l, C, EPSILON>;

    #[inline]
    fn layer<const L: usize>(stack: &Self::Stack<L>, index: usize) -> Self::Layer {
        slice_layer::<C, Hbm, L, EPSILON>(stack, index)
    }

    #[inline]
    fn constants<const L: usize>(device: &mut Device, stack: &Self::Stack<L>) -> Self::Constants {
        const { assert!(Kinds::SIZE * L == Entry::SIZE) };
        type Held<const L: usize> =
            DmTensor<f32, Chip, m![2], m![256], m![Kinds, { Symbol<Depth<L>> }, 1 # 8]>;
        let mut held: Held<L> = DmTensor::new();
        let heads = &stack.self_attn.qkv.projection;
        let mut land = |kind: Kind, factors: &StackedTensor<f32, Chip, m![1 # 8], L>| {
            let place = held.view_mut().tile::<m![Kinds], 1, m![
                Kinds = 1 #{!} Kinds,
                { Symbol<Depth<L>> },
                1 # 8
            ]>(kind as usize);
            factors.layers().view().to_dm_view(&mut device.tdma, place);
        };
        land(Kind::Query, &heads.query.0.contract.output);
        land(Kind::Key, &heads.key.0.contract.output);
        land(Kind::Value, &heads.value.0.contract.output);
        land(Kind::Output, &stack.self_attn.output.0.contract.output);
        land(Kind::Gate, &stack.mlp.gate_proj.contract.output);
        land(Kind::Up, &stack.mlp.up_proj.contract.output);
        land(Kind::Down, &stack.mlp.down_proj.contract.output);
        // SAFETY: a kind's layers in turn are its entries.
        unsafe { held.reshape() }
    }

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
        Staged {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
        }
    }

    #[inline]
    fn head_gains<Q: M, K: M>(_: &mut Device, _: &Self::Layer) -> (PhantomData<Q>, PhantomData<K>) {
        (PhantomData, PhantomData)
    }

    #[inline]
    fn normalize_head<T, S: M, const E: usize>(_: &mut Device, rows: T, _: &PhantomData<S>) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        rows
    }

    #[inline]
    fn apart<T>(_: &mut Device, _: impl FnOnce(&mut Device) -> T) -> PhantomData<T> {
        PhantomData
    }

    #[inline]
    fn apart_from<T, U>(
        _: &mut Device,
        _: &PhantomData<T>,
        _: impl FnOnce(&mut Device, &T) -> U,
    ) -> PhantomData<U> {
        PhantomData
    }

    #[inline]
    fn key_register<'a, R: AxisName>(
        query: &'a QueryTrf<Self, R>,
        _: &'a PhantomData<KeyTrf<Self, R>>,
    ) -> &'a KeyTrf<Self, R> {
        query
    }

    #[inline]
    fn split_heads<S: M, E: M, T: M, F: M>(
        device: &mut Device,
        heads: DmTensor<bf16, Chip, ClQ, S, E>,
    ) -> DmTensor<bf16, Chip, ClQ, T, F> {
        heads.to_dm(&mut device.tdma)
    }

    #[inline]
    fn stage_heads(
        device: &mut Device,
        layer: &Self::Layer,
    ) -> (Self::StagedQuery, Self::StagedKey, Self::StagedKey) {
        let heads = &layer.self_attn.qkv.projection;
        (
            stage(device, &heads.query.0, 0),
            stage(device, &heads.key.0, 0),
            stage(device, &heads.value.0, 0),
        )
    }

    #[inline]
    fn stage_output(device: &mut Device, layer: &Self::Layer) -> Self::StagedOutput {
        stage(device, &layer.self_attn.output.0, 0)
    }

    #[inline]
    fn stage_gate_up(
        device: &mut Device,
        layer: &Self::Layer,
        tile: usize,
    ) -> (Self::StagedGate, Self::StagedGate) {
        (
            stage(device, &layer.mlp.gate_proj, tile),
            stage(device, &layer.mlp.up_proj, tile),
        )
    }

    #[inline]
    fn stage_down(device: &mut Device, layer: &Self::Layer, tile: usize) -> Self::StagedDown {
        stage(device, &layer.mlp.down_proj, tile)
    }
}

impl<C: Config<EPSILON>, const EPSILON: usize> Mode<Restored<C, EPSILON>> for Few {
    type ReadyQuery = <Restored<C, EPSILON> as Spec>::StagedQuery;
    type ReadyKey = <Restored<C, EPSILON> as Spec>::StagedKey;
    type ReadyOutput = <Restored<C, EPSILON> as Spec>::StagedOutput;
    type ReadyGate = <Restored<C, EPSILON> as Spec>::StagedGate;
    type ReadyDown = <Restored<C, EPSILON> as Spec>::StagedDown;

    #[inline]
    fn ready_query(
        _: &mut Device,
        _: &Constants,
        _: usize,
        w: Self::ReadyQuery,
    ) -> Self::ReadyQuery {
        w
    }
    #[inline]
    fn ready_key(_: &mut Device, _: &Constants, _: usize, w: Self::ReadyKey) -> Self::ReadyKey {
        w
    }
    #[inline]
    fn ready_output(
        _: &mut Device,
        _: &Constants,
        _: usize,
        w: Self::ReadyOutput,
    ) -> Self::ReadyOutput {
        w
    }
    #[inline]
    fn ready_gate(_: &mut Device, _: &Constants, _: usize, w: Self::ReadyGate) -> Self::ReadyGate {
        w
    }
    #[inline]
    fn ready_down(_: &mut Device, _: &Constants, _: usize, w: Self::ReadyDown) -> Self::ReadyDown {
        w
    }

    #[inline]
    fn mul_query<R: AxisName>(
        device: &mut Device,
        rows: &QueryTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyQuery,
        constants: &Constants,
        entry: usize,
    ) -> QProduct<Restored<C, EPSILON>, R> {
        Multiply::<QProduct<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_key<R: AxisName>(
        device: &mut Device,
        rows: &KeyTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyKey,
        constants: &Constants,
        entry: usize,
    ) -> KvStore<Restored<C, EPSILON>, R> {
        Multiply::<KvStore<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_output<R: AxisName>(
        device: &mut Device,
        rows: &OutputTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyOutput,
        constants: &Constants,
        entry: usize,
    ) -> Projected<Restored<C, EPSILON>, R> {
        Multiply::<Projected<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_gate<R: AxisName>(
        device: &mut Device,
        rows: &GateTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyGate,
        constants: &Constants,
        entry: usize,
    ) -> MlpOut<Restored<C, EPSILON>, R> {
        Multiply::<MlpOut<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_down<R: AxisName>(
        device: &mut Device,
        rows: &DownTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyDown,
        constants: &Constants,
        entry: usize,
    ) -> Lowered<Restored<C, EPSILON>, R> {
        Multiply::<Lowered<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }
}

impl<C: Config<EPSILON>, const EPSILON: usize> Mode<Restored<C, EPSILON>> for Many {
    type ReadyQuery =
        DmTensor<bf16, Chip, ClQ, QueryS<Restored<C, EPSILON>>, QueryE<Restored<C, EPSILON>>>;
    type ReadyKey =
        DmTensor<bf16, Chip, ClQ, KeyS<Restored<C, EPSILON>>, KeyE<Restored<C, EPSILON>>>;
    type ReadyOutput = DmTensor<
        bf16,
        Chip,
        ClO<Restored<C, EPSILON>>,
        OutputS<Restored<C, EPSILON>>,
        OutputE<Restored<C, EPSILON>>,
    >;
    type ReadyGate = DmTensor<
        bf16,
        Chip,
        ClInter<Restored<C, EPSILON>>,
        GateS<Restored<C, EPSILON>>,
        GateE<Restored<C, EPSILON>>,
    >;
    type ReadyDown = DmTensor<
        bf16,
        Chip,
        ClO<Restored<C, EPSILON>>,
        DownWS<Restored<C, EPSILON>>,
        DownE<Restored<C, EPSILON>>,
    >;

    #[inline]
    fn ready_query(
        device: &mut Device,
        constants: &Constants,
        entry: usize,
        weight: <Restored<C, EPSILON> as Spec>::StagedQuery,
    ) -> Self::ReadyQuery {
        restore(device, constants, entry, weight)
    }

    #[inline]
    fn ready_key(
        device: &mut Device,
        constants: &Constants,
        entry: usize,
        weight: <Restored<C, EPSILON> as Spec>::StagedKey,
    ) -> Self::ReadyKey {
        restore(device, constants, entry, weight)
    }

    #[inline]
    fn ready_output(
        device: &mut Device,
        constants: &Constants,
        entry: usize,
        weight: <Restored<C, EPSILON> as Spec>::StagedOutput,
    ) -> Self::ReadyOutput {
        restore(device, constants, entry, weight)
    }

    #[inline]
    fn ready_gate(
        device: &mut Device,
        constants: &Constants,
        entry: usize,
        weight: <Restored<C, EPSILON> as Spec>::StagedGate,
    ) -> Self::ReadyGate {
        restore(device, constants, entry, weight)
    }

    #[inline]
    fn ready_down(
        device: &mut Device,
        constants: &Constants,
        entry: usize,
        weight: <Restored<C, EPSILON> as Spec>::StagedDown,
    ) -> Self::ReadyDown {
        restore(device, constants, entry, weight)
    }

    #[inline]
    fn mul_query<R: AxisName>(
        device: &mut Device,
        rows: &QueryTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyQuery,
        constants: &Constants,
        entry: usize,
    ) -> QProduct<Restored<C, EPSILON>, R> {
        Multiply::<QProduct<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_key<R: AxisName>(
        device: &mut Device,
        rows: &KeyTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyKey,
        constants: &Constants,
        entry: usize,
    ) -> KvStore<Restored<C, EPSILON>, R> {
        Multiply::<KvStore<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_output<R: AxisName>(
        device: &mut Device,
        rows: &OutputTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyOutput,
        constants: &Constants,
        entry: usize,
    ) -> Projected<Restored<C, EPSILON>, R> {
        Multiply::<Projected<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_gate<R: AxisName>(
        device: &mut Device,
        rows: &GateTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyGate,
        constants: &Constants,
        entry: usize,
    ) -> MlpOut<Restored<C, EPSILON>, R> {
        Multiply::<MlpOut<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }

    #[inline]
    fn mul_down<R: AxisName>(
        device: &mut Device,
        rows: &DownTrf<Restored<C, EPSILON>, R>,
        weight: &Self::ReadyDown,
        constants: &Constants,
        entry: usize,
    ) -> Lowered<Restored<C, EPSILON>, R> {
        Multiply::<Lowered<Restored<C, EPSILON>, R>>::new()
            .forward(device, (rows, weight, constants, entry))
    }
}

/// Runs a restored-NVFP4 causal LM through its dense layer stack.
#[inline]
pub fn forward_lm<'i, 'a, 's, 'b, C: Config<EPSILON>, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    model: &catalog::ForCausalLM<
        C::Size,
        Base<C, DEPTH, EPSILON>,
        qwen3::LmHead<C::Size, Hbm>,
        form::Nvfp4BlockScaled<W4A16>,
    >,
    (input, (body, tokens)): (
        &'i mut decoder::Input<'a, C::Size>,
        decoder::State<'s, C::Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    ),
) {
    let (head, selected) = decoder::serve::run_body::<
        C::Size,
        Stack<C, DEPTH, EPSILON>,
        form::Nvfp4BlockScaled<W4A16>,
        DEPTH,
        EPSILON,
    >(
        device,
        &model.model,
        (input, body),
        super::layer::forward::<Restored<C, EPSILON>, DEPTH, EPSILON>,
    );
    model.lm_head.read(device, &head, selected, tokens);
}

/// Runs a restored-NVFP4 layer stack alone.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn run_layers<C: Config<EPSILON>, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &Stack<C, DEPTH, EPSILON>,
    rows: &crate::tensor::scalar::Value,
    input: &HiddenHbm<C::Size>,
    rotation: &crate::ops::functional::rotary::Rotation<Head, Chip, decoder::Capacity<C::Size>>,
    blocks: &mut crate::tensor::cache::Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![{ Symbol<<C::Size as Decode>::Reach> }]>,
    work: &decoder::serve::Work<C::Size>,
) -> HiddenHbm<C::Size> {
    decoder::serve::run_layers::<C::Size, Stack<C, DEPTH, EPSILON>, DEPTH>(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        super::layer::forward::<Restored<C, EPSILON>, DEPTH, EPSILON>,
    )
}

#[inline]
fn restore<C: M, S: M, E: M + 'static, B: M>(
    device: &mut Device,
    constants: &Constants,
    entry: usize,
    weight: Staged<C, S, E, B>,
) -> DmTensor<bf16, Chip, C, S, E> {
    let factor = Contramap::<VrfTensor<f32, Chip, C, S, m![1 # 8]>, Ordered<OfValue, Sub>>::new()
        .forward(&mut *device, factor::<C, S>(constants, entry));
    Restore::<DmTensor<bf16, Chip, C, S, E>>::new().forward(
        device,
        ((weight.codes.view(), weight.scales.view()), &factor),
    )
}

/// Queues weight tile `tile` of `weights`, whose slices `S` names as the contraction does.
#[inline]
fn stage<I, O, HC, HS, HE, HB, C, S, T, E, B>(
    device: &mut Device,
    weights: &Stored<I, O, HC, HS, T, HE, HB, Hbm>,
    tile: usize,
) -> Staged<C, S, E, B>
where
    I: AxisName,
    O: AxisName,
    HC: M + 'static,
    HS: M + 'static,
    HE: M + 'static,
    HB: M + 'static,
    C: M,
    S: M,
    T: M + Count + 'static,
    E: M,
    B: M,
{
    // SAFETY: the contraction's names of a slice's weights follow the stored order.
    let (codes, scales) = unsafe {
        let (codes, scales) = (weights.weight.view(), weights.weight_scale.view());
        (
            codes.reshape::<Chip, m![{ C }, { S }, { T }, { E }]>(),
            scales.reshape::<Chip, m![{ C }, { S }, { T }, { B }]>(),
        )
    };
    Staged {
        codes: codes
            .tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { E }]>(tile)
            .to_dm(&mut device.tdma),
        scales: scales
            .tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { B }]>(tile)
            .to_dm(&mut device.tdma),
    }
}

/// The tensor scale `entry` in every slice of a projection.
#[inline]
fn factor<C: M, S: M>(
    constants: &Constants,
    entry: usize,
) -> DmTensorView<'_, f32, Chip, C, S, m![Entry = 1 # Entry, 1 # 8]> {
    // SAFETY: every slice holds every scale.
    let factors = unsafe { constants.view().reshape::<Chip, C, S, m![Entry, 1 # 8]>() };
    factors.tile::<m![Entry], 1, m![Entry = 1 # Entry, 1 # 8]>(entry)
}

#[inline]
fn slice_weights<
    I: AxisName,
    O: AxisName,
    W: M + 'static,
    B: M + 'static,
    X: StackedMemory,
    const N: usize,
>(
    from: &tiled::Weights<I, O, W, B, Layered<N, X>>,
    index: usize,
) -> tiled::Weights<I, O, W, B, Hbm> {
    BlockScaled::new(
        X::slice(&from.weight, index),
        X::slice(&from.weight_scale, index),
        tiled::Scales {
            output: X::slice(&from.contract.output, index),
        },
    )
}

#[inline]
fn slice_layer<C: Config<E>, X: StackedMemory, const N: usize, const E: usize>(
    stack: &Layer<C, E, Layered<N, X>>,
    index: usize,
) -> Layer<C, E, Hbm> {
    let slice_norm = |norm: &Norm<C, E, Layered<N, X>>| {
        RmsNorm::new(Weight::new(X::slice(&norm.weight.tensor, index)))
    };
    let attn = &stack.self_attn;
    let qkv = &attn.qkv.projection;
    let projection = Projection {
        query: Named(slice_weights(&qkv.query.0, index)),
        key: Named(slice_weights(&qkv.key.0, index)),
        value: Named(slice_weights(&qkv.value.0, index)),
    };
    let self_attn = Attention {
        qkv: Positioned {
            projection,
            positions: Rotary::new(),
        },
        cache: KeyValue {
            write: Scatter,
            read: Gather,
        },
        attend: full::Attention::default(),
        output: Named(slice_weights(&attn.output.0, index)),
    };
    let mlp = Glu {
        gate_proj: slice_weights(&stack.mlp.gate_proj, index),
        activation: Silu,
        up_proj: slice_weights(&stack.mlp.up_proj, index),
        multiply: ElemMul,
        down_proj: slice_weights(&stack.mlp.down_proj, index),
    };
    PreNorm {
        input_layernorm: slice_norm(&stack.input_layernorm),
        self_attn,
        attention_add: Add,
        post_attention_layernorm: slice_norm(&stack.post_attention_layernorm),
        mlp,
        mlp_add: Add,
    }
}
