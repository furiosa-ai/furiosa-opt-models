//! A decoder whose contractions multiply BF16 weights: the layer [`layer`], the weight forms
//! [`affine`] and [`restored`], and the traits that parameterize both over a model's sizes.
//!
//! - Every function that only a device runs is `#[inline]`, or the crate would generate host code for it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::models::decoder::{
    self, Decode,
    catalog::{Geometry, Head, KvHeads},
};
use crate::ops::{
    functional::linear::dot::Contract,
    functional::normalization::RmsNorm,
    primitives::method::{Direct, Main},
};
use crate::tensor::map::ConstMapping;
use crate::tensor::parallel::Chip;

pub mod affine;
pub mod layer;
pub mod restored;

pub type Hidden<D> = <<D as Spec>::Size as Geometry>::Hidden;
pub type Intermediate<D> = <<D as Spec>::Size as Geometry>::Intermediate;
pub type Vocabulary<D> = <<D as Spec>::Size as Geometry>::Vocabulary;
pub type Groups<D> = <<D as Spec>::Size as Geometry>::Groups;
pub type QWidth<D> = <<D as Spec>::Size as Geometry>::Queries;
pub type Capacity<D> = decoder::Capacity<<D as Spec>::Size>;
pub type Reach<D> = <<D as Spec>::Size as Decode>::Reach;

pub type ClQ = m![KvHeads / 4];
pub type ClO<D> = m![{ Symbol<Hidden<D>> } / ({ Symbol<<D as Spec>::HiddenHalf> })];
pub type ClInter<D> = m![{ Symbol<Intermediate<D>> } / ({ Symbol<<D as Spec>::InterHalf> })];

pub type QueryS<D> = m![
    1 # ({ <D as Spec>::HeadsPad }),
    { <D as Spec>::QuerySplit },
    { Symbol<Hidden<D>> } / ({ <D as Spec>::HeadsIn })
];
pub type KeyS<D> = m![
    1 # ({ <D as Spec>::KeysPad }),
    KvHeads % 4,
    { Symbol<Hidden<D>> } / ({ <D as Spec>::KeysIn })
];
pub type QueryE<D> =
    m![{ <D as Spec>::QueryOut }, { Symbol<Hidden<D>> } % ({ <D as Spec>::HeadsIn })];
pub type KeyE<D> = m![Head, { Symbol<Hidden<D>> } % ({ <D as Spec>::KeysIn })];
pub type OutputS<D> = m![
    1 # ({ <D as Spec>::OutputPad }),
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::HiddenHalf> }) / ({ Symbol<<D as Spec>::OPart> }),
    { Symbol<QWidth<D>> } / ({ <D as Spec>::OutputIn })
];
pub type OutputE<D> = m![
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::OPart> }),
    { Symbol<QWidth<D>> } % ({ <D as Spec>::OutputIn })
];
pub type GateS<D> = m![
    1 # ({ <D as Spec>::GatePad }),
    { Symbol<Intermediate<D>> } % ({ Symbol<<D as Spec>::InterHalf> }) / ({ Symbol<<D as Spec>::InterPart> }),
    { Symbol<Hidden<D>> } / ({ <D as Spec>::MlpIn })
];
pub type GateE<D> = m![
    { Symbol<Intermediate<D>> } % ({ Symbol<<D as Spec>::InterTile> }),
    { Symbol<Hidden<D>> } % ({ <D as Spec>::MlpIn })
];
pub type DownWS<D> = m![
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::HiddenHalf> }) / ({ Symbol<<D as Spec>::DownPart> }),
    { Symbol<Intermediate<D>> } / ({ <D as Spec>::DownIn })
];
pub type DownE<D> = m![
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> }),
    { Symbol<Intermediate<D>> } % ({ <D as Spec>::DownIn })
];

pub type HeadGainDm<S> = DmTensor<bf16, Chip, ClQ, S, m![Head]>;

/// Few-row (`<= 8`) execution mode for single-tile layers.
pub struct Few;

/// Multi-group (`> 8`) execution mode for single-tile and tiled layers.
pub struct Many;

/// How a decoder's weights are prepared and multiplied in mode `Self` (`Few` or `Many`).
pub trait Mode<D: Spec> {
    type ReadyQuery;
    type ReadyKey;
    type ReadyOutput;
    type ReadyGate;
    type ReadyDown;

    fn ready_query(
        device: &mut Device,
        constants: &D::Constants,
        entry: usize,
        weight: D::StagedQuery,
    ) -> Self::ReadyQuery;

    fn ready_key(
        device: &mut Device,
        constants: &D::Constants,
        entry: usize,
        weight: D::StagedKey,
    ) -> Self::ReadyKey;

    fn ready_output(
        device: &mut Device,
        constants: &D::Constants,
        entry: usize,
        weight: D::StagedOutput,
    ) -> Self::ReadyOutput;

    fn ready_gate(
        device: &mut Device,
        constants: &D::Constants,
        entry: usize,
        weight: D::StagedGate,
    ) -> Self::ReadyGate;

    fn ready_down(
        device: &mut Device,
        constants: &D::Constants,
        entry: usize,
        weight: D::StagedDown,
    ) -> Self::ReadyDown;

    fn mul_query<R: AxisName>(
        device: &mut Device,
        rows: &layer::rows::QueryTrf<D, R>,
        weight: &Self::ReadyQuery,
        constants: &D::Constants,
        entry: usize,
    ) -> layer::rows::QProduct<D, R>;

    fn mul_key<R: AxisName>(
        device: &mut Device,
        rows: &layer::rows::KeyTrf<D, R>,
        weight: &Self::ReadyKey,
        constants: &D::Constants,
        entry: usize,
    ) -> layer::rows::KvStore<D, R>;

    fn mul_output<R: AxisName>(
        device: &mut Device,
        rows: &layer::rows::OutputTrf<D, R>,
        weight: &Self::ReadyOutput,
        constants: &D::Constants,
        entry: usize,
    ) -> layer::rows::Projected<D, R>;

    fn mul_gate<R: AxisName>(
        device: &mut Device,
        rows: &layer::rows::GateTrf<D, R>,
        weight: &Self::ReadyGate,
        constants: &D::Constants,
        entry: usize,
    ) -> layer::rows::MlpOut<D, R>;

    fn mul_down<R: AxisName>(
        device: &mut Device,
        rows: &layer::rows::DownTrf<D, R>,
        weight: &Self::ReadyDown,
        constants: &D::Constants,
        entry: usize,
    ) -> layer::rows::Lowered<D, R>;
}

/// What differs between dense (BF16 / restored NVFP4) decoders: sizes, tiling, head norms and weights.
pub trait Spec: Sized + 'static {
    type Size: Geometry + Decode + 'static;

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

    type QuerySplit: ConstMapping + 'static;
    type QueryOut: ConstMapping + 'static;
    type HeadRows: ConstMapping + Count + 'static;

    type Stack<const L: usize>;
    type Layer;
    type Constants;
    type Apart<T>;
    type HeadGain<S: M>;

    type StagedQuery;
    type StagedKey;
    type StagedOutput;
    type StagedGate;
    type StagedDown;

    type Guest<'l>: for<'a> Module<&'a mut Self::StagedOutput, Output = ()>;

    fn layer<const L: usize>(stack: &Self::Stack<L>, index: usize) -> Self::Layer;

    fn constants<const L: usize>(device: &mut Device, stack: &Self::Stack<L>) -> Self::Constants;

    fn input_norm(layer: &Self::Layer) -> &HbmTensor<bf16, Chip, m![{ Symbol<Hidden<Self>> }]>;

    fn post_norm(layer: &Self::Layer) -> &HbmTensor<bf16, Chip, m![{ Symbol<Hidden<Self>> }]>;

    fn guest(layer: &Self::Layer) -> Self::Guest<'_>;

    fn output_place() -> Self::StagedOutput;

    fn head_gains<Q: M, K: M>(
        device: &mut Device,
        layer: &Self::Layer,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>);

    fn normalize_head<T, S: M, const EPSILON: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, EPSILON, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>;

    fn apart<T>(device: &mut Device, make: impl FnOnce(&mut Device) -> T) -> Self::Apart<T>;

    fn apart_from<T, U>(
        device: &mut Device,
        from: &Self::Apart<T>,
        make: impl FnOnce(&mut Device, &T) -> U,
    ) -> Self::Apart<U>;

    fn key_register<'a, R: AxisName>(
        query: &'a layer::rows::QueryTrf<Self, R>,
        key: &'a Self::Apart<layer::rows::KeyTrf<Self, R>>,
    ) -> &'a layer::rows::KeyTrf<Self, R>;

    fn split_heads<S: M, E: M, T: M, F: M>(
        device: &mut Device,
        heads: DmTensor<bf16, Chip, ClQ, S, E>,
    ) -> DmTensor<bf16, Chip, ClQ, T, F>;

    fn stage_heads(
        device: &mut Device,
        layer: &Self::Layer,
    ) -> (Self::StagedQuery, Self::StagedKey, Self::StagedKey);

    fn stage_output(device: &mut Device, layer: &Self::Layer) -> Self::StagedOutput;

    fn stage_gate_up(
        device: &mut Device,
        layer: &Self::Layer,
        tile: usize,
    ) -> (Self::StagedGate, Self::StagedGate);

    fn stage_down(device: &mut Device, layer: &Self::Layer, tile: usize) -> Self::StagedDown;
}

/// Rows by a weight tile, with what restoring the tile reads and where the launch holds it.
pub struct Multiply<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> Multiply<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, Dst, Rows, C: M, S: M, E: M, Constants>
    Module<(
        &'a Rows,
        &'a DmTensor<bf16, Chip, C, S, E>,
        &'a Constants,
        usize,
    )> for Multiply<Dst>
where
    Contract<Dst, Direct<Main>>:
        Module<(&'a Rows, &'a DmTensor<bf16, Chip, C, S, E>), Output = Dst>,
{
    type Output = Dst;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (rows, weight, _, _): (
            &'a Rows,
            &'a DmTensor<bf16, Chip, C, S, E>,
            &'a Constants,
            usize,
        ),
    ) -> Dst {
        Contract::<Dst, Direct<Main>>::new().forward(device, (rows, weight))
    }
}
