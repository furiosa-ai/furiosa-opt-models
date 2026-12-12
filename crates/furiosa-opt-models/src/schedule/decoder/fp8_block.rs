//! Generic `Geometry`-parameterized FP8 (`W8A8`) dense attention decoder layer and rolled step.
//!
//! - Any dense attention decoder implementing [`Geometry`] instantiates [`Fp8DecoderLayer`] and
//!   [`Fp8DecoderStep`] with its activation packing, optional Q/K head normalization ([`QkFront`]),
//!   and execution [`Envelope`].
//! - [`Module`] dispatch lives here once; each concrete size binds its verbatim `@generated`
//!   schedules through [`Fp8Scheduled`].

use core::{fmt, marker::PhantomData};

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Geometry;
use crate::ops::attention::{
    full::HeadNorm,
    geometry,
    gqa::{Pages, Windowed},
};
use crate::ops::linear::{ColumnSlice, GroupedFp8, Linear, QuantizeRows, Quantized, QuantizedRows};
use crate::ops::{
    normalization::RmsNorm,
    rotary::{Rotary, Rotation},
    swiglu,
};
pub use crate::tensor::memory::Memory;
use crate::tensor::{
    cache::Blocks,
    form::Weight,
    memory::{Dm, Hbm},
    parallel::Chip,
    scalar::Value,
};

axes![DefaultRows = 1024, DefaultWindows = 32];

pub const DEFAULT_SCALE: usize = geometry::scale(128);

/// Row capacity, attention context windows, and chip placement of a scheduled decoder.
pub trait Envelope {
    type Rows: AxisName;
    type Windows: AxisName;
    type Chips: M;
}

/// Default 1-chip bucket-free envelope (`Rows = 1024`, `Windows = 32`, `Chip`).
pub struct SingleChip<R: AxisName = DefaultRows, W: AxisName = DefaultWindows>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> Envelope for SingleChip<R, W> {
    type Rows = R;
    type Windows = W;
    type Chips = Chip;
}

/// Key/value projection width (`KvHeads * Head`) derived from [`Geometry`].
pub struct KvWidth<G>(PhantomData<fn() -> G>);

impl<G> Clone for KvWidth<G> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<G> fmt::Debug for KvWidth<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KvWidth")
    }
}

impl<G: Geometry + 'static> AxisName for KvWidth<G> {
    const NAME: Ident = Ident::new("KvWidth");
    const SIZE: usize = G::KvHeads::SIZE * G::Head::SIZE;
}

/// Fused QKV projection width (`Queries + 2 * KvWidth`) derived from [`Geometry`].
pub struct QkvWidth<G>(PhantomData<fn() -> G>);

impl<G> Clone for QkvWidth<G> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<G> fmt::Debug for QkvWidth<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("QkvWidth")
    }
}

impl<G: Geometry + 'static> AxisName for QkvWidth<G> {
    const NAME: Ident = Ident::new("QkvWidth");
    const SIZE: usize = G::Queries::SIZE + 2 * KvWidth::<G>::SIZE;
}

pub type GateUp<G> = swiglu::GateUp<<G as Geometry>::Intermediate>;
pub type Fp8Linear<In, Out, C = Chip> = Linear<In, Out, C, GroupedFp8<In, Out, C>>;
pub type Fp8Norm<W, const EPS: usize, X = Hbm, C = Chip> =
    RmsNorm<W, EPS, C, Weight<m![W], C, <X as Memory>::Tensor<bf16, C, m![W]>>>;
pub type BlockRows<G, E = SingleChip> = HbmTensor<
    bf16,
    <E as Envelope>::Chips,
    m![{ Symbol<<E as Envelope>::Rows> }, { Symbol<<G as Geometry>::Hidden> }],
>;
pub type KvRows<G, E = SingleChip> = HbmTensor<
    bf16,
    <E as Envelope>::Chips,
    m![{ Symbol<<E as Envelope>::Rows> }, { Symbol<KvWidth<G>> }],
>;
pub type QuantHidden<G, const P: usize, E = SingleChip> =
    QuantizedRows<<E as Envelope>::Rows, <G as Geometry>::Hidden, P, <E as Envelope>::Chips>;
pub type LayerCarry<G, const P: usize, E = SingleChip> = (BlockRows<G, E>, QuantHidden<G, P, E>);
pub type LayerOut<G, const P: usize, E = SingleChip> = (LayerCarry<G, P, E>, KvRows<G, E>);
pub type StepOut<G, E = SingleChip> = (BlockRows<G, E>, KvRows<G, E>);
pub type AttnRotation<G, E = SingleChip> =
    Rotation<<G as Geometry>::Head, <E as Envelope>::Chips, <E as Envelope>::Rows>;
pub type AttnBlocks<G, E = SingleChip> =
    Blocks<<G as Geometry>::KvHeads, <G as Geometry>::Head, bf16, <E as Envelope>::Chips>;
pub type AttnPages<E = SingleChip> =
    Pages<<E as Envelope>::Rows, <E as Envelope>::Windows, <E as Envelope>::Chips>;
pub type LayerIn<'a, G, const P: usize, E = SingleChip> = (
    &'a BlockRows<G, E>,
    &'a QuantHidden<G, P, E>,
    &'a AttnRotation<G, E>,
    &'a AttnBlocks<G, E>,
    &'a AttnPages<E>,
    &'a Value<<E as Envelope>::Chips>,
);
pub type SingleIn<'a, G, E = SingleChip> = (
    &'a BlockRows<G, E>,
    &'a AttnRotation<G, E>,
    &'a AttnBlocks<G, E>,
    &'a AttnPages<E>,
    &'a Value<<E as Envelope>::Chips>,
);
pub type StepIn<'a, G, E = SingleChip> = (
    &'a BlockRows<G, E>,
    &'a AttnRotation<G, E>,
    &'a <G as Geometry>::Layers<AttnBlocks<G, E>>,
    &'a AttnPages<E>,
    &'a Value<<E as Envelope>::Chips>,
);

/// Query/key front and attention leaf applied to fused QKV rows.
pub trait QkFront<G: Geometry + 'static, C: M = Chip> {
    type Query;
    type Key;
    type Attend;
}

/// Split-half rotary embedding without per-head Q/K normalization.
pub struct PlainRotary<
    const QC: usize = 2,
    const KO: usize = 4096,
    const KC: usize = 1,
    const S: usize = DEFAULT_SCALE,
>;

impl<G: Geometry + 'static, C: M, const QC: usize, const KO: usize, const KC: usize, const S: usize>
    QkFront<G, C> for PlainRotary<QC, KO, KC, S>
{
    type Query = ColumnSlice<Rotary<G::Head, G::Head, bf16, C>, G::Queries, 0, QC>;
    type Key = ColumnSlice<Rotary<G::Head, G::Head, bf16, C>, KvWidth<G>, KO, KC>;
    type Attend = Windowed<G::KvHeads, G::Groups, G::Head, S>;
}

type NormedHead<G, C, const EPS: usize> = (
    HeadNorm<
        <G as Geometry>::Head,
        C,
        HbmTensor<f32, C, m![{ Symbol<<G as Geometry>::Head> }]>,
        HbmTensor<f32, C, m![1]>,
        EPS,
        <G as Geometry>::Head,
    >,
    Rotary<<G as Geometry>::Head, <G as Geometry>::Head, bf16, C>,
);

/// Per-head Q/K RMS normalization fused with split-half rotary embedding.
pub struct NormRotary<
    const EPS: usize,
    const QC: usize = 2,
    const KO: usize = 4096,
    const KC: usize = 1,
    const S: usize = DEFAULT_SCALE,
>;

impl<
    G: Geometry + 'static,
    C: M,
    const EPS: usize,
    const QC: usize,
    const KO: usize,
    const KC: usize,
    const S: usize,
> QkFront<G, C> for NormRotary<EPS, QC, KO, KC, S>
{
    type Query = ColumnSlice<NormedHead<G, C, EPS>, G::Queries, 0, QC>;
    type Key = ColumnSlice<NormedHead<G, C, EPS>, KvWidth<G>, KO, KC>;
    type Attend = Windowed<G::KvHeads, G::Groups, G::Head, S>;
}

/// Generic bucket-free FP8 (`W8A8`) dense attention decoder layer.
#[derive(DeviceSend)]
pub struct Fp8DecoderLayer<
    G: Geometry + 'static,
    const P: usize,
    F: QkFront<G, E::Chips> = PlainRotary,
    const PO: usize = 32,
    E: Envelope = SingleChip,
> {
    pub qkv_proj: Fp8Linear<G::Hidden, QkvWidth<G>, E::Chips>,
    pub q_front: F::Query,
    pub k_front: F::Key,
    pub attend: F::Attend,
    pub quant_o: QuantizeRows<PO>,
    pub o_proj: Fp8Linear<G::Queries, G::Hidden, E::Chips>,
    pub post_norm: Quantized<G::Norm<G::Hidden, Hbm>, P>,
    pub gate_up_swiglu: Quantized<Dm<Fp8Linear<G::Hidden, GateUp<G>, E::Chips>>, 1>,
    pub down_proj: Fp8Linear<G::Intermediate, G::Hidden, E::Chips>,
    pub next_norm: Quantized<G::Norm<G::Hidden, Hbm>, P>,
    pub envelope: PhantomData<E>,
}

/// Entry RMS norm paired with per-layer [`Fp8DecoderLayer`] weights for rolled multi-layer execution.
#[derive(DeviceSend)]
pub struct Fp8DecoderStep<
    G: Geometry + 'static,
    const P: usize,
    F: QkFront<G, E::Chips> = PlainRotary,
    const PO: usize = 32,
    E: Envelope = SingleChip,
> {
    pub entry_norm: Quantized<G::Norm<G::Hidden, Hbm>, P>,
    pub layers: G::Layers<Fp8DecoderLayer<G, P, F, PO, E>>,
}

/// Entry RMS norm paired with one [`Fp8DecoderLayer`] for isolated single-layer execution.
#[derive(DeviceSend)]
pub struct Fp8DecoderSingle<
    G: Geometry + 'static,
    const P: usize,
    F: QkFront<G, E::Chips> = PlainRotary,
    const PO: usize = 32,
    E: Envelope = SingleChip,
> {
    pub entry_norm: Quantized<G::Norm<G::Hidden, Hbm>, P>,
    pub layer: Fp8DecoderLayer<G, P, F, PO, E>,
}

/// Connects a [`Geometry`] instantiation to its verbatim `@generated` layer and step schedules.
pub trait Fp8Scheduled<
    const P: usize,
    F: QkFront<Self, E::Chips> = PlainRotary,
    const PO: usize = 32,
    E: Envelope = SingleChip,
>: Geometry + Sized + 'static
{
    fn run_layer(
        device: &mut Device,
        layer: &Fp8DecoderLayer<Self, P, F, PO, E>,
        input: LayerIn<'_, Self, P, E>,
    ) -> LayerOut<Self, P, E>;

    fn run_step(
        device: &mut Device,
        step: &Fp8DecoderStep<Self, P, F, PO, E>,
        input: StepIn<'_, Self, E>,
    ) -> StepOut<Self, E>;
}

impl<'a, G, const P: usize, F, const PO: usize, E: Envelope, Env: Copy>
    Module<LayerIn<'a, G, P, E>, Env, &mut ()> for Fp8DecoderLayer<G, P, F, PO, E>
where
    F: QkFront<G, E::Chips>,
    G: Fp8Scheduled<P, F, PO, E>,
{
    type Output = LayerOut<G, P, E>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        x: LayerIn<'a, G, P, E>,
    ) -> Self::Output {
        G::run_layer(device, self, x)
    }
}

impl<G, const P: usize, F: QkFront<G, E::Chips>, const PO: usize, E: Envelope>
    Fp8DecoderStep<G, P, F, PO, E>
where
    G: Fp8Scheduled<P, F, PO, E>,
{
    /// Runs the full multi-layer `@generated` schedule bound to `G`.
    pub fn forward_scheduled(&self, d: &mut Device, x: StepIn<'_, G, E>) -> StepOut<G, E> {
        G::run_step(d, self, x)
    }
}

impl<G, const P: usize, F: QkFront<G, E::Chips>, const PO: usize, E: Envelope>
    Fp8DecoderSingle<G, P, F, PO, E>
where
    G: Fp8Scheduled<P, F, PO, E>,
{
    /// Runs entry normalization followed by a single scheduled decoder layer.
    pub fn forward_one(
        &self,
        d: &mut Device,
        (x, rot, cache, pages, live): SingleIn<'_, G, E>,
    ) -> StepOut<G, E>
    where
        Quantized<G::Norm<G::Hidden, Hbm>, P>: for<'a> Module<
                (&'a BlockRows<G, E>, &'a Value<E::Chips>),
                (),
                &'a mut (),
                Output = QuantHidden<G, P, E>,
            >,
    {
        let q = self.entry_norm.forward(d, (), &mut (), (x, live));
        let (carry, k) = self
            .layer
            .forward(d, (), &mut (), (x, &q, rot, cache, pages, live));
        (carry.0, k)
    }
}
