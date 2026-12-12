//! `x * w / sqrt(mean(x²) + epsilon)` per row, with FP32 statistics and one rounding.

use super::{
    Chunk, Cluster, DmTile, FeatureSlices, Lines, Spread, Tile, TilePart, TileParts, TileRows,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::rows::{Half, KChunk, Quantized, QuantizedRows, RowDm};
use crate::schedule::algebra::{Context as ExecContext, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::form::Weight;
use crate::tensor::memory::{Dm, residency::Residency};
use crate::tensor::{axis::Single, live::Live, scalar, scalar::Value};
use crate::{Module, Op};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::stage::{Standalone, VeOrder::IntraFirst, Way::Way4};
use furiosa_opt_std::prelude::*;

/// FP32 bits of the epsilon an [`RmsNorm`] adds when its type names none.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// BF16 rows times learned weights, divided by sqrt(mean(x²) + epsilon).
/// EPSILON stores the FP32 bit pattern in a usize const parameter.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Parameter))]
pub struct RmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    Parameter = Weight<m![Width], Chips>,
> {
    weight: Parameter,
    features: PhantomData<(Width, Chips)>,
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter>
    RmsNorm<Width, EPSILON, Chips, Parameter>
{
    /// Retain one learned BF16 scale per feature on the same chip mapping as the input.
    pub const fn new(weight: Parameter) -> Self {
        Self {
            weight,
            features: PhantomData,
        }
    }

    /// Borrow the retained per-feature scale.
    pub fn weight(&self) -> &Parameter {
        &self.weight
    }

    /// The retained per-feature scale.
    pub fn into_weight(self) -> Parameter {
        self.weight
    }
}

/// A copy reading the same scale; written out, as device code cannot clone a `PhantomData`.
impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter: Clone> Clone
    for RmsNorm<Width, EPSILON, Chips, Parameter>
{
    fn clone(&self) -> Self {
        Self::new(self.weight.clone())
    }
}

/// Rows `u` whose true values are `c s u`, `c` a positive factor of each row and `s` of each head,
/// which only a head norm takes: its norm of `u` is the true rows' with epsilon `epsilon (c s)²`.
pub struct Scaled<X>(X);

impl<X> Scaled<X> {
    pub fn new(value: X) -> Self {
        Self(value)
    }

    /// The rows `u`, for a norm that cancels their factors.
    pub fn cancel(self) -> X {
        self.0
    }
}

/// A norm's learned per-feature scale, in a form the norm reads into each feature slice.
pub trait Learned<Width: AxisName, Chips: M> {
    fn lanes(&self, device: &mut Device) -> Features<Width, Chips>;
}

/// A norm gain written in the feature slices of the rows it scales.
pub type InDm<Width, Chips = m![1]> =
    DmTensor<bf16, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

impl<Width: AxisName, Chips: M> Learned<Width, Chips> for InDm<Width, Chips> {
    fn lanes(&self, device: &mut Device) -> Features<Width, Chips> {
        device
            .sub
            .begin(self.view())
            .fetch::<m![Width % ({ Symbol<Chunk<Width>> }) / 8], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Symbol<Chunk<Width>> }) / 8], m![Width % 8]>()
            .to_vrf()
    }
}

/// The retained HBM gain, owned or borrowed, is written in the slices each time a norm reads it.
impl<Width: AxisName, Chips: M, T> Learned<Width, Chips> for Weight<m![Width], Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn lanes(&self, device: &mut Device) -> Features<Width, Chips> {
        let in_dm: InDm<Width, Chips> = self.tensor().to_dm(&mut device.tdma);
        in_dm.lanes(device)
    }
}

/// An [`RmsNorm`] of unit gain, whose checkpoint stores no weight: it multiplies by a vector of
/// ones a load places, held as `T`, so it runs the learned norm's kernel.
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct UnitRmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
>(Unit<Width, EPSILON, Chips, T>);

/// The learned norm a unit norm runs.
type Unit<Width, const EPSILON: usize, Chips, T> =
    RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>;

impl<Width: AxisName, const EPSILON: usize, Chips: M> UnitRmsNorm<Width, EPSILON, Chips> {
    /// The norm multiplying by `ones`, which must hold one in every feature.
    pub const fn new(ones: Weight<m![Width], Chips>) -> Self {
        Self(RmsNorm::new(ones))
    }
}

impl<I, Width: AxisName, const EPSILON: usize, Chips: M, T> !crate::Op<I>
    for UnitRmsNorm<Width, EPSILON, Chips, T>
{
}

impl<I, E, S, Width: AxisName, const EPSILON: usize, Chips: M, T> Module<I, E, S>
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    Unit<Width, EPSILON, Chips, T>: Module<I, E, S>,
{
    type Output = <Unit<Width, EPSILON, Chips, T> as Module<I, E, S>>::Output;

    fn forward(&self, device: &mut Device, env: E, state: S, input: I) -> Self::Output {
        self.0.forward(device, env, state, input)
    }
}

/// The ones a load places under `weight`, as no checkpoint stores them.
/// By hand, with the update below: a derived `with` field would rebuild them in every update.
impl<'a, Width: AxisName, const EPSILON: usize, Chips: M + 'static, T> Load<&'a Checkpoint>
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    T: Load<HostTensor<bf16, m![{ Chips }, { m![Width] }]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let ones = HostTensor::from_vec(vec![bf16::from_f32(1.0); Chips::SIZE * Width::SIZE]);
            cx.field("weight", "weight", |cx| Load::load(cx, ones))
                .map(|ones| Self(RmsNorm::new(ones)))
        })
    }
}

/// The ones are no update target.
impl<'t, 's, Width: AxisName, const EPSILON: usize, Chips: M, T>
    Load<(
        &'t mut UnitRmsNorm<Width, EPSILON, Chips, T>,
        &'s Checkpoint,
    )> for &'t mut UnitRmsNorm<Width, EPSILON, Chips, T>
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (
            &'t mut UnitRmsNorm<Width, EPSILON, Chips, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |_| Ok::<(), LoadError>(()))?;
        Ok(into)
    }
}

impl<'x, Width: AxisName, Rows: AxisName, const EPSILON: usize, Chips: M, Parameter>
    !Op<&'x Spread<Width, Rows, Chips>> for RmsNorm<Width, EPSILON, Chips, Parameter>
{
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    const EPSILON: usize,
    Chips: M,
    Parameter,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&'x Spread<Width, Rows, Chips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = Spread<Width, Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &'x Spread<Width, Rows, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "RmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "RmsNorm on Spread preserves mapping and requires Transfer::Noop"
            );
        }
        if const { matches!(CONTEXT, ExecContext::Sub) } {
            self.normalized_sub::<m![Rows], _>(device, input.view())
                .commit()
        } else {
            self.normalized::<m![Rows], _>(device, input.view())
                .commit()
        }
    }
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    Chips: M,
    Parameter,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&'x Spread<Width, Rows, Chips>, PlainEnvArg, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = Spread<Width, Rows, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x Spread<Width, Rows, Chips>,
    ) -> Spread<Width, Rows, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Every row of the envelope is normalized alone, so the live rows give what they give in a
/// launch of their own.
impl<'x, Width: AxisName, Rows: AxisName, const EPSILON: usize, Chips: M, Parameter>
    !Op<&'x Live<Spread<Width, Rows, Chips>, Rows>> for RmsNorm<Width, EPSILON, Chips, Parameter>
{
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    const EPSILON: usize,
    Chips: M,
    Parameter,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&'x Live<Spread<Width, Rows, Chips>, Rows>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = Live<Spread<Width, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        input: &'x Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "RmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "RmsNorm on Live<Spread> preserves mapping and requires Transfer::Noop"
            );
        }
        if const { Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64) } {
            let mut output = Spread::<Width, Rows, Chips>::new();
            let bands = input.count::<crate::ops::linear::kernel::Band<Rows>>();
            for band in 0..bands {
                let slice = input.value().view().tile::<
                    m![Rows / 64],
                    1,
                    m![Rows / 64 = 1 # (Rows / 64), Rows % 64, Width % ({ Symbol<Chunk<Width>> })],
                >(band);
                let dst = output.view_mut().tile::<
                    m![Rows / 64],
                    1,
                    m![Rows / 64 = 1 #{!} (Rows / 64), Rows % 64, Width % ({ Symbol<Chunk<Width>> })],
                >(band);
                if const { matches!(CONTEXT, ExecContext::Sub) } {
                    self.normalized_sub::<m![Rows % 64], _>(device, slice)
                        .commit_view(dst);
                } else {
                    self.normalized::<m![Rows % 64], _>(device, slice)
                        .commit_view(dst);
                }
            }
            return input.with(output);
        }
        input.with(Module::forward(self, device, method, state, input.value()))
    }
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    Chips: M,
    Parameter,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&'x Live<Spread<Width, Rows, Chips>, Rows>, PlainEnvArg, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = Live<Spread<Width, Rows, Chips>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Live<Spread<Width, Rows, Chips>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter>
    Op<&HbmTensor<bf16, Chips, m![Width]>> for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input: Spread<Width, Single, Chips> = input.to_dm(&mut device.tdma);
        Module::forward(self, &mut *device, (), &mut (), &input).to_hbm(&mut device.tdma)
    }
}

/// Arbitrary row-complete DM mapping `[P, Width]` across any `(Chips, Cl, Sl)` under `Main`/`Sub`.
impl<'x, D, Cl: M, Sl: M, P: M, Width: AxisName, const EPSILON: usize, T, Chips: M>
    !Op<&'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
{
}

impl<D, Cl: M, Sl: M, P: M, Width: AxisName, const EPSILON: usize, T, Chips: M>
    !Op<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
{
}

type RowDmLanes<P, W> =
    Lanes<m![{ P }, W / 8], m![W % 8], m![{ P }, W / 8, W % 8 / 4 % 2], m![W % 4]>;

impl<
    'x,
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    const EPSILON: usize,
    T,
    Chips: M,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        &'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> Self::Output {
        const {
            assert!(
                is_legal_mapping::<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>>(),
                "RmsNorm DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "RmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "RmsNorm on DM preserves mapping and requires Transfer::Noop"
            );
        }
        let mean: DmTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]> =
            if const { matches!(CONTEXT, ExecContext::Sub) } {
                Squares::<RowDmLanes<P, Width>, Width, P, m![1], EPSILON>::of(
                    &mut device.sub,
                    input.view(),
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
            } else {
                Squares::<RowDmLanes<P, Width>, Width, P, m![1], EPSILON>::of(
                    &mut device.main,
                    input.view(),
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
            };
        let inverse: VrfTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]> =
            Root::<P, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();
        let weight: DmTensor<bf16, Chips, Cl, Sl, m![Width]> =
            self.weight.tensor().to_dm(&mut device.tdma);
        let weight: VrfTensor<f32, Chips, Cl, Sl, m![Width]> = device
            .sub
            .begin(weight.view())
            .fetch::<m![Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .to_vrf();
        if const { matches!(CONTEXT, ExecContext::Sub) } {
            Scale::<RowDmLanes<P, Width>>::of(&mut device.sub, input.view(), &inverse, &weight)
                .commit()
        } else {
            Scale::<RowDmLanes<P, Width>>::of(&mut device.main, input.view(), &inverse, &weight)
                .commit()
        }
    }
}

impl<
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    const EPSILON: usize,
    T,
    Chips: M,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        input: DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> Self::Output {
        Module::forward(self, device, method, state, &input)
    }
}

impl<
    'x,
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    T,
    Chips: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>, PlainEnvArg, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    T,
    Chips: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>, PlainEnvArg, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

/// `input * weight / sqrt(mean(input^2) + epsilon)` over each of the `P` head rows of every slice,
/// the squares summed in one pass and scaled in another; `EPSILON` holds epsilon's FP32 bits.
impl<'x, S: M, P: M, Head: AxisName, R: AxisName, const EPSILON: usize, T, Chips: M + 'static>
    Op<&'x Live<DmTensor<bf16, Chips, m![1 # 2], S, m![{ P }, Head]>, R>>
    for RmsNorm<Head, EPSILON, Chips, Weight<m![Head], Chips, T>>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Head]>>,
{
    type Output = Live<DmTensor<bf16, Chips, m![1 # 2], S, m![{ P }, Head]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<DmTensor<bf16, Chips, m![1 # 2], S, m![{ P }, Head]>, R>,
    ) -> Self::Output {
        let mean: DmTensor<f32, Chips, m![1 # 2], S, m![{ P }, 1 # 8]> =
            Squares::<HeadLanes<P, Head>, Head, m![{ P }], m![1], EPSILON>::of(
                &mut device.main,
                input.value().view(),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let inverse: VrfTensor<f32, Chips, m![1 # 2], S, m![{ P }, 1 # 8]> =
            Root::<m![{ P }], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                .to_vrf();
        let weight: DmTensor<bf16, Chips, m![1 # 2], S, m![Head]> =
            self.weight.tensor().to_dm(&mut device.tdma);
        let weight: VrfTensor<f32, Chips, m![1 # 2], S, m![Head]> = device
            .sub
            .begin(weight.view())
            .fetch::<m![Head / 16], m![Head % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Head / 8], m![Head % 8]>()
            .to_vrf();
        input.with(
            Scale::<HeadLanes<P, Head>>::of(
                &mut device.main,
                input.value().view(),
                &inverse,
                &weight,
            )
            .commit(),
        )
    }
}

/// The FP32 vectors of the features the scaling pass keeps in its registers: the weight.
const VECTORS: usize = 1;

/// How a slice's part of a row moves through a norm's passes.
type TileLanes<W> = Lanes<
    m![{ TilePart<W, VECTORS> } / 8],
    m![W % 8],
    m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2],
    m![W % 4],
>;

#[derive(DeviceSend)]
pub struct SmallRmsNorm<
    Width: AxisName,
    const EPSILON: usize,
    Chips: M = m![1],
    W = Weight<m![Width], Chips, HbmTensor<bf16, Chips, m![Width]>>,
>(pub RmsNorm<Width, EPSILON, Chips, W>);

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Op<&HbmTensor<D, Chips, m![R, Width]>>
    for SmallRmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        use crate::ops::linear::rows::grouped::{
            QuarterWidth, SmallHalfR, SmallQuarterDm, SmallQuarterParts, SmallQuarterSlices,
            SmallRowSlots,
        };
        if const {
            R::SIZE >= 16
                && R::SIZE.is_multiple_of(2)
                && (R::SIZE / 2) <= SmallRowSlots::SIZE
                && Width::SIZE.is_multiple_of(4 * 256)
                && QuarterWidth::<Width>::SIZE * 4 + 1024 <= crate::specialize::VRF
        } {
            type Qw<W> = Symbol<QuarterWidth<W>>;
            type QuarterLanes<W> = Lanes<
                m![W % ({ Qw<W> }) / 8],
                m![W % 8],
                m![W % ({ Qw<W> }) / 8, W % 8 / 4 % 2],
                m![W % 4],
            >;
            let weight: VrfTensor<
                f32,
                Chips,
                SmallHalfR<R>,
                SmallQuarterSlices<R, Width>,
                m![Width % ({ Qw<Width> }) / 8, Width % 8],
            > = device
                .sub
                .begin(
                    self.0
                        .weight
                        .tensor()
                        .to_dm::<
                            SmallHalfR<R>,
                            SmallQuarterSlices<R, Width>,
                            m![Width % ({ Qw<Width> })],
                        >(&mut device.tdma)
                        .view(),
                )
                .fetch::<m![Width % ({ Qw<Width> }) / 16], m![Width % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Width % ({ Qw<Width> }) / 8], m![Width % 8]>()
                .to_vrf();
            let rows: SmallQuarterDm<D, R, Width, Chips> = input.to_dm(&mut device.tdma);
            let mean: DmTensor<
                f32,
                Chips,
                SmallHalfR<R>,
                m![R % (R / 2) # SmallRowSlots, SmallQuarterParts],
                m![1 # 8],
            > = Squares::<
                QuarterLanes<Width>,
                Width,
                m![1],
                m![Width / ({ Qw<Width> })],
                EPSILON,
            >::of(&mut device.main, rows.view())
            .vector_inter_slice_reduce::<
                m![R % (R / 2) # SmallRowSlots, SmallQuarterParts],
                m![1],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
            let mean: DmTensor<f32, Chips, SmallHalfR<R>, SmallQuarterSlices<R, Width>, m![1 # 8]> =
                unsafe { mean.reshape() };
            let inverse =
                Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                    .to_vrf::<m![1 # 8]>();
            let normalized: SmallQuarterDm<bf16, R, Width, Chips> =
                Scale::<QuarterLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                    .commit();
            return normalized.to_hbm(&mut device.tdma);
        }
        type HalfR<R> = m![R / (R / 2)];
        type SmallSlices<R, W> = m![
            R % (R / 2) # ({ Symbol<Lines<W, VECTORS>> }),
            W / (W / ({ Symbol<TileParts<W, VECTORS>> }))
        ];
        const {
            assert!(
                R::SIZE >= 2
                    && R::SIZE.is_multiple_of(2)
                    && (R::SIZE / 2) <= Lines::<Width, VECTORS>::SIZE
            );
        }
        let weight: VrfTensor<
            f32,
            Chips,
            HalfR<R>,
            SmallSlices<R, Width>,
            m![{ TilePart<Width, VECTORS> } / 8, Width % 8],
        > = device
            .sub
            .begin(
                self.0
                    .weight
                    .tensor()
                    .to_dm::<HalfR<R>, SmallSlices<R, Width>, TilePart<Width, VECTORS>>(
                        &mut device.tdma,
                    )
                    .view(),
            )
            .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
            .to_vrf();
        let rows: DmTensor<D, Chips, HalfR<R>, SmallSlices<R, Width>, TilePart<Width, VECTORS>> =
            input.to_dm(&mut device.tdma);
        let mean: DmTensor<
            f32,
            Chips,
            HalfR<R>,
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                { Symbol<TileParts<Width, VECTORS>> }
            ],
            m![1 # 8],
        > = Squares::<
            TileLanes<Width>,
            Width,
            m![1],
            m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
            EPSILON,
        >::of(&mut device.main, rows.view())
        .vector_inter_slice_reduce::<
            m![R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
            m![1],
        >(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        let mean: DmTensor<f32, Chips, HalfR<R>, SmallSlices<R, Width>, m![1 # 8]> =
            unsafe { mean.reshape() };
        let inverse = Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
            .to_vrf::<m![1 # 8]>();
        let normalized: DmTensor<
            bf16,
            Chips,
            HalfR<R>,
            SmallSlices<R, Width>,
            TilePart<Width, VECTORS>,
        > = Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
            .commit();
        normalized.to_hbm(&mut device.tdma)
    }
}

impl<
    D,
    Width: AxisName,
    R: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Time: AxisName,
    const EPSILON: usize,
    Chips: M,
    T,
>
    Op<(
        &HbmTensor<D, Chips, m![R, Width]>,
        &crate::ops::attention::full::paged::Items<KvHeads, G, Head, Waves, Chips, Time>,
    )> for SmallRmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, items): (
            &HbmTensor<D, Chips, m![R, Width]>,
            &crate::ops::attention::full::paged::Items<KvHeads, G, Head, Waves, Chips, Time>,
        ),
    ) -> Self::Output {
        type Eight = crate::tensor::axis::Eight;
        let live = items.rows().extent::<m![R]>();
        if const { R::SIZE > 8 && R::SIZE.is_multiple_of(8) } && live <= 8 {
            let src_pad: HbmTensor<D, Chips, m![Eight # R, Width]> =
                unsafe { input.view().alias() };
            let slice: HbmTensor<D, Chips, m![Eight, Width]> = unsafe { src_pad.view().alias() };
            let normed = Module::forward(self, device, (), &mut (), &slice);
            let mut out: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
            let dst = unsafe { out.view_mut().reshape::<Chips, m![Eight #{!} R, Width]>() };
            normed.view().to_hbm_view(&mut device.tdma, dst);
            out
        } else {
            Module::forward(self, device, (), &mut (), input)
        }
    }
}

#[derive(DeviceSend)]
pub struct TiledRmsNorm<
    Width: AxisName,
    const EPSILON: usize,
    Chips: M = m![1],
    W = Weight<m![Width], Chips, HbmTensor<bf16, Chips, m![Width]>>,
>(pub RmsNorm<Width, EPSILON, Chips, W>);

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Op<&HbmTensor<D, Chips, m![R, Width]>>
    for TiledRmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        type Tr<W> = Symbol<TileRows<W, VECTORS>>;
        const {
            assert!(R::SIZE.is_multiple_of(TileRows::<Width, VECTORS>::SIZE));
        }
        let weight =
            super::tile_feature::<R, Width, VECTORS, Chips>(device, self.0.weight.tensor());
        let tiles = R::SIZE / TileRows::<Width, VECTORS>::SIZE;
        let mut output: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
        let mut rows: Tile<D, R, Width, VECTORS, Chips> = DmTensor::new();
        let mut norm: Tile<bf16, R, Width, VECTORS, Chips> = DmTensor::new();
        #[unroll]
        for t in 0..tiles {
            input
                .view()
                .tile::<m![R / ({ Tr<Width> })], 1, m![
                    R / ({ Tr<Width> }) = 1 # (R / ({ Tr<Width> })),
                    R % ({ Tr<Width> }),
                    Width
                ]>(t)
                .to_dm_view(&mut device.tdma, rows.view_mut());
            let mean: DmTensor<
                f32,
                Chips,
                m![R % ({ Tr<Width> }) / ({ Symbol<Lines<Width, VECTORS>> })],
                m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                m![1 # 8],
            > = Squares::<
                TileLanes<Width>,
                Width,
                m![1],
                m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
                EPSILON,
            >::of(&mut device.main, rows.view())
            .vector_inter_slice_reduce::<
                m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                m![1],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
            let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> = unsafe { mean.reshape() };
            let inverse =
                Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                    .to_vrf::<m![1 # 8]>();
            Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                .commit_view(norm.view_mut());
            norm.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<m![R / ({ Tr<Width> })], 1, m![
                    R / ({ Tr<Width> }) = 1 #{!} (R / ({ Tr<Width> })),
                    R % ({ Tr<Width> }),
                    Width
                ]>(t),
            );
        }
        output
    }
}

/// Rows of `D` normalized by their RMS and the learned weight, rounded once to BF16, a tile at a
/// time on `Main` or `Sub`: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    !Op<&HbmTensor<D, Chips, m![R, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
{
}

impl<
    D,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    Chips: M,
    T,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HbmTensor<D, Chips, m![R, Width]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(
                    CONTEXT,
                    ExecContext::Main | ExecContext::Sub | ExecContext::Tdma | ExecContext::Pdma
                ),
                "RmsNorm executes on Main, Sub, Tdma, or Pdma"
            );
            assert!(
                matches!(
                    TRANSFER,
                    Transfer::Noop | Transfer::Tdma | Transfer::Pdma | Transfer::Hbm
                ),
                "RmsNorm on HBM requires Transfer::Noop, Transfer::Tdma, Transfer::Pdma, or Transfer::Hbm"
            );
        }
        if const {
            R::SIZE < TileRows::<Width, VECTORS>::SIZE
                && R::SIZE >= 2
                && R::SIZE.is_multiple_of(2)
                && (R::SIZE / 2) <= Lines::<Width, VECTORS>::SIZE
        } {
            type HalfR<R> = m![R / (R / 2)];
            type SmallSlices<R, W> = m![
                R % (R / 2) # ({ Symbol<Lines<W, VECTORS>> }),
                W / (W / ({ Symbol<TileParts<W, VECTORS>> }))
            ];
            let weight: VrfTensor<
                f32,
                Chips,
                HalfR<R>,
                SmallSlices<R, Width>,
                m![{ TilePart<Width, VECTORS> } / 8, Width % 8],
            > = device
                .sub
                .begin(
                    self.weight
                        .tensor()
                        .to_dm::<HalfR<R>, SmallSlices<R, Width>, TilePart<Width, VECTORS>>(
                            &mut device.tdma,
                        )
                        .view(),
                )
                .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
                .to_vrf();
            let rows: DmTensor<
                D,
                Chips,
                HalfR<R>,
                SmallSlices<R, Width>,
                TilePart<Width, VECTORS>,
            > = input.to_dm(&mut device.tdma);
            let mean: DmTensor<
                f32,
                Chips,
                HalfR<R>,
                m![
                    R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                    { Symbol<TileParts<Width, VECTORS>> }
                ],
                m![1 # 8],
            > = Squares::<
                    TileLanes<Width>,
                    Width,
                    m![1],
                    m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
                    EPSILON,
                >::of(&mut device.main, rows.view())
                .vector_inter_slice_reduce::<
                    m![R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                    m![1],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: every slice of a row holds the same statistic.
            let mean: DmTensor<f32, Chips, HalfR<R>, SmallSlices<R, Width>, m![1 # 8]> =
                unsafe { mean.reshape() };
            let inverse =
                Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                    .to_vrf::<m![1 # 8]>();
            let normalized: DmTensor<
                bf16,
                Chips,
                HalfR<R>,
                SmallSlices<R, Width>,
                TilePart<Width, VECTORS>,
            > = Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                .commit();
            return normalized.to_hbm(&mut device.tdma);
        }
        if const { R::SIZE < TileRows::<Width, VECTORS>::SIZE } {
            #[derive(Clone, Debug)]
            struct SmallSpreadRows<R>(PhantomData<R>);
            impl<R: AxisName> AxisName for SmallSpreadRows<R> {
                const NAME: Ident = Ident::new("SmallSpreadRows");
                const SIZE: usize = if R::SIZE <= 256 { R::SIZE } else { 256 };
            }
            type Ssr<R> = Symbol<SmallSpreadRows<R>>;
            let staged: DmTensor<
                D,
                Chips,
                super::Cluster,
                super::FeatureSlices<Width>,
                super::Element<Width, SmallSpreadRows<R>>,
            > = unsafe {
                input
                    .view()
                    .reshape::<Chips, m![R / ({ Ssr<R> }), { Ssr<R> }, Width]>()
            }
            .tile::<m![R / ({ Ssr<R> })], 1, m![
                R / ({ Ssr<R> }) = 1 # (R / ({ Ssr<R> })),
                { Ssr<R> },
                Width
            ]>(0)
            .to_dm(&mut device.tdma);
            let variance: DmTensor<f32, Chips, super::Cluster, Reduced, m![{ Ssr<R> }, 1 # 8]> =
                Squares::<
                    SpreadLanes<Width, m![{ Ssr<R> }]>,
                    Width,
                    m![{ Ssr<R> }],
                    Parts<Width>,
                    EPSILON,
                >::of(&mut device.main, staged.view())
                .vector_inter_slice_reduce::<Reduced, m![{ Ssr<R> }]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let variance: DmTensor<
                f32,
                Chips,
                super::Cluster,
                super::FeatureSlices<Width>,
                m![{ Ssr<R> }, 1 # 8],
            > = unsafe { variance.reshape() };
            let inverse: VrfTensor<
                f32,
                Chips,
                super::Cluster,
                super::FeatureSlices<Width>,
                m![{ Ssr<R> }, 1 # 8],
            > = Root::<m![{ Ssr<R> }], m![1 # 8]>::of(&mut device.sub, variance.view(), |square| {
                square
            })
            .to_vrf();
            let scale = self.weight.lanes(device);
            let normalized: super::Spread<Width, SmallSpreadRows<R>, Chips> =
                Scale::<SpreadLanes<Width, m![{ Ssr<R> }]>>::of(
                    &mut device.main,
                    staged.view(),
                    &inverse,
                    &scale,
                )
                .commit();
            let mut out: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
            normalized.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out.view_mut()
                        .reshape::<Chips, m![R / ({ Ssr<R> }), { Ssr<R> }, Width]>()
                }
                .tile::<m![R / ({ Ssr<R> })], 1, m![
                    R / ({ Ssr<R> }) = 1 #{!} (R / ({ Ssr<R> })),
                    { Ssr<R> },
                    Width
                ]>(0),
            );
            return out;
        }
        let weight = super::tile_feature::<R, Width, VECTORS, Chips>(device, self.weight.tensor());
        super::tile_loop::<D, R, Width, VECTORS, Chips>(
            device,
            input,
            |device, rows, normalized| {
                let mean: DmTensor<
                    f32,
                    Chips,
                    m![
                        R % ({ Symbol<TileRows<Width, VECTORS>> }) / ({ Symbol<Lines<Width, VECTORS>> })
                    ],
                    m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                    m![1 # 8],
                > = if const { matches!(CONTEXT, ExecContext::Sub) } {
                    Squares::<
                        TileLanes<Width>,
                        Width,
                        m![1],
                        m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
                        EPSILON,
                    >::of(&mut device.sub, rows.view())
                    .vector_inter_slice_reduce::<
                        m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                        m![1],
                    >(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
                } else {
                    Squares::<
                        TileLanes<Width>,
                        Width,
                        m![1],
                        m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
                        EPSILON,
                    >::of(&mut device.main, rows.view())
                    .vector_inter_slice_reduce::<
                        m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                        m![1],
                    >(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
                };
                // SAFETY: every slice of a row holds the same statistic.
                let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> =
                    unsafe { mean.reshape() };
                let inverse =
                    Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                        .to_vrf::<m![1 # 8]>();
                if const { matches!(CONTEXT, ExecContext::Sub) } {
                    Scale::<TileLanes<Width>>::of(&mut device.sub, rows.view(), &inverse, &weight)
                        .commit_view(normalized.view_mut());
                } else {
                    Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                        .commit_view(normalized.view_mut());
                }
            },
        )
    }
}

impl<
    D,
    Width: AxisName,
    R: AxisName,
    Chips: M,
    T,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&HbmTensor<D, Chips, m![R, Width]>, PlainEnvArg, &mut ()>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> HbmTensor<bf16, Chips, m![R, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Op<&crate::tensor::live::Small<HbmTensor<D, Chips, m![R, Width]>>>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &crate::tensor::live::Small<HbmTensor<D, Chips, m![R, Width]>>,
    ) -> Self::Output {
        const {
            assert!(
                R::SIZE < TileRows::<Width, VECTORS>::SIZE
                    && R::SIZE.is_multiple_of(2)
                    && R::SIZE / 2 <= Lines::<Width, VECTORS>::SIZE
            );
        }
        type SmallTile<E, R, W, Chips> = DmTensor<
            E,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<W, VECTORS>> }),
                W / (W / ({ Symbol<TileParts<W, VECTORS>> }))
            ],
            TilePart<W, VECTORS>,
        >;
        let w_dm: SmallTile<bf16, R, Width, Chips> =
            self.weight.tensor().view().to_dm(&mut device.tdma);
        let weight: VrfTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
            ],
            TilePart<Width, VECTORS>,
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
            .to_vrf::<TilePart<Width, VECTORS>>();
        let rows: SmallTile<D, R, Width, Chips> = input.0.view().to_dm(&mut device.tdma);
        let mean: DmTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                { Symbol<TileParts<Width, VECTORS>> }
            ],
            m![1 # 8],
        > = Squares::<
            TileLanes<Width>,
            Width,
            m![1],
            m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
            EPSILON,
        >::of(&mut device.main, rows.view())
        .vector_inter_slice_reduce::<m![
            R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
            { Symbol<TileParts<Width, VECTORS>> }
        ], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        // SAFETY: every slice of a row holds the same statistic.
        let mean: DmTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
            ],
            m![1 # 8],
        > = unsafe { mean.reshape() };
        let inverse =
            Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf::<m![1 # 8]>();
        let mut normalized: SmallTile<bf16, R, Width, Chips> = DmTensor::new();
        Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
            .commit_view(normalized.view_mut());
        let mut output: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
        normalized
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
        crate::tensor::live::Small(output)
    }
}

impl<Width: AxisName, const EPSILON: usize, T>
    RmsNorm<
        Width,
        EPSILON,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        Weight<m![Width], m![{ Symbol<crate::tensor::parallel::Shard<2>> }], T>,
    >
where
    T: Borrow<HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![Width]>>,
{
    pub(crate) fn forward_small_pair<R: AxisName>(
        &self,
        device: &mut Device,
        pair: &HbmTensor<
            bf16,
            m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
            m![{ Symbol<crate::ops::collective::ShardPair> }, R, Width],
        >,
    ) -> crate::tensor::live::Small<
        HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![R, Width]>,
    > {
        use crate::ops::collective::ShardPair;
        use crate::ops::vector::Zip;
        type Chips = m![{ Symbol<crate::tensor::parallel::Shard<2>> }];
        const {
            assert!(
                R::SIZE < TileRows::<Width, VECTORS>::SIZE
                    && R::SIZE.is_multiple_of(2)
                    && R::SIZE / 2 <= Lines::<Width, VECTORS>::SIZE
            );
        }
        type SmallTile<E, R, W> = DmTensor<
            E,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<W, VECTORS>> }),
                W / (W / ({ Symbol<TileParts<W, VECTORS>> }))
            ],
            TilePart<W, VECTORS>,
        >;
        let w_dm: SmallTile<bf16, R, Width> = self.weight.tensor().view().to_dm(&mut device.tdma);
        let weight: VrfTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
            ],
            TilePart<Width, VECTORS>,
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
            .to_vrf::<TilePart<Width, VECTORS>>();
        let mut s0: SmallTile<bf16, R, Width> = DmTensor::new();
        let mut s1: SmallTile<bf16, R, Width> = DmTensor::new();
        pair.view()
            .tile::<m![ShardPair], 1, m![ShardPair = 1 # 2, R, Width]>(0)
            .to_dm_view(&mut device.tdma, s0.view_mut());
        pair.view()
            .tile::<m![ShardPair], 1, m![ShardPair = 1 # 2, R, Width]>(1)
            .to_dm_view(&mut device.tdma, s1.view_mut());
        let rows: SmallTile<bf16, R, Width> = device
            .main
            .begin_interleaved::<ShardPair, _, _, _, _, _>(s0.view(), s1.view())
            .fetch::<m![{ TilePart<Width, VECTORS> } / 8, ShardPair], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8, ShardPair], m![Width % 8]>()
            .vector_init()
            .vector_zip::<
                ShardPair,
                m![{ TilePart<Width, VECTORS> } / 8],
                m![{ TilePart<Width, VECTORS> } / 8, Width % 8 / 4 % 2],
                m![Width % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit();
        let mean: DmTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                { Symbol<TileParts<Width, VECTORS>> }
            ],
            m![1 # 8],
        > = Squares::<
            TileLanes<Width>,
            Width,
            m![1],
            m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
            EPSILON,
        >::of(&mut device.main, rows.view())
        .vector_inter_slice_reduce::<m![
            R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
            { Symbol<TileParts<Width, VECTORS>> }
        ], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        // SAFETY: every slice of a row holds the same statistic.
        let mean: DmTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![
                R % (R / 2) # ({ Symbol<Lines<Width, VECTORS>> }),
                Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
            ],
            m![1 # 8],
        > = unsafe { mean.reshape() };
        let inverse =
            Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf::<m![1 # 8]>();
        let mut normalized: SmallTile<bf16, R, Width> = DmTensor::new();
        Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
            .commit_view(normalized.view_mut());
        let mut output: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
        normalized
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
        crate::tensor::live::Small(output)
    }
}

impl<Width: AxisName, S: AxisName, P: AxisName, const EPSILON: usize, T>
    Op<(
        &HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![S, Width]>,
        PhantomData<P>,
    )>
    for RmsNorm<
        Width,
        EPSILON,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        Weight<m![Width], m![{ Symbol<crate::tensor::parallel::Shard<2>> }], T>,
    >
where
    T: Borrow<HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![Width]>>,
{
    type Output = crate::tensor::live::Small<
        HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![P, Width]>,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            &HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![S, Width]>,
            PhantomData<P>,
        ),
    ) -> Self::Output {
        type TwoChips = m![{ Symbol<crate::tensor::parallel::Shard<2>> }];
        const {
            assert!(P::SIZE <= S::SIZE);
        }
        let mut local: HbmTensor<bf16, TwoChips, m![P, Width]> = HbmTensor::new();
        // SAFETY: padded outer `S` selects each chip's first `P` contiguous rows.
        unsafe { input.view().reshape::<TwoChips, m![P # S, Width]>() }
            .to_hbm_view(&mut device.tdma, local.view_mut());
        let mut gathered: HbmTensor<
            bf16,
            Broadcast<2>,
            m![{ Symbol<crate::tensor::parallel::Shard<2>> }, P, Width],
        > = HbmTensor::new();
        local
            .view()
            .to_hbm_view(&mut device.tdma, gathered.view_mut());
        let mut replicated: HbmTensor<bf16, TwoChips, m![P, Width]> = HbmTensor::new();
        // SAFETY: `Broadcast<2>` holds identical chip-0 rows on both chips, matching `TwoChips`.
        unsafe {
            gathered
                .view()
                .reshape::<TwoChips, m![{ Symbol<crate::tensor::parallel::Shard<2>> }, P, Width]>()
        }
        .tile::<TwoChips, 1, m![
            { Symbol<crate::tensor::parallel::Shard<2>> } = 1 # 2,
            P,
            Width
        ]>(0)
        .to_hbm_view(&mut device.tdma, replicated.view_mut());
        Op::forward(self, device, &crate::tensor::live::Small(replicated))
    }
}

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Op<&HbmTensor<D, Chips, m![R, Width]>>
    for Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = RowDm<bf16, R, Width, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        let weight =
            super::dm_tile_feature::<R, Width, VECTORS, Chips>(device, self.0.weight.tensor());
        super::tile_loop_to_dm::<D, R, Width, VECTORS, Chips>(
            device,
            input,
            |device, rows, normalized| {
                let mean: DmTensor<
                    f32,
                    Chips,
                    m![R / ({ Symbol<Half<R>> })],
                    m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                    m![1 # 8],
                > = Squares::<
                    TileLanes<Width>,
                    Width,
                    m![1],
                    m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
                    EPSILON,
                >::of(&mut device.main, rows.view())
                .vector_inter_slice_reduce::<
                    m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                    m![1],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
                // SAFETY: every slice of a row holds the same statistic.
                let mean: DmTile<f32, R, Width, VECTORS, Chips, m![1 # 8]> =
                    unsafe { mean.reshape() };
                let inverse =
                    Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                        .to_vrf::<m![1 # 8]>();
                Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                    .commit_view(normalized.view_mut());
            },
        )
    }
}

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Op<(&HbmTensor<D, Chips, m![R, Width]>, &Value<Chips>)>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&HbmTensor<D, Chips, m![R, Width]>, &Value<Chips>),
    ) -> Self::Output {
        let live = count.extent::<m![R]>();
        if const { R::SIZE > 8 && R::SIZE.is_multiple_of(8) && Lines::<Width, VECTORS>::SIZE >= 4 }
            && live <= 8
        {
            self.forward_prefix::<D, R, 8>(device, input)
        } else if const {
            R::SIZE > 16 && R::SIZE.is_multiple_of(16) && Lines::<Width, VECTORS>::SIZE >= 8
        } && live <= 16
        {
            self.forward_prefix::<D, R, 16>(device, input)
        } else if const {
            R::SIZE > 64 && R::SIZE.is_multiple_of(64) && Lines::<Width, VECTORS>::SIZE >= 32
        } && live <= 64
        {
            self.forward_prefix::<D, R, 64>(device, input)
        } else {
            Module::forward(self, device, (), &mut (), input)
        }
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, T>
    RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn forward_prefix<D, R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> HbmTensor<bf16, Chips, m![R, Width]>
    where
        D: MaterializableScalar + FetchCast<f32>,
    {
        #[derive(Clone, Debug)]
        struct PrefixRows<const N: usize>;
        impl<const N: usize> AxisName for PrefixRows<N> {
            const NAME: Ident = Ident::new("NormPrefixRows");
            const SIZE: usize = N;
        }
        #[derive(Clone, Debug)]
        struct PrefixHalf<const N: usize>;
        impl<const N: usize> AxisName for PrefixHalf<N> {
            const NAME: Ident = Ident::new("NormPrefixHalf");
            const SIZE: usize = if N <= 8 { N } else { N / 2 };
        }
        type Pr<const N: usize> = Symbol<PrefixRows<N>>;
        type Ph<const N: usize> = Symbol<PrefixHalf<N>>;
        type PrefixTile<E, D2, R2, W2, C2, const N: usize> = DmTensor<
            D2,
            C2,
            m![R2 % ({ Pr<N> }) / ({ Ph<N> }) # 2],
            m![
                R2 % ({ Ph<N> }) # ({ Symbol<Lines<W2, VECTORS>> }),
                W2 / (W2 / ({ Symbol<TileParts<W2, VECTORS>> }))
            ],
            E,
        >;

        let w_dm: PrefixTile<TilePart<Width, VECTORS>, bf16, R, Width, Chips, P> =
            self.weight.tensor().view().to_dm(&mut device.tdma);
        let weight: VrfTensor<
            f32,
            Chips,
            m![R % ({ Pr<P> }) / ({ Ph<P> }) # 2],
            m![
                R % ({ Ph<P> }) # ({ Symbol<Lines<Width, VECTORS>> }),
                Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
            ],
            TilePart<Width, VECTORS>,
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
            .to_vrf::<TilePart<Width, VECTORS>>();

        let rows: PrefixTile<TilePart<Width, VECTORS>, D, R, Width, Chips, P> = input
            .view()
            .tile::<m![R / ({ Pr<P> })], 1, m![
                R / ({ Pr<P> }) = 1 # (R / ({ Pr<P> })),
                R % ({ Pr<P> }),
                Width
            ]>(0)
            .to_dm(&mut device.tdma);
        let mean: DmTensor<
            f32,
            Chips,
            m![R % ({ Pr<P> }) / ({ Ph<P> }) # 2],
            m![
                R % ({ Ph<P> }) # ({ Symbol<Lines<Width, VECTORS>> }),
                { Symbol<TileParts<Width, VECTORS>> }
            ],
            m![1 # 8],
        > = Squares::<
            TileLanes<Width>,
            Width,
            m![1],
            m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
            EPSILON,
        >::of(&mut device.main, rows.view())
        .vector_inter_slice_reduce::<m![
            R % ({ Ph<P> }) # ({ Symbol<Lines<Width, VECTORS>> }),
            { Symbol<TileParts<Width, VECTORS>> }
        ], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        // SAFETY: every slice of a row holds the same statistic.
        let mean: PrefixTile<m![1 # 8], f32, R, Width, Chips, P> = unsafe { mean.reshape() };
        let inverse = Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
            .to_vrf::<m![1 # 8]>();
        let normalized: PrefixTile<TilePart<Width, VECTORS>, bf16, R, Width, Chips, P> =
            Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                .commit();
        let mut output = HbmTensor::new();
        normalized.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<m![R / ({ Pr<P> })], 1, m![
                R / ({ Pr<P> }) = 1 #{!} (R / ({ Pr<P> })),
                R % ({ Pr<P> }),
                Width
            ]>(0),
        );
        output
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StagedRows<W, const V: usize, const P: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize, const P: usize> AxisName for StagedRows<W, V, P> {
    const NAME: Ident = Ident::new("NormStagedRows");
    const SIZE: usize = Lines::<W, V>::SIZE / (256 / P);
}

pub(crate) type QuantStagedDm<R, W, const P: usize, Chips> = DmTensor<
    f8e4m3,
    Chips,
    m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
    m![
        R % ({ Symbol<Lines<W, VECTORS>> }) / ({ Symbol<StagedRows<W, VECTORS, P>> }),
        W / ({ Symbol<KChunk<W, P>> })
    ],
    m![
        R % ({ Symbol<StagedRows<W, VECTORS, P>> }),
        W % ({ Symbol<KChunk<W, P>> })
    ],
>;
pub(crate) type QuantScaleDm<R, W, Chips> = DmTensor<
    f32,
    Chips,
    m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
    m![
        R % ({ Symbol<Lines<W, VECTORS>> }) / 8 # ({ Symbol<Lines<W, VECTORS>> }),
        W / (W / ({ Symbol<TileParts<W, VECTORS>> }))
    ],
    m![R % 8],
>;

fn quantize_norm_tiles<
    D,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
>(
    device: &mut Device,
    weight_hbm: &HbmTensor<bf16, Chips, m![Width]>,
    input: &HbmTensor<D, Chips, m![R, Width]>,
    live_tiles: Option<usize>,
) -> QuantizedRows<R, Width, P, Chips>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Tr<W> = Symbol<TileRows<W, VECTORS>>;
    type Kc<W, const P: usize> = Symbol<KChunk<W, P>>;

    const {
        assert!(TileRows::<Width, VECTORS>::SIZE == 128);
        assert!(R::SIZE.is_multiple_of(128));
        assert!(Width::SIZE.is_multiple_of(P));
        assert!(P.is_multiple_of(TileParts::<Width, VECTORS>::SIZE));
        assert!(256usize.is_multiple_of(P));
        assert!(KChunk::<Width, P>::SIZE.is_multiple_of(8));
    }

    let tiles = R::SIZE / 128;
    let weight = super::tile_feature::<R, Width, VECTORS, Chips>(device, weight_hbm);
    let mut codes: HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, Width / ({ Kc<Width, P> }), R % 128, Width % ({ Kc<Width, P> })],
    > = HbmTensor::new();
    let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

    let load = |device: &mut Device, at: usize, tile: &mut Tile<D, R, Width, VECTORS, Chips>| {
        input
            .view()
            .tile::<m![R / ({ Tr<Width> })], 1, m![
                R / ({ Tr<Width> }) = 1 # (R / ({ Tr<Width> })),
                R % ({ Tr<Width> }),
                Width
            ]>(at)
            .to_dm_view(&mut device.tdma, tile.view_mut());
    };
    let mut store = |device: &mut Device,
                     staged: &QuantStagedDm<R, Width, P, Chips>,
                     packed_scales: &QuantScaleDm<R, Width, Chips>,
                     at: usize| {
        staged.view().to_hbm_view(
            &mut device.tdma,
            codes.view_mut().tile::<m![R / 128], 1, m![
                R / 128 = 1 #{!} (R / 128),
                Width / ({ Kc<Width, P> }),
                R % 128,
                Width % ({ Kc<Width, P> })
            ]>(at),
        );
        packed_scales
            .view()
            .slice_tile::<m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))], 1, m![
                R % ({ Symbol<Lines<Width, VECTORS>> }) / 8
                    # ({ Symbol<Lines<Width, VECTORS>> }),
                Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> })) =
                    1 # ({ Symbol<TileParts<Width, VECTORS>> })
            ]>(0)
            .to_hbm_view(
                &mut device.tdma,
                scales
                    .view_mut()
                    .tile::<m![R / 128], 1, m![R / 128 = 1 #{!} (R / 128), R % 128]>(at),
            );
    };

    let (mut first, mut second): (
        Tile<D, R, Width, VECTORS, Chips>,
        Tile<D, R, Width, VECTORS, Chips>,
    ) = (DmTensor::new(), DmTensor::new());
    load(&mut *device, 0, &mut first);
    if let Some(count) = live_tiles {
        if count <= 1 {
            let (staged_a, scales_a) =
                quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &first, &weight);
            store(&mut *device, &staged_a, &scales_a, 0);
        } else if count == tiles {
            load(&mut *device, 1, &mut second);
            #[unroll]
            for pair in 0..tiles / 2 {
                let at = 2 * pair;
                let (staged_a, scales_a) = quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(
                    &mut *device,
                    &first,
                    &weight,
                );
                load(&mut *device, (at + 2).min(tiles - 1), &mut first);
                store(&mut *device, &staged_a, &scales_a, at);
                let (staged_b, scales_b) = quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(
                    &mut *device,
                    &second,
                    &weight,
                );
                load(&mut *device, (at + 3).min(tiles - 1), &mut second);
                store(&mut *device, &staged_b, &scales_b, at + 1);
            }
            if const { (R::SIZE / 128) % 2 == 1 } {
                let (staged_a, scales_a) = quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(
                    &mut *device,
                    &first,
                    &weight,
                );
                store(&mut *device, &staged_a, &scales_a, tiles - 1);
            }
        } else {
            let (staged_a, scales_a) =
                quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &first, &weight);
            store(&mut *device, &staged_a, &scales_a, 0);
            for step in 0..count - 1 {
                load(&mut *device, step + 1, &mut first);
                let (staged_a, scales_a) = quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(
                    &mut *device,
                    &first,
                    &weight,
                );
                store(&mut *device, &staged_a, &scales_a, step + 1);
            }
        }
    } else if const { R::SIZE / 128 == 1 } {
        let (staged_a, scales_a) =
            quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &first, &weight);
        store(&mut *device, &staged_a, &scales_a, 0);
    } else if const { R::SIZE / 128 == 2 } {
        load(&mut *device, 1, &mut second);
        let (staged_a, scales_a) =
            quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &first, &weight);
        store(&mut *device, &staged_a, &scales_a, 0);
        let (staged_b, scales_b) =
            quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &second, &weight);
        store(&mut *device, &staged_b, &scales_b, 1);
    } else {
        load(&mut *device, 1, &mut second);
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            let (staged_a, scales_a) =
                quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &first, &weight);
            load(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &staged_a, &scales_a, at);
            let (staged_b, scales_b) =
                quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &second, &weight);
            load(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &staged_b, &scales_b, at + 1);
        }
        if const { (R::SIZE / 128) % 2 == 1 } {
            let (staged_a, scales_a) =
                quantize_f32_tile::<D, Width, R, EPSILON, P, Chips>(&mut *device, &first, &weight);
            store(&mut *device, &staged_a, &scales_a, tiles - 1);
        }
    }
    QuantizedRows { codes, scales }
}

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M, T>
    Op<&HbmTensor<D, Chips, m![R, Width]>>
    for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>, P>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = QuantizedRows<R, Width, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        quantize_norm_tiles::<D, Width, R, EPSILON, P, Chips>(
            device,
            self.0.weight.tensor(),
            input,
            None,
        )
    }
}

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M, T>
    Op<(&HbmTensor<D, Chips, m![R, Width]>, &Value<Chips>)>
    for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>, P>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = QuantizedRows<R, Width, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&HbmTensor<D, Chips, m![R, Width]>, &Value<Chips>),
    ) -> Self::Output {
        let raw_live = count.extent::<m![R]>();
        let live_tiles = if raw_live == 0 {
            1
        } else {
            (raw_live + 127) / 128
        };
        quantize_norm_tiles::<D, Width, R, EPSILON, P, Chips>(
            device,
            self.0.weight.tensor(),
            input,
            Some(live_tiles),
        )
    }
}

fn quantize_residual_prefix_c0<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    weight_hbm: &HbmTensor<bf16, Chips, m![Width]>,
    residual: &HbmTensor<bf16, Chips, m![R, Width]>,
    branch: &HbmTensor<bf16, Chips, m![R, Width]>,
    updated: &mut HbmTensor<bf16, Chips, m![R, Width]>,
    codes: &mut HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, Width / ({ Symbol<KChunk<Width, P>> }), R % 128, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    scales: &mut HbmTensor<f32, Chips, m![R]>,
) {
    #[derive(Clone, Debug)]
    struct C0Rows<const N: usize>;
    impl<const N: usize> AxisName for C0Rows<N> {
        const NAME: Ident = Ident::new("NormC0Rows");
        const SIZE: usize = N;
    }
    #[derive(Clone, Debug)]
    struct C0Slots<const P0: usize, const N: usize>;
    impl<const P0: usize, const N: usize> AxisName for C0Slots<P0, N> {
        const NAME: Ident = Ident::new("NormC0Slots");
        const SIZE: usize = {
            let max = 256 / P0;
            if N <= max { N } else { max }
        };
    }
    #[derive(Clone, Debug)]
    struct C0Rps<const P0: usize, const N: usize>;
    impl<const P0: usize, const N: usize> AxisName for C0Rps<P0, N> {
        const NAME: Ident = Ident::new("NormC0Rps");
        const SIZE: usize = N / C0Slots::<P0, N>::SIZE;
    }
    #[derive(Clone, Debug)]
    struct C0SlotPad<const P0: usize>;
    impl<const P0: usize> AxisName for C0SlotPad<P0> {
        const NAME: Ident = Ident::new("NormC0SlotPad");
        const SIZE: usize = 256 / P0;
    }
    #[derive(Clone, Debug)]
    struct C0Parts<const P0: usize>;
    impl<const P0: usize> AxisName for C0Parts<P0> {
        const NAME: Ident = Ident::new("NormC0Parts");
        const SIZE: usize = P0;
    }
    type Cr<const N: usize> = Symbol<C0Rows<N>>;
    type Rps<const P0: usize, const N: usize> = Symbol<C0Rps<P0, N>>;
    type Sp<const P0: usize> = Symbol<C0SlotPad<P0>>;
    type Kc<W, const P0: usize> = Symbol<KChunk<W, P0>>;
    type Cp<const P0: usize> = Symbol<C0Parts<P0>>;
    type Sl<R0, W0, const N: usize, const P0: usize> = m![
        R0 % ({ Cr<N> }) / ({ Rps<P0, N> }) # ({ Sp<P0> }),
        W0 / ({ Kc<W0, P0> })
    ];
    type TileC0<
        D0,
        R0,
        W0,
        C,
        const N: usize,
        const P0: usize,
        E = m![R0 % ({ Rps<P0, N> }), W0 % ({ Kc<W0, P0> })],
    > = DmTensor<D0, C, m![1 # 2], Sl<R0, W0, N, P0>, E>;

    const {
        assert!(R::SIZE.is_multiple_of(128));
        assert!(256usize.is_multiple_of(P));
        assert!(Width::SIZE.is_multiple_of(P));
        assert!(KChunk::<Width, P>::SIZE.is_multiple_of(16));
        assert!(C0 <= 128 && C0.is_multiple_of(8));
        assert!(C0.is_multiple_of(C0Slots::<P, C0>::SIZE));
    }

    let w_dm: TileC0<bf16, R, Width, Chips, C0, P, m![Width % ({ Kc<Width, P> })]> =
        weight_hbm.to_dm(&mut device.tdma);
    let weight: VrfTensor<
        f32,
        Chips,
        m![1 # 2],
        Sl<R, Width, C0, P>,
        m![Width % ({ Kc<Width, P> })],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .to_vrf();
    let abs_weight: VrfTensor<
        f32,
        Chips,
        m![1 # 2],
        Sl<R, Width, C0, P>,
        m![Width % ({ Kc<Width, P> })],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_final()
        .to_vrf();
    drop(w_dm);

    let mut lhs: TileC0<bf16, R, Width, Chips, C0, P> = DmTensor::new();
    let mut rhs: TileC0<bf16, R, Width, Chips, C0, P> = DmTensor::new();
    // SAFETY: `C0 # R` selects rows `0..C0` without reading the rest of the envelope.
    unsafe {
        residual
            .view()
            .reshape::<Chips, m![R % ({ Cr<C0> }) # R, Width]>()
    }
    .to_dm_view(&mut device.tdma, lhs.view_mut());
    // SAFETY: `C0 # R` selects rows `0..C0` without reading the rest of the envelope.
    unsafe {
        branch
            .view()
            .reshape::<Chips, m![R % ({ Cr<C0> }) # R, Width]>()
    }
    .to_dm_view(&mut device.tdma, rhs.view_mut());

    axes![Summand = 2];
    let sum: TileC0<bf16, R, Width, Chips, C0, P> = crate::ops::pointwise::add::Add::stream::<
        bf16,
        m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 8, Summand],
        m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 8],
        m![Width % 8],
        Summand,
        _,
        _,
        _,
        _,
    >(device, (lhs.view(), rhs.view()))
    .cast::<bf16, m![Width % 8 # 16]>()
    .commit_trim::<m![Width % 8]>()
    .commit();
    drop(lhs);
    drop(rhs);

    // SAFETY: `C0 # R` writes rows `0..C0` directly to the updated residual.
    let updated_dst = unsafe {
        updated
            .view_mut()
            .reshape::<Chips, m![R % ({ Cr<C0> }) # R, Width]>()
    };
    sum.view().to_hbm_view(&mut device.tdma, updated_dst);

    type C0Lanes<R0, W0, const P0: usize, const N: usize> = super::Lanes<
        m![R0 % ({ Rps<P0, N> }), W0 % ({ Kc<W0, P0> }) / 8],
        m![W0 % 8],
        m![R0 % ({ Rps<P0, N> }), W0 % ({ Kc<W0, P0> }) / 4],
        m![W0 % 4],
        m![R0 % ({ Rps<P0, N> }), W0 % ({ Kc<W0, P0> }) / 16],
        m![W0 % 16],
        m![W0 % 8 # 16],
    >;
    let mean: DmTensor<
        f32,
        Chips,
        m![1 # 2],
        m![R % ({ Cr<C0> }) / ({ Rps<P, C0> }) # ({ Sp<P> }), { Cp<P> }],
        m![R % ({ Rps<P, C0> }), 1 # 8],
    > = Squares::<
        C0Lanes<R, Width, P, C0>,
        Width,
        m![R % ({ Rps<P, C0> })],
        m![Width / ({ Kc<Width, P> })],
        EPSILON,
    >::of(&mut device.main, sum.view())
    .vector_inter_slice_reduce::<
        m![R % ({ Cr<C0> }) / ({ Rps<P, C0> }) # ({ Sp<P> }), { Cp<P> }],
        m![R % ({ Rps<P, C0> })],
    >(InterSliceReduceOpF32::Add)
    .vector_final()
    .commit_trim::<m![1 # 8]>()
    .commit();
    // SAFETY: every slice of a row holds the same reduced mean square across `P` chunks.
    let mean_tile: TileC0<f32, R, Width, Chips, C0, P, m![R % ({ Rps<P, C0> }), 1 # 8]> =
        unsafe { mean.reshape() };
    let inverse = Root::<m![R % ({ Rps<P, C0> })], m![1 # 8]>::of(
        &mut device.sub,
        mean_tile.view(),
        |square| square,
    )
    .to_vrf::<m![R % ({ Rps<P, C0> }), 1 # 8]>();
    drop(mean_tile);

    let max_xw: DmTensor<
        f32,
        Chips,
        m![1 # 2],
        m![R % ({ Cr<C0> }) / ({ Rps<P, C0> }) # ({ Sp<P> }), { Cp<P> }],
        m![R % ({ Rps<P, C0> }), 1 # 8],
    > = device
        .main
        .begin(sum.view())
        .fetch::<m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<
            m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 4],
            m![Width % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &abs_weight)
        .vector_intra_slice_reduce::<Width, m![R % ({ Rps<P, C0> })], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<
            m![R % ({ Cr<C0> }) / ({ Rps<P, C0> }) # ({ Sp<P> }), { Cp<P> }],
            m![R % ({ Rps<P, C0> })],
        >(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(abs_weight);
    // SAFETY: every slice of a row holds the same max weighted magnitude across `P` chunks.
    let max_xw_tile: TileC0<f32, R, Width, Chips, C0, P, m![R % ({ Rps<P, C0> }), 1 # 8]> =
        unsafe { max_xw.reshape() };
    let row_scale_tile: TileC0<f32, R, Width, Chips, C0, P, m![R % ({ Rps<P, C0> }), 1 # 8]> =
        device
            .main
            .begin(max_xw_tile.view())
            .fetch::<m![R % ({ Rps<P, C0> })], m![1 # 8]>()
            .collect::<m![R % ({ Rps<P, C0> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0_f32 / 448.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    drop(max_xw_tile);
    let combined_vrf: VrfTensor<
        f32,
        Chips,
        m![1 # 2],
        Sl<R, Width, C0, P>,
        m![R % ({ Rps<P, C0> }), 1 # 8],
    > = device
        .sub
        .begin(row_scale_tile.view())
        .fetch::<m![R % ({ Rps<P, C0> })], m![1 # 8]>()
        .collect::<m![R % ({ Rps<P, C0> })], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, &inverse)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    drop(inverse);
    let q_tile: TileC0<f8e4m3, R, Width, Chips, C0, P> = device
        .main
        .begin(sum.view())
        .fetch::<m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 4],
            m![Width % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &combined_vrf)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight)
        .vector_widen_concat::<
            m![R % ({ Rps<P, C0> }), Width % ({ Kc<Width, P> }) / 8],
            m![Width % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![Width % 8 # 32]>()
        .commit_trim::<m![Width % 8]>()
        .commit();
    drop(sum);
    drop(combined_vrf);
    drop(weight);

    // SAFETY: tile 0 holds rows `0..128` per K chunk; `C0 # 128` writes rows `0..C0` contiguously.
    let codes_dst = unsafe {
        codes
            .view_mut()
            .tile::<m![R / 128], 1, m![
                R / 128 = 1 #{!} (R / 128),
                Width / ({ Kc<Width, P> }),
                R % 128,
                Width % ({ Kc<Width, P> })
            ]>(0)
            .reshape::<Chips, m![
                R / 128 = 1 #{!} (R / 128),
                Width / ({ Kc<Width, P> }),
                R % ({ Cr<C0> }) # 128,
                Width % ({ Kc<Width, P> })
            ]>()
    };
    q_tile.view().to_hbm_view(&mut device.tdma, codes_dst);
    drop(q_tile);

    // SAFETY: `C0 # R` writes scales for rows `0..C0`.
    let scales_dst = unsafe {
        scales
            .view_mut()
            .reshape::<Chips, m![R % ({ Cr<C0> }) # R]>()
    };
    let mut gathered: DmTensor<f32, Chips, m![1 # 2], m![1 # 256], m![R % ({ Cr<C0> }), 1 # 8]> =
        DmTensor::new();
    row_scale_tile
        .view()
        .slice_tile::<m![Width / ({ Kc<Width, P> })], 1, m![
            R % ({ Cr<C0> }) / ({ Rps<P, C0> }) # ({ Sp<P> }),
            Width / ({ Kc<Width, P> }) = 1 # (Width / ({ Kc<Width, P> }))
        ]>(0)
        .to_dm_view(&mut device.tdma, gathered.view_mut());
    drop(row_scale_tile);
    let packed: DmTensor<f32, Chips, m![1 # 2], m![1 # 256], m![R % ({ Cr<C0> })]> = device
        .main
        .begin(gathered.view())
        .fetch::<m![R % ({ Cr<C0> })], m![1 # 8]>()
        .collect::<m![R % ({ Cr<C0> })], m![1 # 8]>()
        .transpose::<m![R % ({ Cr<C0> }) / 2], m![R % 2 # 8]>()
        .commit_trim::<m![R % 2]>()
        .commit();
    packed.view().to_hbm_view(&mut device.tdma, scales_dst);
}

fn quantize_residual_2cl_kchunk<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
>(
    device: &mut Device,
    weight_hbm: &HbmTensor<bf16, Chips, m![Width]>,
    residual: &HbmTensor<bf16, Chips, m![R, Width]>,
    branch: &HbmTensor<bf16, Chips, m![R, Width]>,
    live_tiles256: usize,
    updated: &mut HbmTensor<bf16, Chips, m![R, Width]>,
    codes: &mut HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, Width / ({ Symbol<KChunk<Width, P>> }), R % 128, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    scales: &mut HbmTensor<f32, Chips, m![R]>,
) {
    #[derive(Clone, Debug)]
    struct KParts<const P0: usize>;
    impl<const P0: usize> AxisName for KParts<P0> {
        const NAME: Ident = Ident::new("Norm2ClParts");
        const SIZE: usize = P0;
    }
    #[derive(Clone, Debug)]
    struct Rows2Cl<const P0: usize>;
    impl<const P0: usize> AxisName for Rows2Cl<P0> {
        const NAME: Ident = Ident::new("Norm2ClRows");
        const SIZE: usize = if P0 >= 16 && P0 <= 256 { P0 / 2 } else { 16 };
    }
    type Kc<W, const P0: usize> = Symbol<KChunk<W, P0>>;
    type Kp<const P0: usize> = Symbol<KParts<P0>>;
    type R2<const P0: usize> = Symbol<Rows2Cl<P0>>;
    type Cl<R0> = m![R0 % 256 / 128];
    type Sl<R0, W0, const P0: usize> = m![R0 % 128 / ({ R2<P0> }), W0 / ({ Kc<W0, P0> })];
    type Tile2Cl<D0, R0, W0, C, const P0: usize, E = m![R0 % ({ R2<P0> }), W0 % ({ Kc<W0, P0> })]> =
        DmTensor<D0, C, Cl<R0>, Sl<R0, W0, P0>, E>;
    type Lanes2Cl<R0, W0, const P0: usize> = super::Lanes<
        m![R0 % ({ R2<P0> }), W0 % ({ Kc<W0, P0> }) / 8],
        m![W0 % 8],
        m![R0 % ({ R2<P0> }), W0 % ({ Kc<W0, P0> }) / 4],
        m![W0 % 4],
        m![R0 % ({ R2<P0> }), W0 % ({ Kc<W0, P0> }) / 16],
        m![W0 % 16],
        m![W0 % 8 # 16],
    >;

    const {
        assert!(P >= 16 && 256usize.is_multiple_of(P));
        assert!(R::SIZE.is_multiple_of(256));
        assert!(Width::SIZE.is_multiple_of(P));
        assert!(KChunk::<Width, P>::SIZE.is_multiple_of(16));
    }

    let w_dm: Tile2Cl<bf16, R, Width, Chips, P, m![Width % ({ Kc<Width, P> })]> =
        weight_hbm.to_dm(&mut device.tdma);
    let weight: VrfTensor<f32, Chips, Cl<R>, Sl<R, Width, P>, m![Width % ({ Kc<Width, P> })]> =
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
            .to_vrf();
    let abs_weight: VrfTensor<f32, Chips, Cl<R>, Sl<R, Width, P>, m![Width % ({ Kc<Width, P> })]> =
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
            .vector_final()
            .to_vrf();
    drop(w_dm);

    let load_pair = |device: &mut Device,
                     at: usize,
                     lhs: &mut Tile2Cl<bf16, R, Width, Chips, P>,
                     rhs: &mut Tile2Cl<bf16, R, Width, Chips, P>| {
        residual
            .view()
            .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, Width]>(at)
            .to_dm_view(&mut device.tdma, lhs.view_mut());
        branch
            .view()
            .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, Width]>(at)
            .to_dm_view(&mut device.tdma, rhs.view_mut());
    };

    let mut run_tile = |device: &mut Device,
                        lhs: &Tile2Cl<bf16, R, Width, Chips, P>,
                        rhs: &Tile2Cl<bf16, R, Width, Chips, P>,
                        at: usize| {
        axes![Summand = 2];
        let sum: Tile2Cl<bf16, R, Width, Chips, P> = crate::ops::pointwise::add::Add::stream::<
            bf16,
            m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 8, Summand],
            m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 8],
            m![Width % 8],
            Summand,
            _,
            _,
            _,
            _,
        >(device, (lhs.view(), rhs.view()))
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit();

        sum.view().to_hbm_view(
            &mut device.tdma,
            updated
                .view_mut()
                .tile::<m![R / 256], 1, m![R / 256 = 1 #{!} (R / 256), R % 256, Width]>(at),
        );

        let mean: DmTensor<
            f32,
            Chips,
            Cl<R>,
            m![R % 128 / ({ R2<P> }), { Kp<P> }],
            m![R % ({ R2<P> }), 1 # 8],
        > = Squares::<
            Lanes2Cl<R, Width, P>,
            Width,
            m![R % ({ R2<P> })],
            m![Width / ({ Kc<Width, P> })],
            EPSILON,
        >::of(&mut device.main, sum.view())
        .vector_inter_slice_reduce::<m![R % 128 / ({ R2<P> }), { Kp<P> }], m![R % ({ R2<P> })]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        // SAFETY: every KChunk slice of a row holds the identical mean square.
        let mean_tile: Tile2Cl<f32, R, Width, Chips, P, m![R % ({ R2<P> }), 1 # 8]> =
            unsafe { mean.reshape() };
        let inverse =
            Root::<m![R % ({ R2<P> })], m![1 # 8]>::of(&mut device.sub, mean_tile.view(), |sq| sq)
                .to_vrf::<m![R % ({ R2<P> }), 1 # 8]>();
        drop(mean_tile);

        let max_xw: DmTensor<
            f32,
            Chips,
            Cl<R>,
            m![R % 128 / ({ R2<P> }), { Kp<P> }],
            m![R % ({ R2<P> }), 1 # 8],
        > = device
            .main
            .begin(sum.view())
            .fetch::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
            .vector_narrow_split::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 4], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &abs_weight)
            .vector_intra_slice_reduce::<Width, m![R % ({ R2<P> })], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<m![R % 128 / ({ R2<P> }), { Kp<P> }], m![R % ({ R2<P> })]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: every KChunk slice of a row holds the identical max weighted magnitude.
        let max_xw_tile: Tile2Cl<f32, R, Width, Chips, P, m![R % ({ R2<P> }), 1 # 8]> =
            unsafe { max_xw.reshape() };
        let row_scale_tile: Tile2Cl<f32, R, Width, Chips, P, m![R % ({ R2<P> }), 1 # 8]> = device
            .main
            .begin(max_xw_tile.view())
            .fetch::<m![R % ({ R2<P> })], m![1 # 8]>()
            .collect::<m![R % ({ R2<P> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0_f32 / 448.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(max_xw_tile);
        let combined_vrf: VrfTensor<
            f32,
            Chips,
            Cl<R>,
            Sl<R, Width, P>,
            m![R % ({ R2<P> }), 1 # 8],
        > = device
            .sub
            .begin(row_scale_tile.view())
            .fetch::<m![R % ({ R2<P> })], m![1 # 8]>()
            .collect::<m![R % ({ R2<P> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, &inverse)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(inverse);
        let q_tile: Tile2Cl<f8e4m3, R, Width, Chips, P> = device
            .main
            .begin(sum.view())
            .fetch::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 4], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &combined_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight)
            .vector_widen_concat::<m![R % ({ R2<P> }), Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![Width % 8 # 32]>()
            .commit_trim::<m![Width % 8]>()
            .commit();
        drop(sum);
        drop(combined_vrf);

        // SAFETY: `R / 128 == (R / 256) * (R % 256 / 128)`; each slice writes `R2` contiguous rows.
        let codes_dst = unsafe {
            codes.view_mut().reshape::<Chips, m![
                R / 256,
                R % 256 / 128,
                Width / ({ Kc<Width, P> }),
                R % 128,
                Width % ({ Kc<Width, P> })
            ]>()
        }
        .tile::<m![R / 256], 1, m![
            R / 256 = 1 #{!} (R / 256),
            R % 256 / 128,
            Width / ({ Kc<Width, P> }),
            R % 128,
            Width % ({ Kc<Width, P> })
        ]>(at);
        q_tile.view().to_hbm_view(&mut device.tdma, codes_dst);
        drop(q_tile);

        let mut gathered: DmTensor<
            f32,
            Chips,
            Cl<R>,
            m![R % 128 / ({ R2<P> }) # 256],
            m![R % ({ R2<P> }), 1 # 8],
        > = DmTensor::new();
        row_scale_tile
            .view()
            .slice_tile::<m![Width / ({ Kc<Width, P> })], 1, m![
                R % 128 / ({ R2<P> }),
                Width / ({ Kc<Width, P> }) = 1 # (Width / ({ Kc<Width, P> }))
            ]>(0)
            .to_dm_view(&mut device.tdma, gathered.view_mut());
        drop(row_scale_tile);
        let packed: DmTensor<
            f32,
            Chips,
            Cl<R>,
            m![R % 128 / ({ R2<P> }) # 256],
            m![R % ({ R2<P> })],
        > = device
            .main
            .begin(gathered.view())
            .fetch::<m![R % ({ R2<P> })], m![1 # 8]>()
            .collect::<m![R % ({ R2<P> })], m![1 # 8]>()
            .transpose::<m![R % ({ R2<P> }) / 2], m![R % 2 # 8]>()
            .commit_trim::<m![R % 2]>()
            .commit();
        drop(gathered);
        packed.view().to_hbm_view(
            &mut device.tdma,
            scales
                .view_mut()
                .tile::<m![R / 256], 1, m![R / 256 = 1 #{!} (R / 256), R % 256]>(at),
        );
    };

    let tiles = R::SIZE / 256;
    if live_tiles256 <= 1 {
        let (mut lhs_a, mut rhs_a): (
            Tile2Cl<bf16, R, Width, Chips, P>,
            Tile2Cl<bf16, R, Width, Chips, P>,
        ) = (DmTensor::new(), DmTensor::new());
        load_pair(device, 0, &mut lhs_a, &mut rhs_a);
        run_tile(device, &lhs_a, &rhs_a, 0);
    } else if live_tiles256 == tiles {
        let (mut lhs_a, mut rhs_a): (
            Tile2Cl<bf16, R, Width, Chips, P>,
            Tile2Cl<bf16, R, Width, Chips, P>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut lhs_b, mut rhs_b): (
            Tile2Cl<bf16, R, Width, Chips, P>,
            Tile2Cl<bf16, R, Width, Chips, P>,
        ) = (DmTensor::new(), DmTensor::new());
        load_pair(device, 0, &mut lhs_a, &mut rhs_a);
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            load_pair(device, at + 1, &mut lhs_b, &mut rhs_b);
            run_tile(device, &lhs_a, &rhs_a, at);
            if at + 2 < tiles {
                load_pair(device, at + 2, &mut lhs_a, &mut rhs_a);
            }
            run_tile(device, &lhs_b, &rhs_b, at + 1);
        }
        if const { (R::SIZE / 256) % 2 == 1 } {
            run_tile(device, &lhs_a, &rhs_a, tiles - 1);
        }
    } else {
        for at in 0..live_tiles256 {
            let (mut lhs_a, mut rhs_a): (
                Tile2Cl<bf16, R, Width, Chips, P>,
                Tile2Cl<bf16, R, Width, Chips, P>,
            ) = (DmTensor::new(), DmTensor::new());
            load_pair(device, at, &mut lhs_a, &mut rhs_a);
            run_tile(device, &lhs_a, &rhs_a, at);
        }
    }
}

impl<Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M, T>
    Op<(
        &HbmTensor<bf16, Chips, m![R, Width]>,
        &HbmTensor<bf16, Chips, m![R, Width]>,
        &Value<Chips>,
    )> for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>, P>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, Width]>,
        QuantizedRows<R, Width, P, Chips>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (residual, branch, count): (
            &HbmTensor<bf16, Chips, m![R, Width]>,
            &HbmTensor<bf16, Chips, m![R, Width]>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        type Tr<W> = Symbol<TileRows<W, VECTORS>>;
        type Kc<W, const P: usize> = Symbol<KChunk<W, P>>;

        const {
            assert!(TileRows::<Width, VECTORS>::SIZE == 128);
            assert!(R::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(P));
            assert!(P.is_multiple_of(TileParts::<Width, VECTORS>::SIZE));
            assert!(256usize.is_multiple_of(P));
            assert!(KChunk::<Width, P>::SIZE.is_multiple_of(8));
        }

        let raw_live = count.extent::<m![R]>();
        let mut updated: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
        let mut codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, Width / ({ Kc<Width, P> }), R % 128, Width % ({ Kc<Width, P> })],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

        if const {
            (P == 32 || P == 64)
                && KChunk::<Width, P>::SIZE.is_multiple_of(16)
                && R::SIZE.is_multiple_of(256)
        } && raw_live <= 128
        {
            if raw_live <= 8 {
                quantize_residual_prefix_c0::<Width, R, EPSILON, P, Chips, 8>(
                    device,
                    self.0.weight.tensor(),
                    residual,
                    branch,
                    &mut updated,
                    &mut codes,
                    &mut scales,
                );
            } else if raw_live <= 32 {
                quantize_residual_prefix_c0::<Width, R, EPSILON, P, Chips, 32>(
                    device,
                    self.0.weight.tensor(),
                    residual,
                    branch,
                    &mut updated,
                    &mut codes,
                    &mut scales,
                );
            } else if raw_live <= 64 {
                quantize_residual_prefix_c0::<Width, R, EPSILON, P, Chips, 64>(
                    device,
                    self.0.weight.tensor(),
                    residual,
                    branch,
                    &mut updated,
                    &mut codes,
                    &mut scales,
                );
            } else {
                quantize_residual_prefix_c0::<Width, R, EPSILON, P, Chips, 128>(
                    device,
                    self.0.weight.tensor(),
                    residual,
                    branch,
                    &mut updated,
                    &mut codes,
                    &mut scales,
                );
            }
        } else if const {
            (P == 32 || P == 64)
                && KChunk::<Width, P>::SIZE.is_multiple_of(16)
                && R::SIZE.is_multiple_of(256)
        } {
            let live_tiles256 = if raw_live == 0 {
                1
            } else {
                (raw_live + 255) / 256
            };
            quantize_residual_2cl_kchunk::<Width, R, EPSILON, P, Chips>(
                device,
                self.0.weight.tensor(),
                residual,
                branch,
                live_tiles256,
                &mut updated,
                &mut codes,
                &mut scales,
            );
        } else {
            let live_tiles = if raw_live == 0 {
                1
            } else {
                (raw_live + 127) / 128
            };
            let weight =
                super::tile_feature::<R, Width, VECTORS, Chips>(device, self.0.weight.tensor());

            let load_pair =
                |device: &mut Device,
                 at: usize,
                 lhs: &mut Tile<bf16, R, Width, VECTORS, Chips>,
                 rhs: &mut Tile<bf16, R, Width, VECTORS, Chips>| {
                    residual
                        .view()
                        .tile::<m![R / ({ Tr<Width> })], 1, m![
                            R / ({ Tr<Width> }) = 1 # (R / ({ Tr<Width> })),
                            R % ({ Tr<Width> }),
                            Width
                        ]>(at)
                        .to_dm_view(&mut device.tdma, lhs.view_mut());
                    branch
                        .view()
                        .tile::<m![R / ({ Tr<Width> })], 1, m![
                            R / ({ Tr<Width> }) = 1 # (R / ({ Tr<Width> })),
                            R % ({ Tr<Width> }),
                            Width
                        ]>(at)
                        .to_dm_view(&mut device.tdma, rhs.view_mut());
                };
            let mut add_and_quant = |device: &mut Device,
                                     lhs: &Tile<bf16, R, Width, VECTORS, Chips>,
                                     rhs: &Tile<bf16, R, Width, VECTORS, Chips>,
                                     sum: &mut Tile<bf16, R, Width, VECTORS, Chips>,
                                     staged: &mut QuantStagedDm<R, Width, P, Chips>,
                                     packed_scales: &mut QuantScaleDm<R, Width, Chips>,
                                     at: usize| {
                axes![Summand = 2];
                crate::ops::pointwise::add::Add::stream::<
                    bf16,
                    m![{ TilePart<Width, VECTORS> } / 8, Summand],
                    m![{ TilePart<Width, VECTORS> } / 8],
                    m![Width % 8],
                    Summand,
                    _,
                    _,
                    _,
                    _,
                >(device, (lhs.view(), rhs.view()))
                .cast::<bf16, m![Width % 8 # 16]>()
                .commit_trim::<m![Width % 8]>()
                .commit_view(sum.view_mut());
                sum.view().to_hbm_view(
                    &mut device.tdma,
                    updated.view_mut().tile::<m![R / ({ Tr<Width> })], 1, m![
                        R / ({ Tr<Width> }) = 1 #{!} (R / ({ Tr<Width> })),
                        R % ({ Tr<Width> }),
                        Width
                    ]>(at),
                );
                let (staged_out, scales_out) = quantize_f32_tile::<bf16, Width, R, EPSILON, P, Chips>(
                    &mut *device,
                    sum,
                    &weight,
                );
                staged_out
                    .view()
                    .to_dm_view(&mut device.tdma, staged.view_mut());
                scales_out
                    .view()
                    .to_dm_view(&mut device.tdma, packed_scales.view_mut());
                staged.view().to_hbm_view(
                    &mut device.tdma,
                    codes.view_mut().tile::<m![R / 128], 1, m![
                        R / 128 = 1 #{!} (R / 128),
                        Width / ({ Kc<Width, P> }),
                        R % 128,
                        Width % ({ Kc<Width, P> })
                    ]>(at),
                );
                packed_scales
                    .view()
                    .slice_tile::<m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))], 1, m![
                        R % ({ Symbol<Lines<Width, VECTORS>> }) / 8
                            # ({ Symbol<Lines<Width, VECTORS>> }),
                        Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> })) =
                            1 # ({ Symbol<TileParts<Width, VECTORS>> })
                    ]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        scales
                            .view_mut()
                            .tile::<m![R / 128], 1, m![R / 128 = 1 #{!} (R / 128), R % 128]>(at),
                    );
            };

            let tiles = R::SIZE / 128;
            if live_tiles <= 1 {
                let (mut lhs_a, mut rhs_a, mut sum_a): (
                    Tile<bf16, R, Width, VECTORS, Chips>,
                    Tile<bf16, R, Width, VECTORS, Chips>,
                    Tile<bf16, R, Width, VECTORS, Chips>,
                ) = (DmTensor::new(), DmTensor::new(), DmTensor::new());
                let (mut staged_a, mut scales_a): (
                    QuantStagedDm<R, Width, P, Chips>,
                    QuantScaleDm<R, Width, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                load_pair(device, 0, &mut lhs_a, &mut rhs_a);
                add_and_quant(
                    device,
                    &lhs_a,
                    &rhs_a,
                    &mut sum_a,
                    &mut staged_a,
                    &mut scales_a,
                    0,
                );
            } else if live_tiles == tiles {
                let (mut lhs_a, mut rhs_a, mut sum_a): (
                    Tile<bf16, R, Width, VECTORS, Chips>,
                    Tile<bf16, R, Width, VECTORS, Chips>,
                    Tile<bf16, R, Width, VECTORS, Chips>,
                ) = (DmTensor::new(), DmTensor::new(), DmTensor::new());
                let (mut staged_a, mut scales_a): (
                    QuantStagedDm<R, Width, P, Chips>,
                    QuantScaleDm<R, Width, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                let (mut lhs_b, mut rhs_b, mut sum_b): (
                    Tile<bf16, R, Width, VECTORS, Chips>,
                    Tile<bf16, R, Width, VECTORS, Chips>,
                    Tile<bf16, R, Width, VECTORS, Chips>,
                ) = (DmTensor::new(), DmTensor::new(), DmTensor::new());
                let (mut staged_b, mut scales_b): (
                    QuantStagedDm<R, Width, P, Chips>,
                    QuantScaleDm<R, Width, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                load_pair(device, 0, &mut lhs_a, &mut rhs_a);
                load_pair(device, 1, &mut lhs_b, &mut rhs_b);
                #[unroll]
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    add_and_quant(
                        device,
                        &lhs_a,
                        &rhs_a,
                        &mut sum_a,
                        &mut staged_a,
                        &mut scales_a,
                        at,
                    );
                    load_pair(device, (at + 2).min(tiles - 1), &mut lhs_a, &mut rhs_a);
                    add_and_quant(
                        device,
                        &lhs_b,
                        &rhs_b,
                        &mut sum_b,
                        &mut staged_b,
                        &mut scales_b,
                        at + 1,
                    );
                    load_pair(device, (at + 3).min(tiles - 1), &mut lhs_b, &mut rhs_b);
                }
                if const { (R::SIZE / 128) % 2 == 1 } {
                    add_and_quant(
                        device,
                        &lhs_a,
                        &rhs_a,
                        &mut sum_a,
                        &mut staged_a,
                        &mut scales_a,
                        tiles - 1,
                    );
                }
            } else {
                for at in 0..live_tiles {
                    let (mut lhs_a, mut rhs_a, mut sum_a): (
                        Tile<bf16, R, Width, VECTORS, Chips>,
                        Tile<bf16, R, Width, VECTORS, Chips>,
                        Tile<bf16, R, Width, VECTORS, Chips>,
                    ) = (DmTensor::new(), DmTensor::new(), DmTensor::new());
                    let (mut staged_a, mut scales_a): (
                        QuantStagedDm<R, Width, P, Chips>,
                        QuantScaleDm<R, Width, Chips>,
                    ) = (DmTensor::new(), DmTensor::new());
                    load_pair(device, at, &mut lhs_a, &mut rhs_a);
                    add_and_quant(
                        device,
                        &lhs_a,
                        &rhs_a,
                        &mut sum_a,
                        &mut staged_a,
                        &mut scales_a,
                        at,
                    );
                }
            }
        }
        (updated, QuantizedRows { codes, scales })
    }
}

/// Typed RMS contract with runtime epsilon, FP32 statistics and source-dtype output.
#[derive(DeviceSend)]
pub struct Rms<Weight, Epsilon> {
    /// Per-feature gain: a learned scale, a [`Centered`](super::Centered) offset from one, or `()`
    /// for unit gain.
    pub weight: Weight,
    /// Device-resident scalar added to the mean square.
    pub epsilon: Epsilon,
}

impl<Weight, Epsilon> Rms<Weight, Epsilon> {
    pub fn new(weight: Weight, epsilon: Epsilon) -> Self {
        Self { weight, epsilon }
    }
}

impl<D: Scalar, Source: Scalar, Width: AxisName, Count: AxisName, Chips: M + 'static>
    Op<&HbmTensor<Source, Chips, m![Count, Width]>>
    for Rms<HbmTensor<D, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>>
{
    type Output = HbmTensor<Source, Chips, m![Count, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: &HbmTensor<Source, Chips, m![Count, Width]>,
    ) -> Self::Output {
        todo!("NPU RMS normalization with FP32 statistics and source-dtype output")
    }
}

type Reduced = m![256];

/// A norm's rows as the stream its caller commits.
pub(super) type Commit<'l, Width, Rows, Chips, const U: Tu = { Tu::Main }> = CommitTrimTensor<
    'l,
    U,
    bf16,
    Chips,
    Cluster,
    FeatureSlices<Width>,
    Time<Width, Rows>,
    m![Width % 8],
>;

/// Each row's features in a feature slice, eight at a time.
type Time<Width, Rows> = m![{ Rows }, Width % ({ Symbol<Chunk<Width>> }) / 8];

/// [`Time`] narrowed to four lanes.
type Narrow<Width, Rows> = m![{ Rows }, Width % ({ Symbol<Chunk<Width>> }) / 8, Width % 8 / 4 % 2];

/// FP32 rows in four lanes at stage `Stage` of a vector pass in unit `U`.
type Stream<'l, const U: Tu, Stage, X, C, S, T, P> =
    VectorTensor<'l, U, Stage, f32, X, C, S, T, P, Fresh, { IntraFirst }, Standalone, { Way4 }>;

/// Each row's mean square at stage `Stage` of its root pass, one value in four lanes.
type Row<'l, const U: Tu, Stage, X, C, S, Rows> = Stream<'l, U, Stage, X, C, S, Rows, m![1 # 4]>;

/// How a norm's passes move rows: `FetchTime` packets of `FetchPacket` from DM, FP32 `Time` packets
/// of `Packet`, four-lane `Narrow` packets of `Half` for arithmetic, `Stored` values back to DM.
pub(crate) struct Lanes<
    Time,
    Packet,
    Narrow,
    Half,
    FetchTime = Time,
    FetchPacket = Packet,
    Stored = Packet,
>(PhantomData<(Time, Packet, Narrow, Half, FetchTime, FetchPacket, Stored)>);

/// `mean(x²) + EPSILON` of each of the `Rows` rows over `Reduce`, the rows moved in `Lanes`;
/// `EPSILON` holds epsilon's FP32 bits, split over the `Parts` slices a caller's reduction adds.
pub(crate) struct Squares<Lanes, Reduce, Rows, Parts, const EPSILON: usize>(
    PhantomData<(Lanes, Reduce, Rows, Parts)>,
);

impl<
    Time: M,
    Packet: M,
    Narrow: M,
    Half: M,
    FetchTime: M,
    FetchPacket: M,
    Stored: M,
    Reduce: AxisName,
    Rows: M,
    Parts: M,
    const EPSILON: usize,
>
    Squares<
        Lanes<Time, Packet, Narrow, Half, FetchTime, FetchPacket, Stored>,
        Reduce,
        Rows,
        Parts,
        EPSILON,
    >
{
    /// The mean squares of `input`'s rows, as the stream a caller reduces over slices and commits.
    pub(crate) fn of<
        'l,
        const U: Tu,
        D: MaterializableScalar + FetchCast<f32>,
        X: M,
        C: M,
        S: M,
        E: M,
    >(
        tu: &'l mut TuContext<U>,
        input: DmTensorView<'l, D, X, C, S, E>,
    ) -> VectorClipTensor<'l, U, f32, X, C, S, Rows, m![1 # 8], Spent, { IntraFirst }> {
        let rows = tu
            .begin(input)
            .fetch::<FetchTime, FetchPacket>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
        if const { Narrow::SIZE == Time::SIZE } {
            rows.vector_narrow_trim::<Half>()
                .vector_mean_square::<Reduce, Rows, Parts, EPSILON>()
        } else {
            rows.vector_narrow_split::<Narrow, Half>()
                .vector_mean_square::<Reduce, Rows, Parts, EPSILON>()
        }
    }
}

/// The statistic an RMS norm takes the square root of, from a stream narrowed to four lanes.
trait MeanSquare<'l, const T: Tu, Chip: M, Cluster: M, Slice: M> {
    /// `mean(x²) + epsilon` over `Reduce` into `Rows`, dividing by `Reduce::SIZE`; `EPSILON` holds
    /// epsilon's FP32 bits, shared over `Slices` whose sums a later inter-slice reduction adds.
    fn vector_mean_square<Reduce: AxisName, Rows: M, Slices: M, const EPSILON: usize>(
        self,
    ) -> VectorTensor<
        'l,
        T,
        stage::Clip,
        f32,
        Chip,
        Cluster,
        Slice,
        Rows,
        m![1 # 8],
        Spent,
        { stage::VeOrder::IntraFirst },
    >;
}

impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    MeanSquare<'l, T, Chip, Cluster, Slice>
    for VectorTensor<
        'l,
        T,
        stage::Narrow,
        f32,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        Fresh,
        { stage::VeOrder::IntraFirst },
        stage::Standalone,
        { stage::Way::Way4 },
    >
{
    fn vector_mean_square<Reduce: AxisName, Rows: M, Slices: M, const EPSILON: usize>(
        self,
    ) -> VectorTensor<
        'l,
        T,
        stage::Clip,
        f32,
        Chip,
        Cluster,
        Slice,
        Rows,
        m![1 # 8],
        Spent,
        { stage::VeOrder::IntraFirst },
    > {
        self.vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<Reduce, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Reduce::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(
                ClipBinaryOpF32::Add,
                const { f32::from_bits(EPSILON as u32) / Slices::SIZE as f32 },
            )
    }
}

/// The inverse root of each of the `Rows` mean squares, read in `Fetched` packets.
pub(crate) struct Root<Rows, Fetched>(PhantomData<(Rows, Fetched)>);

impl<Rows: M, Fetched: M> Root<Rows, Fetched> {
    /// `1 / sqrt(square + epsilon)` of each mean square in `statistic`, in the eight lanes a scale
    /// pass reads; `epsilon` adds a loaded epsilon, or passes on a square that already holds it.
    pub(crate) fn of<'l, const U: Tu, X: M, C: M, S: M, E: M, Added>(
        tu: &'l mut TuContext<U>,
        statistic: DmTensorView<'l, f32, X, C, S, E>,
        epsilon: impl FnOnce(
            Row<'l, U, stage::Narrow, X, C, S, Rows>,
        ) -> Row<'l, U, Added, X, C, S, Rows>,
    ) -> VectorFinalTensor<'l, U, f32, X, C, S, Rows, m![1 # 8]>
    where
        Added: stage::Stage + stage::CanTransitionTo<stage::Fp>,
    {
        let square = tu
            .begin(statistic)
            .fetch::<Rows, Fetched>()
            .fetch_cast::<f32>()
            .collect::<Rows, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>();
        epsilon(square)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
    }
}

/// Rows moved in `Lanes`, times their inverse root mean square and the gain, rounded once to BF16.
pub(crate) struct Scale<Lanes>(PhantomData<Lanes>);

impl<Time: M, Packet: M, Narrow: M, Half: M, FetchTime: M, FetchPacket: M, Stored: M>
    Scale<Lanes<Time, Packet, Narrow, Half, FetchTime, FetchPacket, Stored>>
{
    /// Each row of `input` times its `inverse` and the `gain`, as the stream its caller commits.
    pub(crate) fn of<'l, const U: Tu, D, X: M, C: M, S: M, E: M, R: M, G>(
        tu: &'l mut TuContext<U>,
        input: DmTensorView<'l, D, X, C, S, E>,
        inverse: &VrfTensor<f32, X, C, S, R>,
        gain: G,
    ) -> CommitTrimTensor<'l, U, bf16, X, C, S, Time, Stored>
    where
        D: MaterializableScalar + FetchCast<f32>,
        G: IntoBranchedOperand<f32, VeTensorShape<X, C, S, Time, Half>>
            + IntoBranchedOperand<f32, VeTensorShape<X, C, S, Narrow, Half>>
            + StashTransition<Fresh, f32, { Way4 }, Next = Fresh>,
    {
        let rows = tu
            .begin(input)
            .fetch::<FetchTime, FetchPacket>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
        let scaled = if const { Narrow::SIZE == Time::SIZE } {
            rows.vector_narrow_trim::<Half>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
                .vector_widen_pad::<Packet>()
        } else {
            rows.vector_narrow_split::<Narrow, Half>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
                .vector_widen_concat::<Time, Packet>()
        };
        scaled
            .vector_final()
            .cast::<bf16, m![{ Stored } # 16]>()
            .commit_trim::<Stored>()
    }
}

/// How a [`Spread`]'s rows move through a norm's passes.
type SpreadLanes<Width, Rows> =
    Lanes<Time<Width, Rows>, m![Width % 8], Narrow<Width, Rows>, m![Width % 4]>;

/// The feature slices a row spans, whose sums the norm reduces.
type Parts<Width> = m![Width / ({ Symbol<Chunk<Width>> })];

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter: Learned<Width, Chips>>
    RmsNorm<Width, EPSILON, Chips, Parameter>
{
    fn spread_factors<const U: Tu, Rows: M, E: M>(
        &self,
        device: &mut Device,
        input: DmTensorView<'_, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
    ) -> (
        VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]>,
        Features<Width, Chips>,
    ) {
        let variance: DmTensor<f32, Chips, Cluster, Reduced, m![{ Rows }, 1 # 8]> =
            if const { matches!(U, Tu::Sub) } {
                Squares::<SpreadLanes<Width, Rows>, Width, Rows, Parts<Width>, EPSILON>::of(
                    &mut device.sub,
                    input,
                )
                .vector_inter_slice_reduce::<Reduced, Rows>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
            } else {
                Squares::<SpreadLanes<Width, Rows>, Width, Rows, Parts<Width>, EPSILON>::of(
                    &mut device.main,
                    input,
                )
                .vector_inter_slice_reduce::<Reduced, Rows>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
            };
        // Every slice holds the same row scalar; each row keeps its original address.
        let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            unsafe { variance.reshape() };
        let inverse =
            Root::<Rows, m![1 # 8]>::of(&mut device.sub, variance.view(), |sq| sq).to_vrf();
        let scale = self.weight.lanes(device);
        (inverse, scale)
    }

    pub(super) fn normalized<'l, Rows: M, E: M>(
        &self,
        device: &'l mut Device,
        input: DmTensorView<'l, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
    ) -> Commit<'l, Width, Rows, Chips> {
        let (inverse, scale) = self.spread_factors::<{ Tu::Main }, Rows, E>(device, input.clone());
        Scale::<SpreadLanes<Width, Rows>>::of(&mut device.main, input, &inverse, &scale)
    }

    pub(super) fn normalized_sub<'l, Rows: M, E: M>(
        &self,
        device: &'l mut Device,
        input: DmTensorView<'l, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
    ) -> Commit<'l, Width, Rows, Chips, { Tu::Sub }> {
        let (inverse, scale) = self.spread_factors::<{ Tu::Sub }, Rows, E>(device, input.clone());
        Scale::<SpreadLanes<Width, Rows>>::of(&mut device.sub, input, &inverse, &scale)
    }
}

/// How the head rows of a per-head norm move through its passes: read sixteen features a packet.
type HeadLanes<P, Head> = Lanes<
    m![{ P }, Head / 8],
    m![Head % 8],
    m![{ P }, Head / 4],
    m![Head % 4],
    m![{ P }, Head / 16],
    m![Head % 16],
>;

/// Per-feature FP32 operands of the normalized rows' pass.
pub(super) type Features<Width, Chips> =
    VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

/// The stream shapes a gain multiplies in: each row's features four lanes at a time, split or
/// trimmed.
type Normalized<Width, Rows, Chips> =
    VeTensorShape<Chips, Cluster, FeatureSlices<Width>, Narrow<Width, Rows>, m![Width % 4]>;
type Trimmed<Width, Rows, Chips> =
    VeTensorShape<Chips, Cluster, FeatureSlices<Width>, Time<Width, Rows>, m![Width % 4]>;

/// `input * gain / sqrt(mean(input²) + epsilon)` per row with FP32 statistics and one BF16
/// rounding; epsilon joins the whole row's mean square once, as a device operand.
pub(super) fn normalize<Width: AxisName, Rows: AxisName, Chips: M, Gain>(
    device: &mut Device,
    input: &Spread<Width, Rows, Chips>,
    epsilon: &HbmTensor<f32, Chips, m![1 # 8]>,
    gain: Gain,
) -> Spread<Width, Rows, Chips>
where
    Gain: IntoBranchedOperand<f32, Normalized<Width, m![Rows], Chips>>
        + IntoBranchedOperand<f32, Trimmed<Width, m![Rows], Chips>>
        + StashTransition<Fresh, f32, { Way4 }, Next = Fresh>,
{
    let epsilon: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]> =
        epsilon.to_dm(&mut device.tdma);
    let epsilon = scalar::register(device, &epsilon);
    let variance: DmTensor<f32, Chips, Cluster, Reduced, m![Rows, 1 # 8]> =
        Squares::<SpreadLanes<Width, m![Rows]>, Width, m![Rows], Parts<Width>, 0>::of(
            &mut device.main,
            input.view(),
        )
        .vector_inter_slice_reduce::<Reduced, m![Rows]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // Every slice holds the same row scalar; each row keeps its original address.
    let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
        unsafe { variance.reshape() };
    let inverse: VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
        Root::<m![Rows], m![1 # 8]>::of(&mut device.sub, variance.view(), |square| {
            square.vector_fp_binary(FpBinaryOp::AddF, &epsilon)
        })
        .to_vrf();
    Scale::<SpreadLanes<Width, m![Rows]>>::of(&mut device.main, input.view(), &inverse, gain)
        .commit()
}

pub(crate) fn norm_f32_tile<
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    Chips: M,
>(
    device: &mut Device,
    rows: &Tile<D, R, Width, VECTORS, Chips>,
    weight: &VrfTensor<
        f32,
        Chips,
        m![R % ({ Symbol<TileRows<Width, VECTORS>> }) / ({ Symbol<Lines<Width, VECTORS>> })],
        m![
            R % ({ Symbol<Lines<Width, VECTORS>> }),
            Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
        ],
        TilePart<Width, VECTORS>,
    >,
    normalized: &mut Tile<bf16, R, Width, VECTORS, Chips>,
) {
    let mean: DmTensor<
        f32,
        Chips,
        m![R % ({ Symbol<TileRows<Width, VECTORS>> }) / ({ Symbol<Lines<Width, VECTORS>> })],
        m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
        m![1 # 8],
    > = Squares::<
        TileLanes<Width>,
        Width,
        m![1],
        m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
        EPSILON,
    >::of(&mut device.main, rows.view())
    .vector_inter_slice_reduce::<
        m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
        m![1],
    >(InterSliceReduceOpF32::Add)
    .vector_final()
    .commit_trim::<m![1 # 8]>()
    .commit();
    // SAFETY: every slice of a row holds the same statistic.
    let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> = unsafe { mean.reshape() };
    let inverse = Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
        .to_vrf::<m![1 # 8]>();
    Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, weight)
        .commit_view(normalized.view_mut());
}

pub(crate) fn quantize_f32_tile<
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
>(
    device: &mut Device,
    rows: &Tile<D, R, Width, VECTORS, Chips>,
    weight: &VrfTensor<
        f32,
        Chips,
        m![R % ({ Symbol<TileRows<Width, VECTORS>> }) / ({ Symbol<Lines<Width, VECTORS>> })],
        m![
            R % ({ Symbol<Lines<Width, VECTORS>> }),
            Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))
        ],
        TilePart<Width, VECTORS>,
    >,
) -> (
    QuantStagedDm<R, Width, P, Chips>,
    QuantScaleDm<R, Width, Chips>,
) {
    type Tp<W> = Symbol<TileParts<W, VECTORS>>;
    type Ln<W> = Symbol<Lines<W, VECTORS>>;
    type Tr<W> = Symbol<TileRows<W, VECTORS>>;
    let mean: DmTensor<
        f32,
        Chips,
        m![R % ({ Tr<Width> }) / ({ Ln<Width> })],
        m![R % ({ Ln<Width> }), { Tp<Width> }],
        m![1 # 8],
    > = Squares::<
        TileLanes<Width>,
        Width,
        m![1],
        m![Width / (Width / ({ Tp<Width> }))],
        EPSILON,
    >::of(&mut device.main, rows.view())
    .vector_inter_slice_reduce::<m![R % ({ Ln<Width> }), { Tp<Width> }], m![1]>(
        InterSliceReduceOpF32::Add,
    )
    .vector_final()
    .commit_trim::<m![1 # 8]>()
    .commit();
    // SAFETY: every slice of a row holds the same statistic.
    let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> = unsafe { mean.reshape() };
    let inverse = Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
        .to_vrf::<m![1 # 8]>();
    let norm_f32: Tile<f32, R, Width, VECTORS, Chips> = device
        .main
        .begin(rows.view())
        .fetch::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ TilePart<Width, VECTORS> } / 8, Width % 8 / 4 % 2],
            m![Width % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight)
        .vector_widen_concat::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .vector_final()
        .commit_trim::<m![Width % 8]>()
        .commit();
    let row_scale: DmTensor<
        f32,
        Chips,
        m![R % ({ Tr<Width> }) / ({ Ln<Width> })],
        m![R % ({ Ln<Width> }), { Tp<Width> }],
        m![1 # 8],
    > = device
        .main
        .begin(norm_f32.view())
        .fetch::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<
            m![{ TilePart<Width, VECTORS> } / 8, Width % 8 / 4 % 2],
            m![Width % 4],
        >()
        .vector_intra_slice_reduce::<Width, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_inter_slice_reduce::<m![R % ({ Ln<Width> }), { Tp<Width> }], m![1]>(
            InterSliceReduceOpF32::Max,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every slice of a row holds the same FP8 row scale.
    let row_scale_tile: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> =
        unsafe { row_scale.reshape() };
    let scale_vrf: VrfTensor<
        f32,
        Chips,
        m![R % ({ Tr<Width> }) / ({ Ln<Width> })],
        m![R % ({ Ln<Width> }), Width / (Width / ({ Tp<Width> }))],
        m![1 # 8],
    > = device
        .sub
        .begin(row_scale_tile.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let q_tile: Tile<f8e4m3, R, Width, VECTORS, Chips> = device
        .main
        .begin(norm_f32.view())
        .fetch::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ TilePart<Width, VECTORS> } / 8, Width % 8 / 4 % 2],
            m![Width % 4],
        >()
        .vector_fp_div(&scale_vrf)
        .vector_widen_concat::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![Width % 8 # 32]>()
        .commit_trim::<m![Width % 8]>()
        .commit();
    let staged: QuantStagedDm<R, Width, P, Chips> = q_tile.to_dm(&mut device.tdma);
    let gathered: DmTensor<
        f32,
        Chips,
        m![R % ({ Tr<Width> }) / ({ Ln<Width> })],
        m![
            R % ({ Ln<Width> }) / 8 # ({ Ln<Width> }),
            Width / (Width / ({ Tp<Width> }))
        ],
        m![R % 8, 1 # 8],
    > = row_scale_tile.to_dm(&mut device.tdma);
    let packed_scales: QuantScaleDm<R, Width, Chips> = device
        .main
        .begin(gathered.view())
        .fetch::<m![R % 8], m![1 # 8]>()
        .collect::<m![R % 8], m![1 # 8]>()
        .transpose::<m![R % 8 / 2], m![R % 2 # 8]>()
        .commit_trim::<m![R % 2]>()
        .commit();
    (staged, packed_scales)
}

#[cfg(test)]
mod tests {
    use crate::Op;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use crate::ops::attention::geometry::{Hidden, QueryGroups};
    use crate::ops::attention::{
        Heads,
        tests::{Head, KvHeads},
    };
    use crate::ops::normalization::{
        RowMajor,
        tests::{random, residual},
    };
    use crate::tensor::{
        axis::{Eight, Single, Sixteen},
        live::Live,
    };
    use crate::tensor::{live::tests::count, scalar::Value};
    use crate::tests::DEVICE;
    use crate::{ops::normalization::RmsNorm, tensor::form::Weight};

    type Chip = m![1];
    type Rows<Width, Count> = HbmTensor<bf16, Chip, RowMajor<Width, Count>>;

    axes![
        Quarters = 2048,
        Residual = 2048,
        Samples = 640,
        Embed = 3840,
        Tokens = 256
    ];

    /// The epsilon of the FP32 rows' norms, as FP32 bits.
    const RESIDUAL_EPSILON: usize = 1e-5_f32.to_bits() as usize;

    /// Row `row` scaled by `scale * 2^row`, so a variance shared across rows misnormalizes every
    /// row but one.
    fn values(rows: usize, width: usize, scale: f32) -> Vec<bf16> {
        (0..rows * width)
            .map(|index| {
                let (row, column) = (index / width, index % width);
                bf16::from_f32(
                    (((column * 37) % 101) as f32 / 25.0 - 2.0) * scale * (1 << row) as f32,
                )
            })
            .collect()
    }

    fn scales(width: usize) -> Vec<bf16> {
        (0..width)
            .map(|index| bf16::from_f32(((index * 13) % 29) as f32 / 24.0 - 0.6))
            .collect()
    }

    /// Each row of `weight.len()` values times its weights over the root of its FP32 mean square
    /// plus epsilon.
    fn definition(rows: &[bf16], weight: &[bf16]) -> Vec<f32> {
        rows.chunks_exact(weight.len())
            .flat_map(|row| {
                let mean =
                    row.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / weight.len() as f32;
                let inverse = 1.0 / (mean + 1e-6).sqrt();
                row.iter()
                    .zip(weight)
                    .map(move |(v, w)| v.to_f32() * inverse * w.to_f32())
            })
            .collect()
    }

    /// Every value within 2% of the definition's, or of one where that is smaller.
    fn assert_close(actual: &[bf16], expected: &[f32], width: usize, scale: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (got, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got.to_f32() - expected).abs() <= 0.02 * expected.abs().max(1.0),
                "scale {scale} row {} column {}: {} vs {expected}",
                index / width,
                index % width,
                got.to_f32(),
            );
        }
    }

    #[device(chip = 1)]
    fn normalized<Width: AxisName, Count: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<Width>,
        input: &Rows<Width, Count>,
        output: &mut Rows<Width, Count>,
    ) {
        let input: super::Spread<Width, Count> = input.to_dm(&mut device.tdma);
        crate::Module::forward(norm, &mut *device, (), &mut (), &input)
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    /// Against the definition on the host, per row. The small scale shrinks the mean square to
    /// epsilon's order, so an epsilon added once per slice instead of once overall fails loudly.
    async fn matches_the_definition_over<Width: AxisName, Count: AxisName>() {
        let mut device = crate::tests::open(normalized.topology());
        for scale in [1.0f32, 1e-3] {
            let values = values(Count::SIZE, Width::SIZE, scale);
            let scales = scales(Width::SIZE);
            let expected = definition(&values, &scales);
            let input = HostTensor::<bf16, RowMajor<Width, Count>>::from_vec(values)
                .to_hbm::<Chip, RowMajor<Width, Count>>(&mut device.pdma)
                .await
                .unwrap();
            let norm = RmsNorm::new(Weight::new(
                HostTensor::<bf16, m![Width]>::from_vec(scales)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ));
            let mut actual = HostTensor::<bf16, RowMajor<Width, Count>>::zero()
                .to_hbm::<Chip, RowMajor<Width, Count>>(&mut device.pdma)
                .await
                .unwrap();
            launch(normalized, (&mut device, &norm, &input, &mut actual))
                .await
                .unwrap();
            let actual = actual
                .to_host::<RowMajor<Width, Count>>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_close(&actual, &expected, Width::SIZE, scale);
        }
    }

    /// Per-row RMS normalization matches FP32 statistics when epsilon dominates the variance.
    #[tokio::test]
    async fn matches_the_definition() {
        matches_the_definition_over::<Hidden<1024>, Eight>().await;
        matches_the_definition_over::<Hidden<128>, crate::tensor::axis::Rows<2>>().await;
    }

    /// Sixteen rows preserve independent statistics across all 256 feature slices.
    #[tokio::test]
    async fn sixteen_rows_match_the_definition() {
        matches_the_definition_over::<Hidden<4096>, Sixteen>().await;
        matches_the_definition_over::<Hidden<128>, Sixteen>().await;
    }

    #[device(chip = 1)]
    fn heads<Kv: AxisName, Group: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<H>,
        live: &Value,
        input: &HbmTensor<bf16, Chip, m![Sixteen, Kv, Group, H]>,
    ) -> HbmTensor<bf16, Chip, m![Sixteen, Kv, Group, H]> {
        let value = input.to_dm(&mut device.tdma);
        let input: Live<Heads<Sixteen, Kv, Group, H>, Sixteen> =
            Live::<(), Sixteen>::read(live).with(value);
        norm.forward(&mut *device, &input)
            .value()
            .to_hbm(&mut device.tdma)
    }

    /// Every `H`-wide head row of `Group` heads for each of `Kv` key/value heads, in the slices a projection writes them
    /// in, against the definition on the host. Mean squares differ from row to row, and the
    /// small scale shrinks them to epsilon's order.
    async fn normalizes_each_head_of<Kv: AxisName, Group: AxisName, H: AxisName>() {
        let mut device = crate::tests::open(heads.topology());
        let live = count(Sixteen::SIZE).to_hbm(&mut device.pdma).await.unwrap();
        for scale in [1.0f32, 1e-3] {
            let values: Vec<bf16> = random(
                Sixteen::SIZE * Kv::SIZE * Group::SIZE * H::SIZE,
                0xaaaa_bbbb,
            )
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let row = index / H::SIZE;
                bf16::from_f32(value.to_f32() * scale * (1 + row % 5) as f32)
            })
            .collect();
            let scales = scales(H::SIZE);
            let expected = definition(&values, &scales);
            let input = HostTensor::<bf16, m![Sixteen, Kv, Group, H]>::from_vec(values)
                .to_hbm::<Chip, m![Sixteen, Kv, Group, H]>(&mut device.pdma)
                .await
                .unwrap();
            let norm = RmsNorm::new(Weight::new(
                HostTensor::<bf16, m![H]>::from_vec(scales)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ));
            let actual = launch(heads, (&mut device, &norm, &live, &input))
                .await
                .unwrap()
                .to_host::<m![Sixteen, Kv, Group, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_close(&actual, &expected, H::SIZE, scale);
        }
    }

    /// Head rows 256 wide under eight key/value heads, and 512 wide under one, normalize by their
    /// own statistics.
    #[tokio::test]
    async fn normalizes_each_wide_head() {
        axes![Narrow = 256, Wide = 512];
        normalizes_each_head_of::<KvHeads, QueryGroups<2>, Narrow>().await;
        normalizes_each_head_of::<Single, QueryGroups<16>, Wide>().await;
    }

    /// Query and key head rows each normalize by their own statistics.
    #[tokio::test]
    async fn normalizes_each_head() {
        normalizes_each_head_of::<KvHeads, QueryGroups<2>, Head>().await;
        normalizes_each_head_of::<KvHeads, Single, Head>().await;
    }

    #[device(chip = 1)]
    fn normalized_rows<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<W, RESIDUAL_EPSILON>,
        input: &HbmTensor<D, Chip, m![R, W]>,
    ) -> HbmTensor<bf16, Chip, m![R, W]> {
        crate::Module::forward(norm, device, (), &mut (), input)
    }

    /// Each row of `D` is normalized by its own RMS and the learned weight, as the FP64 definition
    /// rounded once to BF16; `cast` stores a value, `round` is the value it stores.
    async fn normalizes<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        cast: fn(f32) -> D,
        round: fn(f32) -> f32,
    ) {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let inputs: Vec<f32> = residual(R::SIZE, W::SIZE).into_iter().map(round).collect();
        let weight: Vec<bf16> = random(W::SIZE, 0x9e37_79b9_7f4a_7c15)
            .iter()
            .map(|v| bf16::from_f32(1.0 + v.to_f32() / 2.0))
            .collect();
        let norm = RmsNorm::<W, RESIDUAL_EPSILON>::new(Weight::new(
            HostTensor::<bf16, m![W]>::from_vec(weight.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ));
        let input = HostTensor::<D, m![R, W]>::from_vec(
            inputs.iter().map(|v| cast(*v)).collect::<Vec<_>>(),
        )
        .to_hbm::<Chip, m![R, W]>(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(normalized_rows, (&mut device, &norm, &input))
            .await
            .unwrap()
            .to_host::<m![R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, values) in inputs.chunks_exact(W::SIZE).enumerate() {
            let mean = values.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / W::SIZE as f64;
            let inverse = 1.0 / (mean + 1e-5).sqrt();
            for (column, value) in values.iter().enumerate() {
                let expected = f64::from(*value) * inverse * f64::from(weight[column].to_f32());
                let got = f64::from(output[row * W::SIZE + column].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 1e-4,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    /// FP32 rows.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_fp32_rows_into_bf16() {
        normalizes::<f32, Residual, Quarters>(|v| v, |v| v).await;
    }

    /// BF16 rows at the two widths of a multimodal embedder.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_bf16_rows() {
        let round = |v: f32| bf16::from_f32(v).to_f32();
        normalizes::<bf16, Tokens, Samples>(bf16::from_f32, round).await;
        normalizes::<bf16, Tokens, Embed>(bf16::from_f32, round).await;
    }

    /// `RmsNorm` honors `Method<{ Context::Main }>` and `Method<{ Context::Sub }>` across
    /// arbitrary row-complete DM, `Spread`, and HBM input mappings.
    #[test]
    fn rms_norm_honors_method_context_over_dm_spread_and_hbm() {
        use super::EPSILON;
        use crate::Module;
        use crate::schedule::algebra::{Context as ExecContext, Method, Quant, Transfer};

        axes![TileRows = 128, TileWidth = 256, PerSlice = 2];
        type DmA = DmTensor<bf16, Chip, m![2], m![64], m![PerSlice, TileWidth]>;
        type DmB = DmTensor<bf16, Chip, m![1 # 2], m![64], m![PerSlice, TileWidth]>;
        type Hbm = HbmTensor<bf16, Chip, m![TileRows, TileWidth]>;
        type SpreadIn = super::Spread<TileWidth, TileRows, Chip>;
        type MainBf16 = Method<{ ExecContext::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type SubBf16 = Method<{ ExecContext::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;

        let _check: fn(
            &mut Device,
            &RmsNorm<TileWidth, EPSILON, Chip>,
            &DmA,
            DmB,
            &SpreadIn,
            &Hbm,
        ) -> (DmA, DmB, SpreadIn, Hbm) = |device, norm, dm_a, dm_b, spread, hbm| {
            let a = Module::forward(norm, &mut *device, SubBf16::default(), &mut (), dm_a);
            let b = Module::forward(norm, &mut *device, MainBf16::default(), &mut (), dm_b);
            let s = Module::forward(norm, &mut *device, SubBf16::default(), &mut (), spread);
            let h = Module::forward(norm, device, SubBf16::default(), &mut (), hbm);
            (a, b, s, h)
        };
    }
}
