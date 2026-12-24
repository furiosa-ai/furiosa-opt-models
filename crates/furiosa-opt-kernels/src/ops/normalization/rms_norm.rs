//! `x * w / sqrt(mean(x²) + epsilon)` per row, with FP32 statistics and one rounding.

use super::{Chunk, Cluster, FeatureSlices, Lines, Spread, Tile, TilePart, TileParts, TileRows};
use crate::Module;
use crate::ops::method::{Direct, Main, Sub, Target};
use crate::ops::pointwise::{Flat, add::Add};
use crate::tensor::form::Weight;
use crate::tensor::{axis::Single, live::Live, scalar};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::stage::{Standalone, VeOrder::IntraFirst, Way::Way4};
use furiosa_opt_std::prelude::*;

/// FP32 bits of the epsilon an [`RmsNorm`] adds when its type names none.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// BF16 rows times learned weights, divided by sqrt(mean(x²) + epsilon).
/// EPSILON stores the FP32 bit pattern in a usize const parameter.
#[derive(DeviceSend)]
pub struct RmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    Parameter = Weight<m![Width], Chips>,
> {
    pub weight: Parameter,
    pub features: PhantomData<(Width, Chips)>,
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

impl<Width: AxisName, const EPSILON: usize, Chips: M> Default
    for RmsNorm<Width, EPSILON, Chips, ()>
{
    fn default() -> Self {
        Self::new(())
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
pub trait Learned<
    Width: AxisName,
    Chips: M,
    C: M = Cluster,
    S: M = FeatureSlices<Width>,
    Part: Count = Symbol<Chunk<Width>>,
>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]>;
}

/// A norm gain written in the feature slices of the rows it scales.
pub type InDm<Width, Chips = m![1]> =
    DmTensor<bf16, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        device
            .sub
            .begin(self.view())
            .fetch::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for DmTensorView<'_, bf16, Chips, C, S, m![Width % ({ Part })]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        device
            .sub
            .begin(self.clone())
            .fetch::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count, G> Learned<Width, Chips, C, S, Part> for &G
where
    G: Learned<Width, Chips, C, S, Part>,
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        (*self).lanes(device)
    }
}

/// The retained HBM gain, owned or borrowed, is written in the slices each time a norm reads it.
impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count, T> Learned<Width, Chips, C, S, Part>
    for Weight<m![Width], Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        let in_dm: DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]> =
            self.tensor().to_dm(&mut device.tdma);
        in_dm.lanes(device)
    }
}

/// A full-width per-feature scale read into VRF for an intra-slice norm.
pub trait IntraGain<Width: AxisName, Chips: M, C: M, S: M> {
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]>;
}

impl<Width: AxisName, Chips: M, C: M, S: M> IntraGain<Width, Chips, C, S>
    for DmTensor<bf16, Chips, C, S, m![Width]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        device
            .sub
            .begin(self.view())
            .fetch::<m![Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, G: IntraGain<Width, Chips, C, S>>
    IntraGain<Width, Chips, C, S> for &G
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        (*self).lanes(device)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, T> IntraGain<Width, Chips, C, S>
    for Weight<m![Width], Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        let in_dm: DmTensor<bf16, Chips, C, S, m![Width]> = self.tensor().to_dm(&mut device.tdma);
        in_dm.lanes(device)
    }
}

/// Compile-time slice reduction metadata for an inter-slice `RmsNorm` over `Width` in `Part` chunks.
pub trait SliceReduce<Width: AxisName, Part: Count>: M {
    const REDUCE_SLICES: usize;
    const CROSS_CLUSTER: bool;
    const FULL_CLUSTER: bool;
}

impl<Width: AxisName, Part: Count> SliceReduce<Width, Part> for Stride<Symbol<Width>, Part> {
    const REDUCE_SLICES: usize = Width::SIZE / Part::SIZE;
    const CROSS_CLUSTER: bool = false;
    const FULL_CLUSTER: bool = true;
}

impl<Width: AxisName, Part: Count> SliceReduce<Width, Part>
    for Padding<Stride<Symbol<Width>, Part>, Broadcast<256>>
{
    const REDUCE_SLICES: usize = Width::SIZE / Part::SIZE;
    const CROSS_CLUSTER: bool = false;
    const FULL_CLUSTER: bool = true;
}

impl<Width: AxisName, Half: Count, Part: Count> SliceReduce<Width, Part>
    for Stride<Modulo<Symbol<Width>, Half>, Part>
{
    const REDUCE_SLICES: usize = Half::SIZE / Part::SIZE;
    const CROSS_CLUSTER: bool = Half::SIZE < Width::SIZE;
    const FULL_CLUSTER: bool = true;
}

impl<Width: AxisName, Half: Count, Part: Count> SliceReduce<Width, Part>
    for Padding<Stride<Modulo<Symbol<Width>, Half>, Part>, Broadcast<256>>
{
    const REDUCE_SLICES: usize = Half::SIZE / Part::SIZE;
    const CROSS_CLUSTER: bool = Half::SIZE < Width::SIZE;
    const FULL_CLUSTER: bool = true;
}

impl<Width: AxisName, Part: Count, Outer: M, Inner: SliceReduce<Width, Part>>
    SliceReduce<Width, Part> for Pair<Outer, Inner>
{
    const REDUCE_SLICES: usize = Inner::REDUCE_SLICES;
    const CROSS_CLUSTER: bool = Inner::CROSS_CLUSTER;
    const FULL_CLUSTER: bool = false;
}

#[derive(Clone, Debug)]
struct VrfRows<RowTile, Part>(PhantomData<(RowTile, Part)>);

impl<RowTile: M + 'static, Part: M + 'static> AxisName for VrfRows<RowTile, Part> {
    const NAME: Ident = Ident::new("VrfRows");
    const SIZE: usize = {
        let mut step = RowTile::SIZE;
        while step * 32 + Part::SIZE * 4 + 1024 > 8192 || !RowTile::SIZE.is_multiple_of(step) {
            step /= 2;
            assert!(step > 0, "single row inverse and gain exceed VRF");
        }
        step
    };
}

type PartTime<Width, Rows, Part> = m![{ Rows }, Width % ({ Part }) / 8];
type PartNarrow<Width, Rows, Part> = m![{ Rows }, Width % ({ Part }) / 8, Width % 8 / 4 % 2];
type PartLanes<Width, Rows, Part> =
    Lanes<PartTime<Width, Rows, Part>, m![Width % 8], PartNarrow<Width, Rows, Part>, m![Width % 4]>;

/// An [`RmsNorm`] of unit gain, whose checkpoint stores no weight: it multiplies by a vector of
/// ones a load places, held as `T`, so it runs the learned norm's kernel.
#[derive(DeviceSend)]
pub struct UnitRmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
>(pub RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>);

/// The learned norm a unit norm runs.
type Unit<Width, const EPSILON: usize, Chips, T> =
    RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>;

impl<Width: AxisName, const EPSILON: usize, Chips: M> UnitRmsNorm<Width, EPSILON, Chips> {
    /// The norm multiplying by `ones`, which must hold one in every feature.
    pub const fn new(ones: Weight<m![Width], Chips>) -> Self {
        Self(RmsNorm::new(ones))
    }
}

impl<I, Width: AxisName, const EPSILON: usize, Chips: M, T> crate::Module<I>
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    Unit<Width, EPSILON, Chips, T>: crate::Module<I>,
{
    type Output = <Unit<Width, EPSILON, Chips, T> as crate::Module<I>>::Output;

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        Module::forward(&self.0, device, input)
    }
}

impl<
    'x,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    C: M,
    S: SliceReduce<Width, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
    Parameter,
> Module<&'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>>
    for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips, C, S, Part>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
    ) -> Self::Output {
        const {
            assert!(
                S::FULL_CLUSTER
                    || (S::REDUCE_SLICES.is_power_of_two()
                        && S::REDUCE_SLICES >= 2
                        && S::REDUCE_SLICES <= 256),
                "sub-cluster RmsNorm reduce slices must be a power of two in 2..=256"
            );
            assert!(
                !S::CROSS_CLUSTER || C::SIZE == 2,
                "cross-cluster RmsNorm requires 2 clusters"
            );
        }
        let variance: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> = if const { S::FULL_CLUSTER }
        {
            let reduced: DmTensor<f32, Chips, C, Reduced, m![{ RowTile }, 1 # 8]> =
                Squares::<
                    PartLanes<Width, RowTile, Part>,
                    Width,
                    RowTile,
                    m![Width / ({ Part })],
                    EPSILON,
                >::of(&mut device.main, input.view())
                .vector_inter_slice_reduce::<Reduced, RowTile>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: every slice holds the same reduced row variance.
            unsafe { reduced.reshape() }
        } else {
            let partial: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                Squares::<
                    PartLanes<Width, RowTile, Part>,
                    Width,
                    RowTile,
                    m![Width / ({ Part })],
                    EPSILON,
                >::of(&mut device.main, input.view())
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            device
                .main
                .begin(partial.view())
                .fetch::<RowTile, m![1 # 8]>()
                .collect::<RowTile, m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce_span(
                    InterSliceReduceOpF32::Add,
                    const { S::REDUCE_SLICES.trailing_zeros() as usize },
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };
        let variance = if const { S::CROSS_CLUSTER } {
            let remote: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                variance.view().cluster_swap().to_dm(&mut device.tdma);
            Add.forward(&mut *device, (variance.view(), remote.view()))
        } else {
            variance
        };
        if const { RowTile::SIZE == VrfRows::<RowTile, Part>::SIZE } {
            let inverse: VrfTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                Root::<RowTile, m![1 # 8]>::of(&mut device.sub, variance.view(), |square| square)
                    .to_vrf();
            let scale = self.weight.lanes(device);
            return Scale::<PartLanes<Width, RowTile, Part>>::of(
                &mut device.main,
                input.view(),
                &inverse,
                &scale,
            )
            .commit();
        }
        let scale = self.weight.lanes(device);
        type FlatRows<RowTile> = Symbol<Flat<RowTile>>;
        type Step<RowTile, Part> = Symbol<VrfRows<RowTile, Part>>;
        type Tiles<RowTile, Part> = m![{ FlatRows<RowTile> } / ({ Step<RowTile, Part> })];
        type ChunkRows<RowTile, Part> = m![{ FlatRows<RowTile> } % ({ Step<RowTile, Part> })];
        // SAFETY: flattening preserves contiguous row order across equal-sized VRF tiles.
        let variance_flat = unsafe {
            variance.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Part> }, { ChunkRows<RowTile, Part> }, 1 # 8],
            >()
        };
        let input_flat = unsafe {
            input.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Part> }, { ChunkRows<RowTile, Part> }, Width % ({ Part })],
            >()
        };
        let mut output: DmTensor<
            bf16,
            Chips,
            C,
            S,
            m![{ Tiles<RowTile, Part> }, { ChunkRows<RowTile, Part> }, Width % ({ Part })],
        > = DmTensor::new();
        #[unroll]
        for tile in 0..const { RowTile::SIZE / VrfRows::<RowTile, Part>::SIZE } {
            let var_tile = variance_flat
                .clone()
                .tile::<Tiles<RowTile, Part>, 1, m![
                    { Tiles<RowTile, Part> } = 1 # ({ Tiles<RowTile, Part> }),
                    { ChunkRows<RowTile, Part> },
                    1 # 8
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Part> }, 1 # 8]>();
            let in_tile = input_flat
                .clone()
                .tile::<Tiles<RowTile, Part>, 1, m![
                    { Tiles<RowTile, Part> } = 1 # ({ Tiles<RowTile, Part> }),
                    { ChunkRows<RowTile, Part> },
                    Width % ({ Part })
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Part> }, Width % ({ Part })]>();
            let inverse: VrfTensor<f32, Chips, C, S, m![{ ChunkRows<RowTile, Part> }, 1 # 8]> =
                Root::<ChunkRows<RowTile, Part>, m![1 # 8]>::of(
                    &mut device.sub,
                    var_tile,
                    |square| square,
                )
                .to_vrf();
            Scale::<PartLanes<Width, ChunkRows<RowTile, Part>, Part>>::of(
                &mut device.main,
                in_tile,
                &inverse,
                &scale,
            )
            .commit_view(output.view_mut().tile::<Tiles<RowTile, Part>, 1, m![
                { Tiles<RowTile, Part> } = 1 #{!} ({ Tiles<RowTile, Part> }),
                { ChunkRows<RowTile, Part> },
                Width % ({ Part })
            ]>(tile));
        }
        // SAFETY: inverse of the row flattening above.
        unsafe { output.reshape() }
    }
}

/// Every row of the envelope is normalized alone, so the live rows give what they give in a
/// launch of their own.
impl<'x, Width: AxisName, Rows: AxisName, const EPSILON: usize, Chips: M, Parameter>
    Module<&'x Live<Spread<Width, Rows, Chips>, Rows>> for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = Live<Spread<Width, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Self::Output {
        input.with(self.forward(device, input.value()))
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for RmsNorm<Width, EPSILON, Chips, Parameter>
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
        self.forward(&mut *device, &input).to_hbm(&mut device.tdma)
    }
}

impl<
    'x,
    C: M,
    S: M,
    RowTile: M + 'static,
    Width: AxisName,
    const EPSILON: usize,
    Parameter,
    Chips: M,
> Module<&'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: IntraGain<Width, Chips, C, S>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
    ) -> Self::Output {
        let mean: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
            Squares::<HeadLanes<RowTile, Width>, Width, RowTile, m![1], EPSILON>::of(
                &mut device.main,
                input.view(),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        if const { RowTile::SIZE == VrfRows::<RowTile, m![Width]>::SIZE } {
            let inverse: VrfTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                Root::<RowTile, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                    .to_vrf();
            let weight = self.weight.lanes(device);
            return Scale::<HeadLanes<RowTile, Width>>::of(
                &mut device.main,
                input.view(),
                &inverse,
                &weight,
            )
            .commit();
        }
        let weight = self.weight.lanes(device);
        type FlatRows<RowTile> = Symbol<Flat<RowTile>>;
        type Step<RowTile, Width> = Symbol<VrfRows<RowTile, m![Width]>>;
        type Tiles<RowTile, Width> = m![{ FlatRows<RowTile> } / ({ Step<RowTile, Width> })];
        type ChunkRows<RowTile, Width> = m![{ FlatRows<RowTile> } % ({ Step<RowTile, Width> })];
        // SAFETY: flattening preserves contiguous row order across equal-sized VRF tiles.
        let mean_flat = unsafe {
            mean.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Width> }, { ChunkRows<RowTile, Width> }, 1 # 8],
            >()
        };
        let input_flat = unsafe {
            input.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Width> }, { ChunkRows<RowTile, Width> }, Width],
            >()
        };
        let mut output: DmTensor<
            bf16,
            Chips,
            C,
            S,
            m![{ Tiles<RowTile, Width> }, { ChunkRows<RowTile, Width> }, Width],
        > = DmTensor::new();
        #[unroll]
        for tile in 0..const { RowTile::SIZE / VrfRows::<RowTile, m![Width]>::SIZE } {
            let var_tile = mean_flat
                .clone()
                .tile::<Tiles<RowTile, Width>, 1, m![
                    { Tiles<RowTile, Width> } = 1 # ({ Tiles<RowTile, Width> }),
                    { ChunkRows<RowTile, Width> },
                    1 # 8
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Width> }, 1 # 8]>();
            let in_tile = input_flat
                .clone()
                .tile::<Tiles<RowTile, Width>, 1, m![
                    { Tiles<RowTile, Width> } = 1 # ({ Tiles<RowTile, Width> }),
                    { ChunkRows<RowTile, Width> },
                    Width
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Width> }, Width]>();
            let inverse: VrfTensor<f32, Chips, C, S, m![{ ChunkRows<RowTile, Width> }, 1 # 8]> =
                Root::<ChunkRows<RowTile, Width>, m![1 # 8]>::of(
                    &mut device.sub,
                    var_tile,
                    |square| square,
                )
                .to_vrf();
            Scale::<HeadLanes<ChunkRows<RowTile, Width>, Width>>::of(
                &mut device.main,
                in_tile,
                &inverse,
                &weight,
            )
            .commit_view(output.view_mut().tile::<Tiles<RowTile, Width>, 1, m![
                { Tiles<RowTile, Width> } = 1 #{!} ({ Tiles<RowTile, Width> }),
                { ChunkRows<RowTile, Width> },
                Width
            ]>(tile));
        }
        // SAFETY: inverse of the row flattening above.
        unsafe { output.reshape() }
    }
}

/// `input * weight / sqrt(mean(input^2) + epsilon)` over each of the `P` head rows of every slice,
/// the squares summed in one pass and scaled in another; `EPSILON` holds epsilon's FP32 bits.
impl<
    'x,
    C: M,
    S: M,
    P: M + 'static,
    Head: AxisName,
    R: AxisName,
    const EPSILON: usize,
    Parameter,
    Chips: M,
> Module<&'x Live<DmTensor<bf16, Chips, C, S, m![{ P }, Head]>, R>>
    for RmsNorm<Head, EPSILON, Chips, Parameter>
where
    Parameter: IntraGain<Head, Chips, C, S>,
{
    type Output = Live<DmTensor<bf16, Chips, C, S, m![{ P }, Head]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<DmTensor<bf16, Chips, C, S, m![{ P }, Head]>, R>,
    ) -> Self::Output {
        input.with(self.forward(device, input.value()))
    }
}

impl<
    'x,
    'w,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    C: M,
    GC: M,
    S: SliceReduce<Width, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        &'w DmTensor<bf16, Chips, GC, S, m![Width % ({ Part })]>,
    )> for RmsNorm<Width, EPSILON, Chips, ()>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, gain): (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
            &'w DmTensor<bf16, Chips, GC, S, m![Width % ({ Part })]>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "RmsNorm gain cluster count must match input"
            );
        }
        // SAFETY: equivalent physical cluster count; broadcast gain carries identical values per cluster.
        let gain = unsafe { gain.view().reshape::<Chips, C, S, m![Width % ({ Part })]>() };
        RmsNorm::<Width, EPSILON, Chips, _>::new(gain).forward(device, input)
    }
}

impl<'x, 'w, C: M, S: M, RowTile: M + 'static, Width: AxisName, const EPSILON: usize, Chips: M>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        &'w DmTensor<bf16, Chips, C, S, m![Width]>,
    )> for RmsNorm<Width, EPSILON, Chips, ()>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, gain): (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
            &'w DmTensor<bf16, Chips, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        RmsNorm::<Width, EPSILON, Chips, _>::new(gain).forward(device, input)
    }
}

impl<
    'x,
    'w,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    C: M,
    GC: M,
    S: SliceReduce<Width, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        &'w DmTensor<bf16, Chips, GC, S, m![Width % ({ Part })]>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, Chips, ()>,
        DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        Direct<Main>,
    >
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
            &'w DmTensor<bf16, Chips, GC, S, m![Width % ({ Part })]>,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}

impl<
    'x,
    'w,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    C: M,
    GC: M,
    S: SliceReduce<Width, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        &'w DmTensor<bf16, Chips, GC, S, m![Width % ({ Part })]>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, Chips, ()>,
        DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        Direct<Sub>,
    >
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, gain): (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
            &'w DmTensor<bf16, Chips, GC, S, m![Width % ({ Part })]>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "RmsNorm gain cluster count must match input"
            );
            assert!(
                !S::CROSS_CLUSTER || C::SIZE == 2,
                "cross-cluster RmsNorm requires 2 clusters"
            );
        }
        // SAFETY: equivalent physical cluster count; broadcast gain carries identical values per cluster.
        let gain = unsafe { gain.view().reshape::<Chips, C, S, m![Width % ({ Part })]>() };
        let variance: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> = if const { S::FULL_CLUSTER }
        {
            let reduced: DmTensor<f32, Chips, C, Reduced, m![{ RowTile }, 1 # 8]> =
                Squares::<
                    PartLanes<Width, RowTile, Part>,
                    Width,
                    RowTile,
                    m![Width / ({ Part })],
                    EPSILON,
                >::of(&mut device.sub, input.view())
                .vector_inter_slice_reduce::<Reduced, RowTile>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: every slice holds the same reduced row variance.
            unsafe { reduced.reshape() }
        } else {
            let partial: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                Squares::<
                    PartLanes<Width, RowTile, Part>,
                    Width,
                    RowTile,
                    m![Width / ({ Part })],
                    EPSILON,
                >::of(&mut device.sub, input.view())
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            device
                .sub
                .begin(partial.view())
                .fetch::<RowTile, m![1 # 8]>()
                .collect::<RowTile, m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce_span(
                    InterSliceReduceOpF32::Add,
                    const { S::REDUCE_SLICES.trailing_zeros() as usize },
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };
        let variance = if const { S::CROSS_CLUSTER } {
            let remote: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                variance.view().cluster_swap().to_dm(&mut device.tdma);
            Target::<Add, DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]>, Direct<Sub>>::default(
            )
            .forward(&mut *device, (variance.view(), remote.view()))
        } else {
            variance
        };
        let scale = gain.lanes(device);
        if const { RowTile::SIZE == VrfRows::<RowTile, Part>::SIZE } {
            let inverse: VrfTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                Root::<RowTile, m![1 # 8]>::of(&mut device.sub, variance.view(), |square| square)
                    .to_vrf();
            return Scale::<PartLanes<Width, RowTile, Part>>::of(
                &mut device.sub,
                input.view(),
                &inverse,
                &scale,
            )
            .commit();
        }
        type FlatRows<RowTile> = Symbol<Flat<RowTile>>;
        type Step<RowTile, Part> = Symbol<VrfRows<RowTile, Part>>;
        type Tiles<RowTile, Part> = m![{ FlatRows<RowTile> } / ({ Step<RowTile, Part> })];
        type ChunkRows<RowTile, Part> = m![{ FlatRows<RowTile> } % ({ Step<RowTile, Part> })];
        // SAFETY: flattening preserves contiguous row order across equal-sized VRF tiles.
        let variance_flat = unsafe {
            variance.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Part> }, { ChunkRows<RowTile, Part> }, 1 # 8],
            >()
        };
        let input_flat = unsafe {
            input.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Part> }, { ChunkRows<RowTile, Part> }, Width % ({ Part })],
            >()
        };
        let mut output: DmTensor<
            bf16,
            Chips,
            C,
            S,
            m![{ Tiles<RowTile, Part> }, { ChunkRows<RowTile, Part> }, Width % ({ Part })],
        > = DmTensor::new();
        #[unroll]
        for tile in 0..const { RowTile::SIZE / VrfRows::<RowTile, Part>::SIZE } {
            let var_tile = variance_flat
                .clone()
                .tile::<Tiles<RowTile, Part>, 1, m![
                    { Tiles<RowTile, Part> } = 1 # ({ Tiles<RowTile, Part> }),
                    { ChunkRows<RowTile, Part> },
                    1 # 8
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Part> }, 1 # 8]>();
            let in_tile = input_flat
                .clone()
                .tile::<Tiles<RowTile, Part>, 1, m![
                    { Tiles<RowTile, Part> } = 1 # ({ Tiles<RowTile, Part> }),
                    { ChunkRows<RowTile, Part> },
                    Width % ({ Part })
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Part> }, Width % ({ Part })]>();
            let inverse: VrfTensor<f32, Chips, C, S, m![{ ChunkRows<RowTile, Part> }, 1 # 8]> =
                Root::<ChunkRows<RowTile, Part>, m![1 # 8]>::of(
                    &mut device.sub,
                    var_tile,
                    |square| square,
                )
                .to_vrf();
            Scale::<PartLanes<Width, ChunkRows<RowTile, Part>, Part>>::of(
                &mut device.sub,
                in_tile,
                &inverse,
                &scale,
            )
            .commit_view(output.view_mut().tile::<Tiles<RowTile, Part>, 1, m![
                { Tiles<RowTile, Part> } = 1 #{!} ({ Tiles<RowTile, Part> }),
                { ChunkRows<RowTile, Part> },
                Width % ({ Part })
            ]>(tile));
        }
        // SAFETY: inverse of the row flattening above.
        unsafe { output.reshape() }
    }
}

impl<'x, 'w, C: M, S: M, RowTile: M + 'static, Width: AxisName, const EPSILON: usize, Chips: M>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        &'w DmTensor<bf16, Chips, C, S, m![Width]>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, Chips, ()>,
        DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        Direct<Main>,
    >
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
            &'w DmTensor<bf16, Chips, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}

impl<'x, 'w, C: M, S: M, RowTile: M + 'static, Width: AxisName, const EPSILON: usize, Chips: M>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        &'w DmTensor<bf16, Chips, C, S, m![Width]>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, Chips, ()>,
        DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        Direct<Sub>,
    >
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, gain): (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
            &'w DmTensor<bf16, Chips, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        let mean: DmTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
            Squares::<HeadLanes<RowTile, Width>, Width, RowTile, m![1], EPSILON>::of(
                &mut device.sub,
                input.view(),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let weight = gain.lanes(device);
        if const { RowTile::SIZE == VrfRows::<RowTile, m![Width]>::SIZE } {
            let inverse: VrfTensor<f32, Chips, C, S, m![{ RowTile }, 1 # 8]> =
                Root::<RowTile, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                    .to_vrf();
            return Scale::<HeadLanes<RowTile, Width>>::of(
                &mut device.sub,
                input.view(),
                &inverse,
                &weight,
            )
            .commit();
        }
        type FlatRows<RowTile> = Symbol<Flat<RowTile>>;
        type Step<RowTile, Width> = Symbol<VrfRows<RowTile, m![Width]>>;
        type Tiles<RowTile, Width> = m![{ FlatRows<RowTile> } / ({ Step<RowTile, Width> })];
        type ChunkRows<RowTile, Width> = m![{ FlatRows<RowTile> } % ({ Step<RowTile, Width> })];
        // SAFETY: flattening preserves contiguous row order across equal-sized VRF tiles.
        let mean_flat = unsafe {
            mean.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Width> }, { ChunkRows<RowTile, Width> }, 1 # 8],
            >()
        };
        let input_flat = unsafe {
            input.view().reshape::<
                Chips,
                C,
                S,
                m![{ Tiles<RowTile, Width> }, { ChunkRows<RowTile, Width> }, Width],
            >()
        };
        let mut output: DmTensor<
            bf16,
            Chips,
            C,
            S,
            m![{ Tiles<RowTile, Width> }, { ChunkRows<RowTile, Width> }, Width],
        > = DmTensor::new();
        #[unroll]
        for tile in 0..const { RowTile::SIZE / VrfRows::<RowTile, m![Width]>::SIZE } {
            let var_tile = mean_flat
                .clone()
                .tile::<Tiles<RowTile, Width>, 1, m![
                    { Tiles<RowTile, Width> } = 1 # ({ Tiles<RowTile, Width> }),
                    { ChunkRows<RowTile, Width> },
                    1 # 8
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Width> }, 1 # 8]>();
            let in_tile = input_flat
                .clone()
                .tile::<Tiles<RowTile, Width>, 1, m![
                    { Tiles<RowTile, Width> } = 1 # ({ Tiles<RowTile, Width> }),
                    { ChunkRows<RowTile, Width> },
                    Width
                ]>(tile)
                .unpad::<m![{ ChunkRows<RowTile, Width> }, Width]>();
            let inverse: VrfTensor<f32, Chips, C, S, m![{ ChunkRows<RowTile, Width> }, 1 # 8]> =
                Root::<ChunkRows<RowTile, Width>, m![1 # 8]>::of(
                    &mut device.sub,
                    var_tile,
                    |square| square,
                )
                .to_vrf();
            Scale::<HeadLanes<ChunkRows<RowTile, Width>, Width>>::of(
                &mut device.sub,
                in_tile,
                &inverse,
                &weight,
            )
            .commit_view(output.view_mut().tile::<Tiles<RowTile, Width>, 1, m![
                { Tiles<RowTile, Width> } = 1 #{!} ({ Tiles<RowTile, Width> }),
                { ChunkRows<RowTile, Width> },
                Width
            ]>(tile));
        }
        // SAFETY: inverse of the row flattening above.
        unsafe { output.reshape() }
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

/// Rows of `D` normalized by their RMS and the learned weight, rounded once to BF16, a tile at a
/// time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Module<&HbmTensor<D, Chips, m![R, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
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
        type T<Width> = Symbol<TileRows<Width, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<Width, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<Width, VECTORS>::SIZE
        };
        let to_dm = |device: &mut Device,
                     at: usize,
                     tile: &mut Tile<D, R, Width, VECTORS, Chips>| {
            input
                .view()
                .tile::<m![R / ({ T<Width> })], 1, m![R / ({ T<Width> }) = 1 # (R / ({ T<Width> })), R % ({ T<Width> }), Width]>(at)
                .to_dm_view(&mut device.tdma, tile.view_mut());
        };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, Width, VECTORS, Chips>,
                         at: usize| {
            tile.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / ({ T<Width> })], 1, m![R / ({ T<Width> }) = 1 #{!} (R / ({ T<Width> })), R % ({ T<Width> }), Width]>(at),
            );
        };
        let weight: Tile<bf16, R, Width, VECTORS, Chips> =
            self.weight.tensor().view().to_dm(&mut device.tdma);
        let weight = device
            .sub
            .begin(weight.view())
            .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
            .to_vrf::<TilePart<Width, VECTORS>>();
        let normalize =
            |device: &mut Device,
             rows: &Tile<D, R, Width, VECTORS, Chips>,
             normalized: &mut Tile<bf16, R, Width, VECTORS, Chips>| {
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
                let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> =
                    unsafe { mean.reshape() };
                let inverse =
                    Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                        .to_vrf::<m![1 # 8]>();
                Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                    .commit_view(normalized.view_mut());
            };
        let (mut first, mut second): (
            Tile<D, R, Width, VECTORS, Chips>,
            Tile<D, R, Width, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Tile<bf16, R, Width, VECTORS, Chips>,
            Tile<bf16, R, Width, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        to_dm(&mut *device, 0, &mut first);
        if const { R::SIZE / TileRows::<Width, VECTORS>::SIZE > 1 } {
            to_dm(&mut *device, 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            normalize(&mut *device, &first, &mut kept);
            to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            normalize(&mut *device, &second, &mut held);
            to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<Width, VECTORS>::SIZE % 2 == 1 } {
            normalize(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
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
    Module<&HbmTensor<Source, Chips, m![Count, Width]>>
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
pub(super) type Commit<'l, Width, Rows, Chips> = CommitTrimTensor<
    'l,
    { Tu::Main },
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
        const T: Tu,
        D: MaterializableScalar + FetchCast<f32>,
        X: M,
        C: M,
        S: M,
        E: M,
    >(
        tu: &'l mut TuContext<T>,
        input: DmTensorView<'l, D, X, C, S, E>,
    ) -> VectorClipTensor<'l, T, f32, X, C, S, Rows, m![1 # 8], Spent, { IntraFirst }> {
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
    pub(crate) fn of<'l, const T: Tu, D, X: M, C: M, S: M, E: M, R: M, G>(
        tu: &'l mut TuContext<T>,
        input: DmTensorView<'l, D, X, C, S, E>,
        inverse: &VrfTensor<f32, X, C, S, R>,
        gain: G,
    ) -> CommitTrimTensor<'l, T, bf16, X, C, S, Time, Stored>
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
    /// Each of the `Rows` rows of every feature slice divided by its root mean square and scaled
    /// by the gain, whose lanes are written once the inverse is in the vector register file.
    pub(super) fn normalized<'l, Rows: M, E: M>(
        &self,
        device: &'l mut Device,
        input: DmTensorView<'l, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
    ) -> Commit<'l, Width, Rows, Chips> {
        let variance: DmTensor<f32, Chips, Cluster, Reduced, m![{ Rows }, 1 # 8]> =
            Squares::<SpreadLanes<Width, Rows>, Width, Rows, Parts<Width>, EPSILON>::of(
                &mut device.main,
                input.clone(),
            )
            .vector_inter_slice_reduce::<Reduced, Rows>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // Every slice holds the same row scalar; each row keeps its original address.
        let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            unsafe { variance.reshape() };
        let inverse: VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            Root::<Rows, m![1 # 8]>::of(&mut device.sub, variance.view(), |square| square).to_vrf();
        // The learned scale is shared by every row.
        let scale = self.weight.lanes(device);
        Scale::<SpreadLanes<Width, Rows>>::of(&mut device.main, input, &inverse, &scale)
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

#[cfg(test)]
mod tests {
    use crate::Module;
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
        norm.forward(&mut *device, &input)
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
        norm.forward(device, input)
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
}
