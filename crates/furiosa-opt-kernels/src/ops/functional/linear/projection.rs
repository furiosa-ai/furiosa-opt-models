//! Single-row BF16 projections that read the weight four output rows of each block at a time.

use super::kernel::{Contraction, Tiling};
use super::{Affine, Matrix};
use crate::Module;
use crate::ops::functional::normalization::Spread;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::fold::dot::products::{Between, Turned};
use crate::ops::primitives::method::{Direct, Sub};
use crate::tensor::live::Live;
pub(super) use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::Memory;
use crate::tensor::parallel::Chip;
use crate::tensor::quant::BlockScaled;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type Vector<W, Chips = Chip> = HbmTensor<bf16, Chips, m![W]>;

#[derive(Clone, Debug)]
pub(super) struct Rows<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Rows<W> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = W::SIZE / 64;
}

pub(super) type Block<W> = Symbol<Rows<W>>;
pub(super) type Slices<I, O> = m![O / ({ Block<O> }), 1 # 2, I / (I / 2)];
pub(super) type Reduced<O> = m![O / ({ Block<O> }), 1 # 2, 1 # 2];
type Elements<O> = m![O % ({ Block<O> }) = 4];

/// The tiling of a one-row projection: each slice keeps half a row's inputs for four output rows
/// of its block; tile `at` is the four rows from row `at` of every block.
pub(super) struct OneRow<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> Tiling<I, O> for OneRow<I, O> {
    type Cluster = Cluster;
    type Slices = Slices<I, O>;
    type Rows = Elements<O>;
    type Inputs = m![I % (I / 2)];
    type Restorations = m![{ Elements<O> } / 4];
    type Restored = Elements<O>;

    fn to_dm<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![O, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Cluster, Slices<I, O>, E> {
        tensor
            .view()
            .tile::<
                m![O % ({ Block<O> })],
                4,
                m![O / ({ Block<O> }), { Elements<O> } # ({ Block<O> }), { K }],
            >(at)
            .to_dm(&mut device.tdma)
    }
}

/// Project one contiguous BF16 input row; both widths must be positive multiples of 256.
impl<I: AxisName, O: AxisName, Chip: M, W: Matrix<Chip, In = I, Out = O>>
    Module<HbmTensorView<'_, bf16, Chip, m![I]>> for Affine<W, ()>
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chip, m![I]>,
    ) -> Self::Output {
        const {
            assert!(
                I::SIZE > 0
                    && O::SIZE > 0
                    && I::SIZE.is_multiple_of(256)
                    && O::SIZE.is_multiple_of(256)
            )
        };
        let input: DmTensor<bf16, Chip, Cluster, m![64, 1 # 2, I / (I / 2)], m![I % (I / 2)]> =
            input.to_dm(&mut device.tdma);
        let input: DmTensor<bf16, Chip, Cluster, Slices<I, O>, m![I % (I / 2)]> =
            unsafe { input.reshape() };
        let input: TrfTensor<bf16, Chip, Cluster, Slices<I, O>, m![1], m![1, I % (I / 2)]> =
            Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new()
                .forward(device, input.view());
        let mut output: DmTensor<bf16, Chip, Cluster, Reduced<O>, m![O % ({ Block<O> })]> =
            DmTensor::new();
        for block in 0..(O::SIZE / 256) {
            let index = 4 * block;
            let tile = self.weight.tile::<OneRow<I, O>>(device, index);
            Contraction::<I, O>::contract::<_, _, _, _, _, _, _, _, _, Reduced<O>, m![1], _, _>(
                &mut *device,
                (&tile, &input),
                Turned::<_, m![1], Elements<O>>::new(Between::<m![{ Elements<O> }, 1]>::new()),
                output
                    .view_mut()
                    .tile::<m![O % ({ Block<O> })], 4, m![{ Elements<O> } #{!} ({ Block<O> })]>(
                        index,
                    ),
            );
        }
        output.to_hbm(&mut device.tdma)
    }
}

/// Every weight form projects a row through its view.
impl<I: AxisName, O: AxisName, Chip: M, W: Matrix<Chip, In = I, Out = O>> Module<&Vector<I, Chip>>
    for Affine<W, ()>
{
    type Output = Vector<O, Chip>;

    fn forward(&self, device: &mut Device, input: &Vector<I, Chip>) -> Self::Output {
        self.forward(device, input.view())
    }
}

/// A block-scaled weight a contraction reads as BF16 tiles projects as the affine projection of
/// itself without a bias: the live rows of a launch.
impl<
    'x,
    I: AxisName,
    O: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C,
    Space: Memory,
    Rows: AxisName,
    Chips: M,
    P: M,
    F: M,
> Module<&'x Live<DmTensor<bf16, m![1], Chips, P, m![Rows, { F }]>, Rows>>
    for BlockScaled<I, O, E, S, B, C, Chip, Space>
where
    Self: Matrix<In = I, Out = O>,
{
    type Output = Live<Spread<O, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<DmTensor<bf16, m![1], Chips, P, m![Rows, { F }]>, Rows>,
    ) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// One contiguous row through a block-scaled weight, as through its affine projection.
impl<
    I: AxisName,
    O: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C,
    Space: Memory,
> Module<HbmTensorView<'_, bf16, Chip, m![I]>> for BlockScaled<I, O, E, S, B, C, Chip, Space>
where
    Self: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chip, m![I]>,
    ) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// A row in HBM through a block-scaled weight, as through its affine projection.
impl<
    I: AxisName,
    O: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C,
    Space: Memory,
> Module<&Vector<I, Chip>> for BlockScaled<I, O, E, S, B, C, Chip, Space>
where
    Self: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O, Chip>;

    fn forward(&self, device: &mut Device, input: &Vector<I, Chip>) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// A row read as its heads in order through a block-scaled weight.
impl<
    I: AxisName,
    O: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C,
    Space: Memory,
    Heads: AxisName,
    Head: AxisName,
> Module<&HbmTensor<bf16, Chip, m![Heads, Head]>> for BlockScaled<I, O, E, S, B, C, Chip, Space>
where
    Self: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![Heads, Head]>,
    ) -> Self::Output {
        Affine::new(self, ()).forward(device, input)
    }
}

/// A row read as its heads in order.
impl<I: AxisName, O: AxisName, Heads: AxisName, Head: AxisName, Chip: M, W>
    Module<&HbmTensor<bf16, Chip, m![Heads, Head]>> for Affine<W, ()>
where
    W: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![Heads, Head]>,
    ) -> Self::Output {
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        // SAFETY: the heads of a row are its `I` inputs in order.
        let input: HbmTensorView<'_, bf16, Chip, m![I]> = unsafe { input.view().reshape() };
        self.forward(device, input)
    }
}
