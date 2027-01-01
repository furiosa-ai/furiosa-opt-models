//! Exchanges between the chips of a launch.

use crate::Module;
use crate::functional::collective;
use crate::functional::collective::packed::{Hidden, Partial};
use crate::functional::collective::{ChipMap, Part, Pieces, Rows};
use crate::functional::elementwise::add;
use crate::modules::elementwise::Add;
use crate::tensor::{live::Live, memory::Transfer, prelude::*};

/// Every chip's part on each of `N` chips, the parts in chip order.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct AllGather<const N: usize>;

impl<D: Scalar, W: AxisName> Module<HbmTensor<D, m![1], m![W]>> for AllGather<1> {
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

/// One chip's rows of a launch already hold every column.
impl<X, R> Module<Live<X, R>> for AllGather<1> {
    type Output = Live<X, R>;

    fn forward(&self, _: &mut Device, input: Live<X, R>) -> Self::Output {
        input
    }
}

impl<D: MaterializableScalar, V: AxisName, const N: usize>
    Module<HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>> for AllGather<N>
{
    type Output = HbmTensor<D, ChipMap<N>, m![V]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>,
    ) -> Self::Output {
        collective::all_gather(device, input)
    }
}

impl<'x, D: MaterializableScalar, S: AxisName, W: AxisName, const N: usize>
    Module<&'x Rows<D, N, S, W>> for AllGather<N>
{
    type Output = Rows<D, N, Pieces<S, N>, W>;

    fn forward(&self, device: &mut Device, input: &'x Rows<D, N, S, W>) -> Self::Output {
        collective::all_gather(device, input)
    }
}

/// Sum chip-local vectors in a fixed pairwise f32 order and replicate the result on every chip.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct AllReduce<const N: usize>;

impl<D: Scalar, W: AxisName> Module<HbmTensor<D, m![1], m![W]>> for AllReduce<1> {
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

/// One chip's rows are already the sum.
impl<D: Scalar, R: AxisName, W: AxisName> Module<HbmTensor<D, m![1], m![R, W]>> for AllReduce<1> {
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

/// One chip's rows of a launch are already the sum.
impl<D: Scalar, C: M, S: M, E: M, R> Module<Live<DmTensor<D, m![1], C, S, E>, R>> for AllReduce<1> {
    type Output = Live<DmTensor<D, m![1], C, S, E>, R>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

impl<D: Scalar, W: AxisName, const N: usize> Module<HbmTensor<D, ChipMap<N>, m![W]>>
    for AllReduce<N>
where
    for<'x> &'x HbmTensor<D, ChipMap<N>, m![W]>:
        collective::AllReduce<Output = HbmTensor<D, ChipMap<N>, m![W]>>,
{
    type Output = HbmTensor<D, ChipMap<N>, m![W]>;

    fn forward(&self, device: &mut Device, input: HbmTensor<D, ChipMap<N>, m![W]>) -> Self::Output {
        collective::all_reduce(device, &input)
    }
}

impl<D: Scalar, R: AxisName, W: AxisName, const N: usize> Module<HbmTensor<D, ChipMap<N>, m![R, W]>>
    for AllReduce<N>
where
    for<'x> &'x HbmTensor<D, ChipMap<N>, m![R, W]>:
        collective::AllReduce<Output = HbmTensor<D, ChipMap<N>, m![R, W]>>,
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![R, W]>,
    ) -> Self::Output {
        collective::all_reduce(device, &input)
    }
}

impl<R: AxisName, W: AxisName, B: AxisName, const N: usize> Module<Live<Hidden<R, W, N>, R, B>>
    for AllReduce<N>
{
    type Output = Partial<R, W, B, N>;

    fn forward(&self, device: &mut Device, input: Live<Hidden<R, W, N>, R, B>) -> Self::Output {
        collective::all_reduce(device, input)
    }
}

impl<'x, 'z, R: AxisName, W: AxisName, B: AxisName, const N: usize>
    Module<(&'x Live<Hidden<R, W, N>, R, B>, &'z Partial<R, W, B, N>)> for Add
{
    type Output = Live<Hidden<R, W, N>, R, B>;

    fn forward(
        &self,
        device: &mut Device,
        (residual, partial): (&'x Live<Hidden<R, W, N>, R, B>, &'z Partial<R, W, B, N>),
    ) -> Self::Output {
        add(device, (residual, partial))
    }
}
