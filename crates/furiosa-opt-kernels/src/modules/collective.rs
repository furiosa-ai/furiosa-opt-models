//! Exchanges between the chips of a launch.

use crate::Module;
use crate::functional::collective;
use crate::functional::collective::gather::{Fresh, InTiles, Pieces, Tile, Tiled, Whole};
use crate::functional::collective::packed::{Hidden, Partial};
use crate::functional::collective::{ChipMap, Part, Rows};
use crate::functional::elementwise::add;
use crate::modules::elementwise::Add;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Every chip's part on each of `N` chips, the parts in chip order.
#[derive(DeviceSend, Transfer)]
pub struct AllGather<const N: usize, Strategy = Whole>(PhantomData<Strategy>);

impl<const N: usize, Strategy> Clone for AllGather<N, Strategy> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const N: usize, Strategy> Copy for AllGather<N, Strategy> {}

impl<const N: usize, Strategy> Default for AllGather<N, Strategy> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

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

impl<'x, D, S, W, const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Module<&'x Rows<D, N, S, W>> for AllGather<N, InTiles<T, K, HEAD>>
where
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    [Fresh<Tile<D, N, W, T>>; K]: Default,
{
    type Output = Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>;

    fn forward(&self, device: &mut Device, input: &'x Rows<D, N, S, W>) -> Self::Output {
        collective::all_gather(device, (input, Live::all()))
    }
}

/// Gathers only the tiles that hold live rows. The gathered parts keep their capacity stride, so
/// each part holds these live rows inside its own `S` rows; a partial tile may also carry padding.
impl<'x, D, S, W, B, const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Module<&'x Live<&Rows<D, N, S, W>, S, B>> for AllGather<N, InTiles<T, K, HEAD>>
where
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    B: AxisName,
    [Fresh<Tile<D, N, W, T>>; K]: Default,
{
    type Output = Live<Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>, S, B>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<&Rows<D, N, S, W>, S, B>,
    ) -> Self::Output {
        input.with(collective::all_gather(
            device,
            (*input.value(), input.interval()),
        ))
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
    HbmTensor<D, ChipMap<N>, m![W]>:
        collective::AllReduce<Output = HbmTensor<D, ChipMap<N>, m![W]>>,
{
    type Output = HbmTensor<D, ChipMap<N>, m![W]>;

    fn forward(&self, device: &mut Device, input: HbmTensor<D, ChipMap<N>, m![W]>) -> Self::Output {
        collective::all_reduce(device, input)
    }
}

impl<D: Scalar, R: AxisName, W: AxisName, const N: usize> Module<HbmTensor<D, ChipMap<N>, m![R, W]>>
    for AllReduce<N>
where
    HbmTensor<D, ChipMap<N>, m![R, W]>:
        collective::AllReduce<Output = HbmTensor<D, ChipMap<N>, m![R, W]>>,
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![R, W]>,
    ) -> Self::Output {
        collective::all_reduce(device, input)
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
