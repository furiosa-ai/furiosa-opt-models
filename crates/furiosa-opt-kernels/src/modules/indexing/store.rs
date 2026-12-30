//! Rows written to HBM, whole or from an offset on.

use crate::Module;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::HiddenRows;
use crate::functional::linear::argmax::Selected;
use crate::functional::normalization::Spread;
use crate::primitives::hardware::layout::Tile;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// Store rows in HBM: projection feature slices as contiguous BF16 rows, a selection's tokens, or
/// a tensor or a tile of rows into storage its caller owns.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Store;

impl<Width: AxisName, Rows: AxisName, Chips: M + 'static> Module<&Spread<Width, Rows, Chips>>
    for Store
{
    type Output = HiddenRows<Chips, Width, Rows>;

    fn forward(&self, device: &mut Device, input: &Spread<Width, Rows, Chips>) -> Self::Output {
        scatter::scatter_spread(device, input)
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        (&Spread<Width, Rows, Chips>, Live<(), Rows>),
        &mut HiddenRows<Chips, Width, Rows>,
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (rows, output): (
            (&Spread<Width, Rows, Chips>, Live<(), Rows>),
            &mut HiddenRows<Chips, Width, Rows>,
        ),
    ) {
        scatter::scatter_live(device, rows, output)
    }
}

/// Only the live rows, into a new place.
impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(&Spread<Width, Rows, Chips>, Live<(), Rows>)> for Store
{
    type Output = HiddenRows<Chips, Width, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: (&Spread<Width, Rows, Chips>, Live<(), Rows>),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&Live<Spread<Width, Rows, Chips>, Rows>> for Store
{
    type Output = HiddenRows<Chips, Width, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Self::Output {
        self.forward(device, (input.value(), input.with(())))
    }
}

impl<D: MaterializableScalar, Chips: M, E: M>
    Module<(&HbmTensor<D, Chips, E>, &mut HbmTensor<D, Chips, E>)> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (&HbmTensor<D, Chips, E>, &mut HbmTensor<D, Chips, E>),
    ) {
        scatter::store(device, input, output)
    }
}

impl<D: MaterializableScalar, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<(
        &Live<&HbmTensor<D, C, m![R, W]>, R, B>,
        &mut HbmTensor<D, C, m![R, W]>,
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &Live<&HbmTensor<D, C, m![R, W]>, R, B>,
            &mut HbmTensor<D, C, m![R, W]>,
        ),
    ) {
        scatter::scatter_prefix(device, input, output)
    }
}

impl<D: MaterializableScalar, R: AxisName, S: AxisName, const N: usize, Chips: M + 'static>
    Module<(
        &HbmTensor<D, Chips, m![{ Symbol<Tile<R, N>> }, S]>,
        (&mut HbmTensor<D, Chips, m![R, S]>, usize),
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, target): (
            &HbmTensor<D, Chips, m![{ Symbol<Tile<R, N>> }, S]>,
            (&mut HbmTensor<D, Chips, m![R, S]>, usize),
        ),
    ) {
        scatter::slice_scatter(device, tile, target)
    }
}

impl<R: AxisName, Chips: M + 'static> Module<&Selected<R, Chips>> for Store {
    type Output = HbmTensor<i32, Chips, m![R]>;

    fn forward(&self, device: &mut Device, tokens: &Selected<R, Chips>) -> Self::Output {
        scatter::scatter_chosen(device, tokens)
    }
}

impl<R: AxisName, Capacity: AxisName, Chips: M + 'static>
    Module<(
        &Selected<R, Chips>,
        (&mut HbmTensor<i32, Chips, m![Capacity]>, usize),
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tokens, target): (
            &Selected<R, Chips>,
            (&mut HbmTensor<i32, Chips, m![Capacity]>, usize),
        ),
    ) {
        scatter::slice_scatter_chosen(device, tokens, target)
    }
}

/// A tile's live rows into storage its caller owns, so a launch stores its tiles in turn.
impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &Live<Spread<Width, Rows, Chips>, Rows>,
        &mut HiddenRows<Chips, Width, Rows>,
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &Live<Spread<Width, Rows, Chips>, Rows>,
            &mut HiddenRows<Chips, Width, Rows>,
        ),
    ) {
        crate::Module::forward(self, device, ((input.value(), input.with(())), output));
    }
}
