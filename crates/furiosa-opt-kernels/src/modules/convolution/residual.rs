//! Sums and means of audio frames.

use crate::Module;
use crate::functional::convolution::frames::{Blocked, Edge, Frames, LEAD, Pads, Window, Zero};
use crate::functional::convolution::{frames, residual};
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// `x + y`: a residual update; the result's padding rows repeat its edge samples, for the
/// activation that follows.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sum;

/// The average of three parallel blocks' outputs, its padding rows prepared for `P`'s kind of
/// consumer.
#[derive(Debug, Default, DeviceSend, Transfer)]
pub struct Mean<P = Zero>(pub PhantomData<P>);

impl<P> Clone for Mean<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for Mean<P> {}

/// `x + y` on every row of each block.
impl<C: AxisName, S: Window, X: M> Module<(&Frames<f32, C, S, X>, &Frames<f32, C, S, X>, ())>
    for Sum
{
    type Output = Blocked<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y, ()): (&Frames<f32, C, S, X>, &Frames<f32, C, S, X>, ()),
    ) -> Blocked<f32, C, S, X> {
        let x = frames::rows::<_, _, S, _>(&mut *device, x, LEAD);
        let y = frames::rows::<_, _, S, _>(&mut *device, y, LEAD);
        self.forward(device, ((&x, &y), 1.0))
    }
}

impl<C: AxisName, S: Window, X: M> Module<((&Blocked<f32, C, S, X>, &Blocked<f32, C, S, X>), f32)>
    for Sum
{
    type Output = Blocked<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, y), scale): ((&Blocked<f32, C, S, X>, &Blocked<f32, C, S, X>), f32),
    ) -> Self::Output {
        residual::sum_blocks(device, x, y, scale)
    }
}

impl<'x, 'y, C: AxisName, S: Window, X: M>
    Module<(&'x Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>)> for Sum
{
    type Output = Frames<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (&'x Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>),
    ) -> Self::Output {
        let rows = self.forward(&mut *device, (x, y, ()));
        let mut output = Frames::<f32, C, S, X>::new();
        frames::store::<_, _, S, _>(&mut *device, &rows, &mut output);
        Edge::fill(device, &mut output, S::SAMPLES);
        output
    }
}

/// A residual composition may lend an already borrowed input alongside its owned branch.
impl<'x, 'a, 'y, C: AxisName, S: Window, X: M>
    Module<(&'x &'a Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>)> for Sum
{
    type Output = Frames<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (&'x &'a Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>),
    ) -> Self::Output {
        self.forward(device, (*x, y))
    }
}

impl<'x, C: AxisName, S: Window, P: Pads, X: M>
    Module<&'x (
        Frames<f32, C, S, X>,
        (Frames<f32, C, S, X>, Frames<f32, C, S, X>),
    )> for Mean<P>
{
    type Output = Frames<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x (
            Frames<f32, C, S, X>,
            (Frames<f32, C, S, X>, Frames<f32, C, S, X>),
        ),
    ) -> Self::Output {
        residual::mean::<C, S, P, X>(device, input)
    }
}
