//! Elementwise sums of time-major frames: residual updates and the average of parallel blocks.
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::frames::{self, Blocked, Edge, Frames, LEAD, Pads, Row, Window, Zero};
use crate::Module;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{ZipWith, zip_with};

axes![Term = 2];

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

/// `(x + y) * scale` on every row of each block.
impl<C: AxisName, S: Window, X: M> Module<((&Blocked<f32, C, S, X>, &Blocked<f32, C, S, X>), f32)>
    for Sum
{
    type Output = Blocked<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, y), scale): ((&Blocked<f32, C, S, X>, &Blocked<f32, C, S, X>), f32),
    ) -> Blocked<f32, C, S, X> {
        zip_with(
            device,
            ZipWith::<Blocked<f32, C, S, X>, Interleave<m![{ Row<S> }, C / 8]>>::eights(
                |pair, ()| pair.narrow().zip_add().mul(scale).widen(),
            ),
            (x.view(), y.view(), ()),
        )
    }
}

/// `x + y`: a residual update; the result's padding rows repeat its edge samples, for the
/// activation that follows.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sum;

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
        (a, (b, c)): &'x (
            Frames<f32, C, S, X>,
            (Frames<f32, C, S, X>, Frames<f32, C, S, X>),
        ),
    ) -> Self::Output {
        let rows = {
            let partial = Sum.forward(&mut *device, (a, b, ()));
            let c = frames::rows::<_, _, S, _>(&mut *device, c, LEAD);
            Sum.forward(&mut *device, ((&partial, &c), 1.0 / 3.0))
        };
        let mut output = Frames::<f32, C, S, X>::new();
        frames::store::<_, _, S, _>(&mut *device, &rows, &mut output);
        P::fill(device, &mut output, S::SAMPLES);
        output
    }
}
