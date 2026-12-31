//! Heads that read one pooled or selected row of a body's output, and the masked head.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Returns both body features and the head output computed from those features.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct FeatureHead<Body, Head> {
    pub body: Body,
    pub head: Head,
}

impl<Args, X, O, Body, Head> Module<Args> for FeatureHead<Body, Head>
where
    Body: Module<Args, Output = X>,
    Head: for<'x> Module<&'x X, Output = O>,
{
    type Output = (X, O);

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let hidden = self.body.forward(&mut *device, args);
        let output = self.head.forward(device, &hidden);
        (hidden, output)
    }
}

/// Runs a body, then passes its hidden output and the caller's pooling operand to a head.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Pooler<Body, Head> {
    pub body: Body,
    pub head: Head,
}

impl<BodyArgs, C, X, O, Body, Head> Module<(BodyArgs, C)> for Pooler<Body, Head>
where
    Body: Module<BodyArgs, Output = X>,
    Head: for<'b> Module<(&'b X, C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): (BodyArgs, C)) -> Self::Output {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, operand))
    }
}

/// A borrowed input and pooling operand.
impl<I, C, X, O, Body, Head> Module<&(I, C)> for Pooler<Body, Head>
where
    Body: for<'x> Module<&'x I, Output = X>,
    Head: for<'a, 'b> Module<(&'a X, &'b C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): &(I, C)) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, operand))
    }
}

/// An exclusively borrowed input, such as one with caller-owned captures, and pooling operand.
impl<I, C, X, O, Body, Head> Module<&mut (I, C)> for Pooler<Body, Head>
where
    Body: for<'i> Module<&'i mut I, Output = X>,
    Head: for<'a, 'b> Module<(&'a X, &'b C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): &mut (I, C)) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, &*operand))
    }
}

/// Pools hidden rows using the supplied operand, then computes sequence scores.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct SequenceHead<Pool, Score> {
    pub pool: Pool,
    pub score: Score,
}

impl<Args, Y, Z, Pool, Score> Module<Args> for SequenceHead<Pool, Score>
where
    Pool: Module<Args, Output = Y>,
    Score: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let pooled = self.pool.forward(&mut *device, args);
        self.score.forward(device, &pooled)
    }
}

/// Selects hidden rows with a stored offset operand.
#[derive(DeviceSend)]
pub struct SelectRow<Selection, Offset> {
    pub select: Selection,
    pub offset: Offset,
}

impl<X, Y, Selection, Offset> Module<&X> for SelectRow<Selection, Offset>
where
    Selection: for<'a, 'b> Module<(&'a X, &'b Offset), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: &X) -> Y {
        self.select.forward(device, (input, &self.offset))
    }
}
