//! Heads that read one pooled row of a body's output.

use crate::Module;
use crate::tensor::{memory::Transfer, prelude::*};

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
