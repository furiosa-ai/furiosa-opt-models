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

impl<BodyArgs, C, I, O, Body, Head> Module<(BodyArgs, C)> for Pooler<Body, Head>
where
    Body: Module<BodyArgs, Output = I>,
    Head: for<'b> Module<(&'b I, C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): (BodyArgs, C)) -> Self::Output {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, operand))
    }
}

/// A borrowed input and pooling operand.
impl<I, C, H, O, Body, Head> Module<&(I, C)> for Pooler<Body, Head>
where
    Body: for<'x> Module<&'x I, Output = H>,
    Head: for<'a, 'b> Module<(&'a H, &'b C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): &(I, C)) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, operand))
    }
}

/// An exclusively borrowed input, such as one with caller-owned captures, and pooling operand.
impl<I, C, H, O, Body, Head> Module<&mut (I, C)> for Pooler<Body, Head>
where
    Body: for<'i> Module<&'i mut I, Output = H>,
    Head: for<'a, 'b> Module<(&'a H, &'b C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, operand): &mut (I, C)) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.head.forward(device, (&hidden, &*operand))
    }
}
