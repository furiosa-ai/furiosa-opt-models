//! The denoising network: input embeddings (one for a sequence that packs several streams), layer
//! bodies sharing one condition, control branches and condition-bearing heads.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Embeds the input and the condition, runs the body and applies the head.
#[derive(DeviceSend)]
pub struct Transformer<Embedding, Conditioning, Body, Head> {
    pub embedding: Embedding,
    pub conditioning: Conditioning,
    pub body: Body,
    pub head: Head,
}

/// The input is the sample, the encoded text and the time; the env holds the body's reader.
impl<'x, I, C, T, X, K, Y, O, BodyEnv: Copy, Embedding, Conditioning, Body, Head>
    Module<((I, &'x C, T), BodyEnv)> for Transformer<Embedding, Conditioning, Body, Head>
where
    Embedding: Module<(I, &'x C), Output = X>,
    Conditioning: Module<(T, &'x C), Output = K>,
    Body: for<'k> Module<(X, (&'k K, BodyEnv)), Output = Y>,
    Head: for<'y, 'k> Module<(&'y Y, &'k K), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((input, encoded, time), env): ((I, &'x C, T), BodyEnv),
    ) -> Self::Output {
        let condition = self.conditioning.forward(&mut *device, (time, encoded));
        let hidden = self.embedding.forward(&mut *device, (input, encoded));
        let hidden = self.body.forward(&mut *device, (hidden, (&condition, env)));
        self.head.forward(device, (&hidden, &condition))
    }
}

/// The input is the sample, the encoded text and the time; the state holds the body's slot.
impl<'s, 'x, I, C, T, X, K, Y, O, BodyEnv: Copy, BodyState, Embedding, Conditioning, Body, Head>
    Module<((I, &'x C, T), BodyEnv, &'s mut BodyState)>
    for Transformer<Embedding, Conditioning, Body, Head>
where
    Embedding: Module<(I, &'x C), Output = X>,
    Conditioning: Module<(T, &'x C), Output = K>,
    Body: for<'k> Module<(X, (&'k K, BodyEnv), &'s mut BodyState), Output = Y>,
    Head: for<'y, 'k> Module<(&'y Y, &'k K), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((input, encoded, time), env, body): ((I, &'x C, T), BodyEnv, &'s mut BodyState),
    ) -> Self::Output {
        let condition = self.conditioning.forward(&mut *device, (time, encoded));
        let hidden = self.embedding.forward(&mut *device, (input, encoded));
        let hidden = self
            .body
            .forward(&mut *device, (hidden, (&condition, env), body));
        self.head.forward(device, (&hidden, &condition))
    }
}

/// Timestep cosine/sine embedding with period 10000 and a half-width frequency divisor.
#[derive(DeviceSend)]
pub struct Time<Width>(pub PhantomData<Width>);

impl<Width> Default for Time<Width> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Modulates the final norm from the condition and projects normalized hidden values to output.
#[derive(DeviceSend, Transfer)]
pub struct Head<Modulation, Norm, Projection> {
    pub modulation: Modulation,
    pub norm: Norm,
    pub projection: Projection,
}

impl<X, E, M, Y, O, Modulation, Norm, Projection> Module<(&X, &E)>
    for Head<Modulation, Norm, Projection>
where
    Modulation: for<'x> Module<&'x E, Output = M>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = Y>,
    Projection: for<'x> Module<&'x Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (hidden, condition): (&X, &E)) -> O {
        let modulation = self.modulation.forward(&mut *device, condition);
        let hidden = self.norm.forward(&mut *device, (hidden, &modulation));
        self.projection.forward(device, &hidden)
    }
}
