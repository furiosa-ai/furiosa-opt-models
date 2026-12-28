//! The denoising network: input embeddings (one for a sequence that packs several streams), layer
//! bodies sharing one condition, control branches and condition-bearing heads.

use crate::Module;
use crate::ops::functional::convolution::image::Vector;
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

impl<Width: AxisName> Module<&HbmTensor<f32, m![1], m![1]>> for Time<Width> {
    type Output = Vector<Width>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![1]>) -> Self::Output {
        const { assert!(Width::SIZE % 2 == 0) };
        todo!(
            "NPU timestep cosine/sine embedding with period 10000 and half-width frequency divisor"
        )
    }
}

/// Runs two streams, joins them for a shared body and selects output using the retained spans.
#[derive(DeviceSend)]
pub struct DualStream<First, Join, Second, Select> {
    pub first: First,
    pub join: Join,
    pub second: Second,
    pub select: Select,
}

impl<'e, X, Y, Z, W, O, S, E, FirstEnv, SecondEnv, First, Join, Second, Select>
    Module<((X, Y), (&'e E, (FirstEnv, SecondEnv)))> for DualStream<First, Join, Second, Select>
where
    First: Module<((X, Y), (&'e E, FirstEnv)), Output = (X, Y)>,
    Join: for<'x> Module<&'x (X, Y), Output = (Z, S)>,
    Second: Module<(Z, (&'e E, SecondEnv)), Output = W>,
    Select: for<'x> Module<(&'x W, S), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (first_env, second_env))): ((X, Y), (&'e E, (FirstEnv, SecondEnv))),
    ) -> Self::Output {
        let hidden = self
            .first
            .forward(&mut *device, (hidden, (condition, first_env)));
        let (hidden, spans) = self.join.forward(&mut *device, &hidden);
        let hidden = self
            .second
            .forward(&mut *device, (hidden, (condition, second_env)));
        self.select.forward(device, (&hidden, spans))
    }
}

/// The env holds the condition, then the first stage's reader and the second's; the state holds
/// both stages' slots.
impl<
    's,
    'e,
    X,
    Y,
    Z,
    W,
    O,
    S,
    E,
    FirstEnv,
    SecondEnv,
    FirstState,
    SecondState,
    First,
    Join,
    Second,
    Select,
>
    Module<(
        (X, Y),
        (&'e E, (FirstEnv, SecondEnv)),
        &'s mut (FirstState, SecondState),
    )> for DualStream<First, Join, Second, Select>
where
    First: Module<((X, Y), (&'e E, FirstEnv), &'s mut FirstState), Output = (X, Y)>,
    Join: for<'x> Module<&'x (X, Y), Output = (Z, S)>,
    Second: Module<(Z, (&'e E, SecondEnv), &'s mut SecondState), Output = W>,
    Select: for<'x> Module<(&'x W, S), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (first_env, second_env)), (first, second)): (
            (X, Y),
            (&'e E, (FirstEnv, SecondEnv)),
            &'s mut (FirstState, SecondState),
        ),
    ) -> Self::Output {
        let hidden = self
            .first
            .forward(&mut *device, (hidden, (condition, first_env), first));
        let (hidden, spans) = self.join.forward(&mut *device, &hidden);
        let hidden = self
            .second
            .forward(&mut *device, (hidden, (condition, second_env), second));
        self.select.forward(device, (&hidden, spans))
    }
}

/// Modulates the final norm from the condition and projects normalized hidden values to output.
#[derive(DeviceSend)]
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

/// Applies independent video and audio heads using the same condition.
#[derive(DeviceSend)]
pub struct PairedHead<Video, Audio> {
    pub video: Video,
    pub audio: Audio,
}

impl<X, Y, E, V, A, Video, Audio> Module<(&(X, Y), &E)> for PairedHead<Video, Audio>
where
    Video: for<'a, 'b> Module<(&'a X, &'b E), Output = V>,
    Audio: for<'a, 'b> Module<(&'a Y, &'b E), Output = A>,
{
    type Output = (V, A);

    fn forward(
        &self,
        device: &mut Device,
        ((video, audio), condition): (&(X, Y), &E),
    ) -> Self::Output {
        let video = self.video.forward(&mut *device, (video, condition));
        let audio = self.audio.forward(device, (audio, condition));
        (video, audio)
    }
}
