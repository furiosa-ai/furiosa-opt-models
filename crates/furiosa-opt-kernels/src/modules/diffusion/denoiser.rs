//! The denoising network: input embeddings (one for a sequence that packs several streams), layer
//! bodies sharing one condition, control branches and condition-bearing heads.

use crate::load::Load;
use crate::ops::image::Vector;
use crate::tensor::memory::residency::Residency;
use crate::{Layers, Module, Unrolled};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Embeds the latent, conditions a layer stack and applies its head without geometry restoration.
pub type Denoiser<Embedding, Conditioning, Collection, Head> =
    Transformer<Embedding, Conditioning, Layers<Collection, Unrolled>, Head>;

/// Embeds the input and the condition, runs the body and applies the head.
#[derive(DeviceSend, Load)]
pub struct Transformer<Embedding, Conditioning, Body, Head> {
    #[load(rename = "")]
    pub embedding: Embedding,
    #[load(rename = "")]
    pub conditioning: Conditioning,
    #[load(rename = "")]
    pub body: Body,
    #[load(rename = "")]
    pub head: Head,
}

/// The input is the sample, the encoded text and the time; the env holds the body's reader and the
/// head's. The body reads the condition in its env, the head beside the hidden values.
impl<
    's,
    'x,
    I,
    C,
    T,
    X,
    K,
    Y,
    O,
    BodyEnv: Copy,
    HeadEnv: Copy,
    EmbeddingState,
    ConditioningState,
    BodyState,
    HeadState,
    Embedding,
    Conditioning,
    Body,
    Head,
>
    Module<(
        (I, &'x C, T),
        (BodyEnv, HeadEnv),
        &'s mut (EmbeddingState, ConditioningState, BodyState, HeadState),
    )> for Transformer<Embedding, Conditioning, Body, Head>
where
    Embedding: Module<((I, &'x C), (BodyEnv, HeadEnv), &'s mut EmbeddingState), Output = X>,
    Conditioning: Module<((T, &'x C), (BodyEnv, HeadEnv), &'s mut ConditioningState), Output = K>,
    Body: for<'k> Module<(X, (&'k K, BodyEnv), &'s mut BodyState), Output = Y>,
    Head: for<'y, 'k> Module<((&'y Y, &'k K), HeadEnv, &'s mut HeadState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((input, encoded, time), env, (embedding, conditioning, body, head)): (
            (I, &'x C, T),
            (BodyEnv, HeadEnv),
            &'s mut (EmbeddingState, ConditioningState, BodyState, HeadState),
        ),
    ) -> Self::Output {
        let condition = self
            .conditioning
            .forward(&mut *device, ((time, encoded), env, conditioning));
        let hidden = self
            .embedding
            .forward(&mut *device, ((input, encoded), env, embedding));
        let hidden = self
            .body
            .forward(&mut *device, (hidden, (&condition, env.0), body));
        self.head
            .forward(device, ((&hidden, &condition), env.1, head))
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

/// A step's packed rows and its timesteps' embedding: the timesteps embedded, then their rows
/// trimmed; each media embedded, then its span taken; then the spans packed with the text rows.
#[derive(DeviceSend, Load)]
pub struct PackedEmbedding<Time, Trim, Media, Spans, Join> {
    #[load(rename = "")]
    pub time: Time,
    #[load(rename = "")]
    pub trim: Trim,
    #[load(rename = "")]
    pub media: Media,
    #[load(rename = "")]
    pub spans: Spans,
    #[load(rename = "")]
    pub join: Join,
}

/// The state holds the media embeddings' and the spans' slots.
impl<'s, T, M, X, E, U, V, W, O, MediaState, SpansState, Time, Trim, Media, Spans, Join, Env: Copy>
    Module<((T, M, X), Env, &'s mut (MediaState, SpansState))>
    for PackedEmbedding<Time, Trim, Media, Spans, Join>
where
    Time: Module<T, Output = E>,
    Trim: for<'e> Module<&'e E, Output = U>,
    Media: Module<(M, Env, &'s mut MediaState), Output = (V, W)>,
    Spans: for<'v> Module<((&'v V, &'v W), Env, &'s mut SpansState)>,
    Join: for<'p, 'v> Module<
            (
                &'p <Spans as Module<((&'v V, &'v W), Env, &'s mut SpansState)>>::Output,
                X,
            ),
            Output = O,
        >,
{
    type Output = (O, U);

    fn forward(
        &self,
        device: &mut Device,
        ((times, media, text), env, (media_state, spans)): (
            (T, M, X),
            Env,
            &'s mut (MediaState, SpansState),
        ),
    ) -> Self::Output {
        let embedded = self.time.forward(&mut *device, times);
        let time = self.trim.forward(&mut *device, &embedded);
        let media = self.media.forward(&mut *device, (media, env, media_state));
        let spans = self
            .spans
            .forward(&mut *device, ((&media.0, &media.1), env, spans));
        let hidden = self.join.forward(device, (&spans, text));
        (hidden, time)
    }
}

/// Embeds a control input and emits a residual from each condition-bearing layer.
#[derive(DeviceSend)]
pub struct Control<Embedding, Projection, Add, Modules> {
    pub embedding: Embedding,
    pub projection: Projection,
    pub add: Add,
    pub layers: Modules,
}

/// The env holds the condition and the reader every control layer reads; the state holds each
/// control layer's slot.
impl<
    's,
    'e,
    X,
    I,
    A,
    Y,
    E,
    R,
    LayerState,
    Embedding,
    Projection,
    Add,
    Layer,
    Head,
    const N: usize,
    Env: Copy,
> Module<((&X, I), (&'e E, Env), &'s mut [LayerState; N])>
    for Control<Embedding, Projection, Add, [(Layer, Head); N]>
where
    Embedding: Module<I, Output = A>,
    Projection: for<'x> Module<&'x A, Output = Y>,
    Add: for<'x, 'y> Module<(&'x X, &'y Y), Output = Y>,
    Layer: Module<(Y, (&'e E, Env), &'s mut LayerState), Output = Y>,
    Head: for<'x> Module<&'x Y, Output = R>,
{
    type Output = [R; N];

    fn forward(
        &self,
        device: &mut Device,
        ((input, control), (condition, env), state): (
            (&X, I),
            (&'e E, Env),
            &'s mut [LayerState; N],
        ),
    ) -> Self::Output {
        let control = self.embedding.forward(&mut *device, control);
        let control = self.projection.forward(&mut *device, &control);
        let mut hidden = Some(self.add.forward(&mut *device, (input, &control)));
        let mut layers = state.iter_mut().zip(&self.layers);
        [(); N].map(|()| {
            let (slot, (layer, head)) = layers.next().expect("one slot for each control layer");
            let input = hidden
                .take()
                .expect("every layer hands its output to the next");
            let output = layer.forward(&mut *device, (input, (condition, env), slot));
            let residual = head.forward(&mut *device, &output);
            hidden = Some(output);
            residual
        })
    }
}

/// Computes control residuals once and injects them after each conditioned layer.
#[derive(DeviceSend)]
pub struct Controlled<Control, Modules, Inject> {
    pub control: Control,
    pub layers: Modules,
    pub inject: Inject,
}

/// The env holds the condition, then the control's reader and the one every layer reads; the state
/// holds the control's slot and, for each layer, its slot and its injection's.
impl<
    's,
    'e,
    X,
    I,
    E,
    R,
    ControlEnv: Copy,
    LayerEnv: Copy,
    ControlState,
    LayerState,
    InjectState,
    Control,
    Layer,
    Inject,
    const N: usize,
>
    Module<(
        (X, I),
        (&'e E, (ControlEnv, LayerEnv)),
        &'s mut (ControlState, [(LayerState, InjectState); N]),
    )> for Controlled<Control, [Layer; N], Inject>
where
    Control: for<'x> Module<((&'x X, I), (&'e E, ControlEnv), &'s mut ControlState), Output = R>,
    Layer: Module<(X, (&'e E, LayerEnv), &'s mut LayerState), Output = X>,
    Inject: for<'r> Module<((X, &'r R), (&'e E, LayerEnv), &'s mut InjectState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, control), (condition, (control_env, env)), (control_state, layers)): (
            (X, I),
            (&'e E, (ControlEnv, LayerEnv)),
            &'s mut (ControlState, [(LayerState, InjectState); N]),
        ),
    ) -> X {
        let residuals = self.control.forward(
            &mut *device,
            ((&hidden, control), (condition, control_env), control_state),
        );
        layers.iter_mut().zip(&self.layers).fold(
            hidden,
            |hidden, ((layer_state, inject_state), layer)| {
                let next = layer.forward(&mut *device, (hidden, (condition, env), layer_state));
                self.inject.forward(
                    &mut *device,
                    ((next, &residuals), (condition, env), inject_state),
                )
            },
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

/// Refines image and text streams separately, then joins them for a conditioned body.
#[derive(DeviceSend, Load)]
pub struct Refined<Image, Text, Join, Body> {
    #[load(rename = "")]
    pub image: Image,
    #[load(rename = "")]
    pub text: Text,
    #[load(rename = "")]
    pub join: Join,
    #[load(rename = "")]
    pub body: Body,
}

/// The env holds the condition, then the image refiner's, the text refiner's and the body's
/// readers; the text refiner reads no condition. The state holds the three stages' slots.
impl<
    's,
    'e,
    X,
    Y,
    A,
    B,
    Z,
    O,
    E,
    ImageEnv,
    TextEnv,
    BodyEnv,
    ImageState,
    TextState,
    BodyState,
    Image,
    Text,
    Join,
    Body,
>
    Module<(
        (X, Y),
        (&'e E, (ImageEnv, TextEnv, BodyEnv)),
        &'s mut (ImageState, TextState, BodyState),
    )> for Refined<Image, Text, Join, Body>
where
    Image: Module<(X, (&'e E, ImageEnv), &'s mut ImageState), Output = A>,
    Text: Module<(Y, TextEnv, &'s mut TextState), Output = B>,
    Join: for<'a, 'b> Module<(&'a A, &'b B), Output = Z>,
    Body: Module<(Z, (&'e E, BodyEnv), &'s mut BodyState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (
            (image, text),
            (condition, (image_env, text_env, body_env)),
            (image_state, text_state, body),
        ): (
            (X, Y),
            (&'e E, (ImageEnv, TextEnv, BodyEnv)),
            &'s mut (ImageState, TextState, BodyState),
        ),
    ) -> Self::Output {
        let image = self
            .image
            .forward(&mut *device, (image, (condition, image_env), image_state));
        let text = self
            .text
            .forward(&mut *device, (text, text_env, text_state));
        let hidden = self.join.forward(&mut *device, (&image, &text));
        self.body
            .forward(device, (hidden, (condition, body_env), body))
    }
}

/// Runs a conditioned body, then a final stage that borrows its output and the same condition.
#[derive(DeviceSend, Load)]
pub struct Terminal<Body, Last> {
    #[load(rename = "")]
    pub body: Body,
    #[load(rename = "")]
    pub last: Last,
}

/// The env holds the condition, then the body's reader and the last stage's; the state holds both
/// stages' slots.
impl<'s, 'e, X, Y, O, E, BodyEnv, LastEnv, BodyState, LastState, Body, Last>
    Module<(
        X,
        (&'e E, (BodyEnv, LastEnv)),
        &'s mut (BodyState, LastState),
    )> for Terminal<Body, Last>
where
    Body: Module<(X, (&'e E, BodyEnv), &'s mut BodyState), Output = Y>,
    Last: for<'y> Module<(&'y Y, (&'e E, LastEnv), &'s mut LastState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (body_env, last_env)), (body, last)): (
            X,
            (&'e E, (BodyEnv, LastEnv)),
            &'s mut (BodyState, LastState),
        ),
    ) -> Self::Output {
        let hidden = self
            .body
            .forward(&mut *device, (hidden, (condition, body_env), body));
        self.last
            .forward(device, (&hidden, (condition, last_env), last))
    }
}

/// Modulates the final norm from the condition and projects normalized hidden values to output.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Modulation, Norm, Projection))]
pub struct Head<Modulation, Norm, Projection> {
    #[load(rename = "")]
    pub modulation: Modulation,
    #[load(rename = "")]
    pub norm: Norm,
    #[load(rename = "")]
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

impl<X, E, M, Y, O, Modulation, Norm, Projection, Env> Module<((&X, &E), Env, &mut ())>
    for Head<Modulation, Norm, Projection>
where
    Self: for<'a, 'b> Module<(&'a X, &'b E), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, condition), _, _): ((&X, &E), Env, &mut ()),
    ) -> O {
        self.forward(device, (hidden, condition))
    }
}

/// Applies independent video and audio heads using the same condition.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Video, Audio))]
pub struct PairedHead<Video, Audio> {
    #[load(rename = "")]
    pub video: Video,
    #[load(rename = "")]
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

impl<X, Y, E, V, A, Video, Audio, Env> Module<((&(X, Y), &E), Env, &mut ())>
    for PairedHead<Video, Audio>
where
    Self: for<'a, 'b> Module<(&'a (X, Y), &'b E), Output = (V, A)>,
{
    type Output = (V, A);

    fn forward(
        &self,
        device: &mut Device,
        ((input, condition), _, _): ((&(X, Y), &E), Env, &mut ()),
    ) -> Self::Output {
        self.forward(device, (input, condition))
    }
}
