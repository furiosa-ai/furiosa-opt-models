//! Feature fusion: deep media features injected after prefix layers.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, unroll};

/// Merges media into token embeddings and adds deep visual features after each prefix layer.
#[derive(DeviceSend)]
pub struct DeepFusion<
    Embedding,
    Encoder,
    Project,
    Merge,
    Layer,
    Add,
    const K: usize,
    const TAIL: usize,
> {
    pub embedding: Embedding,
    pub encoder: Encoder,
    pub projector: Project,
    pub merge: Merge,
    /// Each prefix layer, the add of the features injected after it and their projection.
    pub prefix: [(Layer, Add, Project); K],
    pub layers: [Layer; TAIL],
}

/// The slots of a deep fusion: the encoder's, each prefix layer's, then each tail layer's.
type Slots<EncoderState, LayerState, const K: usize, const TAIL: usize> =
    (EncoderState, [LayerState; K], [LayerState; TAIL]);

impl<Embedding, Encoder, Project, Merge, Layer, Add, const K: usize, const TAIL: usize>
    DeepFusion<Embedding, Encoder, Project, Merge, Layer, Add, K, TAIL>
{
    /// The prefix layers, each followed by every media's injected features, then the tail layers.
    fn finish<'s, X, F, Y, S, LayerState, Env: Copy, const MEDIA: usize>(
        &self,
        device: &mut Device,
        env: Env,
        (prefix, tail): (&'s mut [LayerState; K], &'s mut [LayerState; TAIL]),
        mut hidden: X,
        features: &[([F; K], &S); MEDIA],
    ) -> X
    where
        Layer: Module<(X, Env, &'s mut LayerState), Output = X>,
        Project: for<'x> Module<&'x F, Output = Y>,
        Add: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
    {
        if K > 0 {
            #[unroll]
            for (index, slot) in prefix.iter_mut().enumerate() {
                let (layer, add, project) = &self.prefix[index];
                hidden = layer.forward(&mut *device, (hidden, env, slot));
                if MEDIA > 0 {
                    #[unroll]
                    for media in 0..MEDIA {
                        let (features, spans) = &features[media];
                        let feature = project.forward(&mut *device, &features[index]);
                        hidden = add.forward(&mut *device, (&hidden, &feature, *spans));
                    }
                }
            }
        }
        self.layers.forward(device, (hidden, env, tail))
    }
}

/// The encoder is a tower of its own, with an empty env, and every media's pass takes its slot
/// again; the layers read the env.
impl<
    's,
    Tokens,
    I,
    X,
    F,
    Y,
    S,
    EncoderState,
    LayerState,
    Embedding,
    Encoder,
    Project,
    Merge,
    Layer,
    Add,
    const K: usize,
    const TAIL: usize,
    const MEDIA: usize,
    Env: Copy,
>
    Module<(
        (Tokens, [(I, &S); MEDIA]),
        Env,
        &'s mut Slots<EncoderState, LayerState, K, TAIL>,
    )> for DeepFusion<Embedding, Encoder, Project, Merge, Layer, Add, K, TAIL>
where
    Embedding: Module<Tokens, Output = X>,
    Encoder: for<'t> Module<(I, (), &'t mut EncoderState), Output = (F, [F; K])>,
    Project: for<'x> Module<&'x F, Output = Y>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
    Layer: Module<(X, Env, &'s mut LayerState), Output = X>,
    Add: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((tokens, media), env, (encoder, prefix, tail)): (
            (Tokens, [(I, &S); MEDIA]),
            Env,
            &'s mut Slots<EncoderState, LayerState, K, TAIL>,
        ),
    ) -> X {
        let mut hidden = self.embedding.forward(&mut *device, tokens);
        let features = media.map(|(input, spans)| {
            let (features, intermediate) = self
                .encoder
                .forward(&mut *device, (input, (), &mut *encoder));
            let features = self.projector.forward(&mut *device, &features);
            hidden = self
                .merge
                .forward(&mut *device, (&hidden, &features, spans));
            (intermediate, spans)
        });
        self.finish(device, env, (prefix, tail), hidden, &features)
    }
}

// Text-only decode does not run an encoder or manufacture empty visual tensors; the encoder's slot
// is unused.
impl<
    's,
    Tokens,
    X,
    EncoderState,
    LayerState,
    Embedding,
    Encoder,
    Project,
    Merge,
    Layer,
    Add,
    const K: usize,
    const TAIL: usize,
    Env: Copy,
>
    Module<(
        (Tokens, ()),
        Env,
        &'s mut Slots<EncoderState, LayerState, K, TAIL>,
    )> for DeepFusion<Embedding, Encoder, Project, Merge, Layer, Add, K, TAIL>
where
    Embedding: Module<Tokens, Output = X>,
    Layer: Module<(X, Env, &'s mut LayerState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((tokens, ()), env, (_, prefix, tail)): (
            (Tokens, ()),
            Env,
            &'s mut Slots<EncoderState, LayerState, K, TAIL>,
        ),
    ) -> X {
        let mut hidden = self.embedding.forward(&mut *device, tokens);
        if K > 0 {
            #[unroll]
            for (index, slot) in prefix.iter_mut().enumerate() {
                hidden = self.prefix[index]
                    .0
                    .forward(&mut *device, (hidden, env, slot));
            }
        }
        self.layers.forward(device, (hidden, env, tail))
    }
}

// Audio contributes initial embeddings; only visual sources provide deepstack features.
// Their token spans must be disjoint, as in the framework's multimodal token placement.
impl<
    's,
    Tokens,
    I,
    J,
    X,
    F,
    Y,
    S,
    AudioState,
    VisualState,
    LayerState,
    Embedding,
    Audio,
    Visual,
    Project,
    Merge,
    Layer,
    Add,
    const K: usize,
    const TAIL: usize,
    const AUDIO: usize,
    const VISUAL: usize,
    Env: Copy,
>
    Module<(
        (Tokens, ([(I, &S); AUDIO], [(J, &S); VISUAL])),
        Env,
        &'s mut Slots<(AudioState, VisualState), LayerState, K, TAIL>,
    )> for DeepFusion<Embedding, (Audio, Visual), Project, Merge, Layer, Add, K, TAIL>
where
    Embedding: Module<Tokens, Output = X>,
    Audio: for<'t> Module<(I, (), &'t mut AudioState), Output = F>,
    Visual: for<'t> Module<(J, (), &'t mut VisualState), Output = (F, [F; K])>,
    Project: for<'x> Module<&'x F, Output = Y>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
    Layer: Module<(X, Env, &'s mut LayerState), Output = X>,
    Add: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((tokens, (audio, visual)), env, ((audio_state, visual_state), prefix, tail)): (
            (Tokens, ([(I, &S); AUDIO], [(J, &S); VISUAL])),
            Env,
            &'s mut Slots<(AudioState, VisualState), LayerState, K, TAIL>,
        ),
    ) -> X {
        let mut hidden = self.embedding.forward(&mut *device, tokens);
        let _ = audio.map(|(input, spans)| {
            let features = self
                .encoder
                .0
                .forward(&mut *device, (input, (), &mut *audio_state));
            let features = self.projector.forward(&mut *device, &features);
            hidden = self
                .merge
                .forward(&mut *device, (&hidden, &features, spans));
        });
        let features = visual.map(|(input, spans)| {
            let (features, intermediate) = self
                .encoder
                .1
                .forward(&mut *device, (input, (), &mut *visual_state));
            let features = self.projector.forward(&mut *device, &features);
            hidden = self
                .merge
                .forward(&mut *device, (&hidden, &features, spans));
            (intermediate, spans)
        });
        self.finish(device, env, (prefix, tail), hidden, &features)
    }
}
