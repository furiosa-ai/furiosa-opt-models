//! Media embeddings merged into token embeddings at the spans the caller supplies.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, unroll};

/// Encodes and projects media, then merges its selected features into token embeddings.
#[derive(Clone, DeviceSend)]
pub struct InputEmbedding<Tokens, Encoder, Project, Merge> {
    pub tokens: Tokens,
    pub encoder: Encoder,
    pub projector: Project,
    pub merge: Merge,
}

/// Encodes and projects each image with a stateless encoder, then merges into token embeddings.
impl<K, I, S, X, F, Y, Tokens, Encoder, Project, Merge, const N: usize>
    Module<(K, &mut [(I, S); N])> for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Output = X>,
    Encoder: for<'i> Module<&'i mut I, Output = F>,
    Project: for<'x> Module<&'x F, Output = Y>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (tokens, images): (K, &mut [(I, S); N])) -> X {
        let mut hidden = self.tokens.forward(&mut *device, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (image, selection) = &mut images[index];
                let features = self.encoder.forward(&mut *device, image);
                let features = self.projector.forward(&mut *device, &features);
                hidden = self
                    .merge
                    .forward(&mut *device, (&hidden, &features, &*selection));
            }
        }
        hidden
    }
}

/// Encoded features skip the encoder and the projector.
impl<K, Y, S, X, Tokens, Encoder, Project, Merge, const N: usize> Module<(K, &[(Y, S); N])>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Output = X>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (tokens, features): (K, &[(Y, S); N])) -> X {
        let mut hidden = self.tokens.forward(&mut *device, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (features, selection) = &features[index];
                hidden = self
                    .merge
                    .forward(&mut *device, (&hidden, features, selection));
            }
        }
        hidden
    }
}

/// The encoder is a tower of its own, with an empty env; the state holds the encoder's slot,
/// which every image's pass reuses.
impl<'s, K, I, S, X, F, Y, EncoderState, Tokens, Encoder, Project, Merge, const N: usize, Env>
    Module<((K, &mut [(I, S); N]), Env, &'s mut EncoderState)>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Output = X>,
    Encoder: for<'i, 't> Module<(&'i mut I, (), &'t mut EncoderState), Output = F>,
    Project: for<'x> Module<&'x F, Output = Y>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((tokens, images), _, encoder): ((K, &mut [(I, S); N]), Env, &'s mut EncoderState),
    ) -> X {
        let mut hidden = self.tokens.forward(&mut *device, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (image, selection) = &mut images[index];
                let features = self
                    .encoder
                    .forward(&mut *device, (image, (), &mut *encoder));
                let features = self.projector.forward(&mut *device, &features);
                hidden = self
                    .merge
                    .forward(&mut *device, (&hidden, &features, &*selection));
            }
        }
        hidden
    }
}

/// Merges independently embedded tokens and media using caller-supplied spans.
#[derive(DeviceSend)]
pub struct TokenEmbedding<Tokens, Media, Merge> {
    pub tokens: Tokens,
    pub media: Media,
    pub merge: Merge,
}

/// The state holds the media encoder's slot.
impl<'s, T, I, S, X, Y, O, MediaState, Tokens, Media, Merge, Env>
    Module<((T, I, S), Env, &'s mut MediaState)> for TokenEmbedding<Tokens, Media, Merge>
where
    Tokens: Module<T, Output = X>,
    Media: Module<(I, Env, &'s mut MediaState), Output = Y>,
    Merge: for<'x, 'y> Module<(&'x X, &'y Y, S), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((tokens, media, spans), env, media_state): ((T, I, S), Env, &'s mut MediaState),
    ) -> O {
        let tokens = self.tokens.forward(&mut *device, tokens);
        let media = self.media.forward(&mut *device, (media, env, media_state));
        self.merge.forward(device, (&tokens, &media, spans))
    }
}

/// Replaces the input with the item a selection picks from another input.
#[derive(DeviceSend)]
pub struct Replace<Selection>(pub Selection);

impl<X, Y, S, Selection> Module<(&X, &Y, &S)> for Replace<Selection>
where
    Selection: for<'y, 's> Module<(&'y Y, &'s S), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (_, source, selection): (&X, &Y, &S)) -> X {
        self.0.forward(device, (source, selection))
    }
}
