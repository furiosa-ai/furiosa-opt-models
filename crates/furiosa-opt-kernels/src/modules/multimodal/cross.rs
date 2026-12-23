//! Encoder-decoder memory: cross layers write the encoded source once and read it on later calls.

use crate::Module;
use crate::modules::generic::{Branch, Interleave, Layers, Rolled};
use crate::modules::language::Backbone;
use furiosa_opt_std::prelude::{Device, DeviceSend};

impl<Embedding, Text, Cross, const TEXT: usize, const CROSS: usize, const ORDER: &'static [Branch]>
    Backbone<Embedding, Interleave<([Text; TEXT], [Cross; CROSS]), ORDER>>
{
    /// The backbone without its cross layers, for a call without encoder memory: the text layers
    /// run in their order and no cross layer's state is read or written.
    pub fn text(&self) -> Backbone<&Embedding, Layers<&[Text; TEXT], Rolled>> {
        Backbone {
            embedding: &self.embedding,
            body: Layers {
                layers: &self.body.layers.0,
                kind: Rolled,
            },
        }
    }
}

/// Encodes a source and runs the decoder while populating caller-owned encoder memory.
#[derive(Clone, DeviceSend)]
pub struct EncoderDecoder<Encoder, Decoder> {
    pub encoder: Encoder,
    pub decoder: Decoder,
}

/// The decoder reads the env beside the encoded source, which its cross layers store in their
/// memory slots; later calls of the decoder alone pass `()` for the source and read that memory.
impl<'s, I, J, M, EncoderState, DecoderState, O, Encoder, Decoder, Env: Copy>
    Module<((I, J), Env, &'s mut (EncoderState, DecoderState))> for EncoderDecoder<Encoder, Decoder>
where
    Encoder: Module<(I, Env, &'s mut EncoderState), Output = M>,
    Decoder: for<'m> Module<(J, (Env, &'m M), &'s mut DecoderState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((input, tokens), env, (encoder, decoder)): (
            (I, J),
            Env,
            &'s mut (EncoderState, DecoderState),
        ),
    ) -> Self::Output {
        let hidden = self.encoder.forward(&mut *device, (input, env, encoder));
        self.decoder
            .forward(device, (tokens, (env, &hidden), decoder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    struct Pass;

    impl<Env> Module<(i32, Env, &mut ())> for Pass {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, _, _): (i32, Env, &mut ())) -> i32 {
            input
        }
    }

    struct Composed<A, B>(A, B);

    impl<Args, Y, Z, A, B> Module<Args> for Composed<A, B>
    where
        A: Module<Args, Output = Y>,
        B: for<'y> Module<&'y Y, Output = Z>,
    {
        type Output = Z;

        fn forward(&self, device: &mut Device, args: Args) -> Z {
            let hidden = self.0.forward(&mut *device, args);
            self.1.forward(device, &hidden)
        }
    }

    struct CrossLayer;

    struct Token;

    impl Module<&i32> for Token {
        type Output = i32;

        fn forward(&self, _: &mut Device, token: &i32) -> i32 {
            *token
        }
    }

    struct Score;

    impl Module<&i32> for Score {
        type Output = i32;

        fn forward(&self, _: &mut Device, hidden: &i32) -> i32 {
            hidden * 2
        }
    }

    impl<'e, Env> Module<(i32, (Env, &'e i32), &mut (i32, i32))> for CrossLayer {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (input, (_, source), (state, cache)): (i32, (Env, &'e i32), &mut (i32, i32)),
        ) -> i32 {
            *cache = *source;
            *state += input + *cache;
            *state
        }
    }

    impl<Env> Module<(i32, (Env, ()), &mut (i32, i32))> for CrossLayer {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (input, _, (state, cache)): (i32, (Env, ()), &mut (i32, i32)),
        ) -> i32 {
            *state += input + *cache;
            *state
        }
    }

    /// Encode writes memory once; decode reuses it without modifying the stored encoder values.
    #[test]
    fn reuses_encoder_memory() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let model = EncoderDecoder {
            encoder: Pass,
            decoder: Composed(
                Backbone {
                    embedding: Token,
                    body: [CrossLayer, CrossLayer],
                },
                Score,
            ),
        };
        let mut state = ((), [(0, 0), (0, 0)]);
        let expected = model.forward(device, ((7, &3), (), &mut state));
        let ((), [(_, first), (_, second)]) = state;
        assert_eq!((first, second), (7, 7));
        let mut body = [(0, first), (0, second)];
        let read = ((), ());
        let hidden = model.decoder.0.forward(device, (&3, read, &mut body));
        for _ in 0..2 {
            assert_eq!(model.decoder.1.forward(device, &hidden), expected);
        }
        assert_eq!(body, [(10, 7), (17, 7)]);
    }
}
