//! Diffusion pipelines: encode a condition, denoise prepared noise along a trajectory, decode.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Encodes the condition, denoises prepared noise along a trajectory and decodes the result.
#[derive(Clone, DeviceSend)]
pub struct Pipeline<Encode, Prepare, Denoise, Decode> {
    pub encode: Encode,
    pub prepare: Prepare,
    pub denoise: Denoise,
    pub decode: Decode,
}

impl<I, N, C, X, Y, O, J, Encode, Prepare, Denoise, Decode> Module<(I, (N, J))>
    for Pipeline<Encode, Prepare, Denoise, Decode>
where
    Encode: Module<I, Output = C>,
    Prepare: for<'c> Module<(N, &'c C), Output = X>,
    Denoise: for<'c> Module<(X, (&'c C, J)), Output = Y>,
    Decode: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, (noise, steps)): (I, (N, J))) -> Self::Output {
        let condition = self.encode.forward(&mut *device, input);
        let latent = self.prepare.forward(&mut *device, (noise, &condition));
        let latent = self
            .denoise
            .forward(&mut *device, (latent, (&condition, steps)));
        self.decode.forward(device, &latent)
    }
}

/// The state holds the trajectory's and the decoder's slots; the decoder reads the denoised latent.
impl<
    's,
    I,
    N,
    C,
    X,
    Y,
    O,
    J,
    DenoiseState,
    DecodeState,
    Encode,
    Prepare,
    Denoise,
    Decode,
    Env: Copy,
> Module<((I, (N, J)), Env, &'s mut (DenoiseState, DecodeState))>
    for Pipeline<Encode, Prepare, Denoise, Decode>
where
    Encode: Module<I, Output = C>,
    Prepare: for<'c> Module<(N, &'c C), Output = X>,
    Denoise: for<'c> Module<((X, (&'c C, J)), Env, &'s mut DenoiseState), Output = Y>,
    Decode: for<'y> Module<(&'y Y, Env, &'s mut DecodeState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((input, (noise, steps)), env, (denoise, decode)): (
            (I, (N, J)),
            Env,
            &'s mut (DenoiseState, DecodeState),
        ),
    ) -> Self::Output {
        let condition = self.encode.forward(&mut *device, input);
        let latent = self.prepare.forward(&mut *device, (noise, &condition));
        let latent = self
            .denoise
            .forward(&mut *device, ((latent, (&condition, steps)), env, denoise));
        self.decode.forward(device, (&latent, env, decode))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::diffusion::{Guider, Sampler, Transformer};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    struct Encode;

    impl Module<[f64; 2]> for Encode {
        type Output = [f64; 2];

        fn forward(&self, _: &mut Device, input: [f64; 2]) -> [f64; 2] {
            input
        }
    }

    struct Prepare;

    impl<X, Y> Module<(X, Y)> for Prepare {
        type Output = X;

        fn forward(&self, _: &mut Device, (noise, _): (X, Y)) -> X {
            noise
        }
    }

    struct Latent {
        value: f64,
        previous: Option<f64>,
    }

    struct Embed;

    impl Module<(&Latent, &f64)> for Embed {
        type Output = [f64; 2];

        fn forward(&self, _: &mut Device, (latent, condition): (&Latent, &f64)) -> Self::Output {
            [latent.value, *condition]
        }
    }

    struct Time;

    impl Module<(f64, &f64)> for Time {
        type Output = f64;

        fn forward(&self, _: &mut Device, (time, _): (f64, &f64)) -> f64 {
            time
        }
    }

    struct Layer;

    /// Reads its condition from the env and its prefix from its slot.
    impl Module<([f64; 2], (&f64, ()), &mut f64)> for Layer {
        type Output = [f64; 2];

        fn forward(
            &self,
            _: &mut Device,
            (hidden, (time, ()), prefix): ([f64; 2], (&f64, ()), &mut f64),
        ) -> Self::Output {
            [hidden[0] + hidden[1] + time + *prefix, hidden[1]]
        }
    }

    struct Head;

    impl Module<(&[f64; 2], &f64)> for Head {
        type Output = f64;

        fn forward(&self, _: &mut Device, (hidden, _): (&[f64; 2], &f64)) -> f64 {
            hidden[0]
        }
    }

    /// The denoiser under a trajectory's prediction contract: a branch's time conditions it, and
    /// the branch's slot is the denoiser's, each layer's prefix in its own slot.
    struct Prediction(Transformer<Embed, Time, [Layer; 1], Head>);

    type Slot = [f64; 1];

    impl Module<((&Latent, (&f64, (f64, ()))), (), &mut Slot)> for Prediction {
        type Output = f64;

        fn forward(
            &self,
            device: &mut Device,
            ((latent, (condition, (time, ()))), (), state): (
                (&Latent, (&f64, (f64, ()))),
                (),
                &mut Slot,
            ),
        ) -> f64 {
            self.0
                .forward(device, ((latent, condition, time), (), state))
        }
    }

    struct Combine;

    impl Module<([f64; 2], f64)> for Combine {
        type Output = f64;

        fn forward(&self, _: &mut Device, (predictions, scale): ([f64; 2], f64)) -> f64 {
            predictions[0] + scale * (predictions[1] - predictions[0])
        }
    }

    struct Update;

    impl Module<(Latent, f64, f64)> for Update {
        type Output = Latent;

        fn forward(
            &self,
            _: &mut Device,
            (latent, prediction, delta): (Latent, f64, f64),
        ) -> Latent {
            let derivative = latent
                .previous
                .map_or(prediction, |previous| 1.5 * prediction - 0.5 * previous);
            Latent {
                value: latent.value - delta * derivative,
                previous: Some(prediction),
            }
        }
    }

    struct Decode;

    /// The decoder's history is its slot.
    impl Module<(&Latent, (), &mut f64)> for Decode {
        type Output = ([f64; 2], Option<f64>);

        fn forward(
            &self,
            _: &mut Device,
            (latent, (), tail): (&Latent, (), &mut f64),
        ) -> Self::Output {
            let waveform = [*tail, latent.value];
            *tail = latent.value;
            (waveform, latent.previous)
        }
    }

    /// Guidance reads independent prefixes while solver and decoder histories evolve separately.
    #[test]
    fn preserves_independent_histories() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let model = Pipeline {
            encode: Encode,
            prepare: Prepare,
            denoise: Sampler {
                predict: Guider {
                    predict: Prediction(Transformer {
                        embedding: Embed,
                        conditioning: Time,
                        body: [Layer],
                        head: Head,
                    }),
                    combine: Combine,
                },
                update: Update,
            },
            decode: Decode,
        };
        let branches = [[2.0], [5.0]];
        for tail in [0.0, 100.0] {
            let mut state = (branches, tail);
            let steps = (0..2).map(|time| {
                let time = f64::from(time);
                (([(time, ()), (time, ())], 2.0), 0.1)
            });
            let (waveform, history) = model.forward(
                device,
                (
                    (
                        [1.0, 3.0],
                        (
                            Latent {
                                value: 10.0,
                                previous: None,
                            },
                            steps,
                        ),
                    ),
                    (),
                    &mut state,
                ),
            );
            let (slots, last) = state;
            assert_eq!(slots, branches);
            assert_eq!(waveform[0], tail);
            assert!((waveform[1] - 5.595_f64).abs() <= 1e-9);
            assert!((history.unwrap() - 21.7_f64).abs() <= 1e-9);
            assert!((last - 5.595_f64).abs() <= 1e-9);
        }
    }
}
