//! Modality-routed generation: text or image input runs one shared body and that modality's head.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// A value of the text or of the image modality.
pub enum Modality<Text, Image> {
    Text(Text),
    Image(Image),
}

/// Embeds text or image input, runs the shared body and applies that modality's head.
#[derive(DeviceSend)]
pub struct Generative<Text, Image, Body, TextHead, ImageHead> {
    pub text: Text,
    pub image: Image,
    pub body: Body,
    pub heads: (TextHead, ImageHead),
}

/// Either modality's input beside its head's operand, the env telling the body to write or read
/// its shared memory; the state holds the shared body's slot.
impl<'s, T, I, X, Y, U, V, H, L, O, P, BodyState, Text, Image, Body, TextHead, ImageHead, Env>
    Module<(Modality<(T, H), (I, L)>, Env, &'s mut BodyState)>
    for Generative<Text, Image, Body, TextHead, ImageHead>
where
    Text: Module<T, Output = X>,
    Image: Module<I, Output = Y>,
    Body: Module<(X, Env, &'s mut BodyState), Output = U>
        + Module<(Y, Env, &'s mut BodyState), Output = V>,
    TextHead: for<'x> Module<(&'x U, H), Output = O>,
    ImageHead: for<'x> Module<(&'x V, L), Output = P>,
{
    type Output = Modality<O, P>;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, body): (Modality<(T, H), (I, L)>, Env, &'s mut BodyState),
    ) -> Self::Output {
        match input {
            Modality::Text((input, head)) => {
                let hidden = self.text.forward(&mut *device, input);
                let hidden = self.body.forward(&mut *device, (hidden, env, body));
                Modality::Text(self.heads.0.forward(device, (&hidden, head)))
            }
            Modality::Image((input, head)) => {
                let hidden = self.image.forward(&mut *device, input);
                let hidden = self.body.forward(&mut *device, (hidden, env, body));
                Modality::Image(self.heads.1.forward(device, (&hidden, head)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::iter;

    struct Pass;

    impl Module<f64> for Pass {
        type Output = f64;

        fn forward(&self, _: &mut Device, input: f64) -> f64 {
            input
        }
    }

    /// A body whose shared prefix a call that writes (env `&()`) updates and a call that reads
    /// (env `()`) leaves unchanged.
    struct Shared(f64);

    impl Module<(f64, &(), &mut f64)> for Shared {
        type Output = f64;

        fn forward(&self, _: &mut Device, (input, _, cache): (f64, &(), &mut f64)) -> Self::Output {
            *cache += input * self.0;
            *cache
        }
    }

    impl Module<(f64, (), &mut f64)> for Shared {
        type Output = f64;

        fn forward(&self, _: &mut Device, (input, (), cache): (f64, (), &mut f64)) -> Self::Output {
            *cache + input * self.0
        }
    }

    struct Text;

    impl Module<(&f64, ())> for Text {
        type Output = f64;

        fn forward(&self, _: &mut Device, (hidden, _): (&f64, ())) -> f64 {
            *hidden
        }
    }

    struct Image;

    impl Module<(&f64, usize)> for Image {
        type Output = Vec<f64>;

        fn forward(&self, _: &mut Device, (hidden, size): (&f64, usize)) -> Self::Output {
            iter::repeat_n(*hidden, size).collect()
        }
    }

    /// Both modalities reach the body with its one shared slot: text writes the shared prefix and
    /// repeated image readouts read it unchanged.
    #[test]
    fn shares_the_body_slot() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let model = Generative {
            text: Pass,
            image: Pass,
            body: Shared(2.0),
            heads: (Text, Image),
        };
        let mut state = 10.0;
        let text: Modality<_, (f64, usize)> = Modality::Text((3.0, ()));
        assert!(matches!(
            model.forward(device, (text, &(), &mut state)),
            Modality::Text(16.0)
        ));
        for _ in 0..2 {
            let image: Modality<(f64, ()), _> = Modality::Image((3.0, 2));
            assert!(
                matches!(model.forward(device, (image, (), &mut state)), Modality::Image(values) if values == [22.0, 22.0])
            );
        }
        assert_eq!(state, 16.0);
    }
}
