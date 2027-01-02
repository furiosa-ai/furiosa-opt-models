//! The language backbone: embed the input, run the body over the embedded rows, and apply any
//! final normalization.

use crate::Module;
use crate::tensor::{memory::Transfer, prelude::*};

/// Embeds the input, passes the hidden values through the layers, and applies `norm` (`()` when
/// unnormalized).
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Backbone<Embedding, Body, Norm = ()> {
    pub embed_tokens: Embedding,
    pub layers: Body,
    pub norm: Norm,
}

/// A borrowed input embeds, passes the layers, and is normalized by `norm`.
impl<'x, I, H, Y, Z, BodyState, Embedding, Body, Norm, Env> Module<(&'x I, Env, BodyState)>
    for Backbone<Embedding, Body, Norm>
where
    Embedding: Module<&'x I, Output = H>,
    Body: Module<(H, Env, BodyState), Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, env, body): (&'x I, Env, BodyState)) -> Z {
        let hidden = self.embed_tokens.forward(&mut *device, input);
        let hidden = self.layers.forward(&mut *device, (hidden, env, body));
        self.norm.forward(device, &hidden)
    }
}

/// An input pair embeds, passes the layers, and is normalized by `norm`.
impl<K, I, H, Y, Z, BodyState, Embedding, Body, Norm, Env> Module<((K, I), Env, BodyState)>
    for Backbone<Embedding, Body, Norm>
where
    Embedding: Module<(K, I), Output = H>,
    Body: Module<(H, Env, BodyState), Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, env, body): ((K, I), Env, BodyState)) -> Z {
        let hidden = self.embed_tokens.forward(&mut *device, input);
        let hidden = self.layers.forward(&mut *device, (hidden, env, body));
        self.norm.forward(device, &hidden)
    }
}

/// Context-free layers followed by final normalization.
impl<'x, I, H, Y, Z, Embedding, Body, Norm> Module<&'x I> for Backbone<Embedding, Body, Norm>
where
    Embedding: Module<&'x I, Output = H>,
    Body: Module<H, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: &'x I) -> Z {
        let hidden = self.embed_tokens.forward(&mut *device, input);
        let hidden = self.layers.forward(&mut *device, hidden);
        self.norm.forward(device, &hidden)
    }
}

/// Context-bearing layers without mutable state, followed by final normalization.
impl<'x, I, Env, H, Y, Z, Embedding, Body, Norm> Module<(&'x I, Env)>
    for Backbone<Embedding, Body, Norm>
where
    Embedding: Module<&'x I, Output = H>,
    Body: Module<(H, Env), Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, env): (&'x I, Env)) -> Z {
        let hidden = self.embed_tokens.forward(&mut *device, input);
        let hidden = self.layers.forward(&mut *device, (hidden, env));
        self.norm.forward(device, &hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;

    struct Id(usize);
    struct Hidden(i32);
    struct Embedding([i32; 2]);

    struct Scale(i32);
    struct ScaledEmbedding(Embedding, Scale);
    struct Layer(i32);
    struct Norm(i32);

    impl Module<&Id> for Embedding {
        type Output = Hidden;

        fn forward(&self, _: &mut Device, id: &Id) -> Hidden {
            Hidden(self.0[id.0])
        }
    }

    impl Module<&Hidden> for Scale {
        type Output = Hidden;

        fn forward(&self, _: &mut Device, hidden: &Hidden) -> Hidden {
            Hidden(hidden.0 * self.0)
        }
    }

    impl Module<&Id> for ScaledEmbedding {
        type Output = Hidden;

        fn forward(&self, device: &mut Device, id: &Id) -> Hidden {
            let embedded = self.0.forward(&mut *device, id);
            self.1.forward(device, &embedded)
        }
    }

    impl<Env> Module<(Hidden, Env, &mut i32)> for Layer {
        type Output = Hidden;

        fn forward(&self, _: &mut Device, (hidden, _, effects): (Hidden, Env, &mut i32)) -> Hidden {
            *effects += 1;
            Hidden(hidden.0 + self.0)
        }
    }

    impl Module<&Hidden> for Norm {
        type Output = Hidden;

        fn forward(&self, _: &mut Device, hidden: &Hidden) -> Hidden {
            Hidden(hidden.0 * self.0)
        }
    }

    /// An ID's row passes the embedding, every layer of the body and the norm, each layer recording
    /// its effect.
    #[test]
    fn runs_the_embedding_then_the_body() {
        let _lease = DEVICE.blocking_lock();
        let device =
            &mut crate::tests::open(furiosa_opt_std::prelude::Topology { chips: 1, pes: 8 });
        let model = Backbone {
            embed_tokens: ScaledEmbedding(Embedding([7, 13]), Scale(3)),
            layers: [Layer(5), Layer(11)],
            norm: Norm(2),
        };
        let mut state = [0, 0];
        let Hidden(row) = model.forward(device, (&Id(0), (), &mut state));
        assert_eq!(row, (7 * 3 + 5 + 11) * 2);
        assert_eq!(state, [1, 1]);
    }
}
