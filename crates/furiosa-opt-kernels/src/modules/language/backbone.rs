//! The language backbone: embed the input, then run the body over the embedded rows.

use crate::Module;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

/// Embeds the input, then passes the hidden values to the body; the body is its checkpoint's
/// `layers`, and the embedding names itself.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Embedding, Body))]
pub struct Backbone<Embedding, Body> {
    #[load(rename = "")]
    pub embedding: Embedding,
    #[load(rename = "layers")]
    pub body: Body,
}

/// Supplied hidden rows are the complete embedding subtree's output, including its scale.
#[derive(DeviceSend)]
pub(crate) struct Embedded<X> {
    pub(crate) hidden: X,
}

/// A borrowed input embeds by reference before entering the body.
impl<'x, I, X, Y, BodyState, Embedding, Body, Env> Module<(&'x I, Env, BodyState)>
    for Backbone<Embedding, Body>
where
    Embedding: Module<&'x I, Output = X>,
    Body: Module<(X, Env, BodyState), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, (input, env, body): (&'x I, Env, BodyState)) -> Y {
        let hidden = self.embedding.forward(&mut *device, input);
        self.body.forward(device, (hidden, env, body))
    }
}

/// An input pair, such as tokens with their live rows or images, embeds as one input.
impl<K, I, X, Y, BodyState, Embedding, Body, Env> Module<((K, I), Env, BodyState)>
    for Backbone<Embedding, Body>
where
    Embedding: Module<(K, I), Output = X>,
    Body: Module<(X, Env, BodyState), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, (input, env, body): ((K, I), Env, BodyState)) -> Y {
        let hidden = self.embedding.forward(&mut *device, input);
        self.body.forward(device, (hidden, env, body))
    }
}

/// Supplied rows skip the embedding.
impl<X, Y, BodyState, Embedding, Body, Env> Module<(Embedded<X>, Env, BodyState)>
    for Backbone<Embedding, Body>
where
    Body: Module<(X, Env, BodyState), Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        (Embedded { hidden }, env, body): (Embedded<X>, Env, BodyState),
    ) -> Y {
        self.body.forward(device, (hidden, env, body))
    }
}

impl<'s, 'x, I, X, Y, EmbeddingState, BodyState, Embedding, Body, Env: Copy>
    Module<(&'x I, Env, &'s mut EmbeddingState, &'s mut BodyState)> for Backbone<Embedding, Body>
where
    Embedding: Module<(&'x I, Env, &'s mut EmbeddingState), Output = X>,
    Body: Module<(X, Env, &'s mut BodyState), Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, embedding, body): (&'x I, Env, &'s mut EmbeddingState, &'s mut BodyState),
    ) -> Y {
        let hidden = self
            .embedding
            .forward(&mut *device, (input, env, embedding));
        self.body.forward(device, (hidden, env, body))
    }
}

impl<'s, K, I, X, Y, EmbeddingState, BodyState, Embedding, Body, Env: Copy>
    Module<((K, I), Env, &'s mut EmbeddingState, &'s mut BodyState)> for Backbone<Embedding, Body>
where
    Embedding: Module<((K, I), Env, &'s mut EmbeddingState), Output = X>,
    Body: Module<(X, Env, &'s mut BodyState), Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, embedding, body): ((K, I), Env, &'s mut EmbeddingState, &'s mut BodyState),
    ) -> Y {
        let hidden = self
            .embedding
            .forward(&mut *device, (input, env, embedding));
        self.body.forward(device, (hidden, env, body))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use crate::{Layers, Rolled, modules::language::Normalized};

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

    /// An ID and the post-scale row its embedding makes enter one normalized catalog and leave it
    /// as the same row, each pass through the body's layers recording its effect.
    #[test]
    fn accepts_ids_and_embedded_rows() {
        let _lease = DEVICE.blocking_lock();
        let device =
            &mut crate::tests::open(furiosa_opt_std::prelude::Topology { chips: 1, pes: 8 });
        let model = Normalized::new(
            Backbone {
                embedding: ScaledEmbedding(Embedding([7, 13]), Scale(3)),
                body: Layers {
                    layers: [Layer(5), Layer(11)],
                    kind: Rolled,
                },
            },
            Norm(2),
        );
        let mut state = [0, 0];
        let Hidden(ids) = model.forward(&mut *device, (&Id(0), (), &mut state));
        let Hidden(embedded) =
            model.forward(device, (Embedded { hidden: Hidden(21) }, (), &mut state));
        assert_eq!(
            (ids, embedded),
            ((7 * 3 + 5 + 11) * 2, (7 * 3 + 5 + 11) * 2)
        );
        assert_eq!(state, [2, 2]);
    }
}
