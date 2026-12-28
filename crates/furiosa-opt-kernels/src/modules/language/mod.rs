//! Language model structure: embeddings, context-bearing bodies, final normalization and heads.

pub use backbone::Backbone;
pub use embedding::{ConditionedEmbedding, Embeddings, NgramEmbedding};
pub use head::{
    Classifier, FeatureHead, Greedy, MaskedHead, Pooler, Readout, RetrievalHead, RowWise,
    SelectRow, Selected, SequenceHead, SparseHead,
};

use crate::Module;
use crate::modules::generic::{Collection, Layers};
use crate::tensor::{parallel::Chip, scalar::Value};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

mod backbone;
mod embedding;
mod head;

/// Device operands of one packed prefix of at most `R` rows on the chips `Chips`: its tokens, its
/// live row count, and the cache operands that hold its logical history.
#[derive(DeviceSend)]
pub struct Input<R, Tokens, Cache, Chips: M = Chip> {
    pub(crate) tokens: Tokens,
    pub(crate) count: Value<Chips>,
    pub(crate) cache: Cache,
    pub(crate) rows: PhantomData<R>,
}

impl<R, Tokens, Cache, Chips: M> Input<R, Tokens, Cache, Chips> {
    pub const fn new(tokens: Tokens, count: Value<Chips>, cache: Cache) -> Self {
        Self {
            tokens,
            count,
            cache,
            rows: PhantomData,
        }
    }
}

/// What a call's leaves read: the context its preparation computed and its tokens.
pub struct Call<'c, C, T> {
    pub(crate) context: &'c C,
    pub(crate) tokens: &'c T,
}

impl<C, T> Clone for Call<'_, C, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C, T> Copy for Call<'_, C, T> {}

/// The iterations of a loop: one body for every iteration, each followed by its own norm.
#[derive(DeviceSend)]
pub struct Loop<Body, Norms> {
    pub body: Body,
    pub norms: Norms,
}

/// An iteration runs the body, then the iteration's norm.
impl<Args, X, Body, Norm, const N: usize> Collection<Args> for Loop<Body, [Norm; N]>
where
    Body: Module<Args, Output = X>,
    Norm: for<'x> Module<&'x X, Output = X>,
{
    type Output = X;

    const COUNT: usize = N;

    fn apply(&self, device: &mut Device, args: Args, index: usize) -> X {
        let hidden = self.body.forward(&mut *device, args);
        self.norms[index].forward(device, &hidden)
    }
}

/// Normalizes the body's final hidden values before any readout; the norm is its checkpoint's
/// `norm`.
#[derive(Clone, DeviceSend)]
pub struct Normalized<Body, Norm> {
    pub body: Body,
    pub norm: Norm,
}

impl<Body, Norm> Normalized<Body, Norm> {
    pub const fn new(body: Body, norm: Norm) -> Self {
        Self { body, norm }
    }
}

impl<Args, Y, Z, Body, Norm> Module<Args> for Normalized<Body, Norm>
where
    Body: Module<Args, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let hidden = self.body.forward(&mut *device, args);
        self.norm.forward(device, &hidden)
    }
}

/// Embedding and context-bearing body followed by final normalization and a language head.
pub type CausalLm<Embedding, Body, Norm, Head> =
    Readout<Normalized<Backbone<Embedding, Body>, Norm>, Head>;

/// Embeds the input, runs the body and returns its features with the head's output.
pub type Features<Embedding, Body, Head> = FeatureHead<Backbone<Embedding, Body>, Head>;

/// A causal language readout over a collection with one context per layer.
pub type Decoder<Embedding, Collection, Norm, Head> =
    CausalLm<Embedding, Layers<Collection>, Norm, Head>;

/// The attention and recurrent layers of a hybrid decoder, each kind in checkpoint order; the
/// model's `forward` runs them in the order its checkpoint interleaves them.
#[derive(DeviceSend)]
pub struct HybridLayers<Attention, Recurrent> {
    pub attention: Attention,
    pub recurrent: Recurrent,
}

/// A causal language readout over attention and recurrent layers.
pub type Hybrid<Embedding, Attention, Recurrent, Norm, Head> =
    CausalLm<Embedding, HybridLayers<Attention, Recurrent>, Norm, Head>;

/// Embeds and runs layers before applying a head to their final hidden output.
pub type Encoder<Embedding, Collection, Head> =
    Readout<Backbone<Embedding, Layers<Collection>>, Head>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::generic::Rolled;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    struct Step;

    impl<Env> Module<(i32, Env, &mut i32)> for Step {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, _, state): (i32, Env, &mut i32)) -> i32 {
            *state += 1;
            hidden + *state
        }
    }

    struct Scale(i32);

    impl Module<&i32> for Scale {
        type Output = i32;

        fn forward(&self, _: &mut Device, hidden: &i32) -> i32 {
            hidden * self.0
        }
    }

    /// Each iteration runs the shared body with its own state slot, then that iteration's norm.
    #[test]
    fn normalizes_each_iteration() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let iterations = Layers {
            layers: Loop {
                body: Step,
                norms: [Scale(2), Scale(3)],
            },
            kind: Rolled,
        };
        let mut state = [10, 20];
        assert_eq!(iterations.forward(device, (1, (), &mut state)), 135);
        assert_eq!(state, [11, 21]);
    }
}
