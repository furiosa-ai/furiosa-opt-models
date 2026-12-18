//! Language model structure: embeddings, context-bearing bodies, final normalization and heads.

pub use backbone::Backbone;
pub use embedding::{ConditionedEmbedding, Embeddings, NgramEmbedding};
pub(crate) use head::Cap;
pub use head::{
    CappedGreedy, Classifier, FeatureHead, Greedy, MaskedHead, Pooler, Readout, RetrievalHead,
    RowWise, SelectRow, Selected, SequenceHead, SparseHead,
};

use crate::load::Named;
use crate::tensor::{live::Live, parallel::Chip, scalar::Value};
use crate::{Branch, Collection, Interleave, Layers, Module, Then};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

mod backbone;
mod embedding;
mod head;

/// Maximum nonempty, disjoint embedding spans in one 64-row decoder call.
pub const MAX_EMBEDDING_OVERRIDES: usize = 64;

/// Whole BF16 hidden-width rows to use instead of token embeddings at an appended request offset.
pub struct EmbeddingOverride {
    offset: usize,
    width: usize,
    rows: HbmBuffer,
    /// Present when `rows` aliases a range of a request-wide packed upload.
    backing: Option<HbmBuffer>,
    source_start: usize,
}

impl EmbeddingOverride {
    /// Replaces rows starting at `offset`; `width` preserves the source tensor's feature width
    /// while its buffer stores only opaque bytes.
    pub const fn new(offset: usize, width: usize, rows: HbmBuffer) -> Self {
        Self {
            offset,
            width,
            rows,
            backing: None,
            source_start: 0,
        }
    }

    /// Replaces rows with a contiguous view into a shared upload, retaining its parent and row
    /// offset so a batched decoder call can bind the payload once.
    pub fn from_packed(
        offset: usize,
        width: usize,
        backing: HbmBuffer,
        source_start: usize,
        rows: HbmBuffer,
    ) -> std::io::Result<Self> {
        let invalid = |message| std::io::Error::new(std::io::ErrorKind::InvalidInput, message);
        let row_bytes = width
            .checked_mul(std::mem::size_of::<bf16>())
            .ok_or_else(|| invalid("embedding override row size overflows"))?;
        if row_bytes == 0 || !rows.size().is_multiple_of(row_bytes) {
            return Err(invalid("embedding override rows are not whole BF16 rows"));
        }
        let start = source_start
            .checked_mul(row_bytes)
            .ok_or_else(|| invalid("embedding override source offset overflows"))?;
        let stop = start
            .checked_add(rows.size())
            .filter(|&stop| stop <= backing.size())
            .ok_or_else(|| invalid("embedding override source rows exceed packed storage"))?;
        let expected = backing.alias(start..stop).map_err(std::io::Error::other)?;
        if expected.addr() != rows.addr() {
            return Err(invalid(
                "embedding override rows are not a view of packed storage",
            ));
        }
        Ok(Self {
            offset,
            width,
            rows,
            backing: Some(backing),
            source_start,
        })
    }

    /// The first appended row this buffer replaces.
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The source tensor's feature width, retained for decoder-width validation.
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The contiguous BF16 hidden-width rows to use at the offset.
    pub const fn rows(&self) -> &HbmBuffer {
        &self.rows
    }

    /// The packed source buffer, or the rows buffer for a standalone replacement.
    pub fn backing(&self) -> &HbmBuffer {
        self.backing.as_ref().unwrap_or(&self.rows)
    }

    /// First source row within `backing`; standalone replacements start at zero.
    pub const fn source_start(&self) -> usize {
        self.source_start
    }

    /// This replacement at another call-row offset, retaining its packed source interval.
    pub fn with_offset(&self, offset: usize) -> Self {
        let mut cloned = self.clone();
        cloned.offset = offset;
        cloned
    }
}

impl Clone for EmbeddingOverride {
    fn clone(&self) -> Self {
        Self {
            offset: self.offset,
            width: self.width,
            rows: self
                .rows
                .alias(..)
                .unwrap_or_else(|_| unreachable!("a buffer aliases itself")),
            backing: self.backing.as_ref().map(|backing| {
                backing
                    .alias(..)
                    .unwrap_or_else(|_| unreachable!("a buffer aliases itself"))
            }),
            source_start: self.source_start,
        }
    }
}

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

/// What every node of a call reads: the context its preparation computed, its tokens and its live
/// rows.
#[derive(DeviceSend)]
pub struct Call<'c, C, T, R> {
    pub(crate) context: &'c C,
    pub(crate) tokens: &'c T,
    pub(crate) live: Live<(), R>,
}

impl<'c, C, T, R> Call<'c, C, T, R> {
    /// A call's shared context, tokens and live row envelope.
    pub const fn new(context: &'c C, tokens: &'c T, live: Live<(), R>) -> Self {
        Self {
            context,
            tokens,
            live,
        }
    }
}

impl<C, T, R> Clone for Call<'_, C, T, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C, T, R> Copy for Call<'_, C, T, R> {}

impl<C, T, R> From<Call<'_, C, T, R>> for Live<(), R> {
    fn from(call: Call<'_, C, T, R>) -> Self {
        call.live
    }
}

impl<'c, C, T, R> From<Call<'c, C, T, R>> for (&'c T, Live<(), R>) {
    fn from(call: Call<'c, C, T, R>) -> Self {
        (call.tokens, call.live)
    }
}

/// The iterations of a loop: one body for every iteration, each followed by its own norm.
#[derive(DeviceSend)]
pub struct Loop<Body, Norms> {
    pub body: Body,
    pub norms: Norms,
}

/// An iteration runs the body with its state slot, then the iteration's norm.
impl<X, S, Body, Norm, const N: usize, Env: Copy> Collection<X, Env, S> for Loop<Body, [Norm; N]>
where
    Body: Module<X, Env, S, Output = X>,
    Norm: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = X>,
{
    type Output = X;

    const COUNT: usize = N;

    fn apply(&self, device: &mut Device, env: Env, state: S, hidden: X, index: usize) -> X {
        let hidden = self.body.forward(&mut *device, env, state, hidden);
        self.norms[index].forward(device, env, &mut (), &hidden)
    }
}

/// Normalizes the body's final hidden values before any readout; the norm is its checkpoint's
/// `norm`.
pub type Normalized<Body, Norm> = Then<Body, Named<"norm", Norm>>;

impl<Body, Norm> Normalized<Body, Norm> {
    pub const fn new(body: Body, norm: Norm) -> Self {
        Then(body, Named(norm))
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

/// A causal language readout over attention and recurrent layers in a fixed shared order.
pub type Hybrid<Embedding, Attention, Recurrent, Norm, Head, const ORDER: &'static [Branch]> =
    CausalLm<Embedding, Interleave<(Attention, Recurrent), ORDER>, Norm, Head>;

/// Embeds and runs layers before applying a head to their final hidden output.
pub type Encoder<Embedding, Collection, Head> =
    Readout<Backbone<Embedding, Layers<Collection>>, Head>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unrolled;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    struct Step;

    impl<Env> Module<i32, Env, &mut i32> for Step {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Env, state: &mut i32, hidden: i32) -> i32 {
            *state += 1;
            hidden + *state
        }
    }

    struct Scale(i32);

    impl<Env> Module<&i32, Env, &mut ()> for Scale {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Env, _: &mut (), hidden: &i32) -> i32 {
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
            kind: Unrolled,
        };
        let mut state = [10, 20];
        assert_eq!(iterations.forward(device, (), &mut state, 1), 135);
        assert_eq!(state, [11, 21]);
    }
}
