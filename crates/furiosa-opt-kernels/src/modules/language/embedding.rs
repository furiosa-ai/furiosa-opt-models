//! Input embeddings that add segment, position, condition or n-gram features to token embeddings.

use crate::Module;
use crate::load::Load;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Sums token, segment and position embeddings in a shared hidden space, then normalizes.
#[derive(DeviceSend)]
pub struct Embeddings<Token, Position, Segment, Add, Norm> {
    pub token: Token,
    pub position: Position,
    pub segment: Segment,
    pub add: Add,
    pub norm: Norm,
}

impl<I, J, K, X, O, Token, Position, Segment, Add, Norm> Module<(I, J, K)>
    for Embeddings<Token, Position, Segment, Add, Norm>
where
    Token: Module<I, Output = X>,
    Position: Module<J, Output = X>,
    Segment: Module<K, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
    Norm: for<'x> Module<&'x X, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (tokens, positions, segments): (I, J, K)) -> O {
        let tokens = self.token.forward(&mut *device, tokens);
        let positions = self.position.forward(&mut *device, positions);
        let segments = self.segment.forward(&mut *device, segments);
        let hidden = self.add.forward(&mut *device, (&tokens, &segments));
        let hidden = self.add.forward(&mut *device, (&hidden, &positions));
        self.norm.forward(device, &hidden)
    }
}

/// Adds a separately embedded condition to the input embedding; its children read under their own
/// names, as a combinator's do.
#[derive(DeviceSend, Load)]
pub struct ConditionedEmbedding<Embedding, Condition, Add> {
    #[load(rename = "")]
    pub embedding: Embedding,
    #[load(rename = "")]
    pub condition: Condition,
    #[load(rename = "")]
    pub add: Add,
}

impl<I, J, X, Y, O, Embedding, Condition, Add> Module<&(I, J)>
    for ConditionedEmbedding<Embedding, Condition, Add>
where
    Embedding: for<'x> Module<&'x I, Output = X>,
    Condition: for<'x> Module<&'x J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, condition): &(I, J)) -> O {
        let hidden = self.embedding.forward(&mut *device, input);
        let condition = self.condition.forward(&mut *device, condition);
        self.add.forward(device, (&hidden, &condition))
    }
}

impl<I, J, X, Y, O, Embedding, Condition, Add> Module<(I, J)>
    for ConditionedEmbedding<Embedding, Condition, Add>
where
    Embedding: Module<I, Output = X>,
    Condition: Module<J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, context): (I, J)) -> Self::Output {
        let hidden = self.embedding.forward(&mut *device, input);
        let condition = self.condition.forward(&mut *device, context);
        self.add.forward(device, (&hidden, &condition))
    }
}

/// Adds history-dependent n-gram features to the current token embeddings.
#[derive(DeviceSend)]
pub struct NgramEmbedding<Embedding, Ngram, Add> {
    pub embedding: Embedding,
    pub ngram: Ngram,
    pub add: Add,
}

impl<'s, 'x, T, X, Y, O, NgramState, Embedding, Ngram, Add, Env>
    Module<(&'x T, Env, &'s mut NgramState)> for NgramEmbedding<Embedding, Ngram, Add>
where
    Embedding: Module<&'x T, Output = X>,
    Ngram: Module<(&'x T, Env, &'s mut NgramState), Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (tokens, env, ngram): (&'x T, Env, &'s mut NgramState),
    ) -> Self::Output {
        let hidden = self.embedding.forward(&mut *device, tokens);
        let ngram = self.ngram.forward(&mut *device, (tokens, env, ngram));
        self.add.forward(device, (&hidden, &ngram))
    }
}
