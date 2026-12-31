//! Layers of one attention and one feed-forward, by where their norms are.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Adds each branch to the residual after normalizing that branch's input.
#[derive(Clone, DeviceSend, Transfer)]
pub struct PreNorm<Attention, FeedForward, Norm, Add> {
    pub input_layernorm: Norm,
    pub self_attn: Attention,
    #[transfer(flatten)]
    pub attention_add: Add,
    pub post_attention_layernorm: Norm,
    pub mlp: FeedForward,
    #[transfer(flatten)]
    pub mlp_add: Add,
}

impl<Attention, FeedForward, Norm, Add> PreNorm<Attention, FeedForward, Norm, Add> {
    /// `norms` and `sums` hold the attention's, then the feed-forward's.
    pub fn new(
        attention: Attention,
        feedforward: FeedForward,
        norms: [Norm; 2],
        sums: [Add; 2],
    ) -> Self {
        let ([input_layernorm, post_attention_layernorm], [attention_add, mlp_add]) = (norms, sums);
        Self {
            input_layernorm,
            self_attn: attention,
            attention_add,
            post_attention_layernorm,
            mlp: feedforward,
            mlp_add,
        }
    }
}

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Add> Module<&X>
    for PreNorm<Attention, FeedForward, Norm, Add>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<&'y N1, Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let normalized = self.input_layernorm.forward(&mut *device, input);
        let branch = self.self_attn.forward(&mut *device, &normalized);
        let hidden = self.attention_add.forward(&mut *device, (input, &branch));
        let normalized = self.post_attention_layernorm.forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        self.mlp_add.forward(device, (&hidden, &branch))
    }
}

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Add, Ctx> Module<(X, Ctx)>
    for PreNorm<Attention, FeedForward, Norm, Add>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Ctx), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.input_layernorm.forward(&mut *device, &input);
        let branch = self.self_attn.forward(&mut *device, (&normalized, ctx));
        let hidden = self.attention_add.forward(&mut *device, (&input, &branch));
        let normalized = self.post_attention_layernorm.forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        self.mlp_add.forward(device, (&hidden, &branch))
    }
}

impl<'s, X, N1, A, H, N2, F, O, AttentionState, Attention, FeedForward, Norm, Add, Env>
    Module<(X, Env, &'s mut AttentionState)> for PreNorm<Attention, FeedForward, Norm, Add>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Env, &'s mut AttentionState), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let normalized = self.input_layernorm.forward(&mut *device, &input);
        let branch = self
            .self_attn
            .forward(&mut *device, (&normalized, env, attention));
        let hidden = self.attention_add.forward(&mut *device, (&input, &branch));
        let normalized = self.post_attention_layernorm.forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        self.mlp_add.forward(device, (&hidden, &branch))
    }
}

/// Normalizes before and after each branch, then adds the branch output to the residual.
#[derive(Clone, DeviceSend, Transfer)]
pub struct SandwichNorm<Attention, FeedForward, Norm, Add> {
    pub input_layernorm: Norm,
    pub self_attn: Attention,
    pub post_attention_layernorm: Norm,
    #[transfer(flatten)]
    pub attention_add: Add,
    pub pre_feedforward_layernorm: Norm,
    pub mlp: FeedForward,
    pub post_feedforward_layernorm: Norm,
    #[transfer(flatten)]
    pub mlp_add: Add,
}

impl<Attention, FeedForward, Norm, Add> SandwichNorm<Attention, FeedForward, Norm, Add> {
    /// `norms` holds each branch's norms before and after it, and `sums` its sum; the attention's
    /// come first.
    pub fn new(
        attention: Attention,
        feedforward: FeedForward,
        norms: [[Norm; 2]; 2],
        sums: [Add; 2],
    ) -> Self {
        let (
            [
                [input_layernorm, post_attention_layernorm],
                [pre_feedforward_layernorm, post_feedforward_layernorm],
            ],
            [attention_add, mlp_add],
        ) = (norms, sums);
        Self {
            input_layernorm,
            self_attn: attention,
            post_attention_layernorm,
            attention_add,
            pre_feedforward_layernorm,
            mlp: feedforward,
            post_feedforward_layernorm,
            mlp_add,
        }
    }
}

impl<X, N1, A, AN, H, N2, F, FN, O, Attention, FeedForward, Norm, Add, Ctx> Module<(X, Ctx)>
    for SandwichNorm<Attention, FeedForward, Norm, Add>
where
    Attention: for<'y> Module<(&'y N1, Ctx), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Norm: for<'x> Module<&'x X, Output = N1>
        + for<'a> Module<&'a A, Output = AN>
        + for<'h> Module<&'h H, Output = N2>
        + for<'f> Module<&'f F, Output = FN>,
    Add: for<'x, 'a> Module<(&'x X, &'a AN), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f FN), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.input_layernorm.forward(&mut *device, &input);
        let branch = self.self_attn.forward(&mut *device, (&normalized, ctx));
        let normalized = self.post_attention_layernorm.forward(&mut *device, &branch);
        let hidden = self
            .attention_add
            .forward(&mut *device, (&input, &normalized));
        let normalized = self
            .pre_feedforward_layernorm
            .forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        let normalized = self
            .post_feedforward_layernorm
            .forward(&mut *device, &branch);
        self.mlp_add.forward(device, (&hidden, &normalized))
    }
}

impl<'s, X, N1, A, AN, H, N2, F, FN, O, AttentionState, Attention, FeedForward, Norm, Add, Env>
    Module<(X, Env, &'s mut AttentionState)> for SandwichNorm<Attention, FeedForward, Norm, Add>
where
    Attention: for<'y> Module<(&'y N1, Env, &'s mut AttentionState), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Norm: for<'x> Module<&'x X, Output = N1>
        + for<'a> Module<&'a A, Output = AN>
        + for<'h> Module<&'h H, Output = N2>
        + for<'f> Module<&'f F, Output = FN>,
    Add: for<'x, 'a> Module<(&'x X, &'a AN), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f FN), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let normalized = self.input_layernorm.forward(&mut *device, &input);
        let branch = self
            .self_attn
            .forward(&mut *device, (&normalized, env, attention));
        let normalized = self.post_attention_layernorm.forward(&mut *device, &branch);
        let hidden = self
            .attention_add
            .forward(&mut *device, (&input, &normalized));
        let normalized = self
            .pre_feedforward_layernorm
            .forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        let normalized = self
            .post_feedforward_layernorm
            .forward(&mut *device, &branch);
        self.mlp_add.forward(device, (&hidden, &normalized))
    }
}
