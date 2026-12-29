//! Transformer layers distinguished by norm placement around attention and feed-forward branches.

pub use tapped::TappedStack;

use super::residual::Residual;
use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend};

mod tapped;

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

/// Wraps a layer whose residual merges read the call's env (such as [`super::residual::Gated`]).
#[derive(Clone, DeviceSend, Transfer)]
pub struct Gated<L>(pub L);

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Add, Ctx: Copy> Module<(X, Ctx)>
    for Gated<PreNorm<Attention, FeedForward, Norm, Add>>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Ctx), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A, Ctx), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F, Ctx), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.0.input_layernorm.forward(&mut *device, &input);
        let branch = self.0.self_attn.forward(&mut *device, (&normalized, ctx));
        let hidden = self
            .0
            .attention_add
            .forward(&mut *device, (&input, &branch, ctx));
        let normalized = self
            .0
            .post_attention_layernorm
            .forward(&mut *device, &hidden);
        let branch = self.0.mlp.forward(&mut *device, &normalized);
        self.0.mlp_add.forward(device, (&hidden, &branch, ctx))
    }
}

impl<'s, X, N1, A, H, N2, F, O, AttentionState, Attention, FeedForward, Norm, Add, Env: Copy>
    Module<(X, Env, &'s mut AttentionState)> for Gated<PreNorm<Attention, FeedForward, Norm, Add>>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Env, &'s mut AttentionState), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A, Env), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F, Env), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let normalized = self.0.input_layernorm.forward(&mut *device, &input);
        let branch = self
            .0
            .self_attn
            .forward(&mut *device, (&normalized, env, attention));
        let hidden = self
            .0
            .attention_add
            .forward(&mut *device, (&input, &branch, env));
        let normalized = self
            .0
            .post_attention_layernorm
            .forward(&mut *device, &hidden);
        let branch = self.0.mlp.forward(&mut *device, &normalized);
        self.0.mlp_add.forward(device, (&hidden, &branch, env))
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

/// Normalizes each residual sum after attention and after feed-forward. Each child reads under the
/// names its family gives it, as an encoder's checkpoint nests a sum's norm in its branch.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> {
    pub attention: Attention,
    pub attention_add: Add,
    pub attention_norm: AttentionNorm,
    pub feedforward: FeedForward,
    pub feedforward_add: Add,
    pub feedforward_norm: FeedForwardNorm,
}

impl<X, A, AS, H, F, FS, O, Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add, Ctx>
    Module<(X, Ctx)> for PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
where
    Attention: for<'x> Module<(&'x X, Ctx), Output = A>,
    AttentionNorm: for<'a> Module<&'a AS, Output = H>,
    FeedForward: for<'h> Module<&'h H, Output = F>,
    FeedForwardNorm: for<'f> Module<&'f FS, Output = O>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = AS>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = FS>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let branch = self.attention.forward(&mut *device, (&input, ctx));
        let summed = self.attention_add.forward(&mut *device, (&input, &branch));
        let hidden = self.attention_norm.forward(&mut *device, &summed);
        let branch = self.feedforward.forward(&mut *device, &hidden);
        let summed = self
            .feedforward_add
            .forward(&mut *device, (&hidden, &branch));
        self.feedforward_norm.forward(device, &summed)
    }
}

impl<
    's,
    X,
    A,
    AS,
    H,
    F,
    FS,
    O,
    AttentionState,
    Attention,
    FeedForward,
    AttentionNorm,
    FeedForwardNorm,
    Add,
    Env,
> Module<(X, Env, &'s mut AttentionState)>
    for PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
where
    Attention: for<'x> Module<(&'x X, Env, &'s mut AttentionState), Output = A>,
    AttentionNorm: for<'a> Module<&'a AS, Output = H>,
    FeedForward: for<'h> Module<&'h H, Output = F>,
    FeedForwardNorm: for<'f> Module<&'f FS, Output = O>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = AS>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = FS>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let branch = self
            .attention
            .forward(&mut *device, (&input, env, attention));
        let summed = self.attention_add.forward(&mut *device, (&input, &branch));
        let hidden = self.attention_norm.forward(&mut *device, &summed);
        let branch = self.feedforward.forward(&mut *device, &hidden);
        let summed = self
            .feedforward_add
            .forward(&mut *device, (&hidden, &branch));
        self.feedforward_norm.forward(device, &summed)
    }
}

/// Applies pre-norm residual steps for self-attention, encoder cross-attention and feed-forward.
#[derive(DeviceSend)]
pub struct CrossLayer<Attention, Cross, FeedForward, Norm, Add> {
    pub attention: Attention,
    pub cross: Cross,
    pub feedforward: FeedForward,
    /// Input norms for self-attention, cross-attention and feed-forward, in that order.
    pub norms: [Norm; 3],
    pub add: Add,
}

/// The env holds the self-attention's env, then the cross-attention's; each attention branch has
/// its own state slot.
impl<
    's,
    X,
    AttentionEnv,
    CrossEnv,
    AttentionState,
    CrossState,
    Attention,
    Cross,
    FeedForward,
    Norm,
    Add,
>
    Module<(
        X,
        (AttentionEnv, CrossEnv),
        &'s mut (AttentionState, CrossState),
    )> for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x> Module<(&'x X, AttentionEnv, &'s mut AttentionState), Output = X>,
    Cross: for<'x> Module<(&'x X, CrossEnv, &'s mut CrossState), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Norm: for<'x> Module<&'x X, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (attention, cross), (first, second)): (
            X,
            (AttentionEnv, CrossEnv),
            &'s mut (AttentionState, CrossState),
        ),
    ) -> X {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add)
            .forward(&mut *device, (hidden, attention, first));
        let hidden = Residual(&self.norms[1], &self.cross, &self.add)
            .forward(&mut *device, (hidden, cross, second));
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(device, &hidden)
    }
}

/// Self-attention and cross-attention write and read one shared storage, in that order.
impl<'s, X, AttentionEnv, CrossEnv, S, Attention, Cross, FeedForward, Norm, Add>
    Module<(X, (AttentionEnv, CrossEnv), (&'s mut S,))>
    for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x, 't> Module<(&'x X, AttentionEnv, &'t mut S), Output = X>,
    Cross: for<'x, 't> Module<(&'x X, CrossEnv, &'t mut S), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Norm: for<'x> Module<&'x X, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (attention, cross), (storage,)): (X, (AttentionEnv, CrossEnv), (&'s mut S,)),
    ) -> X {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add)
            .forward(&mut *device, (hidden, attention, &mut *storage));
        let hidden = Residual(&self.norms[1], &self.cross, &self.add)
            .forward(&mut *device, (hidden, cross, &mut *storage));
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(device, &hidden)
    }
}
