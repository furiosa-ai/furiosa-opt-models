//! Transformer layers distinguished by norm placement around attention and feed-forward branches.

pub use encoder::Encoder;

use super::residual::Residual;
use crate::Module;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

mod encoder;

/// Adds each branch to the residual after normalizing that branch's input.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, Norm, Add))]
pub struct PreNorm<Attention, FeedForward, Norm, Add> {
    pub input_layernorm: Norm,
    pub self_attn: Attention,
    #[load(rename = "")]
    pub attention_add: Add,
    pub post_attention_layernorm: Norm,
    pub mlp: FeedForward,
    #[load(rename = "")]
    pub mlp_add: Add,
}

/// A composition, not an op.
impl<X, Attention, FeedForward, Norm, Add> !crate::Op<X>
    for PreNorm<Attention, FeedForward, Norm, Add>
{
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

impl<
    's,
    X,
    N1,
    A,
    H,
    N2,
    F,
    O,
    AttentionState,
    FeedForwardState,
    Attention,
    FeedForward,
    Norm,
    Add,
    Env: Copy,
> Module<X, Env, &'s mut (AttentionState, FeedForwardState)>
    for PreNorm<Attention, FeedForward, Norm, Add>
where
    Norm: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = N1>
        + for<'d, 'h> Module<&'h H, Env, &'d mut (), Output = N2>,
    Attention: for<'y> Module<&'y N1, Env, &'s mut AttentionState, Output = A>,
    FeedForward: for<'y> Module<&'y N2, Env, &'s mut FeedForwardState, Output = F>,
    Add: for<'d, 'x, 'a> Module<(&'x X, &'a A), Env, &'d mut (), Output = H>
        + for<'d, 'h, 'f> Module<(&'h H, &'f F), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (attention, feedforward): &'s mut (AttentionState, FeedForwardState),
        input: X,
    ) -> O {
        let normalized = self
            .input_layernorm
            .forward(&mut *device, env, &mut (), &input);
        let branch = self
            .self_attn
            .forward(&mut *device, env, attention, &normalized);
        let hidden = self
            .attention_add
            .forward(&mut *device, env, &mut (), (&input, &branch));
        let normalized = self
            .post_attention_layernorm
            .forward(&mut *device, env, &mut (), &hidden);
        let branch = self
            .mlp
            .forward(&mut *device, env, feedforward, &normalized);
        self.mlp_add
            .forward(device, env, &mut (), (&hidden, &branch))
    }
}

/// Mask-conditioned pre-norm residuals whose attention does not read the mask.
pub type RoutedNorm<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add> =
    Routed<AttentionNorm, Unmasked<Attention>, FeedForwardNorm, FeedForward, Add>;

/// Runs attention without the routing mask the layer reads.
#[derive(DeviceSend)]
pub struct Unmasked<Attention>(pub Attention);

/// A composition, not an op.
impl<X, Attention> !crate::Op<&X> for Unmasked<Attention> {}

impl<'e, X, M, E, S, O, Attention> Module<&X, (&'e M, E), S> for Unmasked<Attention>
where
    Attention: for<'x> Module<&'x X, E, S, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (_, env): (&'e M, E), state: S, hidden: &X) -> O {
        self.0.forward(device, env, state, hidden)
    }
}

/// Pre-norm residuals routed by the mask beside the attention's env; each norm leads its branch, as
/// a routed norm is a composite, and each child reads under the names its family gives it.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add))]
pub struct Routed<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add> {
    #[load(rename = "")]
    pub attention_norm: AttentionNorm,
    #[load(rename = "")]
    pub attention: Attention,
    #[load(rename = "")]
    pub attention_add: Add,
    #[load(rename = "")]
    pub feedforward_norm: FeedForwardNorm,
    #[load(rename = "")]
    pub feedforward: FeedForward,
    #[load(rename = "")]
    pub feedforward_add: Add,
}

impl<
    's,
    X,
    N1,
    A,
    H,
    N2,
    F,
    O,
    AttentionNormState,
    AttentionState,
    FeedForwardNormState,
    FeedForwardState,
    AttentionNorm,
    Attention,
    FeedForwardNorm,
    FeedForward,
    Add,
    Env: Copy,
>
    Module<
        X,
        Env,
        &'s mut (
            (AttentionNormState, AttentionState),
            (FeedForwardNormState, FeedForwardState),
        ),
    > for Routed<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add>
where
    AttentionNorm: for<'x> Module<&'x X, Env, &'s mut AttentionNormState, Output = N1>,
    Attention: for<'y> Module<&'y N1, Env, &'s mut AttentionState, Output = A>,
    FeedForwardNorm: for<'h> Module<&'h H, Env, &'s mut FeedForwardNormState, Output = N2>,
    FeedForward: for<'y> Module<&'y N2, Env, &'s mut FeedForwardState, Output = F>,
    Add: for<'d, 'x, 'a> Module<(&'x X, &'a A), Env, &'d mut (), Output = H>
        + for<'d, 'h, 'f> Module<(&'h H, &'f F), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((attention_norm, attention), (feedforward_norm, feedforward)): &'s mut (
            (AttentionNormState, AttentionState),
            (FeedForwardNormState, FeedForwardState),
        ),
        input: X,
    ) -> O {
        let normalized = self
            .attention_norm
            .forward(&mut *device, env, attention_norm, &input);
        let branch = self
            .attention
            .forward(&mut *device, env, attention, &normalized);
        let hidden = self
            .attention_add
            .forward(&mut *device, env, &mut (), (&input, &branch));
        let normalized =
            self.feedforward_norm
                .forward(&mut *device, env, feedforward_norm, &hidden);
        let branch = self
            .feedforward
            .forward(&mut *device, env, feedforward, &normalized);
        self.feedforward_add
            .forward(device, env, &mut (), (&hidden, &branch))
    }
}

/// Splits the rows by the routing mask the env holds, runs one child on each part and merges the
/// parts back in row order; a side whose rows are absent runs on an empty part.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Split, Left, Right, Merge))]
pub struct Partition<Split, Left, Right, Merge> {
    #[load(rename = "")]
    pub split: Split,
    #[load(rename = "")]
    pub left: Left,
    #[load(rename = "")]
    pub right: Right,
    #[load(rename = "")]
    pub merge: Merge,
}

impl<
    's,
    I,
    X,
    Y,
    L,
    R,
    O,
    SplitState,
    LeftState,
    RightState,
    MergeState,
    Split,
    Left,
    Right,
    Merge,
    Env: Copy,
> Module<I, Env, &'s mut (SplitState, ((LeftState, RightState), MergeState))>
    for Partition<Split, Left, Right, Merge>
where
    Split: Module<I, Env, &'s mut SplitState, Output = (X, Y)>,
    Left: Module<X, Env, &'s mut LeftState, Output = L>,
    Right: Module<Y, Env, &'s mut RightState, Output = R>,
    Merge: for<'y> Module<(&'y L, &'y R), Env, &'s mut MergeState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (split, ((left, right), merge)): &'s mut (
            SplitState,
            ((LeftState, RightState), MergeState),
        ),
        input: I,
    ) -> O {
        let (left_input, right_input) = self.split.forward(&mut *device, env, split, input);
        let left_output = self.left.forward(&mut *device, env, left, left_input);
        let right_output = self.right.forward(&mut *device, env, right, right_input);
        self.merge
            .forward(device, env, merge, (&left_output, &right_output))
    }
}

/// Normalizes each branch's output before adding it to the residual.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, Norm, Add))]
pub struct BranchNorm<Attention, FeedForward, Norm, Add> {
    pub self_attn: Attention,
    pub post_attention_layernorm: Norm,
    #[load(rename = "")]
    pub attention_add: Add,
    pub mlp: FeedForward,
    pub post_feedforward_layernorm: Norm,
    #[load(rename = "")]
    pub mlp_add: Add,
}

impl<Attention, FeedForward, Norm, Add> BranchNorm<Attention, FeedForward, Norm, Add> {
    /// `norms` and `sums` hold the attention's, then the feed-forward's.
    pub fn new(
        attention: Attention,
        feedforward: FeedForward,
        norms: [Norm; 2],
        sums: [Add; 2],
    ) -> Self {
        let ([post_attention_layernorm, post_feedforward_layernorm], [attention_add, mlp_add]) =
            (norms, sums);
        Self {
            self_attn: attention,
            post_attention_layernorm,
            attention_add,
            mlp: feedforward,
            post_feedforward_layernorm,
            mlp_add,
        }
    }
}

impl<
    's,
    X,
    A,
    AN,
    H,
    F,
    FN,
    O,
    AttentionState,
    AttentionNormState,
    FeedForwardState,
    FeedForwardNormState,
    Attention,
    FeedForward,
    Norm,
    Add,
    Env: Copy,
>
    Module<
        X,
        Env,
        &'s mut (
            (AttentionState, AttentionNormState),
            (FeedForwardState, FeedForwardNormState),
        ),
    > for BranchNorm<Attention, FeedForward, Norm, Add>
where
    Attention: for<'x> Module<&'x X, Env, &'s mut AttentionState, Output = A>,
    FeedForward: for<'h> Module<&'h H, Env, &'s mut FeedForwardState, Output = F>,
    Norm: for<'a> Module<&'a A, Env, &'s mut AttentionNormState, Output = AN>
        + for<'f> Module<&'f F, Env, &'s mut FeedForwardNormState, Output = FN>,
    Add: for<'d, 'x, 'a> Module<(&'x X, &'a AN), Env, &'d mut (), Output = H>
        + for<'d, 'h, 'f> Module<(&'h H, &'f FN), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((attention, attention_norm), (feedforward, feedforward_norm)): &'s mut (
            (AttentionState, AttentionNormState),
            (FeedForwardState, FeedForwardNormState),
        ),
        input: X,
    ) -> O {
        let branch = self.self_attn.forward(&mut *device, env, attention, &input);
        let normalized =
            self.post_attention_layernorm
                .forward(&mut *device, env, attention_norm, &branch);
        let hidden = self
            .attention_add
            .forward(&mut *device, env, &mut (), (&input, &normalized));
        let branch = self.mlp.forward(&mut *device, env, feedforward, &hidden);
        let normalized =
            self.post_feedforward_layernorm
                .forward(&mut *device, env, feedforward_norm, &branch);
        self.mlp_add
            .forward(device, env, &mut (), (&hidden, &normalized))
    }
}

/// Normalizes before and after each branch, then adds the branch output to the residual.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, Norm, Add))]
pub struct SandwichNorm<Attention, FeedForward, Norm, Add> {
    pub input_layernorm: Norm,
    pub self_attn: Attention,
    pub post_attention_layernorm: Norm,
    #[load(rename = "")]
    pub attention_add: Add,
    pub pre_feedforward_layernorm: Norm,
    pub mlp: FeedForward,
    pub post_feedforward_layernorm: Norm,
    #[load(rename = "")]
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

impl<
    's,
    X,
    N1,
    A,
    AN,
    H,
    N2,
    F,
    FN,
    O,
    AttentionState,
    AttentionNormState,
    FeedForwardState,
    FeedForwardNormState,
    Attention,
    FeedForward,
    Norm,
    Add,
    Env: Copy,
>
    Module<
        X,
        Env,
        &'s mut (
            (AttentionState, AttentionNormState),
            (FeedForwardState, FeedForwardNormState),
        ),
    > for SandwichNorm<Attention, FeedForward, Norm, Add>
where
    Attention: for<'y> Module<&'y N1, Env, &'s mut AttentionState, Output = A>,
    FeedForward: for<'y> Module<&'y N2, Env, &'s mut FeedForwardState, Output = F>,
    Norm: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = N1>
        + for<'a> Module<&'a A, Env, &'s mut AttentionNormState, Output = AN>
        + for<'d, 'h> Module<&'h H, Env, &'d mut (), Output = N2>
        + for<'f> Module<&'f F, Env, &'s mut FeedForwardNormState, Output = FN>,
    Add: for<'d, 'x, 'a> Module<(&'x X, &'a AN), Env, &'d mut (), Output = H>
        + for<'d, 'h, 'f> Module<(&'h H, &'f FN), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((attention, attention_norm), (feedforward, feedforward_norm)): &'s mut (
            (AttentionState, AttentionNormState),
            (FeedForwardState, FeedForwardNormState),
        ),
        input: X,
    ) -> O {
        let normalized = self
            .input_layernorm
            .forward(&mut *device, env, &mut (), &input);
        let branch = self
            .self_attn
            .forward(&mut *device, env, attention, &normalized);
        let normalized =
            self.post_attention_layernorm
                .forward(&mut *device, env, attention_norm, &branch);
        let hidden = self
            .attention_add
            .forward(&mut *device, env, &mut (), (&input, &normalized));
        let normalized =
            self.pre_feedforward_layernorm
                .forward(&mut *device, env, &mut (), &hidden);
        let branch = self
            .mlp
            .forward(&mut *device, env, feedforward, &normalized);
        let normalized =
            self.post_feedforward_layernorm
                .forward(&mut *device, env, feedforward_norm, &branch);
        self.mlp_add
            .forward(device, env, &mut (), (&hidden, &normalized))
    }
}

/// Normalizes each residual sum after attention and after feed-forward. Each child reads under the
/// names its family gives it, as an encoder's checkpoint nests a sum's norm in its branch.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add))]
pub struct PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> {
    #[load(rename = "")]
    pub attention: Attention,
    #[load(rename = "")]
    pub attention_add: Add,
    #[load(rename = "")]
    pub attention_norm: AttentionNorm,
    #[load(rename = "")]
    pub feedforward: FeedForward,
    #[load(rename = "")]
    pub feedforward_add: Add,
    #[load(rename = "")]
    pub feedforward_norm: FeedForwardNorm,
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
    AttentionNormState,
    FeedForwardState,
    FeedForwardNormState,
    Attention,
    FeedForward,
    AttentionNorm,
    FeedForwardNorm,
    Add,
    Env: Copy,
>
    Module<
        X,
        Env,
        &'s mut (
            (AttentionState, AttentionNormState),
            (FeedForwardState, FeedForwardNormState),
        ),
    > for PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
where
    Attention: for<'x> Module<&'x X, Env, &'s mut AttentionState, Output = A>,
    AttentionNorm: for<'a> Module<&'a AS, Env, &'s mut AttentionNormState, Output = H>,
    FeedForward: for<'h> Module<&'h H, Env, &'s mut FeedForwardState, Output = F>,
    FeedForwardNorm: for<'f> Module<&'f FS, Env, &'s mut FeedForwardNormState, Output = O>,
    Add: for<'d, 'x, 'a> Module<(&'x X, &'a A), Env, &'d mut (), Output = AS>
        + for<'d, 'h, 'f> Module<(&'h H, &'f F), Env, &'d mut (), Output = FS>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((attention, attention_norm), (feedforward, feedforward_norm)): &'s mut (
            (AttentionState, AttentionNormState),
            (FeedForwardState, FeedForwardNormState),
        ),
        input: X,
    ) -> O {
        let branch = self.attention.forward(&mut *device, env, attention, &input);
        let summed = self
            .attention_add
            .forward(&mut *device, env, &mut (), (&input, &branch));
        let hidden = self
            .attention_norm
            .forward(&mut *device, env, attention_norm, &summed);
        let branch = self
            .feedforward
            .forward(&mut *device, env, feedforward, &hidden);
        let summed = self
            .feedforward_add
            .forward(&mut *device, env, &mut (), (&hidden, &branch));
        self.feedforward_norm
            .forward(device, env, feedforward_norm, &summed)
    }
}

/// Computes attention and feed-forward from separately normalized copies of the same input.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add))]
pub struct ParallelResidual<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> {
    #[load(rename = "")]
    pub attention_norm: AttentionNorm,
    #[load(rename = "")]
    pub attention: Attention,
    #[load(rename = "")]
    pub feedforward_norm: FeedForwardNorm,
    #[load(rename = "")]
    pub feedforward: FeedForward,
    #[load(rename = "")]
    pub branch_add: Add,
    #[load(rename = "")]
    pub residual_add: Add,
}

impl<
    's,
    X,
    AN,
    A,
    FN,
    F,
    B,
    O,
    AttentionNormState,
    AttentionState,
    FeedForwardNormState,
    FeedForwardState,
    MergeState,
    Attention,
    FeedForward,
    AttentionNorm,
    FeedForwardNorm,
    Add,
    Env: Copy,
>
    Module<
        X,
        Env,
        &'s mut (
            (
                (AttentionNormState, AttentionState),
                (FeedForwardNormState, FeedForwardState),
            ),
            MergeState,
        ),
    > for ParallelResidual<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
where
    AttentionNorm: for<'x> Module<&'x X, Env, &'s mut AttentionNormState, Output = AN>,
    Attention: for<'y> Module<&'y AN, Env, &'s mut AttentionState, Output = A>,
    FeedForwardNorm: for<'x> Module<&'x X, Env, &'s mut FeedForwardNormState, Output = FN>,
    FeedForward: for<'y> Module<&'y FN, Env, &'s mut FeedForwardState, Output = F>,
    Add: for<'y> Module<(&'y A, &'y F), Env, &'s mut MergeState, Output = B>
        + for<'d, 'x, 'b> Module<(&'x X, &'b B), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (((attention_norm, attention), (feedforward_norm, feedforward)), merge): &'s mut (
            (
                (AttentionNormState, AttentionState),
                (FeedForwardNormState, FeedForwardState),
            ),
            MergeState,
        ),
        input: X,
    ) -> O {
        let normalized = self
            .attention_norm
            .forward(&mut *device, env, attention_norm, &input);
        let attention = self
            .attention
            .forward(&mut *device, env, attention, &normalized);
        let normalized = self
            .feedforward_norm
            .forward(&mut *device, env, feedforward_norm, &input);
        let feedforward = self
            .feedforward
            .forward(&mut *device, env, feedforward, &normalized);
        let branches =
            self.branch_add
                .forward(&mut *device, env, merge, (&attention, &feedforward));
        self.residual_add
            .forward(device, env, &mut (), (&input, &branches))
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

/// The env holds the self-attention's env, then the cross-attention's; each branch has its own
/// state slot.
impl<
    's,
    X,
    AttentionEnv: Copy,
    CrossEnv: Copy,
    AttentionState,
    CrossState,
    FeedForwardState,
    Attention,
    Cross,
    FeedForward,
    Norm,
    Add,
> Module<X, (AttentionEnv, CrossEnv), &'s mut (AttentionState, CrossState, FeedForwardState)>
    for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x> Module<&'x X, AttentionEnv, &'s mut AttentionState, Output = X>,
    Cross: for<'x> Module<&'x X, CrossEnv, &'s mut CrossState, Output = X>,
    FeedForward: for<'x> Module<&'x X, AttentionEnv, &'s mut FeedForwardState, Output = X>,
    Norm: for<'x, 'd> Module<&'x X, AttentionEnv, &'d mut (), Output = X>
        + for<'x, 'd> Module<&'x X, CrossEnv, &'d mut (), Output = X>,
    Add: for<'a, 'b, 'd> Module<(&'a X, &'b X), AttentionEnv, &'d mut (), Output = X>
        + for<'a, 'b, 'd> Module<(&'a X, &'b X), CrossEnv, &'d mut (), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (attention, cross): (AttentionEnv, CrossEnv),
        (first, second, third): &'s mut (AttentionState, CrossState, FeedForwardState),
        hidden: X,
    ) -> X {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add).forward(
            &mut *device,
            attention,
            first,
            hidden,
        );
        let hidden = Residual(&self.norms[1], &self.cross, &self.add).forward(
            &mut *device,
            cross,
            second,
            hidden,
        );
        Residual(&self.norms[2], &self.feedforward, &self.add)
            .forward(device, attention, third, hidden)
    }
}

/// Self-attention and cross-attention write and read one shared storage, in that order.
impl<
    's,
    X,
    AttentionEnv: Copy,
    CrossEnv: Copy,
    S,
    FeedForwardState,
    Attention,
    Cross,
    FeedForward,
    Norm,
    Add,
> Module<X, (AttentionEnv, CrossEnv), &'s mut (S, FeedForwardState)>
    for CrossLayer<Attention, Cross, FeedForward, Norm, Add>
where
    Attention: for<'x, 't> Module<&'x X, AttentionEnv, &'t mut S, Output = X>,
    Cross: for<'x, 't> Module<&'x X, CrossEnv, &'t mut S, Output = X>,
    FeedForward: for<'x> Module<&'x X, AttentionEnv, &'s mut FeedForwardState, Output = X>,
    Norm: for<'x, 'd> Module<&'x X, AttentionEnv, &'d mut (), Output = X>
        + for<'x, 'd> Module<&'x X, CrossEnv, &'d mut (), Output = X>,
    Add: for<'a, 'b, 'd> Module<(&'a X, &'b X), AttentionEnv, &'d mut (), Output = X>
        + for<'a, 'b, 'd> Module<(&'a X, &'b X), CrossEnv, &'d mut (), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (attention, cross): (AttentionEnv, CrossEnv),
        (storage, feedforward): &'s mut (S, FeedForwardState),
        hidden: X,
    ) -> X {
        let hidden = Residual(&self.norms[0], &self.attention, &self.add).forward(
            &mut *device,
            attention,
            &mut *storage,
            hidden,
        );
        let hidden = Residual(&self.norms[1], &self.cross, &self.add).forward(
            &mut *device,
            cross,
            &mut *storage,
            hidden,
        );
        Residual(&self.norms[2], &self.feedforward, &self.add).forward(
            device,
            attention,
            feedforward,
            hidden,
        )
    }
}
