//! Transformer blocks whose attention and feed-forward residuals the condition modulates.

use super::Modulated;
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Modulates pre-norm attention and feed-forward residuals from a shared condition; `norm` is the
/// attention's, `feedforward_norm` the feed-forward's.
#[derive(DeviceSend)]
pub struct Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm = Norm> {
    pub modulation: Modulation,
    pub attention: Attention,
    pub feedforward: FeedForward,
    pub norm: Norm,
    pub feedforward_norm: FeedForwardNorm,
    pub gate: Gate,
}

impl<'e, X, E, M, G, Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
    Module<(X, &'e E)> for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    FeedForwardNorm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'a> Module<&'a X, Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (hidden, condition): (X, &'e E)) -> X {
        let ((attention_norm, attention_gate), (feedforward_norm, feedforward_gate)) =
            self.modulation.forward(&mut *device, condition);
        let hidden = Modulated(&self.norm, &self.attention, &self.gate)
            .forward(&mut *device, (&hidden, (&attention_norm, &attention_gate)));
        Modulated(&self.feedforward_norm, &self.feedforward, &self.gate)
            .forward(device, (&hidden, (&feedforward_norm, &feedforward_gate)))
    }
}

impl<'e, X, E, M, G, Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm, Env>
    Module<(X, (&'e E, Env))>
    for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    FeedForwardNorm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'a> Module<(&'a X, Env), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (hidden, (condition, env)): (X, (&'e E, Env))) -> X {
        let ((attention_norm, attention_gate), (feedforward_norm, feedforward_gate)) =
            self.modulation.forward(&mut *device, condition);
        let hidden = Modulated(&self.norm, &self.attention, &self.gate).forward(
            &mut *device,
            ((&hidden, (&attention_norm, &attention_gate)), env),
        );
        Modulated(&self.feedforward_norm, &self.feedforward, &self.gate)
            .forward(device, (&hidden, (&feedforward_norm, &feedforward_gate)))
    }
}

/// The env holds the condition the modulation reads, then the attention's context; the state
/// holds the attention's slot.
impl<
    's,
    'e,
    X,
    E,
    M,
    G,
    AttentionState,
    Modulation,
    Attention,
    FeedForward,
    Norm,
    Gate,
    FeedForwardNorm,
    Env,
> Module<(X, (&'e E, Env), &'s mut AttentionState)>
    for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    FeedForwardNorm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'a> Module<(&'a X, Env, &'s mut AttentionState), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, env), attention): (X, (&'e E, Env), &'s mut AttentionState),
    ) -> X {
        let ((attention_norm, attention_gate), (feedforward_norm, feedforward_gate)) =
            self.modulation.forward(&mut *device, condition);
        let hidden = Modulated(&self.norm, &self.attention, &self.gate).forward(
            &mut *device,
            (
                (&hidden, (&attention_norm, &attention_gate)),
                env,
                attention,
            ),
        );
        Modulated(&self.feedforward_norm, &self.feedforward, &self.gate)
            .forward(device, (&hidden, (&feedforward_norm, &feedforward_gate)))
    }
}

/// Conditions the attention input norm, then adds an unconditioned pre-norm feed-forward residual.
#[derive(DeviceSend)]
pub struct Conditioned<Norm, Attention, FeedForwardNorm, FeedForward, Add> {
    pub norm: Norm,
    pub attention: Attention,
    pub feedforward_norm: FeedForwardNorm,
    pub feedforward: FeedForward,
    pub add: Add,
}

impl<'e, X, E, N, A, F, Y, Norm, Attention, FeedForwardNorm, FeedForward, Add, Env>
    Module<(X, (&'e E, Env))> for Conditioned<Norm, Attention, FeedForwardNorm, FeedForward, Add>
where
    Norm: for<'a, 'b> Module<(&'a X, &'b E), Output = N>,
    Attention: for<'a> Module<(&'a N, Env), Output = A>,
    Add: for<'a, 'b> Module<(&'a X, &'b A), Output = X>
        + for<'a, 'b> Module<(&'a X, &'b Y), Output = X>,
    FeedForwardNorm: for<'x> Module<&'x X, Output = F>,
    FeedForward: for<'x> Module<&'x F, Output = Y>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (hidden, (condition, env)): (X, (&'e E, Env))) -> X {
        let normalized = self.norm.forward(&mut *device, (&hidden, condition));
        let attention = self.attention.forward(&mut *device, (&normalized, env));
        let hidden = self.add.forward(&mut *device, (&hidden, &attention));
        let normalized = self.feedforward_norm.forward(&mut *device, &hidden);
        let feedforward = self.feedforward.forward(&mut *device, &normalized);
        self.add.forward(device, (&hidden, &feedforward))
    }
}

impl<
    's,
    'e,
    X,
    E,
    N,
    A,
    F,
    Y,
    AttentionState,
    Norm,
    Attention,
    FeedForwardNorm,
    FeedForward,
    Add,
    Env,
> Module<(X, (&'e E, Env), &'s mut AttentionState)>
    for Conditioned<Norm, Attention, FeedForwardNorm, FeedForward, Add>
where
    Norm: for<'a, 'b> Module<(&'a X, &'b E), Output = N>,
    Attention: for<'a> Module<(&'a N, Env, &'s mut AttentionState), Output = A>,
    Add: for<'a, 'b> Module<(&'a X, &'b A), Output = X>
        + for<'a, 'b> Module<(&'a X, &'b Y), Output = X>,
    FeedForwardNorm: for<'x> Module<&'x X, Output = F>,
    FeedForward: for<'x> Module<&'x F, Output = Y>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, env), attention): (X, (&'e E, Env), &'s mut AttentionState),
    ) -> X {
        let normalized = self.norm.forward(&mut *device, (&hidden, condition));
        let attention = self
            .attention
            .forward(&mut *device, (&normalized, env, attention));
        let hidden = self.add.forward(&mut *device, (&hidden, &attention));
        let normalized = self.feedforward_norm.forward(&mut *device, &hidden);
        let feedforward = self.feedforward.forward(&mut *device, &normalized);
        self.add.forward(device, (&hidden, &feedforward))
    }
}

/// Inserts cross-attention between modulated residuals; the feed-forward branch gets the geometry.
#[derive(DeviceSend)]
pub struct Spatial<Modulation, Attention, CrossAttention, FeedForward, Norm, Gate, Add> {
    pub modulation: Modulation,
    pub attention: Attention,
    pub cross: CrossAttention,
    pub feedforward: FeedForward,
    pub norms: [Norm; 2],
    pub gate: Gate,
    pub add: Add,
}

/// The env holds the condition, then the cross-attention's context and the geometry the
/// feed-forward reads; the state holds the attention and cross-attention slots.
impl<
    's,
    'e,
    X,
    E,
    S,
    M,
    G,
    AttentionState,
    CrossAttentionState,
    Modulation,
    Attention,
    CrossAttention,
    FeedForward,
    Norm,
    Gate,
    Add,
    Env: Copy,
>
    Module<(
        X,
        (&'e E, (Env, S)),
        &'s mut (AttentionState, CrossAttentionState),
    )> for Spatial<Modulation, Attention, CrossAttention, FeedForward, Norm, Gate, Add>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'x> Module<(&'x X, Env, &'s mut AttentionState), Output = X>,
    CrossAttention: for<'a> Module<(&'a X, Env, &'s mut CrossAttentionState), Output = X>,
    FeedForward: for<'a, 'b> Module<(&'a X, &'b S), Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (env, shape)), (attention, cross)): (
            X,
            (&'e E, (Env, S)),
            &'s mut (AttentionState, CrossAttentionState),
        ),
    ) -> X {
        let ((attention_norm, attention_gate), (feedforward_norm, feedforward_gate)) =
            self.modulation.forward(&mut *device, condition);
        let hidden = Modulated(&self.norms[0], &self.attention, &self.gate).forward(
            &mut *device,
            (
                (&hidden, (&attention_norm, &attention_gate)),
                env,
                attention,
            ),
        );
        let attended = self.cross.forward(&mut *device, (&hidden, env, cross));
        let hidden = self.add.forward(&mut *device, (&hidden, &attended));
        let normalized = self.norms[1].forward(&mut *device, (&hidden, &feedforward_norm));
        let fed = self
            .feedforward
            .forward(&mut *device, (&normalized, &shape));
        self.gate
            .forward(device, (&hidden, &fed, &feedforward_gate))
    }
}

/// A modulated gated residual whose branch joins attention and feed-forward outputs, projected.
#[derive(DeviceSend)]
pub struct Single<Modulation, Norm, Attention, FeedForward, Join, Projection, Gate> {
    pub modulation: Modulation,
    pub norm: Norm,
    pub attention: Attention,
    pub feedforward: FeedForward,
    pub join: Join,
    pub projection: Projection,
    pub gate: Gate,
}

impl<'e, X, E, M, G, A, F, J, Modulation, Norm, Attention, FeedForward, Join, Projection, Gate, Env>
    Module<(X, (&'e E, Env))>
    for Single<Modulation, Norm, Attention, FeedForward, Join, Projection, Gate>
where
    Modulation: Module<&'e E, Output = (M, G)>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'a> Module<(&'a X, Env), Output = A>,
    FeedForward: for<'x> Module<&'x X, Output = F>,
    Join: for<'a, 'b> Module<(&'a A, &'b F), Output = J>,
    Projection: for<'x> Module<&'x J, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (hidden, (condition, env)): (X, (&'e E, Env))) -> X {
        let (modulation, gate) = self.modulation.forward(&mut *device, condition);
        let normalized = self.norm.forward(&mut *device, (&hidden, &modulation));
        let attended = self.attention.forward(&mut *device, (&normalized, env));
        let fed = self.feedforward.forward(&mut *device, &normalized);
        let joined = self.join.forward(&mut *device, (&attended, &fed));
        let projected = self.projection.forward(&mut *device, &joined);
        self.gate.forward(device, (&hidden, &projected, &gate))
    }
}

/// The env holds the condition, then the attention's context; the state holds the attention's slot.
impl<
    's,
    'e,
    X,
    E,
    M,
    G,
    A,
    F,
    J,
    AttentionState,
    Modulation,
    Norm,
    Attention,
    FeedForward,
    Join,
    Projection,
    Gate,
    Env,
> Module<(X, (&'e E, Env), &'s mut AttentionState)>
    for Single<Modulation, Norm, Attention, FeedForward, Join, Projection, Gate>
where
    Modulation: Module<&'e E, Output = (M, G)>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'a> Module<(&'a X, Env, &'s mut AttentionState), Output = A>,
    FeedForward: for<'x> Module<&'x X, Output = F>,
    Join: for<'a, 'b> Module<(&'a A, &'b F), Output = J>,
    Projection: for<'x> Module<&'x J, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, env), attention): (X, (&'e E, Env), &'s mut AttentionState),
    ) -> X {
        let (modulation, gate) = self.modulation.forward(&mut *device, condition);
        let normalized = self.norm.forward(&mut *device, (&hidden, &modulation));
        let attended = self
            .attention
            .forward(&mut *device, (&normalized, env, attention));
        let fed = self.feedforward.forward(&mut *device, &normalized);
        let joined = self.join.forward(&mut *device, (&attended, &fed));
        let projected = self.projection.forward(&mut *device, &joined);
        self.gate.forward(device, (&hidden, &projected, &gate))
    }
}

/// Inserts pre-norm cross-attention between modulated attention and feed-forward residuals.
#[derive(DeviceSend)]
pub struct Cross<Modulation, Attention, CrossAttention, FeedForward, Norm, CrossNorm, Gate, Add> {
    pub modulation: Modulation,
    pub attention: Attention,
    pub cross: CrossAttention,
    pub feedforward: FeedForward,
    pub norms: [Norm; 2],
    pub cross_norm: CrossNorm,
    pub gate: Gate,
    pub add: Add,
}

/// The env holds the condition, then the attention's context and the cross-attention's; the state
/// holds the attention and cross-attention slots.
impl<
    's,
    'e,
    X,
    E,
    M,
    G,
    AttentionEnv,
    CrossAttentionEnv,
    AttentionState,
    CrossAttentionState,
    Modulation,
    Attention,
    CrossAttention,
    FeedForward,
    Norm,
    CrossNorm,
    Gate,
    Add,
>
    Module<(
        X,
        (&'e E, (AttentionEnv, CrossAttentionEnv)),
        &'s mut (AttentionState, CrossAttentionState),
    )> for Cross<Modulation, Attention, CrossAttention, FeedForward, Norm, CrossNorm, Gate, Add>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    CrossNorm: for<'x> Module<&'x X, Output = X>,
    Attention: for<'a> Module<(&'a X, AttentionEnv, &'s mut AttentionState), Output = X>,
    CrossAttention:
        for<'a> Module<(&'a X, CrossAttentionEnv, &'s mut CrossAttentionState), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (env, encoder)), (attention, cross)): (
            X,
            (&'e E, (AttentionEnv, CrossAttentionEnv)),
            &'s mut (AttentionState, CrossAttentionState),
        ),
    ) -> X {
        let ((attention_norm, attention_gate), (feedforward_norm, feedforward_gate)) =
            self.modulation.forward(&mut *device, condition);
        let hidden = Modulated(&self.norms[0], &self.attention, &self.gate).forward(
            &mut *device,
            (
                (&hidden, (&attention_norm, &attention_gate)),
                env,
                attention,
            ),
        );
        let normalized = self.cross_norm.forward(&mut *device, &hidden);
        let attended = self
            .cross
            .forward(&mut *device, (&normalized, encoder, cross));
        let hidden = self.add.forward(&mut *device, (&hidden, &attended));
        Modulated(&self.norms[1], &self.feedforward, &self.gate)
            .forward(device, (&hidden, (&feedforward_norm, &feedforward_gate)))
    }
}
