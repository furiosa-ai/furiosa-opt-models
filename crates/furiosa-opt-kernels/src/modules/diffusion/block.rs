//! Transformer blocks whose attention and feed-forward residuals the condition modulates.

use super::Modulated;
use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Modulates pre-norm attention and feed-forward residuals from a shared condition; `norm` is the
/// attention's, `feedforward_norm` the feed-forward's.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm = Norm> {
    pub modulation: Modulation,
    pub attention: Attention,
    pub feedforward: FeedForward,
    pub norm: Norm,
    pub feedforward_norm: FeedForwardNorm,
    #[transfer(flatten)]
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
