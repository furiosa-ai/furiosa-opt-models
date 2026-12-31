//! Transformer blocks whose attention and feed-forward residuals the condition modulates.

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
        let normalized = self.norm.forward(&mut *device, (&hidden, &attention_norm));
        let branch = self.attention.forward(&mut *device, &normalized);
        let hidden = (self.gate).forward(&mut *device, (&hidden, &branch, &attention_gate));
        let normalized =
            (self.feedforward_norm).forward(&mut *device, (&hidden, &feedforward_norm));
        let branch = self.feedforward.forward(&mut *device, &normalized);
        self.gate
            .forward(device, (&hidden, &branch, &feedforward_gate))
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
        let normalized = self.norm.forward(&mut *device, (&hidden, &attention_norm));
        let branch = self.attention.forward(&mut *device, (&normalized, env));
        let hidden = (self.gate).forward(&mut *device, (&hidden, &branch, &attention_gate));
        let normalized =
            (self.feedforward_norm).forward(&mut *device, (&hidden, &feedforward_norm));
        let branch = self.feedforward.forward(&mut *device, &normalized);
        self.gate
            .forward(device, (&hidden, &branch, &feedforward_gate))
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
        let normalized = self.norm.forward(&mut *device, (&hidden, &attention_norm));
        let branch = self
            .attention
            .forward(&mut *device, (&normalized, env, attention));
        let hidden = (self.gate).forward(&mut *device, (&hidden, &branch, &attention_gate));
        let normalized =
            (self.feedforward_norm).forward(&mut *device, (&hidden, &feedforward_norm));
        let branch = self.feedforward.forward(&mut *device, &normalized);
        self.gate
            .forward(device, (&hidden, &branch, &feedforward_gate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Norm<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&i32, &i32)> for Norm<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, modulation): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push("norm");
            hidden + modulation
        }
    }

    struct Branch<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&i32, (), &mut i32)> for Branch<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, (), state): (&i32, (), &mut i32)) -> i32 {
            self.0.borrow_mut().push("branch");
            *state += hidden;
            *state
        }
    }

    struct Gate<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&i32, &i32, &i32)> for Gate<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, branch, gate): (&i32, &i32, &i32)) -> i32 {
            self.0.borrow_mut().push("gate");
            hidden + branch * gate
        }
    }

    struct Copy;

    impl Module<&i32> for Copy {
        type Output = i32;

        fn forward(&self, _: &mut Device, hidden: &i32) -> i32 {
            *hidden
        }
    }

    /// The attention's modulation and gate, then the feed-forward's.
    struct Modulation;

    impl Module<&i32> for Modulation {
        type Output = ((i32, i32), (i32, i32));

        fn forward(&self, _: &mut Device, condition: &i32) -> Self::Output {
            ((*condition, 7), (0, 2))
        }
    }

    /// Modulation affects each branch's input; gating adds that branch to the original hidden value.
    #[test]
    fn gates_conditioned_branches() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mut state = 11;
        let layer = Adaptive {
            modulation: Modulation,
            attention: Branch(trace),
            feedforward: Copy,
            norm: Norm(trace),
            feedforward_norm: Norm(trace),
            gate: Gate(trace),
        };
        let output = layer.forward(device, (2, (&3, ()), &mut state));
        assert_eq!((output, state), (342, 16));
        assert_eq!(*trace.borrow(), ["norm", "branch", "gate", "norm", "gate"]);
    }
}
