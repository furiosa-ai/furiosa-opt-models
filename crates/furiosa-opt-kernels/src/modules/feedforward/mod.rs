//! Dense, gated and routed feed-forward networks.

use super::residual::Residual;
use crate::Module;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

pub mod glu;
pub mod moe;

/// Projects hidden values up, applies an activation and projects back down.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Up, Activation, Down))]
pub struct Mlp<Up, Activation, Down> {
    #[load(rename = "")]
    pub up: Up,
    #[load(rename = "")]
    pub activation: Activation,
    #[load(rename = "")]
    pub down: Down,
}

impl<I, Up, Activation, Down> !crate::Op<I> for Mlp<Up, Activation, Down> {}

impl<'s, I, Y, Z, O, UpState, ActivationState, DownState, Up, Activation, Down, Env: Copy>
    Module<I, Env, &'s mut (UpState, (ActivationState, DownState))> for Mlp<Up, Activation, Down>
where
    Up: Module<I, Env, &'s mut UpState, Output = Y>,
    Activation: for<'y> Module<&'y Y, Env, &'s mut ActivationState, Output = Z>,
    Down: for<'z> Module<&'z Z, Env, &'s mut DownState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (up, (activation, down)): &'s mut (UpState, (ActivationState, DownState)),
        input: I,
    ) -> O {
        let hidden = self.up.forward(&mut *device, env, up, input);
        let hidden = self
            .activation
            .forward(&mut *device, env, activation, &hidden);
        self.down.forward(device, env, down, &hidden)
    }
}

/// Selects experts from the input and combines their outputs with routing probabilities.
#[derive(DeviceSend, Load)]
pub struct Routed<Router, Experts, Weighting> {
    /// Produces expert indices and their routing probabilities.
    #[load(rename = "")]
    pub router: Router,
    /// Evaluates the experts selected by the router.
    #[load(rename = "")]
    pub experts: Experts,
    /// Combines expert outputs using the routing probabilities.
    #[load(rename = "")]
    pub weight: Weighting,
}

/// A gated MLP whose projections use caller-supplied expert indices.
#[derive(DeviceSend, Load)]
pub struct ExpertMlp<Gate, Activation, Up, Multiply, Down> {
    /// Indexed projection supplying the gate values.
    #[load(rename = "")]
    pub gate: Gate,
    /// Nonlinearity on the gate branch.
    #[load(rename = "")]
    pub activation: Activation,
    /// Indexed projection of the same hidden input.
    #[load(rename = "")]
    pub up: Up,
    /// Elementwise product of the gate and up branches.
    #[load(rename = "")]
    pub multiply: Multiply,
    /// Indexed projection back into the output feature space.
    #[load(rename = "")]
    pub down: Down,
}

impl<X, I, Y, Z, V, W, O, Gate, Activation, Up, Multiply, Down, Env: Copy>
    Module<(&X, &I), Env, &mut ()> for ExpertMlp<Gate, Activation, Up, Multiply, Down>
where
    Gate: for<'a, 'b, 's> Module<(&'a X, &'b I), Env, &'s mut (), Output = Y>,
    Activation: for<'x, 's> Module<&'x Y, Env, &'s mut (), Output = Z>,
    Up: for<'a, 'b, 's> Module<(&'a X, &'b I), Env, &'s mut (), Output = V>,
    Multiply: for<'a, 'b, 's> Module<(&'a Z, &'b V), Env, &'s mut (), Output = W>,
    Down: for<'a, 'b, 's> Module<(&'a W, &'b I), Env, &'s mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, _: &mut (), (hidden, indices): (&X, &I)) -> O {
        let gate = self
            .gate
            .forward(&mut *device, env, &mut (), (hidden, indices));
        let gate = self.activation.forward(&mut *device, env, &mut (), &gate);
        let up = self
            .up
            .forward(&mut *device, env, &mut (), (hidden, indices));
        let hidden = self
            .multiply
            .forward(&mut *device, env, &mut (), (&gate, &up));
        self.down.forward(device, env, &mut (), (&hidden, indices))
    }
}

/// The state holds the router's slot, then the experts'.
impl<'s, X, I, P, Y, O, RouterState, ExpertsState, Router, Experts, Weighting, Env: Copy>
    Module<&X, Env, &'s mut (RouterState, ExpertsState)> for Routed<Router, Experts, Weighting>
where
    Router: for<'x> Module<&'x X, Env, &'s mut RouterState, Output = (I, P)>,
    Experts: for<'a, 'b> Module<(&'a X, &'b I), Env, &'s mut ExpertsState, Output = Y>,
    Weighting: for<'a, 'b, 'd> Module<(&'a Y, &'b P), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (router, experts): &'s mut (RouterState, ExpertsState),
        input: &X,
    ) -> Self::Output {
        let (indices, probabilities) = self.router.forward(&mut *device, env, router, input);
        let experts = self
            .experts
            .forward(&mut *device, env, experts, (input, &indices));
        self.weight
            .forward(device, env, &mut (), (&experts, &probabilities))
    }
}

/// Adds shared expert output to probability-weighted routed expert output; the shared experts read
/// under the name their family gives them.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Routed, Shared, Add))]
pub struct Moe<Routed, Shared, Add> {
    #[load(rename = "")]
    pub routed: Routed,
    #[load(rename = "")]
    pub shared: Shared,
    #[load(rename = "")]
    pub add: Add,
}

impl<X, Routed, Shared, Add> !crate::Op<X> for Moe<Routed, Shared, Add> {}

impl<'s, 'x, X, Y, Z, O, RoutedState, SharedState, AddState, Routed, Shared, Add, Env: Copy>
    Module<&'x X, Env, &'s mut ((RoutedState, SharedState), AddState)> for Moe<Routed, Shared, Add>
where
    Routed: Module<&'x X, Env, &'s mut RoutedState, Output = Y>,
    Shared: Module<&'x X, Env, &'s mut SharedState, Output = Z>,
    Add: for<'y> Module<(&'y Y, &'y Z), Env, &'s mut AddState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((routed, shared), add): &'s mut ((RoutedState, SharedState), AddState),
        input: &'x X,
    ) -> O {
        let routed = self.routed.forward(&mut *device, env, routed, input);
        let shared = self.shared.forward(&mut *device, env, shared, input);
        self.add.forward(device, env, add, (&routed, &shared))
    }
}

/// Computes `x + feedforward(norm(x))`.
pub type Layer<Norm, FeedForward, Add> = Residual<Norm, FeedForward, Add>;
