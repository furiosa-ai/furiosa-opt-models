//! Dense, gated and routed feed-forward networks.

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

impl<I, Y, Z, O, Up, Activation, Down> Module<I> for Mlp<Up, Activation, Down>
where
    Up: Module<I, Output = Y>,
    Activation: for<'y> Module<&'y Y, Output = Z>,
    Down: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.up.forward(&mut *device, input);
        let hidden = self.activation.forward(&mut *device, &hidden);
        self.down.forward(device, &hidden)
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

impl<X, I, Y, Z, V, W, O, Gate, Activation, Up, Multiply, Down> Module<(&X, &I)>
    for ExpertMlp<Gate, Activation, Up, Multiply, Down>
where
    Gate: for<'a, 'b> Module<(&'a X, &'b I), Output = Y>,
    Activation: for<'x> Module<&'x Y, Output = Z>,
    Up: for<'a, 'b> Module<(&'a X, &'b I), Output = V>,
    Multiply: for<'a, 'b> Module<(&'a Z, &'b V), Output = W>,
    Down: for<'a, 'b> Module<(&'a W, &'b I), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (hidden, indices): (&X, &I)) -> O {
        let gate = self.gate.forward(&mut *device, (hidden, indices));
        let gate = self.activation.forward(&mut *device, &gate);
        let up = self.up.forward(&mut *device, (hidden, indices));
        let hidden = self.multiply.forward(&mut *device, (&gate, &up));
        self.down.forward(device, (&hidden, indices))
    }
}

impl<X, I, P, Y, O, Router, Experts, Weighting> Module<&X> for Routed<Router, Experts, Weighting>
where
    Router: for<'x> Module<&'x X, Output = (I, P)>,
    Experts: for<'a, 'b> Module<(&'a X, &'b I), Output = Y>,
    Weighting: for<'a, 'b> Module<(&'a Y, &'b P), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> Self::Output {
        let (indices, probabilities) = self.router.forward(&mut *device, input);
        let experts = self.experts.forward(&mut *device, (input, &indices));
        self.weight.forward(device, (&experts, &probabilities))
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

impl<'x, X, Y, Z, O, Routed, Shared, Add> Module<&'x X> for Moe<Routed, Shared, Add>
where
    Routed: Module<&'x X, Output = Y>,
    Shared: Module<&'x X, Output = Z>,
    Add: for<'y> Module<(&'y Y, &'y Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> O {
        let routed = self.routed.forward(&mut *device, input);
        let shared = self.shared.forward(&mut *device, input);
        self.add.forward(device, (&routed, &shared))
    }
}

/// Computes `x + feedforward(norm(x))`.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Norm, FeedForward, Add))]
pub struct Layer<Norm, FeedForward, Add>(pub Norm, pub FeedForward, pub Add);

impl<X, Y, Z, O, Norm, FeedForward, Add> Module<&X> for Layer<Norm, FeedForward, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    FeedForward: for<'y> Module<&'y Y, Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let normalized = self.0.forward(&mut *device, input);
        let branch = self.1.forward(&mut *device, &normalized);
        self.2.forward(device, (input, &branch))
    }
}

impl<X, Y, Z, O, Env, Norm, FeedForward, Add> Module<(X, Env, &mut ())>
    for Layer<Norm, FeedForward, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    FeedForward: for<'y> Module<&'y Y, Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, _, _): (X, Env, &mut ())) -> O {
        self.forward(device, &input)
    }
}
