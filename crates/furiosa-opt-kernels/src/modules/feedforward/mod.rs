//! Dense, gated and routed feed-forward networks.

use crate::Module;
use crate::functional::linear::linear;
use crate::functional::linear::nvfp4::panels::{self, Rows};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::quantization::{InputScales, Quantization};
use furiosa_opt_std::prelude::{AxisName, Device, DeviceSend};

pub mod experts;
pub mod glu;
pub mod moe;

/// Projects hidden values up, applies an activation and projects back down; a gated unit's gate and
/// up values are both `fc1`'s.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Mlp<Up, Activation, Down> {
    pub fc1: Up,
    #[transfer(flatten)]
    pub activation: Activation,
    pub fc2: Down,
}

impl<I, Y, Z, O, Up, Activation, Down> Module<I> for Mlp<Up, Activation, Down>
where
    Up: Module<I, Output = Y>,
    Activation: for<'y> Module<&'y Y, Output = Z>,
    Down: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.fc1.forward(&mut *device, input);
        let hidden = self.activation.forward(&mut *device, &hidden);
        self.fc2.forward(device, &hidden)
    }
}

/// Selects experts from the input and combines their outputs with routing probabilities.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Routed<Router, Experts, Weighting> {
    /// Produces expert indices and their routing probabilities.
    pub router: Router,
    /// Evaluates the experts selected by the router.
    pub experts: Experts,
    /// Combines expert outputs using the routing probabilities.
    pub weight: Weighting,
}

/// A gated MLP whose projections use caller-supplied expert indices.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ExpertMlp<Gate, Activation, Up, Multiply, Down> {
    /// Indexed projection supplying the gate values.
    pub gate: Gate,
    /// Nonlinearity on the gate branch.
    pub activation: Activation,
    /// Indexed projection of the same hidden input.
    pub up: Up,
    /// Elementwise product of the gate and up branches.
    pub multiply: Multiply,
    /// Indexed projection back into the output feature space.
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
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Moe<Routed, Shared, Add> {
    pub routed: Routed,
    pub shared: Shared,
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

/// A projection of a launch's live rows by a weight in panels.
impl<I: AxisName, O: AxisName, R: AxisName, const Q: Quantization>
    Module<(Live<(), R>, &Rows<R, I>)> for panels::Weight<I, O, Q, InputScales>
{
    type Output = Rows<R, O>;

    fn forward(&self, device: &mut Device, input: (Live<(), R>, &Rows<R, I>)) -> Rows<R, O> {
        linear(device, (input, self))
    }
}
