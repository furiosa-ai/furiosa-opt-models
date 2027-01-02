//! Dense, gated and routed feed-forward networks.

use crate::Module;
use crate::functional::linear::{self, linear};
use crate::modules::elementwise::Multiply;
use crate::tensor::memory::Transfer;
use crate::tensor::prelude::{Device, DeviceSend};

pub mod experts;
pub mod moe;

/// Projects hidden values up, applies an activation and projects back down; with a `Gate` branch
/// and [`Multiply`], computes `fc2(activation(gate_proj(x)) * fc1(x))`.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Mlp<
    Up,
    Activation,
    Down,
    Gate = (),
    Product = (),
    const UP: &'static str = "fc1",
    const DOWN: &'static str = "fc2",
> {
    pub gate_proj: Gate,
    #[transfer(name = UP)]
    pub fc1: Up,
    #[transfer(flatten)]
    pub activation: Activation,
    #[transfer(flatten)]
    pub multiply: Product,
    #[transfer(name = DOWN)]
    pub fc2: Down,
}

impl<I, Y, Z, O, Up, Activation, Down, const UP: &'static str, const DOWN: &'static str> Module<I>
    for Mlp<Up, Activation, Down, (), (), UP, DOWN>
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

impl<
    'x,
    I,
    G,
    A,
    U,
    P,
    O,
    Gate,
    Activation,
    Up,
    Down,
    const UP: &'static str,
    const DOWN: &'static str,
> Module<&'x I> for Mlp<Up, Activation, Down, Gate, Multiply, UP, DOWN>
where
    Gate: Module<&'x I, Output = G>,
    Activation: for<'g> Module<&'g G, Output = A>,
    Up: Module<&'x I, Output = U>,
    Multiply: for<'y> Module<(&'y A, &'y U), Output = P>,
    Down: for<'p> Module<&'p P, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x I) -> O {
        let gate = self.gate_proj.forward(&mut *device, input);
        let gate = self.activation.forward(&mut *device, &gate);
        let up = self.fc1.forward(&mut *device, input);
        let prod = self.multiply.forward(&mut *device, (&gate, &up));
        self.fc2.forward(device, &prod)
    }
}

/// A gated MLP whose projections use caller-supplied or routed expert indices.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ExpertMlp<Gate, Activation, Up, Product, Down, Router = ()> {
    /// Produces expert indices and routing probabilities, or `()` when caller-supplied.
    pub router: Router,
    /// Indexed projection supplying the gate values.
    pub gate: Gate,
    /// Nonlinearity on the gate branch.
    pub activation: Activation,
    /// Indexed projection of the same hidden input.
    pub up: Up,
    /// Elementwise product of the gate and up branches.
    pub multiply: Product,
    /// Indexed projection back into the output feature space.
    pub down: Down,
}

impl<H, I, Y, Z, V, W, O, Gate, Activation, Up, Product, Down> Module<(&H, &I)>
    for ExpertMlp<Gate, Activation, Up, Product, Down, ()>
where
    Gate: for<'a, 'b> Module<(&'a H, &'b I), Output = Y>,
    Activation: for<'x> Module<&'x Y, Output = Z>,
    Up: for<'a, 'b> Module<(&'a H, &'b I), Output = V>,
    Product: for<'a, 'b> Module<(&'a Z, &'b V), Output = W>,
    Down: for<'a, 'b> Module<(&'a W, &'b I), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (hidden, indices): (&H, &I)) -> O {
        let gate = self.gate.forward(&mut *device, (hidden, indices));
        let gate = self.activation.forward(&mut *device, &gate);
        let up = self.up.forward(&mut *device, (hidden, indices));
        let hidden = self.multiply.forward(&mut *device, (&gate, &up));
        self.down.forward(device, (&hidden, indices))
    }
}

impl<H, I, P, Y, Z, V, W, E, O, Gate, Activation, Up, Product, Down, Router> Module<&H>
    for ExpertMlp<Gate, Activation, Up, Product, Down, Router>
where
    Router: for<'x> Module<&'x H, Output = (I, P)>,
    Gate: for<'a, 'b> Module<(&'a H, &'b I), Output = Y>,
    Activation: for<'x> Module<&'x Y, Output = Z>,
    Up: for<'a, 'b> Module<(&'a H, &'b I), Output = V>,
    Product: for<'a, 'b> Module<(&'a Z, &'b V), Output = W>,
    Down: for<'a, 'b> Module<(&'a W, &'b I), Output = E>,
    for<'a> (&'a E, &'a P, &'a ()): linear::Linear<Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &H) -> O {
        let (indices, probabilities) = self.router.forward(&mut *device, input);
        let gate = self.gate.forward(&mut *device, (input, &indices));
        let gate = self.activation.forward(&mut *device, &gate);
        let up = self.up.forward(&mut *device, (input, &indices));
        let hidden = self.multiply.forward(&mut *device, (&gate, &up));
        let experts = self.down.forward(&mut *device, (&hidden, &indices));
        linear(device, (&experts, &probabilities, &()))
    }
}
