//! The gated MLP: `down(activation(gate(x)) * up(x))`, three linears around an activation and a
//! product.

use crate::Module;
use crate::tensor::{memory::Transfer, prelude::*};

/// Computes `down(activation(gate(x)) * up(x))`; the linears are its checkpoint's `gate_proj`,
/// `up_proj` and `down_proj`.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Glu<Gate, Activation, Up, Multiply, Down> {
    pub gate_proj: Gate,
    #[transfer(flatten)]
    pub activation: Activation,
    pub up_proj: Up,
    #[transfer(flatten)]
    pub multiply: Multiply,
    pub down_proj: Down,
}

impl<'x, X, G, A, U, P, O, Gate, Activation, Up, Multiply, Down> Module<&'x X>
    for Glu<Gate, Activation, Up, Multiply, Down>
where
    Gate: Module<&'x X, Output = G>,
    Activation: for<'g> Module<&'g G, Output = A>,
    Up: Module<&'x X, Output = U>,
    Multiply: for<'y> Module<(&'y A, &'y U), Output = P>,
    Down: for<'p> Module<&'p P, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> O {
        let gate = self.gate_proj.forward(&mut *device, input);
        let gate = self.activation.forward(&mut *device, &gate);
        let up = self.up_proj.forward(&mut *device, input);
        let prod = self.multiply.forward(&mut *device, (&gate, &up));
        self.down_proj.forward(device, &prod)
    }
}
