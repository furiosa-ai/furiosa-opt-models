//! Ways a residual merges its branch output back into the input: a projected shortcut, a gate or
//! a scale.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Adds the branch output to a projection of the input.
#[derive(DeviceSend, Transfer)]
pub struct Shortcut<Project, Add>(pub Project, pub Add);

impl<X, Y, Z, O, Project, Add> Module<(&X, &Y)> for Shortcut<Project, Add>
where
    Project: for<'x> Module<&'x X, Output = Z>,
    Add: for<'z, 'y> Module<(&'z Z, &'y Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, branch): (&X, &Y)) -> O {
        let shortcut = self.0.forward(&mut *device, input);
        self.1.forward(device, (&shortcut, branch))
    }
}

/// Adds the branch output, masked to the live rows and scaled by the activated gate, to the input.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Gated<Weight, Activation, Mask, Add> {
    pub gate: Weight,
    pub activation: Activation,
    pub mask: Mask,
    pub add: Add,
}

/// The live rows the mask keeps accompany the residual and branch inputs.
impl<'e, X, Y, R, Weight, G, Activation, Mask, Add> Module<(&X, &Y, &'e R)>
    for Gated<Weight, Activation, Mask, Add>
where
    Activation: for<'w> Module<&'w Weight, Output = G>,
    Mask: for<'y> Module<(&'y Y, &'e R), Output = Y>,
    Add: for<'x, 'y, 'g> Module<(&'x X, &'y Y, &'g G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (input, branch, rows): (&X, &Y, &'e R)) -> X {
        let branch = self.mask.forward(&mut *device, (branch, rows));
        let gate = self.activation.forward(&mut *device, &self.gate);
        self.add.forward(device, (input, &branch, &gate))
    }
}

/// Adds the branch output, scaled by the activated weight, to the input.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Weighted<Weight, Activation, Add> {
    pub weight: Weight,
    pub activation: Activation,
    pub add: Add,
}

impl<X, Y, Weight, G, Activation, Add> Module<(&X, &Y)> for Weighted<Weight, Activation, Add>
where
    Activation: for<'w> Module<&'w Weight, Output = G>,
    Add: for<'x, 'y, 'g> Module<(&'x X, &'y Y, &'g G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (input, branch): (&X, &Y)) -> X {
        let gate = self.activation.forward(&mut *device, &self.weight);
        self.add.forward(device, (input, branch, &gate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    /// Each module records itself in the log it holds, so a test reads the order of the calls.
    struct Scale<'t>(i32, &'t RefCell<Vec<i32>>);

    impl Module<&i32> for Scale<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            input * self.0
        }
    }

    struct Mask<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32)> for Mask<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, rows): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push(10);
            input * rows
        }
    }

    struct Add<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32, &i32)> for Add<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, branch, gate): (&i32, &i32, &i32)) -> i32 {
            self.0.borrow_mut().push(20);
            input + branch * gate
        }
    }

    /// Row masking precedes gate activation, and both apply only to the residual branch.
    #[test]
    fn masks_branch_before_gate() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let normalized = Scale(2, trace).forward(&mut *device, &7);
        let branch = Scale(3, trace).forward(&mut *device, &normalized);
        let merge = Gated {
            gate: 1,
            activation: Scale(2, trace),
            mask: Mask(trace),
            add: Add(trace),
        };
        let output = merge.forward(device, (&7, &branch, &3));
        assert_eq!(output, 259);
        assert_eq!(*trace.borrow(), [2, 3, 10, 2, 20]);
    }
}
