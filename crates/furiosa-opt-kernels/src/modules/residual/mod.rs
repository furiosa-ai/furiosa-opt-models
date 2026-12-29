//! Residual connections distinguished by normalization placement.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
pub use merge::{Gated, Shortcut, Weighted};

mod merge;

/// `x + branch(norm(x))`; state belongs to the branch, weights to the modules.
#[derive(DeviceSend, Transfer)]
pub struct Residual<Norm, Branch, Add>(pub Norm, pub Branch, pub Add);

impl<X, Y, Z, O, Norm, Branch, Add> Module<&X> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    Branch: for<'y> Module<&'y Y, Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let normalized = self.0.forward(&mut *device, input);
        let branch = self.1.forward(&mut *device, &normalized);
        self.2.forward(device, (input, &branch))
    }
}

impl<X, Y, Z, O, Ctx, Norm, Branch, Add> Module<(X, Ctx)> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    Branch: for<'y> Module<(&'y Y, Ctx), Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.0.forward(&mut *device, &input);
        let branch = self.1.forward(&mut *device, (&normalized, ctx));
        self.2.forward(device, (&input, &branch))
    }
}

impl<X, Y, Z, O, Env, S, Norm, Branch, Add> Module<(X, Env, S)> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    Branch: for<'y> Module<(&'y Y, Env, S), Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (X, Env, S)) -> O {
        let normalized = self.0.forward(&mut *device, &input);
        let branch = self.1.forward(&mut *device, (&normalized, env, state));
        self.2.forward(device, (&input, &branch))
    }
}

/// `x + branch(x)` without input normalization; state belongs to the branch.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Unnormed<Branch, Add>(pub Branch, pub Add);

impl<X, Y, O, Branch, Add> Module<&X> for Unnormed<Branch, Add>
where
    Branch: for<'x> Module<&'x X, Output = Y>,
    Add: for<'x, 'y> Module<(&'x X, &'y Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let branch = self.0.forward(&mut *device, input);
        self.1.forward(device, (input, &branch))
    }
}

impl<X, Y, O, Ctx, Branch, Add> Module<(X, Ctx)> for Unnormed<Branch, Add>
where
    Branch: for<'x> Module<(&'x X, Ctx), Output = Y>,
    Add: for<'x, 'y> Module<(&'x X, &'y Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let branch = self.0.forward(&mut *device, (&input, ctx));
        self.1.forward(device, (&input, &branch))
    }
}

impl<X, Y, O, Env, S, Branch, Add> Module<(X, Env, S)> for Unnormed<Branch, Add>
where
    Branch: for<'x> Module<(&'x X, Env, S), Output = Y>,
    Add: for<'x, 'y> Module<(&'x X, &'y Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (X, Env, S)) -> O {
        let branch = self.0.forward(&mut *device, (&input, env, state));
        self.1.forward(device, (&input, &branch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Scale<'t>(i32, &'t RefCell<Vec<i32>>);

    impl Module<&i32> for Scale<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            input * self.0
        }
    }

    struct Plus<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32)> for Plus<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, branch): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push(0);
            input + branch
        }
    }

    /// A pre-norm residual retains the original input and evaluates norm, branch, then sum.
    #[test]
    fn preserves_pre_norm_order() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let graph = Residual(Scale(2, trace), Scale(3, trace), Plus(trace));
        let output = graph.forward(device, &7);
        assert_eq!(output, 49);
        assert_eq!(*trace.borrow(), [2, 3, 0]);
    }

    /// A post-norm residual normalizes the sum rather than the branch or original input.
    #[test]
    fn normalizes_residual_sum() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let summed = Unnormed(Scale(3, trace), Plus(trace)).forward(&mut *device, &7);
        let output = Scale(2, trace).forward(device, &summed);
        assert_eq!(output, 56);
        assert_eq!(*trace.borrow(), [3, 0, 2]);
    }
}
