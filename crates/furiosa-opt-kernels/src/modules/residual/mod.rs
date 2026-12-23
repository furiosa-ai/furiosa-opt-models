//! Residual connections distinguished by normalization placement and summed branches.

use crate::Module;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
pub use merge::{Gated, Scaled, Shortcut};

mod merge;

/// `x + branch(norm(x))`; state belongs to the branch, weights to the modules.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Norm, Branch, Add))]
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

impl<X, Y, Z, O, AddEnv, Norm, Branch, Add> Module<(&X, AddEnv)> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    Branch: for<'y> Module<&'y Y, Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z, AddEnv), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, add_env): (&X, AddEnv)) -> O {
        let normalized = self.0.forward(&mut *device, input);
        let branch = self.1.forward(&mut *device, &normalized);
        self.2.forward(device, (input, &branch, add_env))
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
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Branch, Add))]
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

/// Lends the merge the outputs of its parts, such as a pair of modules over a pair of inputs.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Parts, Merge))]
pub struct Sum<Parts, Merge>(pub Parts, pub Merge);

impl<A, B, Y, Z, O, Parts, Merge> Module<(A, B)> for Sum<Parts, Merge>
where
    Parts: Module<(A, B), Output = (Y, Z)>,
    Merge: for<'y> Module<(&'y Y, &'y Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: (A, B)) -> O {
        let outputs = self.0.forward(&mut *device, input);
        self.1.forward(device, (&outputs.0, &outputs.1))
    }
}

/// The state holds the parts' slot.
impl<'s, X, Y, Z, O, PartsState, Parts, Merge, Env> Module<(X, Env, &'s mut PartsState)>
    for Sum<Parts, Merge>
where
    Parts: Module<(X, Env, &'s mut PartsState), Output = (Y, Z)>,
    Merge: for<'y> Module<(&'y Y, &'y Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, parts): (X, Env, &'s mut PartsState)) -> O {
        let outputs = self.0.forward(&mut *device, (input, env, parts));
        self.1.forward(device, (&outputs.0, &outputs.1))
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

    struct Difference<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32)> for Difference<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (first, second): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push(0);
            first - second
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

    /// A sum runs its parts before the merge, which reads their outputs in part order.
    #[test]
    fn merges_parts_in_order() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let graph = Sum((Scale(2, trace), Scale(3, trace)), Difference(trace));
        let output = graph.forward(device, (&7, &7));
        assert_eq!(output, -7);
        assert_eq!(*trace.borrow(), [2, 3, 0]);
    }
}
