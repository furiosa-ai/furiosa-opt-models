//! Residual connections distinguished by normalization placement and summed branches.

use crate::Module;
use furiosa_opt_std::prelude::*;
pub use merge::{Gated, Scaled, Shortcut};

mod merge;

/// `x + branch(norm(x))`; state belongs to the branch, weights to the modules.
#[derive(DeviceSend)]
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
#[derive(Clone, DeviceSend)]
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

/// Lends the merge the outputs of its parts, such as a pair of modules over a pair of inputs.
#[derive(Clone, DeviceSend)]
pub struct Sum<Parts, Merge>(pub Parts, pub Merge);

impl<X, Y, U, V, O, First, Second, Merge> Module<(X, Y)> for Sum<(First, Second), Merge>
where
    First: Module<X, Output = U>,
    Second: Module<Y, Output = V>,
    Merge: for<'y> Module<(&'y U, &'y V), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (first, second): (X, Y)) -> O {
        let first = self.0.0.forward(&mut *device, first);
        let second = self.0.1.forward(&mut *device, second);
        self.1.forward(device, (&first, &second))
    }
}

/// The state holds the parts' slots.
impl<'s, X, Y, U, V, O, FirstState, SecondState, First, Second, Merge, Env: Copy>
    Module<((X, Y), Env, &'s mut (FirstState, SecondState))> for Sum<(First, Second), Merge>
where
    First: Module<(X, Env, &'s mut FirstState), Output = U>,
    Second: Module<(Y, Env, &'s mut SecondState), Output = V>,
    Merge: for<'y> Module<(&'y U, &'y V), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((first, second), env, (first_state, second_state)): (
            (X, Y),
            Env,
            &'s mut (FirstState, SecondState),
        ),
    ) -> O {
        let first = self.0.0.forward(&mut *device, (first, env, first_state));
        let second = self.0.1.forward(&mut *device, (second, env, second_state));
        self.1.forward(device, (&first, &second))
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
