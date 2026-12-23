//! Generic combinators: they route operands and outputs between child modules and hold no model
//! constants.

use crate::Module;
pub use choice::Either;
pub use collection::{Stacked, View};
use furiosa_opt_std::prelude::Device;
pub use interleave::{Branch, Interleave};
pub(crate) use layers::Collection;
pub use layers::{Layers, Repeat, Rolled, Unrolled};
pub(crate) use order::Order;

impl<A, B, X, Y> Module<(X, Y)> for (A, B)
where
    A: Module<X>,
    B: Module<Y>,
{
    type Output = (A::Output, B::Output);

    fn forward(&self, device: &mut Device, (x, y): (X, Y)) -> Self::Output {
        let x = self.0.forward(&mut *device, x);
        (x, self.1.forward(device, y))
    }
}

impl<'s, A, B, X, Y, AState, BState, Env: Copy> Module<((X, Y), Env, &'s mut (AState, BState))>
    for (A, B)
where
    A: Module<(X, Env, &'s mut AState)>,
    B: Module<(Y, Env, &'s mut BState)>,
{
    type Output = (A::Output, B::Output);

    fn forward(
        &self,
        device: &mut Device,
        ((x, y), env, (first, second)): ((X, Y), Env, &'s mut (AState, BState)),
    ) -> Self::Output {
        let x = self.0.forward(&mut *device, (x, env, first));
        (x, self.1.forward(device, (y, env, second)))
    }
}

impl<'s, A, B, C, X, Y, Z, AState, BState, CState, Env: Copy>
    Module<((X, Y, Z), Env, &'s mut (AState, BState, CState))> for (A, B, C)
where
    A: Module<(X, Env, &'s mut AState)>,
    B: Module<(Y, Env, &'s mut BState)>,
    C: Module<(Z, Env, &'s mut CState)>,
{
    type Output = (A::Output, B::Output, C::Output);

    fn forward(
        &self,
        device: &mut Device,
        ((x, y, z), env, (first, second, third)): (
            (X, Y, Z),
            Env,
            &'s mut (AState, BState, CState),
        ),
    ) -> Self::Output {
        let u = self.0.forward(&mut *device, (x, env, first));
        let v = self.1.forward(&mut *device, (y, env, second));
        (u, v, self.2.forward(device, (z, env, third)))
    }
}

mod choice;

mod layers;

pub mod collection;

mod interleave;

mod order;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    /// A module that multiplies its input and records its factor in the trace its env lends.
    pub(super) struct Scale(pub(super) i32);

    impl Module<(i32, &RefCell<Vec<i32>>, &mut ())> for Scale {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (input, trace, _): (i32, &RefCell<Vec<i32>>, &mut ()),
        ) -> i32 {
            trace.borrow_mut().push(self.0);
            input * self.0
        }
    }

    impl Module<(&i32, &RefCell<Vec<i32>>, &mut ())> for Scale {
        type Output = i32;

        fn forward(
            &self,
            device: &mut Device,
            (input, trace, state): (&i32, &RefCell<Vec<i32>>, &mut ()),
        ) -> i32 {
            self.forward(device, (*input, trace, state))
        }
    }

    /// A step whose state is its history: it appends its input and returns the history's sum.
    pub(super) struct Step;

    impl<E> Module<(i32, E, &mut Vec<i32>)> for Step {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, _, history): (i32, E, &mut Vec<i32>)) -> i32 {
            history.push(input);
            history.iter().sum()
        }
    }

    /// A module that writes its value into the destination its input carries and returns it.
    pub(super) struct Write;

    impl<'x, E> Module<((i32, &'x mut i32), E, &mut ())> for Write {
        type Output = &'x mut i32;

        fn forward(
            &self,
            _: &mut Device,
            ((value, into), _, _): ((i32, &'x mut i32), E, &mut ()),
        ) -> &'x mut i32 {
            *into = value;
            into
        }
    }

    /// A product gives each child its own slot of a state tuple of different kinds, which keeps
    /// what an earlier call left there.
    #[test]
    fn threads_each_childs_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let pair = (Step, Scale(3));
        let mut state = (vec![10], ());
        assert_eq!(pair.forward(device, ((1, 7), trace, &mut state)), (11, 21));
        assert_eq!(state, (vec![10, 1], ()));
    }

    /// A destination in a product's input reaches the child that writes it, and comes back as its
    /// output.
    #[test]
    fn routes_destinations_in_the_input() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let mut output = 0;
        let mut state = (Vec::new(), ());
        let (sum, written) = (Step, Write).forward(device, ((3, (5, &mut output)), (), &mut state));
        assert_eq!((sum, *written), (3, 5));
        assert_eq!(output, 5);
    }
}
