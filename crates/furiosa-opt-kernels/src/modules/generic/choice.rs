//! A choice between two values or two modules; a module choice is fixed when its parameters load.

use crate::Module;
use furiosa_opt_std::prelude::Device;

/// A choice of value or module; a module choice is fixed when its parameters load.
#[derive(Clone)]
pub enum Either<A, B> {
    /// Selects the first alternative.
    Left(A),
    /// Selects the second alternative.
    Right(B),
}

impl<Args, O, A, B> Module<Args> for Either<A, B>
where
    A: Module<Args, Output = O>,
    B: Module<Args, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        match self {
            Self::Left(module) => module.forward(device, args),
            Self::Right(module) => module.forward(device, args),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Scale(i32);

    impl Module<(i32, &RefCell<Vec<i32>>)> for Scale {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, trace): (i32, &RefCell<Vec<i32>>)) -> i32 {
            trace.borrow_mut().push(self.0);
            input * self.0
        }
    }

    /// An `Either` of modules runs only the matching child and returns its output.
    #[test]
    fn selects_common_output() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let right: Either<Scale, Scale> = Either::Right(Scale(3));
        assert_eq!(right.forward(device, (7, trace)), 21);
        let left: Either<Scale, Scale> = Either::Left(Scale(13));
        assert_eq!(left.forward(device, (2, trace)), 26);
        assert_eq!(*trace.borrow(), [3, 13]);
    }
}
