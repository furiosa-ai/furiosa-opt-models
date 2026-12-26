//! U-Net skip blocks: down stages keep their features and up stages join them back, newest first.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Retains the input and first output while two blocks produce the down-stage output.
#[derive(DeviceSend)]
pub struct Down<First, Second>(pub First, pub Second);

/// The state holds each block's slot.
impl<'s, 'x, X, Y, Z, FirstState, SecondState, First, Second, Env: Copy>
    Module<(&'x X, Env, &'s mut (FirstState, SecondState))> for Down<First, Second>
where
    First: Module<(&'x X, Env, &'s mut FirstState), Output = Y>,
    Second: for<'y> Module<(&'y Y, Env, &'s mut SecondState), Output = Z>,
{
    type Output = (Z, (Y, &'x X));

    fn forward(
        &self,
        device: &mut Device,
        (input, env, (first, second)): (&'x X, Env, &'s mut (FirstState, SecondState)),
    ) -> Self::Output {
        let hidden = self.0.forward(&mut *device, (input, env, first));
        let output = self.1.forward(device, (&hidden, env, second));
        (output, (hidden, input))
    }
}

/// Joins three retained features to successive blocks, newest feature first.
#[derive(DeviceSend)]
pub struct Up<First, Second, Third, Join> {
    pub layers: (First, Second, Third),
    pub join: Join,
}

/// The input is the hidden value beside the down stage's output and retained features; the state
/// holds each block's slot.
impl<
    's,
    'x,
    'y,
    X,
    Y,
    Z,
    I,
    A,
    B,
    C,
    U,
    V,
    O,
    FirstState,
    SecondState,
    ThirdState,
    First,
    Second,
    Third,
    Join,
    Env: Copy,
>
    Module<(
        (I, (&'y Z, (Y, &'x X))),
        Env,
        &'s mut (FirstState, SecondState, ThirdState),
    )> for Up<First, Second, Third, Join>
where
    Join: for<'a, 'b> Module<(&'a I, &'b Z), Output = A>
        + for<'a, 'b> Module<(&'a U, &'b Y), Output = B>
        + for<'a, 'b> Module<(&'a V, &'b X), Output = C>,
    First: for<'a> Module<(&'a A, Env, &'s mut FirstState), Output = U>,
    Second: for<'a> Module<(&'a B, Env, &'s mut SecondState), Output = V>,
    Third: for<'a> Module<(&'a C, Env, &'s mut ThirdState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, (last, (previous, input))), env, (first, second, third)): (
            (I, (&'y Z, (Y, &'x X))),
            Env,
            &'s mut (FirstState, SecondState, ThirdState),
        ),
    ) -> O {
        let hidden = self.join.forward(&mut *device, (&hidden, last));
        let hidden = self.layers.0.forward(&mut *device, (&hidden, env, first));
        let hidden = self.join.forward(&mut *device, (&hidden, &previous));
        let hidden = self.layers.1.forward(&mut *device, (&hidden, env, second));
        let hidden = self.join.forward(&mut *device, (&hidden, input));
        self.layers.2.forward(device, (&hidden, env, third))
    }
}

#[cfg(test)]
mod tests {
    use super::super::UNet;
    use super::*;
    use crate::Module;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    /// A block that scales its input and adds the condition and its slot's offset.
    struct Affine(i32);

    impl<E> Module<(&i32, (&i32, E), &mut i32)> for Affine {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (input, (condition, _), offset): (&i32, (&i32, E), &mut i32),
        ) -> i32 {
            input * self.0 + condition + *offset
        }
    }

    struct Join;

    impl Module<(&i32, &i32)> for Join {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, skip): (&i32, &i32)) -> i32 {
            hidden * 10 + skip
        }
    }

    /// U-Net stages consume retained features in reverse order with their own weights and slots.
    #[test]
    fn consumes_reverse_skips() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let model = UNet {
            down: Down(Affine(2), Affine(3)),
            middle: Affine(4),
            up: Up {
                layers: (Affine(5), Affine(6), Affine(7)),
                join: Join,
            },
        };
        let output = model.forward(device, (&1, (&2, ()), &mut ((3, 4), 5, (6, 7, 8))));
        assert_eq!(output, 24_754_187);
    }
}
