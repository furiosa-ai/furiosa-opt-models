//! Joint attention: two streams' queries, keys and values attend together, then split per stream.

use super::Context;
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Joins projected QKV from two streams, attends jointly and projects each split output.
#[derive(DeviceSend)]
pub struct Joint<LeftQkv, RightQkv, Join, Position, Attend, Split, LeftOutput, RightOutput> {
    pub left: LeftQkv,
    pub right: RightQkv,
    pub join: Join,
    pub position: Position,
    pub attend: Attend,
    pub split: Split,
    pub outputs: (LeftOutput, RightOutput),
}

impl<
    'e,
    X,
    Y,
    C: Copy,
    Left,
    Right,
    J,
    P,
    A,
    B,
    L,
    R,
    O,
    LeftQkv,
    RightQkv,
    Join,
    Position,
    Attend,
    Split,
    LeftOutput,
    RightOutput,
> Module<(&(X, Y), &'e Context<C, (), ()>)>
    for Joint<LeftQkv, RightQkv, Join, Position, Attend, Split, LeftOutput, RightOutput>
where
    LeftQkv: for<'x> Module<&'x X, Output = Left>,
    RightQkv: for<'x> Module<&'x Y, Output = Right>,
    Join: for<'a, 'b> Module<(&'a Left, &'b Right), Output = J>,
    Position: Module<(J, C), Output = P>,
    Attend: for<'x> Module<&'x P, Output = O>,
    Split: for<'x> Module<&'x O, Output = (A, B)>,
    LeftOutput: for<'x> Module<&'x A, Output = L>,
    RightOutput: for<'x> Module<&'x B, Output = R>,
{
    type Output = (L, R);

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), env): (&(X, Y), &'e Context<C, (), ()>),
    ) -> Self::Output {
        let left = self.left.forward(&mut *device, left);
        let right = self.right.forward(&mut *device, right);
        let joined = self.join.forward(&mut *device, (&left, &right));
        let positioned = self.position.forward(&mut *device, (joined, env.positions));
        let attended = self.attend.forward(&mut *device, &positioned);
        let (left, right) = self.split.forward(&mut *device, &attended);
        let left = self.outputs.0.forward(&mut *device, &left);
        let right = self.outputs.1.forward(device, &right);
        (left, right)
    }
}

impl<
    'e,
    X,
    Y,
    C: Copy,
    Left,
    Right,
    J,
    P,
    A,
    B,
    L,
    R,
    O,
    LeftQkv,
    RightQkv,
    Join,
    Position,
    Attend,
    Split,
    LeftOutput,
    RightOutput,
> Module<(&(X, Y), &'e Context<C, (), ()>, &mut ())>
    for Joint<LeftQkv, RightQkv, Join, Position, Attend, Split, LeftOutput, RightOutput>
where
    Self: Module<(&(X, Y), &'e Context<C, (), ()>), Output = (L, R)>,
{
    type Output = (L, R);

    fn forward(
        &self,
        device: &mut Device,
        (input, env, _): (&(X, Y), &'e Context<C, (), ()>, &mut ()),
    ) -> Self::Output {
        self.forward(device, (input, env))
    }
}
