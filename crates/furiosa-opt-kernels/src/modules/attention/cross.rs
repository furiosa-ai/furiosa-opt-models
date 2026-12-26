//! Cross-attention: queries projected from the input attend over keys and values from a source.

use super::{Attention, Source, Stored};
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Projects the input and applies this call's positions to the projection.
#[derive(DeviceSend)]
pub struct PositionedProjection<Projection, Position> {
    pub projection: Projection,
    pub position: Position,
}

impl<'x, 'p, X, P, Y, Z, Projection, Position> Module<&(&'x X, &'p P)>
    for PositionedProjection<Projection, Position>
where
    Projection: for<'t> Module<&'t X, Output = Y>,
    Position: for<'a, 'b> Module<(&'a Y, &'b P), Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, positions): &(&'x X, &'p P)) -> Z {
        let projected = self.projection.forward(&mut *device, input);
        self.position.forward(device, (&projected, positions))
    }
}

/// Projects keys and values and positions only the keys.
#[derive(DeviceSend)]
pub struct PositionedKeyValue<Projection, Position> {
    pub projection: Projection,
    pub position: Position,
}

impl<X, P, K, V, R, Projection, Position> Module<&(X, P)>
    for PositionedKeyValue<Projection, Position>
where
    Projection: for<'x> Module<&'x X, Output = (K, V)>,
    Position: for<'a, 'b> Module<(&'a K, &'b P), Output = R>,
{
    type Output = (R, V);

    fn forward(&self, device: &mut Device, (input, positions): &(X, P)) -> Self::Output {
        let (key, value) = self.projection.forward(&mut *device, input);
        let key = self.position.forward(device, (&key, positions));
        (key, value)
    }
}

/// Cross attention whose queries take this call's positions; stored source keys keep their own.
#[derive(DeviceSend)]
pub struct PositionedCross<Attention>(pub Attention);

/// The env holds the query positions, then the cross attention's env; the state is the cross
/// attention's.
impl<'e, X, P, E, S, O, Attention> Module<(&X, (&'e P, E), S)> for PositionedCross<Attention>
where
    Attention: for<'x, 'q> Module<(&'q (&'x X, &'e P), E, S), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, env), state): (&X, (&'e P, E), S),
    ) -> O {
        self.0.forward(device, (&(input, positions), env, state))
    }
}

/// Attention whose queries come from the input and keys and values from stored source memory: its
/// projection projects only the queries.
pub type Cross<Q, K, W, R, A, P> = Attention<Q, Stored<K, W, R>, A, P>;

/// A source attention reads the source rows and what its attend reads beside them from the env.
impl<'x, 'e, X, E, C, S, Qkv, Projection, Attend, Project, Out> Module<(&'x X, (&'e E, C), S)>
    for Attention<Qkv, Source<Projection>, Attend, Project>
where
    Self: Module<(((&'x X, (&'e E, C)), ()), S), Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (input, env, state): (&'x X, (&'e E, C), S)) -> Out {
        self.forward(device, (((input, env), ()), state))
    }
}

/// A stored attention reads this call's access of its layer's memory from the env: a write of the
/// source rows or a read, beside what its attend reads, or a borrowed reader its parent reads.
impl<'x, X, E, S, Qkv, Projection, Write, Read, Attend, Project, Out> Module<(&'x X, E, S)>
    for Attention<Qkv, Stored<Projection, Write, Read>, Attend, Project>
where
    Self: Module<(((&'x X, E), ()), S), Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (input, env, state): (&'x X, E, S)) -> Out {
        self.forward(device, (((input, env), ()), state))
    }
}
