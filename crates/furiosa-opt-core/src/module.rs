//! The `Module` trait every model piece implements, `Op`, the module of device and input alone, and
//! `Begin`, the input of a module's first phase.

use furiosa_opt_std::prelude::{Device, DmTensor, M, Scalar, unroll};

// --8<-- [start:module]
/// A parameterized computation on the device, over the call's shared reader, the state it borrows
/// and its input operands.
pub trait Module<I, E, S> {
    /// Result of the computation for this input type.
    type Output;

    /// Computes the output from the reader, the state and the input.
    fn forward(&self, device: &mut Device, env: E, state: S, input: I) -> Self::Output;
}

/// An op: a leaf operation of `ops/`, made of VISA code and other ops; it reads no env and holds
/// no state. A generic wrapper module declares `!Op`; the blanket impl below otherwise overlaps it.
pub trait Op<I> {
    /// Result of the computation for this input type.
    type Output;

    /// Computes the output from the input.
    fn forward(&self, device: &mut Device, input: I) -> Self::Output;
}

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub struct Begin<T>(pub T);

/// Every op is a module: it ignores the env and holds the empty state.
impl<T: Op<I>, I, E> Module<I, E, &mut ()> for T {
    type Output = T::Output;

    fn forward(&self, device: &mut Device, _: E, _: &mut (), input: I) -> T::Output {
        Op::forward(self, device, input)
    }
}
// --8<-- [end:module]

impl<I, E, S, M: Module<I, E, S> + ?Sized> Module<I, E, S> for &M {
    type Output = M::Output;

    fn forward(&self, device: &mut Device, env: E, state: S, input: I) -> Self::Output {
        (**self).forward(device, env, state, input)
    }
}

/// A borrowed op is a module, not an op.
impl<I, T: ?Sized> !Op<I> for &T {}

/// The unit module never reads a borrowed input, so a composition can take `()` for an absent part.
impl<X: ?Sized, E, S> !Module<&X, E, S> for () {}

/// Nor is it an op on one, which the blanket impl would make such a module.
impl<X: ?Sized> !Op<&X> for () {}

/// Nor does it read a pair of operands.
impl<X, Y, E, S> !Module<(X, Y), E, S> for () {}

/// Nor is it an op on one.
impl<X, Y> !Op<(X, Y)> for () {}

/// No work: a host's boundary where no other module issues.
impl<E> Module<&mut (), E, &mut ()> for () {
    type Output = ();

    fn forward(&self, _: &mut Device, _: E, _: &mut (), _: &mut ()) {}
}

/// An absent module writes nothing before its first boundary.
impl Op<Begin<()>> for () {
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<()>) {}
}

/// An absent module leaves a data-memory tensor unchanged.
impl<T: Scalar, Chip: M, C: M, P: M, R: M> Op<DmTensor<T, Chip, C, P, R>> for () {
    type Output = DmTensor<T, Chip, C, P, R>;

    fn forward(&self, _: &mut Device, rows: DmTensor<T, Chip, C, P, R>) -> Self::Output {
        rows
    }
}

impl<'s, A, B, X, Y, AState, BState, Env: Copy> Module<(X, Y), Env, &'s mut (AState, BState)>
    for (A, B)
where
    A: Module<X, Env, &'s mut AState>,
    B: Module<Y, Env, &'s mut BState>,
{
    type Output = (A::Output, B::Output);

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (first, second): &'s mut (AState, BState),
        (x, y): (X, Y),
    ) -> Self::Output {
        let x = self.0.forward(&mut *device, env, first, x);
        (x, self.1.forward(device, env, second, y))
    }
}

impl<'s, A, B, C, X, Y, Z, AState, BState, CState, Env: Copy>
    Module<(X, Y, Z), Env, &'s mut (AState, BState, CState)> for (A, B, C)
where
    A: Module<X, Env, &'s mut AState>,
    B: Module<Y, Env, &'s mut BState>,
    C: Module<Z, Env, &'s mut CState>,
{
    type Output = (A::Output, B::Output, C::Output);

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (first, second, third): &'s mut (AState, BState, CState),
        (x, y, z): (X, Y, Z),
    ) -> Self::Output {
        let u = self.0.forward(&mut *device, env, first, x);
        let v = self.1.forward(&mut *device, env, second, y);
        (u, v, self.2.forward(device, env, third, z))
    }
}

/// Apply each layer in order with its own state slot, unrolled.
impl<'s, X, LayerState, L, const N: usize, Env: Copy> Module<X, Env, &'s mut [LayerState; N]>
    for [L; N]
where
    L: Module<X, Env, &'s mut LayerState, Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: &'s mut [LayerState; N],
        mut hidden: X,
    ) -> X {
        if N > 0 {
            #[unroll]
            for (layer, slot) in self.iter().zip(state.iter_mut()) {
                hidden = layer.forward(&mut *device, env, slot, hidden);
            }
        }
        hidden
    }
}
