//! A map that only rounds, to a type its caller is generic over.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Converted, Map};
use crate::primitives::Command;

impl<const T: Tu, Out: CommitScalar, X: M, C: M, S: M, Elem: M>
    Map<DmTensor<Out, X, C, S, Elem>, (), T>
{
    /// Each value of a tensor of [`Out::Lane`](CommitScalar::Lane) rounded to `Out`. It takes the
    /// tensor whole, and is no pass where `Out` is what it already holds; [`cast`](Self::cast)
    /// reads any view, and is always one.
    pub const fn round() -> Map<DmTensor<Out, X, C, S, Elem>, Converted<()>, T> {
        Map((), PhantomData)
    }
}

impl<const T: Tu, Out: CommitScalar, X: M, C: M, S: M, Elem: M>
    Command<DmTensor<Out::Lane, X, C, S, Elem>>
    for Map<DmTensor<Out, X, C, S, Elem>, Converted<()>, T>
where
    Device: AsMut<TuContext<T>>,
{
    type Output = DmTensor<Out, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensor<Out::Lane, X, C, S, Elem>,
    ) -> Self::Output {
        source.round_to(device.tu::<T>())
    }
}
