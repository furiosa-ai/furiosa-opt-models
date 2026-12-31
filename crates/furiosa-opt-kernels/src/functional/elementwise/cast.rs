//! Convert tensor elements while preserving their logical row and feature axes.

use super::{Cast, Flat};
use crate::primitives::order::Packets;
use crate::primitives::{Map, map};
use crate::tensor::{layout, view};
use furiosa_opt_std::prelude::*;

/// How the flattened elements move: fetched as wide as `D` packs them.
type Order<D, E> = Packets<
    m![{ Symbol<Flat<E>> } / 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } / ({ Symbol<layout::Packet<D>> })],
    m![{ Symbol<Flat<E>> } % ({ Symbol<layout::Packet<D>> })],
>;

/// A scalar a data-memory tile converts to `Out`; converting to itself moves nothing.
pub trait CastTo<Out: Scalar>: Scalar {
    fn convert<Chips: M, K: M, S: M, E: M + 'static>(
        device: &mut Device,
        input: DmTensor<Self, Chips, K, S, E>,
    ) -> DmTensor<Out, Chips, K, S, E>;
}

impl<D: Scalar> CastTo<D> for D {
    #[inline(always)]
    fn convert<Chips: M, K: M, S: M, E: M + 'static>(
        _: &mut Device,
        input: DmTensor<D, Chips, K, S, E>,
    ) -> DmTensor<D, Chips, K, S, E> {
        input
    }
}

macro_rules! rounds {
    ($($In:ty => $Out:ty),*) => {$(
        impl CastTo<$Out> for $In {
            #[inline(always)]
            fn convert<Chips: M, K: M, S: M, E: M + 'static>(
                device: &mut Device,
                input: DmTensor<$In, Chips, K, S, E>,
            ) -> DmTensor<$Out, Chips, K, S, E> {
                let input = view::flatten(input.view());
                let output = map(
                    device,
                    Map::<DmTensor<$Out, Chips, K, S, m![{ Symbol<Flat<E>> }]>, Order<$In, E>>::cast(),
                    input,
                );
                view::unflatten(output)
            }
        }
    )*};
}

rounds!(f8e4m3 => bf16, bf16 => f8e4m3, f32 => bf16);

/// Every element converted to `Out`, in the slices and order of the input.
impl<
    In: CommitScalar<Lane = f32> + FetchCast<f32>,
    Out: CommitScalar<Lane = f32> + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
> Cast<DmTensor<Out, X, C, S, E>> for &DmTensor<In, X, C, S, E>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> DmTensor<Out, X, C, S, E> {
        let input = self;
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        let input = view::flatten(input.view());
        let output = map(
            device,
            Map::<DmTensor<Out, X, C, S, m![{ Symbol<Flat<E>> }]>, Order<In, E>>::on(|x| x),
            input,
        );
        view::unflatten(output)
    }
}

/// Every element of a tile converted to `Out`; the tile itself where it holds `Out`.
impl<In: CastTo<Out>, Out: Scalar, X: M, C: M, S: M, E: M + 'static> Cast<DmTensor<Out, X, C, S, E>>
    for DmTensor<In, X, C, S, E>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> DmTensor<Out, X, C, S, E> {
        In::convert(device, self)
    }
}
