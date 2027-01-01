//! Convert tensor elements while preserving their logical row and feature axes.

use super::{Cast, Flat};
use crate::primitives::order::Packets;
use crate::primitives::{Map, map};
use crate::tensor::{layout, prelude::*, scalar::Float, view};

/// How the flattened elements move: fetched as wide as `D` packs them.
type Order<D, E> = Packets<
    m![{ Symbol<Flat<E>> } / 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } / ({ Symbol<layout::Packet<D>> })],
    m![{ Symbol<Flat<E>> } % ({ Symbol<layout::Packet<D>> })],
>;

/// A tile that holds `D` is itself.
impl<D: Scalar, X: M, C: M, S: M, E: M> Cast<DmTensor<D, X, C, S, E>> for DmTensor<D, X, C, S, E> {
    #[inline(always)]
    fn forward(self, _: &mut Device) -> DmTensor<D, X, C, S, E> {
        self
    }
}

macro_rules! rounds {
    ($($In:ty => $Out:ty),*) => {$(
        /// Every element of a tile converted.
        impl<X: M, C: M, S: M, E: M + 'static> Cast<DmTensor<$Out, X, C, S, E>>
            for DmTensor<$In, X, C, S, E>
        {
            #[inline(always)]
            fn forward(self, device: &mut Device) -> DmTensor<$Out, X, C, S, E> {
                let input = view::flatten(self.view());
                let output = map(
                    device,
                    Map::<DmTensor<$Out, X, C, S, m![{ Symbol<Flat<E>> }]>, Order<$In, E>>::cast(),
                    input,
                );
                view::unflatten(output)
            }
        }
    )*};
}

rounds!(f8e4m3 => bf16, bf16 => f8e4m3, f32 => bf16);

/// Every element converted to `Out`, in the slices and order of the input.
impl<In: Float, Out: Float, X: M, C: M, S: M, E: M + 'static> Cast<DmTensor<Out, X, C, S, E>>
    for &DmTensor<In, X, C, S, E>
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> DmTensor<Out, X, C, S, E> {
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
