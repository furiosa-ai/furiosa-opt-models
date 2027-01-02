//! Convert tensor elements while preserving their logical row and feature axes.

use super::{Batch, BatchMut, Cast, Extent, Flat, Rows, Width, Window};
use crate::primitives::order::Packets;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::{hbm, layout, prelude::*, scalar::Float, view};

/// How the flattened elements move: fetched as wide as `D` packs them.
type Order<D, E> = Packets<
    m![{ Symbol<Flat<E>> } / 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } / ({ Symbol<layout::Packet<D>> })],
    m![{ Symbol<Flat<E>> } % ({ Symbol<layout::Packet<D>> })],
>;

/// A tile that holds `D` is itself.
impl<D: Scalar, P: M, C: M, S: M, E: M> Cast<DmTensor<D, P, C, S, E>> for DmTensor<D, P, C, S, E> {
    #[inline(always)]
    fn forward(self, _: &mut Device) -> DmTensor<D, P, C, S, E> {
        self
    }
}

macro_rules! rounds {
    ($($In:ty => $Out:ty),*) => {$(
        /// Every element of a tile converted.
        impl<P: M, C: M, S: M, E: Cells> Cast<DmTensor<$Out, P, C, S, E>>
            for DmTensor<$In, P, C, S, E>
        {
            #[inline(always)]
            fn forward(self, device: &mut Device) -> DmTensor<$Out, P, C, S, E> {
                let input = view::flatten(self.view());
                let output = map(
                    device,
                    Map::<DmTensor<$Out, P, C, S, m![{ Symbol<Flat<E>> }]>, Order<$In, E>>::cast(),
                    input,
                );
                view::unflatten(output)
            }
        }
    )*};
}

rounds!(f8e4m3 => bf16, bf16 => f8e4m3, f32 => bf16);

/// Every element converted to `Out`, in the slices and order of the input.
impl<In: Float, Out: Float, P: M, C: M, S: M, E: Cells> Cast<DmTensor<Out, P, C, S, E>>
    for &DmTensor<In, P, C, S, E>
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> DmTensor<Out, P, C, S, E> {
        let input = self;
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        let input = view::flatten(input.view());
        let output = map(
            device,
            Map::<DmTensor<Out, P, C, S, m![{ Symbol<Flat<E>> }]>, Order<In, E>>::on(|x| x),
            input,
        );
        view::unflatten(output)
    }
}

/// Every element of an HBM tensor converted from `In` to `Out` over bounded windows.
impl<In: Float, Out: Float, S: Cells, Chips: M> Cast<HbmTensor<Out, Chips, S>>
    for &HbmTensor<In, Chips, S>
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<Out, Chips, S> {
        let input = self;
        let mut result = hbm::<Out, Chips, m![{ Width<S> }]>();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let chunk = contramap::<Rows<In, S, Chips>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>, _>(
                    view::relabel::<HbmTensorView<_, Chips, m![{ Width<S> }]>, _>(input.view()),
                    index,
                ),
            );
            let out: Rows<Out, S, Chips> = map(
                &mut *device,
                Map::<Rows<Out, S, Chips>>::on(|x| x),
                chunk.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    out.view(),
                    view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>, _>(
                        result.view_mut(),
                        index,
                    ),
                ),
            );
        }
        view::relabel(result)
    }
}
