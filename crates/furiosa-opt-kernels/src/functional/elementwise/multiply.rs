//! Elementwise products: of two tensors, of a tensor and a scalar, of rows and per-row scalars, and
//! of row indices and the bytes from one row to the next.

use super::{BatchMut, Extent, Mul, Rows, Slices, Width, Window};
use crate::functional::linear::Groups;
use crate::functional::normalization::{Chunk, Spread};
use crate::primitives::order::Packets;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::layout::{self, BroadcastClusters, BroadcastSlices};
use crate::tensor::scalar::{F32, Float, Packet, Repeated};
use crate::tensor::{hbm, live::Live, prelude::*, view};

/// Elementwise product of two tensors of one shape.
impl<D: Float, S: Cells, P: M> Mul for (&HbmTensor<D, P, S>, &HbmTensor<D, P, S>) {
    type Output = HbmTensor<D, P, S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        Window::<S>::combine::<_, true, P>(device, left, right)
    }
}

/// Every element multiplied by the one factor.
impl<F: M, P: M + 'static, D: Float, S: Cells> Mul
    for (&HbmTensor<D, P, S>, Repeated<&HbmTensor<f32, P, F>>)
{
    type Output = HbmTensor<D, P, S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, Repeated(factor)) = self;
        let mut result = hbm::<D, P, m![{ Width<S> }]>();
        Window::<S>::each(|index| {
            let input = Window::<S>::load(device, input, index);
            let scale = contramap::<
                DmTensor<f32, P, m![1 # 2], Slices<S>, m![1 # 8]>,
                { Transport::Tdma },
                (),
                _,
            >(device, factor);
            let scale = contramap::<
                VrfTensor<f32, _, _, _, m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, scale.view());
            let output = zip_with(
                &mut *device,
                ZipWith::<Rows<f32, S, P>>::on(|x, scale| x.mul(scale)),
                (input.view(), &scale),
            );
            let output = map(&mut *device, Map::<Rows<D, S, P>>::round(), output);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    output.view(),
                    view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>, _>(
                        result.view_mut(),
                        index,
                    ),
                ),
            );
        });
        view::relabel(result)
    }
}

/// Elementwise `x * VAL` over an FP32 `[R, W]` tensor.
impl<R: AxisName, W: AxisName, C: M, const VAL: usize> Mul
    for (&HbmTensor<f32, C, m![R, W]>, F32<VAL>)
{
    type Output = HbmTensor<f32, C, m![R, W]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        #[derive(Clone, Debug)]
        struct Pad8<W>(core::marker::PhantomData<W>);
        impl<W: AxisName> AxisName for Pad8<W> {
            const NAME: Ident = Ident::new("Pad8");
            const SIZE: usize = W::SIZE.next_multiple_of(8);
        }
        const { assert!(R::SIZE <= 256) };
        type P8<W> = Symbol<Pad8<W>>;
        type RowTile<R, W, C> = DmTensor<f32, C, BroadcastClusters, m![R # 256], m![W]>;
        type PaddedTile<R, W, C> =
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![W # ({ P8<W> })]>;
        let (x, val) = self;
        let factor = f32::from(val);
        let x_dm = contramap::<RowTile<R, W, C>, { Transport::Tdma }, (), _>(&mut *device, x);
        let out = map(
            &mut *device,
            Map::<PaddedTile<R, W, C>>::on(|v| v.mul(factor)),
            view::pad::<m![W # ({ P8<W> })], _>(x_dm.view()),
        );
        let mut res: HbmTensor<f32, C, m![R, W]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (out.view().unpad::<m![W]>(), res.view_mut()),
        );
        res
    }
}

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
impl<W: AxisName, R: AxisName, P: M + 'static> Mul
    for (&Live<Spread<W, R, P>, R>, &Live<Spread<W, R, P>, R>)
{
    type Output = Live<Spread<W, R, P>, R>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        let value = zip_with(
            device,
            ZipWith::<Spread<W, R, P>, Interleave<m![R], m![W % ({ Symbol<Chunk<W>> }) / 8]>>::on(
                |pair| pair.zip_mul(),
            ),
            (left.value().view(), right.value().view()),
        );
        left.with(value)
    }
}

/// A row index times a stride, in every element of a packet.
impl<P: M> Mul for (&HbmTensor<i32, P, m![1]>, i32) {
    type Output = Packet<i32, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (index, stride) = self;
        let packed =
            contramap::<HbmTensor<i32, P, m![1 # 8]>, { Transport::Tdma }, (), _>(device, index);
        let index = contramap::<Packet<i32, P>, { Transport::Tdma }, (), _>(device, &packed);
        map(
            device,
            Map::<Packet<i32, P>, Packets<m![1], m![1 # 8]>>::words(|index| index.mul(stride)),
            index.view(),
        )
    }
}

/// Each row's index times a stride, a packet of eight per row group.
impl<R: AxisName, P: M> Mul for (&HbmTensor<i32, P, layout::Packets<R>>, i32) {
    type Output = DmTensor<i32, P, BroadcastClusters, BroadcastSlices, layout::Packets<R>>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (indices, stride) = self;
        let indices = contramap::<Self::Output, { Transport::Tdma }, (), _>(device, indices);
        map(
            device,
            Map::<
                Self::Output,
                Packets<m![{ Groups<R> }], m![{ layout::RowGroups<R>::Lanes } # 8]>,
            >::words(|index| index.mul(stride)),
            indices.view(),
        )
    }
}
