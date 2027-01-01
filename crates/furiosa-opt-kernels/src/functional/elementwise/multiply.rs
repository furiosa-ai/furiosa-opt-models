//! Elementwise products: of two tensors, of a tensor and a scalar, of rows and per-row scalars, and
//! of row indices and the bytes from one row to the next.

use super::{Batch, BatchMut, Extent, Mul, Rows, Slices, Width, Window};
use crate::functional::linear::Groups;
use crate::functional::normalization::{Chunk, Spread};
use crate::primitives::order::Packets;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::layout::{self, BroadcastClusters, BroadcastSlices};
use crate::tensor::scalar::{Float, Packet, Repeated};
use crate::tensor::{hbm, live::Live, prelude::*, view};

/// Elementwise product of two tensors of one shape.
impl<D: Float, S: Cells, Chips: M> Mul for (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>) {
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        Window::<S>::combine::<_, true, Chips>(device, left, right)
    }
}

/// Every element multiplied by the one factor.
impl<F: M, Chips: M + 'static, D: Float, S: Cells> Mul
    for (&HbmTensor<D, Chips, S>, Repeated<&HbmTensor<f32, Chips, F>>)
{
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, Repeated(factor)) = self;
        let mut result = hbm::<D, Chips, m![{ Width<S> }]>();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let input = contramap::<Rows<D, S, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>, _>(
                    view::relabel::<HbmTensorView<_, Chips, m![{ Width<S> }]>, _>(input.view()),
                    index,
                ),
            );
            let scale = contramap::<
                DmTensor<f32, Chips, m![1 # 2], Slices<S>, m![1 # 8]>,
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
                ZipWith::<Rows<f32, S, Chips>>::on(|x, scale| x.mul(scale)),
                (input.view(), &scale),
            );
            let output = map(&mut *device, Map::<Rows<D, S, Chips>>::round(), output);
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
        }
        view::relabel(result)
    }
}

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
impl<W: AxisName, R: AxisName, Chips: M + 'static> Mul
    for (&Live<Spread<W, R, Chips>, R>, &Live<Spread<W, R, Chips>, R>)
{
    type Output = Live<Spread<W, R, Chips>, R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        let value = zip_with(
        device,
        ZipWith::<Spread<W, R, Chips>, Interleave<m![R], m![W % ({ Symbol<Chunk<W>> }) / 8]>>::on(
            |pair| pair.zip_mul(),
        ),
        (left.value().view(), right.value().view()),
    );
        left.with(value)
    }
}

/// A row index times a stride, in every element of a packet.
impl<Chips: M> Mul for (&HbmTensor<i32, Chips, m![1]>, i32) {
    type Output = Packet<i32, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (index, stride) = self;
        let packed = contramap::<HbmTensor<i32, Chips, m![1 # 8]>, { Transport::Tdma }, (), _>(
            device, index,
        );
        let index = contramap::<Packet<i32, Chips>, { Transport::Tdma }, (), _>(device, &packed);
        map(
            device,
            Map::<Packet<i32, Chips>, Packets<m![1], m![1 # 8]>>::words(|index| index.mul(stride)),
            index.view(),
        )
    }
}

/// Each row's index times a stride, a packet of eight per row group.
impl<R: AxisName, Chips: M> Mul for (&HbmTensor<i32, Chips, layout::Packets<R>>, i32) {
    type Output = DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, layout::Packets<R>>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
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
