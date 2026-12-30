//! A norm of rows in data memory on either unit: a row whole in its slice, or in parts across slices.

use super::gain::whole_lanes;
use super::share;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::layout::Flat;
use crate::primitives::order::Packets;
use crate::primitives::reduce::{Along, Everywhere, SliceReduce};
use crate::primitives::{Map, Reduce, map, reduce};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// As many of a tile's rows as a register holds the factors of, beside a gain of `Part` features.
#[derive(Clone, Debug)]
struct VrfRows<Rows, Part>(PhantomData<(Rows, Part)>);

impl<Rows: M + 'static, Part: M + 'static> AxisName for VrfRows<Rows, Part> {
    const NAME: Ident = Ident::new("VrfRows");
    const SIZE: usize = {
        let mut step = Rows::SIZE;
        while step * 32 + Part::SIZE * 4 + 1024 > VRF || !Rows::SIZE.is_multiple_of(step) {
            step /= 2;
            assert!(step > 0, "single row inverse and gain exceed VRF");
        }
        step
    };
}

/// Each of `Rows`' values `E`, eight at a time and `FETCHED` a fetch.
type Eights<Rows, E, const FETCHED: usize> = Packets<
    m![{ Rows }, { E } / 8],
    m![{ E } % 8],
    m![{ E } % 8],
    m![{ Rows }, { E } / { FETCHED }],
    m![{ E } % { FETCHED }],
>;
/// Each row's mean square.
type RowSquares<X, C, S, Rows> = DmTensor<f32, X, C, S, m![{ Rows }, 1 # 8]>;

/// `rows / sqrt(squares) * gain`, by as many rows at a time as a register holds the factors of.
#[inline]
fn divide<const FETCHED: usize, const T: Tu, D, X, C, S, Rows, E>(
    device: &mut Device,
    rows: &DmTensor<D, X, C, S, m![{ Rows }, { E }]>,
    squares: &RowSquares<X, C, S, Rows>,
    gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, E>,
) -> DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>
where
    Device: AsMut<TuContext<T>>,
    D: MaterializableScalar + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
    E: M + 'static,
{
    if const { Rows::SIZE == VrfRows::<Rows, E>::SIZE } {
        let inverse = inverse::<X, C, S, Rows>(device, squares.view());
        let gain = gain(device);
        return map(
            device,
            Map::<DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>, Eights<Rows, E, FETCHED>, T>::on(
                |x| x.narrow().mul(&inverse).mul1(&gain).widen(),
            ),
            rows.view(),
        );
    }
    type Tiles<R, E> = m![({ Symbol<Flat<R>> }) / ({ Symbol<VrfRows<R, E>> })];
    type Step<R, E> = m![({ Symbol<Flat<R>> }) % ({ Symbol<VrfRows<R, E>> })];
    type Chunks<R, E, Kept> = m![{ Tiles<R, E> }, { Step<R, E> }, { Kept }];
    type Chunk<R, E, Kept> = m![{ Tiles<R, E> } = 1 # ({ Tiles<R, E> }), { Step<R, E> }, { Kept }];
    type Place<R, E> = m![{ Tiles<R, E> } = 1 #{!} ({ Tiles<R, E> }), { Step<R, E> }, { E }];
    let gain = gain(device);
    let mut output: DmTensor<bf16, X, C, S, Chunks<Rows, E, E>> = DmTensor::new();
    // SAFETY: a tile's rows are its chunks' in order.
    let (rows, squares) = (
        unsafe { rows.view().reshape::<X, C, S, Chunks<Rows, E, E>>() },
        unsafe {
            squares
                .view()
                .reshape::<X, C, S, Chunks<Rows, E, m![1 # 8]>>()
        },
    );
    #[unroll]
    for chunk in 0..const { Rows::SIZE / VrfRows::<Rows, E>::SIZE } {
        let squares = squares
            .clone()
            .tile::<Tiles<Rows, E>, 1, Chunk<Rows, E, m![1 # 8]>>(chunk)
            .unpad::<m![{ Step<Rows, E> }, 1 # 8]>();
        let rows = rows
            .clone()
            .tile::<Tiles<Rows, E>, 1, Chunk<Rows, E, E>>(chunk)
            .unpad::<m![{ Step<Rows, E> }, { E }]>();
        let inverse = inverse::<X, C, S, Step<Rows, E>>(device, squares);
        let place = output
            .view_mut()
            .tile::<Tiles<Rows, E>, 1, Place<Rows, E>>(chunk);
        map(device, Map::<DmTensor<bf16, X, C, S, Place<Rows, E>>, Eights<Step<Rows, E>, E, FETCHED>, T>::on(
            |x| x.narrow().mul(&inverse).mul1(&gain).widen(),
        ), (rows, place));
    }
    // SAFETY: the inverse of the split above.
    unsafe { output.reshape() }
}

/// `1 / sqrt(square)` of each row, in the registers of the slices that hold a part of it.
fn inverse<X: M, C: M, S: M, Rows: M>(
    device: &mut Device,
    squares: DmTensorView<'_, f32, X, C, S, m![{ Rows }, 1 # 8]>,
) -> VrfTensor<f32, X, C, S, m![{ Rows }, 1 # 8]> {
    map(device, Map::<VrfTensor<f32, X, C, S, m![{ Rows }, 1 # 8]>, Packets<Rows, m![1 # 8]>, { Tu::Sub }>::on(
        |square| square.first().rsqrt().pad(),
    ), squares)
}

/// Rows held in parts across slices, whose squares the slices sum, times a `gain` read after them.
#[inline]
pub(crate) fn by_part<const T: Tu, const EPSILON: usize, D, Width, X, C, S, Rows, Part>(
    device: &mut Device,
    rows: &DmTensor<D, X, C, S, m![{ Rows }, Width % ({ Part })]>,
    gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, m![Width % ({ Part })]>,
) -> DmTensor<bf16, X, C, S, m![{ Rows }, Width % ({ Part })]>
where
    Device: AsMut<TuContext<T>>,
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
{
    const { S::NO_COPIES };
    type Order<Rows, Width, Part> = Eights<Rows, m![Width % ({ Part })], 8>;
    let squares = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            RowSquares<X, C, S::Reduced, Rows>,
            Along<Width, Order<Rows, Width, Part>, Rows, m![1 # 8], Everywhere>,
            T,
        >::on(
            |x| x.narrow().square(),
            |sum| {
                sum.div(const { Width::SIZE as f32 })
                    .pad()
                    .plus(const { share::<EPSILON>(<m![Width / ({ Part })] as M>::SIZE) })
            },
        ),
        rows.view(),
    );
    // SAFETY: every slice of a group holds the same reduced square.
    let squares: RowSquares<X, C, S, Rows> = unsafe { squares.reshape() };
    divide::<8, T, _, _, _, _, Rows, _>(device, rows, &squares, gain)
}

/// Rows each whole in a slice.
#[inline]
pub(crate) fn rms_norm_rows<const T: Tu, const EPSILON: usize, Width, X, C, S, Rows>(
    device: &mut Device,
    rows: &DmTensor<bf16, X, C, S, m![{ Rows }, Width]>,
    gain: &DmTensor<bf16, X, C, S, m![Width]>,
) -> DmTensor<bf16, X, C, S, m![{ Rows }, Width]>
where
    Device: AsMut<TuContext<T>>,
    Width: AxisName,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
{
    let squares = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            RowSquares<X, C, S, Rows>,
            Along<Width, Eights<Rows, m![Width], 16>, Rows>,
            T,
        >::on(
            |x| x.narrow().square(),
            |sum| {
                sum.div(const { Width::SIZE as f32 })
                    .pad()
                    .plus(const { share::<EPSILON>(1) })
            },
        ),
        rows.view(),
    );
    divide::<16, T, _, _, _, _, Rows, _>(device, rows, &squares, |device| whole_lanes(device, gain))
}
