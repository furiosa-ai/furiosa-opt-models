//! A norm of rows in data memory on either unit: a row whole in its slice, or in parts across slices.

use crate::functional::On;
use crate::functional::normalization::RmsNorm;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::{Along, SliceReduce};
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::scalar::{F32, Readable};
use crate::tensor::{Parameter, dm, layout::Flat, prelude::*, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// `Rows` rows, a `Part` of each in a slice, and `Rows` rows whole.
pub(crate) type Parts<D, X, C, S, Rows, Width, Part> =
    DmTensor<D, X, C, S, m![{ Rows }, Width % ({ Part })]>;
pub(crate) type Wholes<X, C, S, Rows, Width> = DmTensor<bf16, X, C, S, m![{ Rows }, Width]>;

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

/// Each row over its root mean square, times `gain`, every row whole in a slice beside the whole gain.
impl<const T: Tu, const EPSILON: usize, Width, X, C, S, Rows> RmsNorm
    for On<
        T,
        (
            &Wholes<X, C, S, Rows, Width>,
            &DmTensor<bf16, X, C, S, m![Width]>,
            F32<EPSILON>,
        ),
    >
where
    Device: AsMut<TuContext<T>>,
    Width: AxisName,
    X: M,
    C: M,
    S: Cells,
    Rows: Cells,
{
    type Output = DmTensor<bf16, X, C, S, m![{ Rows }, Width]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let On((rows, gain, _)) = self;
        let squares = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                RowSquares<X, C, S, Rows>,
                Along<Width, Eights<Rows, m![Width], 16>, Rows>,
                T,
            >::on(
                |x| x.fours().square(),
                |sum| {
                    sum.div(const { Width::SIZE as f32 })
                        .pad()
                        .plus(const { F32::<EPSILON>::share(1) })
                },
            ),
            rows.view(),
        );
        VrfRows::<Rows, m![Width]>::divide::<16, T, _, _, _, _>(device, rows, &squares, |device| {
            type Eights<Width> = Packets<
                m![Width / 8],
                m![Width % 8],
                m![Width % 8],
                m![Width / 16],
                m![Width % 16],
            >;
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, Eights<Width>, _>(
                device,
                gain.view(),
            )
        })
    }
}

impl<const EPSILON: usize, Width, X, C, S, Rows> RmsNorm
    for (
        &Wholes<X, C, S, Rows, Width>,
        &DmTensor<bf16, X, C, S, m![Width]>,
        F32<EPSILON>,
    )
where
    Width: AxisName,
    X: M,
    C: M,
    S: Cells,
    Rows: Cells,
{
    type Output = DmTensor<bf16, X, C, S, m![{ Rows }, Width]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        On::<{ Tu::Main }, _>(self).execute(device)
    }
}

/// Each row over its root mean square, times `gain`, on `UNIT`: a `Part` of every row lies in each
/// slice, with that part of the gain in as many clusters.
impl<const UNIT: Tu, const EPSILON: usize, D, Width, X, C, S, Rows, Part, GC> RmsNorm
    for On<
        UNIT,
        (
            &Parts<D, X, C, S, Rows, Width, Part>,
            &DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
            F32<EPSILON>,
        ),
    >
where
    Device: AsMut<TuContext<UNIT>>,
    D: Readable,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: Cells,
    Part: Count + 'static,
    GC: M,
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let On((rows, gain, _)) = self;
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "a norm's gain lies in as many clusters as its rows"
            );
        }
        let gain =
            view::relabel::<DmTensorView<_, X, C, S, m![Width % ({ Part })]>, _>(gain.view());
        VrfRows::<Rows, m![Width % ({ Part })]>::normalize::<UNIT, EPSILON, _, _, _, _>(
            device,
            rows,
            |device| {
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, gain,
                )
            },
        )
    }
}

impl<const EPSILON: usize, D, Width, X, C, S, Rows, Part, GC> RmsNorm
    for (
        &Parts<D, X, C, S, Rows, Width, Part>,
        &DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
        F32<EPSILON>,
    )
where
    D: Readable,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: Cells,
    Part: Count + 'static,
    GC: M,
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        On::<{ Tu::Main }, _>(self).execute(device)
    }
}

/// The gain a model keeps in HBM is written in the slices each time a norm reads it.
impl<const EPSILON: usize, D, Width, X, C, S, Rows, Part, T> RmsNorm
    for (
        &Parts<D, X, C, S, Rows, Width, Part>,
        &Parameter<m![Width], X, T>,
        F32<EPSILON>,
    )
where
    D: Readable,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: Cells,
    Part: Count + 'static,
    T: Borrow<HbmTensor<bf16, X, m![Width]>>,
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (rows, gain, _) = self;
        VrfRows::<Rows, m![Width % ({ Part })]>::normalize::<{ Tu::Main }, EPSILON, _, _, _, _>(
            device,
            rows,
            |device| {
                let gain = contramap::<
                    DmTensor<bf16, X, C, S, m![Width % ({ Part })]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(&mut *device, gain.tensor());
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    gain.view(),
                )
            },
        )
    }
}

impl<Rows: Cells, E: Cells> VrfRows<Rows, E> {
    /// `rows / sqrt(squares) * gain`, by as many rows at a time as a register holds the factors of.
    #[inline(always)]
    fn divide<const FETCHED: usize, const T: Tu, D: Readable, X: M, C: M, S: Cells>(
        device: &mut Device,
        rows: &DmTensor<D, X, C, S, m![{ Rows }, { E }]>,
        squares: &RowSquares<X, C, S, Rows>,
        gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, E>,
    ) -> DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>
    where
        Device: AsMut<TuContext<T>>,
    {
        if const { Rows::SIZE == Self::SIZE } {
            let inverse = Self::inverse::<Rows, _, _, _>(device, squares.view());
            let gain = gain(device);
            return map(
            device,
            Map::<DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>, Eights<Rows, E, FETCHED>, T>::fours(
                |x| x.mul(&inverse).mul1(&gain),
            ),
            rows.view(),
        );
        }
        type Tiles<R, E> = m![({ Symbol<Flat<R>> }) / ({ Symbol<VrfRows<R, E>> })];
        type Step<R, E> = m![({ Symbol<Flat<R>> }) % ({ Symbol<VrfRows<R, E>> })];
        type Chunks<R, E, Kept> = m![{ Tiles<R, E> }, { Step<R, E> }, { Kept }];
        type Chunk<R, E, Kept> =
            m![{ Tiles<R, E> } = 1 # ({ Tiles<R, E> }), { Step<R, E> }, { Kept }];
        type Place<R, E> = m![{ Tiles<R, E> } = 1 #{!} ({ Tiles<R, E> }), { Step<R, E> }, { E }];
        let gain = gain(device);
        let mut output: DmTensor<bf16, X, C, S, Chunks<Rows, E, E>> = dm();
        let (rows, squares) = (
            view::relabel::<DmTensorView<_, X, C, S, Chunks<Rows, E, E>>, _>(rows.view()),
            view::relabel::<DmTensorView<_, X, C, S, Chunks<Rows, E, m![1 # 8]>>, _>(
                squares.view(),
            ),
        );
        #[unroll]
        for chunk in 0..const { Rows::SIZE / Self::SIZE } {
            let squares = view::tile::<Tiles<Rows, E>, 1, Chunk<Rows, E, m![1 # 8]>, _>(
                squares.clone(),
                chunk,
            )
            .unpad::<m![{ Step<Rows, E> }, 1 # 8]>();
            let rows = view::tile::<Tiles<Rows, E>, 1, Chunk<Rows, E, E>, _>(rows.clone(), chunk)
                .unpad::<m![{ Step<Rows, E> }, { E }]>();
            let inverse = Self::inverse::<Step<Rows, E>, _, _, _>(device, squares);
            let place =
                view::tile::<Tiles<Rows, E>, 1, Place<Rows, E>, _>(output.view_mut(), chunk);
            map(device, Map::<DmTensor<bf16, X, C, S, Place<Rows, E>>, Eights<Step<Rows, E>, E, FETCHED>, T>::fours(
            |x| x.mul(&inverse).mul1(&gain),
        ), (rows, place));
        }
        view::relabel(output)
    }

    /// `1 / sqrt(square)` of each row, in the registers of the slices that hold a part of it.
    #[inline(always)]
    fn inverse<R: M, X: M, C: M, S: M>(
        device: &mut Device,
        squares: DmTensorView<'_, f32, X, C, S, m![{ R }, 1 # 8]>,
    ) -> VrfTensor<f32, X, C, S, m![{ R }, 1 # 8]> {
        map(device, Map::<VrfTensor<f32, X, C, S, m![{ R }, 1 # 8]>, Packets<R, m![1 # 8]>, { Tu::Sub }>::on(
        |square| square.first().rsqrt().pad(),
    ), squares)
    }
}

impl<Rows: Cells, Width: AxisName, Part: Count + 'static> VrfRows<Rows, m![Width % ({ Part })]> {
    /// Rows held in parts across slices, whose squares the slices sum, times a `gain` read after them.
    #[inline(always)]
    fn normalize<const T: Tu, const EPSILON: usize, D, X, C, S>(
        device: &mut Device,
        rows: &Parts<D, X, C, S, Rows, Width, Part>,
        gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, m![Width % ({ Part })]>,
    ) -> Parts<bf16, X, C, S, Rows, Width, Part>
    where
        Device: AsMut<TuContext<T>>,
        D: Readable,
        X: M,
        C: M,
        S: SliceReduce<Width, Part>,
    {
        const { S::NO_COPIES };
        type Order<Rows, Width, Part> = Eights<Rows, m![Width % ({ Part })], 8>;
        let squares = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                RowSquares<X, C, S::Reduced, Rows>,
                Along<Width, Order<Rows, Width, Part>, Rows, m![1 # 8], true>,
                T,
            >::on(
                |x| x.fours().square(),
                |sum| {
                    sum.div(const { Width::SIZE as f32 })
                        .pad()
                        .plus(const { F32::<EPSILON>::share(<m![Width / ({ Part })] as M>::SIZE) })
                },
            ),
            rows.view(),
        );
        let squares: RowSquares<X, C, S, Rows> = view::relabel(squares);
        Self::divide::<8, T, _, _, _, _>(device, rows, &squares, gain)
    }
}
