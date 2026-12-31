//! A norm of rows in data memory on either unit: a row whole in its slice, or in parts across slices.

use crate::functional::On;
use crate::functional::normalization::RmsNorm;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::Packets;
use crate::primitives::reduce::{Along, Everywhere, SliceReduce};
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::Parameter;
use crate::tensor::layout::Flat;
use crate::tensor::scalar::F32;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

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
    S: M,
    Rows: M + 'static,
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
                |x| x.narrow().square(),
                |sum| {
                    sum.div(const { Width::SIZE as f32 })
                        .pad()
                        .plus(const { F32::<EPSILON>::share(1) })
                },
            ),
            rows.view(),
        );
        Held::<_, _, _, _, Rows, _>(rows).divide::<16, T>(device, &squares, |device| {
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
    S: M,
    Rows: M + 'static,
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
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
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
        // SAFETY: as many clusters, each holding the gain its own rows take.
        let gain = unsafe { gain.view().reshape::<X, C, S, m![Width % ({ Part })]>() };
        Held::<_, _, _, _, Rows, _>(rows).normalize::<UNIT, EPSILON>(device, |device| {
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, gain,
            )
        })
    }
}

impl<const EPSILON: usize, D, Width, X, C, S, Rows, Part, GC> RmsNorm
    for (
        &Parts<D, X, C, S, Rows, Width, Part>,
        &DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
        F32<EPSILON>,
    )
where
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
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
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
    T: Borrow<HbmTensor<bf16, X, m![Width]>>,
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (rows, gain, _) = self;
        Held::<_, _, _, _, Rows, _>(rows).normalize::<{ Tu::Main }, EPSILON>(device, |device| {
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
        })
    }
}

/// Rows, `E` of each held in a slice.
struct Held<'a, D: Scalar, X: M, C: M, S: M, Rows: M, E: M>(
    &'a DmTensor<D, X, C, S, m![{ Rows }, { E }]>,
);

impl<D, X: M, C: M, S: M, Rows: M + 'static, E: M + 'static> Held<'_, D, X, C, S, Rows, E>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    /// `rows / sqrt(squares) * gain`, by as many rows at a time as a register holds the factors of.
    #[inline(always)]
    fn divide<const FETCHED: usize, const T: Tu>(
        &self,
        device: &mut Device,
        squares: &RowSquares<X, C, S, Rows>,
        gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, E>,
    ) -> DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>
    where
        Device: AsMut<TuContext<T>>,
    {
        if const { Rows::SIZE == VrfRows::<Rows, E>::SIZE } {
            let inverse = Self::inverse::<Rows>(device, squares.view());
            let gain = gain(device);
            return map(
            device,
            Map::<DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>, Eights<Rows, E, FETCHED>, T>::on(
                |x| x.narrow().mul(&inverse).mul1(&gain).widen(),
            ),
            self.0.view(),
        );
        }
        type Tiles<R, E> = m![({ Symbol<Flat<R>> }) / ({ Symbol<VrfRows<R, E>> })];
        type Step<R, E> = m![({ Symbol<Flat<R>> }) % ({ Symbol<VrfRows<R, E>> })];
        type Chunks<R, E, Kept> = m![{ Tiles<R, E> }, { Step<R, E> }, { Kept }];
        type Chunk<R, E, Kept> =
            m![{ Tiles<R, E> } = 1 # ({ Tiles<R, E> }), { Step<R, E> }, { Kept }];
        type Place<R, E> = m![{ Tiles<R, E> } = 1 #{!} ({ Tiles<R, E> }), { Step<R, E> }, { E }];
        let gain = gain(device);
        let mut output: DmTensor<bf16, X, C, S, Chunks<Rows, E, E>> = DmTensor::new();
        // SAFETY: a tile's rows are its chunks' in order.
        let (rows, squares) = (
            unsafe { self.0.view().reshape::<X, C, S, Chunks<Rows, E, E>>() },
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
            let inverse = Self::inverse::<Step<Rows, E>>(device, squares);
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
    #[inline(always)]
    fn inverse<R: M>(
        device: &mut Device,
        squares: DmTensorView<'_, f32, X, C, S, m![{ R }, 1 # 8]>,
    ) -> VrfTensor<f32, X, C, S, m![{ R }, 1 # 8]> {
        map(device, Map::<VrfTensor<f32, X, C, S, m![{ R }, 1 # 8]>, Packets<R, m![1 # 8]>, { Tu::Sub }>::on(
        |square| square.first().rsqrt().pad(),
    ), squares)
    }
}

impl<
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
> Held<'_, D, X, C, S, Rows, m![Width % ({ Part })]>
{
    /// Rows held in parts across slices, whose squares the slices sum, times a `gain` read after them.
    #[inline(always)]
    fn normalize<const T: Tu, const EPSILON: usize>(
        &self,
        device: &mut Device,
        gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, m![Width % ({ Part })]>,
    ) -> DmTensor<bf16, X, C, S, m![{ Rows }, Width % ({ Part })]>
    where
        Device: AsMut<TuContext<T>>,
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
                        .plus(const { F32::<EPSILON>::share(<m![Width / ({ Part })] as M>::SIZE) })
                },
            ),
            self.0.view(),
        );
        // SAFETY: every slice of a group holds the same reduced square.
        let squares: RowSquares<X, C, S, Rows> = unsafe { squares.reshape() };
        self.divide::<8, T>(device, &squares, gain)
    }
}
