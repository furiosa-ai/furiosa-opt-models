//! A norm of rows in data memory on either unit: a row whole in its slice, or in parts across slices.

use crate::functional::normalization::RmsNorm;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::{Along, SliceReduce};
use crate::primitives::{Map, Reduce, Transport, Unit, contramap, map, reduce};
use crate::tensor::scalar::{F32, Readable};
use crate::tensor::{Parameter, dm, layout::Flat, prelude::*, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// `R` rows, a `Part` of each in a slice, and `R` rows whole.
pub(crate) type Parts<D, P, C, S, R, Width, Part> =
    DmTensor<D, P, C, S, m![{ R }, Width % ({ Part })]>;
pub(crate) type Wholes<P, C, S, R, Width> = DmTensor<bf16, P, C, S, m![{ R }, Width]>;

/// As many of a tile's rows as a register holds the factors of, beside a gain of `Part` features.
#[derive(Clone, Debug)]
struct VrfRows<R, Part>(PhantomData<(R, Part)>);

impl<R: M + 'static, Part: M + 'static> AxisName for VrfRows<R, Part> {
    const NAME: Ident = Ident::new("VrfRows");
    const SIZE: usize = {
        let mut step = R::SIZE;
        while step * 32 + Part::SIZE * 4 + 1024 > VRF || !R::SIZE.is_multiple_of(step) {
            step /= 2;
            assert!(step > 0, "single row inverse and gain exceed VRF");
        }
        step
    };
}

/// Each of `R`' values `E`, eight at a time and `FETCHED` a fetch.
type Eights<R, E, const FETCHED: usize> = Packets<
    m![{ R }, { E } / 8],
    m![{ E } % 8],
    m![{ E } % 8],
    m![{ R }, { E } / { FETCHED }],
    m![{ E } % { FETCHED }],
>;
/// Each row's mean square.
type RowSquares<P, C, S, R> = DmTensor<f32, P, C, S, m![{ R }, 1 # 8]>;

/// Each row over its root mean square, times `gain`, every row whole in a slice beside the whole gain.
impl<const T: Tu, const EPSILON: usize, Width, P, C, S, R> RmsNorm
    for (
        Unit<T>,
        (
            &Wholes<P, C, S, R, Width>,
            &DmTensor<bf16, P, C, S, m![Width]>,
            F32<EPSILON>,
        ),
    )
where
    Device: AsMut<TuContext<T>>,
    Width: AxisName,
    P: M,
    C: M,
    S: Cells,
    R: Cells,
{
    type Output = DmTensor<bf16, P, C, S, m![{ R }, Width]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (_, (rows, gain, _)) = self;
        let squares = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                RowSquares<P, C, S, R>,
                Along<Width, Eights<R, m![Width], 16>, R>,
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
        VrfRows::<R, m![Width]>::divide::<16, T, _, _, _, _>(device, rows, &squares, |device| {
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

impl<const EPSILON: usize, Width, P, C, S, R> RmsNorm
    for (
        &Wholes<P, C, S, R, Width>,
        &DmTensor<bf16, P, C, S, m![Width]>,
        F32<EPSILON>,
    )
where
    Width: AxisName,
    P: M,
    C: M,
    S: Cells,
    R: Cells,
{
    type Output = DmTensor<bf16, P, C, S, m![{ R }, Width]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        (Unit::<{ Tu::Main }>, self).forward(device)
    }
}

/// Each row over its root mean square, times `gain`, on `UNIT`: a `Part` of every row lies in each
/// slice, with that part of the gain in as many clusters.
impl<const UNIT: Tu, const EPSILON: usize, D, Width, P, C, S, R, Part, GC> RmsNorm
    for (
        Unit<UNIT>,
        (
            &Parts<D, P, C, S, R, Width, Part>,
            &DmTensor<bf16, P, GC, S, m![Width % ({ Part })]>,
            F32<EPSILON>,
        ),
    )
where
    Device: AsMut<TuContext<UNIT>>,
    D: Readable,
    Width: AxisName,
    P: M,
    C: M,
    S: SliceReduce<Width, Part>,
    R: Cells,
    Part: Count + 'static,
    GC: M,
{
    type Output = Parts<bf16, P, C, S, R, Width, Part>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (_, (rows, gain, _)) = self;
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "a norm's gain lies in as many clusters as its rows"
            );
        }
        let gain =
            view::relabel::<DmTensorView<_, P, C, S, m![Width % ({ Part })]>, _>(gain.view());
        VrfRows::<R, m![Width % ({ Part })]>::normalize::<UNIT, EPSILON, _, _, _, _>(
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

impl<const EPSILON: usize, D, Width, P, C, S, R, Part, GC> RmsNorm
    for (
        &Parts<D, P, C, S, R, Width, Part>,
        &DmTensor<bf16, P, GC, S, m![Width % ({ Part })]>,
        F32<EPSILON>,
    )
where
    D: Readable,
    Width: AxisName,
    P: M,
    C: M,
    S: SliceReduce<Width, Part>,
    R: Cells,
    Part: Count + 'static,
    GC: M,
{
    type Output = Parts<bf16, P, C, S, R, Width, Part>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        (Unit::<{ Tu::Main }>, self).forward(device)
    }
}

/// The gain a model keeps in HBM is written in the slices each time a norm reads it.
impl<const EPSILON: usize, D, Width, P, C, S, R, Part, T> RmsNorm
    for (
        &Parts<D, P, C, S, R, Width, Part>,
        &Parameter<m![Width], P, T>,
        F32<EPSILON>,
    )
where
    D: Readable,
    Width: AxisName,
    P: M,
    C: M,
    S: SliceReduce<Width, Part>,
    R: Cells,
    Part: Count + 'static,
    T: Borrow<HbmTensor<bf16, P, m![Width]>>,
{
    type Output = Parts<bf16, P, C, S, R, Width, Part>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (rows, gain, _) = self;
        VrfRows::<R, m![Width % ({ Part })]>::normalize::<{ Tu::Main }, EPSILON, _, _, _, _>(
            device,
            rows,
            |device| {
                let gain = contramap::<
                    DmTensor<bf16, P, C, S, m![Width % ({ Part })]>,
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

/// The gain `SHIFT + w` of weights `w` stored around zero, from data memory.
impl<const EPSILON: usize, const SHIFT: usize, D, Width, P, C, S, R, Part> RmsNorm
    for (
        &Parts<D, P, C, S, R, Width, Part>,
        (
            DmTensorView<'_, bf16, P, C, S, m![Width % ({ Part })]>,
            F32<SHIFT>,
        ),
        F32<EPSILON>,
    )
where
    D: Readable,
    Width: AxisName,
    P: M,
    C: M,
    S: SliceReduce<Width, Part>,
    R: Cells,
    Part: Count + 'static,
{
    type Output = Parts<bf16, P, C, S, R, Width, Part>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (rows, (offset, _), _) = self;
        type OfGain<Width, Part> = Packets<m![Width % ({ Part }) / 8], m![Width % ({ Part }) % 8]>;
        VrfRows::<R, m![Width % ({ Part })]>::normalize::<{ Tu::Main }, EPSILON, _, _, _, _>(
            device,
            rows,
            |device| {
                map(
                    device,
                    Map::<VrfTensor<f32, _, _, _, _>, OfGain<Width, Part>, { Tu::Sub }>::on(|x| {
                        x.fp(|x| x.add(const { f32::from_bits(SHIFT as u32) }))
                    }),
                    offset,
                )
            },
        )
    }
}

impl<R: Cells, E: Cells> VrfRows<R, E> {
    /// `rows / sqrt(squares) * gain`, by as many rows at a time as a register holds the factors of.
    #[inline(always)]
    fn divide<const FETCHED: usize, const T: Tu, D: Readable, P: M, C: M, S: Cells>(
        device: &mut Device,
        rows: &DmTensor<D, P, C, S, m![{ R }, { E }]>,
        squares: &RowSquares<P, C, S, R>,
        gain: impl FnOnce(&mut Device) -> VrfTensor<f32, P, C, S, E>,
    ) -> DmTensor<bf16, P, C, S, m![{ R }, { E }]>
    where
        Device: AsMut<TuContext<T>>,
    {
        if const { R::SIZE == Self::SIZE } {
            let inverse = Self::inverse::<R, _, _, _>(device, squares.view());
            let gain = gain(device);
            return map(
                device,
                Map::<DmTensor<bf16, P, C, S, m![{ R }, { E }]>, Eights<R, E, FETCHED>, T>::fours(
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
        let mut output: DmTensor<bf16, P, C, S, Chunks<R, E, E>> = dm();
        let (rows, squares) = (
            view::relabel::<DmTensorView<_, P, C, S, Chunks<R, E, E>>, _>(rows.view()),
            view::relabel::<DmTensorView<_, P, C, S, Chunks<R, E, m![1 # 8]>>, _>(squares.view()),
        );
        #[unroll]
        for chunk in 0..const { R::SIZE / Self::SIZE } {
            let squares =
                view::tile::<Tiles<R, E>, 1, Chunk<R, E, m![1 # 8]>, _>(squares.clone(), chunk)
                    .unpad::<m![{ Step<R, E> }, 1 # 8]>();
            let rows = view::tile::<Tiles<R, E>, 1, Chunk<R, E, E>, _>(rows.clone(), chunk)
                .unpad::<m![{ Step<R, E> }, { E }]>();
            let inverse = Self::inverse::<Step<R, E>, _, _, _>(device, squares);
            let place = view::tile::<Tiles<R, E>, 1, Place<R, E>, _>(output.view_mut(), chunk);
            map(device, Map::<DmTensor<bf16, P, C, S, Place<R, E>>, Eights<Step<R, E>, E, FETCHED>, T>::fours(
            |x| x.mul(&inverse).mul1(&gain),
        ), (rows, place));
        }
        view::relabel(output)
    }

    /// `1 / sqrt(square)` of each row, in the registers of the slices that hold a part of it.
    #[inline(always)]
    fn inverse<Tile: M, P: M, C: M, S: M>(
        device: &mut Device,
        squares: DmTensorView<'_, f32, P, C, S, m![{ Tile }, 1 # 8]>,
    ) -> VrfTensor<f32, P, C, S, m![{ Tile }, 1 # 8]> {
        map(
            device,
            Map::<
                VrfTensor<f32, P, C, S, m![{ Tile }, 1 # 8]>,
                Packets<Tile, m![1 # 8]>,
                { Tu::Sub },
            >::on(|square| square.first().rsqrt().pad()),
            squares,
        )
    }
}

impl<R: Cells, Width: AxisName, Part: Count + 'static> VrfRows<R, m![Width % ({ Part })]> {
    /// Rows held in parts across slices, whose squares the slices sum, times a `gain` read after them.
    #[inline(always)]
    fn normalize<const T: Tu, const EPSILON: usize, D, P, C, S>(
        device: &mut Device,
        rows: &Parts<D, P, C, S, R, Width, Part>,
        gain: impl FnOnce(&mut Device) -> VrfTensor<f32, P, C, S, m![Width % ({ Part })]>,
    ) -> Parts<bf16, P, C, S, R, Width, Part>
    where
        Device: AsMut<TuContext<T>>,
        D: Readable,
        P: M,
        C: M,
        S: SliceReduce<Width, Part>,
    {
        const { S::NO_COPIES };
        type Order<R, Width, Part> = Eights<R, m![Width % ({ Part })], 8>;
        let squares = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                RowSquares<P, C, S::Reduced, R>,
                Along<Width, Order<R, Width, Part>, R, m![1 # 8], true>,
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
        let squares: RowSquares<P, C, S, R> = view::relabel(squares);
        Self::divide::<8, T, _, _, _, _>(device, rows, &squares, gain)
    }
}
