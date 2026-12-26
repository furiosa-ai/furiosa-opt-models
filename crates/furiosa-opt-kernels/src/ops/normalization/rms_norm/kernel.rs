//! A norm of rows in data memory on either unit: a row whole in its slice, or in parts across slices.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    gain::{IntraGain, Learned},
    pass::{Lanes, Root, Scale, Squares},
};
use crate::ops::pointwise::Flat;
use crate::specialize::VRF;
use crate::tensor::map::{ConstMapping, SizeOf};

/// The slices a norm over `Width` in `Part` chunks reduces across.
pub trait SliceReduce<Width: AxisName, Part: Count>: M {
    /// `Self` with the feature slices replaced by copies of their reduced value.
    type Reduced: M;
    /// Refuses slices that hold copies of a row, which a reduction would add too: pad them instead.
    const NO_COPIES: ();
}

type Copies<S> = Resize<Broadcast<256>, Symbol<SizeOf<S>>>;

impl<Width: AxisName, Part: Count + 'static> SliceReduce<Width, Part>
    for Stride<Symbol<Width>, Part>
{
    type Reduced = Copies<Self>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count> SliceReduce<Width, Part>
    for Padding<Stride<Symbol<Width>, Part>, Broadcast<256>>
{
    type Reduced = Broadcast<256>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count, Outer: ConstMapping, Inner: SliceReduce<Width, Part>>
    SliceReduce<Width, Part> for Pair<Outer, Inner>
{
    type Reduced = Pair<Outer, Inner::Reduced>;
    const NO_COPIES: () = {
        assert!(
            !Outer::MAP.has_copies(),
            "a slice reduction adds the copies of a row"
        );
        Inner::NO_COPIES
    };
}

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

/// A pass over `Rows`, each `Time` packets of `Packet`, narrowed to `Narrow` packets of `Half` and
/// fetched in `FetchTime` packets of `FetchPacket`.
type RowLanes<Rows, Time, Packet, Narrow, Half, FetchTime, FetchPacket> = Lanes<
    m![{ Rows }, { Time }],
    Packet,
    m![{ Rows }, { Narrow }],
    Half,
    m![{ Rows }, { FetchTime }],
    FetchPacket,
>;
type PartLanes<Width, Rows, Part> = RowLanes<
    Rows,
    m![Width % ({ Part }) / 8],
    m![Width % 8],
    m![Width % ({ Part }) / 8, Width % 8 / 4 % 2],
    m![Width % 4],
    m![Width % ({ Part }) / 8],
    m![Width % 8],
>;
type WholeLanes<Width, Rows> = RowLanes<
    Rows,
    m![Width / 8],
    m![Width % 8],
    m![Width / 4],
    m![Width % 4],
    m![Width / 16],
    m![Width % 16],
>;
/// Each row's mean square.
type RowSquares<X, C, S, Rows> = DmTensor<f32, X, C, S, m![{ Rows }, 1 # 8]>;

/// `rows / sqrt(squares) * gain`, by as many rows at a time as a register holds the factors of.
#[inline]
fn divide<const U: Tu, D, X, C, S, Rows, E, Time, Packet, Narrow, Half, FetchTime, FetchPacket>(
    device: &mut Device,
    unit: impl Fn(&mut Device) -> &mut TuContext<U>,
    rows: &DmTensor<D, X, C, S, m![{ Rows }, { E }]>,
    squares: &RowSquares<X, C, S, Rows>,
    gain: impl FnOnce(&mut Device) -> VrfTensor<f32, X, C, S, E>,
) -> DmTensor<bf16, X, C, S, m![{ Rows }, { E }]>
where
    D: MaterializableScalar + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
    E: M + 'static,
    Time: M,
    Packet: M,
    Narrow: M,
    Half: M,
    FetchTime: M,
    FetchPacket: M,
{
    if const { Rows::SIZE == VrfRows::<Rows, E>::SIZE } {
        let inverse: VrfTensor<f32, X, C, S, m![{ Rows }, 1 # 8]> =
            Root::<Rows, m![1 # 8]>::of(&mut device.sub, squares.view(), |square| square).to_vrf();
        let gain = gain(device);
        return Scale::<RowLanes<Rows, Time, Packet, Narrow, Half, FetchTime, FetchPacket>>::of(
            unit(device),
            rows.view(),
            &inverse,
            &gain,
        )
        .commit();
    }
    type Tiles<R, E> = m![({ Symbol<Flat<R>> }) / ({ Symbol<VrfRows<R, E>> })];
    type Step<R, E> = m![({ Symbol<Flat<R>> }) % ({ Symbol<VrfRows<R, E>> })];
    type Chunks<R, E, Kept> = m![{ Tiles<R, E> }, { Step<R, E> }, { Kept }];
    type Chunk<R, E, Kept> = m![{ Tiles<R, E> } = 1 # ({ Tiles<R, E> }), { Step<R, E> }, { Kept }];
    let gain = gain(device);
    let mut output: DmTensor<bf16, X, C, S, Chunks<Rows, E, E>> = DmTensor::new();
    // SAFETY: a tile's rows are its chunks' in order.
    let (rows, squares) = unsafe {
        (
            rows.view().reshape::<X, C, S, Chunks<Rows, E, E>>(),
            squares
                .view()
                .reshape::<X, C, S, Chunks<Rows, E, m![1 # 8]>>(),
        )
    };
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
        let inverse: VrfTensor<f32, X, C, S, m![{ Step<Rows, E> }, 1 # 8]> =
            Root::<Step<Rows, E>, m![1 # 8]>::of(&mut device.sub, squares, |square| square)
                .to_vrf();
        let place = output.view_mut().tile::<Tiles<Rows, E>, 1, m![
            { Tiles<Rows, E> } = 1 #{!} ({ Tiles<Rows, E> }),
            { Step<Rows, E> },
            { E }
        ]>(chunk);
        Scale::<RowLanes<Step<Rows, E>, Time, Packet, Narrow, Half, FetchTime, FetchPacket>>::of(
            unit(device),
            rows,
            &inverse,
            &gain,
        )
        .commit_view(place);
    }
    // SAFETY: the inverse of the split above.
    unsafe { output.reshape() }
}

/// Rows held in parts across slices, whose squares the slices sum.
#[inline]
pub(super) fn by_part<const U: Tu, const EPSILON: usize, D, Width, X, C, S, Rows, Part>(
    device: &mut Device,
    unit: impl Fn(&mut Device) -> &mut TuContext<U>,
    rows: &DmTensor<D, X, C, S, m![{ Rows }, Width % ({ Part })]>,
    gain: &impl Learned<Width, X, C, S, Part>,
) -> DmTensor<bf16, X, C, S, m![{ Rows }, Width % ({ Part })]>
where
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
{
    const { S::NO_COPIES };
    let squares: RowSquares<X, C, S::Reduced, Rows> =
        Squares::<PartLanes<Width, Rows, Part>, Width, Rows, m![Width / ({ Part })], EPSILON>::of(
            unit(device),
            rows.view(),
        )
        .vector_inter_slice_reduce::<S::Reduced, Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every slice of a group holds the same reduced square.
    let squares: RowSquares<X, C, S, Rows> = unsafe { squares.reshape() };
    divide::<
        U,
        _,
        _,
        _,
        _,
        Rows,
        _,
        m![Width % ({ Part }) / 8],
        m![Width % 8],
        m![Width % ({ Part }) / 8, Width % 8 / 4 % 2],
        m![Width % 4],
        m![Width % ({ Part }) / 8],
        m![Width % 8],
    >(device, unit, rows, &squares, |device| gain.lanes(device))
}

/// Rows each whole in a slice.
#[inline]
pub(super) fn whole<const U: Tu, const EPSILON: usize, Width, X, C, S, Rows>(
    device: &mut Device,
    unit: impl Fn(&mut Device) -> &mut TuContext<U>,
    rows: &DmTensor<bf16, X, C, S, m![{ Rows }, Width]>,
    gain: &impl IntraGain<Width, X, C, S>,
) -> DmTensor<bf16, X, C, S, m![{ Rows }, Width]>
where
    Width: AxisName,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
{
    let squares: RowSquares<X, C, S, Rows> =
        Squares::<WholeLanes<Width, Rows>, Width, Rows, m![1], EPSILON>::of(
            unit(device),
            rows.view(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    divide::<
        U,
        _,
        _,
        _,
        _,
        Rows,
        _,
        m![Width / 8],
        m![Width % 8],
        m![Width / 4],
        m![Width % 4],
        m![Width / 16],
        m![Width % 16],
    >(device, unit, rows, &squares, |device| gain.lanes(device))
}
