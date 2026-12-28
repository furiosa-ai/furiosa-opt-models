//! The scalars that arithmetic in FP32 reads and rounds to.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::fold::Reduced;
use crate::tensor::mapping::Packet;

/// Values of `D` in eight bytes, the least that data memory writes at once.
#[derive(Clone, Debug)]
pub struct Word<D>(PhantomData<D>);

impl<D: MaterializableScalar> AxisName for Word<D> {
    const NAME: Ident = Ident::new("Word");
    const SIZE: usize = 64 / D::BITS;
}

type Packed<'l, const T: Tu, D, Chips, Cluster, Slice, Rows> = CommitTrimTensor<
    'l,
    { T },
    D,
    Chips,
    Cluster,
    Slice,
    m![{ Rows } / ({ Symbol<Word<D>> })],
    m![{ Rows } % ({ Symbol<Word<D>> })],
>;

/// Scalars widened to FP32 for arithmetic and converted back at the window boundary.
pub trait Float: MaterializableScalar + FetchCast<f32> {
    const ZERO: Self;

    /// `input` rounded to this type, `Elements` in packets of eight.
    fn narrow<Chips: M, Cluster: M, Slice: M, Elements: M>(
        device: &mut Device,
        input: DmTensor<f32, Chips, Cluster, Slice, Elements>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elements> {
        let stream = device
            .main
            .begin(input.view())
            .fetch::<m![{ Elements } / 8], m![{ Elements } % 8]>()
            .collect::<m![{ Elements } / 8], m![{ Elements } % 8]>();
        Self::trim::<_, _, _, _, _, _, _, m![{ Elements } % 8]>(stream).commit()
    }

    fn commit<'l, const T: Tu, Chips: M, Cluster: M, Slice: M, Time: M, Pkt: M, Output: M>(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Output> {
        Self::trim::<_, _, _, _, _, _, _, Pkt>(stream).commit()
    }

    fn commit_view<
        'l,
        'o,
        const T: Tu,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Output: M,
    >(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'o, Self, Chips, Cluster, Slice, Output>,
    ) {
        Self::trim::<_, _, _, _, _, _, _, Pkt>(stream).commit_view(dst);
    }

    /// The values `Kept` of every packet, rounded to this type.
    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim;

    /// Rounded to this type, and turned: `Kept` of the packets of each lane beside each other.
    fn turn<
        'l,
        const T: Tu,
        P,
        Chips: M,
        Cluster: M,
        Slice: M,
        Rows: M,
        Lanes: M,
        Time: M,
        Kept: M,
    >(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, Lanes>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyTranspose;

    /// The first value of every packet, rounded to this type and packed eight bytes together.
    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chips, Cluster, Slice, Rows>
    where
        P: CanApplyCast + CanApplyTranspose;
}

/// A scalar that a pass ends in: a [`Float`], which it rounds its FP32 lanes to, or I32.
pub trait Stored: MaterializableScalar {
    /// What the lanes of the pass hold.
    type Lane: VeScalar + Reduced;

    /// The values `Kept` of every packet.
    fn trim<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: VectorFinalTensor<'l, T, Self::Lane, Chip, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chip, Cluster, Slice, Time, Kept>;

    /// The first value of every packet, packed eight bytes together.
    fn pack<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M>(
        stream: VectorFinalTensor<'l, T, Self::Lane, Chip, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chip, Cluster, Slice, Rows>;
}

impl<D: Float> Stored for D {
    type Lane = f32;

    fn trim<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chip, Cluster, Slice, Time, Kept> {
        <D as Float>::trim(stream)
    }

    fn pack<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M>(
        stream: VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chip, Cluster, Slice, Rows> {
        <D as Float>::pack(stream)
    }
}

impl Stored for i32 {
    type Lane = i32;

    fn trim<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: VectorFinalTensor<'l, T, i32, Chip, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chip, Cluster, Slice, Time, Kept> {
        stream.commit_trim::<Kept>()
    }

    fn pack<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M>(
        stream: VectorFinalTensor<'l, T, i32, Chip, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chip, Cluster, Slice, Rows> {
        stream
            .transpose::<
                m![{ Rows } / ({ Symbol<Word<Self>> })],
                m![{ Rows } % ({ Symbol<Word<Self>> }) # 8],
            >()
            .commit_trim()
    }
}

impl Float for f32 {
    const ZERO: Self = 0.0;

    fn narrow<Chips: M, Cluster: M, Slice: M, Elements: M>(
        _: &mut Device,
        input: DmTensor<f32, Chips, Cluster, Slice, Elements>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elements> {
        input
    }

    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream.commit_trim::<Kept>()
    }

    fn turn<
        'l,
        const T: Tu,
        P,
        Chips: M,
        Cluster: M,
        Slice: M,
        Rows: M,
        Lanes: M,
        Time: M,
        Kept: M,
    >(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, Lanes>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .transpose::<Time, m![{ Kept } # 8]>()
            .commit_trim::<Kept>()
    }

    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chips, Cluster, Slice, Rows>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .transpose::<
                m![{ Rows } / ({ Symbol<Word<Self>> })],
                m![{ Rows } % ({ Symbol<Word<Self>> }) # 8],
            >()
            .commit_trim()
    }
}

impl Float for bf16 {
    const ZERO: Self = bf16::from_bits(0);

    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        cast_trim(stream)
    }

    fn turn<
        'l,
        const T: Tu,
        P,
        Chips: M,
        Cluster: M,
        Slice: M,
        Rows: M,
        Lanes: M,
        Time: M,
        Kept: M,
    >(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, Lanes>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        cast_turn(stream)
    }

    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chips, Cluster, Slice, Rows>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        cast_pack(stream)
    }
}

impl Float for f8e4m3 {
    const ZERO: Self = f8e4m3::from_f32(0.0);

    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        cast_trim(stream)
    }

    fn turn<
        'l,
        const T: Tu,
        P,
        Chips: M,
        Cluster: M,
        Slice: M,
        Rows: M,
        Lanes: M,
        Time: M,
        Kept: M,
    >(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, Lanes>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        cast_turn(stream)
    }

    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> Packed<'l, T, Self, Chips, Cluster, Slice, Rows>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        cast_pack(stream)
    }
}

/// A narrow float format, by the largest finite magnitude its quantizers scale a group to.
pub(crate) trait Finite {
    const LARGEST: f32;
}

impl Finite for f8e4m3 {
    const LARGEST: f32 = 448.0;
}

impl Finite for f4e2m1 {
    const LARGEST: f32 = 6.0;
}

fn cast_trim<
    'l,
    const T: Tu,
    D: MaterializableScalar,
    P: CanApplyCast + CanApplyCommitTrim,
    Chips: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Pkt: M,
    Kept: M,
>(
    stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
) -> CommitTrimTensor<'l, { T }, D, Chips, Cluster, Slice, Time, Kept>
where
    f32: CastEngineCast<D>,
{
    stream
        .cast::<D, m![{ Pkt } # ({ Symbol<Packet<D>> })]>()
        .commit_trim::<Kept>()
}

fn cast_turn<
    'l,
    const T: Tu,
    D: MaterializableScalar,
    P: CanApplyCast + CanApplyTranspose,
    Chips: M,
    Cluster: M,
    Slice: M,
    Rows: M,
    Lanes: M,
    Time: M,
    Kept: M,
>(
    stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, Lanes>,
) -> CommitTrimTensor<'l, { T }, D, Chips, Cluster, Slice, Time, Kept>
where
    f32: CastEngineCast<D>,
{
    stream
        .cast::<D, m![{ Lanes } # ({ Symbol<Packet<D>> })]>()
        .transpose::<Time, m![{ Kept } # ({ Symbol<Packet<D>> })]>()
        .commit_trim::<Kept>()
}

fn cast_pack<
    'l,
    const T: Tu,
    D: MaterializableScalar,
    P: CanApplyCast + CanApplyTranspose,
    Chips: M,
    Cluster: M,
    Slice: M,
    Rows: M,
>(
    stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
) -> Packed<'l, T, D, Chips, Cluster, Slice, Rows>
where
    f32: CastEngineCast<D>,
{
    stream
        .cast::<D, m![1 # ({ Symbol<Packet<D>> })]>()
        .transpose::<
            m![{ Rows } / ({ Symbol<Word<D>> })],
            m![{ Rows } % ({ Symbol<Word<D>> }) # ({ Symbol<Packet<D>> })],
        >()
        .commit_trim()
}
