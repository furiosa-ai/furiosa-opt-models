//! The scalars that arithmetic in FP32 reads and rounds to.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::fold::Reduced;

/// Scalars widened to FP32 for arithmetic and converted back at the window boundary.
pub trait Float: MaterializableScalar + FetchCast<f32> {
    const ZERO: Self;

    /// `input` rounded to this type, `Elements` in packets of eight.
    fn narrow<Chips: M, Cluster: M, Slice: M, Elements: M>(
        device: &mut Device,
        input: DmTensor<f32, Chips, Cluster, Slice, Elements>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elements>;

    fn commit<'l, const T: Tu, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Output>;

    fn commit_view<
        'l,
        'o,
        const T: Tu,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Output: M,
    >(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
        dst: DmTensorViewMut<'o, Self, Chips, Cluster, Slice, Output>,
    );

    /// The values `Kept` of every packet, rounded to this type.
    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim;

    /// The first value of every packet, rounded to this type and packed eight bytes together.
    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chips,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    >
    where
        P: CanApplyCast + CanApplyTranspose;
}

/// A scalar that a pass ends in: a [`Float`], which it rounds its FP32 lanes to, or I32.
pub trait Stored: MaterializableScalar {
    /// What the lanes of the pass hold.
    type Lane: VeScalar + Reduced;

    /// The values `Kept` of every packet.
    fn trim<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: VectorFinalTensor<'l, T, Self::Lane, Chip, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chip, Cluster, Slice, Time, Kept>;

    /// The first value of every packet, packed eight bytes together.
    fn pack<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M>(
        stream: VectorFinalTensor<'l, T, Self::Lane, Chip, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chip,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    >;
}

impl<D: Float> Stored for D {
    type Lane = f32;

    fn trim<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chip, Cluster, Slice, Time, Kept> {
        <D as Float>::trim(stream)
    }

    fn pack<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M>(
        stream: VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chip,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    > {
        <D as Float>::pack(stream)
    }
}

impl Stored for i32 {
    type Lane = i32;

    fn trim<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: VectorFinalTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chip, Cluster, Slice, Time, Kept> {
        stream.commit_trim::<Kept>()
    }

    fn pack<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M>(
        stream: VectorFinalTensor<'l, T, i32, Chip, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chip,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    > {
        stream
            .transpose::<
                m![{ Rows } / ({ Symbol<Word<Self>> })],
                m![{ Rows } % ({ Symbol<Word<Self>> }) # 8],
            >()
            .commit_trim()
    }
}

/// Values of `D` in eight bytes, the least that data memory writes at once.
#[derive(Clone, Debug)]
pub struct Word<D>(PhantomData<D>);

impl<D: MaterializableScalar> AxisName for Word<D> {
    const NAME: Ident = Ident::new("Word");
    const SIZE: usize = 64 / D::BITS;
}

impl Float for f32 {
    const ZERO: Self = 0.0;

    fn narrow<Chips: M, Cluster: M, Slice: M, Elements: M>(
        _: &mut Device,
        input: DmTensor<f32, Chips, Cluster, Slice, Elements>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elements> {
        input
    }

    fn commit<'l, const T: Tu, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Output> {
        stream.commit_trim::<Packet>().commit()
    }

    fn commit_view<
        'l,
        'o,
        const T: Tu,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Output: M,
    >(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
        dst: DmTensorViewMut<'o, Self, Chips, Cluster, Slice, Output>,
    ) {
        stream.commit_trim::<Packet>().commit_view(dst);
    }

    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream.commit_trim::<Kept>()
    }

    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chips,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    >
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

    fn narrow<Chips: M, Cluster: M, Slice: M, Elements: M>(
        device: &mut Device,
        input: DmTensor<f32, Chips, Cluster, Slice, Elements>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elements> {
        device
            .main
            .begin(input.view())
            .fetch::<m![{ Elements } / 8], m![{ Elements } % 8]>()
            .collect::<m![{ Elements } / 8], m![{ Elements } % 8]>()
            .cast::<bf16, m![{ Elements } % 8 # 16]>()
            .commit_trim::<m![{ Elements } % 8]>()
            .commit()
    }

    fn commit<'l, const T: Tu, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Output> {
        stream
            .cast::<bf16, m![{ Packet } # 16]>()
            .commit_trim::<Packet>()
            .commit()
    }

    fn commit_view<
        'l,
        'o,
        const T: Tu,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Output: M,
    >(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
        dst: DmTensorViewMut<'o, Self, Chips, Cluster, Slice, Output>,
    ) {
        stream
            .cast::<bf16, m![{ Packet } # 16]>()
            .commit_trim::<Packet>()
            .commit_view(dst);
    }

    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream
            .cast::<bf16, m![{ Packet } # 16]>()
            .commit_trim::<Kept>()
    }

    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chips,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    >
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .cast::<bf16, m![1 # 16]>()
            .transpose::<
                m![{ Rows } / ({ Symbol<Word<Self>> })],
                m![{ Rows } % ({ Symbol<Word<Self>> }) # 16],
            >()
            .commit_trim()
    }
}

impl Float for f8e4m3 {
    const ZERO: Self = f8e4m3::from_f32(0.0);

    fn narrow<Chips: M, Cluster: M, Slice: M, Elements: M>(
        device: &mut Device,
        input: DmTensor<f32, Chips, Cluster, Slice, Elements>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elements> {
        device
            .main
            .begin(input.view())
            .fetch::<m![{ Elements } / 8], m![{ Elements } % 8]>()
            .collect::<m![{ Elements } / 8], m![{ Elements } % 8]>()
            .cast::<f8e4m3, m![{ Elements } % 8 # 32]>()
            .commit_trim::<m![{ Elements } % 8]>()
            .commit()
    }

    fn commit<'l, const T: Tu, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Output> {
        stream
            .cast::<f8e4m3, m![{ Packet } # 32]>()
            .commit_trim::<Packet>()
            .commit()
    }

    fn commit_view<
        'l,
        'o,
        const T: Tu,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Output: M,
    >(
        stream: VectorFinalTensor<'l, T, f32, Chips, Cluster, Slice, Time, Packet>,
        dst: DmTensorViewMut<'o, Self, Chips, Cluster, Slice, Output>,
    ) {
        stream
            .cast::<f8e4m3, m![{ Packet } # 32]>()
            .commit_trim::<Packet>()
            .commit_view(dst);
    }

    fn trim<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Time, Packet>,
    ) -> CommitTrimTensor<'l, { T }, Self, Chips, Cluster, Slice, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream
            .cast::<f8e4m3, m![{ Packet } # 32]>()
            .commit_trim::<Kept>()
    }

    fn pack<'l, const T: Tu, P, Chips: M, Cluster: M, Slice: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, f32, Chips, Cluster, Slice, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<
        'l,
        { T },
        Self,
        Chips,
        Cluster,
        Slice,
        m![{ Rows } / ({ Symbol<Word<Self>> })],
        m![{ Rows } % ({ Symbol<Word<Self>> })],
    >
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .cast::<f8e4m3, m![1 # 32]>()
            .transpose::<
                m![{ Rows } / ({ Symbol<Word<Self>> })],
                m![{ Rows } % ({ Symbol<Word<Self>> }) # 32],
            >()
            .commit_trim()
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
