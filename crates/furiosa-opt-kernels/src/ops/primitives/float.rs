//! The scalars that arithmetic in FP32 reads and rounds to.

use furiosa_opt_std::prelude::*;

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
