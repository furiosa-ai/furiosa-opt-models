//! Generic 2-operand contraction `Contract<Dst, Method>` over native BF16, `Fp8Block`, and
//! `Fp8Channel` across arbitrary 5-level mappings and `[Row, Out]` / `[Out, Row]` layouts.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use batched::{
    layout_valid as batched_layout_valid, layout_valid_packed as batched_layout_valid_packed,
};
pub use fp8_channel::Descale;
pub use layout::Packet;
pub use native::{INTER_SLICE_VRF_MAX, vrf_reduce_fits};

use crate::ops::primitives::method::ContractMethod;
use crate::ops::primitives::method::{TRF, VRF};
use crate::tensor::map::{AxisFactor, ConstMapping};

mod batched;
pub mod blocks;
mod fp8_block;
mod fp8_channel;
mod fp8_tensor;
mod layout;
mod native;
pub(crate) mod rounded;
pub mod rows;

/// TRF ping-pong half-bank budget per slice (`32 KiB`).
pub const TRF_HALF: usize = TRF / 2;

/// Hardware DPE temporal accumulator capacity in elements per slice (`8 * InnerTime * Po <= 1024`).
pub const DPE_ACC_CAPACITY: usize = 1024;

/// Maximum per-pass width keeping VE intra-slice reduce accumulators within `acc_max_size = 8`.
pub const OUT_PASS_MAX: usize = 32;

/// VRF scale budget per contraction pass (`8 KiB - 1 KiB` register cache).
pub(super) const VRF_SCALE_LIMIT: usize = VRF - 1024;

/// DPE reduction chunk width in bytes (`64 B`).
pub(super) const DPE_CHUNK_BYTES: usize = 64;

/// Hardware DPE lane count per slice.
pub(super) const LANES: usize = 8;

/// TRF activation element layout exposing row, reduction, and optional split-K packet axes across
/// contiguous `[TrfRows, K]` and split-K `[K / Pk, TrfRows, K % Pk]` /
/// `[OuterRows, K / Pk, InnerRows, K % Pk]` forms.
pub trait ActTrfElem: ConstMapping + 'static {
    type TrfRows: ConstMapping + 'static;
    type InnerRows: ConstMapping + 'static;
    type K: AxisFactor + 'static;
    /// Reduction elements per packet (`0` when contiguous `[TrfRows, K]`, else `Pk`).
    const SPLIT_PK: usize;
    const VALID: () = ();
}

impl<TrfRows: ConstMapping + 'static, K: AxisFactor + 'static> ActTrfElem for Pair<TrfRows, K> {
    type TrfRows = TrfRows;
    type InnerRows = TrfRows;
    type K = K;
    const SPLIT_PK: usize = 0;
}

impl<
    TrfRows: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    KLow: AxisFactor + 'static,
> ActTrfElem for Pair<Stride<K, Pk>, Pair<TrfRows, KLow>>
{
    type TrfRows = TrfRows;
    type InnerRows = TrfRows;
    type K = K;
    const SPLIT_PK: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::MAP.split_tail(Pk::SIZE).1.eq(KLow::MAP),
        "split-K TRF element tail must equal K % Pk"
    );
}

impl<
    OuterRows: ConstMapping + 'static,
    InnerRows: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    KLow: AxisFactor + 'static,
> ActTrfElem for Pair<OuterRows, Pair<Stride<K, Pk>, Pair<InnerRows, KLow>>>
{
    type TrfRows = Pair<OuterRows, InnerRows>;
    type InnerRows = InnerRows;
    type K = K;
    const SPLIT_PK: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::MAP.split_tail(Pk::SIZE).1.eq(KLow::MAP),
        "split-K TRF element tail must equal K % Pk"
    );
}

/// DM weight element layout exposing output axis `Out`, reduction axis `K`, and optional `(Po, Pk)`
/// packet-packing across unpacked `[..., Out, K]` and packed `[Out / Po, K / Pk, Out % Po, K % Pk]`.
pub trait WeightDmElem: ConstMapping + 'static {
    type Out: ConstMapping + 'static;
    type K: AxisFactor + 'static;
    /// Packed output elements per DPE packet (`1` when unpacked, else `Po`).
    const PACKED_PO: usize;
    /// Packed reduction elements per DPE packet (`0` when unpacked, else `Pk`).
    const PACKED_PK: usize;
    const VALID: () = ();
}

impl<Out: ConstMapping + 'static, K: AxisFactor + 'static> WeightDmElem for Pair<Out, K> {
    type Out = Out;
    type K = K;
    const PACKED_PO: usize = 1;
    const PACKED_PK: usize = 0;
}

impl<A: ConstMapping + 'static, B: ConstMapping + 'static, K: AxisFactor + 'static> WeightDmElem
    for Pair<A, Pair<B, K>>
{
    type Out = Pair<A, B>;
    type K = K;
    const PACKED_PO: usize = 1;
    const PACKED_PK: usize = 0;
}

impl<
    OutOuter: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    OutInner: ConstMapping + 'static,
    KLow: AxisFactor + 'static,
> WeightDmElem for Pair<OutOuter, Pair<Stride<K, Pk>, Pair<OutInner, KLow>>>
{
    type Out = Pair<OutOuter, OutInner>;
    type K = K;
    const PACKED_PO: usize = OutInner::SIZE;
    const PACKED_PK: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::MAP.split_tail(Pk::SIZE).1.eq(KLow::MAP),
        "packet-packed weight DM element tail must equal K % Pk"
    );
}

/// Output scalar supported by [`Contract`] (`f32` keeps full accumulator precision; `bf16` rounds
/// once at commit).
pub trait ContractScalar: MaterializableScalar {
    /// Maximum inner time extent that fits a single-flit fused transpose (`32B / (8 * sizeof)`).
    const FUSED_MAX_INNER: usize;

    fn commit_owned<'l, P, Chips, Cluster, Slice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elem>
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Elem: M;

    fn commit_view<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Elem: M;

    fn commit_transposed<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Outer, Inner, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Outer: M,
        Inner: M,
        Elem: M;

    fn transpose_dm<Chips, Cluster, Slice, Outer, Inner, Pkt, SrcElem, DstElem>(
        device: &mut Device,
        src: DmTensorView<'_, Self, Chips, Cluster, Slice, SrcElem>,
        dst: DmTensorViewMut<'_, Self, Chips, Cluster, Slice, DstElem>,
    ) where
        Chips: M,
        Cluster: M,
        Slice: M,
        Outer: M,
        Inner: M,
        Pkt: M,
        SrcElem: M,
        DstElem: M;
}

impl ContractScalar for f32 {
    const FUSED_MAX_INNER: usize = 1;

    fn commit_owned<'l, P, Chips, Cluster, Slice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elem>
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream.commit_trim::<Pkt>().commit()
    }

    fn commit_view<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream.commit_trim::<Pkt>().commit_view(dst);
    }

    fn commit_transposed<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Outer, Inner, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Outer: M,
        Inner: M,
        Elem: M,
    {
        stream
            .transpose::<m![{ Outer } / 2, { Inner }, { Pkt }], m![{ Outer } % 2 # 8]>()
            .commit_trim::<m![{ Outer } % 2]>()
            .commit_view(dst);
    }

    fn transpose_dm<Chips, Cluster, Slice, Outer, Inner, Pkt, SrcElem, DstElem>(
        device: &mut Device,
        src: DmTensorView<'_, Self, Chips, Cluster, Slice, SrcElem>,
        dst: DmTensorViewMut<'_, Self, Chips, Cluster, Slice, DstElem>,
    ) where
        Chips: M,
        Cluster: M,
        Slice: M,
        Outer: M,
        Inner: M,
        Pkt: M,
        SrcElem: M,
        DstElem: M,
    {
        device
            .main
            .begin(src)
            .fetch::<m![{ Inner }, { Outer }], Pkt>()
            .collect::<m![{ Inner }, { Outer }], Pkt>()
            .transpose::<m![{ Inner }, { Outer } / 2, { Pkt }], m![{ Outer } % 2 # 8]>()
            .commit_trim::<m![{ Outer } % 2]>()
            .commit_view(dst);
    }
}

impl ContractScalar for bf16 {
    const FUSED_MAX_INNER: usize = 2;

    fn commit_owned<'l, P, Chips, Cluster, Slice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elem>
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .commit_trim::<Pkt>()
            .commit()
    }

    fn commit_view<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .commit_trim::<Pkt>()
            .commit_view(dst);
    }

    fn commit_transposed<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Outer, Inner, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Outer: M,
        Inner: M,
        Elem: M,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .transpose::<m![{ Outer } / 4, { Inner }, { Pkt }], m![{ Outer } % 4 # 16]>()
            .commit_trim::<m![{ Outer } % 4]>()
            .commit_view(dst);
    }

    fn transpose_dm<Chips, Cluster, Slice, Outer, Inner, Pkt, SrcElem, DstElem>(
        device: &mut Device,
        src: DmTensorView<'_, Self, Chips, Cluster, Slice, SrcElem>,
        dst: DmTensorViewMut<'_, Self, Chips, Cluster, Slice, DstElem>,
    ) where
        Chips: M,
        Cluster: M,
        Slice: M,
        Outer: M,
        Inner: M,
        Pkt: M,
        SrcElem: M,
        DstElem: M,
    {
        device
            .main
            .begin(src)
            .fetch::<m![{ Inner }, { Outer }], Pkt>()
            .collect::<m![{ Inner }, { Outer }], m![{ Pkt } # 16]>()
            .transpose::<m![{ Inner }, { Outer } / 4, { Pkt }], m![{ Outer } % 4 # 16]>()
            .commit_trim::<m![{ Outer } % 4]>()
            .commit_view(dst);
    }
}

/// Generic 2-operand contraction operator writing destination `Dst` under sealed `Method`.
///
/// Only `Direct<Main>` and `Switch<Main>` implement [`ContractMethod`]:
///
/// ```compile_fail,E0277
/// use furiosa_opt_kernels::ops::primitives::fold::dot::Contract;
/// use furiosa_opt_kernels::ops::primitives::method::Tdma;
/// let _ = Contract::<(), Tdma>::new();
/// ```
///
/// ```compile_fail,E0277
/// use furiosa_opt_kernels::ops::primitives::fold::dot::Contract;
/// use furiosa_opt_kernels::ops::primitives::method::{Direct, Sub};
/// let _ = Contract::<(), Direct<Sub>>::new();
/// ```
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Contract<Dst, Method: ContractMethod>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: ContractMethod> Contract<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}
