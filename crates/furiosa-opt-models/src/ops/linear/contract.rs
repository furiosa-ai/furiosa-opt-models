//! Generic 2-operand contraction `Contract<Dst, Method>` over `Native` BF16, `Fp8Block`, and
//! `Fp8Channel` across arbitrary 5-level mappings and both `[Row, Out]` / `[Out, Row]` layouts.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::method::ContractMethod;
use crate::ops::transfer::{AxisFactor, ConstMap, ConstMapping, SizeOf};
use crate::specialize::{SLICES, TRF, VRF};

mod batched;
mod fp8_block;
mod fp8_channel;
mod native;

pub use batched::check::{
    layout_valid as batched_layout_valid, layout_valid_packed as batched_layout_valid_packed,
    scales_valid as batched_scales_valid,
};
pub use native::{INTER_SLICE_VRF_MAX, vrf_reduce_fits};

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

/// Validates `(Po, Pk)` packet-packing and DPE accumulator capacity (`8 * InnerTime * Po <= 1024`).
pub const fn packet_valid(
    po: usize,
    pk: usize,
    elem_bytes: usize,
    k_slice: usize,
    out_slice: usize,
    inner_time: usize,
    lane: usize,
) -> bool {
    let po_ok = matches!(po, 1 | 2 | 4 | 8);
    let pk_ok = if elem_bytes == 1 {
        matches!(pk, 64 | 32 | 16 | 8)
    } else if elem_bytes == 2 {
        matches!(pk, 32 | 16 | 8)
    } else {
        false
    };
    let pkt_bytes = po * pk * elem_bytes;
    let pkt_ok = matches!(pkt_bytes, 32 | 64);
    let k_min = DPE_CHUNK_BYTES / elem_bytes;
    let k_ok = k_slice >= k_min && k_slice.is_multiple_of(pk);
    let out_ok = out_slice > 0 && out_slice.is_multiple_of(po);
    let acc_ok = lane == LANES && LANES * inner_time * po <= DPE_ACC_CAPACITY;
    po_ok && pk_ok && pkt_ok && k_ok && out_ok && acc_ok
}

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
        K::MAP.split_inner(Pk::SIZE).1.eq(KLow::MAP),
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
        K::MAP.split_inner(Pk::SIZE).1.eq(KLow::MAP),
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
        K::MAP.split_inner(Pk::SIZE).1.eq(KLow::MAP),
        "packet-packed weight DM element tail must equal K % Pk"
    );
}

pub(super) const fn resolve_packet<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize>()
-> (usize, usize) {
    let chunk = DPE_CHUNK_BYTES / ELEM_BYTES;
    if W::PACKED_PK > 0 {
        (W::PACKED_PO, W::PACKED_PK)
    } else if T::SPLIT_PK > 0 {
        (chunk / T::SPLIT_PK, T::SPLIT_PK)
    } else {
        (1, chunk)
    }
}

pub(super) const fn is_packed_packet<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize>()
-> bool {
    let (po, pk) = resolve_packet::<W, T, ELEM_BYTES>();
    po > 1 || pk < DPE_CHUNK_BYTES / ELEM_BYTES
}

pub(super) fn check_packet<W: WeightDmElem, T: ActTrfElem, Lane: M, const ELEM_BYTES: usize>() {
    const {
        let () = W::VALID;
        let () = T::VALID;
        let (po, pk) = resolve_packet::<W, T, ELEM_BYTES>();
        let flit = (DPE_CHUNK_BYTES / 2) / ELEM_BYTES;
        assert!(
            W::K::MAP.eq(T::K::MAP),
            "Act-in-TRF weight K axis must match TRF K axis"
        );
        assert!(
            W::PACKED_PK == 0 || T::SPLIT_PK == 0 || T::SPLIT_PK == W::PACKED_PK,
            "packet-packed weight Pk must match split-K TRF Pk"
        );
        assert!(
            W::PACKED_PK > 0 || po == 1 || pk == flit,
            "unpacked DM weights only support Po=2 at one-flit Pk; packet-pack weights for finer Pk"
        );
        assert!(
            packet_valid(
                po,
                pk,
                ELEM_BYTES,
                T::K::SIZE,
                W::Out::SIZE,
                T::InnerRows::SIZE,
                Lane::SIZE,
            ),
            "Contract (Po, Pk) packet geometry or 8 * InnerTime * Po <= 1024 accumulator bound failed"
        );
    }
}

#[derive(Clone, Debug)]
pub(super) struct PacketPo<W, T, const ELEM_BYTES: usize>(PhantomData<fn() -> (W, T)>);

impl<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize> AxisName
    for PacketPo<W, T, ELEM_BYTES>
{
    const NAME: Ident = Ident::new("PacketPo");
    const SIZE: usize = {
        let (po, pk) = resolve_packet::<W, T, ELEM_BYTES>();
        if po == 1 && pk == DPE_CHUNK_BYTES / ELEM_BYTES {
            2
        } else {
            po
        }
    };
}

#[derive(Clone, Debug)]
pub(super) struct PacketPk<W, T, const ELEM_BYTES: usize>(PhantomData<fn() -> (W, T)>);

impl<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize> AxisName
    for PacketPk<W, T, ELEM_BYTES>
{
    const NAME: Ident = Ident::new("PacketPk");
    const SIZE: usize = {
        let (po, pk) = resolve_packet::<W, T, ELEM_BYTES>();
        if po == 1 && pk == DPE_CHUNK_BYTES / ELEM_BYTES {
            (DPE_CHUNK_BYTES / 2) / ELEM_BYTES
        } else {
            pk
        }
    };
}

#[derive(Clone, Debug)]
pub(super) struct PacketKStep<W, T, const ELEM_BYTES: usize>(PhantomData<fn() -> (W, T)>);

impl<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize> AxisName
    for PacketKStep<W, T, ELEM_BYTES>
{
    const NAME: Ident = Ident::new("PacketKStep");
    const SIZE: usize = resolve_packet::<W, T, ELEM_BYTES>().1;
}

#[derive(Clone, Debug)]
pub(super) struct FetchPo<W, T, const ELEM_BYTES: usize>(PhantomData<fn() -> (W, T)>);

impl<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize> AxisName
    for FetchPo<W, T, ELEM_BYTES>
{
    const NAME: Ident = Ident::new("FetchPo");
    const SIZE: usize = {
        let (po, pk) = resolve_packet::<W, T, ELEM_BYTES>();
        if po == 1 && pk == DPE_CHUNK_BYTES / ELEM_BYTES {
            1
        } else if po * pk * ELEM_BYTES == DPE_CHUNK_BYTES {
            if po >= 2 { po / 2 } else { 1 }
        } else {
            po
        }
    };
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
/// use furiosa_opt_models::ops::linear::contract::Contract;
/// use furiosa_opt_models::ops::method::Tdma;
/// let _ = Contract::<(), Tdma>::new();
/// ```
///
/// ```compile_fail,E0277
/// use furiosa_opt_models::ops::linear::contract::Contract;
/// use furiosa_opt_models::ops::method::{Direct, Sub};
/// let _ = Contract::<(), Direct<Sub>>::new();
/// ```
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Contract<Dst, Method: ContractMethod>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: ContractMethod> Contract<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DstOrder {
    RowMajor,
    OutMajor,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DstLayout {
    pub(super) order: DstOrder,
    pub(super) rows: ConstMap,
    pub(super) out: ConstMap,
}

pub(super) const fn classify_dst(
    rows: ConstMap,
    out_slice: ConstMap,
    dst_elem: ConstMap,
) -> Option<DstLayout> {
    let (lead, rest) = dst_elem.split_leading_disjoint(out_slice);
    if !lead.is_empty() {
        if rows.contains_map(lead)
            && out_slice.contains_map(rest)
            && rows.size().is_multiple_of(lead.size())
            && out_slice.size().is_multiple_of(rest.size())
        {
            return Some(DstLayout {
                order: DstOrder::RowMajor,
                rows: lead,
                out: rest,
            });
        }
        return None;
    }
    let (head, trail) = dst_elem.split_trailing_disjoint(out_slice);
    if trail.is_empty() {
        if out_slice.contains_map(dst_elem) && out_slice.size().is_multiple_of(dst_elem.size()) {
            return Some(DstLayout {
                order: DstOrder::RowMajor,
                rows: ConstMap::unit(),
                out: dst_elem,
            });
        }
        return None;
    }
    if rows.contains_map(trail)
        && out_slice.contains_map(head)
        && rows.size().is_multiple_of(trail.size())
        && out_slice.size().is_multiple_of(head.size())
    {
        return Some(DstLayout {
            order: DstOrder::OutMajor,
            rows: trail,
            out: head,
        });
    }
    None
}

#[derive(Clone, Debug)]
pub(super) struct WeightDstRows<O, D>(PhantomData<fn() -> (O, D)>);

impl<O: ConstMapping + 'static, D: ConstMapping + 'static> AxisName for WeightDstRows<O, D> {
    const NAME: Ident = Ident::new("WeightDstRows");
    const SIZE: usize = {
        let (lead, _) = D::MAP.split_leading_disjoint(O::MAP);
        if !lead.is_empty() && D::SIZE.is_multiple_of(lead.size()) {
            lead.size()
        } else {
            let (_, trail) = D::MAP.split_trailing_disjoint(O::MAP);
            if !trail.is_empty() && D::SIZE.is_multiple_of(trail.size()) {
                trail.size()
            } else {
                1
            }
        }
    };
}

#[derive(Clone, Debug)]
pub(super) struct WeightDstOut<O, D>(PhantomData<fn() -> (O, D)>);

impl<O: ConstMapping + 'static, D: ConstMapping + 'static> AxisName for WeightDstOut<O, D> {
    const NAME: Ident = Ident::new("WeightDstOut");
    const SIZE: usize = D::SIZE / WeightDstRows::<O, D>::SIZE;
}

pub(super) const fn is_packed_act_dst<
    OutSlice: ConstMapping,
    TrfRows: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
>(
    po: usize,
) -> bool {
    if po <= 1 || !DstElem::SIZE.is_multiple_of(Lane::SIZE) {
        return false;
    }
    let Some((head, tail)) = DstElem::MAP.try_split_inner(Lane::SIZE) else {
        return false;
    };
    if !tail.eq(Lane::MAP) {
        return false;
    }
    let Some((hi_and_rows, out_lo)) = head.try_split_inner(po) else {
        return false;
    };
    if !OutSlice::MAP.contains_map(out_lo) {
        return false;
    }
    let (out_hi, dst_trf_rows) = hi_and_rows.split_trailing_disjoint(OutSlice::MAP);
    if out_hi.is_empty() || !OutSlice::MAP.contains_map(out_hi) {
        return false;
    }
    let dst_out = out_hi.concat(out_lo);
    OutSlice::SIZE.is_multiple_of(dst_out.size())
        && dst_out.size().is_multiple_of(po)
        && (dst_trf_rows.is_empty()
            || (TrfRows::MAP.contains_map(dst_trf_rows)
                && TrfRows::SIZE.is_multiple_of(dst_trf_rows.size())))
}

pub(super) fn check_geometry_step<
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: ConstMapping,
    K: M,
    OutSlice: ConstMapping,
    Lane: M,
    TrfOuter: M,
    DstElem: ConstMapping,
    KStep: M,
    const ELEM_BYTES: usize,
    const K_MIN: usize,
>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= SLICES && DstSlice::SIZE == Slice::SIZE,
            "Contract cluster/slice exceeds hardware bounds or mismatches destination slice count"
        );
        assert!(Lane::SIZE == LANES, "Contract TRF lane count must equal 8");
        assert!(
            Rows::SIZE >= LANES && Rows::SIZE.is_multiple_of(LANES),
            "Contract row tile must be a positive multiple of 8"
        );
        assert!(
            K::SIZE >= K_MIN && K::SIZE.is_multiple_of(KStep::SIZE),
            "Contract K must be at least 64B and aligned to the packet or format group"
        );
        assert!(
            OutSlice::SIZE >= LANES && OutSlice::SIZE.is_multiple_of(LANES),
            "Contract OutSlice must be a positive multiple of 8"
        );
        assert!(
            TrfOuter::SIZE * K::SIZE * ELEM_BYTES <= TRF_HALF,
            "Contract TRF operand exceeds 32 KiB half-bank"
        );
    }
}

pub(super) fn check_geometry<
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: ConstMapping,
    K: M,
    OutSlice: ConstMapping,
    Lane: M,
    TrfOuter: M,
    DstElem: ConstMapping,
    const ELEM_BYTES: usize,
    const K_ALIGN: usize,
>() {
    const {
        assert!(
            (K::SIZE * ELEM_BYTES).is_multiple_of(DPE_CHUNK_BYTES),
            "Contract K must be aligned to the 64B DPE chunk and format group"
        );
    }
    check_geometry_step::<
        Cluster,
        Slice,
        DstSlice,
        Rows,
        K,
        OutSlice,
        Lane,
        TrfOuter,
        DstElem,
        Broadcast<K_ALIGN>,
        ELEM_BYTES,
        K_ALIGN,
    >();
}

pub(super) fn check_scales<ActScale: M, WeightScale: M>() {
    const {
        assert!(
            (ActScale::SIZE + WeightScale::SIZE) * 4 <= VRF_SCALE_LIMIT,
            "Contract VRF scale operands exceed 7 KiB budget"
        );
    }
}

pub(super) fn check_weight_dst<
    Rows: ConstMapping,
    OutSlice: ConstMapping,
    DstElem: ConstMapping,
>() {
    const {
        let layout = classify_dst(Rows::MAP, OutSlice::MAP, DstElem::MAP)
            .expect("Weight-in-TRF DstElem must be [DstRows, DstOut] or [DstOut, Rows]");
        let valid = match layout.order {
            DstOrder::RowMajor => true,
            DstOrder::OutMajor => layout.rows.eq(Rows::MAP),
        };
        assert!(
            valid,
            "Weight-in-TRF DstElem must be [DstRows, DstOut] or [DstOut, Rows]"
        );
        assert!(
            layout.out.size().is_multiple_of(LANES),
            "Weight-in-TRF DstOut must be a multiple of 8 lanes"
        );
    }
}

pub(super) fn check_act_dst<Rows: ConstMapping, DstElem: ConstMapping>() {
    const {
        let dst_out = DstElem::SIZE / Rows::SIZE;
        let out_major = matches!(DstElem::MAP.try_split_inner(Rows::SIZE), Some((_, tail)) if tail.eq(Rows::MAP));
        let row_major =
            matches!(DstElem::MAP.try_split_inner(dst_out), Some((head, _)) if head.eq(Rows::MAP));
        assert!(
            out_major || row_major,
            "Act-in-TRF DstElem must be [DstOut, Rows] or [Rows, DstOut]"
        );
        assert!(
            out_major || dst_out.is_multiple_of(LANES),
            "Act-in-TRF row-major [Rows, DstOut] requires DstOut divisible by 8"
        );
    }
}

pub(super) const fn act_out_major<Lane: ConstMapping, DstElem: ConstMapping>() -> bool {
    matches!(
        DstElem::MAP.try_split_inner(Lane::SIZE),
        Some((_, tail)) if tail.eq(Lane::MAP)
    )
}

pub(super) const fn act_rows_size<
    OutSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
>() -> usize {
    if act_out_major::<Lane, DstElem>() {
        DstElem::MAP.trailing_disjoint_size(OutSlice::MAP)
    } else {
        DstElem::MAP.leading_disjoint_size(OutSlice::MAP)
    }
}

pub(super) const fn act_out_size<
    OutSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
>() -> usize {
    DstElem::SIZE / act_rows_size::<OutSlice, Lane, DstElem>()
}

#[derive(Clone, Debug)]
pub(super) struct ActDstRowsSize<OutSlice, Lane, DstElem>(PhantomData<(OutSlice, Lane, DstElem)>);

impl<
    OutSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
> AxisName for ActDstRowsSize<OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new("ActDstRowsSize");
    const SIZE: usize = act_rows_size::<OutSlice, Lane, DstElem>();
}

#[derive(Clone, Debug)]
pub(super) struct ActDstOutSize<OutSlice, Lane, DstElem>(PhantomData<(OutSlice, Lane, DstElem)>);

impl<
    OutSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
> AxisName for ActDstOutSize<OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new("ActDstOutSize");
    const SIZE: usize = act_out_size::<OutSlice, Lane, DstElem>();
}

pub(super) fn check_act_scatter<
    OutSlice: ConstMapping,
    Rows: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
>() {
    const {
        let out_major = act_out_major::<Lane, DstElem>();
        let dst_rows = act_rows_size::<OutSlice, Lane, DstElem>();
        let dst_out = DstElem::SIZE / dst_rows;
        assert!(
            OutSlice::MAP.disjoint(Rows::MAP),
            "Act-in-TRF OutSlice and Rows axes must be disjoint"
        );
        assert!(
            dst_rows >= Lane::SIZE
                && dst_rows.is_multiple_of(Lane::SIZE)
                && Rows::SIZE.is_multiple_of(dst_rows),
            "Act-in-TRF destination rows must divide TRF rows in multiples of 8"
        );
        assert!(
            DstElem::SIZE.is_multiple_of(dst_rows) && OutSlice::SIZE.is_multiple_of(dst_out),
            "Act-in-TRF DstElem must factor into destination rows and a divisor of OutSlice"
        );
        assert!(
            out_major || dst_out.is_multiple_of(LANES),
            "Act-in-TRF row-major [DstRows, DstOut] requires DstOut divisible by 8"
        );
    }
}

pub(super) const fn needs_dm_transpose_weight<
    DstD: ContractScalar,
    Rows: ConstMapping,
    OutSlice: ConstMapping,
    DstElem: ConstMapping,
>() -> bool {
    match classify_dst(Rows::MAP, OutSlice::MAP, DstElem::MAP) {
        Some(layout) => {
            matches!(layout.order, DstOrder::OutMajor)
                && layout.out.size() / LANES > DstD::FUSED_MAX_INNER
        }
        None => false,
    }
}

pub(super) const fn needs_dm_transpose_act<
    DstD: ContractScalar,
    TrfRows: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
>() -> bool {
    let rows = TrfRows::SIZE * Lane::SIZE;
    let out_major = matches!(
        DstElem::MAP.try_split_inner(rows),
        Some((_, tail)) if tail.eq(TrfRows::MAP.concat(Lane::MAP))
    );
    !out_major && TrfRows::SIZE > DstD::FUSED_MAX_INNER
}

pub(super) const fn needs_act_transpose<
    DstD: ContractScalar,
    OutSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
>(
    split_k: bool,
) -> bool {
    let out_major = act_out_major::<Lane, DstElem>();
    let dst_trf_rows = act_rows_size::<OutSlice, Lane, DstElem>() / Lane::SIZE;
    if out_major {
        false
    } else if split_k {
        dst_trf_rows > 1
    } else {
        dst_trf_rows > DstD::FUSED_MAX_INNER
    }
}

pub(super) fn finish_widen_weight<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Rows,
    TrfOut,
    Lane,
    DstElem,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![{ Rows }, { TrfOut }],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
    dst: DmTensorViewMut<'l, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: ConstMapping + 'static,
    TrfOut: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type DstOutCol<D, R> = m![{ D } / ({ Symbol<SizeOf<R>> })];

    if const {
        matches!(
            classify_dst(Rows::MAP, TrfOut::MAP.concat(Lane::MAP), DstElem::MAP),
            Some(DstLayout {
                order: DstOrder::RowMajor,
                ..
            })
        )
    } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            DstD::commit_view(stream.vector_final(), dst);
        } else {
            assert!(
                const { DstSlice::MAP.axes_in(Slice::MAP, TrfOut::MAP.concat(Lane::MAP), Rows::MAP) },
                "finish_widen_weight DstSlice has axis absent from Slice/TrfOut/Lane/Rows"
            );
            DstD::commit_view(
                stream
                    .vector_inter_slice_reduce::<DstSlice, m![{ DstElem } / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_final(),
                dst,
            );
        }
    } else if const { Slice::MAP.eq(DstSlice::MAP) } {
        DstD::commit_transposed::<_, _, _, _, _, _, _, Rows, m![{ DstOutCol<DstElem, Rows> } / 8], _>(
            stream.vector_final(),
            dst,
        );
    } else {
        assert!(
            const { DstSlice::MAP.axes_in(Slice::MAP, TrfOut::MAP.concat(Lane::MAP), Rows::MAP) },
            "finish_widen_weight DstSlice has axis absent from Slice/TrfOut/Lane/Rows"
        );
        DstD::commit_transposed::<_, _, _, _, _, _, _, Rows, m![{ DstOutCol<DstElem, Rows> } / 8], _>(
            stream
                .vector_inter_slice_reduce::<
                    DstSlice,
                    m![{ Rows }, { DstOutCol<DstElem, Rows> } / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_final(),
            dst,
        );
    }
}

pub(super) fn stage_widen_weight<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Rows,
    TrfOut,
    Lane,
    DstOut,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![{ Rows }, { TrfOut }],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, m![{ Rows }, { DstOut }]>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: M,
    TrfOut: M,
    Lane: M,
    DstOut: M,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut tmp = DmTensor::new();
        DstD::commit_view(stream.vector_final(), tmp.view_mut());
        tmp
    } else {
        DstD::commit_owned(
            stream
                .vector_inter_slice_reduce::<DstSlice, m![{ Rows }, { DstOut } / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final(),
        )
    }
}

pub(super) fn finish_act_scatter<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    OutSlice,
    TrfRows,
    DstTrfRows,
    Lane,
    DstOutCol,
    DstOutRow,
    DstElem,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![{ OutSlice }, { TrfRows }],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
    dst: DmTensorViewMut<'l, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    OutSlice: ConstMapping,
    TrfRows: ConstMapping + 'static,
    DstTrfRows: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstOutCol: M,
    DstOutRow: M,
    DstElem: ConstMapping + 'static,
{
    if const { act_out_major::<Lane, DstElem>() } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            DstD::commit_view(stream.vector_final(), dst);
        } else {
            DstD::commit_view(
                stream
                    .vector_inter_slice_reduce::<DstSlice, m![{ DstOutCol }, { DstTrfRows }]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_final(),
                dst,
            );
        }
    } else if const { Slice::MAP.eq(DstSlice::MAP) } {
        DstD::commit_transposed::<_, _, _, _, _, _, _, DstOutRow, DstTrfRows, _>(
            stream.vector_final(),
            dst,
        );
    } else {
        DstD::commit_transposed::<_, _, _, _, _, _, _, DstOutRow, DstTrfRows, _>(
            stream
                .vector_inter_slice_reduce::<DstSlice, m![{ DstOutRow }, { DstTrfRows }]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final(),
            dst,
        );
    }
}

pub(super) fn finish_act_split<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    OutSlice,
    TrfRows,
    Lane,
    DstOut,
    DstElem,
    Po,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![
            { OutSlice } / ({ Po }),
            { TrfRows },
            { OutSlice } % ({ Po })
        ],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
    dst: DmTensorViewMut<'l, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    OutSlice: M,
    TrfRows: M,
    Lane: M,
    DstOut: M,
    DstElem: M,
    Po: Count,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        DstD::commit_transposed::<_, _, _, _, _, _, _, DstOut, m![1], _>(
            stream.vector_final(),
            dst,
        );
    } else {
        DstD::commit_transposed::<_, _, _, _, _, _, _, DstOut, m![1], _>(
            stream
                .vector_inter_slice_reduce::<
                    DstSlice,
                    m![{ DstOut } / ({ Po }), { DstOut } % ({ Po })],
                >(InterSliceReduceOpF32::Add)
                .vector_final(),
            dst,
        );
    }
}

pub(super) fn stage_act_split<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    OutSlice,
    TrfRows,
    DstTrfRows,
    Lane,
    DstOut,
    Po,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![
            { OutSlice } / ({ Po }),
            { TrfRows },
            { OutSlice } % ({ Po })
        ],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
) -> DmTensor<
    DstD,
    Chips,
    Cluster,
    DstSlice,
    m![
        { DstOut } / ({ Po }),
        { DstTrfRows },
        { DstOut } % ({ Po }),
        { Lane }
    ],
>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    OutSlice: M,
    TrfRows: M,
    DstTrfRows: M,
    Lane: M,
    DstOut: M,
    Po: Count,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut tmp = DmTensor::new();
        DstD::commit_view(stream.vector_final(), tmp.view_mut());
        tmp
    } else {
        DstD::commit_owned(
            stream
                .vector_inter_slice_reduce::<
                    DstSlice,
                    m![{ DstOut } / ({ Po }), { DstTrfRows }, { DstOut } % ({ Po })],
                >(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}

pub(super) fn commit_act_split<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    OutSlice,
    TrfRows,
    Lane,
    DstElem,
    Po,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![
            { OutSlice } / ({ Po }),
            { TrfRows },
            { OutSlice } % ({ Po })
        ],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
    dst: DmTensorViewMut<'l, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    OutSlice: M,
    TrfRows: M,
    Lane: M,
    DstElem: M,
    Po: Count,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        DstD::commit_view(stream.vector_final(), dst);
    } else {
        DstD::commit_view(
            stream
                .vector_inter_slice_reduce::<DstSlice, m![
                    { OutSlice } / ({ Po }),
                    { TrfRows },
                    { OutSlice } % ({ Po })
                ]>(InterSliceReduceOpF32::Add)
                .vector_final(),
            dst,
        );
    }
}

pub(super) fn reorder_out_major<DstD, Chips, Cluster, Slice, Out, Inner, Pkt, SrcElem, DstElem>(
    device: &mut Device,
    src: DmTensorView<'_, DstD, Chips, Cluster, Slice, SrcElem>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, Slice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Out: M,
    Inner: M,
    Pkt: M,
    SrcElem: M,
    DstElem: M,
{
    device
        .main
        .begin(src)
        .fetch::<m![{ Out }, { Inner }], Pkt>()
        .collect::<m![{ Out }, { Inner }], m![{ Pkt } # ({ Symbol<crate::tensor::mapping::Packet<DstD>> })]>()
        .commit_trim::<Pkt>()
        .commit_view(dst);
}

pub(super) fn stage_act_scatter<
    'l,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    OutSlice,
    TrfRows,
    DstTrfRows,
    Lane,
    DstOut,
>(
    stream: VectorTensor<
        'l,
        { Tu::Main },
        stage::Widen,
        f32,
        Chips,
        Cluster,
        Slice,
        m![{ OutSlice }, { TrfRows }],
        Lane,
        Fresh,
        { stage::VeOrder::IntraFirst },
    >,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, m![{ DstOut }, { DstTrfRows }, { Lane }]>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    OutSlice: M,
    TrfRows: M,
    DstTrfRows: M,
    Lane: M,
    DstOut: M,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut tmp = DmTensor::new();
        DstD::commit_view(stream.vector_final(), tmp.view_mut());
        tmp
    } else {
        DstD::commit_owned(
            stream
                .vector_inter_slice_reduce::<DstSlice, m![{ DstOut }, { DstTrfRows }]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Op;
    use crate::ops::method::{ClusterSwap, Direct, HbmMulticast, Main, Pdma, Sub, Switch, Tdma};
    use crate::ops::scaled::{Fp8Block, Fp8Channel, Scaled};
    use crate::ops::transfer::Transfer;
    use crate::tensor::axis::Rows;

    axes![
        Chip2 = 2,
        Cl2 = 2,
        Out16 = 16,
        Out8 = 8,
        K16 = 16,
        K32 = 32,
        K64 = 64,
        K128 = 128,
        K384 = 384,
        Out64 = 64,
        Out256 = 256,
        Qtr4 = 4,
        Row8 = 8,
        SwA = 16,
        SwB = 16,
        SwC = 256,
        SwD = 64,
        SwT = 8,
        SwP = 32
    ];

    type R64 = Rows<64>;
    type Sl = m![Out16, K16];
    type DstSl = m![Out16, Out256 / 16];
    type Dm<D, X, S, E> = DmTensor<D, X, m![Cl2], S, E>;
    type Vrf<X, S, E> = VrfTensor<f32, X, m![Cl2], S, E>;
    type Trf<D, X, S, L, E> = TrfTensor<D, X, m![Cl2], S, L, E>;
    type Hbm<D, X, E> = HbmTensor<D, X, E>;

    /// Single-op `Switch<Main>` covering all 7 `SwitchConfig` topologies end-to-end.
    #[device(chip = 1)]
    fn proof_transfer_all_7_switches(
        d: &mut Device,
        in_c: &Hbm<i8, m![1], m![Cl2, SwC, SwT, SwP]>,
        in_ab: &Hbm<i8, m![1], m![Cl2, SwA, SwB, SwT, SwP]>,
    ) -> Hbm<i8, m![1], m![Cl2, SwB % 4, SwB / 4, SwA % 4, SwA / 4, SwT, SwP]> {
        let dm_c = Op::forward(
            &Transfer::<Dm<i8, m![1], m![SwC], m![SwT, SwP]>, Tdma>::new(),
            d,
            in_c,
        );
        let _s_fwd = Op::forward(
            &Transfer::<Dm<i8, m![1], m![SwC], m![SwT, SwP]>, Switch<Main>>::new(),
            d,
            &dm_c,
        );
        let _s_tr = Op::forward(
            &Transfer::<
                Dm<i8, m![1], m![SwC / 64, SwC % 2, SwC / 2 % 32], m![SwT, SwP]>,
                Switch<Main>,
            >::new(),
            d,
            &dm_c,
        );
        let _s_itr = Op::forward(
            &Transfer::<
                Dm<
                    i8,
                    m![1],
                    m![SwC / 32, SwT / 2 % 2, SwC % 16],
                    m![SwT / 4, SwT % 2, SwC / 16 % 2, SwP],
                >,
                Switch<Main>,
            >::new(),
            d,
            &dm_c,
        );
        let _s_b1 = Op::forward(
            &Transfer::<
                Dm<i8, m![1], m![SwC / 16, 1 # 4, SwC % 4], m![SwT, SwC / 4 % 4, SwP]>,
                Switch<Main>,
            >::new(),
            d,
            &dm_c,
        );
        let _s_b01 = Op::forward(
            &Transfer::<
                Dm<
                    i8,
                    m![1],
                    m![SwC / 4, SwD % 4],
                    m![SwT / 2, SwC / 2 % 2, SwT % 2, SwC % 2, SwP],
                >,
                Switch<Main>,
            >::new(),
            d,
            &dm_c,
        );
        let _s_tb1 = Op::forward(
            &Transfer::<
                Dm<i8, m![1], m![SwC / 16, 1 # 4, SwC / 4 % 4], m![SwT, SwC % 4, SwP]>,
                Switch<Main>,
            >::new(),
            d,
            &dm_c,
        );
        let dm_ab = Op::forward(
            &Transfer::<Dm<i8, m![1], m![SwA, SwB], m![SwT, SwP]>, Tdma>::new(),
            d,
            in_ab,
        );
        let s_cb = Op::forward(
            &Transfer::<
                Dm<i8, m![1], m![SwB % 4, SwB / 4, SwA % 4, SwA / 4], m![SwT, SwP]>,
                Switch<Main>,
            >::new(),
            d,
            &dm_ab,
        );
        Op::forward(
            &Transfer::<
                Hbm<i8, m![1], m![Cl2, SwB % 4, SwB / 4, SwA % 4, SwA / 4, SwT, SwP]>,
                Tdma,
            >::new(),
            d,
            &s_cb,
        )
    }

    /// Single-op `Fp8Block` Act-in-TRF 3-block (`K384`) `Contract`.
    #[device(chip = 1)]
    fn proof_contract_fp8_block_act_trf_3block(
        d: &mut Device,
        a_trf: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, R64 % 8, R64 / 8, K384]>,
        a_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, K384 / 128, R64]>,
        w_dm: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, Out256, K384]>,
        w_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, Out256, K384 / 128]>,
    ) -> Hbm<bf16, m![1], m![Cl2, Out16, Out256 / 16, Out256 % 16, R64]> {
        let a_c_dm = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![R64 % 8, R64 / 8, K384]>, Tdma>::new(),
            d,
            a_trf,
        );
        let a_s_dm = Op::forward(
            &Transfer::<Dm<f32, m![1], Sl, m![K384 / 128, R64]>, Tdma>::new(),
            d,
            a_sc,
        );
        let act = Op::forward(
            &Transfer::<
                Scaled<
                    Trf<f8e4m3, m![1], Sl, m![R64 % 8], m![R64 / 8, K384]>,
                    Vrf<m![1], Sl, m![K384 / 128, R64]>,
                    Fp8Block,
                >,
                Direct<Sub>,
            >::new(),
            d,
            &Scaled::<_, _, Fp8Block>::new(a_c_dm, a_s_dm),
        );
        let w_c = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![Out256, K384]>, Tdma>::new(),
            d,
            w_dm,
        );
        let w_s_dm = Op::forward(
            &Transfer::<Dm<f32, m![1], Sl, m![Out256, K384 / 128]>, Tdma>::new(),
            d,
            w_sc,
        );
        let w_s = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![Out256, K384 / 128]>, Direct<Sub>>::new(),
            d,
            &w_s_dm,
        );
        let weight = Scaled::<_, _, Fp8Block>::new(w_c, w_s);
        let out = Op::forward(
            &Contract::<Dm<bf16, m![1], DstSl, m![Out256 % 16, R64]>, Direct<Main>>::new(),
            d,
            (&act, &weight),
        );
        Op::forward(
            &Transfer::<Hbm<bf16, m![1], m![Cl2, Out16, Out256 / 16, Out256 % 16, R64]>, Tdma>::new(
            ),
            d,
            &out,
        )
    }

    /// Single-op `Transfer` across `Tdma` (`Hbm`/`Dm`/`Spm`), `Pdma`, `ClusterSwap`, and `HbmMulticast`.
    #[device(chip = 2)]
    fn proof_transfer_dma_and_collectives(
        d: &mut Device,
        hbm_a: &Hbm<bf16, m![Chip2], m![Cl2, Out16, K16, R64, K128]>,
        hbm_s: &HbmScalar<i32>,
    ) -> (
        Hbm<bf16, m![2], m![Chip2, Cl2, Out16, K16, R64, K128]>,
        Hbm<bf16, m![Chip2], m![Cl2, Out16, K16, R64, K128]>,
    ) {
        let _scalar = Op::forward(&Transfer::<i32, Tdma>::new(), d, hbm_s);
        let gathered = Op::forward(
            &Transfer::<Hbm<bf16, m![2], m![Chip2, Cl2, Out16, K16, R64, K128]>, Pdma>::new(),
            d,
            hbm_a,
        );
        let dm = Op::forward(
            &Transfer::<Dm<bf16, m![Chip2], Sl, m![R64, K128]>, Tdma>::new(),
            d,
            hbm_a,
        );
        let swapped = Op::forward(
            &Transfer::<Dm<bf16, m![Chip2], Sl, m![R64, K128]>, ClusterSwap>::new(),
            d,
            &dm,
        );
        let mcast = Op::forward(
            &Transfer::<Dm<bf16, m![Chip2], Sl, m![R64, K128]>, HbmMulticast>::new(),
            d,
            &swapped,
        );
        let out = Op::forward(
            &Transfer::<Hbm<bf16, m![Chip2], m![Cl2, Out16, K16, R64, K128]>, Tdma>::new(),
            d,
            &mcast,
        );
        (gathered, out)
    }

    /// Single-op `Transfer` `Dm -> Spm -> Dm` and `Hbm -> Hbm` via `Tdma`.
    #[device(chip = 1)]
    fn proof_transfer_spm_and_hbm_copy(
        d: &mut Device,
        hbm: &Hbm<i32, m![1], m![Cl2, Out16, K16, Row8]>,
    ) -> Hbm<i32, m![1], m![Cl2, Out16, K16, Row8]> {
        let copied = Op::forward(
            &Transfer::<Hbm<i32, m![1], m![Cl2, Out16, K16, Row8]>, Tdma>::new(),
            d,
            hbm,
        );
        let dm = Op::forward(
            &Transfer::<Dm<i32, m![1], Sl, m![Row8]>, Tdma>::new(),
            d,
            &copied,
        );
        let spm =
            Op::forward(
                &Transfer::<
                    SpmTensor<i32, m![1], m![Cl2], m![K16 % 4], m![Out16, K16 / 4, Row8]>,
                    Tdma,
                >::new(),
                d,
                &dm,
            );
        let back = Op::forward(
            &Transfer::<Dm<i32, m![1], Sl, m![Row8]>, Tdma>::new(),
            d,
            &spm,
        );
        Op::forward(
            &Transfer::<Hbm<i32, m![1], m![Cl2, Out16, K16, Row8]>, Tdma>::new(),
            d,
            &back,
        )
    }

    /// Single-op `Transfer` `Switch<Sub>` / `Switch<Main>` `Dm -> Vrf` and `Transfer<Scaled>` quant.
    #[device(chip = 1)]
    fn proof_transfer_switch_vrf_and_quant(
        d: &mut Device,
        a: &Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, K128]>,
        sw_in: &Hbm<bf16, m![1], m![Cl2, K128 / 16, K32, R64, Out8, K128 % 16]>,
    ) -> (
        Hbm<f8e4m3, m![1], m![Cl2, Out8, K32, R64 % 8, R64 / 8, K128]>,
        Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, R64, K128]>,
    ) {
        let dm_a = Op::forward(
            &Transfer::<Dm<bf16, m![1], Sl, m![R64, K128]>, Tdma>::new(),
            d,
            a,
        );
        let dm_sw = Op::forward(
            &Transfer::<Dm<bf16, m![1], m![K128 / 16, K32], m![R64, Out8, K128 % 16]>, Tdma>::new(),
            d,
            sw_in,
        );

        let q_sw = Op::forward(
            &Transfer::<
                Scaled<
                    Dm<f8e4m3, m![1], m![Out8, K32], m![R64 % 8, R64 / 8, K128]>,
                    Dm<f32, m![1], m![Out8, K32], m![K128 / 128, R64]>,
                    Fp8Block,
                >,
                Switch<Main>,
            >::new(),
            d,
            &dm_sw,
        );

        let q_ch = Op::forward(
            &Transfer::<
                Scaled<
                    Dm<f8e4m3, m![1], Sl, m![R64, K128]>,
                    Dm<f32, m![1], Sl, m![R64]>,
                    Fp8Channel,
                >,
                Direct<Main>,
            >::new(),
            d,
            &dm_a,
        );

        let _vrf_sw = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![R64]>, Switch<Sub>>::new(),
            d,
            &q_ch.scales,
        );
        (
            Op::forward(
                &Transfer::<
                    Hbm<f8e4m3, m![1], m![Cl2, Out8, K32, R64 % 8, R64 / 8, K128]>,
                    Tdma,
                >::new(),
                d,
                &q_sw.codes,
            ),
            Op::forward(
                &Transfer::<Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, R64, K128]>, Tdma>::new(),
                d,
                &q_ch.codes,
            ),
        )
    }

    /// Single-op `Native` BF16 `Contract` (Weight-in-TRF `[Row, Out]` + Act-in-TRF `[Row, Out]`).
    #[device(chip = 1)]
    fn proof_contract_native_bf16(
        d: &mut Device,
        a: &Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, K64]>,
        w_trf: &Hbm<bf16, m![1], m![Cl2, Out16, K16, Out64 % 8, Out64 / 8, K64]>,
        a_trf: &Hbm<bf16, m![1], m![Cl2, Out16, K16, R64 % 8, R64 / 8, K64]>,
        w_dm: &Hbm<bf16, m![1], m![Cl2, Out16, K16, Out64, K64]>,
    ) -> (
        Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, Out64]>,
        Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, Out64]>,
    ) {
        let dm_a = Op::forward(
            &Transfer::<Dm<bf16, m![1], Sl, m![R64, K64]>, Tdma>::new(),
            d,
            a,
        );
        let dm_wt = Op::forward(
            &Transfer::<Dm<bf16, m![1], Sl, m![Out64 % 8, Out64 / 8, K64]>, Tdma>::new(),
            d,
            w_trf,
        );
        let wt = Op::forward(
            &Transfer::<Trf<bf16, m![1], Sl, m![Out64 % 8], m![Out64 / 8, K64]>, Direct<Sub>>::new(
            ),
            d,
            &dm_wt,
        );
        let out_w = Op::forward(
            &Contract::<Dm<bf16, m![1], Sl, m![R64, Out64]>, Direct<Main>>::new(),
            d,
            (&dm_a, &wt),
        );

        let dm_at = Op::forward(
            &Transfer::<Dm<bf16, m![1], Sl, m![R64 % 8, R64 / 8, K64]>, Tdma>::new(),
            d,
            a_trf,
        );
        let at = Op::forward(
            &Transfer::<Trf<bf16, m![1], Sl, m![R64 % 8], m![R64 / 8, K64]>, Direct<Sub>>::new(),
            d,
            &dm_at,
        );
        let dm_w = Op::forward(
            &Transfer::<Dm<bf16, m![1], Sl, m![Out64, K64]>, Tdma>::new(),
            d,
            w_dm,
        );
        let out_a = Op::forward(
            &Contract::<Dm<bf16, m![1], Sl, m![R64, Out64]>, Direct<Main>>::new(),
            d,
            (&at, &dm_w),
        );
        (
            Op::forward(
                &Transfer::<Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, Out64]>, Tdma>::new(),
                d,
                &out_w,
            ),
            Op::forward(
                &Transfer::<Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, Out64]>, Tdma>::new(),
                d,
                &out_a,
            ),
        )
    }

    /// Single-op `Fp8Block` `Contract` (Weight-in-TRF `Direct` `[Out, Row]` & `Switch` `Broadcast1`).
    #[device(chip = 1)]
    fn proof_contract_fp8_block(
        d: &mut Device,
        a_dm: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, R64, K128]>,
        a_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, R64]>,
        w_trf: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, Out256 % 8, Out256 / 8, K128]>,
        w_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, Out256]>,
        sw_a: &Hbm<f8e4m3, m![1], m![Cl2, Out16 / 4, Qtr4, K16, Row8, K128]>,
        sw_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, Row8, Qtr4]>,
    ) -> (
        Hbm<bf16, m![1], m![Cl2, Out16, Out256 / 16, Out256 % 16, R64]>,
        Hbm<f32, m![1], m![Cl2, Out16, Out256 / 16, Row8, Qtr4, Out256 % 16]>,
    ) {
        let a_c = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![R64, K128]>, Tdma>::new(),
            d,
            a_dm,
        );
        let a_s_dm = Op::forward(
            &Transfer::<Dm<f32, m![1], Sl, m![R64]>, Tdma>::new(),
            d,
            a_sc,
        );
        let a_s = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![R64]>, Direct<Sub>>::new(),
            d,
            &a_s_dm,
        );
        let w_dm = Scaled::<_, _, Fp8Block>::new(
            Op::forward(
                &Transfer::<Dm<f8e4m3, m![1], Sl, m![Out256 % 8, Out256 / 8, K128]>, Tdma>::new(),
                d,
                w_trf,
            ),
            Op::forward(
                &Transfer::<Dm<f32, m![1], Sl, m![Out256]>, Tdma>::new(),
                d,
                w_sc,
            ),
        );
        let weight = Op::forward(
            &Transfer::<
                Scaled<
                    Trf<f8e4m3, m![1], Sl, m![Out256 % 8], m![Out256 / 8, K128]>,
                    Vrf<m![1], Sl, m![Out256]>,
                    Fp8Block,
                >,
                Direct<Sub>,
            >::new(),
            d,
            &w_dm,
        );

        let act = Scaled::<_, _, Fp8Block>::new(a_c, a_s);
        let out_col = Op::forward(
            &Contract::<Dm<bf16, m![1], DstSl, m![Out256 % 16, R64]>, Direct<Main>>::new(),
            d,
            (&act, &weight),
        );

        let sw_c = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], m![Out16 / 4, Qtr4, K16], m![Row8, K128]>, Tdma>::new(),
            d,
            sw_a,
        );
        let sw_s_dm = Op::forward(
            &Transfer::<Dm<f32, m![1], Sl, m![Row8, Qtr4]>, Tdma>::new(),
            d,
            sw_sc,
        );
        let sw_s = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![Row8, Qtr4]>, Direct<Sub>>::new(),
            d,
            &sw_s_dm,
        );
        let sw_act = Scaled::<_, _, Fp8Block>::new(sw_c, sw_s);
        let out_sw = Op::forward(
            &Contract::<Dm<f32, m![1], DstSl, m![Row8, Qtr4, Out256 % 16]>, Switch<Main>>::new(),
            d,
            (&sw_act, &weight),
        );

        (
            Op::forward(
                &Transfer::<Hbm<bf16, m![1], m![Cl2, Out16, Out256 / 16, Out256 % 16, R64]>, Tdma>::new(),
                d,
                &out_col,
            ),
            Op::forward(
                &Transfer::<
                    Hbm<f32, m![1], m![Cl2, Out16, Out256 / 16, Row8, Qtr4, Out256 % 16]>,
                    Tdma,
                >::new(),
                d,
                &out_sw,
            ),
        )
    }

    /// Single-op `Fp8Channel` `Contract` (Weight-in-TRF & Act-in-TRF over `K384` without 128-split).
    #[device(chip = 1)]
    fn proof_contract_fp8_channel(
        d: &mut Device,
        a_dm: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, R64, K384]>,
        a_trf: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, R64 % 8, R64 / 8, K384]>,
        a_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, R64]>,
        w_trf: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, Out64 % 8, Out64 / 8, K384]>,
        w_dm: &Hbm<f8e4m3, m![1], m![Cl2, Out16, K16, Out64, K384]>,
        w_sc: &Hbm<f32, m![1], m![Cl2, Out16, K16, Out64]>,
    ) -> (
        Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, Out64]>,
        Hbm<bf16, m![1], m![Cl2, Out16, K16, Out64, R64]>,
    ) {
        let a_s_dm = Op::forward(
            &Transfer::<Dm<f32, m![1], Sl, m![R64]>, Tdma>::new(),
            d,
            a_sc,
        );
        let a_s = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![R64]>, Direct<Sub>>::new(),
            d,
            &a_s_dm,
        );
        let w_s_dm = Op::forward(
            &Transfer::<Dm<f32, m![1], Sl, m![Out64]>, Tdma>::new(),
            d,
            w_sc,
        );
        let w_s = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![Out64]>, Direct<Sub>>::new(),
            d,
            &w_s_dm,
        );

        let a_c = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![R64, K384]>, Tdma>::new(),
            d,
            a_dm,
        );
        let wt_dm = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![Out64 % 8, Out64 / 8, K384]>, Tdma>::new(),
            d,
            w_trf,
        );
        let wt = Op::forward(
            &Transfer::<Trf<f8e4m3, m![1], Sl, m![Out64 % 8], m![Out64 / 8, K384]>, Direct<Sub>>::new(
            ),
            d,
            &wt_dm,
        );
        let out_w = Op::forward(
            &Contract::<Dm<bf16, m![1], Sl, m![R64, Out64]>, Direct<Main>>::new(),
            d,
            (
                &Scaled::<_, _, Fp8Channel>::new(a_c, a_s),
                &Scaled::<_, _, Fp8Channel>::new(wt, w_s),
            ),
        );

        let a_s2 = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![R64]>, Direct<Sub>>::new(),
            d,
            &a_s_dm,
        );
        let w_s2 = Op::forward(
            &Transfer::<Vrf<m![1], Sl, m![Out64]>, Direct<Sub>>::new(),
            d,
            &w_s_dm,
        );
        let at_dm = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![R64 % 8, R64 / 8, K384]>, Tdma>::new(),
            d,
            a_trf,
        );
        let at = Op::forward(
            &Transfer::<Trf<f8e4m3, m![1], Sl, m![R64 % 8], m![R64 / 8, K384]>, Direct<Sub>>::new(),
            d,
            &at_dm,
        );
        let wc = Op::forward(
            &Transfer::<Dm<f8e4m3, m![1], Sl, m![Out64, K384]>, Tdma>::new(),
            d,
            w_dm,
        );
        let out_a = Op::forward(
            &Contract::<Dm<bf16, m![1], Sl, m![Out64, R64]>, Direct<Main>>::new(),
            d,
            (
                &Scaled::<_, _, Fp8Channel>::new(at, a_s2),
                &Scaled::<_, _, Fp8Channel>::new(wc, w_s2),
            ),
        );
        (
            Op::forward(
                &Transfer::<Hbm<bf16, m![1], m![Cl2, Out16, K16, R64, Out64]>, Tdma>::new(),
                d,
                &out_w,
            ),
            Op::forward(
                &Transfer::<Hbm<bf16, m![1], m![Cl2, Out16, K16, Out64, R64]>, Tdma>::new(),
                d,
                &out_a,
            ),
        )
    }

    /// Instantiates every single-op proof (`Transfer`, `Quantize`, `Native`, `Fp8Block`, `Fp8Channel`).
    #[test]
    fn single_op_compile_proofs() {
        let _ = (
            proof_transfer_all_7_switches,
            proof_transfer_dma_and_collectives,
            proof_transfer_spm_and_hbm_copy,
            proof_transfer_switch_vrf_and_quant,
            proof_contract_native_bf16,
            proof_contract_fp8_block,
            proof_contract_fp8_block_act_trf_3block,
            proof_contract_fp8_channel,
        );
    }

    #[test]
    fn classifies_row_major_out_major_and_unit_shards() {
        axes![R8 = 8, Other8 = 8];
        let row_maj = classify_dst(
            Symbol::<R8>::MAP,
            Symbol::<Out64>::MAP,
            <m![R8, Out64]>::MAP,
        );
        assert!(matches!(
            row_maj,
            Some(DstLayout {
                order: DstOrder::RowMajor,
                rows,
                out,
            }) if rows.size() == 8 && out.size() == 64
        ));
        let out_maj = classify_dst(
            Symbol::<R8>::MAP,
            Symbol::<Out64>::MAP,
            <m![Out64, R8]>::MAP,
        );
        assert!(matches!(
            out_maj,
            Some(DstLayout {
                order: DstOrder::OutMajor,
                rows,
                out,
            }) if rows.size() == 8 && out.size() == 64
        ));
        let unit_row = classify_dst(
            Symbol::<R8>::MAP,
            Symbol::<Out64>::MAP,
            Symbol::<Out64>::MAP,
        );
        assert!(matches!(
            unit_row,
            Some(DstLayout {
                order: DstOrder::RowMajor,
                rows,
                out,
            }) if rows.size() == 1 && out.size() == 64
        ));
        let sharded_row = classify_dst(
            Symbol::<R64>::MAP,
            Symbol::<Out64>::MAP,
            <m![R64 % 8, Out64]>::MAP,
        );
        assert!(matches!(
            sharded_row,
            Some(DstLayout {
                order: DstOrder::RowMajor,
                rows,
                out,
            }) if rows.size() == 8 && out.size() == 64
        ));
        let unrelated = classify_dst(
            Symbol::<R8>::MAP,
            Symbol::<Out64>::MAP,
            <m![Other8, Out64]>::MAP,
        );
        assert!(unrelated.is_none());
        assert!(!needs_dm_transpose_weight::<
            bf16,
            Symbol<R8>,
            Symbol<Out64>,
            m![R8, Out64],
        >());
        assert!(needs_dm_transpose_weight::<
            bf16,
            Symbol<R8>,
            Symbol<Out64>,
            m![Out64, R8],
        >());
        assert!(!needs_dm_transpose_weight::<
            bf16,
            Symbol<R8>,
            Symbol<Out64>,
            Symbol<Out64>,
        >());
    }
}

mod dst_layout_proof {
    use furiosa_opt_std::prelude::*;

    use super::{
        DstLayout, DstOrder, WeightDstOut, WeightDstRows, classify_dst, needs_dm_transpose_weight,
    };
    use crate::ops::transfer::ConstMapping;

    axes![R8 = 8, R64 = 64, Out64 = 64, Other8 = 8];

    const _: () = {
        assert!(matches!(
            classify_dst(
                Symbol::<R8>::MAP,
                Symbol::<Out64>::MAP,
                <m![R8, Out64]>::MAP
            ),
            Some(DstLayout {
                order: DstOrder::RowMajor,
                rows,
                out,
            }) if rows.size() == 8 && out.size() == 64
        ));
        assert!(matches!(
            classify_dst(
                Symbol::<R8>::MAP,
                Symbol::<Out64>::MAP,
                <m![Out64, R8]>::MAP
            ),
            Some(DstLayout {
                order: DstOrder::OutMajor,
                rows,
                out,
            }) if rows.size() == 8 && out.size() == 64
        ));
        assert!(matches!(
            classify_dst(Symbol::<R8>::MAP, Symbol::<Out64>::MAP, Symbol::<Out64>::MAP),
            Some(DstLayout {
                order: DstOrder::RowMajor,
                rows,
                out,
            }) if rows.size() == 1 && out.size() == 64
        ));
        assert!(matches!(
            classify_dst(
                Symbol::<R64>::MAP,
                Symbol::<Out64>::MAP,
                <m![R64 % 8, Out64]>::MAP
            ),
            Some(DstLayout {
                order: DstOrder::RowMajor,
                rows,
                out,
            }) if rows.size() == 8 && out.size() == 64
        ));
        assert!(WeightDstRows::<Symbol<Out64>, m![R64 % 8, Out64]>::SIZE == 8);
        assert!(WeightDstOut::<Symbol<Out64>, m![R64 % 8, Out64]>::SIZE == 64);
        assert!(
            <m![{ m![R64 % 8, Out64] } / ({ Symbol<WeightDstOut<Symbol<Out64>, m![R64 % 8, Out64]>> })]>::MAP
                .eq(<m![R64 % 8]>::MAP)
        );
        assert!(
            <m![{ m![R64 % 8, Out64] } % ({ Symbol<WeightDstOut<Symbol<Out64>, m![R64 % 8, Out64]>> })]>::MAP
                .eq(Symbol::<Out64>::MAP)
        );
        assert!(
            classify_dst(
                Symbol::<R8>::MAP,
                Symbol::<Out64>::MAP,
                <m![Other8, Out64]>::MAP
            )
            .is_none()
        );
        assert!(needs_dm_transpose_weight::<
            bf16,
            Symbol<R8>,
            Symbol<Out64>,
            m![Out64, R8],
        >());
        assert!(!needs_dm_transpose_weight::<
            bf16,
            Symbol<R8>,
            Symbol<Out64>,
            m![R8, Out64],
        >());
    };
}
