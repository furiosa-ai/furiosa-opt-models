//! Shared packet geometry, destination layout classification, and DM staging primitives for
//! [`Contract`](super::Contract).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    ActTrfElem, ContractScalar, DPE_ACC_CAPACITY, DPE_CHUNK_BYTES, LANES, TRF_HALF,
    VRF_SCALE_LIMIT, WeightDmElem,
};
use crate::ops::primitives::method::SLICES;
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::mapping;

#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub(super) enum PacketPart {
    FetchPo,
    KStep,
    Pk,
    Po,
}

#[derive(Clone, Debug)]
pub(super) struct PacketDim<const PART: PacketPart, W, T, const ELEM_BYTES: usize>(
    PhantomData<fn() -> (W, T)>,
);

impl<const PART: PacketPart, W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize> AxisName
    for PacketDim<PART, W, T, ELEM_BYTES>
{
    const NAME: Ident = Ident::new(match PART {
        PacketPart::FetchPo => "FetchPo",
        PacketPart::KStep => "PacketKStep",
        PacketPart::Pk => "PacketPk",
        PacketPart::Po => "PacketPo",
    });
    const SIZE: usize = {
        let (po, pk) = Packet::<W, T, ELEM_BYTES>::resolve();
        let unpacked = po == 1 && pk == DPE_CHUNK_BYTES / ELEM_BYTES;
        match PART {
            PacketPart::Po => {
                if unpacked {
                    2
                } else {
                    po
                }
            }
            PacketPart::Pk => {
                if unpacked {
                    (DPE_CHUNK_BYTES / 2) / ELEM_BYTES
                } else {
                    pk
                }
            }
            PacketPart::KStep => pk,
            PacketPart::FetchPo => {
                if unpacked {
                    1
                } else if po * pk * ELEM_BYTES == DPE_CHUNK_BYTES {
                    if po >= 2 { po / 2 } else { 1 }
                } else {
                    po
                }
            }
        }
    };
}

pub(super) type PacketPo<W, T, const B: usize> = PacketDim<{ PacketPart::Po }, W, T, B>;
pub(super) type PacketPk<W, T, const B: usize> = PacketDim<{ PacketPart::Pk }, W, T, B>;
pub(super) type PacketKStep<W, T, const B: usize> = PacketDim<{ PacketPart::KStep }, W, T, B>;
pub(super) type FetchPo<W, T, const B: usize> = PacketDim<{ PacketPart::FetchPo }, W, T, B>;

pub(super) type DstOutRow<O, L, D> = m![{ D } % ({ Symbol<ActDstOut<O, L, D>> })];
pub(super) type DstOutCol<O, L, D> = m![{ D } / ({ Symbol<ActDstRows<O, L, D>> })];
pub(super) type DstTrfRow<O, L, D> =
    m![{ D } / ({ Symbol<ActDstOut<O, L, D>> }) / ({ Symbol<SizeOf<L>> })];
pub(super) type DstTrfCol<O, L, D> =
    m![{ D } % ({ Symbol<ActDstRows<O, L, D>> }) / ({ Symbol<SizeOf<L>> })];

/// Compile-time `(Po, Pk)` DPE packet geometry resolver and legality checker.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Packet<W = (), T = (), const ELEM_BYTES: usize = 1>(PhantomData<fn() -> (W, T)>);

impl Packet {
    /// Validates `(Po, Pk)` packet-packing and DPE accumulator capacity (`8 * InnerTime * Po <= 1024`).
    pub(crate) const fn valid(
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
}

impl<W: WeightDmElem, T: ActTrfElem, const ELEM_BYTES: usize> Packet<W, T, ELEM_BYTES> {
    pub(super) const fn resolve() -> (usize, usize) {
        let chunk = DPE_CHUNK_BYTES / ELEM_BYTES;
        if W::PACKED_PK > 0 {
            (W::PACKED_PO, W::PACKED_PK)
        } else if let Some(po) = chunk.checked_div(T::SPLIT_PK) {
            (po, T::SPLIT_PK)
        } else {
            (1, chunk)
        }
    }

    pub(super) const fn is_packed() -> bool {
        let (po, pk) = Self::resolve();
        po > 1 || pk < DPE_CHUNK_BYTES / ELEM_BYTES
    }

    pub(super) fn check<Lane: M>() {
        const {
            let () = W::VALID;
            let () = T::VALID;
            let (po, pk) = Self::resolve();
            let flit = (DPE_CHUNK_BYTES / 2) / ELEM_BYTES;
            assert!(
                W::K::MAP.eq(T::K::MAP),
                "Act-in-TRF weight K axis must match TRF K axis"
            );
            assert!(
                W::PACKED_PK == 0
                    || T::SPLIT_PK == 0
                    || T::SPLIT_PK == W::PACKED_PK
                    || T::SPLIT_PK.is_multiple_of(W::PACKED_PK),
                "packet-packed weight Pk must divide split-K TRF Pk"
            );
            assert!(
                W::PACKED_PK > 0 || po == 1 || pk == flit,
                "unpacked DM weights only support Po=2 at one-flit Pk; packet-pack weights for finer Pk"
            );
            assert!(
                Packet::valid(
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
}

/// Inputs of an unsplit packet: a DPE chunk, or a flit where a slice's `K` is not whole chunks
/// and only split packets run.
#[derive(Clone, Debug)]
pub(super) struct Unsplit<K, const ELEM_BYTES: usize>(PhantomData<fn() -> K>);

impl<K: M + 'static, const ELEM_BYTES: usize> AxisName for Unsplit<K, ELEM_BYTES> {
    const NAME: Ident = Ident::new("Unsplit");
    const SIZE: usize = {
        let chunk = DPE_CHUNK_BYTES / ELEM_BYTES;
        if K::SIZE.is_multiple_of(chunk) {
            chunk
        } else {
            chunk / 2
        }
    };
}

/// Whether the rows and outputs of a contraction lie in its operands and destination as one pass
/// reads and writes them.
pub(super) struct Layout;

impl Layout {
    pub(super) const fn packed_act<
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
        let Some((head, tail)) = DstElem::MAP.try_split_tail(Lane::SIZE) else {
            return false;
        };
        if !tail.eq(Lane::MAP) {
            return false;
        }
        let Some((hi_and_rows, out_lo)) = head.try_split_tail(po) else {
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

    pub(super) fn check_step<
        Cluster: M,
        Slice: ConstMapping,
        DstSlice: ConstMapping,
        Rows: ConstMapping,
        K: M,
        OutSlice: ConstMapping,
        Lane: M,
        TrfOuter: M,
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
        const ELEM_BYTES: usize,
        const K_ALIGN: usize,
    >() {
        const {
            assert!(
                (K::SIZE * ELEM_BYTES).is_multiple_of(DPE_CHUNK_BYTES),
                "Contract K must be aligned to the 64B DPE chunk and format group"
            );
        }
        Self::check_step::<
            Cluster,
            Slice,
            DstSlice,
            Rows,
            K,
            OutSlice,
            Lane,
            TrfOuter,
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

    pub(super) const fn act_out_major<Lane: ConstMapping, DstElem: ConstMapping>() -> bool {
        matches!(
            DstElem::MAP.try_split_tail(Lane::SIZE),
            Some((_, tail)) if tail.eq(Lane::MAP)
        )
    }

    pub(super) const fn act_rows<
        OutSlice: ConstMapping,
        Lane: ConstMapping,
        DstElem: ConstMapping,
    >() -> usize {
        if Self::act_out_major::<Lane, DstElem>() {
            DstElem::MAP.trailing_disjoint_size(OutSlice::MAP)
        } else {
            DstElem::MAP.leading_disjoint_size(OutSlice::MAP)
        }
    }

    pub(super) const fn act_out<
        OutSlice: ConstMapping,
        Lane: ConstMapping,
        DstElem: ConstMapping,
    >() -> usize {
        DstElem::SIZE / Self::act_rows::<OutSlice, Lane, DstElem>()
    }

    pub(super) fn check_scatter<
        OutSlice: ConstMapping,
        Rows: ConstMapping,
        Lane: ConstMapping,
        DstElem: ConstMapping,
    >() {
        const {
            let out_major = Self::act_out_major::<Lane, DstElem>();
            let dst_rows = Self::act_rows::<OutSlice, Lane, DstElem>();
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

    pub(super) const fn scatter_transpose<
        DstD: ContractScalar,
        OutSlice: ConstMapping,
        Lane: ConstMapping,
        DstElem: ConstMapping,
    >(
        split_k: bool,
    ) -> bool {
        let out_major = Self::act_out_major::<Lane, DstElem>();
        let dst_trf_rows = Self::act_rows::<OutSlice, Lane, DstElem>() / Lane::SIZE;
        if out_major {
            false
        } else if split_k {
            dst_trf_rows > 1
        } else {
            dst_trf_rows > DstD::FUSED_MAX_INNER
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ActDstRows<OutSlice, Lane, DstElem>(PhantomData<(OutSlice, Lane, DstElem)>);

impl<
    OutSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
> AxisName for ActDstRows<OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new("ActDstRows");
    const SIZE: usize = Layout::act_rows::<OutSlice, Lane, DstElem>();
}

#[derive(Clone, Debug)]
pub(super) struct ActDstOut<OutSlice, Lane, DstElem>(PhantomData<(OutSlice, Lane, DstElem)>);

impl<
    OutSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
> AxisName for ActDstOut<OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new("ActDstOut");
    const SIZE: usize = Layout::act_out::<OutSlice, Lane, DstElem>();
}

/// Shared DM widening, scatter, split, and out-major reorder commit primitives.
pub(super) struct Stage;

impl Stage {
    pub(super) fn reorder_major<DstD, Chips, Cluster, Slice, Out, Inner, Pkt, SrcElem, DstElem>(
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
            .collect::<m![{ Out }, { Inner }], m![{ Pkt } # ({ Symbol<mapping::Packet<DstD>> })]>()
            .commit_trim::<Pkt>()
            .commit_view(dst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Packet::valid` enforces packet byte width, alignment, and DPE accumulator capacity.
    #[test]
    fn validates_packet_geometry_and_acc_capacity() {
        assert!(Packet::valid(1, 64, 1, 128, 32, 4, 8));
        assert!(Packet::valid(4, 16, 1, 128, 32, 4, 8));
        assert!(Packet::valid(2, 16, 2, 64, 32, 4, 8));
        assert!(!Packet::valid(8, 8, 1, 128, 32, 17, 8));
        assert!(!Packet::valid(3, 16, 1, 128, 32, 4, 8));
    }
}
