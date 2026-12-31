//! The packets and the destination layouts that a [`Contract`](super::Contract) derives from its
//! operands.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contract, DPE_ACC_CAPACITY, DPE_CHUNK_BYTES, LANES, Operand, TRF_HALF};
use crate::primitives::hardware::engine::{SLICES, Transport};
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::tensor::layout::{Packet, SizeOf};

/// Bytes a fused transpose turns: one packet of the engine.
const FLIT: usize = 32;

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

impl<const PART: PacketPart, W: Operand<true>, T: Operand, const ELEM_BYTES: usize> AxisName
    for PacketDim<PART, W, T, ELEM_BYTES>
{
    const NAME: Ident = Ident::new(match PART {
        PacketPart::FetchPo => "FetchPo",
        PacketPart::KStep => "PacketKStep",
        PacketPart::Pk => "PacketPk",
        PacketPart::Po => "PacketPo",
    });
    const SIZE: usize = {
        let Split { po, pk } = Split::of::<W, T, ELEM_BYTES>();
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

pub(super) type DstOutRow<O, L, D> = m![{ D } % ({ Symbol<ActDst<{ DstPart::Out }, O, L, D>> })];
pub(super) type DstOutCol<O, L, D> = m![{ D } / ({ Symbol<ActDst<{ DstPart::Rows }, O, L, D>> })];
pub(super) type DstTrfRow<O, L, D> =
    m![{ D } / ({ Symbol<ActDst<{ DstPart::Out }, O, L, D>> }) / ({ Symbol<SizeOf<L>> })];
pub(super) type DstTrfCol<O, L, D> =
    m![{ D } % ({ Symbol<ActDst<{ DstPart::Rows }, O, L, D>> }) / ({ Symbol<SizeOf<L>> })];

/// The packets of sums staged as `[Out, Rows, Lane]`, turned into `D` with the outputs innermost.
pub(super) type OutsTurned<D, O, L, E> = Packets<
    m![{ DstTrfRow<O, L, E> }, { DstOutRow<O, L, E> }],
    m![{ L } # ({ Symbol<Packet<D>> })],
    Turned<
        m![
            { DstTrfRow<O, L, E> },
            { DstOutRow<O, L, E> } / ({ <D as CommitScalar>::Word }),
            { L }
        ],
        m![{ DstOutRow<O, L, E> } % ({ <D as CommitScalar>::Word })],
    >,
    m![{ DstTrfRow<O, L, E> }, { DstOutRow<O, L, E> }],
    L,
>;

/// Inputs of an unsplit packet: `MOST`, or the most that divide a slice's `K` where only split
/// packets run.
#[derive(Clone, Debug)]
pub(super) struct Unsplit<K, const MOST: usize>(PhantomData<fn() -> K>);

impl<K: M + 'static, const MOST: usize> AxisName for Unsplit<K, MOST> {
    const NAME: Ident = Ident::new("Unsplit");
    const SIZE: usize = {
        let mut inputs = MOST;
        while !K::SIZE.is_multiple_of(inputs) {
            inputs /= 2;
        }
        inputs
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub(super) enum DstPart {
    Out,
    Rows,
}

/// The rows in registers, or the outputs of the streamed weight, that `DstElem` holds.
#[derive(Clone, Debug)]
pub(super) struct ActDst<const PART: DstPart, OutSlice, Lane, DstElem>(
    PhantomData<(OutSlice, Lane, DstElem)>,
);

impl<const PART: DstPart, OutSlice: M + 'static, Lane: M + 'static, DstElem: M + 'static> AxisName
    for ActDst<PART, OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new(match PART {
        DstPart::Out => "ActDstOut",
        DstPart::Rows => "ActDstRows",
    });
    const SIZE: usize = {
        let rows = ActDst::<{ DstPart::Rows }, OutSlice, Lane, DstElem>::rows();
        match PART {
            DstPart::Out => DstElem::SIZE / rows,
            DstPart::Rows => rows,
        }
    };
}

impl<OutSlice: M + 'static, Lane: M + 'static, DstElem: M + 'static>
    ActDst<{ DstPart::Rows }, OutSlice, Lane, DstElem>
{
    const fn rows() -> usize {
        if Self::out_major() {
            DstElem::CONST
                .split_trailing_disjoint(OutSlice::CONST)
                .1
                .size()
        } else {
            DstElem::CONST
                .split_leading_disjoint(OutSlice::CONST)
                .0
                .size()
        }
    }

    /// Whether the outputs come before the rows, whose lanes are innermost.
    pub(super) const fn out_major() -> bool {
        matches!(
            DstElem::CONST.try_split_tail(Lane::SIZE),
            Some((_, tail)) if tail.eq(Lane::CONST)
        )
    }

    /// Refuses a destination that is not whole rows of `Rows` by a part of the outputs.
    pub(super) fn check<Rows: M + 'static>() {
        const {
            let out_major = Self::out_major();
            let dst_rows = Self::rows();
            let dst_out = DstElem::SIZE / dst_rows;
            assert!(
                OutSlice::CONST.disjoint(Rows::CONST),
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

    /// Whether the rows take a pass of their own to turn.
    pub(super) const fn turns<DstD: MaterializableScalar>(split_k: bool) -> bool {
        let rows = Self::rows() / Lane::SIZE;
        if Self::out_major() {
            false
        } else if split_k {
            rows > 1
        } else {
            rows > FLIT / (LANES * size_of::<DstD>())
        }
    }
}

/// The outputs of a packet, and the elements of `K` for each.
#[derive(Clone, Copy, Debug)]
pub(super) struct Split {
    pub(super) po: usize,
    pub(super) pk: usize,
}

impl Split {
    /// Whether packets of elements of `bytes` pack so, within the accumulators of a DPE
    /// (`8 * inner_time * po <= 1024`).
    const fn fits(
        self,
        bytes: usize,
        k_slice: usize,
        out_slice: usize,
        inner_time: usize,
        lane: usize,
    ) -> bool {
        let po_ok = matches!(self.po, 1 | 2 | 4 | 8);
        let pk_ok = if bytes == 1 {
            matches!(self.pk, 64 | 32 | 16 | 8)
        } else if bytes == 2 {
            matches!(self.pk, 32 | 16 | 8)
        } else {
            false
        };
        let pkt_bytes = self.po * self.pk * bytes;
        let pkt_ok = matches!(pkt_bytes, 32 | 64);
        let k_min = DPE_CHUNK_BYTES / bytes;
        let k_ok = k_slice >= k_min && k_slice.is_multiple_of(self.pk);
        let out_ok = out_slice > 0 && out_slice.is_multiple_of(self.po);
        let acc_ok = lane == LANES && LANES * inner_time * self.po <= DPE_ACC_CAPACITY;
        po_ok && pk_ok && pkt_ok && k_ok && out_ok && acc_ok
    }

    /// How the operands split a packet.
    pub(super) const fn of<W: Operand<true>, T: Operand, const ELEM_BYTES: usize>() -> Self {
        let chunk = DPE_CHUNK_BYTES / ELEM_BYTES;
        if W::SPLIT > 0 {
            Split {
                po: W::Inner::SIZE,
                pk: W::SPLIT,
            }
        } else if let Some(po) = chunk.checked_div(T::SPLIT) {
            Split { po, pk: T::SPLIT }
        } else {
            Split { po: 1, pk: chunk }
        }
    }

    /// Whether a packet of elements of `bytes` holds several outputs, or less of `K` than a chunk.
    pub(super) const fn is_packed(self, bytes: usize) -> bool {
        self.po > 1 || self.pk < DPE_CHUNK_BYTES / bytes
    }

    /// Refuses operands whose packets do not contract.
    pub(super) fn check<W: Operand<true>, T: Operand, Lane: M, const ELEM_BYTES: usize>() {
        const {
            let () = W::VALID;
            let () = T::VALID;
            let Split { po, pk } = Self::of::<W, T, ELEM_BYTES>();
            let flit = (DPE_CHUNK_BYTES / 2) / ELEM_BYTES;
            assert!(
                W::K::CONST.eq(T::K::CONST),
                "Act-in-TRF weight K axis must match TRF K axis"
            );
            assert!(
                W::SPLIT == 0
                    || T::SPLIT == 0
                    || T::SPLIT == W::SPLIT
                    || T::SPLIT.is_multiple_of(W::SPLIT),
                "packet-packed weight Pk must divide split-K TRF Pk"
            );
            assert!(
                W::SPLIT > 0 || po == 1 || pk == flit,
                "unpacked DM weights only support Po=2 at one-flit Pk; packet-pack weights for finer Pk"
            );
            assert!(
                Split { po, pk }.fits(
                    ELEM_BYTES,
                    T::K::SIZE,
                    W::Rows::SIZE,
                    T::Inner::SIZE,
                    Lane::SIZE,
                ),
                "Contract (Po, Pk) packet geometry or 8 * InnerTime * Po <= 1024 accumulator bound failed"
            );
        }
    }

    /// Whether a pass lands its outputs in each packet of `DstElem`, every digit in its operand.
    pub(super) const fn lands<
        OutSlice: M + 'static,
        TrfRows: M + 'static,
        Lane: M + 'static,
        DstElem: M + 'static,
    >(
        self,
    ) -> bool {
        if self.po <= 1 || !DstElem::SIZE.is_multiple_of(Lane::SIZE) {
            return false;
        }
        let Some((head, tail)) = DstElem::CONST.try_split_tail(Lane::SIZE) else {
            return false;
        };
        if !tail.eq(Lane::CONST) {
            return false;
        }
        let Some((hi_and_rows, out_lo)) = head.try_split_tail(self.po) else {
            return false;
        };
        if !OutSlice::CONST.contains_map(out_lo) {
            return false;
        }
        let (out_hi, dst_trf_rows) = hi_and_rows.split_trailing_disjoint(OutSlice::CONST);
        if out_hi.is_empty() || !OutSlice::CONST.contains_map(out_hi) {
            return false;
        }
        let dst_out = out_hi.concat(out_lo);
        OutSlice::SIZE.is_multiple_of(dst_out.size())
            && dst_out.size().is_multiple_of(self.po)
            && (dst_trf_rows.is_empty()
                || (TrfRows::CONST.contains_map(dst_trf_rows)
                    && TrfRows::SIZE.is_multiple_of(dst_trf_rows.size())))
    }
}

impl<Dst, const BY: Transport> Contract<Dst, BY> {
    /// Refuses a step that exceeds a slice, its registers or the lanes.
    pub(super) fn check_step<
        Cluster: M,
        Slice: M + 'static,
        DstSlice: M + 'static,
        Rows: M + 'static,
        K: M,
        OutSlice: M + 'static,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Split::fits`] enforces packet byte width, alignment, and DPE accumulator capacity.
    #[test]
    fn validates_packet_geometry_and_acc_capacity() {
        assert!(Split { po: 1, pk: 64 }.fits(1, 128, 32, 4, 8));
        assert!(Split { po: 4, pk: 16 }.fits(1, 128, 32, 4, 8));
        assert!(Split { po: 2, pk: 16 }.fits(2, 64, 32, 4, 8));
        assert!(!Split { po: 8, pk: 8 }.fits(1, 128, 32, 17, 8));
        assert!(!Split { po: 3, pk: 16 }.fits(1, 128, 32, 4, 8));
    }
}
