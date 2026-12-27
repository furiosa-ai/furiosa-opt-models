//! Batched BF16 `Contract` ports preserving group digit `G`.

use core::any::type_name;

use furiosa_opt_std::prelude::*;

use super::layout::Layout;
use super::{LANES, TRF_HALF};
use crate::ops::primitives::method::SLICES;
use crate::tensor::map::{AxisFactor, ConstMapping};

mod bf16;

pub(super) type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
pub(super) type Trf<D, X, C, S, L, E> = TrfTensor<D, X, C, S, L, E>;

/// Compile-time layout and slice-reduction legality checks for batched `Contract`.
pub(super) struct Check;

impl Check {
    pub(super) const fn is_natural<
        G: ConstMapping,
        O: ConstMapping,
        I: ConstMapping,
        L: ConstMapping,
        D: ConstMapping,
    >() -> bool {
        D::MAP.eq(G::MAP.concat(O::MAP).concat(I::MAP).concat(L::MAP))
    }

    pub(super) const fn is_packed<
        G: ConstMapping,
        O: ConstMapping,
        I: ConstMapping,
        L: ConstMapping,
        D: ConstMapping,
    >(
        po: usize,
    ) -> bool {
        if po <= 1 || !O::SIZE.is_multiple_of(po) {
            return false;
        }
        let (o_hi, o_lo) = O::MAP.split_tail(po);
        D::MAP.eq(G::MAP
            .concat(o_hi)
            .concat(I::MAP)
            .concat(o_lo)
            .concat(L::MAP))
    }

    pub(super) const fn layout_packet<
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        G: ConstMapping,
        O: ConstMapping,
        I: ConstMapping,
        L: ConstMapping,
        K: AxisFactor,
        D: ConstMapping,
        const ELEM_BYTES: usize,
        const KA: usize,
    >(
        po: usize,
        k_step: usize,
    ) -> bool {
        let bounds = C::SIZE <= 2 && S::SIZE <= SLICES && DstS::SIZE <= SLICES;
        let align =
            L::SIZE == LANES && K::SIZE >= KA && k_step > 0 && K::SIZE.is_multiple_of(k_step);
        let trf_fits = L::SIZE * G::SIZE * I::SIZE * K::SIZE * ELEM_BYTES <= TRF_HALF;
        let nat = G::MAP.concat(O::MAP).concat(I::MAP).concat(L::MAP);
        let tr = G::MAP.concat(I::MAP).concat(L::MAP).concat(O::MAP);
        let packed = Self::is_packed::<G, O, I, L, D>(po);
        let std_dst = D::MAP.eq(nat)
            || packed
            || (D::MAP.eq(tr) && O::SIZE >= 4 && O::SIZE.is_multiple_of(4));
        let std_slice =
            S::MAP.eq(DstS::MAP) || S::MAP.reduces_only_axis(DstS::MAP, type_name::<K::Axis>());
        if std_dst && std_slice {
            return bounds && align && trf_fits;
        }
        let scatter_slice = G::SIZE == 1
            && DstS::SIZE == S::SIZE
            && !DstS::MAP.has_axis(type_name::<K::Axis>())
            && DstS::MAP.axes_in(S::MAP, O::MAP, I::MAP);
        let scatter_dst = if Layout::packed_act::<O, I, L, D>(po) {
            true
        } else {
            let out_major = Layout::act_out_major::<L, D>();
            let dst_rows = Layout::act_rows::<O, L, D>();
            let rows = I::SIZE * L::SIZE;
            dst_rows >= L::SIZE
                && dst_rows.is_multiple_of(L::SIZE)
                && rows.is_multiple_of(dst_rows)
                && D::SIZE.is_multiple_of(dst_rows)
                && O::SIZE.is_multiple_of(D::SIZE / dst_rows)
                && (out_major || (D::SIZE / dst_rows).is_multiple_of(LANES))
        };
        bounds && align && trf_fits && scatter_slice && scatter_dst
    }

    pub(super) fn check_packed<
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        G: ConstMapping,
        O: ConstMapping,
        I: ConstMapping,
        L: ConstMapping,
        K: AxisFactor,
        D: ConstMapping,
        Po: Count,
        const ELEM_BYTES: usize,
        const KA: usize,
    >() {
        const {
            assert!(
                L::SIZE * G::SIZE * I::SIZE * K::SIZE * ELEM_BYTES <= TRF_HALF,
                "batched Contract TRF operand exceeds 32 KiB half-bank"
            );
            assert!(
                layout_valid_packed::<C, S, DstS, G, O, I, L, K, D, ELEM_BYTES, KA>(Po::SIZE),
                "batched Contract layout, alignment, or slice-reduction check failed"
            );
        }
    }
}

/// Validates an unpacked batched `Contract` layout against hardware and reduction bounds.
pub const fn layout_valid<
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: ConstMapping,
    O: ConstMapping,
    I: ConstMapping,
    L: ConstMapping,
    K: AxisFactor,
    D: ConstMapping,
    const ELEM_BYTES: usize,
    const KA: usize,
>() -> bool {
    layout_valid_packed::<C, S, DstS, G, O, I, L, K, D, ELEM_BYTES, KA>(1)
}

/// Validates a packet-packed batched `Contract` layout with packet width `po`.
pub const fn layout_valid_packed<
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: ConstMapping,
    O: ConstMapping,
    I: ConstMapping,
    L: ConstMapping,
    K: AxisFactor,
    D: ConstMapping,
    const ELEM_BYTES: usize,
    const KA: usize,
>(
    po: usize,
) -> bool {
    let k_step = if po > 1 && KA.is_multiple_of(po) {
        KA / po
    } else {
        KA
    };
    Check::layout_packet::<C, S, DstS, G, O, I, L, K, D, ELEM_BYTES, KA>(po, k_step)
}
