//! Compile-time layout, slice-reduction, and scale-format checks for batched `Contract` ports.

use core::any::type_name;

use furiosa_opt_std::prelude::{Broadcast, Count, M};

use super::super::{
    LANES, TRF_HALF, act_out_major, act_rows_size, check_scales, is_packed_act_dst,
};
use crate::ops::scaled::{FormatKind, ScaleFormat};
use crate::ops::transfer::{AxisFactor, ConstMap, ConstMapping};
use crate::specialize::SLICES;

pub(super) const fn is_natural<
    G: ConstMapping,
    O: ConstMapping,
    I: ConstMapping,
    L: ConstMapping,
    D: ConstMapping,
>() -> bool {
    D::MAP.eq(G::MAP.concat(O::MAP).concat(I::MAP).concat(L::MAP))
}

pub(super) const fn is_packed_natural<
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
    let (o_hi, o_lo) = O::MAP.split_inner(po);
    D::MAP.eq(G::MAP
        .concat(o_hi)
        .concat(I::MAP)
        .concat(o_lo)
        .concat(L::MAP))
}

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
    layout_valid_packet::<C, S, DstS, G, O, I, L, K, D, ELEM_BYTES, KA>(po, k_step)
}

pub(super) const fn layout_valid_packet<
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
    let align = L::SIZE == LANES && K::SIZE >= KA && k_step > 0 && K::SIZE.is_multiple_of(k_step);
    let trf_fits = L::SIZE * G::SIZE * I::SIZE * K::SIZE * ELEM_BYTES <= TRF_HALF;
    let nat = G::MAP.concat(O::MAP).concat(I::MAP).concat(L::MAP);
    let tr = G::MAP.concat(I::MAP).concat(L::MAP).concat(O::MAP);
    let packed = is_packed_natural::<G, O, I, L, D>(po);
    let std_dst =
        D::MAP.eq(nat) || packed || (D::MAP.eq(tr) && O::SIZE >= 4 && O::SIZE.is_multiple_of(4));
    let std_slice =
        S::MAP.eq(DstS::MAP) || S::MAP.reduces_only_axis(DstS::MAP, type_name::<K::Axis>());
    if std_dst && std_slice {
        return bounds && align && trf_fits;
    }
    let scatter_slice = G::SIZE == 1
        && DstS::SIZE == S::SIZE
        && !DstS::MAP.has_axis(type_name::<K::Axis>())
        && DstS::MAP.axes_in(S::MAP, O::MAP, I::MAP);
    let scatter_dst = if is_packed_act_dst::<O, I, L, D>(po) {
        true
    } else {
        let out_major = act_out_major::<L, D>();
        let dst_rows = act_rows_size::<O, L, D>();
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

pub(super) fn check_layout<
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
>() {
    check_layout_packet::<C, S, DstS, G, O, I, L, K, D, Broadcast<1>, Broadcast<KA>, ELEM_BYTES, KA>(
    );
}

pub(super) fn check_layout_packed<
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

pub(super) fn check_layout_packet<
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
    KStep: M,
    const ELEM_BYTES: usize,
    const KA: usize,
>() {
    const {
        assert!(
            L::SIZE * G::SIZE * I::SIZE * K::SIZE * ELEM_BYTES <= TRF_HALF,
            "batched Contract TRF operand exceeds 32 KiB half-bank"
        );
        assert!(
            layout_valid_packet::<C, S, DstS, G, O, I, L, K, D, ELEM_BYTES, KA>(
                Po::SIZE,
                KStep::SIZE,
            ),
            "batched Contract layout, alignment, or slice-reduction check failed"
        );
    }
}

pub const fn scales_valid<
    F: ScaleFormat,
    G: ConstMapping,
    R: ConstMapping,
    O: ConstMapping,
    K: AxisFactor,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
>() -> bool {
    let g_ok = G::SIZE <= 1 || (ActSc::MAP.contains_map(G::MAP) && WtSc::MAP.contains_map(G::MAP));
    match F::KIND {
        FormatKind::Fp8Block => {
            if K::SIZE < 128 || !K::SIZE.is_multiple_of(128) {
                return false;
            }
            let base = g_ok
                && ActSc::MAP.disjoint(O::MAP)
                && WtSc::MAP.disjoint(R::MAP)
                && ActSc::MAP.axes_in(G::MAP, R::MAP, K::MAP)
                && WtSc::MAP.axes_in(G::MAP, O::MAP, K::MAP)
                && ActSc::MAP.contains_map(R::MAP);
            let k_ok = if K::SIZE > 128 {
                let (kb, k_in) = K::MAP.split_inner(128);
                ActSc::MAP.contains_map(kb)
                    && WtSc::MAP.contains_map(kb)
                    && ActSc::MAP.disjoint(k_in)
                    && WtSc::MAP.disjoint(k_in)
            } else {
                ActSc::MAP.disjoint(K::MAP) && WtSc::MAP.disjoint(K::MAP)
            };
            let o_ok = if O::SIZE > 128 {
                match O::MAP.try_split_inner(128) {
                    Some((ob, _)) => WtSc::MAP.contains_map(ob),
                    None => WtSc::MAP.contains_map(O::MAP),
                }
            } else {
                true
            };
            base && k_ok && o_ok
        }
        FormatKind::Fp8Channel => {
            K::SIZE >= 64
                && K::SIZE.is_multiple_of(8)
                && g_ok
                && ActSc::MAP.disjoint(O::MAP)
                && ActSc::MAP.disjoint(K::MAP)
                && WtSc::MAP.disjoint(R::MAP)
                && WtSc::MAP.disjoint(K::MAP)
                && ActSc::MAP.axes_in(G::MAP, R::MAP, ConstMap::unit())
                && WtSc::MAP.axes_in(G::MAP, O::MAP, ConstMap::unit())
                && ActSc::MAP.contains_map(R::MAP)
                && WtSc::MAP.contains_map(O::MAP)
        }
        FormatKind::NvFp4 => false,
    }
}

pub(super) const fn scales_valid_dst<
    F: ScaleFormat,
    DstS: ConstMapping,
    G: ConstMapping,
    R: ConstMapping,
    O: ConstMapping,
    K: AxisFactor,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
>(
    k_step: usize,
) -> bool {
    match F::KIND {
        FormatKind::Fp8Channel => {
            let g_ok =
                G::SIZE <= 1 || (ActSc::MAP.contains_map(G::MAP) && WtSc::MAP.contains_map(G::MAP));
            K::SIZE >= 64
                && k_step > 0
                && K::SIZE.is_multiple_of(k_step)
                && g_ok
                && ActSc::MAP.disjoint(O::MAP)
                && ActSc::MAP.disjoint(K::MAP)
                && WtSc::MAP.disjoint(R::MAP)
                && WtSc::MAP.disjoint(K::MAP)
                && ActSc::MAP.axes_in(G::MAP, R::MAP, ConstMap::unit())
                && WtSc::MAP.axes_in(G::MAP, O::MAP, ConstMap::unit())
                && DstS::MAP.concat(ActSc::MAP).contains_map(R::MAP)
                && DstS::MAP.concat(WtSc::MAP).contains_map(O::MAP)
        }
        FormatKind::Fp8Block | FormatKind::NvFp4 => scales_valid::<F, G, R, O, K, ActSc, WtSc>(),
    }
}

pub(super) fn check_split_scales<
    F: ScaleFormat,
    G: ConstMapping,
    R: ConstMapping,
    O: ConstMapping,
    K: AxisFactor,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
>() {
    check_scales::<ActSc, WtSc>();
    const {
        assert!(
            scales_valid::<F, G, R, O, K, ActSc, WtSc>(),
            "batched Contract scale coverage does not match format"
        );
    }
}

pub(super) fn check_split_scales_dst<
    F: ScaleFormat,
    DstS: ConstMapping,
    G: ConstMapping,
    R: ConstMapping,
    O: ConstMapping,
    K: AxisFactor,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
    KStep: M,
>() {
    check_scales::<ActSc, WtSc>();
    const {
        assert!(
            scales_valid_dst::<F, DstS, G, R, O, K, ActSc, WtSc>(KStep::SIZE),
            "batched Contract scale coverage does not match format"
        );
    }
}
