//! Batched BF16 and format-explicit split-scaled FP8 `Contract` ports preserving group digit `G`.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use fp8::SplitActWt;

use super::layout::Layout;
use super::{ContractScalar, LANES, TRF_HALF};
use crate::specialize::SLICES;
use crate::tensor::map::{AxisFactor, ConstMap, ConstMapping};
use crate::tensor::scaled::{FormatKind, ScaleFormat};

mod bf16;
mod fp8;

pub(super) type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
pub(super) type Trf<D, X, C, S, L, E> = TrfTensor<D, X, C, S, L, E>;
pub(super) type Vrf<D, X, C, S, E> = VrfTensor<D, X, C, S, E>;
pub(super) type Widen<'a, X, C, S, T, L> = VectorTensor<
    'a,
    { Tu::Main },
    stage::Widen,
    f32,
    X,
    C,
    S,
    T,
    L,
    Fresh,
    { stage::VeOrder::IntraFirst },
>;

pub(super) struct BlockGroup<K>(PhantomData<fn() -> K>);

impl<K> Clone for BlockGroup<K> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<K> core::fmt::Debug for BlockGroup<K> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str("BlockGroup")
    }
}

impl<K: M + 'static> AxisName for BlockGroup<K> {
    const NAME: Ident = Ident::new("BlockGroup");
    const SIZE: usize = if K::SIZE > 128 { 128 } else { 64 };
}

/// Compile-time layout, slice-reduction, and scale-format legality checks for batched `Contract`.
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
        Self::check_packet::<
            C,
            S,
            DstS,
            G,
            O,
            I,
            L,
            K,
            D,
            Broadcast<1>,
            Broadcast<KA>,
            ELEM_BYTES,
            KA,
        >();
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

    pub(super) fn check_packet<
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
                Self::layout_packet::<C, S, DstS, G, O, I, L, K, D, ELEM_BYTES, KA>(
                    Po::SIZE,
                    KStep::SIZE,
                ),
                "batched Contract layout, alignment, or slice-reduction check failed"
            );
        }
    }

    pub(super) const fn scales_dst<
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
                let g_ok = G::SIZE <= 1
                    || (ActSc::MAP.contains_map(G::MAP) && WtSc::MAP.contains_map(G::MAP));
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
            FormatKind::Fp8Block | FormatKind::NvFp4 => {
                scales_valid::<F, G, R, O, K, ActSc, WtSc>()
            }
        }
    }

    pub(super) fn check_scales<
        F: ScaleFormat,
        G: ConstMapping,
        R: ConstMapping,
        O: ConstMapping,
        K: AxisFactor,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
    >() {
        Layout::check_scales::<ActSc, WtSc>();
        const {
            assert!(
                scales_valid::<F, G, R, O, K, ActSc, WtSc>(),
                "batched Contract scale coverage does not match format"
            );
        }
    }

    pub(super) fn check_scales_dst<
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
        Layout::check_scales::<ActSc, WtSc>();
        const {
            assert!(
                Self::scales_dst::<F, DstS, G, R, O, K, ActSc, WtSc>(KStep::SIZE),
                "batched Contract scale coverage does not match format"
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

/// Validates scale axis coverage for a batched `Contract` under format `F`.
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
                let (kb, k_in) = K::MAP.split_tail(128);
                ActSc::MAP.contains_map(kb)
                    && WtSc::MAP.contains_map(kb)
                    && ActSc::MAP.disjoint(k_in)
                    && WtSc::MAP.disjoint(k_in)
            } else {
                ActSc::MAP.disjoint(K::MAP) && WtSc::MAP.disjoint(K::MAP)
            };
            let o_ok = if O::SIZE > 128 {
                match O::MAP.try_split_tail(128) {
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

pub(super) fn commit_widen<DstD, X, C, S, DstS, T, L, E>(
    stream: Widen<'_, X, C, S, T, L>,
) -> Dm<DstD, X, C, DstS, E>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    T: M,
    L: M,
    E: M,
{
    if const { S::MAP.eq(DstS::MAP) } {
        let mut out = DmTensor::new();
        DstD::commit_view(stream.vector_final(), out.view_mut());
        out
    } else {
        DstD::commit_owned(
            stream
                .vector_inter_slice_reduce::<DstS, T>(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}
