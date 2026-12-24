//! Atomic online-softmax leaves (`RaiseMax`, `ShiftExp`, `Decay`, `ClearEmpty`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::method::{Direct, Main, Sub};
use crate::ops::pointwise::{Float, add::Term};
use crate::specialize::VRF;
use crate::tensor::map::SizeOf;

const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// `exp(score * scale - max)` in FP32 (`SCALE` defaults to `1.0f32` bits).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShiftExp<Dst, Exec = Direct<Main>, const SCALE: usize = 0x3f80_0000>(
    PhantomData<fn() -> (Dst, Exec)>,
);

impl<Dst, Exec, const SCALE: usize> ShiftExp<Dst, Exec, SCALE> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Running FP32 row maximum `max(m_prev, max_k(scores * scale))` across key slices.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RaiseMax<const SCALE: usize, Dst, Exec = Direct<Sub>>(PhantomData<fn() -> (Dst, Exec)>);

impl<const SCALE: usize, Dst, Exec> RaiseMax<SCALE, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Per-row FP32 exponential decay `exp(m_prev - m_next)` mapped onto query slices.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Decay<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Decay<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Clears unused FP32 partials where `valid == 0` via bitwise selection, avoiding `0 * NaN`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ClearEmpty<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> ClearEmpty<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for ShiftExp<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, max): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        device
            .main
            .begin(scores.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(BIT0_ZERO, max))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}

impl<'a, 'b, X: M, C: M, S: M, A: M + 'static, B: M + 'static>
    Module<(
        &'a DmTensor<f32, X, C, S, Pair<A, B>>,
        &'b DmTensor<i32, X, C, S, Pair<A, B>>,
    )> for ClearEmpty<DmTensor<f32, X, C, S, Pair<A, B>>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Pair<A, B>>;

    fn forward(
        &self,
        device: &mut Device,
        (partials, valid): (
            &'a DmTensor<f32, X, C, S, Pair<A, B>>,
            &'b DmTensor<i32, X, C, S, Pair<A, B>>,
        ),
    ) -> Self::Output {
        type Elem<A, B> = Pair<A, B>;
        const {
            assert!(Elem::<A, B>::SIZE > 0 && Elem::<A, B>::SIZE.is_multiple_of(8));
        }
        let bits: DmTensor<i32, X, C, S, Elem<A, B>> = device
            .main
            .begin(valid.view())
            .fetch::<m![({ Elem<A, B> }) / 8], m![({ Elem<A, B> }) % 8]>()
            .collect::<m![({ Elem<A, B> }) / 8], m![({ Elem<A, B> }) % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, -1i32))
            .vector_final()
            .commit_trim::<m![({ Elem<A, B> }) % 8]>()
            .commit();
        apply_mask(&mut device.main, partials.view(), &bits)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static, const KIND: PaddingKind>
    Module<(
        &'a DmTensor<f32, X, C, S, E>,
        &'b DmTensor<i32, X, C, S, Padding<Broadcast<1>, Broadcast<8>, KIND>>,
    )> for ClearEmpty<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (partials, valid): (
            &'a DmTensor<f32, X, C, S, E>,
            &'b DmTensor<i32, X, C, S, Padding<Broadcast<1>, Broadcast<8>, KIND>>,
        ),
    ) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        let bits: DmTensor<i32, X, C, S, E> = device
            .main
            .begin(valid.view())
            .fetch::<E, Padding<Broadcast<1>, Broadcast<8>, KIND>>()
            .collect::<E, Padding<Broadcast<1>, Broadcast<8>, KIND>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, -1i32))
            .vector_final()
            .transpose::<m![{ E } / 2], m![{ E } % 2 # 8]>()
            .commit_trim::<m![{ E } % 2]>()
            .commit();
        apply_mask(&mut device.main, partials.view(), &bits)
    }
}

impl<'a, 'b, X: M, C: M, S: M, Lead: M + 'static, V: AxisName + 'static, Tail: M + 'static>
    Module<(
        &'a DmTensor<f32, X, C, S, Pair<Lead, Pair<Symbol<V>, Tail>>>,
        &'b DmTensor<i32, X, C, S, Symbol<V>>,
    )> for ClearEmpty<DmTensor<f32, X, C, S, Pair<Lead, Pair<Symbol<V>, Tail>>>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Pair<Lead, Pair<Symbol<V>, Tail>>>;

    fn forward(
        &self,
        device: &mut Device,
        (partials, valid): (
            &'a DmTensor<f32, X, C, S, Pair<Lead, Pair<Symbol<V>, Tail>>>,
            &'b DmTensor<i32, X, C, S, Symbol<V>>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Pair::<Lead, Pair<Symbol<V>, Tail>>::SIZE > 0
                    && Pair::<Lead, Pair<Symbol<V>, Tail>>::SIZE.is_multiple_of(8)
            );
        }
        let bits = broadcast_valid::<X, C, S, Lead, V, Tail>(&mut device.main, valid.view());
        apply_mask(&mut device.main, partials.view(), &bits)
    }
}

impl<'a, 'b, X: M, C: M, S: M, V: AxisName + 'static, Tail: AxisName + 'static>
    Module<(
        &'a DmTensor<f32, X, C, S, Pair<Symbol<V>, Symbol<Tail>>>,
        &'b DmTensor<i32, X, C, S, Symbol<V>>,
    )> for ClearEmpty<DmTensor<f32, X, C, S, Pair<Symbol<V>, Symbol<Tail>>>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Pair<Symbol<V>, Symbol<Tail>>>;

    fn forward(
        &self,
        device: &mut Device,
        (partials, valid): (
            &'a DmTensor<f32, X, C, S, Pair<Symbol<V>, Symbol<Tail>>>,
            &'b DmTensor<i32, X, C, S, Symbol<V>>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Pair::<Symbol<V>, Symbol<Tail>>::SIZE > 0
                    && Pair::<Symbol<V>, Symbol<Tail>>::SIZE.is_multiple_of(8)
            );
        }
        let bits3 =
            broadcast_valid::<X, C, S, m![1], V, Symbol<Tail>>(&mut device.main, valid.view());
        // SAFETY: stripping the leading unit broadcast axis preserves layout and element order.
        let bits: DmTensor<i32, X, C, S, Pair<Symbol<V>, Symbol<Tail>>> =
            unsafe { bits3.reshape() };
        apply_mask(&mut device.main, partials.view(), &bits)
    }
}

fn apply_mask<X: M, C: M, S: M, E: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    partials: DmTensorView<'_, f32, X, C, S, E>,
    bits: &DmTensor<i32, X, C, S, E>,
) -> DmTensor<f32, X, C, S, E> {
    // SAFETY: `i32` and `f32` occupy identical 4-byte cells in identical order for bitwise mask.
    let mask_f32: DmTensorView<'_, f32, X, C, S, E> = unsafe { bits.view().reinterpret() };
    main.begin_interleaved::<Term, _, _, _, _, _>(partials, mask_f32)
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
        .vector_logic_zip(LogicBinaryOpF32::BitAnd)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn broadcast_valid<X: M, C: M, S: M, Lead: M, V: AxisName, Tail: M>(
    main: &mut TuContext<{ Tu::Main }>,
    valid: DmTensorView<'_, i32, X, C, S, Symbol<V>>,
) -> DmTensor<i32, X, C, S, Pair<Lead, Pair<Symbol<V>, Tail>>> {
    const {
        assert!(V::SIZE > 0 && V::SIZE.is_multiple_of(8));
        assert!(Tail::SIZE > 0 && Tail::SIZE.is_multiple_of(2));
    }
    main.begin(valid)
        .fetch::<m![{ Lead }, V / 8, { Tail }], m![V % 8]>()
        .collect::<m![{ Lead }, V / 8, { Tail }], m![V % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, -1i32))
        .vector_final()
        .transpose::<m![{ Lead }, V / 8, { Tail } / 2, V % 8], m![{ Tail } % 2 # 8]>()
        .commit_trim::<m![{ Tail } % 2]>()
        .commit()
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R, KBlk, const SCALE: usize>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )> for RaiseMax<SCALE, DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>, Direct<Sub>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M + 'static,
    R: AxisName,
    KBlk: AxisName,
{
    type Output = DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, prev): (
            &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        let prev_vrf = stage_peak(device, prev);
        raise_max::<{ Tu::Sub }, SCALE, _, _, _, _, _, _, _>(&mut device.sub, scores, &prev_vrf)
    }
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R, KBlk, const SCALE: usize>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )> for RaiseMax<SCALE, DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>, Direct<Main>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M + 'static,
    R: AxisName,
    KBlk: AxisName,
{
    type Output = DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, prev): (
            &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        let prev_vrf = stage_peak(device, prev);
        raise_max::<{ Tu::Main }, SCALE, _, _, _, _, _, _, _>(&mut device.main, scores, &prev_vrf)
    }
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R, KBlk, const SCALE: usize>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )>
    for ShiftExp<
        DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        Direct<Sub>,
        SCALE,
    >
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M,
    R: AxisName,
    KBlk: AxisName,
{
    type Output = DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, peak): (
            &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        let peak_vrf = stage_peak(device, peak);
        scaled_weights::<{ Tu::Sub }, SCALE, _, _, _, _, _, _, _>(
            &mut device.sub,
            scores,
            &peak_vrf,
        )
    }
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R, KBlk, const SCALE: usize>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )>
    for ShiftExp<
        DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        Direct<Main>,
        SCALE,
    >
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M,
    R: AxisName,
    KBlk: AxisName,
{
    type Output = DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, peak): (
            &'a DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        let peak_vrf = stage_peak(device, peak);
        scaled_weights::<{ Tu::Main }, SCALE, _, _, _, _, _, _, _>(
            &mut device.main,
            scores,
            &peak_vrf,
        )
    }
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R>
    Module<(
        &'a DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )> for Decay<DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]>, Direct<Main>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M + 'static,
    R: AxisName,
{
    type Output = DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        (prev, next): (
            &'a DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        let next_vrf = stage_peak(device, next);
        decay_dm(&mut device.main, prev, next_vrf)
    }
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R>
    Module<(
        &'a DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )> for Decay<DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]>, Direct<Sub>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M + 'static,
    R: AxisName,
{
    type Output = DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        (prev, next): (
            &'a DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        let next_vrf = stage_peak(device, next);
        decay_dm(&mut device.sub, prev, next_vrf)
    }
}

impl<'a, 'b, Chips, Cl, QSl, QSub, KSl, R>
    Module<(
        &'a DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    )> for Decay<VrfTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]>, Direct<Main>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M + 'static,
    R: AxisName,
{
    type Output = VrfTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        (prev, next): (
            &'a DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
            &'b DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
        ),
    ) -> Self::Output {
        type AgreedSl<QSl, KSl> = m![{ QSl }, { Symbol<SizeOf<KSl>> }];
        let next_vrf = stage_peak(device, next);
        // SAFETY: `prev` and `next` hold identical maxima across all `KSl` slices in each group.
        let prev_agreed = unsafe {
            prev.view()
                .reshape::<Chips, Cl, AgreedSl<QSl, KSl>, m![{ QSub }, R]>()
        };
        // SAFETY: `next_vrf` holds identical maxima across all `KSl` slices in each group.
        let next_agreed: VrfTensor<f32, Chips, Cl, AgreedSl<QSl, KSl>, m![{ QSub }, R]> =
            unsafe { next_vrf.reshape() };
        device
            .main
            .begin(prev_agreed)
            .fetch::<m![{ QSub }, R / 8], m![R % 8]>()
            .collect::<m![{ QSub }, R / 8], m![R % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ QSub }, R / 4], m![R % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &next_agreed)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ QSub }, R / 8], m![R % 8]>()
            .vector_inter_slice_reduce::<Pair<QSl, QSub>, m![R / 8]>(InterSliceReduceOpF32::Max)
            .vector_final()
            .to_vrf(&mut device.sub)
    }
}

fn stage_peak<Chips: M, Cl: M, QSl: M, QSub: M, KSl: M, R: AxisName>(
    device: &mut Device,
    peak: &DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
) -> VrfTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]> {
    const {
        assert!(
            R::SIZE >= 8 && R::SIZE.is_multiple_of(8),
            "online softmax peak requires per-slice rows divisible by 8"
        );
        assert!(
            QSub::SIZE * R::SIZE * 4 <= VRF - 1024,
            "online softmax peak vector exceeds 7 KiB VRF budget"
        );
    }
    device
        .sub
        .begin(peak.view())
        .fetch::<m![{ QSub }, R / 8], m![R % 8]>()
        .collect::<m![{ QSub }, R / 8], m![R % 8]>()
        .to_vrf()
}

fn raise_max<
    const T: Tu,
    const SCALE: usize,
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M + 'static,
    R: AxisName,
    KBlk: AxisName,
>(
    tu: &mut TuContext<T>,
    scores: &DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
    prev_vrf: &VrfTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
) -> DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]> {
    type AgreedSl<QSl, KSl> = m![{ QSl }, { Symbol<SizeOf<KSl>> }];
    let scale = const { f32::from_bits(SCALE as u32) };
    let raised: DmTensor<f32, Chips, Cl, AgreedSl<QSl, KSl>, m![{ QSub }, R]> = tu
        .begin(scores.view())
        .fetch::<m![{ QSub }, R, KBlk / 16], m![KBlk % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ QSub }, R, KBlk / 8], m![KBlk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ QSub }, R, KBlk / 4], m![KBlk % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_intra_slice_reduce::<KBlk, m![{ QSub }, R], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, prev_vrf)
        .vector_inter_slice_reduce::<AgreedSl<QSl, KSl>, m![{ QSub }, R]>(
            InterSliceReduceOpF32::Max,
        )
        .vector_final()
        .transpose::<m![{ QSub }, R / 2], m![R % 2 # 8]>()
        .commit_trim::<m![R % 2]>()
        .commit();
    // SAFETY: every key slice in each `QSl` group holds the identical reduced maximum.
    unsafe { raised.reshape() }
}

fn scaled_weights<
    const T: Tu,
    const SCALE: usize,
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M,
    R: AxisName,
    KBlk: AxisName,
>(
    tu: &mut TuContext<T>,
    scores: &DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
    peak_vrf: &VrfTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
) -> DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]> {
    let neg_scale = const { -f32::from_bits(SCALE as u32) };
    tu.begin(scores.view())
        .fetch::<m![{ QSub }, R, KBlk / 16], m![KBlk % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ QSub }, R, KBlk / 8], m![KBlk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ QSub }, R, KBlk / 4], m![KBlk % 4]>()
        .vector_fp_ternary_with_mode(
            FpTernaryOp::FmaF,
            TernaryArgMode::Mode021,
            (peak_vrf, neg_scale),
        )
        .vector_fp_unary(FpUnaryOp::NegExp)
        .vector_widen_concat::<m![{ QSub }, R, KBlk / 8], m![KBlk % 8]>()
        .vector_final()
        .cast::<bf16, m![KBlk % 8 # 16]>()
        .commit_trim::<m![KBlk % 8]>()
        .commit()
}

fn decay_dm<const T: Tu, Chips: M, Cl: M, QSl: M, QSub: M, KSl: M + 'static, R: AxisName>(
    tu: &mut TuContext<T>,
    prev: &DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
    next_vrf: VrfTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R]>,
) -> DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R]> {
    type AgreedSl<QSl, KSl> = m![{ QSl }, { Symbol<SizeOf<KSl>> }];
    // SAFETY: `prev` holds identical maxima across all `KSl` slices in each group.
    let prev_agreed = unsafe {
        prev.view()
            .reshape::<Chips, Cl, AgreedSl<QSl, KSl>, m![{ QSub }, R]>()
    };
    // SAFETY: `next_vrf` holds identical maxima across all `KSl` slices in each group.
    let next_agreed: VrfTensor<f32, Chips, Cl, AgreedSl<QSl, KSl>, m![{ QSub }, R]> =
        unsafe { next_vrf.reshape() };
    tu.begin(prev_agreed)
        .fetch::<m![{ QSub }, R / 8], m![R % 8]>()
        .collect::<m![{ QSub }, R / 8], m![R % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ QSub }, R / 4], m![R % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &next_agreed)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![{ QSub }, R / 8], m![R % 8]>()
        .vector_inter_slice_reduce::<Pair<QSl, QSub>, m![R / 8]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![R % 8]>()
        .commit()
}
