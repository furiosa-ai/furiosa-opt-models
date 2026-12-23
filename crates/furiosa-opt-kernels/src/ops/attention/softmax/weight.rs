//! Atomic softmax weight (`ShiftExp`) and empty-partial clearing (`ClearEmpty`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::describe::{Describe, OpDesc, UnitTag};
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::{Float, add::Term};
use crate::tensor::describe::TensorDesc;

const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// `exp(score - max)` in FP32 with `-inf` scores yielding `0.0` even when `max == -inf`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShiftExp<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> ShiftExp<Dst, Exec> {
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

impl<Dst: TensorDesc, U: UnitTag, A> Describe<A> for ShiftExp<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("ShiftExp", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> Describe<A> for ClearEmpty<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("ClearEmpty", Vec::new())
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
