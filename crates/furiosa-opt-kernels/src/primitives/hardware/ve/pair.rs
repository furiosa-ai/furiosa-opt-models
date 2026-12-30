//! Two streams of one pass, and the operators that join them.

use furiosa_opt_std::prelude::stage::VeOrder::IntraFirst;
use furiosa_opt_std::prelude::stage::Way::{self, Way4, Way8};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Clip, Fp, Fxp, FxpToFp, Logic, Narrow, Zipped,
};
use furiosa_opt_std::prelude::*;

use super::value::{Halved, Shape, Stream, Value};

/// Two streams of one pass. An operator takes an operand for each, `()` to leave one as it is.
pub struct Pair<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar = f32,
    const WAY: Way = { Way4 },
>(pub(crate) VectorTensorPair<'l, T, D, Stage, X, C, S, Time, Packet, WAY>);

/// The one stream that two of a [`Pair`] join in.
type Joined<'l, const T: Tu, Stage, X, C, S, Time, Packet, D, const WAY: Way> =
    Stream<'l, T, Stage, X, C, S, Time, Packet, D, Fresh, Zipped, { IntraFirst }, WAY>;

impl<'l, const T: Tu, Stage: stage::Stage, X: M, C: M, S: M, Time: M, Packet: M>
    Pair<'l, T, Stage, X, C, S, Time, Packet, f32, { Way4 }>
{
    pub fn mul(
        self,
        first: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
    ) -> Pair<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pair(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), first, second),
        )
    }

    /// [`mul`](Self::mul) on the second multiplier.
    pub fn mul1(
        self,
        first: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
    ) -> Pair<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pair(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), first, second),
        )
    }

    /// The logarithm of the first stream.
    pub fn ln_first(self) -> Pair<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pair(self.0.vector_fp_unary(FpUnaryOp::Log, true, false))
    }

    /// The cosine of the first stream.
    pub fn cos_first(self) -> Pair<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pair(self.0.vector_fp_unary(FpUnaryOp::Cos, true, false))
    }

    pub fn zip_add(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_zip(FpBinaryOp::AddF))
    }

    /// The first stream less the second.
    pub fn zip_sub(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_zip(FpBinaryOp::SubF))
    }

    pub fn zip_mul(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0)))
    }

    /// The first stream over the second.
    pub fn zip_div(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_zip(FpBinaryOp::DivF))
    }
}

impl<'l, const T: Tu, Stage: stage::Stage, X: M, C: M, S: M, Time: M, Packet: M>
    Pair<'l, T, Stage, X, C, S, Time, Packet, f32, { Way8 }>
{
    /// The sum on the last unit, eight lanes wide: faster than one after [`narrow`](Self::narrow).
    pub fn zip_add(self) -> Joined<'l, T, Clip, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Clip>,
    {
        Value(self.0.vector_clip_zip(ClipBinaryOpF32::Add))
    }

    /// The larger of the two.
    pub fn zip_max(self) -> Joined<'l, T, Clip, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Clip>,
    {
        Value(self.0.vector_clip_zip(ClipBinaryOpF32::Max))
    }

    pub fn zip_and(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic_zip(LogicBinaryOpF32::BitAnd))
    }

    pub fn zip_or(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic_zip(LogicBinaryOpF32::BitOr))
    }

    /// [`bits`](Value::bits) of both.
    pub fn bits(self) -> Pair<'l, T, Stage, X, C, S, Time, Packet, i32, { Way8 }> {
        Pair(self.0.vector_reinterpret())
    }
}

impl<'l, const T: Tu, Stage: stage::Stage, X: M, C: M, S: M, Time: M, Packet: M>
    Pair<'l, T, Stage, X, C, S, Time, Packet, i32, { Way8 }>
{
    pub fn add(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pair<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pair(self.0.vector_fxp(FxpBinaryOp::AddFxp, first, second))
    }

    /// The upper half of the product: that of two fractions in fixed point.
    pub fn mul_fixed(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pair<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pair(self.0.vector_fxp(FxpBinaryOp::MulFxp, first, second))
    }

    pub fn shl1(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pair<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pair(self.0.vector_fxp(FxpBinaryOp::LeftShift, first, second))
    }

    pub fn shr1(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pair<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pair(
            self.0
                .vector_fxp(FxpBinaryOp::LogicRightShift, first, second),
        )
    }

    /// [`from_fixed`](Value::from_fixed) of both.
    pub fn from_fixed(
        self,
        integer: u32,
    ) -> Pair<'l, T, FxpToFp, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<FxpToFp>,
    {
        Pair(self.0.vector_fxp_to_fp(integer))
    }

    pub fn zip_and(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic_zip(LogicBinaryOpI32::BitAnd))
    }

    pub fn zip_or(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic_zip(LogicBinaryOpI32::BitOr))
    }

    pub fn zip_add(self) -> Joined<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Value(self.0.vector_fxp_zip(FxpBinaryOp::AddFxp))
    }

    /// The first stream less the second.
    pub fn zip_sub(self) -> Joined<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Value(self.0.vector_fxp_zip(FxpBinaryOp::SubFxp))
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Narrow>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
> Pair<'l, T, Stage, X, C, S, Time, Packet, D, { Way8 }>
{
    /// [`narrow`](Value::narrow) of both.
    pub fn narrow(
        self,
    ) -> Pair<'l, T, Narrow, X, C, S, Halved<Time, Packet>, m![{ Packet } % 4], D> {
        Pair(self.0.vector_narrow_split())
    }
}
