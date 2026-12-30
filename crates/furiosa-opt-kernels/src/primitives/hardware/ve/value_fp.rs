//! Arithmetic of FP32 values, four lanes wide, and their bits and bounds, eight wide.

use furiosa_opt_std::prelude::stage::VeOrder;
use furiosa_opt_std::prelude::stage::Way::{Way4, Way8};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Clip, Fp, FpDiv, FpToFxp, Logic, Standalone,
};
use furiosa_opt_std::prelude::*;

use super::value::{Past4, Past8, Shape, Stream, Value};

/// The engine has two multipliers: a pass that multiplies twice takes `mul`, then `mul1`.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
> Stream<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Context, ORDER, { Way4 }>
{
    pub fn mul<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), operand),
        )
    }

    /// [`mul`](Self::mul) on the second multiplier.
    pub fn mul1<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), operand),
        )
    }

    pub fn add<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(self.0.vector_fp_binary(FpBinaryOp::AddF, operand))
    }

    pub fn sub<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(self.0.vector_fp_binary(FpBinaryOp::SubF, operand))
    }

    /// `term - self * scale`, rounded once.
    pub fn fma_neg_scale<Term>(
        self,
        term: Term,
        scale: f32,
    ) -> Past4<
        'l,
        T,
        Fp,
        X,
        C,
        S,
        Time,
        Packet,
        <(Term, f32) as StashTransition<Stashed, f32, { Way4 }>>::Next,
        ORDER,
    >
    where
        Stage: CanTransitionTo<Fp>,
        (Term, f32): IntoTernaryOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(self.0.vector_fp_ternary_with_mode(
            FpTernaryOp::FmaF,
            TernaryArgMode::Mode021,
            (term, -scale),
        ))
    }

    pub fn exp(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Exp))
    }

    /// `e` to the minus `self`.
    pub fn neg_exp(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::NegExp))
    }

    pub fn ln(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Log))
    }

    pub fn sqrt(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Sqrt))
    }

    pub fn cos(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Cos))
    }

    pub fn sin(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Sin))
    }

    /// The Gauss error function.
    pub fn erf(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Erf))
    }

    pub fn sigmoid(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Sigmoid))
    }

    pub fn tanh(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(self.0.vector_fp_unary(FpUnaryOp::Tanh))
    }

    /// `1 / sqrt(self)`, on the divider.
    pub fn rsqrt(self) -> Past4<'l, T, FpDiv, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Value(
            self.0
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32),
        )
    }

    pub fn div<By>(
        self,
        operand: By,
    ) -> Stream<'l, T, FpDiv, X, C, S, Time, Packet, f32, By::Next, Context, ORDER, { Way4 }>
    where
        Stage: CanTransitionTo<FpDiv>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(self.0.vector_fp_div(operand))
    }

    /// `operand / self`.
    pub fn rdiv<By>(
        self,
        operand: By,
    ) -> Stream<'l, T, FpDiv, X, C, S, Time, Packet, f32, By::Next, Context, ORDER, { Way4 }>
    where
        Stage: CanTransitionTo<FpDiv>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Value(
            self.0
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, operand),
        )
    }
}

/// These hold the stream in the stash, which a pass writes and reads once.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    const ORDER: VeOrder,
> Stream<'l, T, Stage, X, C, S, Time, Packet, f32, Fresh, Standalone, ORDER, { Way4 }>
{
    pub fn square(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Spent, ORDER>
    where
        Stage: CanTransitionTo<Fp> + stage::Stashable,
    {
        Value(
            self.0
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash),
        )
    }

    /// `self * sigmoid(self)`.
    pub fn silu(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Spent, ORDER>
    where
        Stage: CanTransitionTo<Fp> + stage::Stashable,
    {
        Value(
            self.0
                .vector_stash()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode10,
                    Stash,
                ),
        )
    }
}

/// Bits, then bounds and a last sum, after any other arithmetic.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
> Stream<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Context, ORDER, { Way8 }>
{
    pub fn and<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpF32::BitAnd, operand))
    }

    pub fn or<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpF32::BitOr, operand))
    }

    pub fn abs(self) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic(
            LogicBinaryOpF32::BitAnd,
            const { f32::from_bits(i32::MAX as u32) },
        ))
    }

    /// `value` where the stream's tags match `guard`, and the stream elsewhere.
    pub fn select(
        self,
        guard: TagGuard,
        value: f32,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic_with_mode(
            LogicBinaryOpF32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(guard, value),
        ))
    }

    pub fn max<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Value(self.0.vector_clip(ClipBinaryOpF32::Max, operand))
    }

    pub fn min<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Value(self.0.vector_clip(ClipBinaryOpF32::Min, operand))
    }

    /// A sum after the arithmetic, whose own adder may be taken.
    pub fn plus<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: IntoBranchedOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Value(self.0.vector_clip(ClipBinaryOpF32::Add, operand))
    }

    /// Fixed point with `integer` bits before the point, saturated. An integer has 31.
    pub fn to_fixed(
        self,
        integer: u32,
    ) -> Past8<'l, T, FpToFxp, X, C, S, Time, Packet, i32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<FpToFxp>,
    {
        Value(self.0.vector_fp_to_fxp(integer))
    }

    /// The bits of every value. It takes no operator.
    pub fn bits(
        self,
    ) -> Stream<'l, T, Stage, X, C, S, Time, Packet, i32, Stashed, Context, ORDER, { Way8 }> {
        Value(self.0.vector_reinterpret())
    }
}
