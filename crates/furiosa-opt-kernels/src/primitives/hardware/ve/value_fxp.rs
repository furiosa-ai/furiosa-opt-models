//! Bits, sums, comparisons and bounds of I32 values, eight lanes wide.

use furiosa_opt_std::prelude::stage::VeOrder;
use furiosa_opt_std::prelude::stage::Way::Way8;
use furiosa_opt_std::prelude::stage::{CanTransitionTo, Clip, Fxp, FxpToFp, Logic};
use furiosa_opt_std::prelude::*;

use super::value::{Past8, Shape, Stream, Value};

/// The place of an I32's sign bit.
const SIGN: i32 = 31;

/// Bits, then sums and comparisons, then bounds.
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
> Stream<'l, T, Stage, X, C, S, Time, Packet, i32, Stashed, Context, ORDER, { Way8 }>
{
    pub fn and<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpI32::BitAnd, operand))
    }

    pub fn or<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpI32::BitOr, operand))
    }

    pub fn xor<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpI32::BitXor, operand))
    }

    pub fn shl<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpI32::LeftShift, bits))
    }

    /// Shifts zeros in from the top.
    pub fn shr<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_logic(LogicBinaryOpI32::LogicRightShift, bits))
    }

    /// `value` where the stream's tags match `guard`, and the stream elsewhere.
    pub fn select(
        self,
        guard: TagGuard,
        value: i32,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Value(self.0.vector_logic_with_mode(
            LogicBinaryOpI32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(guard, value),
        ))
    }

    /// Wraps, as [`sub`](Self::sub) and the comparisons do: they hold for values less than 2^31 apart.
    pub fn add<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::AddFxp, operand))
    }

    /// The sum, held at the bounds of an I32.
    pub fn add_sat<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::AddFxpSat, operand))
    }

    pub fn sub<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::SubFxp, operand))
    }

    /// A difference that stops at the ends of I32.
    pub fn sub_sat<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::SubFxpSat, operand))
    }

    /// `operand - self`.
    pub fn rsub<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(
            self.0
                .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, operand),
        )
    }

    pub fn mul<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::MulInt, operand))
    }

    /// Shifts copies of the sign in from the top.
    pub fn sar<By>(self, bits: By) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::ArithRightShift, bits))
    }

    /// [`shl`](Self::shl) on the unit of the sums.
    pub fn shl1<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::LeftShift, bits))
    }

    /// [`shr`](Self::shr) on the unit of the sums.
    pub fn shr1<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_fxp(FxpBinaryOp::LogicRightShift, bits))
    }

    /// One where the stream is less than `operand`, and zero elsewhere.
    pub fn lt<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
        By::Next: StashState,
    {
        Value(
            self.0
                .vector_fxp(FxpBinaryOp::SubFxp, operand)
                .vector_fxp(FxpBinaryOp::LogicRightShift, SIGN),
        )
    }

    /// One where the stream equals `operand`, and zero elsewhere. Both have the same sign, as
    /// indices and counts do.
    pub fn eq<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
        By::Next: StashState,
    {
        // Values of one sign differ in a nonnegative number of bits, and only zero wraps below zero.
        Value(
            self.0
                .vector_logic(LogicBinaryOpI32::BitXor, operand)
                .vector_fxp(FxpBinaryOp::SubFxp, 1)
                .vector_fxp(FxpBinaryOp::LogicRightShift, SIGN),
        )
    }

    pub fn max<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_clip(ClipBinaryOpI32::Max, operand))
    }

    pub fn min<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_clip(ClipBinaryOpI32::Min, operand))
    }

    /// A sum after the arithmetic, whose own adder may be taken.
    pub fn plus<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: IntoBranchedOperand<i32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Value(self.0.vector_clip(ClipBinaryOpI32::AddFxp, operand))
    }

    /// Fixed point with `integer` bits before the point, as FP32. An integer has 31.
    pub fn from_fixed(
        self,
        integer: u32,
    ) -> Past8<'l, T, FxpToFp, X, C, S, Time, Packet, f32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<FxpToFp>,
    {
        Value(self.0.vector_fxp_to_fp(integer))
    }

    /// The values that the bits spell. It takes no operator.
    pub fn floats(
        self,
    ) -> Stream<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Context, ORDER, { Way8 }> {
        Value(self.0.vector_reinterpret())
    }
}
