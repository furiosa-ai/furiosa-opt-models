//! The streams a stage function maps, and the vector engine's operators as their methods.
//!
//! - A method moves its stream to the stage that computes it, and exists only on a stream that
//!   has not passed that stage. An order the engine cannot run in one pass does not compile.
//! - An operand is a constant, a register tensor or [`Stash`].
//! - A pass has one unit for each operator, so it calls a method once. `add`, `sub` and the
//!   comparisons share one, and so do `and` and `select`.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::Way::{self, Way4, Way8};
use furiosa_opt_std::prelude::stage::{CanTransitionTo, Fp, FpDiv, Fxp, Logic, Standalone, Zipped};
use furiosa_opt_std::prelude::*;

/// `Time` packets of `Packet` values of `D`, past stage `Stage` of the vector engine: FP32 four
/// lanes wide, or I32 eight wide.
pub struct Lanes<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    D: VeScalar = f32,
    Stashed: StashState = Fresh,
    Context: stage::VeTensorContext = Standalone,
    const ORDER: VeOrder = { IntraFirst },
    const WAY: Way = { Way4 },
>(
    pub(super)  VectorTensor<
        'l,
        T,
        Stage,
        D,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        Stashed,
        ORDER,
        Context,
        WAY,
    >,
);

/// The I32 [`Lanes`].
pub type Words<
    'l,
    const T: Tu,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stashed = Fresh,
    Context = Standalone,
> = Lanes<
    'l,
    T,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    i32,
    Stashed,
    Context,
    { IntraFirst },
    { Way8 },
>;

/// Two streams of one pass. An operator takes an operand for each, `()` to leave one as it is.
pub struct Pairs<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    D: VeScalar = f32,
    const WAY: Way = { Way4 },
>(pub(super) VectorTensorPair<'l, T, D, Stage, Chip, Cluster, Slice, Time, Packet, WAY>);

/// FP32 [`Lanes`] past an operator of the float stage.
type Floats<'l, const T: Tu, Chip, Cluster, Slice, Time, Packet, Stashed, const ORDER: VeOrder> =
    Lanes<'l, T, Fp, Chip, Cluster, Slice, Time, Packet, f32, Stashed, Standalone, ORDER, { Way4 }>;

/// The one stream that two of a [`Pairs`] join in.
type Joined<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Packet, D, const WAY: Way> =
    Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, D, Fresh, Zipped, { IntraFirst }, WAY>;

/// The engine has two multipliers: a pass that multiplies twice takes `mul`, then `mul1`.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Fp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
> Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed, Context, ORDER, { Way4 }>
{
    pub fn mul<Operand>(
        self,
        operand: Operand,
    ) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Operand::Next, ORDER>
    where
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), operand),
        )
    }

    /// [`mul`](Self::mul) on the second multiplier.
    pub fn mul1<Operand>(
        self,
        operand: Operand,
    ) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Operand::Next, ORDER>
    where
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), operand),
        )
    }

    pub fn add<Operand>(
        self,
        operand: Operand,
    ) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Operand::Next, ORDER>
    where
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(self.0.vector_fp_binary(FpBinaryOp::AddF, operand))
    }

    pub fn sub<Operand>(
        self,
        operand: Operand,
    ) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Operand::Next, ORDER>
    where
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(self.0.vector_fp_binary(FpBinaryOp::SubF, operand))
    }

    /// `self * factor + term`, rounded once.
    pub fn fma<Factor, Term>(
        self,
        factor: Factor,
        term: Term,
    ) -> Floats<
        'l,
        T,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        <(Factor, Term) as StashTransition<Stashed, f32, { Way4 }>>::Next,
        ORDER,
    >
    where
        (Factor, Term): IntoTernaryOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(self.0.vector_fp_ternary(FpTernaryOp::FmaF, (factor, term)))
    }

    /// `term - self * scale`, rounded once.
    pub fn fma_neg_scale<Term>(
        self,
        term: Term,
        scale: f32,
    ) -> Floats<
        'l,
        T,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        <(Term, f32) as StashTransition<Stashed, f32, { Way4 }>>::Next,
        ORDER,
    >
    where
        (Term, f32): IntoTernaryOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(self.0.vector_fp_ternary_with_mode(
            FpTernaryOp::FmaF,
            TernaryArgMode::Mode021,
            (term, -scale),
        ))
    }

    pub fn exp(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        self.unary(FpUnaryOp::Exp)
    }

    /// `e` to the minus `self`.
    pub fn neg_exp(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        self.unary(FpUnaryOp::NegExp)
    }

    pub fn ln(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        self.unary(FpUnaryOp::Log)
    }

    pub fn sqrt(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        self.unary(FpUnaryOp::Sqrt)
    }

    pub fn sigmoid(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        self.unary(FpUnaryOp::Sigmoid)
    }

    pub fn tanh(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        self.unary(FpUnaryOp::Tanh)
    }

    /// `1 / sqrt(self)`, on the divider.
    pub fn rsqrt(
        self,
    ) -> Lanes<
        'l,
        T,
        FpDiv,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        f32,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    > {
        Lanes(
            self.0
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32),
        )
    }

    fn unary(
        self,
        op: FpUnaryOp,
    ) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Stashed, ORDER> {
        Lanes(self.0.vector_fp_unary(op))
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<FpDiv>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
> Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed, Context, ORDER, { Way4 }>
{
    pub fn div<Operand>(
        self,
        operand: Operand,
    ) -> Lanes<
        'l,
        T,
        FpDiv,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        f32,
        Operand::Next,
        Context,
        ORDER,
        { Way4 },
    >
    where
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(self.0.vector_fp_div(operand))
    }
}

/// These hold the stream in the stash, which a pass writes and reads once.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stashable + CanTransitionTo<Fp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    const ORDER: VeOrder,
> Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Fresh, Standalone, ORDER, { Way4 }>
{
    pub fn square(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Spent, ORDER> {
        Lanes(
            self.0
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash),
        )
    }

    /// `self * sigmoid(self)`.
    pub fn silu(self) -> Floats<'l, T, Chip, Cluster, Slice, Time, Packet, Spent, ORDER> {
        Lanes(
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

/// Bits, before any arithmetic on the values.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Logic>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
> Words<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed, Context>
{
    pub fn and<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::BitAnd, operand))
    }

    pub fn or<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::BitOr, operand))
    }

    pub fn xor<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::BitXor, operand))
    }

    pub fn shl<Operand>(
        self,
        bits: Operand,
    ) -> Words<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::LeftShift, bits))
    }

    /// Shifts zeros in from the top.
    pub fn shr<Operand>(
        self,
        bits: Operand,
    ) -> Words<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::LogicRightShift, bits))
    }

    /// `value` where the stream's tags match `guard`, and the stream elsewhere.
    pub fn select(
        self,
        guard: TagGuard,
        value: i32,
    ) -> Words<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Stashed> {
        Lanes(self.0.vector_logic_with_mode(
            LogicBinaryOpI32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(guard, value),
        ))
    }
}

/// Sums and comparisons. They wrap, so a comparison holds for values less than 2^31 apart.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Fxp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
> Words<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed, Context>
{
    pub fn add<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::AddFxp, operand))
    }

    pub fn sub<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::SubFxp, operand))
    }

    pub fn mul<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::MulInt, operand))
    }

    /// One where the stream is less than `operand`, and zero elsewhere.
    pub fn lt<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
        Operand::Next: StashState,
    {
        Lanes(
            self.0
                .vector_fxp(FxpBinaryOp::SubFxp, operand)
                .vector_fxp(FxpBinaryOp::LogicRightShift, SIGN),
        )
    }
}

/// The place of an I32's sign bit.
const SIGN: i32 = 31;

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Logic>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: stage::VeTensorContext,
> Words<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed, Context>
{
    /// One where the stream equals `operand`, and zero elsewhere. Both have the same sign, as
    /// indices and counts do.
    pub fn eq<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
        Operand::Next: StashState,
    {
        // Values of one sign differ in a nonnegative number of bits, and only zero wraps below zero.
        Lanes(
            self.0
                .vector_logic(LogicBinaryOpI32::BitXor, operand)
                .vector_fxp(FxpBinaryOp::SubFxp, 1)
                .vector_fxp(FxpBinaryOp::LogicRightShift, SIGN),
        )
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Fp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
> Pairs<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, { Way4 }>
{
    pub fn mul(
        self,
        first: impl IntoGroupOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        second: impl IntoGroupOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    ) -> Pairs<'l, T, Fp, Chip, Cluster, Slice, Time, Packet> {
        Pairs(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), first, second),
        )
    }

    /// [`mul`](Self::mul) on the second multiplier.
    pub fn mul1(
        self,
        first: impl IntoGroupOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        second: impl IntoGroupOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    ) -> Pairs<'l, T, Fp, Chip, Cluster, Slice, Time, Packet> {
        Pairs(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), first, second),
        )
    }

    pub fn zip_add(self) -> Joined<'l, T, Fp, Chip, Cluster, Slice, Time, Packet, f32, { Way4 }> {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::AddF))
    }

    /// The first stream less the second.
    pub fn zip_sub(self) -> Joined<'l, T, Fp, Chip, Cluster, Slice, Time, Packet, f32, { Way4 }> {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::SubF))
    }

    pub fn zip_mul(self) -> Joined<'l, T, Fp, Chip, Cluster, Slice, Time, Packet, f32, { Way4 }> {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0)))
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Logic> + CanTransitionTo<Fxp>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
> Pairs<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, i32, { Way8 }>
{
    pub fn zip_and(
        self,
    ) -> Joined<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, i32, { Way8 }> {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpI32::BitAnd))
    }

    pub fn zip_or(self) -> Joined<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, i32, { Way8 }> {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpI32::BitOr))
    }

    pub fn zip_add(self) -> Joined<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, i32, { Way8 }> {
        Lanes(self.0.vector_fxp_zip(FxpBinaryOp::AddFxp))
    }

    /// The first stream less the second.
    pub fn zip_sub(self) -> Joined<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, i32, { Way8 }> {
        Lanes(self.0.vector_fxp_zip(FxpBinaryOp::SubFxp))
    }
}
