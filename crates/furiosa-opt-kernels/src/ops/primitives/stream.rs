//! The streams a stage function maps, and the vector engine's operators as their methods.
//!
//! - A method moves its stream to the stage that computes it, and exists only on a stream that
//!   has not passed that stage. An order the engine cannot run in one pass does not compile.
//! - An operand is a constant, a register tensor or [`Stash`].
//! - Arithmetic in FP32 runs four lanes wide. A stream that starts eight wide takes
//!   [`narrow`](Lanes::narrow) before it and [`widen`](Lanes::widen) after it, or
//!   [`first`](Lanes::first) and [`pad`](Lanes::pad) where its last four lanes are padding.
//!   Bits, bounds and a last sum take all eight lanes.
//! - A pass has one unit for each operator, so it calls a method once. `add`, `sub` and the
//!   comparisons share one, and so do `and` and `select`.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::Way::{self, Way4, Way8};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Clip, Fp, FpDiv, FpToFxp, Fxp, FxpToFp, Logic, Narrow, Standalone, Tag, Widen,
    Zipped,
};
use furiosa_opt_std::prelude::*;

use super::pass::Eight;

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

/// `Time` packets of eight FP32 values, before the pass tags them.
pub struct Bare<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>(
    pub(super) VectorInitTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet>,
);

/// What an operator takes beside a stream of `D` in `Shape`: a constant, a register tensor or
/// [`Stash`].
pub trait Operand<D: VeScalar, Shape: M, Stashed: StashState, const WAY: Way>:
    IntoBranchedOperand<D, Shape> + StashTransition<Stashed, D, WAY>
{
}

impl<D: VeScalar, Shape: M, Stashed: StashState, const WAY: Way, By> Operand<D, Shape, Stashed, WAY>
    for By
where
    By: IntoBranchedOperand<D, Shape> + StashTransition<Stashed, D, WAY>,
{
}

/// [`Lanes`] past an operator, four and eight wide.
type Past4<'l, const T: Tu, Stage, X, C, S, Time, Packet, Stashed, const ORDER: VeOrder> =
    Lanes<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Standalone, ORDER, { Way4 }>;
type Past8<'l, const T: Tu, Stage, X, C, S, Time, Packet, D, Stashed, const ORDER: VeOrder> =
    Lanes<'l, T, Stage, X, C, S, Time, Packet, D, Stashed, Standalone, ORDER, { Way8 }>;

/// The one stream that two of a [`Pairs`] join in.
type Joined<'l, const T: Tu, Stage, X, C, S, Time, Packet, D, const WAY: Way> =
    Lanes<'l, T, Stage, X, C, S, Time, Packet, D, Fresh, Zipped, { IntraFirst }, WAY>;

/// The shape of a packet, which its operands have too.
type Shape<X, C, S, Time, Packet> = VeTensorShape<X, C, S, Time, Packet>;

impl<'l, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M> Bare<'l, T, X, C, S, Time, Packet> {
    /// The stream under no tag.
    pub fn plain(self) -> Eight<'l, T, Tag, X, C, S, Time, Packet> {
        Lanes(self.0.vector_intra_slice_tag(TagMode::Zero))
    }

    /// Each value tagged by the four `comparisons` it passes, for guarded operands.
    pub fn compared(self, comparisons: [Cmp<f32>; 4]) -> Eight<'l, T, Tag, X, C, S, Time, Packet> {
        Lanes(
            self.0
                .vector_intra_slice_tag(TagMode::Comparison(comparisons)),
        )
    }

    /// Each value under the tag that `tags` holds at its place.
    pub fn tagged<Element: M>(
        self,
        tags: &VrfTensor<i4, X, C, S, Element>,
    ) -> Eight<'l, T, Tag, X, C, S, Time, Packet> {
        Lanes(self.0.vector_tagged(tags))
    }
}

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
> Lanes<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Context, ORDER, { Way4 }>
{
    pub fn mul<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way4 }>,
    {
        Lanes(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), operand),
        )
    }

    /// [`mul`](Self::mul) on the second multiplier.
    pub fn mul1<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way4 }>,
    {
        Lanes(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), operand),
        )
    }

    pub fn add<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way4 }>,
    {
        Lanes(self.0.vector_fp_binary(FpBinaryOp::AddF, operand))
    }

    pub fn sub<By>(self, operand: By) -> Past4<'l, T, Fp, X, C, S, Time, Packet, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way4 }>,
    {
        Lanes(self.0.vector_fp_binary(FpBinaryOp::SubF, operand))
    }

    /// `self * factor + term`, rounded once.
    pub fn fma<Factor, Term>(
        self,
        factor: Factor,
        term: Term,
    ) -> Past4<
        'l,
        T,
        Fp,
        X,
        C,
        S,
        Time,
        Packet,
        <(Factor, Term) as StashTransition<Stashed, f32, { Way4 }>>::Next,
        ORDER,
    >
    where
        Stage: CanTransitionTo<Fp>,
        (Factor, Term): IntoTernaryOperand<f32, Shape<X, C, S, Time, Packet>>
            + StashTransition<Stashed, f32, { Way4 }>,
    {
        Lanes(self.0.vector_fp_ternary(FpTernaryOp::FmaF, (factor, term)))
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
        Lanes(self.0.vector_fp_ternary_with_mode(
            FpTernaryOp::FmaF,
            TernaryArgMode::Mode021,
            (term, -scale),
        ))
    }

    pub fn exp(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Exp))
    }

    /// `e` to the minus `self`.
    pub fn neg_exp(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::NegExp))
    }

    pub fn ln(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Log))
    }

    pub fn sqrt(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Sqrt))
    }

    pub fn cos(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Cos))
    }

    pub fn sin(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Sin))
    }

    /// The Gauss error function.
    pub fn erf(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Erf))
    }

    pub fn sigmoid(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Sigmoid))
    }

    pub fn tanh(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_unary(FpUnaryOp::Tanh))
    }

    /// `1 / sqrt(self)`, on the divider.
    pub fn rsqrt(self) -> Past4<'l, T, FpDiv, X, C, S, Time, Packet, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(
            self.0
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32),
        )
    }

    pub fn div<By>(
        self,
        operand: By,
    ) -> Lanes<'l, T, FpDiv, X, C, S, Time, Packet, f32, By::Next, Context, ORDER, { Way4 }>
    where
        Stage: CanTransitionTo<FpDiv>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way4 }>,
    {
        Lanes(self.0.vector_fp_div(operand))
    }

    /// `operand / self`.
    pub fn rdiv<By>(
        self,
        operand: By,
    ) -> Lanes<'l, T, FpDiv, X, C, S, Time, Packet, f32, By::Next, Context, ORDER, { Way4 }>
    where
        Stage: CanTransitionTo<FpDiv>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way4 }>,
    {
        Lanes(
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
> Lanes<'l, T, Stage, X, C, S, Time, Packet, f32, Fresh, Standalone, ORDER, { Way4 }>
{
    pub fn square(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Spent, ORDER>
    where
        Stage: CanTransitionTo<Fp> + stage::Stashable,
    {
        Lanes(
            self.0
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash),
        )
    }

    /// The absolute value, on the units of the arithmetic: the root of the square.
    pub fn magnitude(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Fresh, ORDER>
    where
        Stage: CanTransitionTo<Fp> + stage::Stashable,
    {
        Lanes(
            self.0
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0f32,
                )
                .vector_fp_unary(FpUnaryOp::Sqrt),
        )
    }

    /// `self * sigmoid(self)`.
    pub fn silu(self) -> Past4<'l, T, Fp, X, C, S, Time, Packet, Spent, ORDER>
    where
        Stage: CanTransitionTo<Fp> + stage::Stashable,
    {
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
> Lanes<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Context, ORDER, { Way8 }>
{
    pub fn and<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpF32::BitAnd, operand))
    }

    pub fn or<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpF32::BitOr, operand))
    }

    pub fn abs(self) -> Past8<'l, T, Logic, X, C, S, Time, Packet, f32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Lanes(self.0.vector_logic(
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
        Lanes(self.0.vector_logic_with_mode(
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
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpF32::Max, operand))
    }

    pub fn min<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpF32::Min, operand))
    }

    /// A sum after the arithmetic, whose own adder may be taken.
    pub fn plus<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, f32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: Operand<f32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpF32::Add, operand))
    }

    /// Fixed point with `integer` bits before the point, saturated. An integer has 31.
    pub fn to_fixed(
        self,
        integer: u32,
    ) -> Past8<'l, T, FpToFxp, X, C, S, Time, Packet, i32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<FpToFxp>,
    {
        Lanes(self.0.vector_fp_to_fxp(integer))
    }

    /// The bits of every value. It takes no operator.
    pub fn bits(
        self,
    ) -> Lanes<'l, T, Stage, X, C, S, Time, Packet, i32, Stashed, Context, ORDER, { Way8 }> {
        Lanes(self.0.vector_reinterpret())
    }
}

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
> Lanes<'l, T, Stage, X, C, S, Time, Packet, i32, Stashed, Context, ORDER, { Way8 }>
{
    pub fn and<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::BitAnd, operand))
    }

    pub fn or<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::BitOr, operand))
    }

    pub fn xor<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::BitXor, operand))
    }

    pub fn shl<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::LeftShift, bits))
    }

    /// Shifts zeros in from the top.
    pub fn shr<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Logic, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Logic>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpI32::LogicRightShift, bits))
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
        Lanes(self.0.vector_logic_with_mode(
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
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::AddFxp, operand))
    }

    /// The sum, held at the bounds of an I32.
    pub fn add_sat<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::AddFxpSat, operand))
    }

    pub fn sub<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::SubFxp, operand))
    }

    /// A difference that stops at the ends of I32.
    pub fn sub_sat<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::SubFxpSat, operand))
    }

    /// `operand - self`.
    pub fn rsub<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(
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
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::MulInt, operand))
    }

    /// Shifts copies of the sign in from the top.
    pub fn sar<By>(self, bits: By) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::ArithRightShift, bits))
    }

    /// [`shl`](Self::shl) on the unit of the sums.
    pub fn shl1<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::LeftShift, bits))
    }

    /// [`shr`](Self::shr) on the unit of the sums.
    pub fn shr1<By>(
        self,
        bits: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::LogicRightShift, bits))
    }

    /// One where the stream is less than `operand`, and zero elsewhere.
    pub fn lt<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Fxp, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Fxp>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
        By::Next: StashState,
    {
        Lanes(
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
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
        By::Next: StashState,
    {
        // Values of one sign differ in a nonnegative number of bits, and only zero wraps below zero.
        Lanes(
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
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpI32::Max, operand))
    }

    pub fn min<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpI32::Min, operand))
    }

    /// A sum after the arithmetic, whose own adder may be taken.
    pub fn plus<By>(
        self,
        operand: By,
    ) -> Past8<'l, T, Clip, X, C, S, Time, Packet, i32, By::Next, ORDER>
    where
        Stage: CanTransitionTo<Clip>,
        By: Operand<i32, Shape<X, C, S, Time, Packet>, Stashed, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpI32::AddFxp, operand))
    }

    /// Fixed point with `integer` bits before the point, as FP32. An integer has 31.
    pub fn from_fixed(
        self,
        integer: u32,
    ) -> Past8<'l, T, FxpToFp, X, C, S, Time, Packet, f32, Stashed, ORDER>
    where
        Stage: CanTransitionTo<FxpToFp>,
    {
        Lanes(self.0.vector_fxp_to_fp(integer))
    }

    /// The values that the bits spell. It takes no operator.
    pub fn floats(
        self,
    ) -> Lanes<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Context, ORDER, { Way8 }> {
        Lanes(self.0.vector_reinterpret())
    }
}

/// The lanes arithmetic in FP32 takes.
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
    Stashed: StashState,
    const ORDER: VeOrder,
> Lanes<'l, T, Stage, X, C, S, Time, Packet, D, Stashed, Standalone, ORDER, { Way8 }>
{
    /// Every packet in two halves, one after the other.
    pub fn narrow(
        self,
    ) -> Lanes<
        'l,
        T,
        Narrow,
        X,
        C,
        S,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        D,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    > {
        Lanes(self.0.vector_narrow_split())
    }

    /// The first four lanes of every packet, whose others are padding.
    pub fn first(
        self,
    ) -> Lanes<
        'l,
        T,
        Narrow,
        X,
        C,
        S,
        Time,
        m![{ Packet } % 4],
        D,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    > {
        Lanes(self.0.vector_narrow_trim())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
>
    Lanes<
        'l,
        T,
        Stage,
        X,
        C,
        S,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        D,
        Stashed,
        Context,
        ORDER,
        { Way4 },
    >
{
    /// Undoes [`narrow`](Self::narrow).
    pub fn widen(
        self,
    ) -> Lanes<'l, T, Widen, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }> {
        Lanes(self.0.vector_widen_concat())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
> Lanes<'l, T, Stage, X, C, S, Time, m![{ Packet } % 4], D, Stashed, Context, ORDER, { Way4 }>
{
    /// Undoes [`first`](Self::first).
    pub fn pad(
        self,
    ) -> Lanes<'l, T, Widen, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }> {
        Lanes(self.0.vector_widen_pad())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stashable,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    const ORDER: VeOrder,
    const WAY: Way,
> Lanes<'l, T, Stage, X, C, S, Time, Packet, D, Fresh, Standalone, ORDER, WAY>
{
    /// Keeps the stream as the operand [`Stash`] of one later operator.
    pub fn stash(
        self,
    ) -> Lanes<
        'l,
        T,
        Stage,
        X,
        C,
        S,
        Time,
        Packet,
        D,
        Occupied<D, VeTensorShape<X, C, S, Time, Packet>, WAY>,
        Standalone,
        ORDER,
        WAY,
    > {
        Lanes(self.0.vector_stash())
    }
}

impl<'l, const T: Tu, Stage: stage::Stage, X: M, C: M, S: M, Time: M, Packet: M>
    Pairs<'l, T, Stage, X, C, S, Time, Packet, f32, { Way4 }>
{
    pub fn mul(
        self,
        first: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
    ) -> Pairs<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pairs(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), first, second),
        )
    }

    /// [`mul`](Self::mul) on the second multiplier.
    pub fn mul1(
        self,
        first: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<f32, Shape<X, C, S, Time, Packet>>,
    ) -> Pairs<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pairs(
            self.0
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), first, second),
        )
    }

    /// The logarithm of the first stream.
    pub fn ln_first(self) -> Pairs<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pairs(self.0.vector_fp_unary(FpUnaryOp::Log, true, false))
    }

    /// The cosine of the first stream.
    pub fn cos_first(self) -> Pairs<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Pairs(self.0.vector_fp_unary(FpUnaryOp::Cos, true, false))
    }

    pub fn zip_add(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::AddF))
    }

    /// The first stream less the second.
    pub fn zip_sub(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::SubF))
    }

    pub fn zip_mul(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0)))
    }

    /// The first stream over the second.
    pub fn zip_div(self) -> Joined<'l, T, Fp, X, C, S, Time, Packet, f32, { Way4 }>
    where
        Stage: CanTransitionTo<Fp>,
    {
        Lanes(self.0.vector_fp_zip(FpBinaryOp::DivF))
    }
}

impl<'l, const T: Tu, Stage: stage::Stage, X: M, C: M, S: M, Time: M, Packet: M>
    Pairs<'l, T, Stage, X, C, S, Time, Packet, f32, { Way8 }>
{
    /// The sum on the last unit, eight lanes wide: faster than one after [`narrow`](Self::narrow).
    pub fn zip_add(self) -> Joined<'l, T, Clip, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Clip>,
    {
        Lanes(self.0.vector_clip_zip(ClipBinaryOpF32::Add))
    }

    /// The larger of the two.
    pub fn zip_max(self) -> Joined<'l, T, Clip, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Clip>,
    {
        Lanes(self.0.vector_clip_zip(ClipBinaryOpF32::Max))
    }

    pub fn zip_and(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpF32::BitAnd))
    }

    pub fn zip_or(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpF32::BitOr))
    }

    /// [`bits`](Lanes::bits) of both.
    pub fn bits(self) -> Pairs<'l, T, Stage, X, C, S, Time, Packet, i32, { Way8 }> {
        Pairs(self.0.vector_reinterpret())
    }
}

impl<'l, const T: Tu, Stage: stage::Stage, X: M, C: M, S: M, Time: M, Packet: M>
    Pairs<'l, T, Stage, X, C, S, Time, Packet, i32, { Way8 }>
{
    pub fn add(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pairs<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pairs(self.0.vector_fxp(FxpBinaryOp::AddFxp, first, second))
    }

    /// The upper half of the product: that of two fractions in fixed point.
    pub fn mul_fixed(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pairs<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pairs(self.0.vector_fxp(FxpBinaryOp::MulFxp, first, second))
    }

    pub fn shl1(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pairs<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pairs(self.0.vector_fxp(FxpBinaryOp::LeftShift, first, second))
    }

    pub fn shr1(
        self,
        first: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
        second: impl IntoGroupOperand<i32, Shape<X, C, S, Time, Packet>>,
    ) -> Pairs<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Pairs(
            self.0
                .vector_fxp(FxpBinaryOp::LogicRightShift, first, second),
        )
    }

    /// [`from_fixed`](Lanes::from_fixed) of both.
    pub fn from_fixed(
        self,
        integer: u32,
    ) -> Pairs<'l, T, FxpToFp, X, C, S, Time, Packet, f32, { Way8 }>
    where
        Stage: CanTransitionTo<FxpToFp>,
    {
        Pairs(self.0.vector_fxp_to_fp(integer))
    }

    pub fn zip_and(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpI32::BitAnd))
    }

    pub fn zip_or(self) -> Joined<'l, T, Logic, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Logic>,
    {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpI32::BitOr))
    }

    pub fn zip_add(self) -> Joined<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Lanes(self.0.vector_fxp_zip(FxpBinaryOp::AddFxp))
    }

    /// The first stream less the second.
    pub fn zip_sub(self) -> Joined<'l, T, Fxp, X, C, S, Time, Packet, i32, { Way8 }>
    where
        Stage: CanTransitionTo<Fxp>,
    {
        Lanes(self.0.vector_fxp_zip(FxpBinaryOp::SubFxp))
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
> Pairs<'l, T, Stage, X, C, S, Time, Packet, D, { Way8 }>
{
    /// [`narrow`](Lanes::narrow) of both.
    pub fn narrow(
        self,
    ) -> Pairs<'l, T, Narrow, X, C, S, m![{ Time }, { Packet } / 4], m![{ Packet } % 4], D> {
        Pairs(self.0.vector_narrow_split())
    }
}
