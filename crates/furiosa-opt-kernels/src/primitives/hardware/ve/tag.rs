//! Operands that reach only the values of some tag.
//!
//! A pass tags each value by the four comparisons it passes, a bit for each, and a [`Guard`] tells
//! which tags its operand is for: `x.max(imm(Guard::set(0), 0.0f32))` bounds the values that pass the
//! first comparison, and leaves the rest.

use furiosa_opt_std::prelude::*;

/// The tags that an operand is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guard(TagGuard);

impl Guard {
    /// Every tag.
    pub const fn all() -> Self {
        Self(TagGuard::all())
    }

    /// Those that pass comparison `bit`.
    pub const fn set(bit: usize) -> Self {
        Self::both_set(bit, bit)
    }

    /// Those that fail comparison `bit`.
    pub const fn clear(bit: usize) -> Self {
        Self::both_clear(bit, bit)
    }

    pub const fn both_set(first: usize, second: usize) -> Self {
        Self::both(first, second, BitReq::One)
    }

    pub const fn both_clear(first: usize, second: usize) -> Self {
        Self::both(first, second, BitReq::Zero)
    }

    const fn both(first: usize, second: usize, value: BitReq) -> Self {
        let mut bits = [BitReq::Ignore; 4];
        bits[first] = value;
        bits[second] = value;
        Self(TagGuard::matches(bits))
    }
}

/// For a third operand, `two_imm(..).imm(guard.into(), value)`.
impl From<Guard> for TagGuard {
    #[inline(always)]
    fn from(guard: Guard) -> Self {
        guard.0
    }
}

/// The constant `value`, for the tags of `guard`.
#[inline(always)]
pub fn imm<D: VeScalar, Mapping: M, Value: RegPayload<D, Mapping>>(
    guard: Guard,
    value: Value,
) -> VeOperandBuilder<D, Mapping, Value::Canonical, NoStash, OneReg> {
    Branched::imm(guard.0, value)
}

/// The values of `register`, for the tags of `guard`.
#[inline(always)]
pub fn reg<
    D: VeScalar,
    Mapping: M,
    Value: RegPayload<D, Mapping>,
    A: PortArg<D, Mapping, Value>,
>(
    guard: Guard,
    register: A,
) -> VeOperandBuilder<D, Mapping, Value, A::Mark, AtRf> {
    Branched::rf(guard.0, register)
}

/// Two constants, each for the tags of its own guard.
#[inline(always)]
pub fn two_imm<D: VeScalar, Mapping: M, First, Second>(
    (first, a): (Guard, First),
    (second, b): (Guard, Second),
) -> VeOperandBuilder<D, Mapping, First::Canonical, NoStash, TwoRegs>
where
    First: RegPayload<D, Mapping>,
    Second: RegPayload<
            D,
            Mapping,
            Value = <First::Canonical as RegPayload<D, Mapping>>::Value,
            Port = <First::Canonical as RegPayload<D, Mapping>>::Port,
        >,
{
    Branched::imm(first.0, a).imm(second.0, b)
}

/// A constant and the values of a register, each for the tags of its own guard.
#[inline(always)]
pub fn imm_reg<D: VeScalar, Mapping: M, Value, A>(
    (constant, value): (Guard, Value),
    (held, register): (Guard, A),
) -> VeOperandBuilder<D, Mapping, Value::Canonical, A::Mark, AtRf>
where
    Value: RegPayload<D, Mapping>,
    A: PortArg<D, Mapping, Value::Canonical>,
{
    Branched::imm(constant.0, value).rf(held.0, register)
}
