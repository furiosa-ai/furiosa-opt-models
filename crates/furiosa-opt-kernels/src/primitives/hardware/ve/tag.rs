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
        Self::both((first, BitReq::One), (second, BitReq::One))
    }

    pub const fn both_clear(first: usize, second: usize) -> Self {
        Self::both((first, BitReq::Zero), (second, BitReq::Zero))
    }

    /// Those that pass comparison `set` and fail comparison `clear`.
    pub const fn set_clear(set: usize, clear: usize) -> Self {
        Self::both((set, BitReq::One), (clear, BitReq::Zero))
    }

    /// Written out, as the compiler of a kernel assigns to no element of a guard's array.
    const fn both(first: (usize, BitReq), second: (usize, BitReq)) -> Self {
        const fn at(bit: usize, first: (usize, BitReq), second: (usize, BitReq)) -> BitReq {
            if bit == first.0 {
                first.1
            } else if bit == second.0 {
                second.1
            } else {
                BitReq::Ignore
            }
        }
        Self(TagGuard::matches([
            at(0, first, second),
            at(1, first, second),
            at(2, first, second),
            at(3, first, second),
        ]))
    }
}

/// For an operand after another, `imm(..).rf(guard.into(), &held)`.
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

/// The values that registers hold, for the tags of `guard`.
#[inline(always)]
pub fn reg<D: VeScalar, Mapping: M, Reg: RegPayload<D, Mapping>, Held: PortArg<D, Mapping, Reg>>(
    guard: Guard,
    held: Held,
) -> VeOperandBuilder<D, Mapping, Reg, Held::Mark, AtRf> {
    Branched::rf(guard.0, held)
}
