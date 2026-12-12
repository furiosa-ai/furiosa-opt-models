//! Closed execution vocabulary ([`Context`], [`Transfer`], [`Quantization`], [`Quant`]) and
//! zero-sized [`Method`] `Env` carrier.

use crate::MAPPING_LEVELS;
use furiosa_opt_std::prelude::DeviceSend;
use serde::{Deserialize, Serialize};
use std::marker::ConstParamTy;

/// Hardware execution context for a leaf operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Context {
    Main,
    Sub,
    Tdma,
    Pdma,
}

impl Context {
    pub const ALL: [Self; 4] = [Self::Main, Self::Sub, Self::Tdma, Self::Pdma];
    pub const NAMES: [&'static str; 4] = ["Main", "Sub", "Tdma", "Pdma"];
}

/// Numerical format override for a leaf operation when not inherited from its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Quantization {
    Bf16,
    Fp8,
    Nvfp4,
}

impl Quantization {
    pub const ALL: [Self; 3] = [Self::Bf16, Self::Fp8, Self::Nvfp4];
    pub const NAMES: [&'static str; 3] = ["Bf16", "Fp8", "Nvfp4"];
}

/// Boundary conversion path between differing producer and consumer mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Transfer {
    Noop,
    Switch,
    Tdma,
    Pdma,
    Hbm,
}

impl Transfer {
    pub const ALL: [Self; 5] = [Self::Noop, Self::Switch, Self::Tdma, Self::Pdma, Self::Hbm];
    pub const NAMES: [&'static str; 5] = ["Noop", "Switch", "Tdma", "Pdma", "Hbm"];

    pub const fn context(self) -> Context {
        match self {
            Self::Noop => Context::Main,
            Self::Switch => Context::Sub,
            Self::Tdma => Context::Tdma,
            Self::Pdma | Self::Hbm => Context::Pdma,
        }
    }
}

/// Optional precision override carried in [`Method`]; `Inherit` preserves weight dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy, Serialize, Deserialize)]
pub enum Quant {
    Inherit,
    Bf16,
    Fp8,
    Nvfp4,
}

impl Quant {
    pub const fn from_option(quantization: Option<Quantization>) -> Self {
        match quantization {
            None => Self::Inherit,
            Some(Quantization::Bf16) => Self::Bf16,
            Some(Quantization::Fp8) => Self::Fp8,
            Some(Quantization::Nvfp4) => Self::Nvfp4,
        }
    }

    pub const fn quantization(self) -> Option<Quantization> {
        match self {
            Self::Inherit => None,
            Self::Bf16 => Some(Quantization::Bf16),
            Self::Fp8 => Some(Quantization::Fp8),
            Self::Nvfp4 => Some(Quantization::Nvfp4),
        }
    }
}

/// Zero-sized `Env` carrier selecting execution [`Context`], boundary [`Transfer`], and optional
/// [`Quant`] override on [`crate::Module::forward`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct Method<
    const CONTEXT: Context,
    const TRANSFER: Transfer = { Transfer::Noop },
    const QUANT: Quant = { Quant::Inherit },
>;

/// Non-[`Method`] caller environment delegating to an op's default [`Method`].
pub trait PlainEnv {}

impl PlainEnv for () {}
impl<T: ?Sized> PlainEnv for &T {}
impl<A, B> PlainEnv for (A, B) {}
impl<A, B, C> PlainEnv for (A, B, C) {}
impl<const C: Context, const T: Transfer, const Q: Quant> !PlainEnv for Method<C, T, Q> {}

impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Method<CONTEXT, TRANSFER, QUANT>
{
    pub const FIELDS: &'static [&'static str] = &["context", "transfer", "quantization"];

    pub const fn context() -> Context {
        CONTEXT
    }

    pub const fn transfer() -> Transfer {
        TRANSFER
    }

    pub const fn quantization() -> Option<Quantization> {
        QUANT.quantization()
    }
}

/// Deterministic JSON schema describing the minimal closed vocabulary.
pub fn schema_json() -> String {
    serde_json::to_string_pretty(&serde_json::json!({
        "Context": Context::NAMES,
        "Quantization": Quantization::NAMES,
        "Transfer": Transfer::NAMES,
        "Mapping": MAPPING_LEVELS,
        "Method": Method::<{ Context::Main }>::FIELDS,
    }))
    .unwrap_or_else(|_| unreachable!("static schedule schema always serializes to JSON"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    /// Method is zero-sized and carries Context, Transfer, and optional Quantization in consts.
    #[test]
    fn method_is_zero_sized_const_env() {
        type M0 = Method<{ Context::Main }>;
        type M1 = Method<{ Context::Sub }, { Transfer::Switch }>;
        type M2 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
        assert_eq!(
            (size_of::<M0>(), size_of::<M1>(), size_of::<M2>()),
            (0, 0, 0)
        );
        assert_eq!(
            (M0::context(), M0::transfer(), M0::quantization()),
            (Context::Main, Transfer::Noop, None)
        );
        assert_eq!(
            (M1::context(), M1::transfer()),
            (Context::Sub, Transfer::Switch)
        );
        assert_eq!(M2::quantization(), Some(Quantization::Fp8));
    }

    /// Schema JSON deterministically exports the minimal closed two-concept vocabulary.
    #[test]
    fn schema_json_exports_minimal_vocabulary() {
        let raw = schema_json();
        assert_eq!(raw, schema_json());
        let v: Value = serde_json::from_str(&raw).expect("valid schema JSON");
        assert_eq!(v["Context"], json!(["Main", "Sub", "Tdma", "Pdma"]));
        assert_eq!(v["Quantization"], json!(["Bf16", "Fp8", "Nvfp4"]));
        assert_eq!(
            v["Transfer"],
            json!(["Noop", "Switch", "Tdma", "Pdma", "Hbm"])
        );
        assert_eq!(
            v["Mapping"],
            json!(["Sequence", "Chip", "Cluster", "Slice", "InSlice"])
        );
        assert_eq!(v["Method"], json!(["context", "transfer", "quantization"]));
    }
}
