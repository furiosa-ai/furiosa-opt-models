//! What the config of a served model's checkpoint must declare.
//!
//! - Each model reads the fields it compiles into a plain struct and compares them with
//!   [`fixed`], so a checkpoint its kernels would compute wrongly is refused before a parameter is
//!   read. A field no model reads is not checked.
//! - A [`Refusal`] is `Invalid` for a malformed value and `Unsupported` for a well-formed one that
//!   the compiled model does not hold.
//! - A model's module is `<kind>::<model type>`, whose `check` the registry calls; what several
//!   declare alike is in [`common`].

pub(crate) mod common;
pub(crate) mod decoder;
pub(crate) mod diffusion;
pub(crate) mod encoder;

use crate::Error;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::fmt::Debug;

/// The prefix of the base model in a checkpoint of a class with a head: Hugging Face's
/// `base_model_prefix`.
pub(crate) const PREFIX: &str = "model";

/// Why a document is refused, with the field it names first.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Refusal {
    Unsupported(String),
    Invalid(String),
}

impl Refusal {
    /// The error of a refusal of the document `name`.
    pub(crate) fn at(self, name: &str) -> Error {
        let name = name.to_owned();
        match self {
            Self::Unsupported(reason) => Error::Unsupported { name, reason },
            Self::Invalid(reason) => Error::InvalidData { name, reason },
        }
    }

    /// The same refusal of a field below `parent`.
    fn under(self, parent: &str) -> Self {
        match self {
            Self::Unsupported(reason) => Self::Unsupported(format!("{parent}.{reason}")),
            Self::Invalid(reason) => Self::Invalid(format!("{parent}.{reason}")),
        }
    }
}

/// Reads the fields of `T` from a document, naming the field an error comes from.
pub(crate) fn parse<T: DeserializeOwned>(document: &Value) -> Result<T, Refusal> {
    serde_path_to_error::deserialize(document).map_err(|error| {
        let path = error.path().to_string();
        let reason = error.into_inner();
        Refusal::Invalid(match path.as_str() {
            "." | "?" => reason.to_string(),
            path => format!("{path}: {reason}"),
        })
    })
}

/// Refuses a value other than the one the model compiles.
pub(crate) fn fixed<T: Debug + PartialEq>(
    field: &str,
    found: T,
    compiled: T,
) -> Result<(), Refusal> {
    match found == compiled {
        true => Ok(()),
        false => Err(Refusal::Unsupported(format!(
            "{field}: found {found:?}, compiled {compiled:?}"
        ))),
    }
}

/// `value`, refused unless it is positive and finite.
pub(crate) fn positive(field: &str, value: f64) -> Result<f64, Refusal> {
    match value.is_finite() && value > 0.0 {
        true => Ok(value),
        false => Err(Refusal::Invalid(format!(
            "{field}: found {value}, expected a positive finite value"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use serde_json::json;

    /// A malformed field is invalid by its path, and a well-formed one of another value
    /// unsupported.
    #[test]
    fn names_the_field_it_refuses() {
        #[derive(Debug, Deserialize)]
        struct Outer {
            inner: Inner,
        }
        #[derive(Debug, Deserialize)]
        struct Inner {
            size: usize,
        }
        let read = parse::<Outer>(&json!({"inner": {"size": 3}})).unwrap();
        assert_eq!(
            fixed("inner.size", read.inner.size, 4),
            Err(Refusal::Unsupported(
                "inner.size: found 3, compiled 4".into()
            ))
        );
        match parse::<Outer>(&json!({"inner": {"size": "3"}})) {
            Err(Refusal::Invalid(reason)) => {
                assert!(reason.starts_with("inner.size: "), "{reason}")
            }
            other => panic!("{other:?}"),
        }
        assert!(positive("theta", f64::INFINITY).is_err() && positive("theta", 0.0).is_err());
    }
}
