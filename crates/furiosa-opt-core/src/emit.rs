//! Boundary parser and plain-ANF Rust emitter locked directly to [`furiosa_opt_core`](crate).

use crate::{Context, Quantization, Transfer};
use serde::{Deserialize, Serialize};
use std::fmt;

mod render;

/// Failure parsing a JSON schedule or validating its emitted Rust tokens.
#[derive(Debug)]
pub enum EmitError {
    Json(serde_json::Error),
    InvalidField { field: &'static str, value: String },
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(err) => write!(f, "invalid schedule JSON: {err}"),
            Self::InvalidField { field, value } => {
                write!(f, "invalid schedule field `{field}`: `{value}`")
            }
        }
    }
}

impl std::error::Error for EmitError {}

impl From<serde_json::Error> for EmitError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

/// Complete JSON specification of one plain-Rust scheduled model entry point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleSpec {
    pub fn_name: String,
    pub model_type: String,
    pub state_type: String,
    #[serde(default)]
    pub result_type: Option<String>,
    #[serde(default)]
    pub params: Vec<ParamSpec>,
    #[serde(default)]
    pub mappings: Vec<MappingSpec>,
    pub stmts: Vec<Stmt>,
    pub result: String,
}

/// Typed input parameter of a scheduled function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamSpec {
    pub name: String,
    pub ty: String,
}

/// Five-level `m![...]` hardware tensor placement implementing [`crate::Mapping`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MappingSpec {
    pub name: String,
    pub sequence: String,
    pub chip: String,
    pub cluster: String,
    pub slice: String,
    pub in_slice: String,
}

/// One ANF statement inside a scheduled function body.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Stmt {
    Run {
        bind: String,
        #[serde(default)]
        assign: bool,
        path: String,
        context: Context,
        transfer: Transfer,
        #[serde(default)]
        quantization: Option<Quantization>,
        state_expr: String,
        args: Vec<String>,
    },
    Convert {
        bind: String,
        #[serde(default)]
        assign: bool,
        from_map: String,
        to_map: String,
        transfer: Transfer,
        arg: String,
    },
    Begin {
        bind: String,
        state_bind: String,
        path: String,
        context: Context,
        args: Vec<String>,
    },
    For {
        var: String,
        bound: String,
        body: Vec<Stmt>,
    },
    Branch {
        cond: String,
        then_body: Vec<Stmt>,
        #[serde(default)]
        else_body: Vec<Stmt>,
    },
}

impl ScheduleSpec {
    /// Parses a canonical [`ScheduleSpec`] JSON into a validated spec.
    pub fn from_json(input: &str) -> Result<Self, EmitError> {
        let spec: Self = serde_json::from_str(input)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Emits standalone plain ANF Rust calling real `Module::forward` leaves with [`crate::Method`].
    pub fn emit_rust(&self) -> Result<String, EmitError> {
        self.validate()?;
        Ok(render::emit_schedule(self))
    }

    fn validate(&self) -> Result<(), EmitError> {
        require_ident("fn_name", &self.fn_name)?;
        require_nonempty("model_type", &self.model_type)?;
        require_nonempty("state_type", &self.state_type)?;
        for param in &self.params {
            require_binding("params.name", &param.name)?;
            require_nonempty("params.ty", &param.ty)?;
        }
        for map in &self.mappings {
            require_ident("mappings.name", &map.name)?;
            for (field, val) in [
                ("mappings.sequence", &map.sequence),
                ("mappings.chip", &map.chip),
                ("mappings.cluster", &map.cluster),
                ("mappings.slice", &map.slice),
                ("mappings.in_slice", &map.in_slice),
            ] {
                require_nonempty(field, val)?;
            }
        }
        validate_stmts(&self.stmts)
    }
}

fn require_ident(field: &'static str, value: &str) -> Result<(), EmitError> {
    let mut chars = value.chars();
    let valid = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    valid.then_some(()).ok_or_else(|| EmitError::InvalidField {
        field,
        value: value.to_owned(),
    })
}

fn require_binding(field: &'static str, value: &str) -> Result<(), EmitError> {
    require_ident(field, value.strip_prefix("mut ").unwrap_or(value))
}

fn require_nonempty(field: &'static str, value: &str) -> Result<(), EmitError> {
    let valid = !value.trim().is_empty() && !value.contains('\n');
    valid.then_some(()).ok_or_else(|| EmitError::InvalidField {
        field,
        value: value.to_owned(),
    })
}

fn validate_stmts(stmts: &[Stmt]) -> Result<(), EmitError> {
    for stmt in stmts {
        match stmt {
            Stmt::Run {
                bind,
                assign,
                path,
                state_expr,
                ..
            } => {
                if *assign {
                    require_ident("Run.bind", bind)?;
                } else {
                    require_binding("Run.bind", bind)?;
                }
                require_nonempty("Run.path", path)?;
                require_nonempty("Run.state_expr", state_expr)?;
            }
            Stmt::Convert {
                bind,
                assign,
                from_map,
                to_map,
                arg,
                ..
            } => {
                if *assign {
                    require_ident("Convert.bind", bind)?;
                } else {
                    require_binding("Convert.bind", bind)?;
                }
                require_nonempty("Convert.from_map", from_map)?;
                require_nonempty("Convert.to_map", to_map)?;
                require_nonempty("Convert.arg", arg)?;
            }
            Stmt::Begin {
                bind,
                state_bind,
                path,
                ..
            } => {
                require_binding("Begin.bind", bind)?;
                require_binding("Begin.state_bind", state_bind)?;
                require_nonempty("Begin.path", path)?;
            }
            Stmt::For { var, bound, body } => {
                require_ident("For.var", var)?;
                require_nonempty("For.bound", bound)?;
                validate_stmts(body)?;
            }
            Stmt::Branch {
                cond,
                then_body,
                else_body,
            } => {
                require_nonempty("Branch.cond", cond)?;
                validate_stmts(then_body)?;
                validate_stmts(else_body)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"{"fn_name":"s","model_type":"M","state_type":"S","stmts":[{"kind":"Run","bind":"y","path":"p","context":"Main","transfer":"Switch","state_expr":"state","args":["x"]}],"result":"y"}"#;

    /// Unknown Context or Transfer variants fail serde deserialization loudly.
    #[test]
    fn invalid_context_or_transfer_fails_deserialization() {
        assert!(ScheduleSpec::from_json(&BASE.replace("\"Main\"", "\"Warp\"")).is_err());
        assert!(ScheduleSpec::from_json(&BASE.replace("\"Switch\"", "\"Teleport\"")).is_err());
    }
}
