//! Boundary parser and plain-ANF Rust emitter locked directly to [`furiosa_opt_core`](crate).

use crate::{Context, Quantization, Transfer};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transfer: Option<Transfer>,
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
        let mut scope = Scope {
            defined: ["device", "model", "state"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            mutable: ["device", "state"].into_iter().map(str::to_owned).collect(),
        };
        for param in &self.params {
            let (name, is_mut) = strip_mut(&param.name);
            scope.bind(name, is_mut);
        }
        let maps: HashMap<&str, &MappingSpec> =
            self.mappings.iter().map(|m| (m.name.as_str(), m)).collect();
        validate_stmts(&self.stmts, &maps, &mut scope)?;
        if !self.result.trim().is_empty() {
            require_defined("result", &self.result, &scope.defined)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Scope {
    defined: HashSet<String>,
    mutable: HashSet<String>,
}

impl Scope {
    fn bind(&mut self, name: &str, is_mut: bool) {
        self.defined.insert(name.to_owned());
        if is_mut {
            self.mutable.insert(name.to_owned());
        } else {
            self.mutable.remove(name);
        }
    }

    fn is_mutable(&self, name: &str) -> bool {
        self.defined.contains(name) && self.mutable.contains(name)
    }
}

pub(self) fn strip_m_macro(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("m![")
        .and_then(|rest| rest.strip_suffix(']'))
        .map(str::trim)
        .unwrap_or(trimmed)
}

fn has_axis_expr(raw: &str) -> bool {
    strip_m_macro(raw).chars().any(|c| c.is_ascii_alphabetic())
}

fn strip_mut(value: &str) -> (&str, bool) {
    match value.strip_prefix("mut ") {
        Some(rest) => (rest, true),
        None => (value, false),
    }
}

fn require_defined(
    field: &'static str,
    expr: &str,
    defined: &HashSet<String>,
) -> Result<(), EmitError> {
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let tok = &expr[start..i];
            let preceded_dot = start > 0 && bytes[start - 1] == b'.';
            let preceded_path = start >= 2 && &bytes[start - 2..start] == b"::";
            let followed_path = i + 1 < bytes.len() && &bytes[i..i + 2] == b"::";
            let followed_bang = i < bytes.len() && bytes[i] == b'!';
            let skip = matches!(
                tok,
                "true"
                    | "false"
                    | "mut"
                    | "ref"
                    | "as"
                    | "crate"
                    | "super"
                    | "core"
                    | "std"
                    | "self"
                    | "Self"
                    | "bf16"
                    | "f32"
                    | "f16"
                    | "i32"
                    | "u32"
                    | "usize"
                    | "isize"
                    | "bool"
                    | "m"
            ) || tok.starts_with(|c: char| c.is_ascii_uppercase())
                || preceded_dot
                || preceded_path
                || followed_path
                || followed_bang;
            if !skip && !defined.contains(tok) {
                return Err(EmitError::InvalidField {
                    field,
                    value: format!("undefined variable `{tok}` in `{expr}`"),
                });
            }
        } else {
            i += 1;
        }
    }
    Ok(())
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

fn validate_stmts(
    stmts: &[Stmt],
    maps: &HashMap<&str, &MappingSpec>,
    scope: &mut Scope,
) -> Result<(), EmitError> {
    for stmt in stmts {
        match stmt {
            Stmt::Run {
                bind,
                assign,
                path,
                state_expr,
                args,
                ..
            } => {
                if *assign {
                    require_ident("Run.bind", bind)?;
                } else {
                    require_binding("Run.bind", bind)?;
                }
                require_nonempty("Run.path", path)?;
                require_nonempty("Run.state_expr", state_expr)?;
                require_defined("Run.state_expr", state_expr, &scope.defined)?;
                for arg in args {
                    require_defined("Run.args", arg, &scope.defined)?;
                }
                let (name, is_mut) = strip_mut(bind);
                if *assign {
                    if !scope.is_mutable(name) {
                        return Err(EmitError::InvalidField {
                            field: "Run.bind",
                            value: format!("assign target `{name}` must be a mutable var in scope"),
                        });
                    }
                } else {
                    scope.bind(name, is_mut);
                }
            }
            Stmt::Convert {
                bind,
                assign,
                from_map,
                to_map,
                transfer,
                arg,
            } => {
                if *assign {
                    require_ident("Convert.bind", bind)?;
                } else {
                    require_binding("Convert.bind", bind)?;
                }
                require_nonempty("Convert.from_map", from_map)?;
                require_nonempty("Convert.to_map", to_map)?;
                require_nonempty("Convert.arg", arg)?;
                require_defined("Convert.arg", arg, &scope.defined)?;
                if !(matches!(transfer, Transfer::Noop) && from_map == to_map) {
                    match (maps.get(from_map.as_str()), maps.get(to_map.as_str())) {
                        (Some(from), Some(to)) => {
                            if !has_axis_expr(&from.in_slice) {
                                return Err(EmitError::InvalidField {
                                    field: "Convert.from_map",
                                    value: format!(
                                        "mapping `{from_map}` lacks axis expression in `in_slice`: `{}`",
                                        from.in_slice
                                    ),
                                });
                            }
                            if !has_axis_expr(&to.in_slice) {
                                return Err(EmitError::InvalidField {
                                    field: "Convert.to_map",
                                    value: format!(
                                        "mapping `{to_map}` lacks axis expression in `in_slice`: `{}`",
                                        to.in_slice
                                    ),
                                });
                            }
                        }
                        (Some(_), None) => {
                            return Err(EmitError::InvalidField {
                                field: "Convert.to_map",
                                value: format!(
                                    "mapping `{to_map}` missing from `mappings` (cannot mix with `{from_map}`)"
                                ),
                            });
                        }
                        (None, Some(_)) => {
                            return Err(EmitError::InvalidField {
                                field: "Convert.from_map",
                                value: format!(
                                    "mapping `{from_map}` missing from `mappings` (cannot mix with `{to_map}`)"
                                ),
                            });
                        }
                        (None, None) => {}
                    }
                }
                let (name, is_mut) = strip_mut(bind);
                if *assign {
                    if !scope.is_mutable(name) {
                        return Err(EmitError::InvalidField {
                            field: "Convert.bind",
                            value: format!("assign target `{name}` must be a mutable var in scope"),
                        });
                    }
                } else {
                    scope.bind(name, is_mut);
                }
            }
            Stmt::Begin {
                bind,
                state_bind,
                path,
                args,
                ..
            } => {
                require_binding("Begin.bind", bind)?;
                require_binding("Begin.state_bind", state_bind)?;
                require_nonempty("Begin.path", path)?;
                for arg in args {
                    require_defined("Begin.args", arg, &scope.defined)?;
                }
                for raw in [bind, state_bind] {
                    let (name, is_mut) = strip_mut(raw);
                    scope.bind(name, is_mut);
                }
            }
            Stmt::For { var, bound, body } => {
                require_ident("For.var", var)?;
                require_nonempty("For.bound", bound)?;
                if !bound.trim().chars().all(|c| c.is_ascii_digit()) {
                    require_defined("For.bound", bound, &scope.defined)?;
                }
                let mut child = scope.clone();
                child.bind(var, false);
                validate_stmts(body, maps, &mut child)?;
            }
            Stmt::Branch {
                cond,
                then_body,
                else_body,
            } => {
                require_nonempty("Branch.cond", cond)?;
                if matches!(cond.trim(), "true" | "false") {
                    return Err(EmitError::InvalidField {
                        field: "Branch.cond",
                        value: cond.clone(),
                    });
                }
                require_defined("Branch.cond", cond, &scope.defined)?;
                validate_stmts(then_body, maps, &mut scope.clone())?;
                validate_stmts(else_body, maps, &mut scope.clone())?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"{"fn_name":"s","model_type":"M","state_type":"S","params":[{"name":"x","ty":"usize"}],"stmts":[{"kind":"Run","bind":"y","path":"p","context":"Main","transfer":"Switch","state_expr":"state","args":["x"]}],"result":"y"}"#;

    /// Unknown Context or Transfer variants fail serde deserialization loudly.
    #[test]
    fn invalid_context_or_transfer_fails_deserialization() {
        assert!(ScheduleSpec::from_json(&BASE.replace("\"Main\"", "\"Warp\"")).is_err());
        assert!(ScheduleSpec::from_json(&BASE.replace("\"Switch\"", "\"Teleport\"")).is_err());
    }

    /// Undefined variables, inner-block leaks, and literal `if true` fail boundary validation.
    #[test]
    fn rejects_undefined_vars_scope_leaks_and_trivial_branches() {
        let undef = BASE.replace(r#""args":["x"]"#, r#""args":["v_999"]"#);
        assert!(ScheduleSpec::from_json(&undef).is_err());

        let trivial_branch = r#"{"fn_name":"s","model_type":"M","state_type":"S","params":[{"name":"x","ty":"usize"}],"stmts":[{"kind":"Branch","cond":"true","then_body":[{"kind":"Run","bind":"_y","path":"p","context":"Main","transfer":"Noop","state_expr":"&mut ()","args":["x"]}]}],"result":"x"}"#;
        assert!(ScheduleSpec::from_json(trivial_branch).is_err());

        let leaked = r#"{"fn_name":"s","model_type":"M","state_type":"S","params":[{"name":"x","ty":"usize"}],"stmts":[{"kind":"For","var":"_i","bound":"2","body":[{"kind":"Run","bind":"inner","path":"p","context":"Main","transfer":"Noop","state_expr":"&mut ()","args":["x"]}]}],"result":"inner"}"#;
        assert!(ScheduleSpec::from_json(leaked).is_err());
    }

    /// Distinct-mapping Convert without axis expressions or mixed with undefined mappings is rejected.
    #[test]
    fn rejects_phantom_convert_without_axis_expr() {
        let numeric = r#"{
            "fn_name": "s", "model_type": "M", "state_type": "S",
            "params": [{"name": "x", "ty": "usize"}],
            "mappings": [
                {"name": "A", "sequence": "1", "chip": "1", "cluster": "2", "slice": "64", "in_slice": "256"},
                {"name": "B", "sequence": "1", "chip": "1", "cluster": "2", "slice": "64", "in_slice": "512"}
            ],
            "stmts": [{"kind": "Convert", "bind": "y", "from_map": "A", "to_map": "B", "transfer": "Switch", "arg": "x"}],
            "result": "y"
        }"#;
        assert!(ScheduleSpec::from_json(numeric).is_err());

        let mixed = r#"{
            "fn_name": "s", "model_type": "M", "state_type": "S",
            "params": [{"name": "x", "ty": "usize"}],
            "mappings": [
                {"name": "A", "sequence": "1", "chip": "1", "cluster": "1", "slice": "1", "in_slice": "Rows, Hidden"}
            ],
            "stmts": [{"kind": "Convert", "bind": "y", "from_map": "A", "to_map": "Missing", "transfer": "Tdma", "arg": "x"}],
            "result": "y"
        }"#;
        assert!(ScheduleSpec::from_json(mixed).is_err());

        let noop_same = r#"{
            "fn_name": "s", "model_type": "M", "state_type": "S",
            "params": [{"name": "x", "ty": "usize"}],
            "mappings": [
                {"name": "A", "sequence": "1", "chip": "1", "cluster": "1", "slice": "1", "in_slice": "256"}
            ],
            "stmts": [{"kind": "Convert", "bind": "y", "from_map": "A", "to_map": "A", "transfer": "Noop", "arg": "x"}],
            "result": "y"
        }"#;
        assert!(ScheduleSpec::from_json(noop_same).is_ok());
    }

    /// Shadowing a mutable variable with an immutable binding revokes assignability.
    #[test]
    fn rejects_assign_after_immutable_shadow() {
        let run_shadow = r#"{
            "fn_name": "s", "model_type": "M", "state_type": "S",
            "params": [{"name": "x", "ty": "usize"}],
            "stmts": [
                {"kind": "Run", "bind": "mut y", "path": "a", "context": "Main", "transfer": "Noop", "state_expr": "state", "args": ["x"]},
                {"kind": "Run", "bind": "y", "path": "b", "context": "Main", "transfer": "Noop", "state_expr": "state", "args": ["y"]},
                {"kind": "Run", "bind": "y", "assign": true, "path": "c", "context": "Main", "transfer": "Noop", "state_expr": "state", "args": ["y"]}
            ],
            "result": "y"
        }"#;
        assert!(ScheduleSpec::from_json(run_shadow).is_err());

        let convert_shadow = r#"{
            "fn_name": "s", "model_type": "M", "state_type": "S",
            "params": [{"name": "x", "ty": "usize"}],
            "mappings": [{"name": "A", "sequence": "1", "chip": "1", "cluster": "1", "slice": "1", "in_slice": "256"}],
            "stmts": [
                {"kind": "Run", "bind": "mut y", "path": "a", "context": "Main", "transfer": "Noop", "state_expr": "state", "args": ["x"]},
                {"kind": "Convert", "bind": "y", "from_map": "A", "to_map": "A", "transfer": "Noop", "arg": "y"},
                {"kind": "Convert", "bind": "y", "assign": true, "from_map": "A", "to_map": "A", "transfer": "Noop", "arg": "y"}
            ],
            "result": "y"
        }"#;
        assert!(ScheduleSpec::from_json(convert_shadow).is_err());

        let for_shadow = r#"{
            "fn_name": "s", "model_type": "M", "state_type": "S",
            "params": [{"name": "mut i", "ty": "usize"}],
            "stmts": [
                {"kind": "For", "var": "i", "bound": "2", "body": [
                    {"kind": "Run", "bind": "i", "assign": true, "path": "a", "context": "Main", "transfer": "Noop", "state_expr": "state", "args": ["i"]}
                ]}
            ],
            "result": "i"
        }"#;
        assert!(ScheduleSpec::from_json(for_shadow).is_err());
    }
}
