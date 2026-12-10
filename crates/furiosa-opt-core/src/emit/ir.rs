//! Scheduler `ScheduleIr` JSON boundary parser and lowering into [`ScheduleSpec`].

use super::{EmitError, MappingSpec, ParamSpec, ScheduleSpec, Stmt};
use crate::{Context, MAX_CLUSTER, MAX_SLICES, MAX_SRAM_PAGES, Quantization, Transfer};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Hardware memory space emitted by the scheduler's `ScheduleIr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScheduleMemory {
    Hbm,
    Dm,
    Trf,
    Vrf,
}

/// Per-tensor hardware placement emitted by the scheduler.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleMapping {
    pub memory: ScheduleMemory,
    pub chip: usize,
    pub cluster: usize,
    pub pe: usize,
    pub slice_factor: usize,
    pub tile_rows: usize,
    pub depth: usize,
    pub sram_pages: usize,
}

impl ScheduleMapping {
    fn to_spec(&self, name: String) -> Result<MappingSpec, EmitError> {
        let slices = self.pe.saturating_mul(self.slice_factor);
        let total = self.cluster.saturating_mul(slices);
        let legal = self.chip >= 1
            && (1..=MAX_CLUSTER).contains(&self.cluster)
            && (1..=4).contains(&self.pe)
            && (1..=64).contains(&self.slice_factor)
            && total <= MAX_SLICES
            && self.tile_rows >= 1
            && (1..=3).contains(&self.depth)
            && self.sram_pages <= MAX_SRAM_PAGES;
        if !legal {
            return Err(EmitError::InvalidField {
                field: "mapping",
                value: format!("{self:?}"),
            });
        }
        let (cluster, slice) = match self.memory {
            ScheduleMemory::Hbm => (1, 1),
            ScheduleMemory::Dm | ScheduleMemory::Trf | ScheduleMemory::Vrf => {
                (self.cluster, slices)
            }
        };
        Ok(MappingSpec {
            name,
            sequence: self.tile_rows.to_string(),
            chip: self.chip.to_string(),
            cluster: cluster.to_string(),
            slice: slice.to_string(),
            in_slice: (self.sram_pages.max(1) * 64).to_string(),
        })
    }
}

/// Input parameter emitted in `ScheduleIr`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleParam {
    pub name: String,
    pub mapping: ScheduleMapping,
}

/// Ordered scheduled op emitted in `ScheduleIr`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleOp {
    pub op: String,
    pub context: Context,
    pub transfer: Transfer,
    pub quantization: Quantization,
    pub mapping: ScheduleMapping,
    pub args: Vec<String>,
    pub order: usize,
}

/// Top-level `ScheduleIr` JSON produced by `furiosa-opt-schedule solve --emit-schedule`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleIr {
    pub program: String,
    pub params: Vec<ScheduleParam>,
    pub ops: Vec<ScheduleOp>,
}

impl ScheduleIr {
    /// Lowers a validated `ScheduleIr` into a [`ScheduleSpec`] emitting plain ANF Rust.
    pub fn into_spec(mut self) -> Result<ScheduleSpec, EmitError> {
        self.ops.sort_by_key(|op| op.order);
        let used_raw: HashSet<&str> = self
            .ops
            .iter()
            .flat_map(|op| op.args.iter().map(String::as_str))
            .collect();
        let op_names: HashSet<&str> = self.ops.iter().map(|op| op.op.as_str()).collect();
        let (mut params, mut mappings, mut stmts) = (Vec::new(), Vec::new(), Vec::new());
        let (mut used_maps, mut used_fields) = (HashSet::new(), HashSet::new());
        let mut env: HashMap<String, (String, Option<(String, usize)>)> = HashMap::new();

        for param in &self.params {
            let base = sanitize_ident(&param.name);
            let bind = match used_raw.contains(param.name.as_str()) {
                true => base.clone(),
                false => format!("_{base}"),
            };
            let map_name = unique_name(&format!("{}Map", pascal_ident(&base)), &mut used_maps);
            mappings.push(param.mapping.to_spec(map_name.clone())?);
            params.push(ParamSpec {
                name: bind.clone(),
                ty: "Tensor".to_owned(),
            });
            env.insert(
                param.name.clone(),
                (bind, Some((map_name, param.mapping.chip))),
            );
        }

        for arg in self.ops.iter().flat_map(|op| &op.args) {
            if !env.contains_key(arg) && !op_names.contains(arg.as_str()) {
                let ident = sanitize_ident(arg);
                params.push(ParamSpec {
                    name: ident.clone(),
                    ty: "Tensor".to_owned(),
                });
                env.insert(arg.clone(), (ident, None));
            }
        }

        let mut last_bind = String::new();
        for (idx, op) in self.ops.iter().enumerate() {
            let field = unique_name(
                &sanitize_ident(op.op.rsplit('.').next().unwrap_or(&op.op)),
                &mut used_fields,
            );
            let map_name = unique_name(&format!("{}Map", pascal_ident(&field)), &mut used_maps);
            mappings.push(op.mapping.to_spec(map_name.clone())?);

            let mut resolved = Vec::with_capacity(op.args.len());
            let mut first_map = None;
            for (pos, raw_arg) in op.args.iter().enumerate() {
                let (var, map_info) =
                    env.get(raw_arg)
                        .cloned()
                        .ok_or_else(|| EmitError::InvalidField {
                            field: "ops.args",
                            value: raw_arg.clone(),
                        })?;
                if pos == 0 {
                    first_map = map_info;
                }
                resolved.push(var);
            }

            if op.transfer != Transfer::Noop
                && let Some((from_map, from_chip)) = first_map
                && (from_chip == op.mapping.chip || op.transfer == Transfer::Pdma)
                && let Some(first) = resolved.first_mut()
            {
                let cv = format!("cv_{field}");
                stmts.push(Stmt::Convert {
                    bind: cv.clone(),
                    from_map,
                    to_map: map_name.clone(),
                    transfer: op.transfer,
                    arg: first.clone(),
                });
                *first = cv;
            }

            let is_last = idx + 1 == self.ops.len();
            let bind = match is_last || used_raw.contains(op.op.as_str()) {
                true => format!("v_{field}"),
                false => format!("_v_{field}"),
            };
            stmts.push(Stmt::Run {
                bind: bind.clone(),
                path: field,
                context: op.context,
                transfer: op.transfer,
                quantization: Some(op.quantization),
                state_expr: "state".to_owned(),
                args: resolved,
            });
            env.insert(
                op.op.clone(),
                (bind.clone(), Some((map_name, op.mapping.chip))),
            );
            if is_last {
                last_bind = bind;
            }
        }

        let fn_name = sanitize_ident(self.program.rsplit("::").next().unwrap_or(&self.program));
        Ok(ScheduleSpec {
            fn_name,
            model_type: "Model".to_owned(),
            state_type: "State".to_owned(),
            result_type: (!last_bind.is_empty()).then(|| "Tensor".to_owned()),
            params,
            mappings,
            stmts,
            result: last_bind,
        })
    }
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_end_matches('_');
    match trimmed.as_bytes().first() {
        None => "item".to_owned(),
        Some(b) if b.is_ascii_digit() => format!("n_{trimmed}"),
        Some(_) => trimmed.to_owned(),
    }
}

fn pascal_ident(ident: &str) -> String {
    ident
        .split('_')
        .filter_map(|p| {
            p.chars()
                .next()
                .map(|c| format!("{}{}", c.to_ascii_uppercase(), &p[1..]))
        })
        .collect()
}

fn unique_name(base: &str, seen: &mut HashSet<String>) -> String {
    std::iter::once(base.to_owned())
        .chain((2..).map(|n| format!("{base}_{n}")))
        .find(|cand| seen.insert(cand.clone()))
        .unwrap_or_else(|| unreachable!())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_IR: &str = r#"{
        "program": "kernel::loop_branch_moe",
        "params": [
            {"name": "unused_tbl", "mapping": {"memory": "Hbm", "chip": 1, "cluster": 2, "pe": 1, "slice_factor": 1, "tile_rows": 256, "depth": 1, "sram_pages": 0}},
            {"name": "indices", "mapping": {"memory": "Hbm", "chip": 1, "cluster": 2, "pe": 1, "slice_factor": 1, "tile_rows": 64, "depth": 1, "sram_pages": 0}}
        ],
        "ops": [
            {"op": "kernel::loop_branch_moe.gather_0", "context": "Tdma", "transfer": "Hbm", "quantization": "Bf16", "mapping": {"memory": "Dm", "chip": 1, "cluster": 2, "pe": 1, "slice_factor": 1, "tile_rows": 64, "depth": 1, "sram_pages": 1}, "args": ["v4", "indices"], "order": 0},
            {"op": "kernel::loop_branch_moe.tu_1", "context": "Main", "transfer": "Switch", "quantization": "Fp8", "mapping": {"memory": "Dm", "chip": 1, "cluster": 2, "pe": 4, "slice_factor": 64, "tile_rows": 64, "depth": 2, "sram_pages": 2}, "args": ["kernel::loop_branch_moe.gather_0"], "order": 1}
        ]
    }"#;

    /// Scheduler ScheduleIr JSON lowers cleanly into plain ANF Rust with five-level Mappings.
    #[test]
    fn schedule_ir_json_lowers_to_plain_anf_rust() {
        let rust = ScheduleSpec::from_json(SAMPLE_IR)
            .unwrap()
            .emit_rust()
            .unwrap();
        for needle in [
            "pub fn loop_branch_moe(",
            "_unused_tbl: Tensor",
            "v4: Tensor",
            "impl Mapping for Gather0Map",
            "impl Mapping for Tu1Map",
            "is_legal_convert::<Gather0Map, Tu1Map>(Transfer::Switch)",
            "model.tu_1.forward(device, Method::<{ Context::Main }, { Transfer::Switch }, { Quant::Fp8 }>, state, cv_tu_1)",
        ] {
            assert!(rust.contains(needle), "missing `{needle}` in:\n{rust}");
        }
    }
}
