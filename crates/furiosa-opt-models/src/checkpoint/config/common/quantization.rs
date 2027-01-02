//! The quantization a checkpoint's `quantization_config` declares for its projections.
//!
//! Only the schemes a served model stores are read; every other one is unsupported.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::{Refusal, fixed, parse};
use crate::tensor::Dtype;
use furiosa_opt_kernels::tensor::quantization::{Activations, Quantization, ScalePoint};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// A checkpoint's declaration: how its projections are quantized, the modules it leaves unquantized
/// as it names them, and whether it calibrates an E4M3 cache.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QuantConfig {
    pub(crate) quantization: Quantization,
    pub(crate) excluded: Vec<String>,
    pub(crate) kv_cache: bool,
}

/// The inputs and outputs of a block that shares one FP8 scale.
const BLOCK: usize = 128;

/// The keys of every dialect; each reads its own.
#[derive(Deserialize)]
struct Declared {
    quant_method: String,
    quant_algo: Option<String>,
    format: Option<String>,
    quantization_status: Option<String>,
    activation_scheme: Option<String>,
    weight_block_size: Option<[usize; 2]>,
    scale_fmt: Option<String>,
    expert_dtype: Option<String>,
    #[serde(default)]
    dequantize: bool,
    config_groups: Option<BTreeMap<String, Group>>,
    ignore: Option<Vec<String>>,
    ignored_layers: Option<Vec<String>>,
    modules_to_not_convert: Option<Vec<String>>,
    kv_cache_scheme: Option<Values>,
    sparsity_config: Option<Value>,
    transform_config: Option<Map<String, Value>>,
}

/// The modules of one quantized group and the form of their tensors.
#[derive(Deserialize)]
struct Group {
    targets: Vec<String>,
    weights: Option<Values>,
    input_activations: Option<Values>,
    output_activations: Option<Values>,
}

/// The form of one quantized tensor. ModelOpt leaves the strategy and symmetry it implies out.
#[derive(Clone, Debug, PartialEq, Deserialize)]
struct Values {
    num_bits: usize,
    #[serde(rename = "type")]
    kind: String,
    dynamic: bool,
    symmetric: Option<bool>,
    strategy: Option<String>,
    group_size: Option<usize>,
    block_structure: Option<[usize; 2]>,
    actorder: Option<Value>,
    scale_dtype: Option<Value>,
    zp_dtype: Option<Value>,
}

impl Values {
    /// Symmetric floats of `num_bits` scaled by `strategy`.
    fn floats(num_bits: usize, dynamic: bool, strategy: &str) -> Self {
        Self {
            num_bits,
            kind: "float".into(),
            dynamic,
            symmetric: Some(true),
            strategy: Some(strategy.into()),
            group_size: None,
            block_structure: None,
            actorder: None,
            scale_dtype: None,
            zp_dtype: None,
        }
    }

    /// These values with the symmetry and strategy `compiled` holds where they name none.
    fn implied(mut self, compiled: &Self) -> Self {
        self.symmetric = self.symmetric.or(compiled.symmetric);
        self.strategy = self.strategy.or(compiled.strategy.clone());
        self
    }
}

impl QuantConfig {
    pub(crate) fn parse(document: &Value) -> Result<Self, Refusal> {
        let mut declared: Declared = parse(document)?;
        match declared.quant_method.as_str() {
            "fp8" => declared.fp8(),
            "compressed-tensors" => declared.compressed_tensors(),
            "modelopt" => declared.modelopt(),
            other => Err(Refusal::Unsupported(format!(
                "quant_method: found {other:?}, expected fp8, compressed-tensors or modelopt"
            ))),
        }
    }

    /// The dtype in which `source` stores the parameters of its projections: that of the quantization
    /// its config declares, else BF16.
    pub(crate) fn precision(source: &Checkpoint) -> Result<Dtype, Error> {
        let declared = source
            .declaration()?
            .map(Self::parse)
            .transpose()
            .map_err(|refusal| refusal.at("config.json:quantization_config"))?;
        Ok(match declared.map(|declared| declared.quantization) {
            None => Dtype::Bf16,
            Some(Quantization::Nvfp4 { .. }) => Dtype::U8,
            Some(Quantization::Mxfp4 { .. }) => Dtype::I8,
            Some(
                Quantization::Fp8Tensor
                | Quantization::Fp8Channel
                | Quantization::Fp8Block { .. }
                | Quantization::Mxfp8 { .. },
            ) => Dtype::F8E4M3,
        })
    }
}

impl Declared {
    fn fp8(&mut self) -> Result<QuantConfig, Refusal> {
        let (quantization, block) = match (
            self.activation_scheme.as_deref(),
            self.scale_fmt.as_deref(),
            self.expert_dtype.as_deref(),
        ) {
            (Some("dynamic"), Some("ue8m0"), None | Some("fp4")) => {
                (Quantization::MXFP8, Some([32, 32]))
            }
            (Some("dynamic"), None, None) => (Quantization::FP8_BLOCK, Some([BLOCK; 2])),
            (Some("static"), None, None) => (Quantization::Fp8Tensor, None),
            other => {
                return Err(Refusal::Unsupported(format!(
                    "fp8 scheme: found {other:?}, expected dynamic (128x128 or 32x32 ue8m0) or static"
                )));
            }
        };
        fixed("weight_block_size", self.weight_block_size, block)?;
        fixed("dequantize", self.dequantize, false)?;
        fixed("kv_cache_scheme", self.kv_cache_scheme.take(), None)?;
        let excluded = [
            self.ignored_layers.take(),
            self.modules_to_not_convert.take(),
        ];
        Ok(QuantConfig {
            quantization,
            excluded: excluded.into_iter().flatten().flatten().collect(),
            kv_cache: false,
        })
    }

    fn compressed_tensors(&mut self) -> Result<QuantConfig, Refusal> {
        fixed(
            "quantization_status",
            self.quantization_status.as_deref(),
            Some("compressed"),
        )?;
        fixed("kv_cache_scheme", self.kv_cache_scheme.take(), None)?;
        fixed("sparsity_config", self.sparsity_config.take(), None)?;
        fixed(
            "transform_config",
            self.transform_config.take().unwrap_or_default(),
            Map::new(),
        )?;
        let (quantization, weights, inputs) = match self.format.as_deref() {
            Some("float-quantized") => (
                Quantization::FP8_BLOCK,
                Values {
                    block_structure: Some([BLOCK; 2]),
                    ..Values::floats(8, false, "block")
                },
                Values {
                    group_size: Some(BLOCK),
                    ..Values::floats(8, true, "group")
                },
            ),
            Some("naive-quantized") => (
                Quantization::Fp8Channel,
                Values::floats(8, false, "channel"),
                Values::floats(8, true, "token"),
            ),
            other => {
                return Err(Refusal::Unsupported(format!(
                    "format: found {other:?}, expected float-quantized or naive-quantized"
                )));
            }
        };
        self.groups(weights, Some(inputs))?;
        Ok(QuantConfig {
            quantization,
            excluded: self.ignore.take().unwrap_or_default(),
            kv_cache: false,
        })
    }

    fn modelopt(&mut self) -> Result<QuantConfig, Refusal> {
        let values = Values {
            group_size: Some(16),
            ..Values::floats(4, false, "tensor_group")
        };
        let (activations, inputs) = match self.quant_algo.as_deref() {
            Some("W4A16_NVFP4") => (Activations::Bf16, None),
            Some("NVFP4") => (Activations::Fp4, Some(values.clone())),
            other => {
                return Err(Refusal::Unsupported(format!(
                    "quant_algo: found {other:?}, expected W4A16_NVFP4 or NVFP4"
                )));
            }
        };
        self.groups(values, inputs)?;
        let cache = Values::floats(8, false, "tensor");
        let declared = self.kv_cache_scheme.take();
        if let Some(found) = &declared {
            fixed("kv_cache_scheme", found.clone().implied(&cache), cache)?;
        }
        Ok(QuantConfig {
            quantization: Quantization::nvfp4(activations, ScalePoint::Late),
            excluded: self.ignore.take().unwrap_or_default(),
            kv_cache: declared.is_some(),
        })
    }

    /// Refuses groups other than ones that store every linear layer's `weights` and `inputs` so.
    fn groups(&mut self, weights: Values, inputs: Option<Values>) -> Result<(), Refusal> {
        let groups = self.config_groups.take().unwrap_or_default();
        if groups.is_empty() {
            return Err(Refusal::Invalid("config_groups: names no group".into()));
        }
        for (name, group) in groups {
            let field = |field: &str| format!("config_groups.{name}.{field}");
            fixed(&field("targets"), group.targets, vec!["Linear".to_owned()])?;
            for (part, found, compiled) in [
                ("weights", group.weights, Some(&weights)),
                (
                    "input_activations",
                    group.input_activations,
                    inputs.as_ref(),
                ),
                ("output_activations", group.output_activations, None),
            ] {
                let found = match compiled {
                    Some(compiled) => found.map(|found| found.implied(compiled)),
                    None => found,
                };
                fixed(&field(part), found.as_ref(), compiled)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The declarations of published checkpoints, by dialect.
    fn published() -> [(Value, QuantConfig); 4] {
        let group = |weights: Value, inputs: Value| {
            json!({"group_0": {
                "targets": ["Linear"], "output_activations": null,
                "weights": weights, "input_activations": inputs,
            }})
        };
        let read = |quantization, excluded: &[&str], kv_cache| QuantConfig {
            quantization,
            excluded: excluded.iter().map(|&name| name.to_owned()).collect(),
            kv_cache,
        };
        [
            (
                json!({
                    "quant_method": "fp8", "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128], "modules_to_not_convert": null,
                }),
                read(Quantization::FP8_BLOCK, &[], false),
            ),
            (
                json!({
                    "quant_method": "compressed-tensors", "format": "float-quantized",
                    "quantization_status": "compressed", "kv_cache_scheme": null,
                    "global_compression_ratio": null, "transform_config": {}, "ignore": ["lm_head"],
                    "config_groups": group(
                        json!({
                            "num_bits": 8, "type": "float", "symmetric": true, "dynamic": false,
                            "strategy": "block", "block_structure": [128, 128], "group_size": null,
                            "observer": "memoryless_minmax",
                        }),
                        json!({
                            "num_bits": 8, "type": "float", "symmetric": true, "dynamic": true,
                            "strategy": "group", "group_size": 128, "observer": null,
                        }),
                    ),
                }),
                read(Quantization::FP8_BLOCK, &["lm_head"], false),
            ),
            (
                json!({
                    "quant_method": "compressed-tensors", "format": "naive-quantized",
                    "quantization_status": "compressed", "ignore": ["lm_head"],
                    "config_groups": group(
                        json!({
                            "num_bits": 8, "type": "float", "strategy": "channel",
                            "dynamic": false, "symmetric": true,
                        }),
                        json!({
                            "num_bits": 8, "type": "float", "strategy": "token",
                            "dynamic": true, "symmetric": true,
                        }),
                    ),
                }),
                read(Quantization::Fp8Channel, &["lm_head"], false),
            ),
            (
                json!({
                    "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "ignore": ["lm_head"],
                    "config_groups": group(
                        json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}),
                        Value::Null,
                    ),
                    "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"},
                }),
                read(
                    Quantization::nvfp4(Activations::Bf16, ScalePoint::Late),
                    &["lm_head"],
                    true,
                ),
            ),
        ]
    }

    /// Each published dialect reads as its scheme, exclusions and cache.
    #[test]
    fn reads_each_published_scheme() {
        for (document, expected) in published() {
            assert_eq!(QuantConfig::parse(&document), Ok(expected), "{document}");
        }
    }

    /// A scheme the projections do not store is unsupported by the field that differs, never taken
    /// for another scheme; a malformed declaration is invalid.
    #[test]
    fn refuses_other_schemes() {
        let [fp8, block, channel, nvfp4] = published().map(|(document, _)| document);
        let weights = "/config_groups/group_0/weights";
        let inputs = "/config_groups/group_0/input_activations";
        for (document, path, value, field) in [
            (
                &fp8,
                "/activation_scheme",
                json!("none"),
                "activation_scheme",
            ),
            (
                &fp8,
                "/weight_block_size",
                json!([64, 128]),
                "weight_block_size",
            ),
            (&fp8, "/quant_method", json!("gptq"), "quant_method"),
            (&block, "/format", json!("pack-quantized"), "format"),
            (
                &block,
                "/quantization_status",
                json!("frozen"),
                "quantization_status",
            ),
            (
                &block,
                &format!("{weights}/symmetric"),
                json!(false),
                "config_groups.group_0.weights",
            ),
            (
                &block,
                &format!("{inputs}/dynamic"),
                json!(false),
                "config_groups.group_0.input_activations",
            ),
            (
                &channel,
                &format!("{weights}/strategy"),
                json!("block"),
                "config_groups.group_0.weights",
            ),
            (
                &channel,
                &format!("{inputs}/strategy"),
                json!("group"),
                "config_groups.group_0.input_activations",
            ),
            (
                &channel,
                "/config_groups/group_0/targets",
                json!(["Conv2d"]),
                "config_groups.group_0.targets",
            ),
            (&nvfp4, "/quant_algo", json!("INT4_AWQ"), "quant_algo"),
            (
                &nvfp4,
                &format!("{weights}/group_size"),
                json!(32),
                "config_groups.group_0.weights",
            ),
            (
                &nvfp4,
                "/kv_cache_scheme/num_bits",
                json!(4),
                "kv_cache_scheme",
            ),
        ] {
            let mut document = document.clone();
            *document.pointer_mut(path).unwrap() = value;
            match QuantConfig::parse(&document) {
                Err(Refusal::Unsupported(reason)) => {
                    assert!(reason.starts_with(field), "{path}: {reason}")
                }
                other => panic!("{path}: {other:?}"),
            }
        }
        for (path, value) in [("/config_groups", json!({})), ("/quant_algo", json!(4))] {
            let mut document = nvfp4.clone();
            *document.pointer_mut(path).unwrap() = value;
            let refusal = QuantConfig::parse(&document);
            assert!(matches!(refusal, Err(Refusal::Invalid(_))), "{refusal:?}");
        }
    }

    /// Quantization names round-trip through Display and FromStr; unknown names are invalid.
    #[test]
    fn parses_quantization_names() {
        for quantization in [Quantization::Fp8Tensor, Quantization::Fp8Channel] {
            let parsed: Quantization = quantization.to_string().parse().unwrap();
            assert_eq!(parsed, quantization);
        }
        assert!(matches!(
            "int4".parse::<Quantization>(),
            Err(furiosa_opt_kernels::Error::Invalid(reason)) if reason.contains("int4")
        ));
    }
}
