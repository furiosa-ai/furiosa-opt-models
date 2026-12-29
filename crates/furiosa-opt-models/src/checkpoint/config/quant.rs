//! Checkpoint quantization declarations: E4M3 weights under static per-tensor scales or 128 x 128
//! block scales, or E2M1 weights and inputs with E4M3 scales per 16 inputs under static FP32 tensor
//! scales, and the modules a checkpoint leaves unquantized.

use super::{
    Absent, Constant, Disabled, Enabled, Exclusion, Exclusions, Literal, UNSUPPORTED, flattened,
    located,
};
use furiosa_opt_kernels::tensor::quantization::fp8::GROUP;
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, marker::ConstParamTy};

/// The quantization a checkpoint's `quantization_config` declares: how its projections scale, the
/// modules it leaves unquantized and whether its KV cache is quantized too.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Value")]
pub(crate) struct Quantization {
    pub(crate) scheme: Scheme,
    /// The modules left unquantized: by name, by a name prefix, or by a part of their name.
    pub(crate) excluded: Exclusions,
    /// Whether the checkpoint declares an E4M3 KV cache. An NVFP4 cache is at unit scale, since
    /// the NVFP4 parameter check refuses cache scales; a BF16 cache keeps its values unrounded.
    pub(crate) kv_cache: bool,
}

/// How a checkpoint quantizes its projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub(crate) enum Scheme {
    /// E4M3 weights and input activations, each under one static scale.
    Tensor,
    /// E4M3 weights with one scale per 128 x 128 block; the activations quantize at run time per
    /// group of 128 inputs.
    Block,
    /// E4M3 weights with one scale per output channel and dynamic per-token input scales.
    ChannelToken,
    /// E2M1 weights and inputs with an E4M3 scale per 16 inputs under a static FP32 tensor scale.
    Nvfp4,
    /// [`Scheme::Nvfp4`]'s weights and BF16 inputs.
    Nvfp4Bf16,
}

/// A checkpoint's `quantization_config`, by its quantization method.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "quant_method", rename_all = "lowercase")]
enum Hf {
    Fp8 {
        activation_scheme: Activations,
        #[serde(default)]
        weight_block_size: Option<[Constant<GROUP>; 2]>,
        ignored_layers: Option<Vec<String>>,
        modules_to_not_convert: Option<Vec<String>>,
        kv_cache_scheme: Option<Tensor>,
        #[serde(default)]
        dequantize: Disabled,
        scale_fmt: Option<Literal<"float">>,
    },
    /// Read through a JSON map, so that its algorithm is a string as the document writes it.
    #[serde(deserialize_with = "flattened")]
    Modelopt(Modelopt),
    #[serde(rename = "compressed-tensors")]
    CompressedTensors {
        format: FloatFormat,
        quantization_status: Literal<"compressed">,
        config_groups: BTreeMap<String, Value>,
        ignore: Option<Vec<String>>,
        #[serde(default)]
        kv_cache_scheme: Absent,
        #[serde(default)]
        sparsity_config: Absent,
        transform_config: Option<BTreeMap<String, Value>>,
    },
}

/// The two FP8 storage formats: block-scaled codes or already channel-scaled codes.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "String")]
enum FloatFormat {
    Block,
    Channel,
}

impl TryFrom<String> for FloatFormat {
    type Error = String;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "float-quantized" => Ok(Self::Block),
            "naive-quantized" => Ok(Self::Channel),
            _ => Err(super::refuse(
                format_args!("{value:?}"),
                "\"float-quantized\" or \"naive-quantized\"",
            )),
        }
    }
}

#[derive(Deserialize)]
struct Groups<T> {
    config_groups: BTreeMap<String, T>,
}

/// Native E4M3 output-channel weights and symmetric, dynamic per-token input activations.
#[derive(Deserialize)]
struct ChannelGroup {
    weights: ChannelWeights,
    input_activations: TokenActivations,
    #[serde(default)]
    output_activations: Absent,
    targets: Vec<String>,
}

#[derive(Deserialize)]
struct ChannelWeights {
    num_bits: Constant<8>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    symmetric: Enabled,
    dynamic: Disabled,
    strategy: Literal<"channel">,
    #[serde(default)]
    group_size: Absent,
    #[serde(default)]
    block_structure: Absent,
    #[serde(default)]
    actorder: Absent,
    #[serde(default)]
    scale_dtype: Absent,
    #[serde(default)]
    zp_dtype: Absent,
}

#[derive(Deserialize)]
struct TokenActivations {
    num_bits: Constant<8>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    symmetric: Enabled,
    dynamic: Enabled,
    strategy: Literal<"token">,
    #[serde(default)]
    group_size: Absent,
    #[serde(default)]
    block_structure: Absent,
    #[serde(default)]
    actorder: Absent,
    #[serde(default)]
    scale_dtype: Absent,
    #[serde(default)]
    zp_dtype: Absent,
}

impl ChannelGroup {
    fn linear(&self) -> bool {
        let ChannelWeights {
            num_bits: Constant,
            kind: Literal,
            symmetric: Enabled,
            dynamic: Disabled,
            strategy: Literal,
            group_size: Absent,
            block_structure: Absent,
            actorder: Absent,
            scale_dtype: Absent,
            zp_dtype: Absent,
        } = &self.weights;
        let TokenActivations {
            num_bits: Constant,
            kind: Literal,
            symmetric: Enabled,
            dynamic: Enabled,
            strategy: Literal,
            group_size: Absent,
            block_structure: Absent,
            actorder: Absent,
            scale_dtype: Absent,
            zp_dtype: Absent,
        } = &self.input_activations;
        let Absent = &self.output_activations;
        self.targets == ["Linear"]
    }
}

/// A ModelOpt `quantization_config`, by its quantization algorithm.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "quant_algo")]
enum Modelopt {
    #[serde(rename = "FP8")]
    Fp8 {
        config_groups: BTreeMap<String, Group<Tensor>>,
        ignore: Option<Vec<String>>,
        kv_cache_scheme: Option<Tensor>,
    },
    #[serde(rename = "NVFP4")]
    Nvfp4 {
        config_groups: BTreeMap<String, Group<Values>>,
        ignore: Option<Vec<String>>,
        kv_cache_scheme: Option<Cache>,
    },
    #[serde(rename = "W4A16_NVFP4")]
    Nvfp4Bf16 {
        config_groups: BTreeMap<String, Group<Values, Absent>>,
        ignore: Option<Vec<String>>,
        kv_cache_scheme: Option<Cache>,
    },
    /// An algorithm the projections do not implement.
    #[serde(other)]
    Other,
}

/// When an FP8 checkpoint scales its activations.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Activations {
    Static,
    Dynamic,
}

/// One quantized module group of a ModelOpt checkpoint, its weights of kind `V` and inputs of `I`.
#[derive(Clone, Debug, Deserialize)]
struct Group<V, I = V> {
    weights: V,
    input_activations: I,
    targets: Vec<String>,
}

/// One quantized tensor kind: static, symmetric, per-tensor 8-bit floats.
#[derive(Clone, Debug, Deserialize)]
struct Tensor {
    num_bits: Constant<8>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    dynamic: Disabled,
    strategy: Option<Literal<"tensor">>,
    symmetric: Option<bool>,
    #[serde(default)]
    group_size: Absent,
    #[serde(default)]
    block_structure: Absent,
    #[serde(default)]
    block_size: Absent,
}

impl Tensor {
    fn symmetric(&self) -> bool {
        let Self {
            num_bits: Constant,
            kind: Literal,
            dynamic: Disabled,
            strategy: None | Some(Literal),
            symmetric,
            group_size: Absent,
            block_structure: Absent,
            block_size: Absent,
        } = self;
        symmetric.is_none_or(|symmetric| symmetric)
    }
}

/// Symmetric four-bit floats in blocks of 16 under a calibrated, static tensor scale.
#[derive(Clone, Debug, Deserialize)]
struct Values {
    num_bits: Constant<4>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    dynamic: Disabled,
    group_size: Constant<16>,
    symmetric: Option<Enabled>,
    strategy: Option<Literal<"tensor_group">>,
}

/// Static eight-bit float cache values of an NVFP4 checkpoint.
#[derive(Clone, Debug, Deserialize)]
struct Cache {
    num_bits: Constant<8>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    dynamic: Disabled,
}

impl Group<Tensor> {
    /// Symmetric weights and activations on every linear module.
    fn linear(&self) -> bool {
        self.weights.symmetric() && self.input_activations.symmetric() && self.targets == ["Linear"]
    }
}

impl Group<Values> {
    /// Whether the group quantizes linear layers; deserialization already refined its values.
    fn linear(&self) -> bool {
        let refined = |values: &Values| {
            let Values {
                num_bits: Constant,
                kind: Literal,
                dynamic: Disabled,
                group_size: Constant,
                symmetric: None | Some(Enabled),
                strategy: None | Some(Literal),
            } = values;
        };
        refined(&self.weights);
        refined(&self.input_activations);
        self.targets == ["Linear"]
    }
}

impl Group<Values, Absent> {
    fn linear(&self) -> bool {
        let Absent = &self.input_activations;
        self.targets == ["Linear"]
    }
}

/// One quantized module group of a compressed-tensors checkpoint: symmetric 8-bit float weights
/// with one scale per 128 x 128 block, and activations scaled at run time per 128 inputs.
#[derive(Clone, Debug, Deserialize)]
struct BlockGroup {
    weights: BlockWeights,
    input_activations: GroupActivations,
    #[serde(default)]
    output_activations: Absent,
    targets: Vec<String>,
}
#[derive(Clone, Debug, Deserialize)]
struct BlockWeights {
    num_bits: Constant<8>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    symmetric: bool,
    dynamic: Disabled,
    strategy: Literal<"block">,
    block_structure: [Constant<GROUP>; 2],
    #[serde(default)]
    group_size: Absent,
    #[serde(default)]
    actorder: Absent,
    #[serde(default)]
    scale_dtype: Absent,
    #[serde(default)]
    zp_dtype: Absent,
}

#[derive(Clone, Debug, Deserialize)]
struct GroupActivations {
    num_bits: Constant<8>,
    #[serde(rename = "type")]
    kind: Literal<"float">,
    symmetric: bool,
    dynamic: bool,
    strategy: Literal<"group">,
    group_size: Constant<GROUP>,
    #[serde(default)]
    block_structure: Absent,
    #[serde(default)]
    actorder: Absent,
    #[serde(default)]
    scale_dtype: Absent,
    #[serde(default)]
    zp_dtype: Absent,
}

impl BlockGroup {
    /// Symmetric weights and activations, the activations scaled at run time, on every linear
    /// module.
    fn linear(&self) -> bool {
        let Self {
            weights:
                BlockWeights {
                    num_bits: Constant,
                    kind: Literal,
                    symmetric: weights,
                    dynamic: Disabled,
                    strategy: Literal,
                    block_structure: [Constant, Constant],
                    group_size: Absent,
                    actorder: Absent,
                    scale_dtype: Absent,
                    zp_dtype: Absent,
                },
            input_activations:
                GroupActivations {
                    num_bits: Constant,
                    kind: Literal,
                    symmetric: activations,
                    dynamic,
                    strategy: Literal,
                    group_size: Constant,
                    block_structure: Absent,
                    actorder: Absent,
                    scale_dtype: Absent,
                    zp_dtype: Absent,
                },
            output_activations: Absent,
            targets,
        } = self;
        *weights && *activations && *dynamic && targets == &["Linear"]
    }
}

impl TryFrom<Value> for Quantization {
    type Error = String;

    fn try_from(declared: Value) -> Result<Self, Self::Error> {
        let unsupported = |message: &str| format!("{UNSUPPORTED}{message}");
        let fp8 = || {
            unsupported(
                "expected static per-tensor E4M3 scales, or 128 x 128 block weight scales with \
                 activations scaled at run time per 128 inputs",
            )
        };
        // A declared cache, or none when its values are asymmetric.
        let symmetric = |cache: Option<Tensor>| {
            cache.map_or(Some(false), |cache| cache.symmetric().then_some(true))
        };
        let (scheme, excluded, kv_cache) = match located::<_, Hf>(declared)? {
            Hf::Fp8 {
                activation_scheme,
                weight_block_size,
                ignored_layers,
                modules_to_not_convert,
                kv_cache_scheme,
                dequantize: Disabled,
                scale_fmt: None | Some(Literal),
            } => {
                let scheme = match (activation_scheme, weight_block_size) {
                    (Activations::Static, None) => Scheme::Tensor,
                    (Activations::Dynamic, Some([Constant, Constant])) => Scheme::Block,
                    _ => return Err(fp8()),
                };
                let ignored = ignored_layers.into_iter().chain(modules_to_not_convert);
                (
                    scheme,
                    ignored.flatten().collect(),
                    symmetric(kv_cache_scheme),
                )
            }
            Hf::Modelopt(Modelopt::Fp8 {
                config_groups,
                ignore,
                kv_cache_scheme,
            }) => {
                if config_groups.is_empty() || !config_groups.values().all(Group::<Tensor>::linear)
                {
                    return Err(fp8());
                }
                (
                    Scheme::Tensor,
                    ignore.unwrap_or_default(),
                    symmetric(kv_cache_scheme),
                )
            }
            Hf::Modelopt(Modelopt::Nvfp4 {
                config_groups,
                ignore,
                kv_cache_scheme,
            }) => {
                if config_groups.is_empty() || !config_groups.values().all(Group::<Values>::linear)
                {
                    return Err(unsupported("expected NVFP4 linear weights and inputs"));
                }
                let cache = kv_cache_scheme.map(
                    |Cache {
                         num_bits: Constant,
                         kind: Literal,
                         dynamic: Disabled,
                     }| (),
                );
                (
                    Scheme::Nvfp4,
                    ignore.unwrap_or_default(),
                    Some(cache.is_some()),
                )
            }
            Hf::Modelopt(Modelopt::Nvfp4Bf16 {
                config_groups,
                ignore,
                kv_cache_scheme,
            }) => {
                if config_groups.is_empty()
                    || !config_groups.values().all(Group::<Values, Absent>::linear)
                {
                    return Err(unsupported("expected NVFP4 linear weights"));
                }
                (
                    Scheme::Nvfp4Bf16,
                    ignore.unwrap_or_default(),
                    Some(kv_cache_scheme.is_some()),
                )
            }
            Hf::Modelopt(Modelopt::Other) => {
                return Err(unsupported(
                    "quant_algo: expected \"FP8\", \"NVFP4\" or \"W4A16_NVFP4\"",
                ));
            }
            Hf::CompressedTensors {
                format,
                quantization_status: Literal,
                config_groups,
                ignore,
                kv_cache_scheme: Absent,
                sparsity_config: Absent,
                transform_config,
            } => {
                if config_groups.is_empty()
                    || transform_config.is_some_and(|transforms| !transforms.is_empty())
                {
                    return Err(fp8());
                }
                let groups = serde_json::json!({ "config_groups": config_groups });
                let scheme = match format {
                    FloatFormat::Block => {
                        let groups: Groups<BlockGroup> = located(groups)?;
                        if !groups.config_groups.values().all(BlockGroup::linear) {
                            return Err(fp8());
                        }
                        Scheme::Block
                    }
                    FloatFormat::Channel => {
                        let groups: Groups<ChannelGroup> = located(groups)?;
                        if !groups.config_groups.values().all(ChannelGroup::linear) {
                            return Err(unsupported(
                                "expected channel-scaled E4M3 weights and dynamic per-token inputs on Linear modules",
                            ));
                        }
                        Scheme::ChannelToken
                    }
                };
                (scheme, ignore.unwrap_or_default(), Some(false))
            }
        };
        let excluded = excluded
            .into_iter()
            .map(|entry| {
                let (exclusion, refusal) = match scheme {
                    Scheme::Nvfp4 | Scheme::Nvfp4Bf16 => (
                        match entry.strip_suffix('*') {
                            Some(prefix) => Exclusion::Prefix(prefix.to_owned()),
                            None => Exclusion::Module(entry),
                        },
                        "NVFP4 exclusions must be module names or prefixes ending in `*`",
                    ),
                    Scheme::Tensor | Scheme::Block | Scheme::ChannelToken => (
                        match entry
                            .strip_prefix("re:.*")
                            .and_then(|part| part.strip_suffix(".*"))
                        {
                            Some(part) => Exclusion::Part(part.to_owned()),
                            None => Exclusion::Module(entry),
                        },
                        "FP8 exclusions must be module names or `re:.*part.*` patterns",
                    ),
                };
                exclusion.named().ok_or_else(|| unsupported(refusal))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            scheme,
            excluded: Exclusions(excluded),
            kv_cache: kv_cache.ok_or_else(fp8)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::parse;
    use super::*;
    use serde_json::{Value, json};
    use std::io;

    fn quantization(document: &Value) -> io::Result<Quantization> {
        parse(document)
    }

    /// Native channel-scaled FP8 keeps its token quantization declaration, refusing block or
    /// static input variants instead of changing the model's arithmetic.
    #[test]
    fn channel_weights_require_dynamic_token_inputs() {
        let declared = json!({
            "quant_method": "compressed-tensors", "format": "naive-quantized",
            "quantization_status": "compressed", "ignore": ["lm_head"],
            "config_groups": {"group_0": {
                "targets": ["Linear"], "output_activations": null,
                "weights": {"num_bits": 8, "type": "float", "strategy": "channel",
                    "dynamic": false, "symmetric": true},
                "input_activations": {"num_bits": 8, "type": "float", "strategy": "token",
                    "dynamic": true, "symmetric": true}
            }}
        });
        let parsed = quantization(&declared).unwrap();
        assert_eq!(parsed.scheme, Scheme::ChannelToken);
        assert!(!parsed.kv_cache);
        assert_eq!(
            parsed.excluded,
            Exclusions(vec![Exclusion::Module("lm_head".into())])
        );
        for (part, field, value, reason) in [
            (
                "weights",
                "strategy",
                json!("block"),
                "compiled \"channel\"",
            ),
            (
                "input_activations",
                "strategy",
                json!("group"),
                "compiled \"token\"",
            ),
            (
                "input_activations",
                "dynamic",
                json!(false),
                "compiled true",
            ),
            (
                "input_activations",
                "group_size",
                json!(128),
                "compiled none",
            ),
        ] {
            let mut invalid = declared.clone();
            invalid["config_groups"]["group_0"][part][field] = value;
            let error = quantization(&invalid).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::Unsupported);
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    /// The quantization objects of published FP8 checkpoints, by dialect.
    fn published() -> [(Value, Scheme); 5] {
        let blocks = |dynamic: bool| {
            json!({
                "weights": {
                    "num_bits": 8, "type": "float", "symmetric": true, "dynamic": false,
                    "strategy": "block", "block_structure": [128, 128], "group_size": null,
                    "actorder": null, "observer": "memoryless_minmax", "scale_dtype": null,
                    "zp_dtype": null
                },
                "input_activations": {
                    "num_bits": 8, "type": "float", "symmetric": true, "dynamic": dynamic,
                    "strategy": "group", "group_size": 128, "block_structure": null,
                    "actorder": null, "observer": null, "scale_dtype": null, "zp_dtype": null
                },
                "output_activations": null,
                "targets": ["Linear"]
            })
        };
        [
            (
                json!({"quant_method": "fp8", "activation_scheme": "static",
                       "ignored_layers": ["lm_head"]}),
                Scheme::Tensor,
            ),
            (
                json!({"quant_method": "modelopt", "quant_algo": "FP8", "ignore": ["lm_head"],
                       "config_groups": {"group_0": {
                           "weights": {"num_bits": 8, "type": "float", "dynamic": false},
                           "input_activations": {"num_bits": 8, "type": "float", "dynamic": false},
                           "targets": ["Linear"]}},
                       "kv_cache_scheme": {"num_bits": 8, "type": "float", "dynamic": false}}),
                Scheme::Tensor,
            ),
            // mistralai/Ministral-3-14B-Instruct-2512
            (
                json!({"quant_method": "fp8", "activation_scheme": "static", "dequantize": false,
                       "weight_block_size": null,
                       "modules_to_not_convert": ["model.vision_tower", "lm_head",
                                                  "model.vision_tower"]}),
                Scheme::Tensor,
            ),
            // furiosa-ai/EXAONE-4.0-32B-FP8
            (
                json!({"quant_method": "fp8", "activation_scheme": "dynamic",
                       "weight_block_size": [128, 128], "modules_to_not_convert": null}),
                Scheme::Block,
            ),
            // RedHatAI/Muse-Glimmer-30B-FP8-block
            (
                json!({"quant_method": "compressed-tensors", "format": "float-quantized",
                       "quantization_status": "compressed", "kv_cache_scheme": null,
                       "global_compression_ratio": null, "transform_config": {},
                       "ignore": ["re:.*vision.*", "lm_head", "re:.*embed_tokens.*"],
                       "config_groups": {"FP8_BLOCK": blocks(true)}}),
                Scheme::Block,
            ),
        ]
    }

    /// Each published dialect parses to its scale scheme, exclusions and cache quantization.
    #[test]
    fn parses_each_published_scheme() {
        let parsed: Vec<_> = published()
            .into_iter()
            .map(|(document, scheme)| (quantization(&document).unwrap(), scheme))
            .collect();
        for (config, scheme) in &parsed {
            assert_eq!(config.scheme, *scheme);
        }
        assert!(parsed[1].0.kv_cache && !parsed[0].0.kv_cache);
        let excludes = |at: usize, module| parsed[at].0.excluded.excludes(module);
        assert!(excludes(2, "model.vision_tower.layers.0.proj"));
        assert!(excludes(4, "model.vision_tower.layers.0.attn.q_proj"));
        assert!(excludes(4, "model.language_model.embed_tokens"));
        assert!(excludes(4, "lm_head"));
        assert!(!excludes(
            4,
            "model.language_model.layers.0.self_attn.q_proj"
        ));
    }

    /// A scheme the projections do not implement is unsupported, never mistaken for a malformed
    /// declaration.
    #[test]
    fn refuses_other_schemes() {
        let [static_, modelopt, _, dynamic, compressed] = published().map(|(document, _)| document);
        let change = |document: &Value, path: &[&str], value: Value| {
            let mut document = document.clone();
            let (last, path) = path.split_last().unwrap();
            path.iter()
                .fold(&mut document, |document, key| &mut document[*key])
                .as_object_mut()
                .unwrap()
                .insert((*last).to_owned(), value);
            document
        };
        let group = ["config_groups", "FP8_BLOCK"];
        let modelopt_group = ["config_groups", "group_0"];
        // Every FP8 dialect's expectation, which a scheme refusal names when no one field refuses.
        let scales = concat!(
            "expected static per-tensor E4M3 scales, or 128 x 128 block weight scales with ",
            "activations scaled at run time per 128 inputs",
        );
        let patterns = "FP8 exclusions must be module names or `re:.*part.*` patterns";
        let asymmetric =
            json!({"num_bits": 8, "type": "float", "dynamic": false, "symmetric": false});
        let cases = [
            (
                &static_,
                &["kv_cache_scheme"][..],
                asymmetric.clone(),
                scales,
            ),
            (
                &static_,
                &["ignored_layers"][..],
                json!(["re:.*.*"]),
                patterns,
            ),
            (
                &static_,
                &["ignored_layers"][..],
                json!(["re:.*vision.tower.*"]),
                patterns,
            ),
            (&modelopt, &["config_groups"][..], json!({}), scales),
            (
                &modelopt,
                &[modelopt_group[0], modelopt_group[1], "weights", "symmetric"][..],
                json!(false),
                scales,
            ),
            (
                &modelopt,
                &[
                    modelopt_group[0],
                    modelopt_group[1],
                    "input_activations",
                    "symmetric",
                ][..],
                json!(false),
                scales,
            ),
            (
                &modelopt,
                &[modelopt_group[0], modelopt_group[1], "targets"][..],
                json!(["Embedding"]),
                scales,
            ),
            (&modelopt, &["kv_cache_scheme"][..], asymmetric, scales),
            (&compressed, &["config_groups"][..], json!({}), scales),
            (
                &compressed,
                &[group[0], group[1], "input_activations", "symmetric"][..],
                json!(false),
                scales,
            ),
            (
                &static_,
                &["activation_scheme"][..],
                json!("dynamic"),
                scales,
            ),
            (
                &static_,
                &["weight_block_size"][..],
                json!([128, 128]),
                scales,
            ),
            (
                &static_,
                &["dequantize"][..],
                json!(true),
                "found true, compiled false",
            ),
            (
                &static_,
                &["ignored_layers"][..],
                json!(["re:.*"]),
                patterns,
            ),
            (
                &dynamic,
                &["weight_block_size"][..],
                json!([64, 64]),
                "found 64, compiled 128",
            ),
            (&dynamic, &["weight_block_size"][..], json!(null), scales),
            (
                &dynamic,
                &["scale_fmt"][..],
                json!("ue8m0"),
                "found \"ue8m0\", compiled \"float\"",
            ),
            (
                &modelopt,
                &["config_groups", "group_0", "weights", "strategy"][..],
                json!("channel"),
                "found \"channel\", compiled \"tensor\"",
            ),
            (
                &compressed,
                &[group[0], group[1], "weights", "strategy"][..],
                json!("channel"),
                "config_groups.FP8_BLOCK.weights.strategy: found \"channel\", compiled \"block\"",
            ),
            (
                &compressed,
                &[group[0], group[1], "weights", "dynamic"][..],
                json!(true),
                "config_groups.FP8_BLOCK.weights.dynamic: found true, compiled false",
            ),
            (
                &compressed,
                &[group[0], group[1], "weights", "symmetric"][..],
                json!(false),
                scales,
            ),
            (
                &compressed,
                &[group[0], group[1], "weights", "block_structure"][..],
                json!([128, 64]),
                "config_groups.FP8_BLOCK.weights.block_structure[1]: found 64, compiled 128",
            ),
            (
                &compressed,
                &[group[0], group[1], "weights", "scale_dtype"][..],
                json!("float8"),
                "config_groups.FP8_BLOCK.weights.scale_dtype: found a value, compiled none",
            ),
            (
                &compressed,
                &[group[0], group[1], "input_activations", "dynamic"][..],
                json!(false),
                scales,
            ),
            (
                &compressed,
                &[group[0], group[1], "input_activations", "group_size"][..],
                json!(64),
                "config_groups.FP8_BLOCK.input_activations.group_size: found 64, compiled 128",
            ),
            (
                &compressed,
                &[group[0], group[1], "input_activations", "strategy"][..],
                json!("token"),
                "config_groups.FP8_BLOCK.input_activations.strategy: found \"token\", compiled \"group\"",
            ),
            (
                &compressed,
                &[group[0], group[1], "targets"][..],
                json!(["Embedding"]),
                scales,
            ),
            (
                &compressed,
                &["transform_config"][..],
                json!({"hadamard": {}}),
                scales,
            ),
            (
                &compressed,
                &["kv_cache_scheme"][..],
                json!({"num_bits": 8}),
                "found a value, compiled none",
            ),
            (
                &compressed,
                &["ignore"][..],
                json!(["re:model\\..*"]),
                patterns,
            ),
            (
                &compressed,
                &["format"][..],
                json!("pack-quantized"),
                "found \"pack-quantized\", compiled \"float-quantized\" or \"naive-quantized\"",
            ),
        ];
        let found: Vec<_> = cases
            .iter()
            .map(|(document, path, value, _)| {
                let error = quantization(&change(document, path, value.clone())).unwrap_err();
                (*path, value.to_string(), error.kind(), error.to_string())
            })
            .collect();
        let expected: Vec<_> = (cases.iter())
            .map(|(_, path, value, reason)| {
                let reason = reason.to_string();
                (*path, value.to_string(), io::ErrorKind::Unsupported, reason)
            })
            .collect();
        assert_eq!(found, expected);
    }

    /// ModelOpt reads its algorithm as the string the document writes: another algorithm is
    /// unsupported, and one that is no string or is missing invalid.
    #[test]
    fn reads_the_modelopt_algorithm_as_written() {
        let [_, modelopt, ..] = published().map(|(document, _)| document);
        let refusal = |algorithm: Option<Value>| {
            let mut document = modelopt.clone();
            match algorithm {
                Some(algorithm) => document["quant_algo"] = algorithm,
                None => drop(document.as_object_mut().unwrap().remove("quant_algo")),
            }
            let error = quantization(&document).err()?;
            Some((error.kind(), error.to_string()))
        };
        assert_eq!(refusal(Some(json!("FP8"))), None);
        let number = "quant_algo: invalid type: number, expected variant identifier";
        for (algorithm, kind, reason) in [
            (
                Some(json!("W4A8_AWQ")),
                io::ErrorKind::Unsupported,
                r#"quant_algo: expected "FP8", "NVFP4" or "W4A16_NVFP4""#,
            ),
            (Some(json!(0)), io::ErrorKind::InvalidData, number),
            (Some(json!(1)), io::ErrorKind::InvalidData, number),
            (
                None,
                io::ErrorKind::InvalidData,
                "missing field `quant_algo`",
            ),
        ] {
            let refused = refusal(algorithm.clone());
            assert_eq!(refused, Some((kind, reason.into())), "{algorithm:?}");
        }
    }

    /// A published ModelOpt NVFP4 declaration.
    fn nvfp4() -> Value {
        let values = json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16});
        let mut weights = values.clone();
        weights["symmetric"] = json!(true);
        weights["strategy"] = json!("tensor_group");
        json!({
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "producer": {"name": "modelopt", "version": "0.37.0"},
            "config_groups": {
                "group_0": {"input_activations": values, "weights": weights, "targets": ["Linear"]}
            },
            "ignore": ["lm_head", "model.layers.0.self_attn*"],
            "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
        })
    }

    /// The NVFP4 declaration's linear groups, prefix exclusions and E4M3 cache parse; another
    /// quantization, other values, no group or a malformed exclusion are refused.
    #[test]
    fn parses_nvfp4_declarations() {
        let config = quantization(&nvfp4()).unwrap();
        assert_eq!(config.scheme, Scheme::Nvfp4);
        assert_eq!(
            config.excluded.0,
            [
                Exclusion::Module("lm_head".into()),
                Exclusion::Prefix("model.layers.0.self_attn".into()),
            ]
        );
        assert!(config.kv_cache);
        let exclusions = "NVFP4 exclusions must be module names or prefixes ending in `*`";
        let linear = "expected NVFP4 linear weights and inputs";
        for (path, value, reason) in [
            ("/quant_algo", json!("FP8"), "found a value, compiled none"),
            (
                "/quant_method",
                json!("compressed-tensors"),
                "found a value, compiled none",
            ),
            (
                "/config_groups/group_0/weights/num_bits",
                json!(8),
                "found 8, compiled 4",
            ),
            (
                "/config_groups/group_0/input_activations/group_size",
                json!(32),
                "found 32, compiled 16",
            ),
            (
                "/config_groups/group_0/input_activations/dynamic",
                json!(true),
                "found true, compiled false",
            ),
            ("/config_groups/group_0/targets", json!(["Conv2d"]), linear),
            ("/config_groups", json!({}), linear),
            (
                "/config_groups/group_0/weights/symmetric",
                json!(false),
                "found false, compiled true",
            ),
            (
                "/config_groups/group_0/weights/strategy",
                json!("channel"),
                r#"found "channel", compiled "tensor_group""#,
            ),
            ("/ignore", json!(["model.layers.*.self_attn"]), exclusions),
            ("/ignore", json!(["*"]), exclusions),
            ("/kv_cache_scheme/num_bits", json!(4), "found 4, compiled 8"),
        ] {
            let mut document = nvfp4();
            *document.pointer_mut(path).unwrap() = value;
            let error = quantization(&document).unwrap_err();
            let refusal = (error.kind(), error.to_string());
            assert_eq!(
                refusal,
                (io::ErrorKind::Unsupported, reason.into()),
                "{path}"
            );
        }
        let mut document = nvfp4();
        document.as_object_mut().unwrap().remove("kv_cache_scheme");
        assert!(!quantization(&document).unwrap().kv_cache);
    }
}
