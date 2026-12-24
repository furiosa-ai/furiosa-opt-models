//! Checkpoint scope matchers for registered `furiosa-opt-kernels` architectures.

use std::io;

use crate::checkpoint::{Checkpoint, LoadError};
use crate::config::{
    Family,
    decoder::{self, Required},
    families,
};
use furiosa_opt_kernels::models::decoder::{catalog, form, llama, qwen3};
use furiosa_opt_kernels::tensor::quant::nvfp4::W4A16;

/// The scope a decoder's base model is read at in a checkpoint of a class with a head: Hugging
/// Face's `base_model_prefix`.
const PREFIX: &str = "model";

/// The class of a type that implements an architecture: its model type and its name there,
/// such as `qwen3` and `ForCausalLM`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Class {
    pub model_type: &'static str,
    pub name: &'static str,
}

#[derive(Clone, Copy)]
pub(super) struct Descriptor {
    pub(super) size: &'static str,
    pub(super) class: Class,
    pub(super) scope: fn(&Checkpoint) -> Result<&'static str, LoadError>,
}

pub(super) const fn attention_causal<G: catalog::Geometry + Family, P: Required>() -> Descriptor {
    Descriptor {
        size: G::SIZE,
        class: Class {
            model_type: G::MODEL_TYPE,
            name: "ForCausalLM",
        },
        scope: attention_root::<G, P>,
    }
}

pub(super) const fn attention_base<G: catalog::Geometry + Family, P: Required>() -> Descriptor {
    Descriptor {
        size: G::SIZE,
        class: Class {
            model_type: G::MODEL_TYPE,
            name: "Model",
        },
        scope: base_scope::<G, P>,
    }
}

pub(super) const fn attention_classifier<G: catalog::Geometry + Family, P: Required>() -> Descriptor
{
    Descriptor {
        size: G::SIZE,
        class: Class {
            model_type: G::MODEL_TYPE,
            name: "ForSequenceClassification",
        },
        scope: attention_root::<G, P>,
    }
}

pub(super) const fn qwen3_fp8() -> Descriptor {
    Descriptor {
        size: "8B",
        class: Class {
            model_type: <qwen3::Size<"8B"> as catalog::Geometry>::MODEL_TYPE,
            name: "ForCausalLM",
        },
        scope: qwen3_fp8_scope,
    }
}

pub(super) const fn exaone() -> Descriptor {
    Descriptor {
        size: "236B-A23B",
        class: Class {
            model_type: "exaone_moe",
            name: "ForCausalLM",
        },
        scope: |checkpoint| {
            crate::decoder::exaone_moe::config::Size::admits(checkpoint)?;
            Ok("")
        },
    }
}

pub(super) const fn llama_fp8() -> Descriptor {
    Descriptor {
        size: "8B",
        class: Class {
            model_type: "llama",
            name: "ForCausalLM",
        },
        scope: llama_fp8_scope,
    }
}

pub(super) const fn llama_nvfp4() -> Descriptor {
    Descriptor {
        size: "8B",
        class: Class {
            model_type: "llama",
            name: "ForCausalLM",
        },
        scope: llama_nvfp4_scope,
    }
}

pub(super) const fn gemma4_encoder() -> Descriptor {
    Descriptor {
        size: "12B",
        class: Class {
            model_type: "gemma4_unified",
            name: "Encoder",
        },
        scope: gemma4_encoder_scope,
    }
}

fn attention_root<G: catalog::Geometry + Family, P: Required>(
    source: &Checkpoint,
) -> Result<&'static str, LoadError> {
    check::<G>(source.config())?;
    decoder::admits::<P>(source).map(|()| "")
}

fn base_scope<G: catalog::Geometry + Family, P: Required>(
    source: &Checkpoint,
) -> Result<&'static str, LoadError> {
    check::<G>(source.config())?;
    decoder::admits::<P>(source)?;
    let names = source.names();
    let holds = |name: &str| names.iter().any(|stored| stored == name);
    match (
        holds("embed_tokens.weight"),
        holds("model.embed_tokens.weight"),
    ) {
        (true, true) => Err(LoadError::InvalidData {
            name: "embed_tokens.weight".into(),
            reason: format!("the checkpoint holds a base model at its root and under {PREFIX}"),
        }),
        (false, true) => Ok(PREFIX),
        _ => Ok(""),
    }
}

fn qwen3_fp8_scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
    check::<families::decoder::qwen3::fp8::Config>(source.config()).map(|()| "")
}

fn llama_fp8_scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
    check::<llama::fp8::Size>(source.config())?;
    decoder::admits::<form::TokenScaled>(source)?;
    Ok("")
}

fn llama_nvfp4_scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
    check::<llama::nvfp4::Size>(source.config())?;
    decoder::admits::<form::Nvfp4BlockScaled<W4A16>>(source)?;
    Ok("")
}

fn gemma4_encoder_scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
    if source.quantization().is_some() {
        return Err(LoadError::Unsupported {
            name: "quantization".into(),
            reason: "the media encoder's projections stay BF16".into(),
        });
    }
    families::vision_language::gemma4_unified::parse_config(source.config())
        .map(|()| PREFIX)
        .map_err(refusal)
}

fn check<G: Family>(config: &serde_json::Value) -> Result<(), LoadError> {
    G::parse(config).map(drop).map_err(refusal)
}

fn refusal(error: io::Error) -> LoadError {
    let (name, reason) = ("config.json".into(), error.to_string());
    match error.kind() {
        io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
        _ => LoadError::InvalidData { name, reason },
    }
}

#[cfg(test)]
mod tests {
    use super::{attention_base, gemma4_encoder, llama_nvfp4};
    use crate::checkpoint::{Checkpoint, Granularity, LoadError};
    use furiosa_opt_kernels::models::decoder::{form, qwen3};
    use serde_json::{Value, json};

    /// A base model is read at the root of a checkpoint of its own layout and under `model` of a
    /// causal one; a checkpoint holding both, or a config its size does not serve, is refused,
    /// the config by the kind of its refusal.
    #[test]
    fn scopes_a_base_model_at_its_layout() {
        let base_scope = attention_base::<qwen3::Size<"0.6B">, form::Affine>().scope;
        let published = || {
            json!({
                "architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
                "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
                "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072,
                "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3",
                "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
                "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000,
                "sliding_window": null, "tie_word_embeddings": true, "torch_dtype": "bfloat16",
                "transformers_version": "4.51.0", "use_cache": true, "use_sliding_window": false,
                "vocab_size": 151936
            })
        };
        let directory = tempfile::tempdir().unwrap();
        let scope = |config: Value, names: &[&str]| {
            let mut source = Checkpoint::new(directory.path(), Some(config)).unwrap();
            for name in names {
                let bytes = vec![0; 2];
                source
                    .insert(name, safetensors::Dtype::BF16, &[1], bytes)
                    .unwrap();
            }
            base_scope(&source)
        };
        let root = "embed_tokens.weight";
        let nested = "model.embed_tokens.weight";
        assert_eq!(scope(published(), &[root]).unwrap(), "");
        assert_eq!(scope(published(), &[nested]).unwrap(), "model");
        let both = "the checkpoint holds a base model at its root and under model";
        let mut windowed = published();
        windowed["use_sliding_window"] = json!(true);
        let mut wide = published();
        wide["hidden_size"] = json!(1000);
        for (refused, expected) in [
            (
                scope(published(), &[root, nested]),
                format!("invalid {root}: {both}"),
            ),
            (
                scope(windowed, &[]),
                "unsupported config.json: use_sliding_window: Qwen3 attends the whole history"
                    .into(),
            ),
            (
                scope(wide, &[]),
                "invalid config.json: hidden_size: 1000, the size 0.6B holds 1024".into(),
            ),
        ] {
            let refusal = match refused {
                Err(LoadError::InvalidData { name, reason }) => format!("invalid {name}: {reason}"),
                Err(LoadError::Unsupported { name, reason }) => {
                    format!("unsupported {name}: {reason}")
                }
                other => panic!("{other:?}"),
            };
            assert_eq!(refusal, expected);
        }
    }

    /// Adaptive and invariant NVFP4 Llama 3.1 8B lines both admit the pinned ModelOpt checkpoint.
    #[test]
    fn admits_the_pinned_modelopt_checkpoint() {
        let config: Value = serde_json::from_str(
            r#"{
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 128256, "hidden_act": "silu", "rms_norm_eps": 1e-5,
            "max_position_embeddings": 131072, "rope_theta": 500000.0,
            "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
            "rope_scaling": {
                "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
            },
            "quantization_config": {
                "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "ignore": ["lm_head"],
                "config_groups": {"group_0": {
                    "targets": ["Linear"],
                    "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": null
                }},
                "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
            }
        }"#,
        )
        .unwrap();
        let source = Checkpoint::new(tempfile::tempdir().unwrap().path(), Some(config)).unwrap();
        assert_eq!((llama_nvfp4().scope)(&source).unwrap(), "");
    }

    /// The encoder reads a checkpoint of its widths under `model`, and refuses one of other widths
    /// and a load that quantizes it.
    #[test]
    fn reads_a_config_of_its_widths() {
        let empty = tempfile::tempdir().unwrap();
        let config = |hidden: usize| {
            let config = json!({
                "model_type": "gemma4_unified",
                "text_config": {"hidden_size": hidden},
                "vision_config": {
                    "mm_embed_dim": 3840, "mm_posemb_size": 1120, "patch_size": 16,
                    "pooling_kernel_size": 3, "rms_norm_eps": 1e-6,
                },
                "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
            });
            Checkpoint::new(empty.path(), Some(config)).unwrap()
        };
        let scope = gemma4_encoder().scope;
        assert_eq!(scope(&config(3840)).unwrap(), "model");
        let other = scope(&config(2560));
        assert!(
            matches!(&other, Err(LoadError::Unsupported { name, .. }) if name == "config.json"),
            "{other:?}"
        );
        let quantized = scope(&config(3840).quantized(Granularity::Tensor).unwrap());
        assert!(
            matches!(&quantized, Err(LoadError::Unsupported { name, .. }) if name == "quantization"),
            "{quantized:?}"
        );
    }
}
