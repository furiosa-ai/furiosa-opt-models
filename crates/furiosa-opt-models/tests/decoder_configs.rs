//! Published configs of decoders beyond Llama and Qwen3 select their implementations, without a
//! device, and one that differs from what a kernel compiles is refused by its field.

#[expect(dead_code, reason = "a config selects a model without its tensors")]
mod common;

use common::Published;
use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Error, decoder, host};
use serde_json::{Value, json};

const NEMO: Published = Published::new(
    "RedHatAI/Mistral-Nemo-Instruct-2407-FP8",
    "2545394475682e98b69596fde20b7fa7b43789e1",
);
const MINISTRAL: Published = Published::new(
    "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "e4cc03482199411cf0051723b3303e2c6a93c8b6",
);
const GEMMA: Published = Published::new(
    "nvidia/Gemma-4-31B-IT-NVFP4",
    "4135a98a9b728a548947683219633b25682223ac",
);
const MUSE: Published = Published::new(
    "RedHatAI/Muse-Glimmer-30B-FP8-block",
    "982206fc1cded1d2347d400c26149f51e9ab098e",
);

fn select(checkpoint: &Checkpoint) -> Result<decoder::Spec, Error> {
    CausalLM::<host::Storage>::new(checkpoint, decoder::Options::new())
        .map(|model| model.spec().clone())
}

/// Every refusal of `published` once its config holds `value` at `path`.
fn refusal(published: &Published, path: &str, value: Value) -> String {
    let mut checkpoint = published.checkpoint();
    let config = checkpoint.configs.get_mut("config.json").unwrap();
    *config.pointer_mut(path).unwrap() = value;
    match select(&checkpoint) {
        Err(error @ (Error::Unsupported { .. } | Error::InvalidData { .. })) => error.to_string(),
        other => panic!("{path}: {other:?}"),
    }
}

#[track_caller]
fn refuses(published: &Published, cases: &[(&str, Value, &str)]) {
    for (path, value, expected) in cases {
        let reason = refusal(published, path, value.clone());
        assert!(reason.contains(expected), "{path}: {reason}");
    }
}

/// Mistral-NeMo runs on two chips over an E4M3 cache.
#[test]
fn selects_mistral_nemo() {
    let spec = select(&NEMO.checkpoint()).unwrap();
    assert_eq!((spec.size, spec.chips), ("Mistral-Nemo-12B", 2));
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::F8E4M3)
    );
    refuses(
        &NEMO,
        &[
            (
                "/hidden_size",
                json!(4096),
                "hidden_size: found 4096, compiled 5120",
            ),
            (
                "/rope_theta",
                json!(10000.0),
                "rope_theta: found 10000.0, compiled 1000000.0",
            ),
            (
                "/quantization_config",
                json!(null),
                "quantization_config: unsupported, found none",
            ),
        ],
    );
}

/// The language config nested beside an image encoder's selects Ministral 3.
#[test]
fn selects_ministral() {
    let spec = select(&MINISTRAL.checkpoint()).unwrap();
    assert_eq!((spec.size, spec.chips, spec.window), ("14B", 1, 131072));
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::Bf16, Dtype::Bf16));
    refuses(
        &MINISTRAL,
        &[
            (
                "/text_config/hidden_size",
                json!(4096),
                "hidden_size: found 4096, compiled 5120",
            ),
            (
                "/text_config/rope_parameters/llama_4_scaling_beta",
                json!(null),
                "llama_4_scaling_beta: found false, compiled true",
            ),
        ],
    );
}

/// Gemma 4's two attention groups cache apart.
#[test]
fn selects_gemma4() {
    let spec = select(&GEMMA.checkpoint()).unwrap();
    assert_eq!((spec.size, spec.chips, spec.window), ("31B", 1, 262144));
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::U8, Dtype::Bf16));
    let layers: Vec<_> = spec
        .cache
        .iter()
        .map(|cache| cache.layers().len())
        .collect();
    assert_eq!(layers, [50, 10]);
    refuses(
        &GEMMA,
        &[
            (
                "/text_config/hidden_size",
                json!(3840),
                "hidden_size: found 3840, compiled 5376",
            ),
            (
                "/text_config/sliding_window",
                json!(512),
                "sliding_window: found 512, compiled 1024",
            ),
            (
                "/text_config/layer_types/5",
                json!("sliding_attention"),
                "layer_types: found ",
            ),
            (
                "/text_config/num_global_key_value_heads",
                json!(1),
                "num_global_key_value_heads: found 1, compiled 4",
            ),
            (
                "/text_config/rope_parameters/full_attention/rope_theta",
                json!(1e4),
                "rope_parameters: found ",
            ),
            (
                "/quantization_config/quant_algo",
                json!("W4A16_NVFP4"),
                "input_activations: found ",
            ),
        ],
    );
}

/// Muse Glimmer is selected under either of its class names.
#[test]
fn selects_muse_glimmer() {
    let mut checkpoint = MUSE.checkpoint();
    let spec = select(&checkpoint).unwrap();
    assert_eq!((spec.size, spec.chips, spec.window), ("30B", 1, 131072));
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::Bf16)
    );
    let layers: Vec<_> = spec
        .cache
        .iter()
        .map(|cache| cache.layers().len())
        .collect();
    assert_eq!(layers, [39, 13]);
    let config = checkpoint.configs.get_mut("config.json").unwrap();
    config["architectures"] = json!(["MuseGlimmerForCausalLM"]);
    assert_eq!(select(&checkpoint).unwrap().size, "30B");
    refuses(
        &MUSE,
        &[
            (
                "/text_config/sliding_window",
                json!(4096),
                "sliding_window: found 4096, compiled 2048",
            ),
            (
                "/text_config/layer_types/3",
                json!("sliding_attention"),
                "layer_types: found ",
            ),
            (
                "/text_config/layer_rope_theta/3",
                json!(5e5),
                "layer_rope_theta: found ",
            ),
            (
                "/text_config/rope_parameters/rope_theta",
                json!(1e6),
                "rope_parameters: found ",
            ),
            (
                "/text_config/rms_norm_eps",
                json!(1e-6),
                "rms_norm_eps: found 1e-6, compiled 1e-5",
            ),
            (
                "/text_config/tie_word_embeddings",
                json!(true),
                "tie_word_embeddings: found true",
            ),
        ],
    );
}
