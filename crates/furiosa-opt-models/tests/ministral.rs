//! Ministral 3 14B's published BF16 config selects its implementation, without a device.

mod common;

use common::{Published, size};
use furiosa_opt_models::{CausalLM, Dtype, decoder, host};
use serde_json::json;

const MINISTRAL: Published = Published::new(
    "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "e4cc03482199411cf0051723b3303e2c6a93c8b6",
);
const ARCHITECTURE: &str = "Mistral3ForConditionalGeneration";

/// The nested language config alone selects the implementation.
#[test]
fn the_config_selects_the_language_model() {
    let selected =
        CausalLM::<host::Storage>::new(&MINISTRAL.checkpoint(), decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        (ARCHITECTURE, "14B", 1)
    );
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::Bf16, Dtype::Bf16));
    assert_eq!(spec.limits.window, 16384);
}

/// A config of another width, or whose queries scale within the compiled context, is refused.
#[test]
fn refuses_what_the_kernel_does_not_compile() {
    for (path, value) in [
        ("/text_config/hidden_size", json!(4096)),
        ("/text_config/intermediate_size", json!(14336)),
        (
            "/text_config/rope_parameters/original_max_position_embeddings",
            json!(8192),
        ),
    ] {
        let mut checkpoint = MINISTRAL.checkpoint();
        let config = checkpoint.configs.get_mut("config.json").unwrap();
        *config.pointer_mut(path).unwrap() = value;
        assert!(size(ARCHITECTURE, &checkpoint).is_err(), "{path}");
    }
}
