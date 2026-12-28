//! Mistral-NeMo's published FP8 config selects its two-chip implementation, without a device.

mod common;

use common::{Published, size};
use furiosa_opt_models::{CausalLM, Dtype, decoder, host};
use serde_json::json;

const NEMO: Published = Published::new(
    "RedHatAI/Mistral-Nemo-Instruct-2407-FP8",
    "2545394475682e98b69596fde20b7fa7b43789e1",
);

/// The config alone selects the implementation, its chips and its cache.
#[test]
fn the_config_selects_two_chips_and_an_e4m3_cache() {
    let selected =
        CausalLM::<host::Storage>::new(&NEMO.checkpoint(), decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("MistralForCausalLM", "Mistral-Nemo-12B", 2)
    );
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::F8E4M3)
    );
}

/// A config of another width, rotation or quantization is refused.
#[test]
fn refuses_what_the_kernel_does_not_compile() {
    for (field, value) in [
        ("hidden_size", json!(4096)),
        ("rope_theta", json!(10000.0)),
        ("quantization_config", json!(null)),
    ] {
        let mut checkpoint = NEMO.checkpoint();
        checkpoint.configs.get_mut("config.json").unwrap()[field] = value;
        assert!(size("MistralForCausalLM", &checkpoint).is_err(), "{field}");
    }
}
