//! Muse Glimmer 30B's published block FP8 config selects its implementation, without a device.

mod common;

use common::{Published, size};
use furiosa_opt_models::{CausalLM, Dtype, decoder, host};
use serde_json::json;

const MUSE: Published = Published::new(
    "RedHatAI/Muse-Glimmer-30B-FP8-block",
    "982206fc1cded1d2347d400c26149f51e9ab098e",
);
const ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";

/// The nested language config selects the implementation, under either of its class names.
#[test]
fn the_config_selects_the_language_model() {
    let mut checkpoint = MUSE.checkpoint();
    let selected = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        (ARCHITECTURE, "30B", 1)
    );
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::Bf16)
    );
    assert_eq!(spec.limits.window, 131072);
    let layers: Vec<usize> = (spec.limits.cache.iter())
        .map(|cache| cache.layers().len())
        .collect();
    assert_eq!(layers, [39, 13]);

    let config = checkpoint.configs.get_mut("config.json").unwrap();
    config["architectures"] = json!(["MuseGlimmerForCausalLM"]);
    assert_eq!(size("MuseGlimmerForCausalLM", &checkpoint).unwrap(), "30B");
}

/// A config of another width, window, layer order or rotation is refused.
#[test]
fn refuses_what_the_kernel_does_not_compile() {
    for (path, value) in [
        ("/text_config/hidden_size", json!(5120)),
        ("/text_config/sliding_window", json!(4096)),
        ("/text_config/layer_types/3", json!("sliding_attention")),
        ("/text_config/layer_rope_theta/3", json!(5e5)),
        ("/text_config/rope_parameters/rope_theta", json!(1e6)),
        ("/text_config/rms_norm_eps", json!(1e-6)),
        ("/text_config/tie_word_embeddings", json!(true)),
    ] {
        let mut checkpoint = MUSE.checkpoint();
        let config = checkpoint.configs.get_mut("config.json").unwrap();
        *config.pointer_mut(path).unwrap() = value;
        assert!(size(ARCHITECTURE, &checkpoint).is_err(), "{path}");
    }
}
