//! Gemma 4 31B's published NVFP4 config selects its implementation, without a device.

mod common;

use common::{Published, size};
use furiosa_opt_models::{CausalLM, Dtype, decoder, host};
use serde_json::json;

const GEMMA: Published = Published::new(
    "nvidia/Gemma-4-31B-IT-NVFP4",
    "4135a98a9b728a548947683219633b25682223ac",
);
const ARCHITECTURE: &str = "Gemma4ForConditionalGeneration";

/// The nested language config selects the implementation, whose two attention groups cache apart.
#[test]
fn the_config_selects_the_language_model() {
    let selected =
        CausalLM::<host::Storage>::new(&GEMMA.checkpoint(), decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        (ARCHITECTURE, "31B", 1)
    );
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::U8, Dtype::Bf16));
    assert_eq!(spec.limits.window, 262144);
    let layers: Vec<usize> = (spec.limits.cache.iter())
        .map(|cache| cache.layers().len())
        .collect();
    assert_eq!(layers, [50, 10]);
}

/// A config of another width, window, layer order or rotation is refused.
#[test]
fn refuses_what_the_kernel_does_not_compile() {
    for (path, value) in [
        ("/text_config/hidden_size", json!(3840)),
        ("/text_config/sliding_window", json!(512)),
        ("/text_config/layer_types/5", json!("sliding_attention")),
        ("/text_config/num_global_key_value_heads", json!(1)),
        (
            "/text_config/rope_parameters/full_attention/rope_theta",
            json!(1e4),
        ),
        ("/quantization_config/quant_algo", json!("W4A16_NVFP4")),
    ] {
        let mut checkpoint = GEMMA.checkpoint();
        let config = checkpoint.configs.get_mut("config.json").unwrap();
        *config.pointer_mut(path).unwrap() = value;
        assert!(size(ARCHITECTURE, &checkpoint).is_err(), "{path}");
    }
}
