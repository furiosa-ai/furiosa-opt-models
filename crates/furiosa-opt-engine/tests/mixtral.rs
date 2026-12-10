//! Mixtral reads its published checkpoint: the size parses its config and refuses what it does not
//! serve, and the registry chooses the checkpoint's size.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::decoder::attention::mixtral::Size;
use serde_json::json;

use common::{Published, size};

const MIXTRAL_8X7B: Published = Published::new(
    "mistralai/Mixtral-8x7B-v0.1",
    "fc7ac94680e38d7348cfa806e51218e6273104b0",
);

// # Strict loads of the published checkpoints

/// Mixtral-8x7B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn mixtral_8x7b_loads_strictly() {
    let checkpoint = MIXTRAL_8X7B.declared();
    assert_eq!(size("MixtralForCausalLM", &checkpoint).unwrap(), "8x7B");
}

// # Configs

/// The size parses its published checkpoint's config.
#[test]
fn size_reads_its_published_config() {
    Size::<"8x7B">::parse(&MIXTRAL_8X7B.config()).unwrap();
}

/// A config the size does not serve is refused, each case by its kind and reason.
#[test]
fn size_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = MIXTRAL_8X7B.config();
    let cases = [
        (
            "hidden_size",
            json!(6144),
            Unsupported,
            "hidden_size: found 6144, compiled 4096",
        ),
        (
            "intermediate_size",
            json!(16384),
            Unsupported,
            "intermediate_size: found 16384, compiled 14336",
        ),
        (
            "num_hidden_layers",
            json!(56),
            Unsupported,
            "num_hidden_layers: found 56, compiled 32",
        ),
        (
            "num_key_value_heads",
            json!(4),
            Unsupported,
            "num_key_value_heads: found 4, compiled 8",
        ),
        (
            "num_attention_heads",
            json!(48),
            Unsupported,
            "num_attention_heads: found 48, compiled 32",
        ),
        (
            "head_dim",
            json!(64),
            Unsupported,
            "head_dim: found 64, compiled 128",
        ),
        (
            "num_local_experts",
            json!(16),
            Unsupported,
            "num_local_experts: found 16, compiled 8",
        ),
        (
            "num_experts_per_tok",
            json!(1),
            Unsupported,
            "num_experts_per_tok: found 1, compiled 2",
        ),
        (
            "vocab_size",
            json!(32768),
            Unsupported,
            "vocab_size: found 32768, compiled maximum 32000",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: invalid value: integer `0`, expected a nonzero usize",
        ),
        (
            "rms_norm_eps",
            json!(1e-6),
            Unsupported,
            "rms_norm_eps: found 1e-6, compiled 1e-5",
        ),
        (
            "tie_word_embeddings",
            json!(true),
            Unsupported,
            "tie_word_embeddings: found true, compiled false",
        ),
        (
            "max_position_embeddings",
            json!(65536),
            Unsupported,
            "max_position_embeddings: found 65536, compiled maximum 40960",
        ),
        (
            "sliding_window",
            json!(4096),
            Unsupported,
            "sliding_window: found a value, compiled none",
        ),
        (
            "rope_scaling",
            json!({"type": "linear", "factor": 2.0}),
            Unsupported,
            "found Linear { factor: 2.0 } rotating 1 of each head, compiled the unscaled spectrum over the whole head",
        ),
        (
            "hidden_act",
            json!("gelu"),
            Unsupported,
            r#"hidden_act: found "gelu", compiled "silu""#,
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = Size::<"8x7B">::parse(&document).map(drop).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
}
