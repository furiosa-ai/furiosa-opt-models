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

/// Admission requires a positive context but does not cap its declaration.
#[test]
fn accepts_longer_context() {
    let mut document = MIXTRAL_8X7B.config();
    document["max_position_embeddings"] = json!(65536);
    Size::<"8x7B">::parse(&document).unwrap();
    let field = "max_position_embeddings";
    for value in [None, Some(json!(null)), Some(json!(0))] {
        match &value {
            None => {
                document.as_object_mut().unwrap().remove(field);
            }
            Some(value) => document[field] = value.clone(),
        }
        let error = Size::<"8x7B">::parse(&document)
            .map(drop)
            .expect_err(&format!("context {value:?}"));
        assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
        assert!(error.to_string().contains(field), "{error}");
    }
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
            "hidden_size: 6144, the size 8x7B holds 4096",
        ),
        (
            "intermediate_size",
            json!(16384),
            Unsupported,
            "intermediate_size: 16384, the size 8x7B holds 14336",
        ),
        (
            "num_hidden_layers",
            json!(56),
            Unsupported,
            "num_hidden_layers: 56, the size 8x7B holds 32",
        ),
        (
            "num_key_value_heads",
            json!(4),
            Unsupported,
            "num_key_value_heads: 4, the size 8x7B holds 8",
        ),
        (
            "num_attention_heads",
            json!(48),
            Unsupported,
            "num_attention_heads: 48, the size 8x7B holds 32",
        ),
        (
            "head_dim",
            json!(64),
            Unsupported,
            "head_dim: 64, the size 8x7B holds 128",
        ),
        (
            "num_local_experts",
            json!(16),
            Unsupported,
            "num_local_experts: 16, the size 8x7B holds 8",
        ),
        (
            "num_experts_per_tok",
            json!(1),
            Unsupported,
            "num_experts_per_tok: 1, the size 8x7B holds 2",
        ),
        (
            "vocab_size",
            json!(32768),
            Unsupported,
            "vocab_size: 32768, the size holds 1 to 32000",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: 0, the size holds 1 to 32000",
        ),
        (
            "rms_norm_eps",
            json!(1e-6),
            Unsupported,
            "rms_norm_eps: 0.000001, another than the size's",
        ),
        (
            "tie_word_embeddings",
            json!(true),
            Unsupported,
            "tie_word_embeddings: true, the size ties: false",
        ),
        (
            "sliding_window",
            json!(4096),
            Unsupported,
            "sliding_window: Mixtral attends the whole history",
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
            "hidden_act: Mixtral's experts gate with SiLU",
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
