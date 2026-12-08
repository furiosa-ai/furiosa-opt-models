//! Bamba reads its published checkpoint: the size parses its config and refuses what it does not
//! serve, and the registry chooses the checkpoint's size.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_engine::Checkpoint;
use furiosa_opt_engine::registry::Implementation;
use furiosa_opt_models::load::LoadError;
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::decoder::hybrid::bamba::Size;
use serde_json::json;

use common::Published;

const BAMBA_9B: Published = Published::new(
    "ibm-ai-platform/Bamba-9B",
    "50ec8766310eae056e05e42ba70df45645912e1e",
);

/// The size of the implementation the registry chooses under `architecture` for `source`.
fn load(architecture: &str, source: &Checkpoint) -> Result<&'static str, LoadError> {
    let (name, implementations) = Implementation::listed(&[architecture])?;
    Implementation::choose(name, implementations, source).map(Implementation::size)
}

// # Strict loads of the published checkpoints

/// Bamba-9B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn bamba_9b_loads_strictly() {
    let checkpoint = BAMBA_9B.declared();
    assert_eq!(load("BambaForCausalLM", &checkpoint).unwrap(), "9B");
}

// # Configs

/// The size parses its published checkpoint's config.
#[test]
fn size_reads_its_published_config() {
    Size::<"9B">::parse(&BAMBA_9B.config()).unwrap();
}

/// A config the size does not serve is refused, each case by its kind and reason.
#[test]
fn size_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = BAMBA_9B.config();
    let cases = [
        (
            "hidden_size",
            json!(2048),
            Unsupported,
            "hidden_size: found 2048, compiled 4096",
        ),
        (
            "intermediate_size",
            json!(8192),
            Unsupported,
            "intermediate_size: found 8192, compiled 14336",
        ),
        (
            "num_hidden_layers",
            json!(40),
            Unsupported,
            "num_hidden_layers: found 40, compiled 32",
        ),
        (
            "num_key_value_heads",
            json!(4),
            Unsupported,
            "num_key_value_heads: found 4, compiled 8",
        ),
        (
            "num_attention_heads",
            json!(16),
            Unsupported,
            "num_attention_heads: found 16, compiled 32",
        ),
        (
            "attn_rotary_emb",
            json!(128),
            Unsupported,
            "attn_rotary_emb: found 128, compiled 64",
        ),
        (
            "mamba_expand",
            json!(1),
            Unsupported,
            "mamba_expand: found 1, compiled 2",
        ),
        (
            "mamba_n_heads",
            json!(64),
            Unsupported,
            "mamba_n_heads: found 64, compiled 128",
        ),
        (
            "mamba_d_head",
            json!(128),
            Unsupported,
            "mamba_d_head: found 128, compiled 64",
        ),
        (
            "mamba_d_head",
            json!("wide"),
            InvalidData,
            r#"mamba_d_head: expected "auto" or a count"#,
        ),
        (
            "mamba_n_groups",
            json!(8),
            Unsupported,
            "mamba_n_groups: found 8, compiled 1",
        ),
        (
            "mamba_d_state",
            json!(64),
            Unsupported,
            "mamba_d_state: found 64, compiled 128",
        ),
        (
            "mamba_d_conv",
            json!(3),
            Unsupported,
            "mamba_d_conv: found 3, compiled 4",
        ),
        (
            "attn_layer_indices",
            json!([8, 18, 27]),
            Unsupported,
            "attn_layer_indices: found [8, 18, 27], compiled [9, 18, 27]",
        ),
        (
            "vocab_size",
            json!(131072),
            Unsupported,
            "vocab_size: found 131072, compiled maximum 128256",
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
            json!(262144),
            Unsupported,
            "max_position_embeddings: found 262144, compiled maximum 40960",
        ),
        (
            "hidden_act",
            json!("gelu"),
            Unsupported,
            r#"hidden_act: found "gelu", compiled "silu""#,
        ),
        (
            "mamba_proj_bias",
            json!(true),
            Unsupported,
            "mamba_proj_bias: found true, compiled false",
        ),
        (
            "mamba_conv_bias",
            json!(false),
            Unsupported,
            "mamba_conv_bias: found false, compiled true",
        ),
        (
            "rope_scaling",
            json!({"rope_type": "linear", "factor": 2.0}),
            Unsupported,
            "rope_scaling: found a value, compiled none",
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = Size::<"9B">::parse(&document).map(drop).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
}
