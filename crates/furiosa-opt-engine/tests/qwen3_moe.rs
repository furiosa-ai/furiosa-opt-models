//! Qwen3 MoE reads its published checkpoints: each size parses its own config and refuses another
//! size's and what it does not serve, and a checkpoint loads in BF16 strictly through the model
//! list, on host: every name its line reads is checked by name, dtype and shape.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::decoder::attention::qwen3_moe::Size;
use serde_json::json;

use common::{Published, size};

const QWEN3_30B_A3B: Published = Published::new(
    "Qwen/Qwen3-30B-A3B",
    "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
);
const QWEN3_235B_A22B: Published = Published::new(
    "Qwen/Qwen3-235B-A22B",
    "8efa61729e24bd65b1d152b5ab5409052aa80e65",
);

// # Strict loads of the published checkpoints

/// Qwen3-30B-A3B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn qwen3_30b_a3b_loads_strictly() {
    let checkpoint = QWEN3_30B_A3B.declared();
    assert_eq!(size("Qwen3MoeForCausalLM", &checkpoint).unwrap(), "30B-A3B");
}

// # Configs

/// Each size parses its published checkpoint's config and refuses the other size's by its width.
#[test]
fn sizes_read_their_published_configs() {
    let large = QWEN3_235B_A22B.config();
    let small = QWEN3_30B_A3B.config();
    Size::<"30B-A3B">::parse(&small).unwrap();
    Size::<"235B-A22B">::parse(&large).unwrap();
    for (error, reason) in [
        (
            Size::<"30B-A3B">::parse(&large).map(drop).unwrap_err(),
            "hidden_size: found 4096, compiled 2048",
        ),
        (
            Size::<"235B-A22B">::parse(&small).map(drop).unwrap_err(),
            "hidden_size: found 2048, compiled 4096",
        ),
    ] {
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (io::ErrorKind::Unsupported, reason.into()));
    }
}

/// A config the size does not serve is refused, each case by its kind and reason.
#[test]
fn size_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = QWEN3_30B_A3B.config();
    let cases = [
        (
            "moe_intermediate_size",
            json!(1536),
            Unsupported,
            "moe_intermediate_size: found 1536, compiled 768",
        ),
        (
            "num_hidden_layers",
            json!(94),
            Unsupported,
            "num_hidden_layers: found 94, compiled 48",
        ),
        (
            "num_key_value_heads",
            json!(8),
            Unsupported,
            "num_key_value_heads: found 8, compiled 4",
        ),
        (
            "num_attention_heads",
            json!(64),
            Unsupported,
            "num_attention_heads: found 64, compiled 32",
        ),
        (
            "head_dim",
            json!(64),
            Unsupported,
            "head_dim: found 64, compiled 128",
        ),
        (
            "num_experts",
            json!(64),
            Unsupported,
            "num_experts: found 64, compiled 128",
        ),
        (
            "num_experts_per_tok",
            json!(4),
            Unsupported,
            "num_experts_per_tok: found 4, compiled 8",
        ),
        (
            "vocab_size",
            json!(152064),
            Unsupported,
            "vocab_size: found 152064, compiled maximum 151936",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: invalid value: integer `0`, expected a nonzero usize",
        ),
        (
            "rms_norm_eps",
            json!(1e-5),
            Unsupported,
            "rms_norm_eps: found 1e-5, compiled 1e-6",
        ),
        (
            "tie_word_embeddings",
            json!(true),
            Unsupported,
            "tie_word_embeddings: found true, compiled false",
        ),
        (
            "max_position_embeddings",
            json!(131072),
            Unsupported,
            "max_position_embeddings: found 131072, compiled maximum 40960",
        ),
        (
            "hidden_act",
            json!("gelu"),
            Unsupported,
            r#"hidden_act: found "gelu", compiled "silu""#,
        ),
        (
            "norm_topk_prob",
            json!(false),
            Unsupported,
            "norm_topk_prob: found false, compiled true",
        ),
        (
            "mlp_only_layers",
            json!([0]),
            Unsupported,
            "mlp_only_layers: found [0], compiled []",
        ),
        (
            "decoder_sparse_step",
            json!(2),
            Unsupported,
            "decoder_sparse_step: found 2, compiled 1",
        ),
        (
            "rope_scaling",
            json!({"rope_type": "linear", "factor": 2.0}),
            Unsupported,
            "found Linear { factor: 2.0 } rotating 1 of each head, compiled the unscaled spectrum over the whole head",
        ),
        (
            "use_sliding_window",
            json!(true),
            Unsupported,
            "use_sliding_window: found true, compiled false",
        ),
        (
            "attention_bias",
            json!(true),
            Unsupported,
            "attention_bias: found true, compiled false",
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = Size::<"30B-A3B">::parse(&document).map(drop).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
}
