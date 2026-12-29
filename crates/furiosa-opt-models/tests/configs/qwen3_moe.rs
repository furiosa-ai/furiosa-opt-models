//! Each Qwen3 MoE model parses its own published config and refuses the other's and what it does
//! not serve.

use std::io;

use furiosa_opt_kernels::models::decoder::qwen3_moe::{
    Heads, Queries, Qwen3MoeForCausalLM, Vocabulary,
};
use furiosa_opt_kernels::ops::attention::geometry::Hidden;
use furiosa_opt_kernels::ops::swiglu::Intermediate;
use serde_json::json;

use super::{Published, accepts};

const QWEN3_30B_A3B: Published = Published::new(
    "Qwen/Qwen3-30B-A3B",
    "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
);
const QWEN3_235B_A22B: Published = Published::new(
    "Qwen/Qwen3-235B-A22B",
    "8efa61729e24bd65b1d152b5ab5409052aa80e65",
);

/// The model of 94 layers over rows of 4096 features.
type Wide =
    Qwen3MoeForCausalLM<Hidden<4096>, Intermediate<1536>, Queries<64>, Heads, Vocabulary, 94>;

/// Each model parses its published checkpoint's config and refuses the other's by its width.
#[test]
fn models_read_their_published_configs() {
    let large = QWEN3_235B_A22B.config();
    let small = QWEN3_30B_A3B.config();
    accepts::<Qwen3MoeForCausalLM>(&small).unwrap();
    accepts::<Wide>(&large).unwrap();
    for (error, reason) in [
        (
            accepts::<Qwen3MoeForCausalLM>(&large).unwrap_err(),
            "hidden_size: 4096, the model holds 2048",
        ),
        (
            accepts::<Wide>(&small).unwrap_err(),
            "hidden_size: 2048, the model holds 4096",
        ),
    ] {
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (io::ErrorKind::InvalidData, reason.into()));
    }
}

/// A config the model does not serve is refused, each case by its kind and reason.
#[test]
fn model_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = QWEN3_30B_A3B.config();
    let cases = [
        (
            "moe_intermediate_size",
            json!(1536),
            InvalidData,
            "moe_intermediate_size: 1536, the model holds 768",
        ),
        (
            "num_hidden_layers",
            json!(94),
            InvalidData,
            "num_hidden_layers: 94, the model holds 48",
        ),
        (
            "num_key_value_heads",
            json!(8),
            InvalidData,
            "num_key_value_heads: 8, the model holds 4",
        ),
        (
            "num_attention_heads",
            json!(64),
            InvalidData,
            "num_attention_heads: 64, the model holds 32",
        ),
        (
            "head_dim",
            json!(64),
            InvalidData,
            "head_dim: 64, the model holds 128",
        ),
        (
            "num_experts",
            json!(64),
            InvalidData,
            "num_experts: 64, the model holds 128",
        ),
        (
            "num_experts_per_tok",
            json!(4),
            InvalidData,
            "num_experts_per_tok: 4, the model holds 8",
        ),
        (
            "vocab_size",
            json!(152064),
            InvalidData,
            "vocab_size: 152064, the model compiles 151936 rows",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: 0, the model compiles 151936 rows",
        ),
        (
            "rms_norm_eps",
            json!(1e-5),
            InvalidData,
            "rms_norm_eps: 0.00001, another than the model's",
        ),
        (
            "tie_word_embeddings",
            json!(true),
            InvalidData,
            "tie_word_embeddings: true, the model ties: false",
        ),
        (
            "max_position_embeddings",
            json!(131072),
            Unsupported,
            "max_position_embeddings: past the compiled context of 40960",
        ),
        (
            "hidden_act",
            json!("gelu"),
            Unsupported,
            "hidden_act: Qwen3 MoE's experts gate with SiLU",
        ),
        (
            "norm_topk_prob",
            json!(false),
            Unsupported,
            "norm_topk_prob: Qwen3 MoE renormalizes the selected experts' probabilities",
        ),
        (
            "mlp_only_layers",
            json!([0]),
            Unsupported,
            "mlp_only_layers: every Qwen3 MoE layer is sparse",
        ),
        (
            "decoder_sparse_step",
            json!(2),
            Unsupported,
            "decoder_sparse_step: every Qwen3 MoE layer is sparse",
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
            "use_sliding_window: Qwen3 MoE attends the whole history",
        ),
        (
            "attention_bias",
            json!(true),
            Unsupported,
            "attention_bias: Qwen3 MoE projects without biases",
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = accepts::<Qwen3MoeForCausalLM>(&document).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
}
