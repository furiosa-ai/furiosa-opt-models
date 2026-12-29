//! Mamba2 parses its published config and refuses what it does not serve.

use std::io;

use furiosa_opt_kernels::models::decoder::mamba2::{Model, axis};
use furiosa_opt_kernels::ops::attention::geometry::Hidden;
use serde_json::json;

use super::{Published, accepts};

const MAMBA2_130M: Published = Published::new(
    "AntonV/mamba2-130m-hf",
    "05e8773fc4ac1cd067e8a18a5c45372ce5178405",
);
const MAMBA2_130M_ORIGINAL: Published = Published::new(
    "state-spaces/mamba2-130m",
    "ea6060f68a4289e9c06f80effa896629ba519216",
);

/// The model of `LAYERS` layers over rows of `W` features.
type Rows<const W: usize, const LAYERS: usize> = Model<
    axis::Vocabulary,
    Hidden<W>,
    axis::Intermediate,
    axis::Kernel,
    axis::State,
    axis::Groups,
    axis::Heads,
    LAYERS,
>;

/// The model parses its published checkpoint's config; the original layout's config, which
/// Transformers does not read, is refused: it names no `hidden_size`.
#[test]
fn model_reads_its_published_config() {
    accepts::<Rows<768, 24>>(&MAMBA2_130M.config()).unwrap();
    let error = accepts::<Rows<768, 24>>(&MAMBA2_130M_ORIGINAL.config()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
    assert_eq!(error.to_string(), "missing field `hidden_size`");
}

/// A config the model does not serve is refused, each case by its kind and reason.
#[test]
fn model_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = MAMBA2_130M.config();
    let cases = [
        (
            "hidden_size",
            json!(1024),
            InvalidData,
            "hidden_size: 1024, the model holds 768",
        ),
        (
            "num_hidden_layers",
            json!(48),
            InvalidData,
            "num_hidden_layers: 48, the model holds 24",
        ),
        (
            "expand",
            json!(4),
            InvalidData,
            "expand: 4, the model holds 2",
        ),
        (
            "num_heads",
            json!(48),
            InvalidData,
            "num_heads: 48, the model holds 24",
        ),
        (
            "head_dim",
            json!(32),
            InvalidData,
            "head_dim: 32, the model holds 64",
        ),
        (
            "n_groups",
            json!(8),
            InvalidData,
            "n_groups: 8, the model holds 1",
        ),
        (
            "state_size",
            json!(64),
            InvalidData,
            "state_size: 64, the model holds 128",
        ),
        (
            "conv_kernel",
            json!(3),
            InvalidData,
            "conv_kernel: 3, the model holds 4",
        ),
        (
            "vocab_size",
            json!(50304),
            InvalidData,
            "vocab_size: 50304, the model compiles 50288 rows",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: 0, the model compiles 50288 rows",
        ),
        (
            "layer_norm_epsilon",
            json!(1e-6),
            InvalidData,
            "layer_norm_epsilon: 0.000001, another than the model's",
        ),
        (
            "tie_word_embeddings",
            json!(false),
            InvalidData,
            "tie_word_embeddings: false, the model ties: true",
        ),
        (
            "hidden_act",
            json!("gelu"),
            Unsupported,
            "hidden_act: Mamba2 gates its mixer with SiLU",
        ),
        (
            "use_bias",
            json!(true),
            Unsupported,
            "use_bias: Mamba2 projects without biases",
        ),
        (
            "use_conv_bias",
            json!(false),
            Unsupported,
            "use_conv_bias: Mamba2's convolution adds its bias",
        ),
        (
            "residual_in_fp32",
            json!(false),
            Unsupported,
            "residual_in_fp32: Mamba2 keeps its residual rows in FP32",
        ),
        (
            "rms_norm",
            json!(false),
            Unsupported,
            "rms_norm: Mamba2 normalizes its gated mixer output",
        ),
        (
            "time_step_limit",
            json!([0.0, 0.1]),
            Unsupported,
            "time_step_limit: Mamba2 clamps no time step",
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = accepts::<Rows<768, 24>>(&document).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
    let mut clamped = published.clone();
    clamped["time_step_limit"][0] = json!(0.5);
    let error = accepts::<Rows<768, 24>>(&clamped).unwrap_err();
    let refused = "time_step_limit: Mamba2 clamps no time step".to_owned();
    assert_eq!((error.kind(), error.to_string()), (Unsupported, refused));
}
