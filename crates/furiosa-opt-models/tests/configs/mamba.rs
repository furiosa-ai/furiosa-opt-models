//! Each Mamba model parses its own published config and refuses another's and what it does not
//! serve.

use std::io;

use furiosa_opt_kernels::models::decoder::mamba::{Model, axis};
use furiosa_opt_kernels::ops::attention::geometry::Hidden;
use serde_json::json;

use super::{Published, accepts, refuses_by_difference};

const MAMBA_130M: Published = Published::new(
    "state-spaces/mamba-130m-hf",
    "1e76775f628fbf1350fbe4dbb3d971ba64af25a1",
);
const MAMBA_2_8B: Published = Published::new(
    "state-spaces/mamba-2.8b-hf",
    "96c48e0292b63f5346b6d30061af2551f7101e26",
);
const MAMBA_370M: Published = Published::new(
    "state-spaces/mamba-370m-hf",
    "b519127f5bfaaa1c27dd938dad051ec360972b23",
);
const MAMBA_790M: Published = Published::new(
    "state-spaces/mamba-790m-hf",
    "9822dd4b76af2bd9099b6ce2f19efd8329189a7e",
);
const MAMBA_1_4B: Published = Published::new(
    "state-spaces/mamba-1.4b-hf",
    "6e46eae61c27280517feef46f536d16b91076f08",
);

/// The model of `LAYERS` layers over rows of `W` features.
type Rows<const W: usize, const LAYERS: usize> = Model<
    axis::Vocabulary,
    Hidden<W>,
    axis::Intermediate<Hidden<W>>,
    axis::Kernel,
    axis::State,
    axis::Rank<Hidden<W>>,
    LAYERS,
>;

/// Each model parses its published checkpoint's config and refuses every other's by a field
/// they differ in, with both values.
#[test]
fn models_read_their_published_configs() {
    let models = [
        (accepts::<Rows<768, 24>> as fn(&_) -> _, MAMBA_130M.config()),
        (accepts::<Rows<1024, 48>>, MAMBA_370M.config()),
        (accepts::<Rows<1536, 48>>, MAMBA_790M.config()),
        (accepts::<Rows<2048, 48>>, MAMBA_1_4B.config()),
        (accepts::<Rows<2560, 64>>, MAMBA_2_8B.config()),
    ];
    for (i, (parse, own)) in models.iter().enumerate() {
        for (j, (_, config)) in models.iter().enumerate() {
            match (i == j, parse(config)) {
                (true, Ok(())) => {}
                (false, Err(error)) if error.kind() == io::ErrorKind::InvalidData => {
                    refuses_by_difference(&error, config, own);
                }
                (own, result) => panic!("model {i}, config {j} (own: {own}): {result:?}"),
            }
        }
    }
}

/// A config the model does not serve is refused, each case by its kind and reason; a time step
/// rank spelled `auto` is the model's.
#[test]
fn model_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = MAMBA_130M.config();
    let mut auto = published.clone();
    auto["time_step_rank"] = json!("auto");
    accepts::<Rows<768, 24>>(&auto).unwrap();
    let cases = [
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
            "state_size",
            json!(64),
            InvalidData,
            "state_size: 64, the model holds 16",
        ),
        (
            "conv_kernel",
            json!(3),
            InvalidData,
            "conv_kernel: 3, the model holds 4",
        ),
        (
            "time_step_rank",
            json!(64),
            InvalidData,
            "time_step_rank: 64, the model holds 48",
        ),
        (
            "time_step_rank",
            json!("wide"),
            InvalidData,
            "time_step_rank: not a count, the model holds 48",
        ),
        (
            "hidden_size",
            json!(1024),
            InvalidData,
            "hidden_size: 1024, the model holds 768",
        ),
        (
            "vocab_size",
            json!(50432),
            InvalidData,
            "vocab_size: 50432, the model compiles 50280 rows",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: 0, the model compiles 50280 rows",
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
            "hidden_act: Mamba gates its mixer with SiLU",
        ),
        (
            "use_bias",
            json!(true),
            Unsupported,
            "use_bias: Mamba projects without biases",
        ),
        (
            "use_conv_bias",
            json!(false),
            Unsupported,
            "use_conv_bias: Mamba's convolution adds its bias",
        ),
        (
            "residual_in_fp32",
            json!(false),
            Unsupported,
            "residual_in_fp32: Mamba keeps its residual rows in FP32",
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = accepts::<Rows<768, 24>>(&document).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
}
