//! Each T5 and mT5 model parses its own published config alone.

use std::io;

use furiosa_opt_kernels::models::encoder_decoder::mt5;
use furiosa_opt_kernels::models::encoder_decoder::t5::{Dense, Gated, Model, Vocabulary};
use furiosa_opt_kernels::ops::attention::geometry::{Heads, Hidden, QueryWidth};
use furiosa_opt_kernels::ops::pointwise::activation::{NewGelu, Relu};
use furiosa_opt_kernels::ops::pointwise::multiply::Scale;
use furiosa_opt_kernels::ops::swiglu::Intermediate;
use serde_json::{Value, json};

use super::{Published, accepts, refuses_by_difference};

const T5_SMALL: Published = Published::new(
    "google-t5/t5-small",
    "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
);
const T5_V1_1_SMALL: Published = Published::new(
    "google/t5-v1_1-small",
    "8a88af75516269158a3aa488d1abdfd3d5e4ee49",
);
const MT5_SMALL: Published = Published::new(
    "google/mt5-small",
    "73fb5dbe4756edadc8fbe8c769b0a109493acf7a",
);
const MT5_BASE: Published = Published::new(
    "google/mt5-base",
    "2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f",
);
const T5_BASE: Published = Published::new(
    "google-t5/t5-base",
    "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
);
const T5_LARGE: Published = Published::new(
    "google-t5/t5-large",
    "150ebc2c4b72291e770f58e6057481c8d2ed331a",
);
const T5_V1_1_BASE: Published = Published::new(
    "google/t5-v1_1-base",
    "b5fc947a416ea3cb079532cb3c2bbadeb7f800fc",
);
const T5_V1_1_LARGE: Published = Published::new(
    "google/t5-v1_1-large",
    "a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726",
);
const T5_V1_1_XL: Published = Published::new(
    "google/t5-v1_1-xl",
    "e827710dfd12562d3ef5ea28853b2d0b31859bc6",
);
const T5_V1_1_XXL: Published = Published::new(
    "google/t5-v1_1-xxl",
    "3db67ab1af984cf10548a73467f0e5bca2aaaeb2",
);
const MT5_LARGE: Published = Published::new(
    "google/mt5-large",
    "50b7223e98fcd124b0cabb1ec81bc6324c7df107",
);

type T5Small = Model<
    Vocabulary,
    Hidden<512>,
    QueryWidth<512>,
    Heads<8>,
    Dense<Hidden<512>, Intermediate<2048>, Relu>,
    Scale,
    6,
    6,
>;
type T5Base = Model<
    Vocabulary,
    Hidden<768>,
    QueryWidth<768>,
    Heads<12>,
    Dense<Hidden<768>, Intermediate<3072>, Relu>,
    Scale,
    12,
    12,
>;
type T5Large = Model<
    Vocabulary,
    Hidden<1024>,
    QueryWidth<1024>,
    Heads<16>,
    Dense<Hidden<1024>, Intermediate<4096>, Relu>,
    Scale,
    24,
    24,
>;
type GatedSmall = Model<
    Vocabulary,
    Hidden<512>,
    QueryWidth<384>,
    Heads<6>,
    Gated<Hidden<512>, Intermediate<1024>, NewGelu>,
    (),
    8,
    8,
>;
type GatedBase = Model<
    Vocabulary,
    Hidden<768>,
    QueryWidth<768>,
    Heads<12>,
    Gated<Hidden<768>, Intermediate<2048>, NewGelu>,
    (),
    12,
    12,
>;
type GatedLarge = Model<
    Vocabulary,
    Hidden<1024>,
    QueryWidth<1024>,
    Heads<16>,
    Gated<Hidden<1024>, Intermediate<2816>, NewGelu>,
    (),
    24,
    24,
>;
type GatedXl = Model<
    Vocabulary,
    Hidden<2048>,
    QueryWidth<2048>,
    Heads<32>,
    Gated<Hidden<2048>, Intermediate<5120>, NewGelu>,
    (),
    24,
    24,
>;
type GatedXxl = Model<
    Vocabulary,
    Hidden<4096>,
    QueryWidth<4096>,
    Heads<64>,
    Gated<Hidden<4096>, Intermediate<10240>, NewGelu>,
    (),
    24,
    24,
>;
type Mt5Small = mt5::Model<
    Hidden<512>,
    QueryWidth<384>,
    Heads<6>,
    Gated<Hidden<512>, Intermediate<1024>, NewGelu>,
    8,
    8,
>;
type Mt5Base = mt5::Model<
    Hidden<768>,
    QueryWidth<768>,
    Heads<12>,
    Gated<Hidden<768>, Intermediate<2048>, NewGelu>,
    12,
    12,
>;
type Mt5Large = mt5::Model<
    Hidden<1024>,
    QueryWidth<1024>,
    Heads<16>,
    Gated<Hidden<1024>, Intermediate<2816>, NewGelu>,
    24,
    24,
>;

/// Every published checkpoint and the parser of its model.
const MODELS: [(Published, fn(&Value) -> io::Result<()>); 11] = [
    (T5_SMALL, accepts::<T5Small>),
    (T5_BASE, accepts::<T5Base>),
    (T5_LARGE, accepts::<T5Large>),
    (T5_V1_1_SMALL, accepts::<GatedSmall>),
    (T5_V1_1_BASE, accepts::<GatedBase>),
    (T5_V1_1_LARGE, accepts::<GatedLarge>),
    (T5_V1_1_XL, accepts::<GatedXl>),
    (T5_V1_1_XXL, accepts::<GatedXxl>),
    (MT5_SMALL, accepts::<mT5Small>),
    (MT5_BASE, accepts::<mT5Base>),
    (MT5_LARGE, accepts::<mT5Large>),
];

/// Each model parses its published checkpoint's config, and every other refuses it by a field they
/// differ in, with both values: one model serves each published checkpoint.
#[test]
fn each_model_reads_its_published_config_alone() {
    let configs: Vec<Value> = MODELS
        .iter()
        .map(|(published, _)| published.config())
        .collect();
    for (served, document) in configs.iter().enumerate() {
        for (model, (published, parse)) in MODELS.iter().enumerate() {
            match (model == served, parse(document)) {
                (true, Ok(())) => {}
                (false, Err(error)) if error.kind() == io::ErrorKind::InvalidData => {
                    refuses_by_difference(&error, document, &configs[model]);
                }
                (_, parsed) => panic!("{published:?}'s model on config {served}: {parsed:?}"),
            }
        }
    }
}

/// A config the model does not serve is refused, each case by its kind and reason.
#[test]
fn refuses_what_the_model_does_not_hold() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = T5_SMALL.config();
    let cases = [
        (
            "model_type",
            json!("mt5"),
            InvalidData,
            "model_type: mt5, the model is t5",
        ),
        (
            "d_model",
            json!(768),
            InvalidData,
            "d_model: 768, the model holds 512",
        ),
        (
            "d_ff",
            json!(1024),
            InvalidData,
            "d_ff: 1024, the model holds 2048",
        ),
        (
            "d_kv",
            json!(128),
            InvalidData,
            "d_kv: 128, the model holds 64",
        ),
        (
            "num_heads",
            json!(6),
            InvalidData,
            "num_heads: 6, the model holds 8",
        ),
        (
            "num_layers",
            json!(8),
            InvalidData,
            "num_layers: 8, the model holds 6",
        ),
        (
            "num_decoder_layers",
            json!(8),
            InvalidData,
            "num_decoder_layers: 8, the model holds 6",
        ),
        (
            "vocab_size",
            json!(250112),
            InvalidData,
            "vocab_size: 250112, the model holds 32128",
        ),
        (
            "relative_attention_num_buckets",
            json!(64),
            InvalidData,
            "relative_attention_num_buckets: 64, the model holds 32",
        ),
        (
            "relative_attention_max_distance",
            json!(256),
            InvalidData,
            "relative_attention_max_distance: 256, the model holds 128",
        ),
        (
            "layer_norm_epsilon",
            json!(1e-5),
            InvalidData,
            "layer_norm_epsilon: 0.00001, the model holds 1e-6",
        ),
        (
            "feed_forward_proj",
            json!("gated-gelu"),
            InvalidData,
            "feed_forward_proj: gated-gelu, the model holds relu",
        ),
        (
            "feed_forward_proj",
            json!("gated-silu"),
            Unsupported,
            "feed_forward_proj: gated-silu, T5 serves relu and gated-gelu",
        ),
        (
            "tie_word_embeddings",
            json!(false),
            InvalidData,
            "tie_word_embeddings: false, the model ties: true",
        ),
        (
            "scale_decoder_outputs",
            json!(false),
            InvalidData,
            "scale_decoder_outputs: false, the model ties: true",
        ),
    ];
    for (key, value, kind, reason) in cases {
        let mut document = published.clone();
        document[key] = value;
        let error = accepts::<T5Small>(&document).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{key}");
    }
    // `T5Config` ties by default, which a model with a head of its own does not.
    let mut untied = T5_V1_1_SMALL.config();
    untied
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    let error = accepts::<GatedSmall>(&untied).unwrap_err();
    let refused = "tie_word_embeddings: true, the model ties: false".to_owned();
    assert_eq!((error.kind(), error.to_string()), (InvalidData, refused));
}

/// An absent key holds the default of the config class `model_type` names: an mT5-base config
/// without `d_ff` declares `MT5Config`'s 1024, which the model does not hold, not `T5Config`'s 2048,
/// which it does.
#[test]
fn absent_key_holds_its_config_class_default() {
    let mut document = MT5_BASE.config();
    document.as_object_mut().unwrap().remove("d_ff");
    let error = accepts::<mT5Base>(&document).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
    assert_eq!(error.to_string(), "d_ff: 1024, the model holds 2048");
}
