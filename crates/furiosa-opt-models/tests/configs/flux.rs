//! The published config of FLUX.1's transformer, checked against the model.

use std::io::ErrorKind;

use furiosa_opt_kernels::models::diffusion::flux::{FluxTransformer2DModel, TimeEmbedding};
use furiosa_opt_kernels::tensor::live::Single;

use super::{Published, accepts};

/// The transformer of a copy of the FLUX.1-schnell pipeline, whose own repository is gated.
const FLUX_1_SCHNELL: Published = Published::new(
    "frankjoshua/FLUX.1-schnell",
    "741f7c3ce8b383c54771c7003378a50191e9efe9",
)
.folder("transformer");

/// The model without guidance reads the published config; the one that embeds it refuses it.
#[test]
fn reads_its_published_config() {
    let config = FLUX_1_SCHNELL.config();
    accepts::<FluxTransformer2DModel<Single, Single, ()>>(&config).unwrap();
    let error =
        accepts::<FluxTransformer2DModel<Single, Single, TimeEmbedding>>(&config).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData, "{error}");
    let reason = "guidance_embeds: false, the model embeds guidance: true";
    assert_eq!(error.to_string(), reason);
}

/// A value the model does not hold is invalid data and a feature it does not serve is unsupported,
/// each refused with its reason, which names the key it is read at.
#[test]
fn refuses_what_it_does_not_hold() {
    use serde_json::json;
    let published = FLUX_1_SCHNELL.config();
    let cases = [
        (
            "patch_size",
            json!(2),
            ErrorKind::InvalidData,
            "patch_size: 2, the model holds 1",
        ),
        (
            "in_channels",
            json!(16),
            ErrorKind::InvalidData,
            "in_channels: 16, the model holds 64",
        ),
        (
            "out_channels",
            json!(16),
            ErrorKind::InvalidData,
            "out_channels: 16, the model holds 64",
        ),
        (
            "num_layers",
            json!(8),
            ErrorKind::InvalidData,
            "num_layers: 8, the model holds 19",
        ),
        (
            "num_single_layers",
            json!(20),
            ErrorKind::InvalidData,
            "num_single_layers: 20, the model holds 38",
        ),
        (
            "attention_head_dim",
            json!(64),
            ErrorKind::InvalidData,
            "attention_head_dim: 64, the model holds 128",
        ),
        (
            "num_attention_heads",
            json!(48),
            ErrorKind::InvalidData,
            "num_attention_heads: 48, the model holds 24",
        ),
        (
            "joint_attention_dim",
            json!(2048),
            ErrorKind::InvalidData,
            "joint_attention_dim: 2048, the model holds 4096",
        ),
        (
            "pooled_projection_dim",
            json!(1024),
            ErrorKind::InvalidData,
            "pooled_projection_dim: 1024, the model holds 768",
        ),
        (
            "axes_dims_rope",
            json!([32, 48, 48]),
            ErrorKind::InvalidData,
            "axes_dims_rope: [32, 48, 48], the model rotates [16, 56, 56]",
        ),
        (
            "guidance_embeds",
            json!(true),
            ErrorKind::InvalidData,
            "guidance_embeds: true, the model embeds guidance: false",
        ),
        (
            "quantization_config",
            json!({"quant_method": "bitsandbytes"}),
            ErrorKind::Unsupported,
            "quantization_config: FLUX.1 computes on BF16 weights",
        ),
    ];
    for (key, value, kind, reason) in cases {
        let mut config = published.clone();
        config[key] = value;
        let error = accepts::<FluxTransformer2DModel<Single, Single, ()>>(&config).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{key}");
    }
}
