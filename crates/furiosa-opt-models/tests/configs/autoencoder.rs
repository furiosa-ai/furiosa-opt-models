//! The KL autoencoder's published config, checked against the model.

use std::io::ErrorKind;

use furiosa_opt_kernels::models::diffusion::autoencoder_kl::{Height, Sample, Width};

use super::{Published, accepts};

const SD_VAE_FT_MSE: Published = Published::new(
    "stabilityai/sd-vae-ft-mse",
    "31f26fdeee1355a5c34592e401dd41e45d25a493",
);

/// Square images of `N` rows.
type Images<const N: usize> = Sample<Height<N>, Width<N>>;

/// Images of the published sample size read the config; images of another refuse it.
#[test]
fn reads_its_published_config() {
    let config = SD_VAE_FT_MSE.config();
    accepts::<Images<256>>(&config).unwrap();
    for (error, size) in [
        (accepts::<Images<512>>(&config).unwrap_err(), 512),
        (accepts::<Images<1024>>(&config).unwrap_err(), 1024),
    ] {
        let reason = format!("sample_size: 256, the model holds {size}");
        assert_eq!(
            (error.kind(), error.to_string()),
            (ErrorKind::InvalidData, reason)
        );
    }
}

/// A value the model does not hold is invalid data and a feature it does not serve is unsupported,
/// each refused with its reason, which names the key it is read at.
#[test]
fn refuses_what_it_does_not_hold() {
    use serde_json::json;
    let published = SD_VAE_FT_MSE.config();
    let cases = [
        (
            "in_channels",
            json!(4),
            ErrorKind::InvalidData,
            "in_channels: 4, the model holds 3",
        ),
        (
            "out_channels",
            json!(1),
            ErrorKind::InvalidData,
            "out_channels: 1, the model holds 3",
        ),
        (
            "latent_channels",
            json!(16),
            ErrorKind::InvalidData,
            "latent_channels: 16, the model holds 4",
        ),
        (
            "block_out_channels",
            json!([128, 256, 512]),
            ErrorKind::InvalidData,
            "block_out_channels: [128, 256, 512], the model holds [128, 256, 512, 512]",
        ),
        (
            "layers_per_block",
            json!(1),
            ErrorKind::InvalidData,
            "layers_per_block: 1, the model holds 2",
        ),
        (
            "norm_num_groups",
            json!(16),
            ErrorKind::InvalidData,
            "norm_num_groups: 16, the model holds 32",
        ),
        (
            "use_quant_conv",
            json!(false),
            ErrorKind::InvalidData,
            "use_quant_conv: false, the model holds the moment projection",
        ),
        (
            "use_post_quant_conv",
            json!(false),
            ErrorKind::InvalidData,
            "use_post_quant_conv: false, the model holds the latent projection",
        ),
        (
            "act_fn",
            json!("gelu"),
            ErrorKind::Unsupported,
            "act_fn: the encoder and decoder activate by SiLU",
        ),
        (
            "mid_block_add_attention",
            json!(false),
            ErrorKind::Unsupported,
            "mid_block_add_attention: both middle blocks attend",
        ),
        (
            "down_block_types",
            json!(vec!["AttnDownEncoderBlock2D"; 4]),
            ErrorKind::Unsupported,
            "down_block_types: every encoder level is a DownEncoderBlock2D",
        ),
        (
            "up_block_types",
            json!(vec!["AttnUpDecoderBlock2D"; 4]),
            ErrorKind::Unsupported,
            "up_block_types: every decoder level is an UpDecoderBlock2D",
        ),
        (
            "down_block_types",
            json!(vec!["DownEncoderBlock2D"; 3]),
            ErrorKind::Unsupported,
            "down_block_types: every encoder level is a DownEncoderBlock2D",
        ),
        (
            "up_block_types",
            json!(vec!["UpDecoderBlock2D"; 3]),
            ErrorKind::Unsupported,
            "up_block_types: every decoder level is an UpDecoderBlock2D",
        ),
    ];
    for (key, value, kind, reason) in cases {
        let mut config = published.clone();
        config[key] = value;
        let error = accepts::<Images<256>>(&config).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{key}");
    }
}
