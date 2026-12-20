//! The Wan 2.1 Diffusers VAE configuration and tensor loader.

use super::{C96, Channels, LATENT_CHANNELS, RGB_CHANNELS};
use crate::load::{Checkpoint, Context, LoadError};
use crate::models::config::{self, Absent, Constant, Disabled, Literal, Positive};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

/// Checked geometry and BF16-rounded latent statistics for the Wan 2.1 decoder.
#[derive(Clone, Debug)]
pub struct Config {
    pub(super) mean: [f32; LATENT_CHANNELS],
    pub(super) reciprocal_std: [f32; LATENT_CHANNELS],
}

#[derive(Deserialize)]
struct Hf {
    #[serde(rename = "_class_name")]
    class: Literal<"AutoencoderKLWan">,
    base_dim: Constant<{ C96::LIVE }>,
    decoder_base_dim: Option<usize>,
    z_dim: Constant<LATENT_CHANNELS>,
    dim_mult: [usize; 4],
    num_res_blocks: Constant<2>,
    attn_scales: Vec<f32>,
    // Diffusers spells this field "temperal" in the checkpoint.
    temperal_downsample: [bool; 3],
    dropout: f32,
    latents_mean: [f32; LATENT_CHANNELS],
    latents_std: [Positive; LATENT_CHANNELS],
    #[serde(default)]
    is_residual: Disabled,
    out_channels: Option<usize>,
    #[serde(default)]
    patch_size: Absent,
    scale_factor_temporal: Option<usize>,
    scale_factor_spatial: Option<usize>,
    #[serde(default)]
    quantization_config: Absent,
}

impl Config {
    /// Check a standalone VAE or a merged pipeline's `vae` document without reading weights.
    pub fn from_checkpoint(source: &Checkpoint) -> io::Result<Self> {
        let document = source.config();
        let vae = document.get("vae").unwrap_or(document);
        let Hf {
            class: Literal,
            base_dim: Constant,
            decoder_base_dim,
            z_dim: Constant,
            dim_mult,
            num_res_blocks: Constant,
            attn_scales,
            temperal_downsample,
            dropout,
            latents_mean,
            latents_std,
            is_residual: Disabled,
            out_channels,
            patch_size: Absent,
            scale_factor_temporal,
            scale_factor_spatial,
            quantization_config: Absent,
        } = config::parse(vae)?;
        config::compiled(
            "decoder_base_dim",
            decoder_base_dim.unwrap_or(C96::LIVE),
            C96::LIVE,
        )?;
        config::compiled("dim_mult", dim_mult, [1, 2, 4, 4])?;
        config::compiled("attn_scales", attn_scales, Vec::new())?;
        config::compiled(
            "temperal_downsample",
            temperal_downsample,
            [false, true, true],
        )?;
        config::compiled("dropout", dropout, 0.0)?;
        config::compiled(
            "out_channels",
            out_channels.unwrap_or(RGB_CHANNELS),
            RGB_CHANNELS,
        )?;
        config::compiled(
            "scale_factor_temporal",
            scale_factor_temporal.unwrap_or(4),
            4,
        )?;
        config::compiled("scale_factor_spatial", scale_factor_spatial.unwrap_or(8), 8)?;

        // Diffusers rounds both the standard deviation and its reciprocal to BF16.
        let mean = latents_mean.map(round);
        if let Some(i) = mean.iter().position(|x| !x.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("latents_mean[{i}] must be finite in BF16"),
            ));
        }
        let reciprocal_std = latents_std.map(|std| round(1.0 / round(std.get())));
        // The device divides by this value. A subnormal divisor flushes to zero on RNGD.
        if let Some(i) = reciprocal_std.iter().position(|x| !x.is_normal()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("latents_std[{i}] must have a normal BF16 reciprocal"),
            ));
        }
        Ok(Self {
            mean,
            reciprocal_std,
        })
    }
}

fn round(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

pub(super) fn floats(
    cx: &mut Context<'_>,
    source: &Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, LoadError> {
    cx.field(name, name, |cx| {
        let (name, (dtype, stored)) = cx.header(source)?;
        Checkpoint::admit_bf16(dtype, &name)?;
        if stored != shape {
            return Err(LoadError::InvalidData {
                name,
                reason: format!("shape {stored:?}, expected {shape:?}"),
            });
        }
        cx.floats(source, shape)
    })
}

pub(super) fn gain<C: Channels>(
    cx: &mut Context<'_>,
    source: &Checkpoint,
    spatial_only: bool,
) -> Result<HostTensor<bf16, m![C]>, LoadError> {
    let shape = [C::LIVE, 1, 1, 1];
    let rank = if spatial_only { 3 } else { 4 };
    let gamma = floats(cx, source, "gamma", &shape[..rank])?;
    Ok(HostTensor::from_vec((0..C::SIZE).map(|channel| {
        bf16::from_f32(gamma.get(channel).copied().unwrap_or(0.0))
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::ErrorKind::{InvalidData, Unsupported};

    #[test]
    fn checks_decoder_geometry_and_latent_statistics_before_loading_weights() {
        let directory = tempfile::tempdir().unwrap();
        let parse = |document| {
            let source = Checkpoint::new(directory.path(), Some(document)).unwrap();
            Config::from_checkpoint(&source)
        };
        let vae = json!({
            "_class_name": "AutoencoderKLWan",
            "base_dim": 96, "z_dim": 16, "dim_mult": [1, 2, 4, 4],
            "num_res_blocks": 2, "attn_scales": [], "dropout": 0.0,
            "temperal_downsample": [false, true, true],
            "latents_mean": vec![0.0; 16], "latents_std": vec![1.0; 16],
        });
        parse(vae.clone()).unwrap();
        parse(json!({"vae": vae})).unwrap();

        for (field, value, kind) in [
            ("z_dim", json!(48), Unsupported),
            (
                "temperal_downsample",
                json!([true, false, true]),
                Unsupported,
            ),
            ("patch_size", json!(2), Unsupported),
            (
                "quantization_config",
                json!({"quant_method": "fp8"}),
                Unsupported,
            ),
            ("latents_mean", json!(vec![0.0; 15]), InvalidData),
            ("latents_std", json!(vec![0.0; 16]), InvalidData),
            // Finite FP32 values can overflow or yield a subnormal BF16 divisor.
            ("latents_mean", json!(vec![3.4e38; 16]), InvalidData),
            ("latents_std", json!(vec![1.0e-39; 16]), InvalidData),
            ("latents_std", json!(vec![1.0e38; 16]), InvalidData),
        ] {
            let mut document = json!({"vae": vae});
            document["vae"][field] = value;
            let error = parse(document).unwrap_err();
            assert_eq!(error.kind(), kind, "{error}");
            assert!(error.to_string().contains(field), "{error}");
        }
    }
}
