//! What a published Qwen-Image transformer declares, checked against the size that serves it.

use super::{AXES, BLOCKS, Caption, HEAD, HEADS, Latent};
use crate::models::Family;
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;
use std::io;

/// A published Qwen-Image size, by the hub's parameter count.
pub struct Size<const N: &'static str>;

/// What a Qwen-Image size fixes beyond the transformer every size shares.
pub trait Geometry {
    /// The hub spelling of the size, as `"20B"`.
    const SIZE: &'static str;
}

impl Geometry for Size<"20B"> {
    const SIZE: &'static str = "20B";
}

/// What a Qwen-Image transformer's config declares that its size fixes, and the features it does
/// not serve.
#[derive(Deserialize)]
pub struct Config {
    patch_size: usize,
    in_channels: usize,
    #[serde(default)]
    out_channels: Option<usize>,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    joint_attention_dim: usize,
    #[serde(default)]
    guidance_embeds: bool,
    #[serde(default)]
    axes_dims_rope: Option<Vec<usize>>,
    #[serde(default)]
    zero_cond_t: bool,
    #[serde(default)]
    use_additional_t_cond: bool,
    #[serde(default)]
    use_layer3d_rope: bool,
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
}

/// A config is of a size when it declares the size's values and none of the features of the
/// editing and layered variants. `pooled_projection_dim` is read by no layer, so it is not
/// checked.
impl<const N: &'static str> TryFrom<Config> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
        let patch = 2;
        let channels = Latent::SIZE / (patch * patch);
        let fixed = [
            ("patch_size", config.patch_size, patch),
            ("in_channels", config.in_channels, Latent::SIZE),
            (
                "out_channels",
                config.out_channels.unwrap_or(config.in_channels),
                channels,
            ),
            ("num_layers", config.num_layers, BLOCKS),
            ("attention_head_dim", config.attention_head_dim, HEAD),
            ("num_attention_heads", config.num_attention_heads, HEADS),
            (
                "joint_attention_dim",
                config.joint_attention_dim,
                Caption::SIZE,
            ),
        ];
        if let Some((key, declared, held)) = fixed
            .into_iter()
            .find(|(_, declared, held)| declared != held)
        {
            return Err(invalid(format!(
                "{key}: {declared}, the size {N} holds {held}"
            )));
        }
        let axes = config.axes_dims_rope.unwrap_or_else(|| AXES.into());
        if axes != AXES {
            return Err(invalid(format!(
                "axes_dims_rope: {axes:?}, the size {N} rotates {AXES:?}"
            )));
        }
        let unserved = [
            ("guidance_embeds", config.guidance_embeds),
            ("zero_cond_t", config.zero_cond_t),
            ("use_additional_t_cond", config.use_additional_t_cond),
            ("use_layer3d_rope", config.use_layer3d_rope),
            ("quantization_config", config.quantization_config.is_some()),
        ];
        match unserved.into_iter().find(|(_, declared)| *declared) {
            Some((key, _)) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("{key}: Qwen-Image text to image computes without it"),
            )),
            None => Ok(Size),
        }
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config;
}
