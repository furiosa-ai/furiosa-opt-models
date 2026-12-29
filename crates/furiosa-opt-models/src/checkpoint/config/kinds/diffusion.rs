//! Hugging Face / Diffusers configuration schemas and [`Family`] implementations for diffusion
//! model families.

pub(crate) mod autoencoder {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::diffusion::autoencoder_kl::{Geometry, Size};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    const PIXELS: usize = 3;
    const LATENTS: usize = 4;
    const LEVELS: [usize; 4] = [128, 256, 512, 512];
    const LAYERS: usize = 2;
    const GROUPS: usize = 32;

    /// What a KL autoencoder's config declares that its size fixes, and the features the encoder
    /// and decoder do not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        sample_size: usize,
        in_channels: usize,
        out_channels: usize,
        latent_channels: usize,
        block_out_channels: Vec<usize>,
        layers_per_block: usize,
        norm_num_groups: usize,
        act_fn: String,
        down_block_types: Vec<String>,
        up_block_types: Vec<String>,
        #[serde(default)]
        mid_block_add_attention: Option<bool>,
        #[serde(default)]
        use_quant_conv: Option<bool>,
        #[serde(default)]
        use_post_quant_conv: Option<bool>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, Diffusers' defaults standing
        /// for the keys it omits, and none of the features the encoder and decoder do not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let fixed = [
                (
                    "sample_size",
                    config.sample_size,
                    <Self as Geometry>::Height::SIZE,
                ),
                ("in_channels", config.in_channels, PIXELS),
                ("out_channels", config.out_channels, PIXELS),
                ("latent_channels", config.latent_channels, LATENTS),
                ("layers_per_block", config.layers_per_block, LAYERS),
                ("norm_num_groups", config.norm_num_groups, GROUPS),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            if config.block_out_channels != LEVELS {
                return Err(invalid(format!(
                    "block_out_channels: {:?}, the size {N} holds {LEVELS:?}",
                    config.block_out_channels
                )));
            }
            let projections = [
                ("use_quant_conv", config.use_quant_conv, "moment"),
                ("use_post_quant_conv", config.use_post_quant_conv, "latent"),
            ];
            if let Some((key, _, projection)) = projections
                .into_iter()
                .find(|(_, declared, _)| *declared == Some(false))
            {
                return Err(invalid(format!(
                    "{key}: false, the size {N} holds the {projection} projection"
                )));
            }
            let plain = |types: &[String], block: &str| {
                types.len() == LEVELS.len() && types.iter().all(|declared| declared == block)
            };
            let served = [
                (
                    matches!(config.act_fn.as_str(), "silu" | "swish"),
                    "act_fn: the encoder and decoder activate by SiLU",
                ),
                (
                    plain(&config.down_block_types, "DownEncoderBlock2D"),
                    "down_block_types: every encoder level is a DownEncoderBlock2D",
                ),
                (
                    plain(&config.up_block_types, "UpDecoderBlock2D"),
                    "up_block_types: every decoder level is an UpDecoderBlock2D",
                ),
                (
                    config.mid_block_add_attention != Some(false),
                    "mid_block_add_attention: both middle blocks attend",
                ),
            ];
            match served.into_iter().find(|(served, _)| !served) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }
}

pub(crate) mod dit {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::diffusion::dit::{Classes, Heads, Size, Width};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    type Hidden = Width<1152>;

    const LAYERS: usize = 28;
    const IN_CHANNELS: usize = 4;
    const OUT_CHANNELS: usize = 8;
    const SAMPLE_SIZE: usize = 32;
    const PATCH_SIZE: usize = 2;
    const EPSILON: usize = 1e-5_f32.to_bits() as usize;

    /// What a class-conditioned image transformer's config declares that the size fixes, and the
    /// features the size does not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        num_attention_heads: usize,
        attention_head_dim: usize,
        num_layers: usize,
        in_channels: usize,
        #[serde(default)]
        out_channels: Option<usize>,
        sample_size: usize,
        patch_size: usize,
        num_embeds_ada_norm: usize,
        #[serde(default)]
        interpolation_scale: Option<f64>,
        #[serde(default)]
        norm_eps: Option<f64>,
        norm_type: String,
        activation_fn: String,
        norm_elementwise_affine: bool,
        attention_bias: bool,
        #[serde(default)]
        only_cross_attention: bool,
        #[serde(default)]
        double_self_attention: bool,
        #[serde(default)]
        use_linear_projection: bool,
        #[serde(default)]
        cross_attention_dim: Option<usize>,
        #[serde(default)]
        num_vector_embeds: Option<usize>,
    }

    /// A config is of the XL-2-256 size when it declares the size's values, Diffusers' defaults
    /// standing for the keys it omits, and none of the features the size does not serve.
    impl TryFrom<Config> for Size<"XL-2-256"> {
        type Error = io::Error;

        fn try_from(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let fixed = [
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    Heads::SIZE,
                ),
                (
                    "attention_head_dim",
                    config.attention_head_dim,
                    Hidden::SIZE / Heads::SIZE,
                ),
                ("num_layers", config.num_layers, LAYERS),
                ("in_channels", config.in_channels, IN_CHANNELS),
                (
                    "out_channels",
                    config.out_channels.unwrap_or(config.in_channels),
                    OUT_CHANNELS,
                ),
                ("sample_size", config.sample_size, SAMPLE_SIZE),
                ("patch_size", config.patch_size, PATCH_SIZE),
                (
                    "num_embeds_ada_norm",
                    config.num_embeds_ada_norm,
                    Classes::SIZE - 1,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size XL-2-256 holds {held}"
                )));
            }
            // Diffusers scales the positions of a sample of 64 rows or fewer by one.
            let scale = config.interpolation_scale.unwrap_or(1.0);
            if scale != 1.0 {
                return Err(invalid(format!(
                    "interpolation_scale: {scale}, the size XL-2-256 holds 1"
                )));
            }
            let epsilon = config.norm_eps.unwrap_or(1e-5);
            if (epsilon as f32).to_bits() as usize != EPSILON {
                return Err(invalid(format!(
                    "norm_eps: {epsilon}, another than the size's"
                )));
            }
            let served = [
                (
                    config.norm_type == "ada_norm_zero",
                    "norm_type: DiT modulates its norms by the time and class embedding",
                ),
                (
                    config.activation_fn == "gelu-approximate",
                    "activation_fn: DiT's feed-forward is tanh-approximated GELU",
                ),
                (
                    !config.norm_elementwise_affine,
                    "norm_elementwise_affine: DiT's norms hold no weights",
                ),
                (
                    config.attention_bias,
                    "attention_bias: DiT projects with biases",
                ),
                (
                    !config.only_cross_attention,
                    "only_cross_attention: DiT attends to its own rows",
                ),
                (
                    !config.double_self_attention,
                    "double_self_attention: DiT attends once a layer",
                ),
                (
                    !config.use_linear_projection,
                    "use_linear_projection: DiT embeds patches",
                ),
                (
                    config.cross_attention_dim.is_none(),
                    "cross_attention_dim: DiT attends to no condition rows",
                ),
                (
                    config.num_vector_embeds.is_none(),
                    "num_vector_embeds: DiT predicts continuous latents",
                ),
            ];
            match served.into_iter().find(|(served, _)| !served) {
                Some((_, reason)) => Err(unsupported(reason)),
                None => Ok(Size),
            }
        }
    }

    impl Family for Size<"XL-2-256"> {
        type Hf = Config;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }
}

pub(crate) mod flux {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::diffusion::flux::{Geometry, Guidance, Size, Width};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    type Latent = Width<64>;
    type Joint = Width<4096>;
    type Pooled = Width<768>;
    type Heads = Width<24>;
    type Head = Width<128>;

    const LAYERS: usize = 19;
    const SINGLE_LAYERS: usize = 38;
    const AXES: [usize; 3] = [16, 56, 56];

    /// What a FLUX.1 transformer's config declares that its size fixes, and the features FLUX.1
    /// does not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        patch_size: usize,
        in_channels: usize,
        #[serde(default)]
        out_channels: Option<usize>,
        num_layers: usize,
        num_single_layers: usize,
        attention_head_dim: usize,
        num_attention_heads: usize,
        joint_attention_dim: usize,
        pooled_projection_dim: usize,
        guidance_embeds: bool,
        #[serde(default)]
        axes_dims_rope: Option<Vec<usize>>,
        #[serde(default)]
        quantization_config: Option<serde_json::Value>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;

        /// A config is of a size when it declares the size's values, Diffusers' defaults standing
        /// for the keys it omits, and none of the features FLUX.1 does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let fixed = [
                ("patch_size", config.patch_size, 1),
                ("in_channels", config.in_channels, Latent::SIZE),
                (
                    "out_channels",
                    config.out_channels.unwrap_or(config.in_channels),
                    Latent::SIZE,
                ),
                ("num_layers", config.num_layers, LAYERS),
                ("num_single_layers", config.num_single_layers, SINGLE_LAYERS),
                ("attention_head_dim", config.attention_head_dim, Head::SIZE),
                (
                    "num_attention_heads",
                    config.num_attention_heads,
                    Heads::SIZE,
                ),
                (
                    "joint_attention_dim",
                    config.joint_attention_dim,
                    Joint::SIZE,
                ),
                (
                    "pooled_projection_dim",
                    config.pooled_projection_dim,
                    Pooled::SIZE,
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
            let guidance = <<Self as Geometry>::Guidance as Guidance>::PRESENT;
            if config.guidance_embeds != guidance {
                return Err(invalid(format!(
                    "guidance_embeds: {}, the size {N} embeds guidance: {guidance}",
                    config.guidance_embeds
                )));
            }
            match config.quantization_config {
                Some(_) => Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "quantization_config: FLUX.1 computes on BF16 weights",
                )),
                None => Ok(Size),
            }
        }
    }
}
