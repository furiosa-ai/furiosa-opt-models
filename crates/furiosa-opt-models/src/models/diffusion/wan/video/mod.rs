//! Wan 2.1's causal video decoder for the 832 × 480, batch-one T2V profile.
//!
//! Each frame is sharded into four horizontal bands. Learned operations and feature history
//! stay on RNGD. The engine runs the borrowed stages in temporal order.

pub use checkpoint::Config;
pub use decoder::{EarlyFrame, Initialize, MiddleFrame, ResidualStage, Stages, State};
pub use geometry::{Geometry, HEIGHT, LATENT_HEIGHT, LATENT_WIDTH, WIDTH};
pub use input::Input;
pub use patches::{FrameOffsets, JoinPatches, LocalPatches, UnpackFrame};
pub use residual::{Cache, Work};

use super::Chips;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::axis::Sixteen as LatentChannels;
use decoder::{GeometryTables, Weights};
use furiosa_opt_std::prelude::*;
use input::Denormalize;

mod attention;
mod checkpoint;
mod convolution;
mod decoder;
mod geometry;
mod input;
mod normalization;
mod patches;
mod residual;

/// Source: https://github.com/huggingface/diffusers/blob/e0118ade2f60234c41bacf40330a7e2f61108849/src/diffusers/models/autoencoders/autoencoder_kl_wan.py
/// Loaded decoder weights and spatial tables on one four-chip RNGD placement.
pub struct Decoder {
    scale: Denormalize,
    weights: Weights,
    geometry: GeometryTables,
}

impl Load<&Checkpoint> for Decoder {
    fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        let config = Config::from_checkpoint(source)
            .map_err(|error| super::located("vae/config.json", error))?;
        if source.config().get("vae").is_some() && context.name().is_empty() {
            context.field("vae", "vae", |cx| {
                Self::load_with_config(cx, source, &config)
            })
        } else {
            Self::load_with_config(context, source, &config)
        }
    }
}

impl Decoder {
    /// Load the decoder at the current scope using this checkpoint's checked VAE config.
    /// Enter the `vae` field first for a merged pipeline checkpoint.
    pub(super) fn load_with_config(
        context: &mut Context<'_>,
        source: &Checkpoint,
        config: &Config,
    ) -> Result<Self, LoadError> {
        if context.device().topology() != Topology::from((Chips::SIZE as u8, 8)) {
            return Err(LoadError::Unsupported {
                name: "vae".into(),
                reason: "the Wan video decoder requires four RNGD chips with eight PEs each".into(),
            });
        }
        let weights = context.checkpoint(source, |cx| {
            cx.ignore("encoder");
            cx.ignore("quant_conv");
            Weights::load(cx, source)
        })?;
        let scale = Denormalize::load(context, config)?;
        let geometry = GeometryTables::load(context)?;
        Ok(Self {
            scale,
            weights,
            geometry,
        })
    }

    /// Borrow the weights and spatial tables needed by each decoder stage.
    pub fn stages(&self) -> Stages<'_> {
        Stages::new(&self.weights, &self.geometry, &self.scale)
    }
}

/// Decoder features stored as a horizontal band of pixels on each chip.
pub type Frame<R, C, D = bf16> = HbmTensor<D, Chips, m![R, C]>;
/// Per-chip output pixels, including trailing tile padding.
pub type OutputBand = geometry::Output;
/// Clamped RGB pixels with a fourth lane for aligned device writes.
pub type RgbFrame = Frame<OutputBand, Rgbx>;

pub const LATENT_CHANNELS: usize = LatentChannels::SIZE;
pub const RGB_CHANNELS: usize = 3;

/// A decoder channel axis with a live prefix and an optional RMS normalization scale.
pub trait Channels: AxisName {
    const LIVE: usize;
    const RMS_SCALE: f32 = 1.0;
}

macro_rules! channels {
    ($name:ident, $live:expr, $allocated:expr $(, $norm_scale:expr)?) => {
        axes![$name = $allocated];

        impl Channels for $name {
            const LIVE: usize = $live;
            $(const RMS_SCALE: f32 = $norm_scale;)?
        }
    };
}

channels!(C16, LATENT_CHANNELS, 128);
channels!(C96, 96, 128, 9.797_959);
channels!(C192, 192, 256, 13.856_406);
channels!(C384, 384, 384, 19.595_919);
channels!(C768, 768, 768);
channels!(Qkv, 1152, 1152);
channels!(Pixel, RGB_CHANNELS, 128);
axes![Rgbx = 4];
