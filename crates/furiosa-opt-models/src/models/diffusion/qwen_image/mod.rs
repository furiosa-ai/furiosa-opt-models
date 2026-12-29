//! Qwen-Image, text to image: sixty dual-stream blocks over a [`Size`] on two chips, and the
//! decoder of its latents.
//!
//! - [`config`] checks what a published transformer declares against the size, and what the
//!   autoencoder does.
//! - [`weights`] holds the checkpoint's tensors, each chip its share, the head features in the
//!   order the rotation pairs them.
//! - [`host`] prepares what depends on the request alone: rotation tables and the modulation of
//!   every block at every step.
//! - [`block`] computes the input projections, one block and the velocity head on the device.
//! - [`denoiser`] places a request on the device and runs the steps over it.
//! - [`autoencoder`] decodes the last latents to an image.
//!
//! Source: <https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/transformer_qwenimage.py>

use crate::tensor::parallel::{Parallel, Parallelism, Part};
use furiosa_opt_std::prelude::*;

pub use config::{Autoencoder, Config, Geometry, Size};

pub mod autoencoder;
pub mod block;
pub mod config;
pub mod denoiser;
pub mod host;
pub mod weights;

/// Placement of the transformer: each chip attends half of the heads over every row, and computes
/// everything else over half of the rows.
pub type Placement = Parallel<CHIPS>;

/// Chip coordinates of every device tensor.
pub type Chips = <Placement as Parallelism>::Chip;

/// Chips of the placement.
pub const CHIPS: usize = 2;

axes![
    // Features of a packed 2×2 latent patch: `in_channels`.
    Latent = 64,
    // Features of a text encoder token: `joint_attention_dim`.
    Caption = 3584,
    // `num_attention_heads * attention_head_dim`.
    Hidden = 3072,
    // Velocity of a patch, then zeros: a projection's outputs come in multiples of 128.
    Velocity = 128,
    // Features of every head side by side, as many as the hidden ones.
    Attention = 3072,
    // Features of the embedded timestep, as many as the hidden ones.
    Timestep = 3072,
    // Feed-forward width, four times the hidden one.
    Inner = 12288,
    // Shift, scale and gate of the attention, then of the feed-forward.
    Modulated = 18432,
    // Scale, then shift, of the final norm.
    Readout = 6144,
    // Sinusoid features of a timestep.
    Sinusoid = 256,
];

/// A chip's heads, side by side.
pub type Attended = Part<Attention, CHIPS>;

/// Attention heads: `num_attention_heads`.
pub const HEADS: usize = 24;

/// Features of a head: `attention_head_dim`.
pub const HEAD: usize = Hidden::SIZE / HEADS;

/// Dual-stream blocks: `num_layers`.
pub const BLOCKS: usize = 60;

/// Features of a head the frame, row and column coordinates rotate: `axes_dims_rope`.
pub const AXES: [usize; 3] = [16, 56, 56];

/// FP32 bits of the epsilon every norm of the transformer adds.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;
