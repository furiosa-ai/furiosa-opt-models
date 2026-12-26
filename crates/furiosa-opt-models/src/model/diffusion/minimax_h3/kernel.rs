//! Stage names for the shared entry; each H3 numerical stage declares its four chips.

pub(super) use crate::model::forward as block;
pub(super) use crate::model::forward as condition;
pub(super) use crate::model::forward as embed;
pub(super) use crate::model::forward as heads;
pub(super) use crate::model::forward as refine;
pub(super) use crate::model::forward as refine_norm;
pub(super) use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::launch::{
    Block, Condition, Embed, EmbeddedTime, Heads, RefinerLayer, RefinerNorm,
};
