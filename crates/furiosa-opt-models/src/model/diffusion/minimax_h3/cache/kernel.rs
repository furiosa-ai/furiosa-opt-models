//! Stage names for the shared entry, for the separate TeaCache probe and statistics stages.

pub(super) use crate::model::forward as l1;
pub(super) use crate::model::forward as modulate;
pub(super) use crate::model::forward as norm;
pub(super) use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::cache::{
    L1, Modulation, Modulations, Norm, NormTables, Totals,
};
