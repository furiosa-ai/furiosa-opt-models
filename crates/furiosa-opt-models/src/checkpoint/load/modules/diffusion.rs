//! [`Load`] implementations for the modulated layers of diffusion transformers.

use crate::Error;
use crate::checkpoint::{Load, Loader};
use furiosa_opt_kernels::modules::diffusion::Adaptive;

// --8<-- [start:load]
impl<
    Modulation: Load,
    Attention: Load,
    FeedForward: Load,
    Norm: Load,
    Gate: Load,
    FeedForwardNorm: Load,
> Load for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(
            &[
                ("modulation", "adaln_proj.linear"),
                ("attention", "attn"),
                ("feedforward", "mlp"),
                ("norm", "norm1"),
                ("feedforward_norm", "norm2"),
            ],
            Self::build,
        )
    }
}
// --8<-- [end:load]
