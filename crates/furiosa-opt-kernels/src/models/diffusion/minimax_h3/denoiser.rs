//! The denoiser's single checkpoint-named owner, with separately callable execution stages.
//!
//! Condition projection and the two-layer refiner run once per request. Media/timestep
//! projections, the 50 joint blocks and final heads run each denoising step. Mutable request
//! metadata, refined text and scratch remain outside this tree. The parent pipeline supplies
//! the transformer's physical checkpoint prefix; this owner consumes its whole weight subtree.

use super::{embeddings, transformer};
use crate::modules::diffusion::PairedHead;
use crate::tensor::memory::Hbm;
use furiosa_opt_std::prelude::DeviceSend;

pub use spans::WithSpans;

pub mod launch;
mod spans;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// The default four-chip weight tree, retaining each joint block as its own parameter owner.
pub type Denoiser<Space = Hbm> = Model<
    Embeddings<Space>,
    transformer::Refiner<embeddings::Width, transformer::Attended, transformer::Expanded, Space>,
    [Block<Space>; DEPTH],
    Heads<Space>,
>;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// The same checkpoint-owned projections, also lent to a separately launched embedding stage.
pub type Embeddings<Space = Hbm> = embeddings::Embeddings<
    embeddings::Text<embeddings::Condition, embeddings::Width, embeddings::Chips, Space>,
    embeddings::Input<embeddings::Patch, embeddings::Width, embeddings::Chips, Space>,
    embeddings::Input<embeddings::Latent, embeddings::Width, embeddings::Chips, Space>,
    embeddings::Timesteps<embeddings::Width, embeddings::Time, embeddings::Chips, Space>,
>;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// One ordinary adaptive block; host sequencing borrows each layer from the retained stack.
pub type Block<Space = Hbm> = WithSpans<
    transformer::Block<
        embeddings::Width,
        transformer::Attended,
        transformer::Expanded,
        embeddings::Time,
        Space,
    >,
>;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// Final heads sharing the modulation and norm parameters from the checkpoint.
pub type Heads<Space = Hbm> = TiedHeads<Readout<Space>>;

pub(super) type Readout<Space> = PairedHead<
    embeddings::VideoHead<
        embeddings::Width,
        embeddings::Time,
        embeddings::Patch,
        embeddings::Chips,
        Space,
    >,
    embeddings::AudioHead<
        embeddings::Width,
        embeddings::Time,
        embeddings::Latent,
        embeddings::Chips,
        Space,
    >,
>;

/// Loads the paired head's common weights once while preserving its execution types.
#[derive(Debug, DeviceSend)]
pub struct TiedHeads<T>(pub T);

impl<T> TiedHeads<T> {
    /// The paired head lent to the readout launch.
    pub fn readout(&self) -> &T {
        &self.0
    }
}

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// Owning composition of the stages; all weight names stay relative to the transformer root.
/// Callers borrow the children for separately launched embeddings, blocks and heads from this one
/// weight tree.
#[derive(Debug, DeviceSend)]
pub struct Model<Embeddings, Refiner, Blocks, Heads> {
    pub embeddings: Embeddings,
    pub refiner: Refiner,
    pub blocks: Blocks,
    pub heads: Heads,
}

/// Unit child slot of one Live adaptive block; request tensors and metadata live separately.
pub type BlockState = ();

pub const DEPTH: usize = 50;
