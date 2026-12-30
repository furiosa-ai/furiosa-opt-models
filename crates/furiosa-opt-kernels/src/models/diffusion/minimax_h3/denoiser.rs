//! The denoiser's single checkpoint-named owner, with separately callable execution stages.
//!
//! Condition projection and the two-layer refiner run once per request. Media/timestep
//! projections, the 50 joint blocks and final heads run each denoising step. Mutable request
//! metadata, refined text and scratch remain outside this tree. The parent pipeline supplies
//! the transformer's physical checkpoint prefix; this owner consumes its whole weight subtree.

use super::{block::BlockWeights, embeddings, transformer};
use crate::Module;
use crate::tensor::memory::{Dram, Transfer};
use furiosa_opt_std::prelude::{Device, DeviceSend};

pub mod launch;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// The default four-chip weight tree. Each joint block owns its parameters once, in the layouts its
/// launches read, and lends the first block's to a step cache's probe.
pub type Denoiser<X = Dram> = Model<
    Embeddings<X>,
    transformer::Refiner<embeddings::Width, transformer::Attended, transformer::Expanded, X>,
    [BlockWeights<X>; DEPTH],
    Heads<X>,
>;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// The same checkpoint-owned projections, also lent to a separately launched embedding stage.
pub type Embeddings<X = Dram> = embeddings::Embeddings<
    embeddings::Text<embeddings::Condition, embeddings::Width, embeddings::Chips, X>,
    embeddings::Input<embeddings::Patch, embeddings::Width, embeddings::Chips, X>,
    embeddings::Input<embeddings::Latent, embeddings::Width, embeddings::Chips, X>,
    embeddings::Timesteps<embeddings::Width, embeddings::Time, embeddings::Chips, X>,
>;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// Final heads sharing the modulation and norm parameters from the checkpoint.
pub type Heads<X = Dram> = TiedHeads<Readout<X>>;

pub(super) type Readout<X> = PairedHead<
    embeddings::VideoHead<
        embeddings::Width,
        embeddings::Time,
        embeddings::Patch,
        embeddings::Chips,
        X,
    >,
    embeddings::AudioHead<
        embeddings::Width,
        embeddings::Time,
        embeddings::Latent,
        embeddings::Chips,
        X,
    >,
>;

/// Loads the paired head's common weights once while preserving its execution types.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct TiedHeads<T>(pub T);

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// Owning composition of the stages; all weight names stay relative to the transformer root.
/// Callers borrow the children for separately launched embeddings, blocks and heads from this one
/// weight tree.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Model<Embeddings, Refiner, Blocks, Heads> {
    #[transfer(flatten)]
    pub embeddings: Embeddings,
    pub refiner: Refiner,
    pub blocks: Blocks,
    #[transfer(flatten)]
    pub heads: Heads,
}

pub const DEPTH: usize = 50;

/// Applies independent video and audio heads using the same condition.
#[derive(DeviceSend, Transfer)]
pub struct PairedHead<Video, Audio> {
    pub video: Video,
    pub audio: Audio,
}

impl<X, Y, E, V, A, Video, Audio> Module<(&(X, Y), &E)> for PairedHead<Video, Audio>
where
    Video: for<'a, 'b> Module<(&'a X, &'b E), Output = V>,
    Audio: for<'a, 'b> Module<(&'a Y, &'b E), Output = A>,
{
    type Output = (V, A);

    fn forward(
        &self,
        device: &mut Device,
        ((video, audio), condition): (&(X, Y), &E),
    ) -> Self::Output {
        let video = self.video.forward(&mut *device, (video, condition));
        let audio = self.audio.forward(device, (audio, condition));
        (video, audio)
    }
}
