//! [`Load`] implementations for denoiser, embedding, transformer, and text projection wrappers.

use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{
    Model, PairedHead, TiedHeads, WithSpans,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Embeddings;
use furiosa_opt_kernels::models::diffusion::minimax_h3::text::{
    BlockedHeadProjection, DeferredQkv,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    LiveNormalizedQkv, Prefix, RefinerBlock, RefinerStack, Unpositioned,
};
use furiosa_opt_kernels::modules::diffusion::Head;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

impl<E: Load, R: Load, B: Load, H: Load> Load for Model<E, R, B, H> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("refiner", "token_refiner")], Self::build)
    }
}

// TiedHeads

fn head<Modulation: Load, Norm: Load, Projection: Load>(
    loader: &mut Loader<'_>,
    projection: &str,
) -> Result<Head<Modulation, Norm, Projection>, Error> {
    let mut children = Children::default();
    let modulation =
        children.ask(loader.field("modulation", "adaln_proj.linear", Modulation::load))?;
    let norm = children.ask(loader.field("norm", "norm", Norm::load))?;
    let projection = children.ask(loader.field("projection", projection, Projection::load))?;
    children
        .node(modulation.zip(norm).zip(projection))
        .map(|((modulation, norm), projection)| Head {
            modulation,
            norm,
            projection,
        })
}

impl<VM: Load, VN: Load, VP: Load, AM: Load, AN: Load, AP: Load> Load
    for TiedHeads<PairedHead<Head<VM, VN, VP>, Head<AM, AN, AP>>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("final_layer", "final_layer", |l| {
                // Both heads read these checkpoint subtrees at the same physical prefix.
                l.ties(&["adaln_proj.linear", "norm"], |l| {
                    let mut children = Children::default();
                    let video = children.ask(l.field("video", "", |l| head(l, "video_out")))?;
                    let audio = children.ask(l.tied("audio", "", "", |l| head(l, "audio_out")))?;
                    children
                        .node(video.zip(audio))
                        .map(|(video, audio)| Self(PairedHead { video, audio }))
                })
            })
        })
    }
}

impl<M: Load> Load for WithSpans<M> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Text: Load, Video: Load, Audio: Load, Time: Load> Load
    for Embeddings<Text, Video, Audio, Time>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[
                ("text", "condition_proj"),
                ("video", "video_patch_proj"),
                ("audio", "audio_patch_proj"),
                ("time", "time_embedder"),
            ],
            Self::build,
        )
    }
}

impl<M: Load> Load for LiveNormalizedQkv<M> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Blocks: Load, FinalNorm: Load> Load for RefinerStack<Blocks, FinalNorm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for RefinerBlock<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Qkv: Load> Load for Unpositioned<Qkv> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<M: Load> Load for Prefix<M> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Projection: Load, View> Load for BlockedHeadProjection<Projection, View> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Qkv: Load> Load for DeferredQkv<Qkv> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}
