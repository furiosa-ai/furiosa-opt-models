//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! denoiser, embedding, transformer, and text projection wrappers.

use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{Model, TiedHeads, WithSpans};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Embeddings;
use furiosa_opt_kernels::models::diffusion::minimax_h3::text::{
    BlockedHeadProjection, DeferredQkv,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    LiveNormalizedQkv, Prefix, RefinerBlock, RefinerStack, Unpositioned, UnrolledRange,
};
use furiosa_opt_kernels::modules::diffusion::PairedHead;
use furiosa_opt_kernels::modules::generic::Named;
use furiosa_opt_kernels::tensor::mapping::Reshape;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

parameters! {
    Model<E, R, B, H> {
        embeddings: E = "",
        refiner: R = "token_refiner",
        blocks: B,
        heads: H = "",
    }
}

// TiedHeads

impl<V: Load, A: Load> Load for TiedHeads<Named<"final_layer", PairedHead<V, A>>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("final_layer", "final_layer", |l| {
                // Both heads read these checkpoint subtrees at the same physical prefix.
                l.ties(&["adaln_proj.linear", "norm"], |l| {
                    let mut children = Children::default();
                    let video = children.ask(l.field("video", "", V::load))?;
                    let audio = children.ask(l.tied("audio", "", "", A::load))?;
                    children
                        .node(video.zip(audio))
                        .map(|(video, audio)| Self(Named(PairedHead { video, audio })))
                })
            })
        })
    }
}

leaves! {
    TiedHeads<T> { 0 as "": T }
}

parameters! {
    WithSpans<M> { 0 as "": M = "" }
}

parameters! {
    Embeddings<Text, Video, Audio, Time> {
        text: Text = "condition_proj",
        video: Video = "video_patch_proj",
        audio: Audio = "audio_patch_proj",
        time: Time = "time_embedder",
    }
}

parameters! {
    LiveNormalizedQkv<M> { 0 as "": M = "" }
}

parameters! {
    RefinerStack<Blocks, FinalNorm> { 0: Blocks = "", 1: FinalNorm = "" }
}

parameters! {
    RefinerBlock<Attention, FeedForward, Norm, Add> {
        norm1: Norm,
        attn: Attention,
        attention_add: Add = "",
        norm2: Norm,
        mlp: FeedForward,
        mlp_add: Add = "",
    }
}

parameters! {
    Unpositioned<Qkv> { 0 as "": Qkv = "" }
}

parameters! {
    UnrolledRange => Self,
}

parameters! {
    Prefix<M> { 0 as "": M = "" }
}

parameters! {
    [Projection; View] BlockedHeadProjection<Projection, View>;
    In<X> = BlockedHeadProjection<Projection::In<X>, View>;
    { projection: Projection = ""; reshape: Reshape::new() }
}

parameters! {
    DeferredQkv<Qkv> { 0 as "": Qkv = "" }
}
