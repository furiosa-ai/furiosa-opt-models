//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for media
//! encoder root structs.

use furiosa_opt_kernels::models::vision_language::gemma4_unified::{
    Embedders, MultimodalEmbedder, VisionEmbedder,
};
use furiosa_opt_kernels::ops::functional::embedding::Factorized;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

// Embedders

impl<Vision: Load, Image: Load, Audio: Load> Load for Embedders<Vision, Image, Audio> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.ignore("language_model");
            let mut children = Children::default();
            let vision_embedder =
                children.ask(l.field("vision_embedder", "vision_embedder", Vision::load))?;
            let embed_vision =
                children.ask(l.field("embed_vision", "embed_vision", Image::load))?;
            let embed_audio = children.ask(l.field("embed_audio", "embed_audio", Audio::load))?;
            let node = match (vision_embedder, embed_vision, embed_audio) {
                (Some(vision_embedder), Some(embed_vision), Some(embed_audio)) => Some(Self {
                    vision_embedder,
                    embed_vision,
                    embed_audio,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

leaves! {
    Embedders<Vision, Image, Audio> {
        vision_embedder: Vision,
        embed_vision: Image,
        embed_audio: Audio,
    }
}

parameters! {
    VisionEmbedder<Wide, Norm, Dense, Position> {
        patch_ln1: Wide,
        patch_dense: Dense,
        patch_ln2: Norm,
        pos_embedding: Factorized<Position>,
        pos_norm: Norm,
    }
}

parameters! {
    MultimodalEmbedder<Norm, Projection> {
        embedding_pre_projection_norm: Norm,
        embedding_projection: Projection,
    }
}
