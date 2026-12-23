//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for media encoder
//! root structs.

use furiosa_opt_kernels::models::vision_language::gemma4_unified::{
    Embedders, MultimodalEmbedder, VisionEmbedder,
};
use furiosa_opt_kernels::ops::embedding::Factorized;
use furiosa_opt_kernels::tensor::memory::Memory;

use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};

// Embedders

impl<Vision: Footprint, Image: Footprint, Audio: Footprint> Footprint
    for Embedders<Vision, Image, Audio>
{
    const SIZE: usize = Vision::SIZE + Image::SIZE + Audio::SIZE;
}

impl<Vision: Load, Image: Load, Audio: Load> Load for Embedders<Vision, Image, Audio> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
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

impl<Vision: Transfer, Image: Transfer, Audio: Transfer> Transfer
    for Embedders<Vision, Image, Audio>
{
    type In<X: Memory> = Embedders<Vision::In<X>, Image::In<X>, Audio::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let vision_embedder = path.push("vision_embedder", |p| {
            Vision::map::<From, To, O>(&from.vision_embedder, op, p)
        })?;
        let embed_vision = path.push("embed_vision", |p| {
            Image::map::<From, To, O>(&from.embed_vision, op, p)
        })?;
        let embed_audio = path.push("embed_audio", |p| {
            Audio::map::<From, To, O>(&from.embed_audio, op, p)
        })?;
        Ok(Embedders {
            vision_embedder,
            embed_vision,
            embed_audio,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let vision_embedder = path.push("vision_embedder", |p| {
            Vision::zip::<Base, Patch, Out, O>(&base.vision_embedder, &patch.vision_embedder, op, p)
        })?;
        let embed_vision = path.push("embed_vision", |p| {
            Image::zip::<Base, Patch, Out, O>(&base.embed_vision, &patch.embed_vision, op, p)
        })?;
        let embed_audio = path.push("embed_audio", |p| {
            Audio::zip::<Base, Patch, Out, O>(&base.embed_audio, &patch.embed_audio, op, p)
        })?;
        Ok(Embedders {
            vision_embedder,
            embed_vision,
            embed_audio,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("vision_embedder", |p| {
            Vision::overwrite::<Target, Patch, O>(
                &mut target.vision_embedder,
                &patch.vision_embedder,
                op,
                p,
            )
        })?;
        path.push("embed_vision", |p| {
            Image::overwrite::<Target, Patch, O>(
                &mut target.embed_vision,
                &patch.embed_vision,
                op,
                p,
            )
        })?;
        path.push("embed_audio", |p| {
            Audio::overwrite::<Target, Patch, O>(&mut target.embed_audio, &patch.embed_audio, op, p)
        })
    }
}

// VisionEmbedder

impl<Wide: Footprint, Norm: Footprint, Dense: Footprint, Position: Footprint> Footprint
    for VisionEmbedder<Wide, Norm, Dense, Position>
{
    const SIZE: usize = Wide::SIZE + Dense::SIZE + Norm::SIZE + Position::SIZE + Norm::SIZE;
}

impl<Wide: Load, Norm: Load, Dense: Load, Position: Load> Load
    for VisionEmbedder<Wide, Norm, Dense, Position>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let patch_ln1 = children.ask(l.field("patch_ln1", "patch_ln1", Wide::load))?;
            let patch_dense = children.ask(l.field("patch_dense", "patch_dense", Dense::load))?;
            let patch_ln2 = children.ask(l.field("patch_ln2", "patch_ln2", Norm::load))?;
            let pos_embedding = children.ask(l.field("pos_embedding", "pos_embedding", |l| {
                l.field("table", "", Position::load)
                    .map(|table| Factorized { table })
            }))?;
            let pos_norm = children.ask(l.field("pos_norm", "pos_norm", Norm::load))?;
            let node = match (patch_ln1, patch_dense, patch_ln2, pos_embedding, pos_norm) {
                (
                    Some(patch_ln1),
                    Some(patch_dense),
                    Some(patch_ln2),
                    Some(pos_embedding),
                    Some(pos_norm),
                ) => Some(Self {
                    patch_ln1,
                    patch_dense,
                    patch_ln2,
                    pos_embedding,
                    pos_norm,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Wide: Transfer, Norm: Transfer, Dense: Transfer, Position: Transfer> Transfer
    for VisionEmbedder<Wide, Norm, Dense, Position>
{
    type In<X: Memory> = VisionEmbedder<Wide::In<X>, Norm::In<X>, Dense::In<X>, Position::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let patch_ln1 = path.push("patch_ln1", |p| {
            Wide::map::<From, To, O>(&from.patch_ln1, op, p)
        })?;
        let patch_dense = path.push("patch_dense", |p| {
            Dense::map::<From, To, O>(&from.patch_dense, op, p)
        })?;
        let patch_ln2 = path.push("patch_ln2", |p| {
            Norm::map::<From, To, O>(&from.patch_ln2, op, p)
        })?;
        let pos_embedding = path
            .push("pos_embedding", |p| {
                p.push("table", |p| {
                    Position::map::<From, To, O>(&from.pos_embedding.table, op, p)
                })
            })
            .map(|table| Factorized { table })?;
        let pos_norm = path.push("pos_norm", |p| {
            Norm::map::<From, To, O>(&from.pos_norm, op, p)
        })?;
        Ok(VisionEmbedder {
            patch_ln1,
            patch_dense,
            patch_ln2,
            pos_embedding,
            pos_norm,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let patch_ln1 = path.push("patch_ln1", |p| {
            Wide::zip::<Base, Patch, Out, O>(&base.patch_ln1, &patch.patch_ln1, op, p)
        })?;
        let patch_dense = path.push("patch_dense", |p| {
            Dense::zip::<Base, Patch, Out, O>(&base.patch_dense, &patch.patch_dense, op, p)
        })?;
        let patch_ln2 = path.push("patch_ln2", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.patch_ln2, &patch.patch_ln2, op, p)
        })?;
        let pos_embedding = path
            .push("pos_embedding", |p| {
                p.push("table", |p| {
                    Position::zip::<Base, Patch, Out, O>(
                        &base.pos_embedding.table,
                        &patch.pos_embedding.table,
                        op,
                        p,
                    )
                })
            })
            .map(|table| Factorized { table })?;
        let pos_norm = path.push("pos_norm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.pos_norm, &patch.pos_norm, op, p)
        })?;
        Ok(VisionEmbedder {
            patch_ln1,
            patch_dense,
            patch_ln2,
            pos_embedding,
            pos_norm,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("patch_ln1", |p| {
            Wide::overwrite::<Target, Patch, O>(&mut target.patch_ln1, &patch.patch_ln1, op, p)
        })?;
        path.push("patch_dense", |p| {
            Dense::overwrite::<Target, Patch, O>(&mut target.patch_dense, &patch.patch_dense, op, p)
        })?;
        path.push("patch_ln2", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.patch_ln2, &patch.patch_ln2, op, p)
        })?;
        path.push("pos_embedding", |p| {
            p.push("table", |p| {
                Position::overwrite::<Target, Patch, O>(
                    &mut target.pos_embedding.table,
                    &patch.pos_embedding.table,
                    op,
                    p,
                )
            })
        })?;
        path.push("pos_norm", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.pos_norm, &patch.pos_norm, op, p)
        })
    }
}

// MultimodalEmbedder

impl<Norm: Footprint, Projection: Footprint> Footprint for MultimodalEmbedder<Norm, Projection> {
    const SIZE: usize = Norm::SIZE + Projection::SIZE;
}

impl<Norm: Load, Projection: Load> Load for MultimodalEmbedder<Norm, Projection> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embedding_pre_projection_norm = children.ask(l.field(
                "embedding_pre_projection_norm",
                "embedding_pre_projection_norm",
                Norm::load,
            ))?;
            let embedding_projection = children.ask(l.field(
                "embedding_projection",
                "embedding_projection",
                Projection::load,
            ))?;
            children
                .node(embedding_pre_projection_norm.zip(embedding_projection))
                .map(
                    |(embedding_pre_projection_norm, embedding_projection)| Self {
                        embedding_pre_projection_norm,
                        embedding_projection,
                    },
                )
        })
    }
}

impl<Norm: Transfer, Projection: Transfer> Transfer for MultimodalEmbedder<Norm, Projection> {
    type In<X: Memory> = MultimodalEmbedder<Norm::In<X>, Projection::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let embedding_pre_projection_norm = path.push("embedding_pre_projection_norm", |p| {
            Norm::map::<From, To, O>(&from.embedding_pre_projection_norm, op, p)
        })?;
        let embedding_projection = path.push("embedding_projection", |p| {
            Projection::map::<From, To, O>(&from.embedding_projection, op, p)
        })?;
        Ok(MultimodalEmbedder {
            embedding_pre_projection_norm,
            embedding_projection,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let embedding_pre_projection_norm = path.push("embedding_pre_projection_norm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.embedding_pre_projection_norm,
                &patch.embedding_pre_projection_norm,
                op,
                p,
            )
        })?;
        let embedding_projection = path.push("embedding_projection", |p| {
            Projection::zip::<Base, Patch, Out, O>(
                &base.embedding_projection,
                &patch.embedding_projection,
                op,
                p,
            )
        })?;
        Ok(MultimodalEmbedder {
            embedding_pre_projection_norm,
            embedding_projection,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("embedding_pre_projection_norm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.embedding_pre_projection_norm,
                &patch.embedding_pre_projection_norm,
                op,
                p,
            )
        })?;
        path.push("embedding_projection", |p| {
            Projection::overwrite::<Target, Patch, O>(
                &mut target.embedding_projection,
                &patch.embedding_projection,
                op,
                p,
            )
        })
    }
}
