//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for denoiser,
//! embedding, transformer, and text projection wrappers.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::marker::PhantomData;

use furiosa_opt_kernels::Named;
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{Model, TiedHeads, WithSpans};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Embeddings;
use furiosa_opt_kernels::models::diffusion::minimax_h3::text::{
    BlockedHeadProjection, DeferredQkv,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    LiveNormalizedQkv, Prefix, RefinerBlock, RefinerStack, Unpositioned, UnrolledRange,
};
use furiosa_opt_kernels::modules::diffusion::PairedHead;
use furiosa_opt_kernels::tensor::mapping::Reshape;

use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};

// Model

impl<E: Footprint, R: Footprint, B: Footprint, H: Footprint> Footprint for Model<E, R, B, H> {
    const SIZE: usize = E::SIZE + R::SIZE + B::SIZE + H::SIZE;
}

impl<E: Load, R: Load, B: Load, H: Load> Load for Model<E, R, B, H> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embeddings = children.ask(l.field("embeddings", "", E::load))?;
            let refiner = children.ask(l.field("refiner", "token_refiner", R::load))?;
            let blocks = children.ask(l.field("blocks", "blocks", B::load))?;
            let heads = children.ask(l.field("heads", "", H::load))?;
            let node = match (embeddings, refiner, blocks, heads) {
                (Some(embeddings), Some(refiner), Some(blocks), Some(heads)) => Some(Self {
                    embeddings,
                    refiner,
                    blocks,
                    heads,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<E: Transfer, R: Transfer, B: Transfer, H: Transfer> Transfer for Model<E, R, B, H> {
    type In<X: Memory> = Model<E::In<X>, R::In<X>, B::In<X>, H::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let embeddings = path.push("embeddings", |p| {
            E::map::<From, To, O>(&from.embeddings, op, p)
        })?;
        let refiner = path.push("refiner", |p| R::map::<From, To, O>(&from.refiner, op, p))?;
        let blocks = path.push("blocks", |p| B::map::<From, To, O>(&from.blocks, op, p))?;
        let heads = path.push("heads", |p| H::map::<From, To, O>(&from.heads, op, p))?;
        Ok(Model {
            embeddings,
            refiner,
            blocks,
            heads,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let embeddings = path.push("embeddings", |p| {
            E::zip::<Base, Patch, Out, O>(&base.embeddings, &patch.embeddings, op, p)
        })?;
        let refiner = path.push("refiner", |p| {
            R::zip::<Base, Patch, Out, O>(&base.refiner, &patch.refiner, op, p)
        })?;
        let blocks = path.push("blocks", |p| {
            B::zip::<Base, Patch, Out, O>(&base.blocks, &patch.blocks, op, p)
        })?;
        let heads = path.push("heads", |p| {
            H::zip::<Base, Patch, Out, O>(&base.heads, &patch.heads, op, p)
        })?;
        Ok(Model {
            embeddings,
            refiner,
            blocks,
            heads,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("embeddings", |p| {
            E::overwrite::<Target, Patch, O>(&mut target.embeddings, &patch.embeddings, op, p)
        })?;
        path.push("refiner", |p| {
            R::overwrite::<Target, Patch, O>(&mut target.refiner, &patch.refiner, op, p)
        })?;
        path.push("blocks", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.blocks, &patch.blocks, op, p)
        })?;
        path.push("heads", |p| {
            H::overwrite::<Target, Patch, O>(&mut target.heads, &patch.heads, op, p)
        })
    }
}

// TiedHeads

impl<T: Footprint> Footprint for TiedHeads<T> {
    const SIZE: usize = T::SIZE;
}

impl<V: Load, A: Load> Load for TiedHeads<Named<"final_layer", PairedHead<V, A>>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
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

impl<T: Transfer> Transfer for TiedHeads<T> {
    type In<X: Memory> = TiedHeads<T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        T::map::<From, To, O>(&from.0, op, path).map(TiedHeads)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        T::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(TiedHeads)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        T::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}

// WithSpans

impl<M: Footprint> Footprint for WithSpans<M> {
    const SIZE: usize = M::SIZE;
}

impl<M: Load> Load for WithSpans<M> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", M::load).map(Self))
    }
}

impl<M: Transfer> Transfer for WithSpans<M> {
    type In<X: Memory> = WithSpans<M::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        M::map::<From, To, O>(&from.0, op, path).map(WithSpans)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        M::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(WithSpans)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        M::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}

// Embeddings

impl<Text: Footprint, Video: Footprint, Audio: Footprint, Time: Footprint> Footprint
    for Embeddings<Text, Video, Audio, Time>
{
    const SIZE: usize = Text::SIZE + Video::SIZE + Audio::SIZE + Time::SIZE;
}

impl<Text: Load, Video: Load, Audio: Load, Time: Load> Load
    for Embeddings<Text, Video, Audio, Time>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let text = children.ask(l.field("text", "condition_proj", Text::load))?;
            let video = children.ask(l.field("video", "video_patch_proj", Video::load))?;
            let audio = children.ask(l.field("audio", "audio_patch_proj", Audio::load))?;
            let time = children.ask(l.field("time", "time_embedder", Time::load))?;
            let node = match (text, video, audio, time) {
                (Some(text), Some(video), Some(audio), Some(time)) => Some(Self {
                    text,
                    video,
                    audio,
                    time,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Text: Transfer, Video: Transfer, Audio: Transfer, Time: Transfer> Transfer
    for Embeddings<Text, Video, Audio, Time>
{
    type In<X: Memory> = Embeddings<Text::In<X>, Video::In<X>, Audio::In<X>, Time::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let text = path.push("text", |p| Text::map::<From, To, O>(&from.text, op, p))?;
        let video = path.push("video", |p| Video::map::<From, To, O>(&from.video, op, p))?;
        let audio = path.push("audio", |p| Audio::map::<From, To, O>(&from.audio, op, p))?;
        let time = path.push("time", |p| Time::map::<From, To, O>(&from.time, op, p))?;
        Ok(Embeddings {
            text,
            video,
            audio,
            time,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let text = path.push("text", |p| {
            Text::zip::<Base, Patch, Out, O>(&base.text, &patch.text, op, p)
        })?;
        let video = path.push("video", |p| {
            Video::zip::<Base, Patch, Out, O>(&base.video, &patch.video, op, p)
        })?;
        let audio = path.push("audio", |p| {
            Audio::zip::<Base, Patch, Out, O>(&base.audio, &patch.audio, op, p)
        })?;
        let time = path.push("time", |p| {
            Time::zip::<Base, Patch, Out, O>(&base.time, &patch.time, op, p)
        })?;
        Ok(Embeddings {
            text,
            video,
            audio,
            time,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("text", |p| {
            Text::overwrite::<Target, Patch, O>(&mut target.text, &patch.text, op, p)
        })?;
        path.push("video", |p| {
            Video::overwrite::<Target, Patch, O>(&mut target.video, &patch.video, op, p)
        })?;
        path.push("audio", |p| {
            Audio::overwrite::<Target, Patch, O>(&mut target.audio, &patch.audio, op, p)
        })?;
        path.push("time", |p| {
            Time::overwrite::<Target, Patch, O>(&mut target.time, &patch.time, op, p)
        })
    }
}

// LiveNormalizedQkv

impl<M: Footprint> Footprint for LiveNormalizedQkv<M> {
    const SIZE: usize = M::SIZE;
}

impl<M: Load> Load for LiveNormalizedQkv<M> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", M::load).map(Self))
    }
}

impl<M: Transfer> Transfer for LiveNormalizedQkv<M> {
    type In<X: Memory> = LiveNormalizedQkv<M::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        M::map::<From, To, O>(&from.0, op, path).map(LiveNormalizedQkv)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        M::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(LiveNormalizedQkv)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        M::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}

// RefinerStack

impl<Blocks: Footprint, FinalNorm: Footprint> Footprint for RefinerStack<Blocks, FinalNorm> {
    const SIZE: usize = Blocks::SIZE + FinalNorm::SIZE;
}

impl<Blocks: Load, FinalNorm: Load> Load for RefinerStack<Blocks, FinalNorm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let blocks = children.ask(l.field("0", "", Blocks::load))?;
            let final_norm = children.ask(l.field("1", "", FinalNorm::load))?;
            children
                .node(blocks.zip(final_norm))
                .map(|(blocks, final_norm)| Self(blocks, final_norm))
        })
    }
}

impl<Blocks: Transfer, FinalNorm: Transfer> Transfer for RefinerStack<Blocks, FinalNorm> {
    type In<X: Memory> = RefinerStack<Blocks::In<X>, FinalNorm::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let blocks = path.push("0", |p| Blocks::map::<From, To, O>(&from.0, op, p))?;
        let final_norm = path.push("1", |p| FinalNorm::map::<From, To, O>(&from.1, op, p))?;
        Ok(RefinerStack(blocks, final_norm))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let blocks = path.push("0", |p| {
            Blocks::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let final_norm = path.push("1", |p| {
            FinalNorm::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        Ok(RefinerStack(blocks, final_norm))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Blocks::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            FinalNorm::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

// RefinerBlock

impl<Attention: Footprint, FeedForward: Footprint, Norm: Footprint, Add: Footprint> Footprint
    for RefinerBlock<Attention, FeedForward, Norm, Add>
{
    const SIZE: usize =
        Norm::SIZE + Attention::SIZE + Add::SIZE + Norm::SIZE + FeedForward::SIZE + Add::SIZE;
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for RefinerBlock<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let norm1 = children.ask(l.field("norm1", "norm1", Norm::load))?;
            let attn = children.ask(l.field("attn", "attn", Attention::load))?;
            let attention_add = children.ask(l.field("attention_add", "", Add::load))?;
            let norm2 = children.ask(l.field("norm2", "norm2", Norm::load))?;
            let mlp = children.ask(l.field("mlp", "mlp", FeedForward::load))?;
            let mlp_add = children.ask(l.field("mlp_add", "", Add::load))?;
            let node = match (norm1, attn, attention_add, norm2, mlp, mlp_add) {
                (
                    Some(norm1),
                    Some(attn),
                    Some(attention_add),
                    Some(norm2),
                    Some(mlp),
                    Some(mlp_add),
                ) => Some(Self {
                    norm1,
                    attn,
                    attention_add,
                    norm2,
                    mlp,
                    mlp_add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Attention: Transfer, FeedForward: Transfer, Norm: Transfer, Add: Transfer> Transfer
    for RefinerBlock<Attention, FeedForward, Norm, Add>
{
    type In<X: Memory> =
        RefinerBlock<Attention::In<X>, FeedForward::In<X>, Norm::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let norm1 = path.push("norm1", |p| Norm::map::<From, To, O>(&from.norm1, op, p))?;
        let attn = path.push("attn", |p| Attention::map::<From, To, O>(&from.attn, op, p))?;
        let attention_add = path.push("attention_add", |p| {
            Add::map::<From, To, O>(&from.attention_add, op, p)
        })?;
        let norm2 = path.push("norm2", |p| Norm::map::<From, To, O>(&from.norm2, op, p))?;
        let mlp = path.push("mlp", |p| FeedForward::map::<From, To, O>(&from.mlp, op, p))?;
        let mlp_add = path.push("mlp_add", |p| Add::map::<From, To, O>(&from.mlp_add, op, p))?;
        Ok(RefinerBlock {
            norm1,
            attn,
            attention_add,
            norm2,
            mlp,
            mlp_add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let norm1 = path.push("norm1", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm1, &patch.norm1, op, p)
        })?;
        let attn = path.push("attn", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.attn, &patch.attn, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.attention_add, &patch.attention_add, op, p)
        })?;
        let norm2 = path.push("norm2", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm2, &patch.norm2, op, p)
        })?;
        let mlp = path.push("mlp", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.mlp, &patch.mlp, op, p)
        })?;
        let mlp_add = path.push("mlp_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.mlp_add, &patch.mlp_add, op, p)
        })?;
        Ok(RefinerBlock {
            norm1,
            attn,
            attention_add,
            norm2,
            mlp,
            mlp_add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("norm1", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm1, &patch.norm1, op, p)
        })?;
        path.push("attn", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.attn, &patch.attn, op, p)
        })?;
        path.push("attention_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.attention_add,
                &patch.attention_add,
                op,
                p,
            )
        })?;
        path.push("norm2", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm2, &patch.norm2, op, p)
        })?;
        path.push("mlp", |p| {
            FeedForward::overwrite::<Target, Patch, O>(&mut target.mlp, &patch.mlp, op, p)
        })?;
        path.push("mlp_add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.mlp_add, &patch.mlp_add, op, p)
        })
    }
}

// Unpositioned

impl<Qkv: Footprint> Footprint for Unpositioned<Qkv> {
    const SIZE: usize = Qkv::SIZE;
}

impl<Qkv: Load> Load for Unpositioned<Qkv> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Qkv::load).map(Self))
    }
}

impl<Qkv: Transfer> Transfer for Unpositioned<Qkv> {
    type In<X: Memory> = Unpositioned<Qkv::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Qkv::map::<From, To, O>(&from.0, op, path).map(Unpositioned)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        Qkv::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(Unpositioned)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        Qkv::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}

// UnrolledRange

impl Footprint for UnrolledRange {
    const SIZE: usize = 0;
}

impl Load for UnrolledRange {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for UnrolledRange {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// Prefix

impl<M: Footprint> Footprint for Prefix<M> {
    const SIZE: usize = M::SIZE;
}

impl<M: Load> Load for Prefix<M> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", M::load).map(Self))
    }
}

impl<M: Transfer> Transfer for Prefix<M> {
    type In<X: Memory> = Prefix<M::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        M::map::<From, To, O>(&from.0, op, path).map(Prefix)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        M::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(Prefix)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        M::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}

// BlockedHeadProjection

impl<Projection: Footprint, View> Footprint for BlockedHeadProjection<Projection, View> {
    const SIZE: usize = Projection::SIZE;
}

impl<Projection: Load, View> Load for BlockedHeadProjection<Projection, View> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("projection", "", Projection::load)
                .map(|projection| Self {
                    projection,
                    reshape: Reshape(PhantomData),
                })
        })
    }
}

impl<Projection: Transfer, View> Transfer for BlockedHeadProjection<Projection, View> {
    type In<X: Memory> = BlockedHeadProjection<Projection::In<X>, View>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let projection = path.push("projection", |p| {
            Projection::map::<From, To, O>(&from.projection, op, p)
        })?;
        Ok(BlockedHeadProjection {
            projection,
            reshape: Reshape(PhantomData),
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let projection = path.push("projection", |p| {
            Projection::zip::<Base, Patch, Out, O>(&base.projection, &patch.projection, op, p)
        })?;
        Ok(BlockedHeadProjection {
            projection,
            reshape: Reshape(PhantomData),
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("projection", |p| {
            Projection::overwrite::<Target, Patch, O>(
                &mut target.projection,
                &patch.projection,
                op,
                p,
            )
        })
    }
}

// DeferredQkv

impl<Qkv: Footprint> Footprint for DeferredQkv<Qkv> {
    const SIZE: usize = Qkv::SIZE;
}

impl<Qkv: Load> Load for DeferredQkv<Qkv> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Qkv::load).map(Self))
    }
}

impl<Qkv: Transfer> Transfer for DeferredQkv<Qkv> {
    type In<X: Memory> = DeferredQkv<Qkv::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Qkv::map::<From, To, O>(&from.0, op, path).map(DeferredQkv)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        Qkv::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, path).map(DeferredQkv)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        Qkv::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, path)
    }
}
