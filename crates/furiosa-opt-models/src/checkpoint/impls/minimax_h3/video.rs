//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for MiniMax H3 video
//! decoder structs.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::marker::PhantomData;

use furiosa_opt_kernels::models::diffusion::minimax_h3::video::input::{
    BiasLayout as InputBiasLayout, Folded, Layout as InputLayout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::{
    Dense, FinalNorm, Gate, Readout, Scale,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::qkv::{
    BiasLayout as QkvBiasLayout, Fused, WeightLayout as QkvWeightLayout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::{
    AttentionWidth, EPSILON, HeadWidth, Heads, Hidden, Parts, Rotated, VideoDecoder,
    VideoEmbedding, VideoLayer,
};
use furiosa_opt_kernels::modules::attention;
use furiosa_opt_kernels::ops::linear::{Affine, PerHead};
use furiosa_opt_kernels::ops::normalization::LayerNorm;
use furiosa_opt_kernels::ops::rotary::Rotary;
use furiosa_opt_kernels::tensor::form::rounded::Bf16Rounded;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use super::super::form::round_f32;
use super::super::{HostReader, PairTarget, TripleTarget, ready_bytes, ready_vec};
use crate::checkpoint::tensor::convert;
use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};
use crate::tensor::Dtype;

const CHANNELS: usize = 24;

// VideoDecoder

impl<Embedding: Footprint, Layers: Footprint, Norm: Footprint, Head: Footprint> Footprint
    for VideoDecoder<Embedding, Layers, Norm, Head>
{
    const SIZE: usize = Embedding::SIZE + Layers::SIZE + Norm::SIZE + Head::SIZE;
}

impl<Embedding: Load, Layers: Load, Norm: Load, Head: Load> Load
    for VideoDecoder<Embedding, Layers, Norm, Head>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embedding = children.ask(l.field("embedding", "", Embedding::load))?;
            let layers =
                children.ask(l.field("layers", "decoder.transformer_blocks", Layers::load))?;
            let norm = children.ask(l.field("norm", "decoder.norm_out", Norm::load))?;
            let head = children.ask(l.field("head", "decoder.proj_out", Head::load))?;
            let node = match (embedding, layers, norm, head) {
                (Some(embedding), Some(layers), Some(norm), Some(head)) => Some(Self {
                    embedding,
                    layers,
                    norm,
                    head,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Embedding: Transfer, Layers: Transfer, Norm: Transfer, Head: Transfer> Transfer
    for VideoDecoder<Embedding, Layers, Norm, Head>
{
    type In<X: Memory> = VideoDecoder<Embedding::In<X>, Layers::In<X>, Norm::In<X>, Head::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let embedding = path.push("embedding", |p| {
            Embedding::map::<From, To, O>(&from.embedding, op, p)
        })?;
        let layers = path.push("layers", |p| {
            Layers::map::<From, To, O>(&from.layers, op, p)
        })?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let head = path.push("head", |p| Head::map::<From, To, O>(&from.head, op, p))?;
        Ok(VideoDecoder {
            embedding,
            layers,
            norm,
            head,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let embedding = path.push("embedding", |p| {
            Embedding::zip::<Base, Patch, Out, O>(&base.embedding, &patch.embedding, op, p)
        })?;
        let layers = path.push("layers", |p| {
            Layers::zip::<Base, Patch, Out, O>(&base.layers, &patch.layers, op, p)
        })?;
        let norm = path.push("norm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm, &patch.norm, op, p)
        })?;
        let head = path.push("head", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.head, &patch.head, op, p)
        })?;
        Ok(VideoDecoder {
            embedding,
            layers,
            norm,
            head,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("embedding", |p| {
            Embedding::overwrite::<Target, Patch, O>(&mut target.embedding, &patch.embedding, op, p)
        })?;
        path.push("layers", |p| {
            Layers::overwrite::<Target, Patch, O>(&mut target.layers, &patch.layers, op, p)
        })?;
        path.push("norm", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("head", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.head, &patch.head, op, p)
        })
    }
}

// VideoEmbedding

impl<Input: Footprint, Registers: Footprint> Footprint for VideoEmbedding<Input, Registers> {
    const SIZE: usize = Input::SIZE + Registers::SIZE;
}

impl<Input: Load, Registers: Load> Load for VideoEmbedding<Input, Registers> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let input = children.ask(l.field("input", "", Input::load))?;
            let registers =
                children.ask(l.field("registers", "decoder.register_tokens", Registers::load))?;
            let (input, registers) = children.node(input.zip(registers))?;
            Ok(Self { input, registers })
        })
    }
}

impl<Input: Transfer, Registers: Transfer> Transfer for VideoEmbedding<Input, Registers> {
    type In<X: Memory> = VideoEmbedding<Input::In<X>, Registers::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| Input::map::<From, To, O>(&from.input, op, p))?;
        let registers = path.push("registers", |p| {
            Registers::map::<From, To, O>(&from.registers, op, p)
        })?;
        Ok(VideoEmbedding { input, registers })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            Input::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let registers = path.push("registers", |p| {
            Registers::zip::<Base, Patch, Out, O>(&base.registers, &patch.registers, op, p)
        })?;
        Ok(VideoEmbedding { input, registers })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            Input::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("registers", |p| {
            Registers::overwrite::<Target, Patch, O>(&mut target.registers, &patch.registers, op, p)
        })
    }
}

// VideoLayer

impl<Attention: Footprint, FeedForward: Footprint, Norm: Footprint, Scale: Footprint> Footprint
    for VideoLayer<Attention, FeedForward, Norm, Scale>
{
    const SIZE: usize =
        Norm::SIZE + Attention::SIZE + Scale::SIZE + Norm::SIZE + FeedForward::SIZE + Scale::SIZE;
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Scale: Load> Load
    for VideoLayer<Attention, FeedForward, Norm, Scale>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let norm1 = children.ask(l.field("norm1", "norm1", Norm::load))?;
            let attn = children.ask(l.field("attn", "attn", Attention::load))?;
            let scale1 = children.ask(l.field("scale1", "scale1", Scale::load))?;
            let norm2 = children.ask(l.field("norm2", "norm2", Norm::load))?;
            let ff = children.ask(l.field("ff", "ff", FeedForward::load))?;
            let scale2 = children.ask(l.field("scale2", "scale2", Scale::load))?;
            let node = match (norm1, attn, scale1, norm2, ff, scale2) {
                (Some(norm1), Some(attn), Some(scale1), Some(norm2), Some(ff), Some(scale2)) => {
                    Some(Self {
                        norm1,
                        attn,
                        scale1,
                        norm2,
                        ff,
                        scale2,
                    })
                }
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Attention: Transfer, FeedForward: Transfer, Norm: Transfer, Scale: Transfer> Transfer
    for VideoLayer<Attention, FeedForward, Norm, Scale>
{
    type In<X: Memory> =
        VideoLayer<Attention::In<X>, FeedForward::In<X>, Norm::In<X>, Scale::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let norm1 = path.push("norm1", |p| Norm::map::<From, To, O>(&from.norm1, op, p))?;
        let attn = path.push("attn", |p| Attention::map::<From, To, O>(&from.attn, op, p))?;
        let scale1 = path.push("scale1", |p| Scale::map::<From, To, O>(&from.scale1, op, p))?;
        let norm2 = path.push("norm2", |p| Norm::map::<From, To, O>(&from.norm2, op, p))?;
        let ff = path.push("ff", |p| FeedForward::map::<From, To, O>(&from.ff, op, p))?;
        let scale2 = path.push("scale2", |p| Scale::map::<From, To, O>(&from.scale2, op, p))?;
        Ok(VideoLayer {
            norm1,
            attn,
            scale1,
            norm2,
            ff,
            scale2,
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
        let scale1 = path.push("scale1", |p| {
            Scale::zip::<Base, Patch, Out, O>(&base.scale1, &patch.scale1, op, p)
        })?;
        let norm2 = path.push("norm2", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm2, &patch.norm2, op, p)
        })?;
        let ff = path.push("ff", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.ff, &patch.ff, op, p)
        })?;
        let scale2 = path.push("scale2", |p| {
            Scale::zip::<Base, Patch, Out, O>(&base.scale2, &patch.scale2, op, p)
        })?;
        Ok(VideoLayer {
            norm1,
            attn,
            scale1,
            norm2,
            ff,
            scale2,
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
        path.push("scale1", |p| {
            Scale::overwrite::<Target, Patch, O>(&mut target.scale1, &patch.scale1, op, p)
        })?;
        path.push("norm2", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm2, &patch.norm2, op, p)
        })?;
        path.push("ff", |p| {
            FeedForward::overwrite::<Target, Patch, O>(&mut target.ff, &patch.ff, op, p)
        })?;
        path.push("scale2", |p| {
            Scale::overwrite::<Target, Patch, O>(&mut target.scale2, &patch.scale2, op, p)
        })
    }
}

// video::input::Folded

impl<C: M, T: Footprint, B: Footprint> Footprint for Folded<C, T, B> {
    const SIZE: usize = T::SIZE + B::SIZE;
}

impl<C: M + 'static, T, B> Load for Folded<C, T, B>
where
    (T, B): PairTarget<bf16, m![{ C }, { InputLayout }], f32, m![{ C }, { InputBiasLayout }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (weight, bias) = <(T, B)>::from_pair(l, folded_readers::<C>)?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

impl<C: M, T: Transfer, B: Transfer> Transfer for Folded<C, T, B> {
    type In<X: Memory> = Folded<C, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| T::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| B::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Folded {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            T::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            B::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Folded {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

struct Fold {
    quant: Vec<f32>,
    quant_bias: Vec<f32>,
}

impl Fold {
    fn parts(&self, embed: &[f32]) -> Vec<bf16> {
        let mut parts = vec![bf16::from_f32(0.0); Hidden::SIZE * Parts::SIZE];
        for (row, embedded) in embed.chunks_exact(CHANNELS).enumerate() {
            for input in 0..CHANNELS {
                let product: f64 = (0..CHANNELS)
                    .map(|middle| {
                        f64::from(embedded[middle])
                            * f64::from(self.quant[middle * CHANNELS + input])
                    })
                    .sum();
                let [high, low] = split_bf16(product as f32);
                let at = row * Parts::SIZE + input;
                (parts[at], parts[at + CHANNELS], parts[at + 2 * CHANNELS]) = (high, high, low);
            }
        }
        parts
    }

    fn bias(&self, embed: &[f32], offsets: Vec<f32>) -> Vec<f32> {
        embed
            .chunks_exact(CHANNELS)
            .zip(offsets)
            .map(|(embedded, offset)| {
                let sum: f64 = (0..CHANNELS)
                    .map(|middle| f64::from(embedded[middle]) * f64::from(self.quant_bias[middle]))
                    .sum();
                (sum + f64::from(offset)) as f32
            })
            .collect()
    }
}

fn folded_readers<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, m![{ C }, { InputLayout }]>,
        HostReader<f32, m![{ C }, { InputBiasLayout }]>,
    ),
    LoadError,
> {
    let mut children = Children::default();
    let quant = children.ask(loader.field(
        "post_quant_conv.weight",
        "post_quant_conv.weight",
        |l| rounded(l, &[CHANNELS, CHANNELS, 1, 1, 1]),
    ))?;
    let quant_bias = children.ask(loader.field(
        "post_quant_conv.bias",
        "post_quant_conv.bias",
        |l| rounded(l, &[CHANNELS]),
    ))?;
    let embed = children.ask(loader.field(
        "decoder.x_embedder.weight",
        "decoder.x_embedder.weight",
        |l| rounded(l, &[Hidden::SIZE, CHANNELS]),
    ))?;
    let bias = children.ask(loader.field(
        "decoder.x_embedder.bias",
        "decoder.x_embedder.bias",
        |l| rounded(l, &[Hidden::SIZE]),
    ))?;
    let (((quant, quant_bias), embed), bias) =
        children.node(quant.zip(quant_bias).zip(embed).zip(bias))?;
    let fold = Fold { quant, quant_bias };
    let weight = fold.parts(&embed);
    let bias = fold.bias(&embed, bias);
    Ok((
        ready_vec(weight.repeat(C::SIZE)),
        ready_vec(bias.repeat(C::SIZE)),
    ))
}

#[inline]
fn split_bf16(value: f32) -> [bf16; 2] {
    let high = bf16::from_f32(value);
    let low = bf16::from_f32(value - high.to_f32());
    [high, low]
}

// video::parameters::Dense

impl<In: AxisName, Out: AxisName, C: M, T: Footprint, B: Footprint> Footprint
    for Dense<In, Out, C, T, B>
{
    const SIZE: usize = T::SIZE + Bf16Rounded::<C, m![Out], B>::SIZE;
}

impl<In: AxisName, Out: AxisName, C: M, T, B> Load for Dense<In, Out, C, T, B>
where
    T: Load,
    Bf16Rounded<C, m![Out], B>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                if !l.has_layer_slot() {
                    check_shape(l, &[Out::SIZE, In::SIZE])?;
                }
                T::load(l)
            }))?;
            let bias = children.ask(l.field("bias", "bias", Bf16Rounded::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, Out: AxisName, C: M, T: Transfer, B: Transfer> Transfer
    for Dense<In, Out, C, T, B>
{
    type In<X: Memory> = Dense<In, Out, C, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| T::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| {
            Bf16Rounded::<C, m![Out], B>::map::<From, To, O>(&from.bias, op, p)
        })?;
        Ok(Dense {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let weight = path.push("weight", |p| {
            T::zip::<Base, Patch, OutTier, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            Bf16Rounded::<C, m![Out], B>::zip::<Base, Patch, OutTier, O>(
                &base.bias,
                &patch.bias,
                op,
                p,
            )
        })?;
        Ok(Dense {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            Bf16Rounded::<C, m![Out], B>::overwrite::<Target, Patch, O>(
                &mut target.bias,
                &patch.bias,
                op,
                p,
            )
        })
    }
}

// video::parameters::Readout

impl<In: AxisName, Out: AxisName, C: M, T: Footprint, B: Footprint> Footprint
    for Readout<In, Out, C, T, B>
{
    const SIZE: usize = Dense::<In, Out, C, T, B>::SIZE;
}

impl<In: AxisName, Out: AxisName, C: M, T, B> Load for Readout<In, Out, C, T, B>
where
    Dense<In, Out, C, T, B>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Dense::load).map(Self))
    }
}

impl<In: AxisName, Out: AxisName, C: M, T: Transfer, B: Transfer> Transfer
    for Readout<In, Out, C, T, B>
{
    type In<X: Memory> = Readout<In, Out, C, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| {
            Dense::<In, Out, C, T, B>::map::<From, To, O>(&from.0, op, p)
        })
        .map(Readout)
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        path.push("0", |p| {
            Dense::<In, Out, C, T, B>::zip::<Base, Patch, OutTier, O>(&base.0, &patch.0, op, p)
        })
        .map(Readout)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Dense::<In, Out, C, T, B>::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// video::parameters::Scale

impl<C: M, T: Footprint> Footprint for Scale<C, T> {
    const SIZE: usize = Bf16Rounded::<C, m![Hidden], T, Gate>::SIZE;
}

impl<C: M, T> Load for Scale<C, T>
where
    Bf16Rounded<C, m![Hidden], T, Gate>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("weight", "", Bf16Rounded::load)
                .map(|weight| Self { weight })
        })
    }
}

impl<C: M, T: Transfer> Transfer for Scale<C, T> {
    type In<X: Memory> = Scale<C, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Bf16Rounded::<C, m![Hidden], T, Gate>::map::<From, To, O>(&from.weight, op, p)
        })?;
        Ok(Scale { weight })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Bf16Rounded::<C, m![Hidden], T, Gate>::zip::<Base, Patch, Out, O>(
                &base.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        Ok(Scale { weight })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Bf16Rounded::<C, m![Hidden], T, Gate>::overwrite::<Target, Patch, O>(
                &mut target.weight,
                &patch.weight,
                op,
                p,
            )
        })
    }
}

// video::parameters::FinalNorm

impl<C: M, T: Footprint, E: Footprint> Footprint for FinalNorm<C, T, E> {
    const SIZE: usize = T::SIZE + T::SIZE + E::SIZE;
}

impl<C: M, T, E> Load for FinalNorm<C, T, E>
where
    LayerNorm<T, E, EPSILON>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("norm", "", |l| {
                if !l.has_layer_slot() {
                    check_norm_shapes(l)?;
                }
                Ok(Self {
                    norm: LayerNorm::load(l)?,
                    shape: PhantomData,
                })
            })
        })
    }
}

impl<C: M, T: Transfer, E: Transfer> Transfer for FinalNorm<C, T, E> {
    type In<X: Memory> = FinalNorm<C, T::In<X>, E::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let norm = path.push("norm", |p| {
            let weight = p.push("weight", |p| {
                T::map::<From, To, O>(&from.norm.weight, op, p)
            })?;
            let bias = p.push("bias", |p| T::map::<From, To, O>(&from.norm.bias, op, p))?;
            let epsilon = p.push("epsilon", |p| {
                E::map::<From, To, O>(&from.norm.epsilon, op, p)
            })?;
            Ok(LayerNorm::new(weight, bias, epsilon))
        })?;
        Ok(FinalNorm {
            norm,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let norm = path.push("norm", |p| {
            let weight = p.push("weight", |p| {
                T::zip::<Base, Patch, Out, O>(&base.norm.weight, &patch.norm.weight, op, p)
            })?;
            let bias = p.push("bias", |p| {
                T::zip::<Base, Patch, Out, O>(&base.norm.bias, &patch.norm.bias, op, p)
            })?;
            let epsilon = p.push("epsilon", |p| {
                E::zip::<Base, Patch, Out, O>(&base.norm.epsilon, &patch.norm.epsilon, op, p)
            })?;
            Ok(LayerNorm::new(weight, bias, epsilon))
        })?;
        Ok(FinalNorm {
            norm,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("norm", |p| {
            p.push("weight", |p| {
                T::overwrite::<Target, Patch, O>(&mut target.norm.weight, &patch.norm.weight, op, p)
            })?;
            p.push("bias", |p| {
                T::overwrite::<Target, Patch, O>(&mut target.norm.bias, &patch.norm.bias, op, p)
            })?;
            p.push("epsilon", |p| {
                E::overwrite::<Target, Patch, O>(
                    &mut target.norm.epsilon,
                    &patch.norm.epsilon,
                    op,
                    p,
                )
            })
        })
    }
}

// video::qkv::Fused

impl<C: M, T: Footprint, B: Footprint> Footprint for Fused<C, T, B> {
    const SIZE: usize = 3 * (T::SIZE + B::SIZE);
}

impl<C: M + 'static, T, B> Load for Fused<C, T, B>
where
    (T, T, T): TripleTarget<bf16, QkvWeightLayout, bf16, QkvWeightLayout, bf16, QkvWeightLayout>,
    (B, B, B): TripleTarget<f32, QkvBiasLayout, f32, QkvBiasLayout, f32, QkvBiasLayout>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weights = children.ask(l.field("weight", "weight", |l| {
                <(T, T, T)>::from_triple(l, qkv_weights)
            }))?;
            let biases = children
                .ask(l.field("bias", "bias", |l| <(B, B, B)>::from_triple(l, qkv_biases)))?;
            let ((qw, kw, vw), (qb, kb, vb)) = children.node(weights.zip(biases))?;
            Ok(Self {
                projection: attention::Projection {
                    query: PerHead(Affine::new(qw, qb), PhantomData),
                    key: PerHead(Affine::new(kw, kb), PhantomData),
                    value: PerHead(Affine::new(vw, vb), PhantomData),
                },
            })
        })
    }
}

impl<C: M, T: Transfer, B: Transfer> Transfer for Fused<C, T, B> {
    type In<X: Memory> = Fused<C, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let map_part =
            |name: &str,
             part: &'a PerHead<Hidden, AttentionWidth, HeadWidth, C, T::In<From>, B::In<From>>,
             op: &mut O,
             path: &mut Path|
             -> Result<
                PerHead<Hidden, AttentionWidth, HeadWidth, C, T::In<To>, B::In<To>>,
                LoadError,
            > {
                path.push(name, |p| {
                    p.push("0", |p| {
                        let weight =
                            p.push("weight", |p| T::map::<From, To, O>(&part.0.weight, op, p))?;
                        let bias =
                            p.push("bias", |p| B::map::<From, To, O>(&part.0.bias, op, p))?;
                        Ok(PerHead(Affine::new(weight, bias), PhantomData))
                    })
                })
            };
        let projection = path.push("projection", |p| {
            let query = map_part("query", &from.projection.query, op, p)?;
            let key = map_part("key", &from.projection.key, op, p)?;
            let value = map_part("value", &from.projection.value, op, p)?;
            Ok(attention::Projection { query, key, value })
        })?;
        Ok(Fused { projection })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let zip_part = |name: &str,
                        base_part: &'a PerHead<
            Hidden,
            AttentionWidth,
            HeadWidth,
            C,
            T::In<Base>,
            B::In<Base>,
        >,
                        patch_part: &'a PerHead<
            Hidden,
            AttentionWidth,
            HeadWidth,
            C,
            T::In<Patch>,
            B::In<Patch>,
        >,
                        op: &mut O,
                        path: &mut Path|
         -> Result<
            PerHead<Hidden, AttentionWidth, HeadWidth, C, T::In<Out>, B::In<Out>>,
            LoadError,
        > {
            path.push(name, |p| {
                p.push("0", |p| {
                    let weight = p.push("weight", |p| {
                        T::zip::<Base, Patch, Out, O>(
                            &base_part.0.weight,
                            &patch_part.0.weight,
                            op,
                            p,
                        )
                    })?;
                    let bias = p.push("bias", |p| {
                        B::zip::<Base, Patch, Out, O>(&base_part.0.bias, &patch_part.0.bias, op, p)
                    })?;
                    Ok(PerHead(Affine::new(weight, bias), PhantomData))
                })
            })
        };
        let projection = path.push("projection", |p| {
            let query = zip_part(
                "query",
                &base.projection.query,
                &patch.projection.query,
                op,
                p,
            )?;
            let key = zip_part("key", &base.projection.key, &patch.projection.key, op, p)?;
            let value = zip_part(
                "value",
                &base.projection.value,
                &patch.projection.value,
                op,
                p,
            )?;
            Ok(attention::Projection { query, key, value })
        })?;
        Ok(Fused { projection })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        let overwrite_part = |name: &str,
                              target_part: &mut PerHead<
            Hidden,
            AttentionWidth,
            HeadWidth,
            C,
            T::In<Target>,
            B::In<Target>,
        >,
                              patch_part: &'a PerHead<
            Hidden,
            AttentionWidth,
            HeadWidth,
            C,
            T::In<Patch>,
            B::In<Patch>,
        >,
                              op: &mut O,
                              path: &mut Path|
         -> Result<(), LoadError> {
            path.push(name, |p| {
                p.push("0", |p| {
                    p.push("weight", |p| {
                        T::overwrite::<Target, Patch, O>(
                            &mut target_part.0.weight,
                            &patch_part.0.weight,
                            op,
                            p,
                        )
                    })?;
                    p.push("bias", |p| {
                        B::overwrite::<Target, Patch, O>(
                            &mut target_part.0.bias,
                            &patch_part.0.bias,
                            op,
                            p,
                        )
                    })
                })
            })
        };
        path.push("projection", |p| {
            overwrite_part(
                "query",
                &mut target.projection.query,
                &patch.projection.query,
                op,
                p,
            )?;
            overwrite_part(
                "key",
                &mut target.projection.key,
                &patch.projection.key,
                op,
                p,
            )?;
            overwrite_part(
                "value",
                &mut target.projection.value,
                &patch.projection.value,
                op,
                p,
            )
        })
    }
}

fn qkv_weights(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, QkvWeightLayout>,
        HostReader<bf16, QkvWeightLayout>,
        HostReader<bf16, QkvWeightLayout>,
    ),
    LoadError,
> {
    let (name, view) = loader.tensor()?;
    let invalid = |reason: String| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    let shape = [3 * AttentionWidth::SIZE, Hidden::SIZE];
    if view.shape() != shape {
        let stored = view.shape();
        return Err(invalid(format!(
            "shape {stored:?}, the leaf holds {shape:?}"
        )));
    }
    let dtype = view.dtype();
    if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return Err(invalid(format!("stored as {dtype:?}, the leaf holds BF16")));
    }
    let src = view.data();
    let (src_row, dst_row) = (
        Hidden::SIZE * dtype.size(),
        Hidden::SIZE * size_of::<bf16>(),
    );
    let mut parts: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0; AttentionWidth::SIZE * dst_row]);
    parts.par_iter_mut().enumerate().for_each(|(part, dst)| {
        for (from, to) in row_map(part) {
            convert(
                &mut dst[to * dst_row..][..dst_row],
                &src[from * src_row..][..src_row],
                dtype,
                Dtype::BF16,
            );
        }
    });
    let [query, key, value] = parts;
    Ok((
        ready_bytes(name.clone(), query),
        ready_bytes(name.clone(), key),
        ready_bytes(name, value),
    ))
}

fn qkv_biases(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f32, QkvBiasLayout>,
        HostReader<f32, QkvBiasLayout>,
        HostReader<f32, QkvBiasLayout>,
    ),
    LoadError,
> {
    let bias = rounded(loader, &[3 * AttentionWidth::SIZE])?;
    Ok((
        ready_vec(split_bias(&bias, 0)),
        ready_vec(split_bias(&bias, 1)),
        ready_vec(split_bias(&bias, 2)),
    ))
}

// Source row `(head * 3 + part) * 64 + d` becomes `head * 64 + paired(d)` for Q/K; V stays intact.
fn row_map(part: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..Heads::SIZE).flat_map(move |head| {
        (0..HeadWidth::SIZE).map(move |d| {
            let paired = if part == 2 {
                d
            } else {
                Rotary::<HeadWidth, Rotated>::paired(d)
            };
            (
                (head * 3 + part) * HeadWidth::SIZE + d,
                head * HeadWidth::SIZE + paired,
            )
        })
    })
}

fn split_bias(source: &[f32], part: usize) -> Vec<f32> {
    let mut rows = vec![0.0; AttentionWidth::SIZE];
    for (from, to) in row_map(part) {
        rows[to] = source[from];
    }
    rows
}

fn check_norm_shapes(loader: &mut Loader<'_>) -> Result<(), LoadError> {
    loader.field("weight", "weight", |l| check_shape(l, &[Hidden::SIZE]))?;
    loader.field("bias", "bias", |l| check_shape(l, &[Hidden::SIZE]))
}

// Require exact dimensions while leaving absent tensors to the leaf loader.
fn check_shape(loader: &mut Loader<'_>, shape: &[usize]) -> Result<(), LoadError> {
    match loader.header() {
        Ok((name, (_, stored))) if stored != shape => Err(LoadError::InvalidData {
            name,
            reason: format!("shape {stored:?}, the leaf holds {shape:?}"),
        }),
        Ok(_) | Err(LoadError::Missing(_)) => Ok(()),
        Err(error) => Err(error),
    }
}

fn rounded(loader: &mut Loader<'_>, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
    loader
        .floats(shape)
        .map(|values| values.into_iter().map(round_f32).collect())
}
