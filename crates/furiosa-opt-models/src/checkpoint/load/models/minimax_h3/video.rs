//! [`Load`] implementations for MiniMax H3 video decoder structs.

use crate::Error;
use crate::checkpoint::load::decode::convert;
use crate::checkpoint::load::ops::linear::split;
use crate::checkpoint::load::quantization::round_f32;
use crate::checkpoint::load::{HostReader, RawReader, Target};
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::{Dtype, TensorView};
use furiosa_opt_kernels::functional::activation::SwiGlu;
use furiosa_opt_kernels::functional::normalization::LayerNorm;
use furiosa_opt_kernels::functional::rotary::Rotary;
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::input::{
    BiasLayout as InputBiasLayout, Folded, Layout as InputLayout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::{
    Bf16Rounded, Dense, FinalNorm, Gate, Readout, Scale,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::qkv::{
    BiasLayout as QkvBiasLayout, Fused, WeightLayout as QkvWeightLayout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::{
    AttentionWidth, EPSILON, HeadWidth, Heads, Hidden, Parts, Rotated, VideoDecoder,
    VideoEmbedding, VideoLayer,
};
use furiosa_opt_kernels::modules::attention;
use furiosa_opt_kernels::modules::feedforward::Mlp;
use furiosa_opt_kernels::modules::linear::{Affine, PerHead};
use furiosa_opt_kernels::tensor::memory::{Build, Memory};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::marker::PhantomData;

const CHANNELS: usize = 24;

impl<Embedding: Load, Layers: Load, Norm: Load, Head: Load> Load
    for VideoDecoder<Embedding, Layers, Norm, Head>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[
                ("layers", "decoder.transformer_blocks"),
                ("norm", "decoder.norm_out"),
                ("head", "decoder.proj_out"),
            ],
            Self::build,
        )
    }
}

impl<Input: Load, Registers: Load> Load for VideoEmbedding<Input, Registers> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("registers", "decoder.register_tokens")], Self::build)
    }
}

/// The checkpoint packs the gate and up projections as one.
impl<In, GateUp, Product, Out, C, X> Load
    for Mlp<Dense<In, GateUp, C, X>, SwiGlu, Dense<Product, Out, C, X>>
where
    In: AxisName,
    GateUp: AxisName,
    Product: AxisName,
    Out: AxisName,
    C: M + 'static,
    X: Memory,
    Dense<In, GateUp, C, X>: Load,
    Dense<Product, Out, C, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("up", "fc1"), ("down", "fc2")], |loader| {
            let (up, down) = (loader.child("up"), loader.child("down"));
            Some(Self {
                up: up?,
                activation: SwiGlu,
                down: down?,
            })
        })
    }
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Scale: Load> Load
    for VideoLayer<Attention, FeedForward, Norm, Scale>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let names = &[("output", "to_out"), ("up", "w1"), ("down", "w2")];
        loader.family(names, |l| l.tree(Self::build))
    }
}

// video::input::Folded

impl<C: M + 'static, T, B> Load for Folded<C, T, B>
where
    (T, B): Target<(
        HostReader<bf16, m![{ C }, { InputLayout }]>,
        HostReader<f32, m![{ C }, { InputBiasLayout }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (weight, bias) = l.leaf(folded_readers::<C>)?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

/// The split coefficients of the embedding `embed` applied after the convolution `quant`.
fn folded_parts(quant: &[f32], embed: &[f32]) -> Vec<bf16> {
    let mut parts = vec![bf16::from_f32(0.0); Hidden::SIZE * Parts::SIZE];
    for (row, embedded) in embed.chunks_exact(CHANNELS).enumerate() {
        for input in 0..CHANNELS {
            let product: f64 = (0..CHANNELS)
                .map(|middle| {
                    f64::from(embedded[middle]) * f64::from(quant[middle * CHANNELS + input])
                })
                .sum();
            let (high, low) = split(product as f32);
            let at = row * Parts::SIZE + input;
            (parts[at], parts[at + CHANNELS], parts[at + 2 * CHANNELS]) = (high, high, low);
        }
    }
    parts
}

/// The bias of [`folded_parts`]: the convolution's bias `quant` embedded, plus `offsets`.
fn folded_bias(quant: &[f32], embed: &[f32], offsets: &[f32]) -> Vec<f32> {
    embed
        .chunks_exact(CHANNELS)
        .zip(offsets)
        .map(|(embedded, &offset)| {
            let sum: f64 = (0..CHANNELS)
                .map(|middle| f64::from(embedded[middle]) * f64::from(quant[middle]))
                .sum();
            (sum + f64::from(offset)) as f32
        })
        .collect()
}

fn folded_readers<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, m![{ C }, { InputLayout }]>,
        HostReader<f32, m![{ C }, { InputBiasLayout }]>,
    ),
    Error,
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
    let embedding = embed.clone();
    let weight = Reader::new(move || Ok(folded_parts(&quant.read()?, &embedding.read()?)));
    let bias = Reader::new(move || {
        Ok(folded_bias(
            &quant_bias.read()?,
            &embed.read()?,
            &bias.read()?,
        ))
    });
    Ok((weight.replicated::<C, _>(), bias.replicated::<C, _>()))
}

// video::parameters::Dense

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> Load for Dense<In, Out, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Load,
    Bf16Rounded<C, m![Out], X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                check_shape(l, &[Out::SIZE, In::SIZE])?;
                <X::Tensor<bf16, C, m![Out, In]> as Load>::load(l)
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

// video::parameters::Readout

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> Load for Readout<In, Out, C, X>
where
    Dense<In, Out, C, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| l.field("0", "", Dense::load).map(Self))
    }
}

// video::parameters::Scale

impl<C: M + 'static, X: Memory> Load for Scale<C, X>
where
    Bf16Rounded<C, m![Hidden], X, Gate>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "", Bf16Rounded::load)
                .map(|weight| Self { weight })
        })
    }
}

// video::parameters::FinalNorm

impl<C: M, T, E> Load for FinalNorm<C, T, E>
where
    LayerNorm<T, E, EPSILON>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("norm", "", |l| {
                check_norm_shapes(l)?;
                Ok(Self {
                    norm: LayerNorm::load(l)?,
                    shape: PhantomData,
                })
            })
        })
    }
}

// video::qkv::Fused

impl<C: M + 'static, T, B> Load for Fused<C, T, B>
where
    (T, T, T): Target<(
        HostReader<bf16, QkvWeightLayout>,
        HostReader<bf16, QkvWeightLayout>,
        HostReader<bf16, QkvWeightLayout>,
    )>,
    (B, B, B): Target<(
        HostReader<f32, QkvBiasLayout>,
        HostReader<f32, QkvBiasLayout>,
        HostReader<f32, QkvBiasLayout>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weights =
                children.ask(l.field("weight", "to_qkv.weight", |l| l.leaf(qkv_weights)))?;
            let biases = children.ask(l.field("bias", "to_qkv.bias", |l| l.leaf(qkv_biases)))?;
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

fn qkv_weights(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, QkvWeightLayout>,
        HostReader<bf16, QkvWeightLayout>,
        HostReader<bf16, QkvWeightLayout>,
    ),
    Error,
> {
    let mut part = |part| {
        loader.reader(
            |dtype, stored| {
                let shape = [3 * AttentionWidth::SIZE, Hidden::SIZE];
                if stored != shape {
                    return Err(format!("shape {stored:?}, the leaf holds {shape:?}"));
                }
                match dtype.is_float() {
                    true => Ok(()),
                    false => Err(format!("stored as {dtype}, the leaf holds BF16")),
                }
            },
            move |view| TensorView::packed(split_rows(view, part)),
        )
    };
    Ok((part(0)?, part(1)?, part(2)?))
}

/// The BF16 rows of `part` of the joined query, key and value weight `view`.
fn split_rows(view: &TensorView<'_>, part: usize) -> Vec<u8> {
    let (from, to) = (view.dtype(), Dtype::Bf16);
    let (src_row, dst_row) = (Hidden::SIZE * from.size(), Hidden::SIZE * to.size());
    let mut sources = vec![0; AttentionWidth::SIZE];
    for (source, row) in row_map(part) {
        sources[row] = source;
    }
    let mut rows = vec![0; AttentionWidth::SIZE * dst_row];
    rows.par_chunks_exact_mut(dst_row)
        .zip(sources)
        .for_each(|(dst, source)| {
            convert(dst, &view.data()[source * src_row..][..src_row], from, to);
        });
    rows
}

fn qkv_biases(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f32, QkvBiasLayout>,
        HostReader<f32, QkvBiasLayout>,
        HostReader<f32, QkvBiasLayout>,
    ),
    Error,
> {
    let bias = rounded(loader, &[3 * AttentionWidth::SIZE])?;
    let part = |part| {
        let split = move |bias: Vec<f32>| split_bias(&bias, part);
        bias.clone().map(split).host()
    };
    Ok((part(0), part(1), part(2)))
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

fn check_norm_shapes(loader: &mut Loader<'_>) -> Result<(), Error> {
    loader.field("weight", "weight", |l| check_shape(l, &[Hidden::SIZE]))?;
    loader.field("bias", "bias", |l| check_shape(l, &[Hidden::SIZE]))
}

// Require exact dimensions while leaving absent tensors to the leaf loader.
fn check_shape(loader: &mut Loader<'_>, shape: &[usize]) -> Result<(), Error> {
    match loader.header() {
        Ok((name, (_, stored))) if stored != shape => Err(Error::InvalidData {
            name,
            reason: format!("shape {stored:?}, the leaf holds {shape:?}"),
        }),
        Ok(_) | Err(Error::Missing(_)) => Ok(()),
        Err(error) => Err(error),
    }
}

fn rounded(loader: &mut Loader<'_>, shape: &[usize]) -> Result<RawReader<f32>, Error> {
    let values = loader.floats(shape)?;
    Ok(values.map(|values| values.into_iter().map(round_f32).collect()))
}
