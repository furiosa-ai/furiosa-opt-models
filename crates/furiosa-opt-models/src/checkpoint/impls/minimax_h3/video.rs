//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! MiniMax H3 video decoder structs.

use furiosa_opt_kernels::tensor::memory::{Hbm, Layered, Memory, StackedTensor};
use std::marker::PhantomData;
use std::sync::Arc;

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
use furiosa_opt_kernels::ops::functional::linear::{Affine, PerHead};
use furiosa_opt_kernels::ops::functional::normalization::LayerNorm;
use furiosa_opt_kernels::ops::functional::rotary::Rotary;
use furiosa_opt_kernels::tensor::quant::rounded::Bf16Rounded;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use super::super::modules::attention_ffn::Segments;
use super::super::quant::round_f32;
use super::super::{
    HostReader, RawReader, Target, host_vec, load_pair, load_triple, mapped, replicated,
};
use crate::Error;
use crate::checkpoint::decode::convert;
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::tensor::{Dtype, TensorView};

const CHANNELS: usize = 24;

parameters! {
    VideoDecoder<Embedding, Layers, Norm, Head> {
        embedding: Embedding = "",
        layers: Layers = "decoder.transformer_blocks",
        norm: Norm = "decoder.norm_out",
        head: Head = "decoder.proj_out",
    }
}

parameters! {
    VideoEmbedding<Input, Registers> {
        input: Input = "",
        registers: Registers = "decoder.register_tokens",
    }
}

parameters! {
    VideoLayer<Attention, FeedForward, Norm, Scale> {
        norm1: Norm,
        attn: Attention,
        scale1: Scale,
        norm2: Norm,
        ff: FeedForward,
        scale2: Scale,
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
            let (weight, bias) = load_pair(l, folded_readers::<C>)?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [T, B; C: M] Folded<C, T, B>;
    In<Space> = Folded<C, T::In<Space>, B::In<Space>>;
    { weight: T, bias: B; shape: PhantomData }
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
            let [high, low] = split_bf16(product as f32);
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
    let embedding = Arc::clone(&embed);
    let weight: RawReader<bf16> = Arc::new(move || Ok(folded_parts(&quant()?, &embedding()?)));
    let bias: RawReader<f32> =
        Arc::new(move || Ok(folded_bias(&quant_bias()?, &embed()?, &bias()?)));
    Ok((replicated::<C, _, _>(weight), replicated::<C, _, _>(bias)))
}

#[inline]
fn split_bf16(value: f32) -> [bf16; 2] {
    let high = bf16::from_f32(value);
    let low = bf16::from_f32(value - high.to_f32());
    [high, low]
}

// video::parameters::Dense

impl<In: AxisName, Out: AxisName, C: M + 'static, Space: Memory> Segments
    for Dense<In, Out, C, Space>
{
    const OUTPUT: &'static str = "to_out";
    const MLP: [&'static str; 2] = ["w1", "w2"];
}

impl<In: AxisName, Out: AxisName, C: M + 'static, Space: Memory> Load for Dense<In, Out, C, Space>
where
    Space::Tensor<bf16, C, m![Out, In]>: Load,
    Bf16Rounded<C, m![Out], Space>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                if !l.has_layer_slot() {
                    check_shape(l, &[Out::SIZE, In::SIZE])?;
                }
                <Space::Tensor<bf16, C, m![Out, In]> as Load>::load(l)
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

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static] Dense<In, Out, C, Hbm>;
    In<Space> = Dense<In, Out, C, Space>;
    {
        weight: HbmTensor<bf16, C, m![Out, In]>,
        bias: Bf16Rounded<C, m![Out], Hbm>;
        shape: PhantomData,
    }
}

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static, const N: usize]
    Dense<In, Out, C, Layered<N, Hbm>>;
    In<Space> = Dense<In, Out, C, Layered<N, Space>>;
    {
        weight: StackedTensor<bf16, C, m![Out, In], N>,
        bias: Bf16Rounded<C, m![Out], Layered<N, Hbm>>;
        shape: PhantomData,
    }
}

// video::parameters::Readout

impl<In: AxisName, Out: AxisName, C: M + 'static, Space: Memory> Load for Readout<In, Out, C, Space>
where
    Dense<In, Out, C, Space>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| l.field("0", "", Dense::load).map(Self))
    }
}

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static] Readout<In, Out, C, Hbm>;
    In<Space> = Readout<In, Out, C, Space>;
    { 0: Dense<In, Out, C, Hbm> }
}

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static, const N: usize]
    Readout<In, Out, C, Layered<N, Hbm>>;
    In<Space> = Readout<In, Out, C, Layered<N, Space>>;
    { 0: Dense<In, Out, C, Layered<N, Hbm>> }
}

// video::parameters::Scale

impl<C: M + 'static, Space: Memory> Load for Scale<C, Space>
where
    Bf16Rounded<C, m![Hidden], Space, Gate>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "", Bf16Rounded::load)
                .map(|weight| Self { weight })
        })
    }
}

leaves! {
    [; C: M + 'static] Scale<C, Hbm>;
    In<Space> = Scale<C, Space>;
    { weight: Bf16Rounded<C, m![Hidden], Hbm, Gate> }
}

leaves! {
    [; C: M + 'static, const N: usize] Scale<C, Layered<N, Hbm>>;
    In<Space> = Scale<C, Layered<N, Space>>;
    { weight: Bf16Rounded<C, m![Hidden], Layered<N, Hbm>, Gate> }
}

// video::parameters::FinalNorm

impl<C: M, T, E> Load for FinalNorm<C, T, E>
where
    LayerNorm<T, E, EPSILON>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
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

leaves! {
    [T, E; C: M] FinalNorm<C, T, E>;
    In<Space> = FinalNorm<C, T::In<Space>, E::In<Space>>;
    { norm: LayerNorm<T, E, EPSILON>; shape: PhantomData }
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
            let weights = children
                .ask(l.field("weight", "to_qkv.weight", |l| load_triple(l, qkv_weights)))?;
            let biases =
                children.ask(l.field("bias", "to_qkv.bias", |l| load_triple(l, qkv_biases)))?;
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

type Part<C, T, B> = PerHead<Hidden, AttentionWidth, HeadWidth, C, T, B>;

leaves! {
    [T, B; C: M] Fused<C, T, B>;
    In<Space> = Fused<C, T::In<Space>, B::In<Space>>;
    { projection: attention::Projection<Part<C, T, B>> }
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
            move |view| Checkpoint::packed(split_rows(view, part)),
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
        host_vec(mapped(Arc::clone(&bias), split))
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
    Ok(mapped(values, |values| {
        values.into_iter().map(round_f32).collect()
    }))
}
