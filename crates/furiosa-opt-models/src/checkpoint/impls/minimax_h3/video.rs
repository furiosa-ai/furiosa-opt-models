//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! MiniMax H3 video decoder structs.

use furiosa_opt_kernels::tensor::memory::{Hbm, Layered, Memory, StackedTensor};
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
use furiosa_opt_kernels::ops::functional::linear::{Affine, PerHead};
use furiosa_opt_kernels::ops::functional::normalization::LayerNorm;
use furiosa_opt_kernels::ops::functional::rotary::Rotary;
use furiosa_opt_kernels::tensor::quant::rounded::Bf16Rounded;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use super::super::quant::round_f32;
use super::super::{HostReader, Target, load_pair, load_triple, ready_bytes, ready_vec};
use crate::Error;
use crate::checkpoint::decode::convert;
use crate::checkpoint::{Children, Load, Loader};
use crate::tensor::Dtype;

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
    In<X> = Folded<C, T::In<X>, B::In<X>>;
    { weight: T, bias: B; shape: PhantomData }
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

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> Load for Dense<In, Out, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Load,
    Bf16Rounded<C, m![Out], X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                if !l.has_layer_slot() {
                    check_shape(l, &[Out::SIZE, In::SIZE])?;
                }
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

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static] Dense<In, Out, C, Hbm>;
    In<X> = Dense<In, Out, C, X>;
    {
        weight: HbmTensor<bf16, C, m![Out, In]>,
        bias: Bf16Rounded<C, m![Out], Hbm>;
        shape: PhantomData,
    }
}

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static, const N: usize]
    Dense<In, Out, C, Layered<N, Hbm>>;
    In<X> = Dense<In, Out, C, Layered<N, X>>;
    {
        weight: StackedTensor<bf16, C, m![Out, In], N>,
        bias: Bf16Rounded<C, m![Out], Layered<N, Hbm>>;
        shape: PhantomData,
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

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static] Readout<In, Out, C, Hbm>;
    In<X> = Readout<In, Out, C, X>;
    { 0: Dense<In, Out, C, Hbm> }
}

leaves! {
    [; In: AxisName, Out: AxisName, C: M + 'static, const N: usize]
    Readout<In, Out, C, Layered<N, Hbm>>;
    In<X> = Readout<In, Out, C, Layered<N, X>>;
    { 0: Dense<In, Out, C, Layered<N, Hbm>> }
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

leaves! {
    [; C: M + 'static] Scale<C, Hbm>;
    In<X> = Scale<C, X>;
    { weight: Bf16Rounded<C, m![Hidden], Hbm, Gate> }
}

leaves! {
    [; C: M + 'static, const N: usize] Scale<C, Layered<N, Hbm>>;
    In<X> = Scale<C, Layered<N, X>>;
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
    In<X> = FinalNorm<C, T::In<X>, E::In<X>>;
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
            let weights =
                children.ask(l.field("weight", "weight", |l| load_triple(l, qkv_weights)))?;
            let biases = children.ask(l.field("bias", "bias", |l| load_triple(l, qkv_biases)))?;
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
    In<X> = Fused<C, T::In<X>, B::In<X>>;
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
    let (name, view) = loader.tensor()?;
    let invalid = |reason: String| Error::InvalidData {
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
    if !matches!(dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16) {
        return Err(invalid(format!("stored as {dtype}, the leaf holds BF16")));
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
                Dtype::Bf16,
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
    Error,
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

fn rounded(loader: &mut Loader<'_>, shape: &[usize]) -> Result<Vec<f32>, Error> {
    loader
        .floats(shape)
        .map(|values| values.into_iter().map(round_f32).collect())
}
