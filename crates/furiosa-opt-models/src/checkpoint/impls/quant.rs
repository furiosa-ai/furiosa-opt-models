//! [`Load`] and [`Transfer`](crate::checkpoint::Transfer) implementations for [`Weight`],
//! [`BlockScaled`], `fp8`, `nvfp4`, [`Grouped`], [`Bf16Rounded`], and [`Sharded`].

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::models::decoder::{Head, KvHeads, llama, qwen3};
use furiosa_opt_kernels::ops::functional::linear::grouped::{self, Chunk, Grouped};
use furiosa_opt_kernels::ops::functional::linear::sharded::Sharded;
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::memory::{Hbm, Layered, Memory, StackedTensor};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quant::fp8;
use furiosa_opt_kernels::tensor::quant::nvfp4::{
    self, Early, GlobalScale, Held, Late, Summed, W4A4, W4A16,
};
use furiosa_opt_kernels::tensor::quant::rounded::Bf16Rounded;
use furiosa_opt_kernels::tensor::quant::scaled::{Fp8Channel, ScaleFormat, Scaled};
use furiosa_opt_kernels::tensor::quant::{BlockScaled, ProjectionPart};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use super::{
    HostReader, Target, load_host, load_host_const, load_pair, load_triple, ready_bytes, ready_vec,
};
use crate::Error;
use crate::checkpoint::quantization::{
    fp8_block_layout, fp8_channels, fp8_channels_bf16, fp8_folded, fp8_grid, fp8_rows, nvfp4_codes,
    nvfp4_factor, nvfp4_scales,
};
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::tensor::{Dtype, Source};

const GROUPED_OUTPUT_BLOCK: usize = 32;
const FP8_SCALE_SPELLINGS: [&str; 2] = ["weight_scale", "weight_scale_inv"];

parameters! {
    [T; S: M, Chips: M] Weight<S, Chips, T>;
    In<X> = Weight<S, Chips, T::In<X>>;
    Weight::new { tensor: T = "" }
}

// Scaled

leaves! {
    [Codes, Scales; Format: ScaleFormat] Scaled<Codes, Scales, Format>;
    In<X> = Scaled<Codes::In<X>, Scales::In<X>, Format>;
    Scaled::new { codes: Codes, scales: Scales }
}

trait CodeLayout {
    type Codes: M + 'static;
}

impl<E: M + 'static> CodeLayout for Source<f8e4m3, Chip, E> {
    type Codes = E;
}

impl<E: M + 'static> CodeLayout for Option<Source<f8e4m3, Chip, E>> {
    type Codes = E;
}

impl<E: M + 'static, const N: usize> CodeLayout for [Source<f8e4m3, Chip, E>; N] {
    type Codes = E;
}

impl<E: M + 'static, const N: usize> CodeLayout for [Option<Source<f8e4m3, Chip, E>>; N] {
    type Codes = E;
}

trait Fp8ChannelShape {
    type In: M + 'static;
    type Out: M + 'static;
}

impl Fp8ChannelShape for qwen3::fp8::QCodes {
    type In = m![{ Symbol<qwen3::fp8::Hidden> }];
    type Out = m![KvHeads, { Symbol<qwen3::fp8::Groups> }, Head];
}

impl Fp8ChannelShape for qwen3::fp8::KvCodes {
    type In = m![{ Symbol<qwen3::fp8::Hidden> }];
    type Out = m![KvHeads, Head];
}

impl Fp8ChannelShape for qwen3::fp8::OCodes {
    type In = m![{ Symbol<qwen3::fp8::QWidth> }];
    type Out = m![{ Symbol<qwen3::fp8::Hidden> }];
}

impl Fp8ChannelShape for qwen3::fp8::MlpCodes {
    type In = m![{ Symbol<qwen3::fp8::Hidden> }];
    type Out = m![{ Symbol<qwen3::fp8::Intermediate> }];
}

impl Fp8ChannelShape for qwen3::fp8::DownCodes {
    type In = m![{ Symbol<qwen3::fp8::Intermediate> }];
    type Out = m![{ Symbol<qwen3::fp8::Hidden> }];
}

impl Fp8ChannelShape for llama::fp8::MlpCodes {
    type In = m![{ Symbol<llama::fp8::Hidden> }];
    type Out = m![{ Symbol<llama::fp8::Intermediate> }];
}

impl Fp8ChannelShape for llama::fp8::DownCodes {
    type In = m![{ Symbol<llama::fp8::Intermediate> }];
    type Out = m![{ Symbol<llama::fp8::Hidden> }];
}

/// A row's own scale loads as stored; a grid of block scales folds into one a row.
impl<W, T> Load for Scaled<W, T, Fp8Channel>
where
    W: CodeLayout,
    W::Codes: Fp8ChannelShape,
    (W, T): Target<(
        HostReader<
            f8e4m3,
            m![{ Chip }, { <W::Codes as Fp8ChannelShape>::Out }, {
                <W::Codes as Fp8ChannelShape>::In
            }],
        >,
        HostReader<f32, m![{ Chip }, { <W::Codes as Fp8ChannelShape>::Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = <(W, T)>::load_with(loader, |l| {
            let (codes, scales) = l.field(
                "weight",
                "weight",
                fp8_rows::<<W::Codes as Fp8ChannelShape>::In, <W::Codes as Fp8ChannelShape>::Out>,
            )?;
            Ok((
                ready_vec(codes.repeat(Chip::SIZE)),
                ready_vec(scales.repeat(Chip::SIZE)),
            ))
        })?;
        Ok(Scaled::new(codes, scales))
    }
}

// BlockScaled

leaves! {
    [
        C;
        In: AxisName, Out: AxisName, E: MaterializableScalar, S: MaterializableScalar,
        B: M + 'static, Chips: M + 'static, W: M + 'static,
    ]
    BlockScaled<In, Out, E, S, B, C, Chips, Hbm, W>;
    In<X> = BlockScaled<In, Out, E, S, B, C::In<X>, Chips, X, W>;
    BlockScaled::new {
        weight: HbmTensor<E, Chips, W>,
        weight_scale: HbmTensor<S, Chips, B>,
        contract: C,
    }
}

leaves! {
    [
        C;
        In: AxisName, Out: AxisName, E: MaterializableScalar, S: MaterializableScalar,
        B: M + 'static, Chips: M + 'static, W: M + 'static, const N: usize,
    ]
    BlockScaled<In, Out, E, S, B, C, Chips, Layered<N, Hbm>, W>;
    In<X> = BlockScaled<In, Out, E, S, B, C::In<X>, Chips, Layered<N, X>, W>;
    BlockScaled::new {
        weight: StackedTensor<E, Chips, W, N>,
        weight_scale: StackedTensor<S, Chips, B, N>,
        contract: C,
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory> Load
    for BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, X>
where
    X::Tensor<f8e4m3, Chips, m![Out, In]>: Load,
    X::Tensor<f32, Chips, m![Out, 1 # 8]>: Load,
    (
        X::Tensor<f8e4m3, Chips, m![Out, In]>,
        X::Tensor<f32, Chips, m![Out, 1 # 8]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![Out, In] }]>,
        HostReader<f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| match l.source().quantization() {
            None => {
                let mut children = Children::default();
                let weight = children.ask(l.field(
                    "weight",
                    "weight",
                    <X::Tensor<f8e4m3, Chips, m![Out, In]> as Load>::load,
                ))?;
                let weight_scale = children.ask(l.field(
                    "weight_scale",
                    "weight_scale",
                    <X::Tensor<f32, Chips, m![Out, 1 # 8]> as Load>::load,
                ))?;
                let (weight, weight_scale) = children.node(weight.zip(weight_scale))?;
                Ok(Self::new(weight, weight_scale, ()))
            }
            Some(_) => {
                let (weight, weight_scale) = load_pair(l, |l| {
                    let finite =
                        l.field("weight", "weight", |l| l.source().unquantized::<In, Out>(l))?;
                    let (codes, scales) = l.source().channel_scaled::<In, Out, Chips>(l, finite)?;
                    Ok((
                        ready_vec::<f8e4m3, m![{ Chips }, { m![Out, In] }]>(codes.into_vec()),
                        ready_vec::<f32, m![{ Chips }, { m![Out, 1 # 8] }]>(scales.into_vec()),
                    ))
                })?;
                Ok(Self::new(weight, weight_scale, ()))
            }
        })
    }
}

/// Joins `N` checkpoint projections in output-row order into one channel-scaled FP8 `BlockScaled`.
pub(super) fn load_joined_block_scaled<
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    X: Memory,
    const N: usize,
>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, X>, Error>
where
    (
        X::Tensor<f8e4m3, Chips, m![Out, In]>,
        X::Tensor<f32, Chips, m![Out, 1 # 8]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![Out, In] }]>,
        HostReader<f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
    )>,
{
    fn joined<D: Copy>(parts: &[Vec<D>], chips: usize, share: usize) -> Vec<D> {
        (0..chips)
            .flat_map(|chip| parts.iter().map(move |part| &part[chip * share..][..share]))
            .flatten()
            .copied()
            .collect()
    }

    let (weight, weight_scale) = load_pair(loader, |l| {
        let mut children = Children::default();
        let parts = names
            .iter()
            .map(|name| {
                let item = l.field(name, name, |l| match l.source().quantization() {
                    None => {
                        let mut pair = Children::default();
                        let codes = pair.ask(l.field("weight", "weight", |l| {
                            l.source().host::<
                                f8e4m3,
                                m![{ Symbol<ProjectionPart<Out, N>> }, In],
                                m![{ Chips }, { m![{ Symbol<ProjectionPart<Out, N>> }, In] }],
                            >(l)
                        }))?;
                        let scales = pair.ask(l.field("weight_scale", "weight_scale", |l| {
                            l.source().host::<
                                f32,
                                m![{ Symbol<ProjectionPart<Out, N>> }, 1 # 8],
                                m![{ Chips }, { m![{ Symbol<ProjectionPart<Out, N>> }, 1 # 8] }],
                            >(l)
                        }))?;
                        pair.node(codes.zip(scales))
                    }
                    Some(_) => {
                        let weight = l.field("weight", "weight", |l| {
                            l.source().unquantized::<In, ProjectionPart<Out, N>>(l)
                        })?;
                        l.source()
                            .channel_scaled::<In, ProjectionPart<Out, N>, Chips>(l, weight)
                    }
                });
                children.ask(item)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
        let (codes, scales): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .map(|(codes, scales)| (codes.into_vec(), scales.into_vec()))
            .unzip();
        let rows = ProjectionPart::<Out, N>::SIZE;
        Ok((
            ready_vec::<f8e4m3, m![{ Chips }, { m![Out, In] }]>(joined(
                &codes,
                Chips::SIZE,
                rows * In::SIZE,
            )),
            ready_vec::<f32, m![{ Chips }, { m![Out, 1 # 8] }]>(joined(
                &scales,
                Chips::SIZE,
                rows * 8,
            )),
        ))
    })?;
    Ok(BlockScaled::new(weight, weight_scale, ()))
}

fn fp8_block_scales<In: AxisName, Out: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { fp8::Scales<In, Out> }]>, Error> {
    let scope = loader.name();
    let names = FP8_SCALE_SPELLINGS.map(|spelling| match scope.as_str() {
        "" => spelling.to_string(),
        scope => format!("{scope}.{spelling}"),
    });
    let grid = fp8_grid::<m![In], m![Out]>(loader, names)?;
    Ok(ready_vec(
        fp8_block_layout::<In, Out>(&grid).repeat(C::SIZE),
    ))
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory> Load
    for BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, X>
where
    X::Tensor<f8e4m3, Chips, m![Out, In]>: Load,
    X::Tensor<f32, Chips, fp8::Scales<In, Out>>:
        Target<HostReader<f32, m![{ Chips }, { fp8::Scales<In, Out> }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field(
                "weight",
                "weight",
                <X::Tensor<f8e4m3, Chips, m![Out, In]> as Load>::load,
            ))?;
            let weight_scale = children.ask(l.field("weight_scale", "", |l| {
                load_host(l, fp8_block_scales::<In, Out, Chips>)
            }))?;
            let (weight, weight_scale) = children.node(weight.zip(weight_scale))?;
            Ok(Self::new(weight, weight_scale, fp8::Block))
        })
    }
}

pub(super) fn nvfp4_code_reader<C: M + 'static, In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f4e2m1, m![{ C }, { m![Out, In] }]>, Error> {
    let host = nvfp4_codes::<C, In, Out>(loader)?;
    Ok(ready_bytes(loader.name(), host.into_buffer().into()))
}

/// The E4M3 scales of a weight's rows, one for each sixteen of its inputs.
pub(super) fn nvfp4_scale_reader<I: AxisName, O: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![O, I / 16]>, Error> {
    let (name, tensor) = loader.tensor()?;
    let invalid = |reason| Error::InvalidData {
        name: name.clone(),
        reason,
    };
    if tensor.dtype() != Dtype::F8E4M3 || tensor.shape() != [O::SIZE, I::SIZE / 16] {
        return Err(invalid(format!(
            "expected F8_E4M3 [{}, {}]",
            O::SIZE,
            I::SIZE / 16
        )));
    }
    if tensor.data().iter().any(|&v| v & 0x7f == 0x7f || v > 0x80) {
        return Err(invalid(
            "block scales must be finite and nonnegative".into(),
        ));
    }
    Ok(ready_bytes(name, tensor.data().to_vec()))
}

fn load_nvfp4_block_scaled<In, Out, C, X: Memory>(
    loader: &mut Loader<'_>,
    codes_name: &str,
) -> Result<BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, C, Chip, X>, Error>
where
    In: AxisName,
    Out: AxisName,
    X::Tensor<f4e2m1, Chip, m![Out, In]>: Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>:
        Target<HostReader<f8e4m3, nvfp4::Scales<In, Out>>>,
    C: Load,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let weight = children.ask(l.field("weight", codes_name, |l| {
            load_host(l, nvfp4_code_reader::<Chip, In, Out>)
        }))?;
        let weight_scale = children.ask(l.field("weight_scale", "weight_scale", |l| {
            load_host(l, nvfp4_scale_reader::<In, Out>)
        }))?;
        let contract = children.ask(l.field("contract", "", C::load))?;
        let ((weight, weight_scale), contract) =
            children.node(weight.zip(weight_scale).zip(contract))?;
        Ok(BlockScaled::new(weight, weight_scale, contract))
    })
}

impl<In: AxisName, Out: AxisName, A, X: Memory, Y: Memory> Load
    for BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, Late<A, Y>, Chip, X>
where
    X::Tensor<f4e2m1, Chip, m![Out, In]>: Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>:
        Target<HostReader<f8e4m3, nvfp4::Scales<In, Out>>>,
    Late<A, Y>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_nvfp4_block_scaled(loader, "weight")
    }
}

impl<In: AxisName, Out: AxisName, A, X: Memory, Y: Memory> Load
    for BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, Early<A, Y>, Chip, X>
where
    X::Tensor<f4e2m1, Chip, m![Out, In]>: Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>:
        Target<HostReader<f8e4m3, nvfp4::Scales<In, Out>>>,
    Early<A, Y>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_nvfp4_block_scaled(loader, "weight_packed")
    }
}

impl<In: AxisName, Out: AxisName, A, X: Memory, Y: Memory> Load
    for BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, Summed<A, Y>, Chip, X>
where
    X::Tensor<f4e2m1, Chip, m![Out, In]>: Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>:
        Target<HostReader<f8e4m3, nvfp4::Scales<In, Out>>>,
    Summed<A, Y>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_nvfp4_block_scaled(loader, "weight_packed")
    }
}

parameters! {
    fp8::Block => Self,
    fp8::Cancelled => Self,
}

leaves! {
    [W, S; In, Out, Format] fp8::ChannelScaled<In, Out, W, S, Format>;
    In<X> = fp8::ChannelScaled<In, Out, W::In<X>, S::In<X>, Format>;
    fp8::ChannelScaled::new { 0: W, 1: S }
}

fn exact_folded_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>, Error> {
    let (codes, rows) = fp8_folded::<In, Out>(loader)?;
    let exact = |(index, code): (usize, f8e4m3)| {
        let value = f64::from(code.to_f32()) * f64::from(rows[index / In::SIZE]);
        let folded = f8e4m3::from_f32(value as f32);
        (f64::from(folded.to_f32()) == value).then_some(folded)
    };
    let codes = codes
        .into_iter()
        .enumerate()
        .map(exact)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::InvalidData {
            name: loader.name(),
            reason: "a row's block scale does not fold into its E4M3 codes exactly, and the form holds no row scales".into(),
        })?;
    Ok(ready_vec(codes.repeat(Chip::SIZE)))
}

fn cancelled_folded_reader<In: M + 'static, Heads: AxisName, Head: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>, Error> {
    let (codes, rows) = fp8_folded::<In, m![Heads, Head]>(loader)?;
    let shared = |head: &[f32]| head.iter().all(|&row| row == head[0]);
    if !rows.chunks_exact(Head::SIZE).all(shared) {
        return Err(Error::InvalidData {
            name: loader.name(),
            reason: "the rows of a head hold different block scales".into(),
        });
    }
    Ok(ready_vec(codes.repeat(Chip::SIZE)))
}

fn folded_pair_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    ),
    Error,
> {
    let (codes, rows) = fp8_folded::<In, Out>(loader)?;
    Ok((
        ready_vec(codes.repeat(Chip::SIZE)),
        ready_vec(rows.repeat(Chip::SIZE)),
    ))
}

impl<In: M + 'static, Out: M + 'static, W> Load for fp8::ChannelScaled<In, Out, W, (), fp8::Block>
where
    W: Target<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let codes = load_host(loader, exact_folded_reader::<In, Out>)?;
        Ok(Self::new(codes, ()))
    }
}

impl<In: M + 'static, Heads: AxisName, Head: AxisName, W> Load
    for fp8::ChannelScaled<In, m![Heads, Head], W, fp8::Cancelled, fp8::Block>
where
    W: Target<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let codes = load_host(loader, cancelled_folded_reader::<In, Heads, Head>)?;
        Ok(Self::new(codes, fp8::Cancelled))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> Load
    for fp8::ChannelScaled<In, Out, W, Source<f32, Chip, L>, fp8::Block>
where
    (W, Source<f32, Chip, L>): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, folded_pair_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> Load
    for fp8::ChannelScaled<In, Out, W, Option<Source<f32, Chip, L>>, fp8::Block>
where
    (W, Option<Source<f32, Chip, L>>): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, folded_pair_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> Load
    for fp8::ChannelScaled<In, Out, W, [Source<f32, Chip, L>; N], fp8::Block>
where
    (W, [Source<f32, Chip, L>; N]): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, folded_pair_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> Load
    for fp8::ChannelScaled<In, Out, W, [Option<Source<f32, Chip, L>>; N], fp8::Block>
where
    (W, [Option<Source<f32, Chip, L>>; N]): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, folded_pair_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

fn channel_f32_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    ),
    Error,
> {
    let (codes, rows) = fp8_channels::<In, Out>(loader)?;
    Ok((
        ready_vec(codes.repeat(Chip::SIZE)),
        ready_vec(rows.repeat(Chip::SIZE)),
    ))
}

fn channel_bf16_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<bf16, m![{ Chip }, { Out }]>,
    ),
    Error,
> {
    let (codes, rows) = fp8_channels_bf16::<In, Out>(loader)?;
    Ok((
        ready_vec(codes.repeat(Chip::SIZE)),
        ready_vec(rows.repeat(Chip::SIZE)),
    ))
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> Load
    for fp8::ChannelScaled<In, Out, W, Source<f32, Chip, L>, fp8::Channel>
where
    (W, Source<f32, Chip, L>): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_f32_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> Load
    for fp8::ChannelScaled<In, Out, W, Option<Source<f32, Chip, L>>, fp8::Channel>
where
    (W, Option<Source<f32, Chip, L>>): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_f32_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> Load
    for fp8::ChannelScaled<In, Out, W, [Source<f32, Chip, L>; N], fp8::Channel>
where
    (W, [Source<f32, Chip, L>; N]): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_f32_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> Load
    for fp8::ChannelScaled<In, Out, W, [Option<Source<f32, Chip, L>>; N], fp8::Channel>
where
    (W, [Option<Source<f32, Chip, L>>; N]): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_f32_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> Load
    for fp8::ChannelScaled<In, Out, W, Source<bf16, Chip, L>, fp8::Channel>
where
    (W, Source<bf16, Chip, L>): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<bf16, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_bf16_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> Load
    for fp8::ChannelScaled<In, Out, W, Option<Source<bf16, Chip, L>>, fp8::Channel>
where
    (W, Option<Source<bf16, Chip, L>>): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<bf16, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_bf16_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> Load
    for fp8::ChannelScaled<In, Out, W, [Source<bf16, Chip, L>; N], fp8::Channel>
where
    (W, [Source<bf16, Chip, L>; N]): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<bf16, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_bf16_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> Load
    for fp8::ChannelScaled<In, Out, W, [Option<Source<bf16, Chip, L>>; N], fp8::Channel>
where
    (W, [Option<Source<bf16, Chip, L>>; N]): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<bf16, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, channel_bf16_reader::<In, Out>)?;
        Ok(Self::new(codes, scales))
    }
}

// nvfp4

impl Load for W4A16 {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.ignore("input_scale");
            l.ignore("input_global_scale");
            Ok(Self)
        })
    }
}

leaves! {
    W4A16 => Self,
}

leaves! {
    [] W4A4<Hbm>;
    In<X> = W4A4<X>;
    { global: HbmTensor<f32, Chip, m![1 # 8]>, restore: HbmTensor<f32, Chip, m![1 # 8]> }
}

leaves! {
    [; const N: usize] W4A4<Layered<N, Hbm>>;
    In<X> = W4A4<Layered<N, X>>;
    {
        global: StackedTensor<f32, Chip, m![1 # 8], N>,
        restore: StackedTensor<f32, Chip, m![1 # 8], N>,
    }
}

fn load_global_scale<A: Load, Mode, X: Memory>(
    loader: &mut Loader<'_>,
) -> Result<GlobalScale<A, Mode, X>, Error>
where
    Held<X>: Load,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let input = children.ask(l.field("input", "", A::load))?;
        let scale = children.ask(l.field("scale", "weight_global_scale", Held::<X>::load))?;
        children
            .node(input.zip(scale))
            .map(|(input, scale)| GlobalScale::new(input, scale))
    })
}

impl<A: Load, X: Memory> Load for Early<A, X>
where
    Held<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_global_scale(loader)
    }
}

impl<A: Load, X: Memory> Load for Summed<A, X>
where
    Held<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_global_scale(loader)
    }
}

impl<X: Memory> Load for Late<W4A16, X>
where
    Held<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let input = l.field("input", "", W4A16::load)?;
            let scale = l.field("scale", "weight_scale_2", Held::<X>::load)?;
            Ok(Self::new(input, scale))
        })
    }
}

fn late_w4a4_reader(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
    ),
    Error,
> {
    let [input, weight] = nvfp4_scales(loader, ["input_scale", "weight_scale_2"])?;
    let global = 1.0 / input;
    Ok((
        ready_vec(nvfp4_factor::<Chip>(input * weight).into_vec()),
        ready_vec(nvfp4_factor::<Chip>(global).into_vec()),
        ready_vec(nvfp4_factor::<Chip>(1.0 / global).into_vec()),
    ))
}

impl<X: Memory> Load for Late<W4A4<X>, X>
where
    (Held<X>, Held<X>, Held<X>): Target<(
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (scale, global, restore) = load_triple(loader, late_w4a4_reader)?;
        Ok(Self::new(W4A4 { global, restore }, scale))
    }
}

leaves! {
    [A; Mode] GlobalScale<A, Mode, Hbm>;
    In<X> = GlobalScale<A::In<X>, Mode, X>;
    GlobalScale::new { input: A, scale: HbmTensor<f32, Chip, m![1 # 8]> }
}

leaves! {
    [A; Mode, const N: usize] GlobalScale<A, Mode, Layered<N, Hbm>>;
    In<X> = GlobalScale<A::In<X>, Mode, Layered<N, X>>;
    GlobalScale::new { input: A, scale: StackedTensor<f32, Chip, m![1 # 8], N> }
}

// grouped

/// Packs a chip-major `[Out, In]` BF16 matrix into K-grouped output blocks, preserving every bit.
pub(super) fn pack_grouped<In: AxisName, Out: AxisName, Chips: M>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]> {
    pack_host::<In, Out, _, _>(host, Chips::SIZE)
}

/// Packs a replicated `[Out, In]` BF16 matrix into K-grouped output blocks.
pub(super) fn pack_replicated<In: AxisName, Out: AxisName>(
    host: HostTensor<bf16, m![Out, In]>,
) -> HostTensor<bf16, grouped::Layout<In, Out>> {
    pack_host::<In, Out, _, _>(host, 1)
}

fn pack_host<In: AxisName, Out: AxisName, S: M, E: M>(
    host: HostTensor<bf16, S>,
    chips: usize,
) -> HostTensor<bf16, E> {
    const {
        assert!(
            Out::SIZE > 0
                && Out::SIZE.is_multiple_of(GROUPED_OUTPUT_BLOCK)
                && Chunk::<In, Out>::SIZE > 0
                && In::SIZE.is_multiple_of(Chunk::<In, Out>::SIZE)
        );
    }
    let src = host.into_buffer();
    let chunk = Chunk::<In, Out>::SIZE;
    let parts = In::SIZE / chunk;
    let blocks = Out::SIZE / GROUPED_OUTPUT_BLOCK;
    let width = size_of::<bf16>();
    let run = chunk * width;
    let row = In::SIZE * width;
    let block_bytes = GROUPED_OUTPUT_BLOCK * row;
    let chip_bytes = Out::SIZE * row;
    assert_eq!(src.len(), chips * chip_bytes);

    let mut dst = vec![0_u8; src.len()];
    dst.par_chunks_exact_mut(block_bytes)
        .enumerate()
        .for_each(|(idx, target)| {
            let chip = idx / blocks;
            let block = idx % blocks;
            let chip_src = &src[chip * chip_bytes..][..chip_bytes];
            for part in 0..parts {
                for r in 0..GROUPED_OUTPUT_BLOCK {
                    let from = (block * GROUPED_OUTPUT_BLOCK + r) * row + part * run;
                    let to = (part * GROUPED_OUTPUT_BLOCK + r) * run;
                    target[to..][..run].copy_from_slice(&chip_src[from..][..run]);
                }
            }
        });
    HostTensor::try_from(HostBuffer::from_vec(dst)).expect("layout preserves byte length")
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory>
    Target<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>> for Grouped<In, Out, Chips, X>
where
    X::Tensor<bf16, Chips, grouped::Layout<In, Out>>:
        Target<HostReader<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        )
            -> Result<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>, Error>,
    ) -> Result<Self, Error> {
        load_host::<
            bf16,
            m![{ Chips }, { grouped::Layout<In, Out> }],
            X::Tensor<bf16, Chips, grouped::Layout<In, Out>>,
        >(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(pack_grouped::<In, Out, Chips>(reader()?))
            }))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(
            &mut Loader<'_>,
        ) -> Result<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>, Error>,
    ) -> Result<Self, Error> {
        load_host_const::<
            bf16,
            m![{ Chips }, { grouped::Layout<In, Out> }],
            X::Tensor<bf16, Chips, grouped::Layout<In, Out>>,
        >(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || {
                Ok(pack_grouped::<In, Out, Chips>(reader()?))
            }))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory>
    Target<HostReader<bf16, m![Out, In]>> for Grouped<In, Out, Chips, X>
where
    X::Tensor<bf16, Chips, grouped::Layout<In, Out>>:
        Target<HostReader<bf16, grouped::Layout<In, Out>>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<bf16, m![Out, In]>, Error>,
    ) -> Result<Self, Error> {
        load_host::<
            bf16,
            grouped::Layout<In, Out>,
            X::Tensor<bf16, Chips, grouped::Layout<In, Out>>,
        >(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || Ok(pack_replicated::<In, Out>(reader()?))))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<bf16, m![Out, In]>, Error>,
    ) -> Result<Self, Error> {
        load_host_const::<
            bf16,
            grouped::Layout<In, Out>,
            X::Tensor<bf16, Chips, grouped::Layout<In, Out>>,
        >(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || Ok(pack_replicated::<In, Out>(reader()?))))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, X: Memory> Load for Grouped<In, Out, Chips, X>
where
    X::Tensor<bf16, Chips, grouped::Layout<In, Out>>:
        Target<HostReader<bf16, grouped::Layout<In, Out>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            if Checkpoint::splits::<Chips, m![Out, In]>() {
                return Err(Error::Unsupported {
                    name: l.name(),
                    reason: "grouped checkpoint load cannot split Out or In across chips".into(),
                });
            }
            let weight = load_host::<
                bf16,
                grouped::Layout<In, Out>,
                X::Tensor<bf16, Chips, grouped::Layout<In, Out>>,
            >(l, |l| {
                l.compare()?;
                let (name, (dtype, shape)) = l.header()?;
                Checkpoint::admit::<bf16, m![Out, In], grouped::Layout<In, Out>>(
                    dtype, shape, &name,
                )?;
                let stored = l.stored(&name);
                Ok(Arc::new(move || {
                    let view = stored.view(&name)?;
                    Checkpoint::value::<bf16, m![Out, In], grouped::Layout<In, Out>>(&view, &name)
                }))
            })?;
            Ok(Self {
                weight,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [; In: AxisName, Out: AxisName, Chips: M + 'static] Grouped<In, Out, Chips, Hbm>;
    In<X> = Grouped<In, Out, Chips, X>;
    { weight: HbmTensor<bf16, Chips, grouped::Layout<In, Out>>; shape: PhantomData }
}

leaves! {
    [; In: AxisName, Out: AxisName, Chips: M + 'static, const N: usize]
    Grouped<In, Out, Chips, Layered<N, Hbm>>;
    In<X> = Grouped<In, Out, Chips, Layered<N, X>>;
    { weight: StackedTensor<bf16, Chips, grouped::Layout<In, Out>, N>; shape: PhantomData }
}

// rounded

/// Projects an FP32 value onto BF16 precision while keeping the FP32 representation.
pub(super) fn round_f32(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

/// Projects every element of `host` onto BF16 precision in FP32 representation.
pub(super) fn round_host<L: M>(host: HostTensor<f32, L>) -> HostTensor<f32, L> {
    HostTensor::from_vec(host.into_vec().into_iter().map(round_f32))
}

impl<C: M + 'static, A: AxisName, E: M + 'static, X: Memory> Load for Bf16Rounded<C, m![A], X, E>
where
    X::Tensor<f32, C, E>: Target<HostReader<f32, m![{ C }, { E }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let tensor = load_host::<f32, m![{ C }, { E }], X::Tensor<f32, C, E>>(l, |l| {
                let (name, (dtype, shape)) = l.header()?;
                let expected = [A::SIZE];
                if shape != expected {
                    return Err(Error::InvalidData {
                        name,
                        reason: format!("shape {shape:?}, the leaf holds {expected:?}"),
                    });
                }
                Checkpoint::admit::<f32, m![A], m![{ C }, { E }]>(dtype, shape, &name)?;
                let stored = l.stored(&name);
                Ok(Arc::new(move || {
                    let view = stored.view(&name)?;
                    let host = Checkpoint::value::<f32, m![A], m![{ C }, { E }]>(&view, &name)?;
                    Ok(round_host(host))
                }))
            })?;
            Ok(Self::new(tensor))
        })
    }
}

leaves! {
    [; C: M + 'static, S: M + 'static, E: M + 'static] Bf16Rounded<C, S, Hbm, E>;
    In<X> = Bf16Rounded<C, S, X, E>;
    Bf16Rounded::new { 0: HbmTensor<f32, C, E> }
}

leaves! {
    [; C: M + 'static, S: M + 'static, E: M + 'static, const N: usize]
    Bf16Rounded<C, S, Layered<N, Hbm>, E>;
    In<X> = Bf16Rounded<C, S, Layered<N, X>, E>;
    Bf16Rounded::new { 0: StackedTensor<f32, C, E, N> }
}

// sharded

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, X: Memory> Load
    for Sharded<In, Out, WI, WO, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Target<HostReader<bf16, m![{ C }, { m![Out, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const {
            assert!(C::SIZE > 0 && In::SIZE > 0 && Out::SIZE > 0);
            assert!(
                (WI::SIZE == In::SIZE && WO::SIZE == Out::SIZE * C::SIZE)
                    || (WO::SIZE == Out::SIZE && WI::SIZE == In::SIZE * C::SIZE)
            );
        }
        loader.strict(|l| {
            let tensor = load_host::<
                bf16,
                m![{ C }, { m![Out, In] }],
                X::Tensor<bf16, C, m![Out, In]>,
            >(l, |l| {
                l.compare()?;
                let (name, (dtype, shape)) = l.header()?;
                if const { WI::SIZE == In::SIZE } {
                    type ByOutput<WO, Out, WI> =
                        m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                    Checkpoint::admit::<bf16, m![WO, WI], ByOutput<WO, Out, WI>>(
                        dtype, shape, &name,
                    )?;
                } else {
                    type ByInput<WI, In, WO> = m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                    Checkpoint::admit::<bf16, m![WO, WI], ByInput<WI, In, WO>>(
                        dtype, shape, &name,
                    )?;
                }
                let stored = l.stored(&name);
                Ok(Arc::new(move || {
                    let view = stored.view(&name)?;
                    let bytes = if const { WI::SIZE == In::SIZE } {
                        type ByOutput<WO, Out, WI> =
                            m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                        Checkpoint::value::<bf16, m![WO, WI], ByOutput<WO, Out, WI>>(&view, &name)?
                            .into_buffer()
                    } else {
                        type ByInput<WI, In, WO> =
                            m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                        Checkpoint::value::<bf16, m![WO, WI], ByInput<WI, In, WO>>(&view, &name)?
                            .into_buffer()
                    };
                    HostTensor::try_from(bytes).map_err(|error| Error::InvalidData {
                        name: name.clone(),
                        reason: error.to_string(),
                    })
                }))
            })?;
            Ok(Self {
                tensor,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [; In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static]
    Sharded<In, Out, WI, WO, C, Hbm>;
    In<X> = Sharded<In, Out, WI, WO, C, X>;
    { tensor: HbmTensor<bf16, C, m![Out, In]>; shape: PhantomData }
}

leaves! {
    [; In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, const N: usize]
    Sharded<In, Out, WI, WO, C, Layered<N, Hbm>>;
    In<X> = Sharded<In, Out, WI, WO, C, Layered<N, X>>;
    { tensor: StackedTensor<bf16, C, m![Out, In], N>; shape: PhantomData }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_preserves_coefficients_on_each_chip() {
        axes![In = 128, Out = 2048];
        type Chips = m![2];
        let original: Vec<bf16> = (0..2 * In::SIZE * Out::SIZE)
            .map(|i| bf16::from_bits(i.wrapping_mul(40503) as u16))
            .collect();
        let packed = pack_grouped::<In, Out, Chips>(HostTensor::from_vec(original.clone()));
        let packed = Tensor::<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]>::from_vec(
            packed.into_vec(),
        );
        let restored = packed
            .transpose::<m![{ Chips }, { m![Out, In] }]>(false)
            .into_vec();
        assert!(
            original
                .iter()
                .zip(restored)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
