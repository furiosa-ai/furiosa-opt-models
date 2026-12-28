//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! linear, split, modulation, tiled NVFP4, and SwiGLU ops.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::ops::functional::activation::swiglu;
use furiosa_opt_kernels::ops::functional::linear::modulation::{HeadModulation, ShiftScale};
use furiosa_opt_kernels::ops::functional::linear::nvfp4::tiled::Scales;
use furiosa_opt_kernels::ops::functional::linear::split::{
    Biased, Embedding, Frequency, Precise, ResidentEmbedding, TimeEmbedding,
};
use furiosa_opt_kernels::ops::functional::linear::{Affine, Blocked, Linear, PerHead};
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::memory::{Hbm, Layered, Memory, StackedTensor};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quant::split::{Sides, Stacked};
use furiosa_opt_kernels::tensor::quant::{BlockScaled, ProjectionPart, nvfp4};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use super::super::{
    HostReader, RawReader, Target, host_vec, load_host, load_host_const, load_pair, mapped, quant,
    ready_vec, replicated,
};
use crate::Error;
use crate::checkpoint::quantization::{nvfp4_codes, nvfp4_scales};
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::tensor::{Dtype, Source};

parameters! {
    Affine<Matrix, Offset> { weight: Matrix, bias: Offset }
}

parameters! {
    [T; In: AxisName, Out: AxisName, Chips: M] Linear<In, Out, Chips, T>;
    In<X> = Linear<In, Out, Chips, T::In<X>>;
    { affine: Affine<T, ()> = ""; shape: PhantomData }
}

parameters! {
    [W, B; In: AxisName, Out: AxisName, H: AxisName, Chips: M] PerHead<In, Out, H, Chips, W, B>;
    In<X> = PerHead<In, Out, H, Chips, W::In<X>, B::In<X>>;
    { 0: Affine<W, B> = ""; 1: PhantomData }
}

parameters! {
    [L; Block] Blocked<L, Block>;
    In<X> = Blocked<L::In<X>, Block>;
    { operation: L = ""; block: PhantomData }
}

// split

fn split_parts(weight: &[f32]) -> (Vec<bf16>, Vec<bf16>) {
    weight
        .iter()
        .map(|&value| {
            let high = bf16::from_f32(value);
            (high, bf16::from_f32(value - high.to_f32()))
        })
        .unzip()
}

fn read_stored<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<f32>, RawReader<f32>), Error> {
    let mut children = Children::default();
    let weight =
        children.ask(loader.field("weight", "weight", |l| l.floats(&[Out::SIZE, In::SIZE])))?;
    let bias = children.ask(loader.field("bias", "bias", |l| l.floats(&[Out::SIZE])))?;
    children.node(weight.zip(bias))
}

fn embedding_pair<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        HostReader<f32, m![Out]>,
    ),
    Error,
> {
    let (weight, bias) = read_stored::<In, Out>(loader)?;
    let coefficients = mapped(weight, |weight: Vec<f32>| {
        let (high, low) = split_parts(&weight);
        let (inputs, outputs) = (In::SIZE, Out::SIZE);
        let mut coefficients = vec![bf16::from_f32(0.0); 2 * outputs * 2 * inputs];
        for (o, row) in high.chunks_exact(inputs).enumerate() {
            let dst = &mut coefficients[o * 2 * inputs..][..2 * inputs];
            dst[..inputs].copy_from_slice(row);
            dst[inputs..].copy_from_slice(row);
        }
        for (o, row) in low.chunks_exact(inputs).enumerate() {
            coefficients[(outputs + o) * 2 * inputs..][..inputs].copy_from_slice(row);
        }
        coefficients
    });
    Ok((host_vec(coefficients), host_vec(bias)))
}

parameters! {
    [Matrix, Offset; In: AxisName, Out: AxisName, X: M] Biased<In, Out, X, Matrix, Offset>;
    In<T> = Biased<In, Out, X, Matrix::In<T>, Offset::In<T>>;
    { weight: Matrix = "", bias: Offset; shape: PhantomData }
}

// split::Precise

impl<In: AxisName, Out: AxisName, X: M + 'static, Matrix, Offset> Load
    for Precise<In, Out, X, Matrix, Offset>
where
    (Matrix, Offset): Target<(
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, In]>,
        HostReader<f32, m![Out]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = load_pair(loader, |l| {
            let (weight, bias) = read_stored::<In, Out>(l)?;
            let stacked = mapped(weight, |weight: Vec<f32>| {
                let (high, low) = split_parts(&weight);
                [high, low].concat()
            });
            Ok((
                host_vec::<bf16, m![{ Symbol<Stacked<Out>> }, In]>(stacked),
                host_vec::<f32, m![Out]>(bias),
            ))
        })?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

leaves! {
    [Matrix, Offset; In: AxisName, Out: AxisName, X: M] Precise<In, Out, X, Matrix, Offset>;
    In<T> = Precise<In, Out, X, Matrix::In<T>, Offset::In<T>>;
    { weight: Matrix, bias: Offset; shape: PhantomData }
}

// split::Embedding

impl<In: AxisName, Out: AxisName, X: M + 'static, Matrix, Offset> Load
    for Embedding<In, Out, X, Matrix, Offset>
where
    (Matrix, Offset): Target<(
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        HostReader<f32, m![Out]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = load_pair(loader, embedding_pair::<In, Out>)?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

leaves! {
    [Matrix, Offset; In: AxisName, Out: AxisName, X: M] Embedding<In, Out, X, Matrix, Offset>;
    In<T> = Embedding<In, Out, X, Matrix::In<T>, Offset::In<T>>;
    { weight: Matrix, bias: Offset; shape: PhantomData }
}

// split::ResidentEmbedding

impl<In: AxisName, Out: AxisName, X: M + 'static, Matrix, Offset> Load
    for ResidentEmbedding<In, Out, X, Matrix, Offset>
where
    (Matrix, Offset): Target<(
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        HostReader<f32, m![Out]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = load_pair(loader, embedding_pair::<In, Out>)?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

leaves! {
    [Matrix, Offset; In: AxisName, Out: AxisName, X: M]
    ResidentEmbedding<In, Out, X, Matrix, Offset>;
    In<T> = ResidentEmbedding<In, Out, X, Matrix::In<T>, Offset::In<T>>;
    { weight: Matrix, bias: Offset; shape: PhantomData }
}

// split::TimeEmbedding

impl<Hidden: AxisName, Out: AxisName, X: M + 'static, First, Second, Frequencies> Load
    for TimeEmbedding<Hidden, Out, X, First, Second, Frequencies>
where
    First: Load,
    Second: Load,
    Frequencies: Target<HostReader<f32, m![Frequency]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "proj_in", First::load))?;
            let second = children.ask(l.field("second", "proj_out", Second::load))?;
            let (first, second) = children.node(first.zip(second))?;
            let frequencies = l.field("frequencies", "frequencies", |l| {
                load_host_const(l, |_| {
                    let values: Vec<f32> = (0..Frequency::SIZE)
                        .map(|j| (-(10000f32.ln()) * j as f32 / Frequency::SIZE as f32).exp())
                        .collect();
                    Ok(ready_vec::<f32, m![Frequency]>(values))
                })
            })?;
            Ok(Self {
                frequencies,
                first,
                second,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [First, Second, Frequencies; Hidden: AxisName, Out: AxisName, X: M]
    TimeEmbedding<Hidden, Out, X, First, Second, Frequencies>;
    In<T> = TimeEmbedding<Hidden, Out, X, First::In<T>, Second::In<T>, Frequencies::In<T>>;
    {
        frequencies: Frequencies,
        first: First,
        second: Second;
        shape: PhantomData,
    }
}

// modulation

/// Each of `values` in lane 0 of 8.
fn widened(values: Vec<f32>) -> Vec<f32> {
    values
        .into_iter()
        .flat_map(|value| [value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect()
}

fn widened_reader<R: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { m![{ Symbol<R> }, 1 # 8] }]>, Error> {
    let bias = loader.floats(&[R::SIZE])?;
    Ok(replicated::<C, _, _>(mapped(bias, widened)))
}

// modulation::HeadModulation

impl<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M + 'static, T, B> Load
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
where
    T: Load,
    B: Target<HostReader<f32, m![{ Chips }, { m![{ Symbol<ShiftScale<W>> }, 1 # 8] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", T::load))?;
            let bias = children.ask(l.field("bias", "bias", |l| {
                load_host(l, widened_reader::<ShiftScale<W>, Chips>)
            }))?;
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
    [T, B; In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M]
    HeadModulation<In, W, TIMESTEP, Chips, T, B>;
    In<X> = HeadModulation<In, W, TIMESTEP, Chips, T::In<X>, B::In<X>>;
    { weight: T, bias: B; shape: PhantomData }
}

fn tiled_blocks_reader<I: AxisName, O: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![O, I / 16]>, Error> {
    let shape = [O::SIZE, I::SIZE / 16];
    loader.reader(
        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
            true => Ok(()),
            false => Err(format!("expected F8_E4M3 {shape:?}")),
        },
        |view| match view.data().iter().any(|&v| v & 0x7f == 0x7f || v > 0x80) {
            true => Err("block scales must be finite and nonnegative".into()),
            false => Checkpoint::packed(view.data().to_vec()),
        },
    )
}

// nvfp4::tiled::Scales

fn tiled_scale_reader(loader: &mut Loader<'_>) -> Result<HostReader<f32, m![1 # 8]>, Error> {
    let [_, output] = nvfp4_scales(loader, ["input_scale", "weight_scale_2"])?;
    Ok(ready_vec(vec![output, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
}

impl<X: Memory> Load for Scales<X>
where
    nvfp4::Held<X>: Target<HostReader<f32, m![1 # 8]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let output = l.field("output", "", |l| load_host(l, tiled_scale_reader))?;
            Ok(Self { output })
        })
    }
}

leaves! {
    [] Scales<Hbm>;
    In<X> = Scales<X>;
    { output: HbmTensor<f32, Chip, m![1 # 8]> }
}

leaves! {
    [; const N: usize] Scales<Layered<N, Hbm>>;
    In<X> = Scales<Layered<N, X>>;
    { output: StackedTensor<f32, Chip, m![1 # 8], N> }
}

// nvfp4::tiled::Weights

impl<I: AxisName, O: AxisName, W: M + 'static, B: M + 'static, X: Memory> Load
    for BlockScaled<I, O, f4e2m1, f8e4m3, B, Scales<X>, Chip, X, W>
where
    X::Tensor<f4e2m1, Chip, W>: Target<HostReader<f4e2m1, m![{ Chip }, { m![O, I] }]>>,
    X::Tensor<f8e4m3, Chip, B>: Target<HostReader<f8e4m3, m![O, I / 16]>>,
    Scales<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                load_host(l, nvfp4_codes::<Chip, I, O>)
            }))?;
            let weight_scale = children.ask(l.field("weight_scale", "weight_scale", |l| {
                load_host(l, tiled_blocks_reader::<I, O>)
            }))?;
            let contract = children.ask(l.field("contract", "", Scales::<X>::load))?;
            let ((weight, weight_scale), contract) =
                children.node(weight.zip(weight_scale).zip(contract))?;
            Ok(BlockScaled::new(weight, weight_scale, contract))
        })
    }
}

// swiglu::Mlp

fn joined_bf16<In: AxisName, Out: AxisName, Chips: M + 'static, const N: usize>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>, Error> {
    let mut children = Children::default();
    let parts = names
        .iter()
        .map(|name| {
            let item = loader.field(name, name, |l| {
                l.field("weight", "weight", |l| {
                    type Rows<Out, const N: usize> = Symbol<ProjectionPart<Out, N>>;
                    l.source().host::<
                        bf16,
                        m![{ Rows<Out, N> }, In],
                        m![{ Chips }, { Rows<Out, N> }, In],
                    >(l)
                })
            });
            children.ask(item)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
    let share = ProjectionPart::<Out, N>::SIZE * In::SIZE;
    Ok(Arc::new(move || {
        let parts = parts
            .iter()
            .map(|read| Ok(read()?.into_vec()))
            .collect::<Result<Vec<Vec<bf16>>, Error>>()?;
        let rows: Vec<bf16> = (0..Chips::SIZE)
            .flat_map(|chip| parts.iter().map(move |part| &part[chip * share..][..share]))
            .flatten()
            .copied()
            .collect();
        Ok(HostTensor::from_vec(rows))
    }))
}

fn load_bf16_projections<In, Out, Chips, T, const N: usize>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<Linear<In, Out, Chips, T>, Error>
where
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    T: Target<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>>,
{
    load_host(loader, |l| joined_bf16::<In, Out, Chips, N>(l, names)).map(|weight| Linear {
        affine: Affine::new(weight, ()),
        shape: PhantomData,
    })
}

fn load_swiglu<H, I, F, D>(
    loader: &mut Loader<'_>,
    gate_up: impl FnOnce(&mut Loader<'_>) -> Result<F, Error>,
    down: impl FnOnce(&mut Loader<'_>) -> Result<D, Error>,
) -> Result<swiglu::Mlp<H, I, F, D>, Error>
where
    H: AxisName,
    I: AxisName,
    swiglu::Down<I>: AxisName,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let gate_up = children.ask(l.field("gate_up", "", gate_up))?;
        let down = children.ask(l.field("down", "", down))?;
        let (gate_up, down) = children.node(gate_up.zip(down))?;
        Ok(swiglu::Mlp::new(gate_up, down))
    })
}

fn load_bf16_mlp<H, I, G, DIn, Chips, TF, TD>(
    loader: &mut Loader<'_>,
) -> Result<swiglu::Mlp<H, I, Linear<H, G, Chips, TF>, Linear<DIn, H, Chips, TD>>, Error>
where
    H: AxisName,
    I: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    swiglu::Down<I>: AxisName,
    TF: Target<HostReader<bf16, m![{ Chips }, { m![G, H] }]>>,
    TD: Target<HostReader<bf16, m![{ Chips }, { m![H, DIn] }]>>,
{
    load_swiglu(
        loader,
        |l| load_bf16_projections(l, ["gate_proj", "up_proj"]),
        |l| load_bf16_projections(l, ["down_proj"]),
    )
}

impl<
    H: AxisName,
    I: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    SF: M + 'static,
    SD: M + 'static,
> Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, Source<bf16, Chips, SF>>,
        Linear<DIn, H, Chips, Source<bf16, Chips, SD>>,
    >
where
    swiglu::Down<I>: AxisName,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<
    H: AxisName,
    I: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    SF: M + 'static,
    SD: M + 'static,
> Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, Option<Source<bf16, Chips, SF>>>,
        Linear<DIn, H, Chips, Option<Source<bf16, Chips, SD>>>,
    >
where
    swiglu::Down<I>: AxisName,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<
    H: AxisName,
    I: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    SF: M + 'static,
    SD: M + 'static,
    const L: usize,
> Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, [Source<bf16, Chips, SF>; L]>,
        Linear<DIn, H, Chips, [Source<bf16, Chips, SD>; L]>,
    >
where
    swiglu::Down<I>: AxisName,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<
    H: AxisName,
    I: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    SF: M + 'static,
    SD: M + 'static,
    const L: usize,
> Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, [Option<Source<bf16, Chips, SF>>; L]>,
        Linear<DIn, H, Chips, [Option<Source<bf16, Chips, SD>>; L]>,
    >
where
    swiglu::Down<I>: AxisName,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<H: AxisName, I: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, SF: M, SD: M, TF, TD>
    Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, Weight<SF, Chips, TF>>,
        Linear<DIn, H, Chips, Weight<SD, Chips, TD>>,
    >
where
    swiglu::Down<I>: AxisName,
    TF: Target<HostReader<bf16, m![{ Chips }, { m![G, H] }]>>,
    TD: Target<HostReader<bf16, m![{ Chips }, { m![H, DIn] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<
    H: AxisName,
    I: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    XF: Memory,
    XD: Memory,
> Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, BlockScaled<H, G, f8e4m3, f32, m![G, 1 # 8], (), Chips, XF>>,
        Linear<DIn, H, Chips, BlockScaled<DIn, H, f8e4m3, f32, m![H, 1 # 8], (), Chips, XD>>,
    >
where
    swiglu::Down<I>: AxisName,
    (
        XF::Tensor<f8e4m3, Chips, m![G, H]>,
        XF::Tensor<f32, Chips, m![G, 1 # 8]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![G, H] }]>,
        HostReader<f32, m![{ Chips }, { m![G, 1 # 8] }]>,
    )>,
    (
        XD::Tensor<f8e4m3, Chips, m![H, DIn]>,
        XD::Tensor<f32, Chips, m![H, 1 # 8]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![H, DIn] }]>,
        HostReader<f32, m![{ Chips }, { m![H, 1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                quant::load_joined_block_scaled::<H, G, Chips, XF, 2>(l, ["gate_proj", "up_proj"])
                    .map(|weight| Linear {
                        affine: Affine::new(weight, ()),
                        shape: PhantomData,
                    })
            },
            |l| {
                quant::load_joined_block_scaled::<DIn, H, Chips, XD, 1>(l, ["down_proj"]).map(
                    |weight| Linear {
                        affine: Affine::new(weight, ()),
                        shape: PhantomData,
                    },
                )
            },
        )
    }
}

leaves! {
    [F, D; H: AxisName, I: AxisName] swiglu::Mlp<H, I, F, D> where [swiglu::Down<I>: AxisName];
    In<X> = swiglu::Mlp<H, I, F::In<X>, D::In<X>>;
    swiglu::Mlp::new { gate_up: F, down: D }
}
