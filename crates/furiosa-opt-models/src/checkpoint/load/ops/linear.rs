//! [`Load`] implementations for linear, split, modulation, tiled NVFP4, and SwiGLU ops.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::ops::linear::modulation::{self, HeadModulation, Modulations, ShiftScale};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::output::{self, Output};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::panels::{self, Panels};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::qkv::{self, QkvProjection};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::{Scales, Weights, mlp};
use furiosa_opt_kernels::ops::linear::split::{
    Biased, Embedding, Frequency, Precise, Resident, TimeEmbedding,
};
use furiosa_opt_kernels::ops::linear::{Affine, Blocked, Linear, PerHead};
use furiosa_opt_kernels::ops::swiglu::{
    self,
    spans::{self, Term, fp8::channel},
};
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quantization::{
    BlockScaled, ProjectionPart, fp8, nvfp4,
    split::{Sides, Stacked},
};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use crate::Error;
use crate::checkpoint::load::decode::lay_out;
use crate::checkpoint::load::{
    HostReader, RawReader, Target, host_vec, load_host, load_host_const, load_pair, load_triple,
    mapped, quantization, ready_vec, replicated, split,
};
use crate::checkpoint::quantization::{fp8_channels_bf16, fp8_folded, nvfp4_codes, nvfp4_scales};
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::tensor::Dtype;

impl<Matrix: Load, Offset: Load> Load for Affine<Matrix, Offset> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<T: Load, In: AxisName, Out: AxisName, Chips: M> Load for Linear<In, Out, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<W: Load, B: Load, In: AxisName, Out: AxisName, H: AxisName, Chips: M> Load
    for PerHead<In, Out, H, Chips, W, B>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<L: Load, Block> Load for Blocked<L, Block> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// split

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
        let (high, low) = weight
            .into_iter()
            .map(split)
            .unzip::<_, _, Vec<_>, Vec<_>>();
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

impl<Matrix: Load, Offset: Load, In: AxisName, Out: AxisName, Chips: M> Load
    for Biased<In, Out, Chips, Matrix, Offset>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// split::Precise

impl<In: AxisName, Out: AxisName, Chips: M + 'static, Matrix, Offset> Load
    for Precise<In, Out, Chips, Matrix, Offset>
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
                let (high, low) = weight
                    .into_iter()
                    .map(split)
                    .unzip::<_, _, Vec<_>, Vec<_>>();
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

// split::Embedding

impl<In: AxisName, Out: AxisName, Chips: M + 'static, Matrix, Offset> Load
    for Embedding<In, Out, Chips, Matrix, Offset>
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

impl<E: Load> Load for Resident<E> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// split::TimeEmbedding

impl<Hidden: AxisName, Out: AxisName, Chips: M + 'static, First, Second, Frequencies> Load
    for TimeEmbedding<Hidden, Out, Chips, First, Second, Frequencies>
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

fn shares<W: AxisName, L: AxisName, Chips: M, V: Copy + Default + Send + Sync>(
    stored: &[V],
    row: usize,
) -> Vec<V> {
    const {
        assert!(
            W::SIZE > 0 && L::SIZE > 0 && (L::SIZE == W::SIZE || Chips::SIZE * L::SIZE == W::SIZE)
        );
    }
    let part = L::SIZE * row;
    let chip_len = stored.chunks_exact(W::SIZE * row).len() * part;
    let mut out = vec![V::default(); Chips::SIZE * chip_len];
    if chip_len == 0 {
        return out;
    }
    out.par_chunks_exact_mut(chip_len)
        .enumerate()
        .for_each(|(chip, dst)| {
            let start = if L::SIZE == W::SIZE { 0 } else { chip * part };
            for (src, to) in stored
                .chunks_exact(W::SIZE * row)
                .zip(dst.chunks_exact_mut(part))
            {
                to.copy_from_slice(&src[start..][..part]);
            }
        });
    out
}

fn modulation_weight<In: AxisName, W: AxisName, Chips: M + 'static, L: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, In] }]>, Error> {
    let (name, (dtype, stored)) = loader.header()?;
    let shape = [Modulations::<W>::SIZE, In::SIZE];
    if !matches!(dtype, Dtype::Bf16 | Dtype::F32) || stored != shape {
        return Err(Error::InvalidData {
            name,
            reason: format!("{dtype} of shape {stored:?}, the leaf holds BF16 of shape {shape:?}"),
        });
    }
    let stored = loader.stored(&name);
    Ok(Arc::new(move || {
        let view = stored.view();
        let weight = Checkpoint::bf16(&view, &name)?;
        let rows = shares::<W, L, Chips, u8>(&weight, In::SIZE * size_of::<bf16>());
        Checkpoint::packed(rows).map_err(|reason| Error::InvalidData {
            name: name.clone(),
            reason,
        })
    }))
}

fn modulation_bias<W: AxisName, Chips: M + 'static, L: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, 1 # 8] }]>, Error> {
    let bias = loader.floats(&[Modulations::<W>::SIZE])?;
    Ok(host_vec(mapped(bias, |bias: Vec<f32>| {
        widened(shares::<W, L, Chips, f32>(&bias, 1))
    })))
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

// modulation::Projection

impl<In: AxisName, W: AxisName, Chips: M + 'static, L: AxisName, T, B> Load
    for modulation::Projection<In, W, Chips, L, T, B>
where
    T: Target<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, In] }]>>,
    B: Target<HostReader<f32, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, 1 # 8] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                load_host(l, modulation_weight::<In, W, Chips, L>)
            }))?;
            let bias = children.ask(l.field("bias", "bias", |l| {
                load_host(l, modulation_bias::<W, Chips, L>)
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

// nvfp4::tiled::QkvProjection

impl<H: AxisName, O: AxisName, X: Memory> Load for QkvProjection<H, O, X>
where
    Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

// nvfp4::tiled::Panels

impl<I: AxisName, O: AxisName, X: Memory> Load for Panels<I, O, X>
where
    Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

// nvfp4::tiled::Output

impl<I: AxisName, O: AxisName, X: Memory> Load for Output<I, O, X>
where
    Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<I, O, output::Stored<I, O>, output::StoredScales<I, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

// nvfp4::tiled::mlp::Down

impl<I: AxisName, O: AxisName, X: Memory> Load for mlp::Down<I, O, X>
where
    Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

// nvfp4::tiled::mlp

impl<H: AxisName, I: AxisName, X: Memory> Load
    for swiglu::Mlp<H, I, mlp::GateUp<H, I, X>, mlp::Down<I, H, X>>
where
    swiglu::Down<I>: AxisName,
    Panels<H, I, X>: Load,
    mlp::Down<I, H, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                l.strict(|l| {
                    let mut children = Children::default();
                    let gate_proj =
                        children.ask(l.field("gate_proj", "gate_proj", Panels::load))?;
                    let up_proj = children.ask(l.field("up_proj", "up_proj", Panels::load))?;
                    let (gate_proj, up_proj) = children.node(gate_proj.zip(up_proj))?;
                    Ok(mlp::GateUp { gate_proj, up_proj })
                })
            },
            |l| l.field("down_proj", "down_proj", mlp::Down::load),
        )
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

impl<H: AxisName, I: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, SF: M, SD: M, TF, TD>
    Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, Parameter<SF, Chips, TF>>,
        Linear<DIn, H, Chips, Parameter<SD, Chips, TD>>,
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

impl<H: AxisName, I: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, X: Memory> Load
    for swiglu::Mlp<
        H,
        I,
        Linear<H, G, Chips, BlockScaled<H, G, f8e4m3, f32, m![G, 1 # 8], (), Chips, X>>,
        Linear<DIn, H, Chips, BlockScaled<DIn, H, f8e4m3, f32, m![H, 1 # 8], (), Chips, X>>,
    >
where
    swiglu::Down<I>: AxisName,
    (
        X::Tensor<f8e4m3, Chips, m![G, H]>,
        X::Tensor<f32, Chips, m![G, 1 # 8]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![G, H] }]>,
        HostReader<f32, m![{ Chips }, { m![G, 1 # 8] }]>,
    )>,
    (
        X::Tensor<f8e4m3, Chips, m![H, DIn]>,
        X::Tensor<f32, Chips, m![H, 1 # 8]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![H, DIn] }]>,
        HostReader<f32, m![{ Chips }, { m![H, 1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                quantization::load_joined_block_scaled::<H, G, Chips, X, 2>(
                    l,
                    ["gate_proj", "up_proj"],
                )
                .map(|weight| Linear {
                    affine: Affine::new(weight, ()),
                    shape: PhantomData,
                })
            },
            |l| {
                quantization::load_joined_block_scaled::<DIn, H, Chips, X, 1>(l, ["down_proj"]).map(
                    |weight| Linear {
                        affine: Affine::new(weight, ()),
                        shape: PhantomData,
                    },
                )
            },
        )
    }
}

// swiglu::spans::fp8

/// The values of `first`, then those of `second`.
fn concatenated<D: Copy + 'static>(first: RawReader<D>, second: RawReader<D>) -> RawReader<D> {
    Arc::new(move || Ok([first()?, second()?].concat()))
}

impl<H: AxisName, I: AxisName, X: Memory> Load
    for swiglu::Mlp<H, I, spans::fp8::GateUpWeights<H, I, X>, spans::fp8::DownWeights<H, I, X>>
where
    swiglu::Down<I>: AxisName,
    (
        X::Tensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>>,
        X::Tensor<f32, Chip, m![Term, I]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![Term, I, H] }]>,
        HostReader<f32, m![{ Chip }, { m![Term, I] }]>,
    )>,
    (
        X::Tensor<f8e4m3, Chip, spans::fp8::Stored<H, I>>,
        X::Tensor<f32, Chip, m![H]>,
    ): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![H, I] }]>,
        HostReader<f32, m![{ Chip }, { m![H] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                let (codes, scales) = load_pair(l, |l| {
                    let mut children = Children::default();
                    let gate = children.ask(l.field("gate_proj", "gate_proj", |l| {
                        l.field("weight", "weight", fp8_folded::<m![H], m![I]>)
                    }))?;
                    let up = children.ask(l.field("up_proj", "up_proj", |l| {
                        l.field("weight", "weight", fp8_folded::<m![H], m![I]>)
                    }))?;
                    let ((gate, gates), (up, ups)) = children.node(gate.zip(up))?;
                    Ok((
                        replicated::<Chip, _, m![{ Chip }, { m![Term, I, H] }]>(concatenated(
                            gate, up,
                        )),
                        replicated::<Chip, _, m![{ Chip }, { m![Term, I] }]>(concatenated(
                            gates, ups,
                        )),
                    ))
                })?;
                Ok(spans::fp8::GateUpWeights(codes, scales))
            },
            |l| {
                let (codes, scales) = load_pair(l, |l| {
                    let (codes, scales) = l.field("down_proj", "down_proj", |l| {
                        l.field("weight", "weight", fp8_folded::<m![I], m![H]>)
                    })?;
                    Ok((
                        replicated::<Chip, _, m![{ Chip }, { m![H, I] }]>(codes),
                        replicated::<Chip, _, m![{ Chip }, { m![H] }]>(scales),
                    ))
                })?;
                Ok(spans::fp8::DownWeights(codes, scales))
            },
        )
    }
}

// swiglu::spans::fp8::channel

/// The panels of `N` times `B` inputs of `codes` from `offset` of each owner, on every chip.
fn stored_panels<H: AxisName, I: AxisName, const B: usize, const N: usize>(
    codes: RawReader<f8e4m3>,
    offset: usize,
) -> HostReader<f8e4m3, m![{ Chip }, { channel::Stored<H, B, N> }]> {
    mapped(codes, move |codes: Vec<f8e4m3>| {
        let layout = <m![{ Chip }, { channel::Stored<H, B, N> }]>::to_value();
        HostTensor::try_from(lay_out(
            channel::panels::<H, I, B, N>(&codes, offset),
            &layout,
        ))
        .expect("layout preserves byte length")
    })
}

impl<H: AxisName, I: AxisName, WF, SF, WD0, WD1, SD> Load
    for swiglu::Mlp<
        H,
        I,
        fp8::ChannelScaled<m![H], m![Term, I], WF, SF, fp8::Channel>,
        fp8::ChannelScaled<m![I], m![H], (WD0, WD1), SD, fp8::Channel>,
    >
where
    swiglu::Down<I>: AxisName,
    (WF, SF): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![Term, I, H] }]>,
        HostReader<bf16, m![{ Chip }, { m![Term, I] }]>,
    )>,
    (WD0, WD1, SD): Target<(
        HostReader<f8e4m3, m![{ Chip }, { channel::Stored<H, 64, 3> }]>,
        HostReader<f8e4m3, m![{ Chip }, { channel::Stored<H, 32, 1> }]>,
        HostReader<bf16, m![{ Chip }, H]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                let (codes, scales) = load_pair(l, |l| {
                    let mut children = Children::default();
                    let gate = children.ask(l.field("gate_proj", "gate_proj", |l| {
                        l.field("weight", "weight", fp8_channels_bf16::<m![H], m![I]>)
                    }))?;
                    let up = children.ask(l.field("up_proj", "up_proj", |l| {
                        l.field("weight", "weight", fp8_channels_bf16::<m![H], m![I]>)
                    }))?;
                    let ((gate, gates), (up, ups)) = children.node(gate.zip(up))?;
                    Ok((
                        replicated::<Chip, _, m![{ Chip }, { m![Term, I, H] }]>(concatenated(
                            gate, up,
                        )),
                        replicated::<Chip, _, m![{ Chip }, { m![Term, I] }]>(concatenated(
                            gates, ups,
                        )),
                    ))
                })?;
                Ok(fp8::ChannelScaled::new(codes, scales))
            },
            |l| {
                let (full, tail, scales) = load_triple(l, |l| {
                    let (codes, scales) = l.field("down_proj", "down_proj", |l| {
                        l.field("weight", "weight", fp8_channels_bf16::<m![I], m![H]>)
                    })?;
                    Ok((
                        stored_panels::<H, I, 64, 3>(Arc::clone(&codes), 0),
                        stored_panels::<H, I, 32, 1>(codes, 192),
                        replicated::<Chip, _, m![{ Chip }, H]>(scales),
                    ))
                })?;
                Ok(fp8::ChannelScaled::new((full, tail), scales))
            },
        )
    }
}
