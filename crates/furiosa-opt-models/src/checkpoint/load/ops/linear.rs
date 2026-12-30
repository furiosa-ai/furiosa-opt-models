//! [`Load`] implementations for linear, split, modulation, tiled NVFP4, and SwiGLU functional.

use crate::Error;
use crate::checkpoint::load::{HostReader, RawReader, Target, quantization};
use crate::checkpoint::quantization::{CodeMatrix, nvfp4_codes, nvfp4_scales};
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::{Dtype, TensorView};
use furiosa_opt_kernels::functional::linear::modulation::ShiftScale;
use furiosa_opt_kernels::models::diffusion::minimax_h3::split::{
    Embedding, Frequency, Precise, Sides, Stacked, TimeEmbedding,
};
use furiosa_opt_kernels::modules::activation::SwiGlu;
use furiosa_opt_kernels::modules::diffusion::HeadModulation;
use furiosa_opt_kernels::modules::feedforward::Mlp;
use furiosa_opt_kernels::modules::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::quantization::{
    Activations, ProjectionPart, Quantization, ScalePoint, Scaled, Shape,
};
use furiosa_opt_kernels::tensor::{Chip, Parameter};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub(in crate::checkpoint::load) fn split(value: f32) -> (bf16, bf16) {
    let high = bf16::from_f32(value);
    (high, bf16::from_f32(value - high.to_f32()))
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
    let coefficients = weight.map(|weight| {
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
    Ok((coefficients.host(), bias.host()))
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
        let (weight, bias) = loader.leaf(|l| {
            let (weight, bias) = read_stored::<In, Out>(l)?;
            let stacked = weight.map(|weight| {
                let (high, low) = weight
                    .into_iter()
                    .map(split)
                    .unzip::<_, _, Vec<_>, Vec<_>>();
                [high, low].concat()
            });
            Ok((
                stacked.host::<m![{ Symbol<Stacked<Out>> }, In]>(),
                bias.host::<m![Out]>(),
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
        let (weight, bias) = loader.leaf(embedding_pair::<In, Out>)?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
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
                l.constant(|_| {
                    let values: Vec<f32> = (0..Frequency::SIZE)
                        .map(|j| (-(10000f32.ln()) * j as f32 / Frequency::SIZE as f32).exp())
                        .collect();
                    Ok(Reader::ready(values).host::<m![Frequency]>())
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
    Ok(bias.map(widened).replicated::<C, _>())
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
                l.leaf(widened_reader::<ShiftScale<W>, Chips>)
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

/// An NVFP4 weight's scales, one for each 16 inputs of an output, in the order of codes `E`.
pub(in crate::checkpoint::load) fn block_scales<E: CodeMatrix>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, E::Scales>, Error> {
    let shape = [E::Out::SIZE, E::In::SIZE / 16];
    loader.reader(
        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
            true => Ok(()),
            false => Err(format!("expected F8_E4M3 {shape:?}")),
        },
        |view| match view.data().iter().any(|&v| v & 0x7f == 0x7f || v > 0x80) {
            true => Err("block scales must be finite and nonnegative".into()),
            false => TensorView::packed(E::lay(view.data())),
        },
    )
}

fn tiled_scale_reader(loader: &mut Loader<'_>) -> Result<HostReader<f32, m![1 # 8]>, Error> {
    let [_, output] = nvfp4_scales(loader, ["input_scale", "weight_scale_2"])?;
    Ok(Reader::ready(vec![output, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).host())
}

// nvfp4::tiled::Weights

impl<I: AxisName, O: AxisName, W, B, T> Load
    for Scaled<W, B, { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) }, (T, Shape<I, O>)>
where
    W: Target<HostReader<f4e2m1, m![{ Chip }, { m![O, I] }]>>,
    B: Target<HostReader<f8e4m3, m![O, I / 16]>>,
    T: Target<HostReader<f32, m![1 # 8]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let codes = children
                .ask(l.field("codes", "weight", |l| l.leaf(nvfp4_codes::<Chip, m![O, I]>)))?;
            let scales = children.ask(l.field("scales", "weight_scale", |l| {
                l.leaf(block_scales::<m![O, I]>)
            }))?;
            let extra = children.ask(l.field("extra", "", |l| l.leaf(tiled_scale_reader)))?;
            let ((codes, scales), extra) = children.node(codes.zip(scales).zip(extra))?;
            Ok(Self {
                codes,
                scales,
                extra: (extra, PhantomData),
            })
        })
    }
}

// feedforward::Mlp around SwiGlu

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
                    l.host::<bf16, m![{ Rows<Out, N> }, In], m![{ Chips }, { Rows<Out, N> }, In]>()
                })
            });
            children.ask(item)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
    let share = ProjectionPart::<Out, N>::SIZE * In::SIZE;
    Ok(Reader::new(move || {
        let parts = parts
            .iter()
            .map(|reader| Ok(reader.read()?.into_vec()))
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
    loader
        .leaf(|l| joined_bf16::<In, Out, Chips, N>(l, names))
        .map(|weight| Linear {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
}

fn load_swiglu<F, D>(
    loader: &mut Loader<'_>,
    gate_up: impl FnOnce(&mut Loader<'_>) -> Result<F, Error>,
    down: impl FnOnce(&mut Loader<'_>) -> Result<D, Error>,
) -> Result<Mlp<F, SwiGlu, D>, Error> {
    loader.strict(|l| {
        let mut children = Children::default();
        let gate_up = children.ask(l.field("gate_up", "", gate_up))?;
        let down = children.ask(l.field("down", "", down))?;
        let (gate_up, down) = children.node(gate_up.zip(down))?;
        Ok(Mlp {
            up: gate_up,
            activation: SwiGlu,
            down,
        })
    })
}

fn load_bf16_mlp<H, G, DIn, Chips, TF, TD>(
    loader: &mut Loader<'_>,
) -> Result<Mlp<Linear<H, G, Chips, TF>, SwiGlu, Linear<DIn, H, Chips, TD>>, Error>
where
    H: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    TF: Target<HostReader<bf16, m![{ Chips }, { m![G, H] }]>>,
    TD: Target<HostReader<bf16, m![{ Chips }, { m![H, DIn] }]>>,
{
    load_swiglu(
        loader,
        |l| load_bf16_projections(l, ["gate_proj", "up_proj"]),
        |l| load_bf16_projections(l, ["down_proj"]),
    )
}

impl<H: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, SF: M + 'static, SD: M + 'static>
    Load
    for Mlp<
        Linear<H, G, Chips, Source<bf16, Chips, SF>>,
        SwiGlu,
        Linear<DIn, H, Chips, Source<bf16, Chips, SD>>,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<H: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, SF: M + 'static, SD: M + 'static>
    Load
    for Mlp<
        Linear<H, G, Chips, Option<Source<bf16, Chips, SF>>>,
        SwiGlu,
        Linear<DIn, H, Chips, Option<Source<bf16, Chips, SD>>>,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<H: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, SF: M, SD: M, TF, TD> Load
    for Mlp<
        Linear<H, G, Chips, Parameter<SF, Chips, TF>>,
        SwiGlu,
        Linear<DIn, H, Chips, Parameter<SD, Chips, TD>>,
    >
where
    TF: Target<HostReader<bf16, m![{ Chips }, { m![G, H] }]>>,
    TD: Target<HostReader<bf16, m![{ Chips }, { m![H, DIn] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_bf16_mlp(loader)
    }
}

impl<H: AxisName, G: AxisName, DIn: AxisName, Chips: M + 'static, CG, SG, CD, SD> Load
    for Mlp<
        Linear<H, G, Chips, Scaled<CG, SG, { Quantization::Fp8Channel }>>,
        SwiGlu,
        Linear<DIn, H, Chips, Scaled<CD, SD, { Quantization::Fp8Channel }>>,
    >
where
    (CG, SG): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![G, H] }]>,
        HostReader<f32, m![{ Chips }, { m![G, 1 # 8] }]>,
    )>,
    (CD, SD): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![H, DIn] }]>,
        HostReader<f32, m![{ Chips }, { m![H, 1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                quantization::load_joined::<H, G, Chips, _, _, 2>(l, ["gate_proj", "up_proj"]).map(
                    |weight| Linear {
                        affine: Affine::new(weight, ()),
                        shape: PhantomData,
                    },
                )
            },
            |l| {
                quantization::load_joined::<DIn, H, Chips, _, _, 1>(l, ["down_proj"]).map(
                    |weight| Linear {
                        affine: Affine::new(weight, ()),
                        shape: PhantomData,
                    },
                )
            },
        )
    }
}
