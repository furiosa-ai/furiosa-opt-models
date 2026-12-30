//! [`Load`] implementations for feed-forward modules and the routing of experts.

use crate::Error;
use crate::checkpoint::load::quantization::fp8::load_joined;
use crate::checkpoint::load::{HostReader, Target};
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::modules::activation::SwiGlu;
use furiosa_opt_kernels::modules::feedforward::{Mlp, moe::TopK};
use furiosa_opt_kernels::modules::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::quantization::{ProjectionPart, Quantization, Scaled};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<Up: Load, Activation: Load, Down: Load> Load for Mlp<Up, Activation, Down> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("up", "fc1"), ("activation", ""), ("down", "fc2")],
            Self::build,
        )
    }
}

// Mlp around SwiGlu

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
                load_joined::<H, G, Chips, _, _, 2>(l, ["gate_proj", "up_proj"]).map(|weight| {
                    Linear {
                        affine: Affine::new(weight, ()),
                        shape: PhantomData,
                    }
                })
            },
            |l| {
                load_joined::<DIn, H, Chips, _, _, 1>(l, ["down_proj"]).map(|weight| Linear {
                    affine: Affine::new(weight, ()),
                    shape: PhantomData,
                })
            },
        )
    }
}

// TopK

impl<Experts: AxisName, Selected, C: M + 'static, Ranks> Load for TopK<Experts, Selected, C, Ranks>
where
    Ranks: Target<HostReader<i32, m![{ C }, { m![Experts] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("ranks", "ranks", |l| {
                l.constant(|_| {
                    let ranks = (0..Experts::SIZE)
                        .map(|index| (Experts::SIZE - 1 - index) as i32)
                        .collect::<Vec<_>>()
                        .repeat(C::SIZE);
                    Ok(Reader::ready(ranks).host::<m![{ C }, { m![Experts] }]>())
                })
            })
            .map(Self::new)
        })
    }
}
