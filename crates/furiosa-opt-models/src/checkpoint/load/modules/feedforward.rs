//! [`Load`] implementations for feed-forward modules and the routing of experts.

use crate::Error;
use crate::checkpoint::load::quantization::fp8::load_joined;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::modules::activation::SwiGlu;
use furiosa_opt_kernels::modules::feedforward::{Mlp, moe::TopK};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::quantization::{ProjectionPart, Quantization, Scaled};
use furiosa_opt_std::prelude::*;

impl<
    Up: Load,
    Activation: Load,
    Down: Load,
    Gate: Load,
    Product: Load,
    const UP: &'static str,
    const DOWN: &'static str,
> Load for Mlp<Up, Activation, Down, Gate, Product, UP, DOWN>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(&[], Self::build)
    }
}

// Mlp around SwiGlu

fn load_swiglu<F, D>(
    loader: &mut Loader<'_>,
    gate_up: impl FnOnce(&mut Loader<'_>) -> Result<F, Error>,
    down: impl FnOnce(&mut Loader<'_>) -> Result<D, Error>,
) -> Result<Mlp<F, SwiGlu, D>, Error> {
    loader.strict(|l| {
        let mut children = Children::default();
        let gate_up = children.ask(gate_up(l))?;
        let down = children.ask(down(l))?;
        let (gate_up, down) = children.node(gate_up.zip(down))?;
        Ok(Mlp {
            gate_proj: (),
            fc1: gate_up,
            activation: SwiGlu,
            multiply: (),
            fc2: down,
        })
    })
}

impl<H, G, DIn, Chips, F, D> Load
    for Mlp<
        Linear<Weight<H, G, Chips, Source<bf16, Chips, F>>>,
        SwiGlu,
        Linear<Weight<DIn, H, Chips, Source<bf16, Chips, D>>>,
    >
where
    H: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    F: M + 'static,
    D: M + 'static,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        /// The rows of the projections `names` in turn.
        fn projections<In, Out, Chips, Element, const N: usize>(
            loader: &mut Loader<'_>,
            names: [&'static str; N],
        ) -> Result<Linear<Weight<In, Out, Chips, Source<bf16, Chips, Element>>>, Error>
        where
            In: AxisName,
            Out: AxisName,
            Chips: M + 'static,
            Element: M + 'static,
        {
            let joined = loader.leaf(|l| {
                let mut children = Children::default();
                let parts = names
                    .iter()
                    .map(|name| {
                        children.ask(l.field(name, |l| {
                            l.field("weight", |l| {
                                l.host::<
                                    bf16,
                                    m![{ Symbol<ProjectionPart<Out, N>> }, In],
                                    m![{ Chips }, { Symbol<ProjectionPart<Out, N>> }, In],
                                >()
                            })
                        }))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
                let share = ProjectionPart::<Out, N>::SIZE * In::SIZE;
                let rows = Reader::new(move || {
                    let parts = parts
                        .iter()
                        .map(|reader| Ok(reader.read()?.into_vec()))
                        .collect::<Result<Vec<Vec<bf16>>, Error>>()?;
                    let rows: Vec<bf16> = (0..Chips::SIZE)
                        .flat_map(|chip| {
                            parts.iter().map(move |part| &part[chip * share..][..share])
                        })
                        .flatten()
                        .copied()
                        .collect();
                    Ok(rows)
                });
                Ok(rows.host::<m![{ Chips }, { m![Out, In] }]>())
            })?;
            Ok(Linear::new(Weight::new(joined), ()))
        }

        load_swiglu(
            loader,
            |l| projections(l, ["gate_proj", "up_proj"]),
            |l| projections(l, ["down_proj"]),
        )
    }
}

/// E4M3 codes of `Codes` cells on each chip and the scale of each row.
type ChannelScaled<Chips, Codes, Scales> =
    Scaled<Source<f8e4m3, Chips, Codes>, Source<f32, Chips, Scales>, { Quantization::Fp8Channel }>;

impl<H, G, DIn, Chips, CG, SG, CD, SD> Load
    for Mlp<
        Linear<Weight<H, G, Chips, ChannelScaled<Chips, CG, SG>>>,
        SwiGlu,
        Linear<Weight<DIn, H, Chips, ChannelScaled<Chips, CD, SD>>>,
    >
where
    H: AxisName,
    G: AxisName,
    DIn: AxisName,
    Chips: M + 'static,
    CG: M + 'static,
    SG: M + 'static,
    CD: M + 'static,
    SD: M + 'static,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_swiglu(
            loader,
            |l| {
                load_joined::<H, G, _, _, _, 2>(l, ["gate_proj", "up_proj"])
                    .map(|joined| Linear::new(Weight::new(joined), ()))
            },
            |l| {
                load_joined::<DIn, H, _, _, _, 1>(l, ["down_proj"])
                    .map(|joined| Linear::new(Weight::new(joined), ()))
            },
        )
    }
}

// TopK

impl<Experts: AxisName, Selected, C: M + 'static> Load
    for TopK<Experts, Selected, C, Source<i32, C, m![Experts]>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("ranks", |l| {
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
