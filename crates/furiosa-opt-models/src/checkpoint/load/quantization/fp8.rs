//! [`Load`] of [`Scaled`] weights of E4M3 codes.

mod stored;

use std::marker::PhantomData;

use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Depth;
use furiosa_opt_kernels::tensor::quantization::{
    BlockScales, Cancelled, ProjectionPart, Quantization, Scaled, WeightShape,
};
use furiosa_opt_std::prelude::*;

use super::online::QuantizedSource;
use crate::Error;
use crate::checkpoint::load::{HostReader, RawReader, Target, padded};
use crate::checkpoint::tree::Leaf;
use crate::checkpoint::{Children, Load, Loader, Reader};

// Scaled in [output, input] order

trait ChannelMatrix {
    type In: AxisName;
    type Out: AxisName;
    type Matrix: M + 'static;
    type Scales: M + 'static;
}

impl<In: AxisName, Out: AxisName> ChannelMatrix for m![Out, In] {
    type In = In;
    type Out = Out;
    type Matrix = m![Out, In];
    type Scales = m![Out, 1 # 8];
}

impl<const N: usize, In: AxisName, Out: AxisName> ChannelMatrix for m![{ Symbol<Depth<N>> }, { m![Out, In] }] {
    type In = In;
    type Out = Out;
    type Matrix = m![Out, In];
    type Scales = m![Out, 1 # 8];
}

impl<W, S> Load for Scaled<W, S, { Quantization::Fp8Channel }>
where
    W: Leaf<Scalar = f8e4m3>,
    W::Element: ChannelMatrix,
    S: Leaf<Scalar = f32, Chip = W::Chip>,
    (W, S): Target<(
        HostReader<f8e4m3, m![{ W::Chip }, { <W::Element as ChannelMatrix>::Matrix }]>,
        HostReader<f32, m![{ W::Chip }, { <W::Element as ChannelMatrix>::Scales }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        type In<W> = <<W as Leaf>::Element as ChannelMatrix>::In;
        type Out<W> = <<W as Leaf>::Element as ChannelMatrix>::Out;
        type Matrix<W> = <<W as Leaf>::Element as ChannelMatrix>::Matrix;
        type Scales<W> = <<W as Leaf>::Element as ChannelMatrix>::Scales;
        loader.strict(|l| {
            let (codes, scales) = l.leaf(|l| {
                let (codes, scales) = QuantizedSource::load::<In<W>, Out<W>>(l)?.readers();
                Ok((
                    codes.replicated::<W::Chip, m![{ W::Chip }, { Matrix<W> }]>(),
                    scales
                        .map(padded::<8>)
                        .replicated::<W::Chip, m![{ W::Chip }, { Scales<W> }]>(),
                ))
            })?;
            Ok(Self {
                codes,
                scales,
                extra: (),
            })
        })
    }
}

/// The values of each of `parts` in turn.
fn concatenated<D: 'static>(parts: Vec<RawReader<D>>) -> RawReader<D> {
    Reader::new(move || {
        let parts = parts.iter().map(Reader::read);
        Ok(parts
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect())
    })
}

/// Joins `N` checkpoint projections in output-row order into one channel-scaled FP8 weight.
pub(in crate::checkpoint::load) fn load_joined<
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    W,
    S,
    const N: usize,
>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<Scaled<W, S, { Quantization::Fp8Channel }>, Error>
where
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![Out, In] }]>,
        HostReader<f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
    )>,
{
    let (codes, scales) = loader.leaf(|l| {
        let mut children = Children::default();
        let parts = names
            .iter()
            .map(|name| {
                let load = QuantizedSource::load::<In, ProjectionPart<Out, N>>;
                children.ask(l.field(name, name, load))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
        let (codes, scales) = parts.into_iter().map(QuantizedSource::readers).unzip();
        Ok((
            concatenated(codes).replicated::<Chips, m![{ Chips }, { m![Out, In] }]>(),
            concatenated(scales)
                .map(padded::<8>)
                .replicated::<Chips, m![{ Chips }, { m![Out, 1 # 8] }]>(),
        ))
    })?;
    Ok(Scaled {
        codes,
        scales,
        extra: (),
    })
}

fn block_scales<In: AxisName, Out: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { BlockScales<In, Out> }]>, Error> {
    let scope = loader.name();
    let names = stored::SPELLINGS.map(|spelling| match scope.as_str() {
        "" => spelling.to_string(),
        scope => format!("{scope}.{spelling}"),
    });
    let grid = stored::grid::<m![In], m![Out]>(loader, names)?;
    let scales = grid.map(|grid| stored::pairs::<In, Out>(&grid));
    Ok(scales.replicated::<C, _>())
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, W, S> Load
    for Scaled<W, S, { Quantization::FP8_BLOCK }>
where
    W: Load + Leaf<Scalar = f8e4m3, Chip = Chips, Element = m![Out, In]>,
    S: Target<HostReader<f32, m![{ Chips }, { BlockScales<In, Out> }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let codes = children.ask(l.field("codes", "weight", W::load))?;
            let scales =
                children.ask(l.field("scales", "", |l| l.leaf(block_scales::<In, Out, Chips>)))?;
            let (codes, scales) = children.node(codes.zip(scales))?;
            Ok(Self {
                codes,
                scales,
                extra: (),
            })
        })
    }
}

// Scaled in a device layout

fn exact_folded_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>, Error> {
    let (codes, rows) = stored::folded::<In, Out>(loader)?;
    let name = loader.name();
    let exact: RawReader<f8e4m3> = Reader::new(move || {
        let rows = rows.read()?;
        let exact = |(index, code): (usize, f8e4m3)| {
            let value = f64::from(code.to_f32()) * f64::from(rows[index / In::SIZE]);
            let folded = f8e4m3::from_f32(value as f32);
            (f64::from(folded.to_f32()) == value).then_some(folded)
        };
        codes.read()?
            .into_iter()
            .enumerate()
            .map(exact)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::InvalidData {
                name: name.clone(),
                reason: "a row's block scale does not fold into its E4M3 codes exactly, and the form holds no row scales".into(),
            })
    });
    Ok(exact.replicated::<Chip, _>())
}

fn cancelled_folded_reader<In: M + 'static, Heads: AxisName, Head: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>, Error> {
    let (codes, rows) = stored::folded::<In, m![Heads, Head]>(loader)?;
    let name = loader.name();
    let shared = Reader::new(move || {
        let shared = |head: &[f32]| head.iter().all(|&row| row == head[0]);
        match rows.read()?.chunks_exact(Head::SIZE).all(shared) {
            true => codes.read(),
            false => Err(Error::InvalidData {
                name: name.clone(),
                reason: "the rows of a head hold different block scales".into(),
            }),
        }
    });
    Ok(shared.replicated::<Chip, _>())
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
    let (codes, rows) = stored::folded::<In, Out>(loader)?;
    Ok((codes.replicated::<Chip, _>(), rows.replicated::<Chip, _>()))
}

impl<In: M + 'static, Out: M + 'static, W> Load
    for Scaled<W, (), { Quantization::FP8_BLOCK }, WeightShape<In, Out>>
where
    W: Target<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self {
            codes: loader.leaf(exact_folded_reader::<In, Out>)?,
            scales: (),
            extra: PhantomData,
        })
    }
}

impl<In: M + 'static, Heads: AxisName, Head: AxisName, W> Load
    for Scaled<W, Cancelled, { Quantization::FP8_BLOCK }, WeightShape<In, m![Heads, Head]>>
where
    W: Target<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self {
            codes: loader.leaf(cancelled_folded_reader::<In, Heads, Head>)?,
            scales: Cancelled,
            extra: PhantomData,
        })
    }
}

/// Block scales folded under each output row's largest, the one scale a row keeps.
impl<In: M + 'static, Out: M + 'static, W, S: Leaf<Scalar = f32>> Load
    for Scaled<W, S, { Quantization::FP8_BLOCK }, WeightShape<In, Out>>
where
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = loader.leaf(folded_pair_reader::<In, Out>)?;
        Ok(Self {
            codes,
            scales,
            extra: PhantomData,
        })
    }
}

/// A scalar that holds a checkpoint's channel scales exactly.
trait ChannelScale: MaterializableScalar + Copy {
    fn channels<In: M + 'static, Out: M + 'static>(
        loader: &mut Loader<'_>,
    ) -> Result<(RawReader<f8e4m3>, RawReader<Self>), Error>;
}

impl ChannelScale for f32 {
    /// The checkpoint's channel scales as stored. APPROX for a grid of block scales: each row takes its
    /// largest one, and codes of its other blocks round again under it.
    fn channels<In: M + 'static, Out: M + 'static>(
        loader: &mut Loader<'_>,
    ) -> Result<(RawReader<f8e4m3>, RawReader<Self>), Error> {
        let grid = stored::SPELLINGS.iter().any(|spelling| {
            let scales = loader.source().header(&loader.sibling(spelling));
            scales.is_some_and(|(_, shape)| shape != [Out::SIZE, 1])
        });
        match grid {
            true => stored::folded::<In, Out>(loader),
            false => stored::channels::<In, Out>(loader),
        }
    }
}

impl ChannelScale for bf16 {
    fn channels<In: M + 'static, Out: M + 'static>(
        loader: &mut Loader<'_>,
    ) -> Result<(RawReader<f8e4m3>, RawReader<Self>), Error> {
        stored::channels_bf16::<In, Out>(loader)
    }
}

impl<In: M + 'static, Out: M + 'static, W, S: Leaf<Scalar: ChannelScale>> Load
    for Scaled<W, S, { Quantization::Fp8Channel }, WeightShape<In, Out>>
where
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<S::Scalar, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = loader.field("weight", "weight", |l| {
            l.leaf(|l| {
                let (codes, scales) = S::Scalar::channels::<In, Out>(l)?;
                Ok((
                    codes.replicated::<Chip, m![{ Chip }, { m![{ Out }, { In }] }]>(),
                    scales.replicated::<Chip, m![{ Chip }, { Out }]>(),
                ))
            })
        })?;
        Ok(Self {
            codes,
            scales,
            extra: PhantomData,
        })
    }
}
