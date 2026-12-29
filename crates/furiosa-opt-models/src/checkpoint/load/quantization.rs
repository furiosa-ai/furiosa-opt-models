//! [`Load`] implementations for [`Parameter`], [`Scaled`], [`Grouped`], [`Bf16Rounded`], and
//! [`Sharded`].

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::Bf16Rounded;
use furiosa_opt_kernels::ops::linear::grouped::{self, Chunk, Grouped};
use furiosa_opt_kernels::ops::linear::sharded::Sharded;
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quantization::{
    Activations, BlockScales, Cancelled, InputScales, ProjectionPart, Quantization, ScalePoint,
    Scaled, Shape,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use super::{
    HostReader, RawReader, Target, load_host, load_host_const, load_pair, load_triple, mapped,
    ready_vec, replicated,
};
use crate::Error;
use crate::checkpoint::quantization::{
    QuantizedSource, SCALE_SPELLINGS, fp8_block_layout, fp8_channels, fp8_channels_bf16,
    fp8_folded, fp8_grid, nvfp4_codes, nvfp4_factor, nvfp4_scales,
};
use crate::checkpoint::transfer::Leaf;
use crate::checkpoint::{Checkpoint, Children, Load, Loader};

const GROUPED_OUTPUT_BLOCK: usize = 32;

impl<T: Load, S: M, Chips: M> Load for Parameter<S, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// Scaled in [output, input] order

impl<In: AxisName, Out: AxisName, Chips: M + 'static, W, S> Load
    for Scaled<W, S, { Quantization::Fp8Channel }>
where
    W: Leaf<Scalar = f8e4m3, Chip = Chips, Element = m![Out, In]>,
    S: Leaf<Scalar = f32, Chip = Chips, Element = m![Out, 1 # 8]>,
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![Out, In] }]>,
        HostReader<f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (codes, scales) = load_pair(l, |l| {
                let (codes, scales) = QuantizedSource::load::<In, Out>(l)?.readers();
                Ok((
                    replicated::<Chips, _, m![{ Chips }, { m![Out, In] }]>(codes),
                    replicated::<Chips, _, m![{ Chips }, { m![Out, 1 # 8] }]>(widened(scales)),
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

/// Each scale in lane 0 of 8.
fn widened(scales: RawReader<f32>) -> RawReader<f32> {
    mapped(scales, |scales: Vec<f32>| {
        let lanes = scales.into_iter();
        lanes
            .flat_map(|scale| [scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .collect()
    })
}

/// The values of each of `parts` in turn.
fn concatenated<D: 'static>(parts: Vec<RawReader<D>>) -> RawReader<D> {
    Arc::new(move || {
        let parts = parts.iter().map(|read| read());
        Ok(parts
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect())
    })
}

/// Joins `N` checkpoint projections in output-row order into one channel-scaled FP8 weight.
pub(super) fn load_joined<In: AxisName, Out: AxisName, Chips: M + 'static, W, S, const N: usize>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<Scaled<W, S, { Quantization::Fp8Channel }>, Error>
where
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chips }, { m![Out, In] }]>,
        HostReader<f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
    )>,
{
    let (codes, scales) = load_pair(loader, |l| {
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
            replicated::<Chips, _, m![{ Chips }, { m![Out, In] }]>(concatenated(codes)),
            replicated::<Chips, _, m![{ Chips }, { m![Out, 1 # 8] }]>(widened(concatenated(
                scales,
            ))),
        ))
    })?;
    Ok(Scaled {
        codes,
        scales,
        extra: (),
    })
}

fn fp8_block_scales<In: AxisName, Out: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { BlockScales<In, Out> }]>, Error> {
    let scope = loader.name();
    let names = SCALE_SPELLINGS.map(|spelling| match scope.as_str() {
        "" => spelling.to_string(),
        scope => format!("{scope}.{spelling}"),
    });
    let grid = fp8_grid::<m![In], m![Out]>(loader, names)?;
    let scales = mapped(grid, |grid: Vec<f32>| fp8_block_layout::<In, Out>(&grid));
    Ok(replicated::<C, _, _>(scales))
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
            let scales = children.ask(l.field("scales", "", |l| {
                load_host(l, fp8_block_scales::<In, Out, Chips>)
            }))?;
            let (codes, scales) = children.node(codes.zip(scales))?;
            Ok(Self {
                codes,
                scales,
                extra: (),
            })
        })
    }
}

/// An NVFP4 weight whose codes the checkpoint stores as `name` and whose tensor scales `extra`
/// loads.
fn load_nvfp4<In: AxisName, Out: AxisName, W, S: Load, const Q: Quantization, Extra>(
    loader: &mut Loader<'_>,
    name: &str,
    extra: impl FnOnce(&mut Loader<'_>) -> Result<Extra, Error>,
) -> Result<Scaled<W, S, Q, Extra>, Error>
where
    W: Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let codes = children.ask(l.field("codes", name, |l| {
            load_host(l, nvfp4_codes::<Chip, In, Out>)
        }))?;
        let scales = children.ask(l.field("scales", "weight_scale", S::load))?;
        let extra = children.ask(l.field("extra", "", extra))?;
        let ((codes, scales), extra) = children.node(codes.zip(scales).zip(extra))?;
        Ok(Scaled {
            codes,
            scales,
            extra,
        })
    })
}

/// The input calibration that a projection of BF16 inputs has no use for.
fn ignore_inputs(loader: &mut Loader<'_>) {
    loader.ignore("input_scale");
    loader.ignore("input_global_scale");
}

/// A compressed-tensors projection, whose global scale divides each coefficient.
impl<In: AxisName, Out: AxisName, W, S: Load, T: Load> Load
    for Scaled<W, S, { Quantization::nvfp4(Activations::Bf16, ScalePoint::Early) }, T>
where
    W: Leaf<Scalar = f4e2m1, Chip = Chip, Element = m![Out, In]>
        + Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_nvfp4::<In, Out, _, _, _, _>(loader, "weight_packed", |l| {
            ignore_inputs(l);
            l.field("scale", "weight_global_scale", T::load)
        })
    }
}

/// A ModelOpt projection of BF16 inputs, whose weight tensor scale multiplies the reduced sum.
impl<In: AxisName, Out: AxisName, W, S: Load, T: Load> Load
    for Scaled<W, S, { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) }, (T, ())>
where
    W: Leaf<Scalar = f4e2m1, Chip = Chip, Element = m![Out, In]>
        + Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_nvfp4::<In, Out, _, _, _, _>(loader, "weight", |l| {
            ignore_inputs(l);
            Ok((l.field("scale", "weight_scale_2", T::load)?, ()))
        })
    }
}

/// The scale of the reduced sum, then those that quantize the inputs and restore them.
fn late_scales(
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

/// A ModelOpt projection whose inputs quantize too, by the checkpoint's calibrated input scale.
impl<In: AxisName, Out: AxisName, W, S: Load, T> Load
    for Scaled<
        W,
        S,
        { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
        (T, InputScales<T>),
    >
where
    W: Leaf<Scalar = f4e2m1, Chip = Chip, Element = m![Out, In]>
        + Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    (T, T, T): Target<(
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_nvfp4::<In, Out, _, _, _, _>(loader, "weight", |l| {
            let (output, global, restore) = load_triple(l, late_scales)?;
            Ok((output, InputScales { global, restore }))
        })
    }
}

// Scaled in a device layout

fn exact_folded_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>, Error> {
    let (codes, rows) = fp8_folded::<In, Out>(loader)?;
    let name = loader.name();
    let exact: RawReader<f8e4m3> = Arc::new(move || {
        let rows = rows()?;
        let exact = |(index, code): (usize, f8e4m3)| {
            let value = f64::from(code.to_f32()) * f64::from(rows[index / In::SIZE]);
            let folded = f8e4m3::from_f32(value as f32);
            (f64::from(folded.to_f32()) == value).then_some(folded)
        };
        codes()?
            .into_iter()
            .enumerate()
            .map(exact)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::InvalidData {
                name: name.clone(),
                reason: "a row's block scale does not fold into its E4M3 codes exactly, and the form holds no row scales".into(),
            })
    });
    Ok(replicated::<Chip, _, _>(exact))
}

fn cancelled_folded_reader<In: M + 'static, Heads: AxisName, Head: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>, Error> {
    let (codes, rows) = fp8_folded::<In, m![Heads, Head]>(loader)?;
    let name = loader.name();
    let shared: RawReader<f8e4m3> = Arc::new(move || {
        let shared = |head: &[f32]| head.iter().all(|&row| row == head[0]);
        match rows()?.chunks_exact(Head::SIZE).all(shared) {
            true => codes(),
            false => Err(Error::InvalidData {
                name: name.clone(),
                reason: "the rows of a head hold different block scales".into(),
            }),
        }
    });
    Ok(replicated::<Chip, _, _>(shared))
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
        replicated::<Chip, _, _>(codes),
        replicated::<Chip, _, _>(rows),
    ))
}

impl<In: M + 'static, Out: M + 'static, W> Load
    for Scaled<W, (), { Quantization::FP8_BLOCK }, Shape<In, Out>>
where
    W: Target<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self {
            codes: load_host(loader, exact_folded_reader::<In, Out>)?,
            scales: (),
            extra: PhantomData,
        })
    }
}

impl<In: M + 'static, Heads: AxisName, Head: AxisName, W> Load
    for Scaled<W, Cancelled, { Quantization::FP8_BLOCK }, Shape<In, m![Heads, Head]>>
where
    W: Target<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self {
            codes: load_host(loader, cancelled_folded_reader::<In, Heads, Head>)?,
            scales: Cancelled,
            extra: PhantomData,
        })
    }
}

/// Block scales folded under each output row's largest, the one scale a row keeps.
impl<In: M + 'static, Out: M + 'static, W, S: Leaf<Scalar = f32>> Load
    for Scaled<W, S, { Quantization::FP8_BLOCK }, Shape<In, Out>>
where
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, folded_pair_reader::<In, Out>)?;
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
    fn channels<In: M + 'static, Out: M + 'static>(
        loader: &mut Loader<'_>,
    ) -> Result<(RawReader<f8e4m3>, RawReader<Self>), Error> {
        fp8_channels::<In, Out>(loader)
    }
}

impl ChannelScale for bf16 {
    fn channels<In: M + 'static, Out: M + 'static>(
        loader: &mut Loader<'_>,
    ) -> Result<(RawReader<f8e4m3>, RawReader<Self>), Error> {
        fp8_channels_bf16::<In, Out>(loader)
    }
}

impl<In: M + 'static, Out: M + 'static, W, S: Leaf<Scalar: ChannelScale>> Load
    for Scaled<W, S, { Quantization::Fp8Channel }, Shape<In, Out>>
where
    (W, S): Target<(
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<S::Scalar, m![{ Chip }, { Out }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = load_pair(loader, |l| {
            let (codes, scales) = S::Scalar::channels::<In, Out>(l)?;
            Ok((
                replicated::<Chip, _, m![{ Chip }, { m![{ Out }, { In }] }]>(codes),
                replicated::<Chip, _, m![{ Chip }, { Out }]>(scales),
            ))
        })?;
        Ok(Self {
            codes,
            scales,
            extra: PhantomData,
        })
    }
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
                    let view = stored.view();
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
                    let view = stored.view();
                    let host = Checkpoint::value::<f32, m![A], m![{ C }, { E }]>(&view, &name)?;
                    Ok(round_host(host))
                }))
            })?;
            Ok(Self::new(tensor))
        })
    }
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
                    let view = stored.view();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::transfer::{HostLeaf, download, load, stage};
    use crate::checkpoint::{Quantization, Storage, View, load_at};
    use crate::tensor::{Dtype, host};
    use furiosa_opt_kernels::tensor::memory::Dram;
    use std::collections::BTreeMap;
    use std::process::{Command, Stdio};

    axes![
        Hidden = 1024,
        Intermediate = 3072,
        GateUp = 6144,
        Queries = 2048,
        Pairs = 1024
    ];

    /// Qwen3-0.6B's key and value heads.
    const KV_HEADS: usize = 8;

    /// The FNV-1a 64 digests of layer 0's codes and of its row scales' FP32 bytes under each
    /// quantization, as torch's quantizer of each framework gives them: of the joined query, key
    /// and value projection (rows joined head by head), the output, gate, up and down projections.
    const LAYER: [[(u64, u64); 5]; 2] = [
        [
            (9294998295025189955, 11282888862993146661),
            (8538269687551517631, 9586696893038224165),
            (9750773197714196190, 16690636256519172901),
            (6311568669608634275, 16690636256519172901),
            (17378256406554666565, 9711946953892844325),
        ],
        [
            (7689942180726729397, 312498989827055998),
            (18129886945720467249, 10671502234385792847),
            (15669421129021200064, 6572636871194389929),
            (18030556371742531049, 6349145977851510309),
            (12342923209435713515, 671045855503459192),
        ],
    ];

    /// A channel-scaled projection of `In`-wide rows to `Out` features.
    type Projection<In, Out, X = Dram> = Scaled<
        <X as Memory>::Tensor<f8e4m3, Chip, m![Out, In]>,
        <X as Memory>::Tensor<f32, Chip, m![Out, 1 # 8]>,
        { Quantization::Fp8Channel },
    >;

    /// A weight's codes and the FP32 bytes of its row scales.
    type Held = (Vec<u8>, Vec<u8>);

    /// Qwen3-0.6B's checkpoint, fetched into the hub cache once.
    fn checkpoint() -> Checkpoint {
        let output = Command::new("uvx")
            .args(["--from", "huggingface-hub", "hf", "download"])
            .args(["Qwen/Qwen3-0.6B", "--revision"])
            .args(["c1899de289a04d12100db370d81485cdf75e47ca", "--quiet"])
            .args(["--include", "*.json", "--include", "*.safetensors"])
            .stderr(Stdio::inherit())
            .output()
            .expect("uvx fetches the test checkpoint");
        assert!(output.status.success(), "the Qwen3-0.6B download failed");
        Checkpoint::open(String::from_utf8(output.stdout).unwrap().trim()).unwrap()
    }

    /// FNV-1a 64 of `bytes`.
    fn digest(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    fn bytes<D: MaterializableScalar, S: M>(tensor: &HostLeaf<D, Chip, S>) -> Vec<u8> {
        let layers = tensor.layers().iter();
        layers
            .flat_map(|image| image.with_chips(Chip::SIZE, |image| image.to_vec()))
            .collect()
    }

    /// What HBM holds once `projection` is loaded, read back.
    fn held<In: AxisName, Out: AxisName>(
        projection: &Projection<In, Out, Storage>,
        device: &mut Device,
    ) -> Held {
        let resident = load::<Projection<In, Out>>(projection, device).unwrap();
        let host = download::<Projection<In, Out>>(&resident, device).unwrap();
        let lanes = bytes(&host.scales);
        let scales = lanes.chunks_exact(8 * size_of::<f32>());
        let scales = scales.flat_map(|lanes| &lanes[..size_of::<f32>()]);
        (bytes(&host.codes), scales.copied().collect())
    }

    /// The projection `name` of layer 0, loaded alone from `source` and read back from HBM.
    fn layer<In: AxisName, Out: AxisName>(
        source: View<'_>,
        name: &str,
        device: &mut Device,
    ) -> Held {
        let name = format!("model.layers.0.{name}");
        held(
            &load_at::<Projection<In, Out, Storage>>(source, &name).unwrap(),
            device,
        )
    }

    /// A load reads no value of a projection it quantizes or of those fused with it. A transfer does:
    /// it refuses a value that is not finite, and scales by the largest magnitude of all three.
    #[test]
    fn quantizes_a_projection_when_it_moves() -> Result<(), Error> {
        let quantized = |query: f32| {
            let stored = [
                ("q_proj", Queries::SIZE, query),
                ("k_proj", Pairs::SIZE, 1.0),
                ("v_proj", Pairs::SIZE, 1.0),
            ];
            let stored = stored
                .into_iter()
                .map(|(name, rows, value)| {
                    let values = bf16::from_f32(value).to_bits().to_le_bytes();
                    let values = values.repeat(rows * Hidden::SIZE);
                    let shape = vec![rows, Hidden::SIZE];
                    let stored =
                        crate::Tensor::<host::Storage>::from_bytes(values, shape, Dtype::Bf16)?;
                    Ok((format!("{name}.weight"), stored))
                })
                .collect::<Result<BTreeMap<_, _>, Error>>()?;
            let source = View::from_tensors(&stored).quantized(Quantization::Fp8Tensor)?;
            let projection = load_at::<Projection<Hidden, Pairs, Storage>>(source, "k_proj")
                .expect("a load reads no value");
            stage::<Projection<Hidden, Pairs>>(&projection)
        };
        assert!(matches!(
            quantized(f32::NAN),
            Err(Error::InvalidData { name, .. }) if name == "q_proj.weight"
        ));
        let projection = quantized(2.0)?;
        let code = f8e4m3::to_buf(&[f8e4m3::from_f32(224.0)]);
        assert!(bytes(&projection.codes).iter().all(|&held| held == code[0]));
        let scale = (2.0_f32 / 448.0).to_le_bytes();
        let scales = bytes(&projection.scales);
        assert!(scales.chunks_exact(32).all(|lanes| lanes[..4] == scale));
        Ok(())
    }

    /// The rows of the query, key and value projections' `parts` joined head by head, as vLLM joins
    /// them: each key and value head's query rows, then its key rows and its value rows.
    fn joined(parts: [&[u8]; 3]) -> Vec<u8> {
        (0..KV_HEADS)
            .flat_map(|at| {
                parts.map(|part| {
                    let share = part.len() / KV_HEADS;
                    &part[at * share..][..share]
                })
            })
            .flatten()
            .copied()
            .collect()
    }

    /// Layer 0's projections, quantized at load, hold torch's codes and scales in HBM: vLLM's
    /// tensor scale shared by the query, key and value rows and by gate and up, SGLang's channel
    /// scales.
    /// The gate and up projections a decoder joins hold the rows of both in turn.
    #[test]
    fn holds_the_codes_and_scales_of_each_quantizer() {
        let checkpoint = checkpoint();
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let device = &mut device;
        for (quantization, expected) in [Quantization::Fp8Tensor, Quantization::Fp8Channel]
            .into_iter()
            .zip(LAYER)
        {
            let source = checkpoint.view().quantized(quantization).unwrap();
            let query = layer::<Hidden, Queries>(source, "self_attn.q_proj", device);
            let key = layer::<Hidden, Pairs>(source, "self_attn.k_proj", device);
            let value = layer::<Hidden, Pairs>(source, "self_attn.v_proj", device);
            let joint = (
                joined([&query.0, &key.0, &value.0]),
                joined([&query.1, &key.1, &value.1]),
            );
            let output = layer::<Queries, Hidden>(source, "self_attn.o_proj", device);
            let gate = layer::<Hidden, Intermediate>(source, "mlp.gate_proj", device);
            let up = layer::<Hidden, Intermediate>(source, "mlp.up_proj", device);
            let down = layer::<Intermediate, Hidden>(source, "mlp.down_proj", device);
            let digests = [&joint, &output, &gate, &up, &down]
                .map(|(codes, scales)| (digest(codes), digest(scales)));
            assert_eq!(digests, expected, "{quantization}");

            let fused = Loader::new(source).field("", "model.layers.0.mlp", |l| {
                l.strict(|l| {
                    l.ignore("down_proj");
                    let names = ["gate_proj", "up_proj"];
                    load_joined::<Hidden, GateUp, Chip, _, _, 2>(l, names)
                })
            });
            let (codes, scales) = held(&fused.unwrap(), device);
            assert!(codes == [gate.0, up.0].concat(), "{quantization}");
            assert!(scales == [gate.1, up.1].concat(), "{quantization}");
        }
    }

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
