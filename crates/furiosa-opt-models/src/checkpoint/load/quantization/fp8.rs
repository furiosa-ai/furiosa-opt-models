//! [`Load`] of [`Scaled`] weights of E4M3 codes.

pub(super) mod stored;

use std::marker::PhantomData;

use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Depth;
use furiosa_opt_kernels::tensor::quantization::{
    BlockScales, Cancelled, ProjectionPart, Quantization, Scaled, WeightShape,
};
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::load::{Target, padded};
use crate::checkpoint::tree::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};

// Scaled in [output, input] order

impl<In: AxisName, Out: AxisName, Chips: M + 'static, ScaleElement: M + 'static> Load
    for Scaled<
        Source<f8e4m3, Chips, m![Out, In]>,
        Source<f32, Chips, ScaleElement>,
        { Quantization::Fp8Channel },
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_joined::<In, Out, Chips, _, _, 1>(loader, [""])
    }
}

/// The same weight of each layer of a stack.
impl<const N: usize, In: AxisName, Out: AxisName, Chips: M + 'static, ScaleElement: M + 'static>
    Load
    for Scaled<
        Source<f8e4m3, Chips, m![{ Symbol<Depth<N>> }, { m![Out, In] }]>,
        Source<f32, Chips, ScaleElement>,
        { Quantization::Fp8Channel },
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load_joined::<In, Out, Chips, _, _, 1>(loader, [""])
    }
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
        Reader<HostTensor<f8e4m3, m![{ Chips }, { m![Out, In] }]>>,
        Reader<HostTensor<f32, m![{ Chips }, { m![Out, 1 # 8] }]>>,
    )>,
{
    let (codes, scales) = loader.leaf(|l| {
        let mut children = Children::default();
        let parts = names
            .iter()
            .map(|name| {
                let part = l.field(name, name, |l| l.quantized::<In, ProjectionPart<Out, N>>());
                children.ask(part)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
        let (codes, scales): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        let codes = Reader::new(move || {
            let parts = codes.iter().map(Reader::read);
            Ok(parts.collect::<Result<Vec<_>, _>>()?.concat())
        });
        let scales = Reader::new(move || {
            let parts = scales.iter().map(Reader::read);
            Ok(parts.collect::<Result<Vec<_>, _>>()?.concat())
        });
        Ok((
            codes.replicated::<Chips, m![{ Chips }, { m![Out, In] }]>(),
            scales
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

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S> Load
    for Scaled<Source<f8e4m3, Chips, m![Out, In]>, S, { Quantization::FP8_BLOCK }>
where
    S: Target<Reader<HostTensor<f32, m![{ Chips }, { BlockScales<In, Out> }]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let codes = children.ask(l.field("codes", "weight", |l| {
                l.leaf(|l| {
                    let codes = stored::codes::<m![In], m![Out]>(l)?;
                    Ok(codes.replicated::<Chips, m![{ Chips }, { m![Out, In] }]>())
                })
            }))?;
            let scales = children.ask(l.field("scales", "", |l| {
                l.leaf(|l| {
                    let scope = l.name();
                    let names = stored::SPELLINGS.map(|spelling| match scope.as_str() {
                        "" => spelling.to_string(),
                        scope => format!("{scope}.{spelling}"),
                    });
                    let grid = stored::grid::<m![In], m![Out]>(l, names)?;
                    // The device form holds a pair of input blocks after another, each block row
                    // once per four output rows.
                    let scales = grid.map(|grid| -> Vec<f32> {
                        let blocks = In::SIZE / stored::GROUP;
                        (0..blocks / 2)
                            .flat_map(|pair| (0..Out::SIZE / 4).map(move |tile| (pair, tile)))
                            .flat_map(|(pair, tile)| {
                                let row = tile * 4 / stored::GROUP * blocks;
                                [row + 2 * pair, row + 2 * pair + 1]
                            })
                            .map(|at| grid[at])
                            .collect()
                    });
                    Ok(scales.replicated::<Chips, _>())
                })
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

// Scaled in a device layout

impl<In: M + 'static, Out: M + 'static, W> Load
    for Scaled<W, (), { Quantization::FP8_BLOCK }, WeightShape<In, Out>>
where
    W: Target<Reader<HostTensor<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self {
            codes: loader.leaf(|l| {
                let (codes, rows) = stored::folded::<In, Out>(l)?;
                let name = l.name();
                let exact: Reader<Vec<f8e4m3>> = Reader::new(move || {
                    let rows = rows.read()?;
                    let exact = |(index, code): (usize, f8e4m3)| {
                        let value = f64::from(code.to_f32()) * f64::from(rows[index / In::SIZE]);
                        let folded = f8e4m3::from_f32(value as f32);
                        (f64::from(folded.to_f32()) == value).then_some(folded)
                    };
                    codes
                        .read()?
                        .into_iter()
                        .enumerate()
                        .map(exact)
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| Error::InvalidData {
                            name: name.clone(),
                            reason: concat!(
                                "a row's block scale does not fold into its E4M3 codes exactly, ",
                                "and the form holds no row scales",
                            )
                            .into(),
                        })
                });
                Ok(exact.replicated::<Chip, _>())
            })?,
            scales: (),
            extra: PhantomData,
        })
    }
}

impl<In: M + 'static, Heads: AxisName, Head: AxisName, W> Load
    for Scaled<W, Cancelled, { Quantization::FP8_BLOCK }, WeightShape<In, m![Heads, Head]>>
where
    W: Target<Reader<HostTensor<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self {
            codes: loader.leaf(|l| {
                let (codes, rows) = stored::folded::<In, m![Heads, Head]>(l)?;
                let name = l.name();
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
            })?,
            scales: Cancelled,
            extra: PhantomData,
        })
    }
}

/// Block scales folded under each output row's largest, the one scale a row keeps.
impl<In: M + 'static, Out: M + 'static, W, Chips: M + 'static, Element: M + 'static> Load
    for Scaled<W, Source<f32, Chips, Element>, { Quantization::FP8_BLOCK }, WeightShape<In, Out>>
where
    (W, Source<f32, Chips, Element>): Target<(
        Reader<HostTensor<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { Out }]>>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = loader.leaf(|l| {
            let (codes, rows) = stored::folded::<In, Out>(l)?;
            Ok((codes.replicated::<Chip, _>(), rows.replicated::<Chip, _>()))
        })?;
        Ok(Self {
            codes,
            scales,
            extra: PhantomData,
        })
    }
}

/// The checkpoint's channel scales as stored. APPROX for a grid of block scales: each row takes its
/// largest one, and codes of its other blocks round again under it.
impl<In: M + 'static, Out: M + 'static, W, Chips: M + 'static, Element: M + 'static> Load
    for Scaled<W, Source<f32, Chips, Element>, { Quantization::Fp8Channel }, WeightShape<In, Out>>
where
    (W, Source<f32, Chips, Element>): Target<(
        Reader<HostTensor<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { Out }]>>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = loader.field("weight", "weight", |l| {
            l.leaf(|l| {
                let grid = stored::SPELLINGS.iter().any(|spelling| {
                    let scales = l.source().header(&l.sibling(spelling));
                    scales.is_some_and(|(_, shape)| shape != [Out::SIZE, 1])
                });
                let (codes, scales) = match grid {
                    true => stored::folded::<In, Out>(l)?,
                    false => stored::channels::<In, Out>(l)?,
                };
                Ok((
                    codes.replicated::<Chip, _>(),
                    scales.replicated::<Chip, _>(),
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

/// Channel scales that BF16 holds exactly.
impl<In: M + 'static, Out: M + 'static, W, Chips: M + 'static, Element: M + 'static> Load
    for Scaled<W, Source<bf16, Chips, Element>, { Quantization::Fp8Channel }, WeightShape<In, Out>>
where
    (W, Source<bf16, Chips, Element>): Target<(
        Reader<HostTensor<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>>,
        Reader<HostTensor<bf16, m![{ Chip }, { Out }]>>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (codes, scales) = loader.field("weight", "weight", |l| {
            l.leaf(|l| {
                let (codes, scales) = stored::channels_bf16::<In, Out>(l)?;
                Ok((
                    codes.replicated::<Chip, _>(),
                    scales.replicated::<Chip, _>(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::tree::stage;
    use crate::checkpoint::{Transfer, View};
    use crate::tensor::{Dtype, Tensor, host};
    use std::collections::BTreeMap;

    axes![In = 256, Out = 128];

    type Codes = HbmTensor<f8e4m3, Chip, m![Out, In]>;
    type Channels =
        Scaled<Codes, HbmTensor<f32, Chip, m![Out, 1 # 8]>, { Quantization::Fp8Channel }>;
    type Blocks =
        Scaled<Codes, HbmTensor<f32, Chip, BlockScales<In, Out>>, { Quantization::FP8_BLOCK }>;
    type Rows = Scaled<
        Codes,
        HbmTensor<f32, Chip, m![Out]>,
        { Quantization::FP8_BLOCK },
        WeightShape<m![In], m![Out]>,
    >;

    type Stored = BTreeMap<String, Tensor<host::Storage>>;

    /// The name staging `T` from the tensors under `scope` refuses as invalid data.
    fn refused<T: Transfer>(stored: &Stored, scope: &str) -> Option<String>
    where
        T::In<host::Storage>: Load,
    {
        let parsed = Loader::new(View::from_tensors(stored)).load_at::<T::In<host::Storage>>(scope);
        match parsed.and_then(|tree| stage::<T>(&tree)) {
            Ok(_) => None,
            Err(Error::InvalidData { name, .. }) => Some(name),
            Err(error) => panic!("{error}"),
        }
    }

    /// Every stored form refuses codes that are not finite E4M3 and scales that are not finite and
    /// positive, under the name of the tensor that holds them.
    #[test]
    fn refuses_invalid_codes_and_scales_in_every_form() -> Result<(), Error> {
        type Form = (
            &'static str,
            fn(&Stored, &str) -> Option<String>,
            &'static str,
            &'static [usize],
        );
        let forms: [Form; 4] = [
            ("channels", refused::<Channels>, "", &[Out::SIZE, 1]),
            ("flat channels", refused::<Channels>, "", &[Out::SIZE]),
            ("blocks", refused::<Blocks>, "", &[1, 2]),
            ("folded rows", refused::<Rows>, "weight", &[1, 2]),
        ];
        let (fp8, bf16) = (Dtype::F8E4M3, Dtype::Bf16);
        let cases = [
            (fp8, 0x38, 1.0, None),
            (fp8, 0x7f, 1.0, Some("weight")),
            (fp8, 0xff, 1.0, Some("weight")),
            (bf16, 0x38, 1.0, Some("weight")),
            (fp8, 0x38, 0.0, Some("weight_scale")),
            (fp8, 0x38, -1.0, Some("weight_scale")),
            (fp8, 0x38, f32::NAN, Some("weight_scale")),
            (fp8, 0x38, f32::INFINITY, Some("weight_scale")),
        ];
        let mut missed = Vec::new();
        for (form, refused, scope, grid) in forms {
            for (dtype, code, scale, expected) in cases {
                let mut codes = vec![0x38; Out::SIZE * In::SIZE * dtype.size()];
                codes[In::SIZE] = code;
                let mut scales = vec![1.0; grid.iter().product()];
                scales[1] = scale;
                let scales = scales
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>();
                let tensor = Tensor::<host::Storage>::from_bytes;
                let stored = BTreeMap::from([
                    (
                        "weight".into(),
                        tensor(codes, vec![Out::SIZE, In::SIZE], dtype)?,
                    ),
                    (
                        "weight_scale".into(),
                        tensor(scales, grid.to_vec(), Dtype::F32)?,
                    ),
                ]);
                let found = refused(&stored, scope);
                if found.as_deref() != expected {
                    missed.push(format!(
                        "{form}: {dtype} code {code:#x}, scale {scale}: {found:?}"
                    ));
                }
            }
        }
        assert!(missed.is_empty(), "{missed:#?}");
        Ok(())
    }
}
