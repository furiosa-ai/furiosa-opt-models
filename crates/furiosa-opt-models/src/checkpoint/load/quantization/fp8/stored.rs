//! Readers of the E4M3 codes and the scales a checkpoint stores for one weight.

use std::iter;

use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::codec::positive;
use crate::checkpoint::{Children, Loader, Reader};
use crate::tensor::{Dtype, TensorView};

/// The outputs and inputs of a block that shares one scale.
const GROUP: usize = 128;

/// Accepted weight-scale spellings, canonical first: both multiply the E4M3 weight.
pub(super) const SPELLINGS: [&str; 2] = ["weight_scale", "weight_scale_inv"];

/// A checkpoint's `[out / 128, in / 128]` block scales `grid` in the device form `BlockScales`: a pair
/// of input blocks after another, each block row once per four output rows.
pub(super) fn pairs<In: AxisName, Out: AxisName>(grid: &[f32]) -> Vec<f32> {
    let blocks = In::SIZE / GROUP;
    (0..blocks / 2)
        .flat_map(|pair| (0..Out::SIZE / 4).map(move |tile| (pair, tile)))
        .flat_map(|(pair, tile)| [0, 1].map(|block| tile * 4 / GROUP * blocks + 2 * pair + block))
        .map(|at| grid[at])
        .collect()
}

/// Readers of the native E4M3 codes at `loader`'s current position and of their finite positive
/// channel scales.
pub(super) fn channels<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error> {
    let shape = [Out::SIZE, In::SIZE];
    let codes = loader.reader(
        |dtype, stored| admit_codes(dtype, stored, &shape),
        |view| view.codes(),
    )?;
    let scales = loader.reader_of(
        loader.sibling("weight_scale"),
        |dtype, stored| match stored == [Out::SIZE, 1] && scale_dtype(dtype) {
            true => Ok(()),
            false => Err(format!(
                "expected BF16 or FP32 channel scales of shape [{}, 1]",
                Out::SIZE
            )),
        },
        scales,
    )?;
    Ok((codes, scales))
}

/// Whether channel and block scales are stored in `dtype`.
fn scale_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Bf16 | Dtype::F32)
}

/// The scales `view` stores as [`scale_dtype`] admits, each finite and positive.
fn scales(view: &TensorView<'_>) -> Result<Vec<f32>, String> {
    let scales = view.floats().expect("a scale dtype was admitted");
    scales.into_iter().map(positive).collect()
}

fn admit_codes(dtype: Dtype, stored: &[usize], shape: &[usize]) -> Result<(), String> {
    match dtype == Dtype::F8E4M3 && stored == shape {
        true => Ok(()),
        false => Err(format!("expected E4M3 codes of shape {shape:?}")),
    }
}

/// [`channels`] whose scales are read into BF16, refused unless each is exact there.
pub(super) fn channels_bf16<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<bf16>>), Error> {
    let (codes, scales) = channels::<In, Out>(loader)?;
    let name = loader.sibling("weight_scale");
    let scales = Reader::new(move || {
        let stored = scales.read()?;
        let scales: Vec<bf16> = stored.iter().map(|&scale| bf16::from_f32(scale)).collect();
        match scales
            .iter()
            .zip(&stored)
            .all(|(held, &scale)| held.to_f32() == scale)
        {
            true => Ok(scales),
            false => Err(Error::InvalidData {
                name: name.clone(),
                reason: "channel scale is not exactly representable in BF16 storage".into(),
            }),
        }
    });
    Ok((codes, scales))
}

/// A reader of the `[out / 128, in / 128]` FP32 or BF16 block-scale grid under one of `names`.
pub(super) fn grid<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
    names: [String; 2],
) -> Result<Reader<Vec<f32>>, Error> {
    let source = loader.source();
    let [canonical, alias] = names;
    let name = match (source.contains(&canonical), source.contains(&alias)) {
        (true, true) => {
            loader.read(&canonical);
            return Err(Error::InvalidData {
                name: canonical,
                reason: "scale has two spellings".into(),
            });
        }
        (false, true) => alias,
        _ => canonical,
    };
    let shape = [Out::SIZE.div_ceil(GROUP), In::SIZE.div_ceil(GROUP)];
    loader.reader_of(
        name,
        |dtype, stored| {
            if stored != shape {
                return Err(format!("expected block scales of shape {shape:?}"));
            }
            match scale_dtype(dtype) {
                true => Ok(()),
                false => Err("expected FP32 or BF16 scales".into()),
            }
        },
        scales,
    )
}

/// Readers of block-scaled E4M3 codes requantized under each output row's largest block scale, and
/// of those row scales.
pub(super) fn folded<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error> {
    /// The largest scale of each of `rows` output rows, whose blocks lie `width` a grid row.
    fn largest(blocks: &[f32], width: usize, rows: usize) -> Vec<f32> {
        blocks
            .chunks_exact(width)
            .flat_map(|row| iter::repeat_n(row.iter().copied().fold(0.0, f32::max), GROUP))
            .take(rows)
            .collect()
    }

    let shape = [Out::SIZE, In::SIZE];
    let mut children = Children::default();
    let codes = children.ask(loader.reader(
        |dtype, stored| admit_codes(dtype, stored, &shape),
        |view| Ok(view.data().to_vec()),
    ))?;
    let names = SPELLINGS.map(|spelling| loader.sibling(spelling));
    let blocks = children.ask(grid::<In, Out>(loader, names))?;
    let (codes, blocks) = children.node(codes.zip(blocks))?;
    let (width, inputs, outputs) = (In::SIZE.div_ceil(GROUP), In::SIZE, Out::SIZE);
    let grid = blocks.clone();
    let folded = Reader::new(move || {
        let blocks = grid.read()?;
        let rows = largest(&blocks, width, outputs);
        let folded = codes
            .read()?
            .iter()
            .enumerate()
            .map(|(index, &code)| {
                let (row, column) = (index / inputs, index % inputs);
                let block = blocks[row / GROUP * width + column / GROUP];
                let value = <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]).to_f32();
                f8e4m3::from_f32(value * (block / rows[row]))
            })
            .collect();
        Ok(folded)
    });
    let rows = blocks.map(move |blocks| largest(&blocks, width, outputs));
    Ok((folded, rows))
}
