//! Readers of the E4M3 codes and the scales a checkpoint stores for one parameter.

use std::iter;

use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::{Children, Loader, Reader};
use crate::tensor::Dtype;

/// The outputs and inputs of a block that shares one scale.
pub(super) const GROUP: usize = 128;

/// The names a scale is stored under, canonical first: both multiply the E4M3 codes.
pub(super) const SPELLINGS: [&str; 2] = ["weight_scale", "weight_scale_inv"];

/// A reader of the native `[Out, In]` E4M3 codes at `loader`'s current position, each finite.
pub(in crate::checkpoint::load) fn codes<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<Reader<Vec<f8e4m3>>, Error> {
    let shape = [Out::SIZE, In::SIZE];
    loader.reader(
        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
            true => Ok(()),
            false => Err(format!("expected E4M3 codes of shape {shape:?}")),
        },
        |view| view.codes(),
    )
}

/// A reader of the `[Out, 1]` or `[Out]` channel scales at `loader`'s current position, each finite
/// and positive.
pub(in crate::checkpoint::load) fn scales<Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<Reader<Vec<f32>>, Error> {
    loader.reader(
        |dtype, stored| {
            let shaped = stored == [Out::SIZE, 1] || stored == [Out::SIZE];
            match shaped && matches!(dtype, Dtype::Bf16 | Dtype::F32) {
                true => Ok(()),
                false => Err(format!(
                    "expected BF16 or FP32 channel scales of shape [{0}, 1] or [{0}]",
                    Out::SIZE
                )),
            }
        },
        |view| view.scales(),
    )
}

/// Readers of the [`codes`] at `loader`'s current position and of the [`scales`] beside them.
pub(super) fn channels<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error> {
    let codes = codes::<In, Out>(loader)?;
    let scales = loader.beside("weight_scale", scales::<Out>)?;
    Ok((codes, scales))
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
    let tensors = &loader.checkpoint().tensors;
    let [canonical, alias] = names;
    let name = match (
        tensors.contains_key(&canonical),
        tensors.contains_key(&alias),
    ) {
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
            match matches!(dtype, Dtype::Bf16 | Dtype::F32) {
                true => Ok(()),
                false => Err("expected FP32 or BF16 scales".into()),
            }
        },
        |view| view.scales(),
    )
}

/// Readers of block-scaled E4M3 codes requantized under each output row's largest block scale, and
/// of those row scales.
pub(in crate::checkpoint::load) fn folded<In: M + 'static, Out: M + 'static>(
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

    let mut children = Children::default();
    let codes = children.ask(codes::<In, Out>(loader))?;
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
                f8e4m3::from_f32(code.to_f32() * (block / rows[row]))
            })
            .collect();
        Ok(folded)
    });
    let rows = blocks.map(move |blocks| largest(&blocks, width, outputs));
    Ok((folded, rows))
}
