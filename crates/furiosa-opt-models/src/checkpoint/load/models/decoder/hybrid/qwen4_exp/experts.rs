//! The routed experts of a chip and its part of the shared one.
//!
//! A slice of an expert has 160 hidden features or intermediate ones, which scales of 128 do not
//! divide: it holds a block of 128 and a quarter of another.

use super::super::{BLOCK, bf16s, block_scaled};
use super::{CHIPS, HIDDEN, Matrices, PARTS, SLICE, code, columns, feature, rows};
use crate::Error;
use crate::checkpoint::{Children, Loader, Reader};
use crate::tensor::{Tensor, host};
use furiosa_opt_kernels::models::decoder::qwen4_exp::experts::near::{
    DownCodes, Local, Scales, UpCodes,
};
use furiosa_opt_kernels::models::decoder::qwen4_exp::experts::{Mid, Output};
use furiosa_opt_kernels::models::decoder::qwen4_exp::{Expert, Inter, SparseMoe};
use furiosa_opt_kernels::tensor::memory::Depth;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

const INTER: usize = Inter::SIZE;
/// Outputs of a slice whose codes lie together, those of its block apart from the rest.
const BAND: usize = 40;
/// Outputs that take one of the stored scales.
const EIGHT: usize = 8;
const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

pub(super) fn experts<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<SparseMoe<(Depth<N>, host::Storage)>, Error> {
    let l = loader;
    let mut children = Children::default();
    let side = children.ask(rows(l, SIDE, Output::SIZE, side))?;
    let shared_down = children.ask(l.leaf(|l| {
        let whole = bf16s(l, "mlp.shared_expert.down_proj.weight", &[HIDDEN, INTER])?;
        Ok(whole.map(|whole| columns(&whole, Mid::SIZE, Mid::SIZE)))
    }))?;
    let up = children.ask(l.leaf(|l| {
        let (gate, up) = (stored(l, 0)?.0, stored(l, 1)?.0);
        Ok(Reader::new(move || Ok(up_codes(&gate, &up))))
    }))?;
    let down = children.ask(l.leaf(|l| {
        let (down, _) = stored(l, 2)?;
        Ok(Reader::new(move || Ok(down_codes(&down))))
    }))?;
    let scales = children.ask(l.leaf(|l| {
        let grids = [stored(l, 0)?.1, stored(l, 1)?.1, stored(l, 2)?.1];
        Ok(Reader::new(move || {
            let grids: Vec<Vec<Vec<f32>>> = (grids.iter())
                .map(|grids| grids.iter().map(Reader::read).collect())
                .collect::<Result<_, _>>()?;
            Ok(scales(&grids))
        }))
    }))?;
    let node = side.zip(shared_down).zip(up).zip(down).zip(scales);
    let ((((side, shared_down), up), down), scales) = children.node(node)?;
    Ok(SparseMoe {
        side,
        shared_down,
        up,
        down,
        scales,
    })
}

const SIDE: Matrices = &[
    ("mlp.gate.weight", Expert::SIZE),
    ("mlp.shared_expert.gate_proj.weight", INTER),
    ("mlp.shared_expert.up_proj.weight", INTER),
    ("mlp.shared_expert_gate.weight", 1),
];

/// The matrix of [`SIDE`] and its row at each output that `SideCodes` names.
fn side(chip: usize, output: usize) -> Option<(usize, usize)> {
    const ROUTER: usize = Expert::SIZE;
    const UP: usize = ROUTER + 256;
    const MIX: usize = Output::SIZE - 8;
    let own = |row: usize| chip * Mid::SIZE + row;
    match output {
        0..ROUTER => Some((0, output)),
        ROUTER..UP => (output - ROUTER < Mid::SIZE).then(|| (1, own(output - ROUTER))),
        UP..MIX => (output - UP < Mid::SIZE).then(|| (2, own(output - UP))),
        _ => Some((3, 0)),
    }
}

/// The codes of the matrix `projection` of every expert, and readers of their scales.
fn stored(
    loader: &mut Loader<'_>,
    projection: usize,
) -> Result<(Vec<Tensor<host::Storage>>, Vec<Reader<Vec<f32>>>), Error> {
    let shape = match projection {
        2 => [HIDDEN, INTER],
        _ => [INTER, HIDDEN],
    };
    let mut children = Children::default();
    let matrices = (0..Expert::SIZE)
        .map(|expert| {
            let name = format!("mlp.experts.{expert}.{}", PROJECTIONS[projection]);
            children.ask(block_scaled(loader, &name, shape))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let matrices = children.node(matrices.into_iter().collect::<Option<Vec<_>>>())?;
    Ok(matrices.into_iter().unzip())
}

/// The checkpoint's intermediate feature at place `at` of the slices: quarter `at / 160` has the
/// block of its number and a quarter of the fifth.
fn inter(at: usize) -> usize {
    let (quarter, within) = (at / SLICE, at % SLICE);
    match within.checked_sub(BLOCK) {
        None => quarter * BLOCK + within,
        Some(rest) => 4 * BLOCK + quarter * PARTS[1] + rest,
    }
}

/// The output of a slice and its first input, of each run of `UpCodes` or `DownCodes`: for every 40
/// outputs those of the first part of the inputs, then of the second.
fn runs() -> impl Iterator<Item = (usize, usize)> {
    (0..SLICE / BAND).flat_map(|band| {
        (0..PARTS.len()).flat_map(move |part| (0..BAND).map(move |at| (band * BAND + at, part)))
    })
}

/// `write`s what each expert holds, chip by chip.
fn by_expert<D: Copy + Send + Sync>(
    zero: D,
    size: usize,
    write: impl Fn(usize, &mut [D]) + Sync,
) -> Vec<D> {
    const { assert!(CHIPS * Local::SIZE == Expert::SIZE) };
    let mut values = vec![zero; Expert::SIZE * size];
    (values.par_chunks_exact_mut(size).enumerate())
        .for_each(|(expert, values)| write(expert, values));
    values
}

/// Copies the runs of one slice: `output` and `input` name the checkpoint's feature at a place.
fn copy_slice(
    codes: &mut [f8e4m3],
    (stored, width): (&[u8], usize),
    output: impl Fn(usize) -> usize,
    input: impl Fn(usize) -> usize,
) {
    let mut rest = codes;
    for (at, part) in runs() {
        let (run, behind) = rest.split_at_mut(PARTS[part]);
        let from = output(at) * width + input(part * BLOCK);
        for (to, &byte) in run.iter_mut().zip(&stored[from..]) {
            *to = code(byte);
        }
        rest = behind;
    }
}

fn up_codes(gate: &[Tensor<host::Storage>], up: &[Tensor<host::Storage>]) -> Vec<f8e4m3> {
    by_expert(code(0), <UpCodes as M>::SIZE, |at, codes| {
        let stored = [gate[at].bytes(), up[at].bytes()];
        for (at, codes) in codes.chunks_exact_mut(SLICE * SLICE).enumerate() {
            let (slice, matrix) = (at / 2, stored[at % 2]);
            let (row, column) = (slice / 16 * SLICE, slice % 16 * SLICE);
            copy_slice(
                codes,
                (matrix, HIDDEN),
                |at| inter(row + at),
                |at| feature(column + at),
            );
        }
    })
}

fn down_codes(down: &[Tensor<host::Storage>]) -> Vec<f8e4m3> {
    by_expert(code(0), <DownCodes as M>::SIZE, |at, codes| {
        let stored = down[at].bytes();
        for (slice, codes) in codes.chunks_exact_mut(SLICE * SLICE).enumerate() {
            let (row, column) = (slice / 4 * SLICE, slice % 4 * SLICE);
            copy_slice(
                codes,
                (stored, INTER),
                |at| feature(row + at),
                |at| inter(column + at),
            );
        }
    })
}

/// For every 40 outputs of a slice, five scales of each projection by each part of its inputs.
fn scales(grids: &[Vec<Vec<f32>>]) -> Vec<f32> {
    const FIVE: usize = BAND / EIGHT;
    by_expert(0.0, Scales::SIZE, |expert, scales| {
        for (at, five) in scales.chunks_exact_mut(FIVE).enumerate() {
            let (slice, band, kind) = (at / 32, at / 8 % 4, at % 8);
            let (projection, part) = (kind / 2, kind % 2 * BLOCK);
            let Some(grid) = grids.get(projection).map(|grids| &grids[expert]) else {
                continue;
            };
            for (at, scale) in five.iter_mut().enumerate() {
                let output = band * BAND + at * EIGHT;
                let (row, column, width) = match projection {
                    2 => {
                        let row = feature(slice / 4 * SLICE + output);
                        (row, inter(slice % 4 * SLICE + part), INTER)
                    }
                    _ => {
                        let column = feature(slice % 16 * SLICE + part);
                        (inter(slice / 16 * SLICE + output), column, HIDDEN)
                    }
                };
                *scale = grid[row / BLOCK * (width / BLOCK) + column / BLOCK];
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slice's 160 features come from two blocks of the scales alone, and no feature is lost.
    #[test]
    fn orders_every_feature_once() {
        for (size, feature) in [(HIDDEN, feature as fn(usize) -> usize), (INTER, inter)] {
            let order: Vec<usize> = (0..size).map(feature).collect();
            for slice in order.chunks_exact(SLICE) {
                for part in [&slice[..BLOCK], &slice[BLOCK..]] {
                    assert!(part.windows(2).all(|pair| pair[0] + 1 == pair[1]));
                    assert_eq!(part[0] / BLOCK, part[part.len() - 1] / BLOCK);
                }
            }
            let mut sorted = order;
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..size));
        }
    }

    /// The runs of a slice cover each of its outputs and inputs once.
    #[test]
    fn covers_a_slice() {
        let mut seen = vec![0; SLICE * SLICE];
        for (output, part) in runs() {
            let from = output * SLICE + part * BLOCK;
            seen[from..from + PARTS[part]]
                .iter_mut()
                .for_each(|n| *n += 1);
        }
        assert!(seen.iter().all(|&n| n == 1));
    }
}
