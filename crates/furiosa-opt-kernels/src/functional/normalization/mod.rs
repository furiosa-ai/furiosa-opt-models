//! Per-row normalization with learned feature scales and FP32 statistics: the rows' operand
//! types, beside one file per norm.

use crate::primitives::hardware::engine::VRF;
use crate::tensor::Ones;
use crate::tensor::scalar::F32;
pub use adaptive::Shift;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
pub use gain::{Centered, Epsilon};
pub use rms_norm::EPSILON;

pub(crate) mod adaptive;
pub(crate) mod gain;
pub(crate) mod layer_norm;
pub mod panels;
pub(crate) mod rms_norm;

/// Rows, their gain and an epsilon, by where the rows lie: [`rms_norm`].
pub trait RmsNorm {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

/// Rows, their scale and shift and an epsilon, by where the rows lie: [`layer_norm`].
pub trait LayerNorm {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

/// A gain of ones is read as the parameter that holds them.
impl<'p, X, P, const EPSILON: usize> RmsNorm for (X, &'p Ones<P>, F32<EPSILON>)
where
    (X, &'p P, F32<EPSILON>): RmsNorm,
{
    type Output = <(X, &'p P, F32<EPSILON>) as RmsNorm>::Output;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (rows, Ones(gain), epsilon) = self;
        rms_norm(device, (rows, gain, epsilon))
    }
}

/// VRF bytes of one row's scalar: eight FP32 lanes.
const ROW: usize = 8 * 4;

/// VRF bytes a pass with register operands keeps for its register cache.
const CACHE: usize = 1024;

/// Feature slices retain every row in both clusters for the projections that consume them.
pub type Cluster = m![2];

/// Smallest multiple of 16 dividing Width into at most 256 hardware slices.
#[derive(Clone, Debug)]
pub struct Chunk<Width>(PhantomData<Width>);

impl<Width: AxisName> AxisName for Chunk<Width> {
    const NAME: Ident = Ident::new("Chunk");

    const SIZE: usize = {
        assert!(Width::SIZE > 0 && Width::SIZE.is_multiple_of(16));
        let mut chunk = 16;
        while Width::SIZE / chunk > 256 || Width::SIZE % chunk != 0 {
            chunk += 16;
        }
        chunk
    };
}

/// Feature chunks broadcast across the 256 hardware slices.
pub type FeatureSlices<Width> = m![Width / ({ Symbol<Chunk<Width>> }) # 256];

/// The chunk of a row's features one feature slice holds, and a feature's place in it.
pub(crate) type Part<Width> = m![Width / ({ Symbol<Chunk<Width>> })];
pub(crate) type Offset<Width> = m![Width % ({ Symbol<Chunk<Width>> })];

/// Each row's contiguous features within one chunk.
pub type Element<Width, Rows> = m![Rows, Width % ({ Symbol<Chunk<Width>> })];

/// Launch buffers keep each hidden row contiguous.
pub type RowMajor<Width, Rows> = m![Rows, Width];

/// Launch rows stored a feature chunk at a time: each block holds those features of every row.
pub(crate) type Blocked<Width, Rows> = m![{ Part<Width> }, Rows, { Offset<Width> }];

/// Hidden rows share the feature placement of the following projections.
pub type Spread<Width, Rows, Chips = m![1]> =
    DmTensor<bf16, Chips, Cluster, FeatureSlices<Width>, Element<Width, Rows>>;

/// Slices a row of `W` features spans when a norm over HBM rows keeps `V` FP32 vectors of the
/// features in its registers.
#[derive(Clone, Debug)]
pub(crate) struct TileParts<W, const V: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize> AxisName for TileParts<W, V> {
    const NAME: Ident = Ident::new("TileParts");
    const SIZE: usize = {
        let mut parts = 4;
        while !W::SIZE.is_multiple_of(16 * parts) || V * W::SIZE / parts * 4 + 2 * ROW + CACHE > VRF
        {
            parts *= 2;
            assert!(parts <= 64, "no part of the row fits the vector registers");
        }
        parts
    };
}

/// Rows of a tile: one a group of [`TileParts`] slices of either cluster.
#[derive(Clone, Debug)]
pub(crate) struct TileRows<W, const V: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize> AxisName for TileRows<W, V> {
    const NAME: Ident = Ident::new("TileRows");
    const SIZE: usize = 2 * crate::primitives::hardware::engine::SLICES / TileParts::<W, V>::SIZE;
}

/// Rows of a tile a cluster holds.
pub(crate) type Lines<W, const V: usize> = m![{ Symbol<TileRows<W, V>> } / 2];

/// One slice's part of a row.
pub(crate) type TilePart<W, const V: usize> = m![W % (W / ({ Symbol<TileParts<W, V>> }))];

/// A tile of rows of `R`, every row a group of [`TileParts`] slices of a cluster, each slice one
/// contiguous part of the row's features, so every transfer moves kilobyte runs.
pub(crate) type Tile<D, R, W, const V: usize, Chips, E = TilePart<W, V>> = DmTensor<
    D,
    Chips,
    m![R % ({ Symbol<TileRows<W, V>> }) / ({ Lines<W, V> })],
    m![R % ({ Lines<W, V> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    E,
>;

/// A [`Tile`]'s values in the registers of its slices.
pub(crate) type Operand<D, R, W, const V: usize, Chips, E = TilePart<W, V>> = VrfTensor<
    D,
    Chips,
    m![R % ({ Symbol<TileRows<W, V>> }) / ({ Lines<W, V> })],
    m![R % ({ Lines<W, V> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    E,
>;

/// `x / sqrt(mean(x²) + epsilon) * gain` per row, FP32 inside and rounded once.
#[inline(always)]
pub fn rms_norm<A: RmsNorm>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}

/// `(x - mean(x)) / sqrt(var(x) + epsilon) * weight + bias` per row, FP32 inside and rounded once.
#[inline(always)]
pub fn layer_norm<A: LayerNorm>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}

#[cfg(test)]
pub(crate) mod tests {
    use furiosa_opt_std::prelude::*;

    /// Pseudo-random values in `[-1, 1)`, rounded to what the device reads.
    pub(crate) fn random(count: usize, mut state: u64) -> Vec<bf16> {
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bf16::from_f32((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
            })
            .collect()
    }

    /// FP32 rows of `width` features whose magnitudes differ by up to 2^6 from row to row, with
    /// values off the BF16 grid.
    pub(crate) fn residual(rows: usize, width: usize) -> Vec<f32> {
        let (high, low) = (
            random(rows * width, 0x2545_f491_4f6c_dd1d),
            random(rows * width, 0x0123_4567_89ab_cdef),
        );
        high.iter()
            .zip(&low)
            .enumerate()
            .map(|(index, (h, l))| {
                (h.to_f32() + l.to_f32() / 512.0) * (1 << (index / width % 7)) as f32
            })
            .collect()
    }

    /// Row-major `[rows, width]` values into `[width / block, rows, width % block]`, the layout
    /// the functions move rows in, and back.
    pub(crate) fn blocked<T: Copy>(rows: &[T], width: usize, block: usize) -> Vec<T> {
        let count = rows.len() / width;
        let mut output = Vec::with_capacity(rows.len());
        for chunk in 0..width / block {
            for row in 0..count {
                output.extend_from_slice(&rows[row * width + chunk * block..][..block]);
            }
        }
        output
    }
}
