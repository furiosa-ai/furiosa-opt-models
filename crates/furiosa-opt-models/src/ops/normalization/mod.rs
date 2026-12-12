//! Per-row normalization with learned feature scales and FP32 statistics: the rows' operand
//! types, beside one file per norm.

pub use adaptive::{AdaptiveRms, FinalNorm, Shift};
pub use gain::{Centered, Epsilon};
pub use group_norm::GroupNorm;
pub use layer_norm::LayerNorm;
pub use normalize::Normalize;
pub use rms_norm::{
    EPSILON, InDm, Learned, Rms, RmsNorm, Scaled, SmallRmsNorm, TiledRmsNorm, UnitRmsNorm,
};
pub(crate) use rms_norm::{
    Lanes, QuantScaleDm, QuantStagedDm, Root, Scale, Squares, norm_f32_tile, quantize_f32_tile,
};
pub use rows::PerRow;

use crate::ops::linear::rows::{Half, RowDm};
use crate::schedule::algebra::{Context, Mapping};
use crate::specialize;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub(crate) mod adaptive;
pub(crate) mod dm_rms;
mod gain;
mod group_norm;
mod layer_norm;
mod normalize;
mod rms_norm;
mod rows;
pub mod sandwich;
pub(crate) mod span;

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
    const SIZE: usize = specialize::normalization::parts(W::SIZE, V);
}

/// Rows of a tile a cluster holds: one a group of [`TileParts`] slices.
#[derive(Clone, Debug)]
pub(crate) struct Lines<W, const V: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize> AxisName for Lines<W, V> {
    const NAME: Ident = Ident::new("Lines");
    const SIZE: usize = specialize::SLICES / TileParts::<W, V>::SIZE;
}

/// Rows of a tile: both clusters' [`Lines`].
#[derive(Clone, Debug)]
pub(crate) struct TileRows<W, const V: usize>(PhantomData<W>);

impl<W: AxisName, const V: usize> AxisName for TileRows<W, V> {
    const NAME: Ident = Ident::new("TileRows");
    const SIZE: usize = 2 * Lines::<W, V>::SIZE;
}

/// One slice's part of a row.
pub(crate) type TilePart<W, const V: usize> = m![W % (W / ({ Symbol<TileParts<W, V>> }))];

/// A tile of rows of `R`, every row a group of [`TileParts`] slices of a cluster, each slice one
/// contiguous part of the row's features, so every transfer moves kilobyte runs.
pub(crate) type Tile<D, R, W, const V: usize, Chips, E = TilePart<W, V>> = DmTensor<
    D,
    Chips,
    m![R % ({ Symbol<TileRows<W, V>> }) / ({ Symbol<Lines<W, V>> })],
    m![R % ({ Symbol<Lines<W, V>> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    E,
>;

pub(crate) type DmTile<D, R, W, const V: usize, Chips, E = TilePart<W, V>> = DmTensor<
    D,
    Chips,
    m![R / ({ Symbol<Half<R>> })],
    m![R % ({ Symbol<Lines<W, V>> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    E,
>;

/// Five-level DM hardware placement of a row-normalization tile over `V` FP32 register vectors.
pub(crate) struct NormTileMap<R, W, const V: usize = 2, Chips = m![1]>(PhantomData<(R, W, Chips)>);

impl<R: AxisName, W: AxisName, const V: usize, Chips: M> Mapping for NormTileMap<R, W, V, Chips> {
    type Sequence = m![R / ({ Symbol<TileRows<W, V>> })];
    type Chip = Chips;
    type Cluster = m![R % ({ Symbol<TileRows<W, V>> }) / ({ Symbol<Lines<W, V>> })];
    type Slice = m![R % ({ Symbol<Lines<W, V>> }), W / (W / ({ Symbol<TileParts<W, V>> }))];
    type InSlice = TilePart<W, V>;
}

/// Five-level DM hardware placement of feature-spread hidden rows.
pub struct SpreadMap<Width, Rows, Chips = m![1]>(PhantomData<(Width, Rows, Chips)>);

impl<Width: AxisName, Rows: AxisName, Chips: M> Mapping for SpreadMap<Width, Rows, Chips> {
    type Sequence = m![1];
    type Chip = Chips;
    type Cluster = Cluster;
    type Slice = FeatureSlices<Width>;
    type InSlice = Element<Width, Rows>;
}

pub(crate) fn tile_feature<R: AxisName, W: AxisName, const V: usize, Chips: M>(
    device: &mut Device,
    vector: &HbmTensor<bf16, Chips, m![W]>,
) -> VrfTensor<
    f32,
    Chips,
    m![R % ({ Symbol<TileRows<W, V>> }) / ({ Symbol<Lines<W, V>> })],
    m![R % ({ Symbol<Lines<W, V>> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    TilePart<W, V>,
> {
    const {
        assert!(crate::schedule::algebra::is_legal_mapping::<
            NormTileMap<R, W, V, Chips>,
        >());
    }
    let in_dm: Tile<bf16, R, W, V, Chips> = vector.view().to_dm(&mut device.tdma);
    device
        .sub
        .begin(in_dm.view())
        .fetch::<m![{ TilePart<W, V> } / 16], m![W % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ TilePart<W, V> } / 8], m![W % 8]>()
        .to_vrf::<TilePart<W, V>>()
}

pub(super) fn tile_loop<D, R: AxisName, W: AxisName, const V: usize, Chips: M>(
    device: &mut Device,
    input: &HbmTensor<D, Chips, m![R, W]>,
    mut apply: impl FnMut(&mut Device, &Tile<D, R, W, V, Chips>, &mut Tile<bf16, R, W, V, Chips>),
) -> HbmTensor<bf16, Chips, m![R, W]>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type T<W, const V: usize> = Symbol<TileRows<W, V>>;
    let tiles = const {
        assert!(
            R::SIZE.is_multiple_of(TileRows::<W, V>::SIZE),
            "rows come in whole tiles"
        );
        R::SIZE / TileRows::<W, V>::SIZE
    };
    let to_dm = |device: &mut Device, at: usize, tile: &mut Tile<D, R, W, V, Chips>| {
        input
            .view()
            .tile::<m![R / ({ T<W, V> })], 1, m![
                R / ({ T<W, V> }) = 1 # (R / ({ T<W, V> })),
                R % ({ T<W, V> }),
                W
            ]>(at)
            .to_dm_view(&mut device.tdma, tile.view_mut());
    };
    let mut output = HbmTensor::new();
    let mut store = |device: &mut Device, tile: &Tile<bf16, R, W, V, Chips>, at: usize| {
        tile.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<m![R / ({ T<W, V> })], 1, m![
                R / ({ T<W, V> }) = 1 #{!} (R / ({ T<W, V> })),
                R % ({ T<W, V> }),
                W
            ]>(at),
        );
    };
    let (mut first, mut second): (Tile<D, R, W, V, Chips>, Tile<D, R, W, V, Chips>) =
        (DmTensor::new(), DmTensor::new());
    let (mut kept, mut held): (Tile<bf16, R, W, V, Chips>, Tile<bf16, R, W, V, Chips>) =
        (DmTensor::new(), DmTensor::new());
    to_dm(&mut *device, 0, &mut first);
    if const { R::SIZE / TileRows::<W, V>::SIZE > 1 } {
        to_dm(&mut *device, 1, &mut second);
    }
    if const { R::SIZE / TileRows::<W, V>::SIZE == 2 } {
        apply(&mut *device, &first, &mut kept);
        store(&mut *device, &kept, 0);
        apply(&mut *device, &second, &mut held);
        store(&mut *device, &held, 1);
    } else {
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            apply(&mut *device, &first, &mut kept);
            to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            apply(&mut *device, &second, &mut held);
            to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<W, V>::SIZE % 2 == 1 } {
            apply(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
    }
    output
}

pub(super) fn dm_tile_feature<R: AxisName, W: AxisName, const V: usize, Chips: M>(
    device: &mut Device,
    vector: &HbmTensor<bf16, Chips, m![W]>,
) -> VrfTensor<
    f32,
    Chips,
    m![R / ({ Symbol<Half<R>> })],
    m![R % ({ Symbol<Lines<W, V>> }), W / (W / ({ Symbol<TileParts<W, V>> }))],
    TilePart<W, V>,
> {
    let in_dm: DmTile<bf16, R, W, V, Chips> = vector.view().to_dm(&mut device.tdma);
    device
        .sub
        .begin(in_dm.view())
        .fetch::<m![{ TilePart<W, V> } / 16], m![W % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ TilePart<W, V> } / 8], m![W % 8]>()
        .to_vrf::<TilePart<W, V>>()
}

pub(super) fn tile_loop_to_dm<D, R: AxisName, W: AxisName, const V: usize, Chips: M>(
    device: &mut Device,
    input: &HbmTensor<D, Chips, m![R, W]>,
    mut apply: impl FnMut(&mut Device, &DmTile<D, R, W, V, Chips>, &mut DmTile<bf16, R, W, V, Chips>),
) -> RowDm<bf16, R, W, Chips>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Hr<R> = Symbol<Half<R>>;
    type Ln<W, const V: usize> = Symbol<Lines<W, V>>;
    let tiles = const {
        assert!(R::SIZE == 2 * Half::<R>::SIZE, "RowDm holds one row block");
        assert!(
            Half::<R>::SIZE.is_multiple_of(Lines::<W, V>::SIZE),
            "cluster rows divide into whole norm tiles"
        );
        Half::<R>::SIZE / Lines::<W, V>::SIZE
    };
    let to_dm = |device: &mut Device, at: usize, tile: &mut DmTile<D, R, W, V, Chips>| {
        input
            .view()
            .tile::<m![R % ({ Hr<R> }) / ({ Ln<W, V> })], 1, m![
                R / ({ Hr<R> }),
                R % ({ Hr<R> }) / ({ Ln<W, V> }) = 1 # (R % ({ Hr<R> }) / ({ Ln<W, V> })),
                R % ({ Ln<W, V> }),
                W
            ]>(at)
            .to_dm_view(&mut device.tdma, tile.view_mut());
    };
    let mut output: RowDm<bf16, R, W, Chips> = DmTensor::new();
    let mut store = |device: &mut Device, tile: &DmTile<bf16, R, W, V, Chips>, at: usize| {
        tile.view().to_dm_view(
            &mut device.tdma,
            output
                .view_mut()
                .slice_tile::<m![R % ({ Hr<R> }) / ({ Ln<W, V> })], 1, m![
                    R % ({ Hr<R> }) / ({ Ln<W, V> }) = 1 #{!} (R % ({ Hr<R> }) / ({ Ln<W, V> })),
                    R % ({ Ln<W, V> }),
                    W / (W / 2)
                ]>(at),
        );
    };
    let (mut first, mut second): (DmTile<D, R, W, V, Chips>, DmTile<D, R, W, V, Chips>) =
        (DmTensor::new(), DmTensor::new());
    let (mut kept, mut held): (DmTile<bf16, R, W, V, Chips>, DmTile<bf16, R, W, V, Chips>) =
        (DmTensor::new(), DmTensor::new());
    to_dm(&mut *device, 0, &mut first);
    if const { Half::<R>::SIZE / Lines::<W, V>::SIZE > 1 } {
        to_dm(&mut *device, 1, &mut second);
    }
    #[unroll]
    for pair in 0..tiles / 2 {
        let at = 2 * pair;
        apply(&mut *device, &first, &mut kept);
        if at + 2 < tiles {
            to_dm(&mut *device, at + 2, &mut first);
        }
        store(&mut *device, &kept, at);
        apply(&mut *device, &second, &mut held);
        if at + 3 < tiles {
            to_dm(&mut *device, at + 3, &mut second);
        }
        store(&mut *device, &held, at + 1);
    }
    if const { Half::<R>::SIZE / Lines::<W, V>::SIZE % 2 == 1 } {
        apply(&mut *device, &first, &mut kept);
        store(&mut *device, &kept, tiles - 1);
    }
    output
}

pub(crate) const fn context(context: Context) -> Context {
    specialize::normalization::context(context)
}

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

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
    /// the kernels move rows in, and back.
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

    /// `NormTileMap` and `SpreadMap` satisfy five-level legality and run on Main/Sub contexts.
    #[test]
    fn norm_mappings_and_context_bounds() {
        use crate::schedule::algebra::{Context, fits_sram, is_legal_mapping};

        axes![TestRows = 128, TestWidth = 1024];
        assert!(is_legal_mapping::<super::NormTileMap<TestRows, TestWidth, 2>>());
        assert!(fits_sram::<bf16, super::SpreadMap<TestWidth, TestRows>>());
        assert_eq!(super::context(Context::Main), Context::Main);
        assert_eq!(super::context(Context::Sub), Context::Sub);
    }
}
