//! Manifold hyper-connection NPU leaf operations.
//!
//! Each leaf is generic over chips, row envelope, stream count, hidden width, and FP32 epsilon:
//! - [`StreamExpand`] copies `[Rows, Hidden]` rows into `[Rows, Streams, Hidden]`.
//! - [`StreamCollapse`] reduces `[Rows, Streams, Hidden]` with per-row weights in FP32 to BF16.
//! - [`Sinkhorn`] projects `[Rows, Source, Target]` logits onto doubly-stochastic matrices.
//! - [`Coefficients`] and [`HeadWeights`] project RMS-normalized joined streams into per-row
//!   collapse weights, branch weights, and balanced residual mixing matrices.
//! - [`ManifoldMix`] updates streams with `bf16(sum_s m[s][t] * x_s + post_t * branch)` in FP32.

pub use coefficients::{Coefficients, HeadWeights, SiteWeights};
pub use collapse::StreamCollapse;
pub use expand::StreamExpand;
pub use gated_residual::{
    DownWeightLayout, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout,
};
pub use mix::{ManifoldMix, WeightedCollapse};
pub use sinkhorn::Sinkhorn;
pub use site::{
    HcAff2, HcDst, HcMix, ManifoldSiteCache, ManifoldSiteFastWeights, ManifoldSiteWeights,
    TermsPad8, site_bridge, site_read, site_read_fast, site_write,
};

use crate::modules::residual::hyper::{CHUNK_ROWS as HYPER_CHUNK_ROWS, SINGLE_WAVE_MAX_ROWS};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

mod coefficients;
mod collapse;
mod expand;
mod gated_residual;
mod mix;
mod sinkhorn;
mod site;

/// Default FP32 bit pattern for hyper-connection normalization and Sinkhorn epsilon (`1e-6`).
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// Default Sinkhorn-Knopp balancing iterations (initial column norm plus `ITERS - 1` row/col pairs).
pub const SINKHORN_ITERS: usize = 20;

/// Maximum rows mapped one-per-slice in a single hardware wave across both clusters.
pub const WAVE_MAX_ROWS: usize = SINGLE_WAVE_MAX_ROWS as usize;

/// Row tile height used when live rows exceed a single 512-slice wave.
pub const CHUNK_ROWS: usize = HYPER_CHUNK_ROWS as usize;

/// Distinct destination-stream axis sharing [`Streams::SIZE`] so `[Rows, Streams, Dest<Streams>]`
/// carries non-colliding axis names in VISA mappings.
#[derive(Clone, Debug)]
pub struct Dest<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for Dest<Streams> {
    const NAME: Ident = Ident::new("Dest");
    const SIZE: usize = Streams::SIZE;
}

/// Summand axis for [`ManifoldMix`]: `Streams` source streams followed by one branch output.
#[derive(Clone, Debug)]
pub struct Terms<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for Terms<Streams> {
    const NAME: Ident = Ident::new("Terms");
    const SIZE: usize = Streams::SIZE + 1;
}

/// Flit-aligned summand axis (`>= Streams::SIZE + 1`, multiple of 8) for packed mix coefficients.
#[derive(Clone, Debug)]
pub struct TermsPad<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for TermsPad<Streams> {
    const NAME: Ident = Ident::new("TermsPad");
    const SIZE: usize = (Streams::SIZE + 1).div_ceil(8) * 8;
}

/// Output group axis for [`Coefficients`]: collapse (`0`), branch (`1`), and `Streams` matrix rows.
#[derive(Clone, Debug)]
pub struct Groups<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for Groups<Streams> {
    const NAME: Ident = Ident::new("Groups");
    const SIZE: usize = Streams::SIZE + 2;
}

/// Joined feature axis (`Streams::SIZE * Hidden::SIZE`) across all streams of one row.
#[derive(Clone, Debug)]
pub struct Joined<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for Joined<Streams, Hidden> {
    const NAME: Ident = Ident::new("Joined");
    const SIZE: usize = Streams::SIZE * Hidden::SIZE;
}

/// BF16 hi/lo weight part axis (size 2).
#[derive(Clone, Debug)]
pub struct WeightPart;

impl AxisName for WeightPart {
    const NAME: Ident = Ident::new("WeightPart");
    const SIZE: usize = 2;
}

/// Single-wave row extent (`Rows` when `<= 512`, otherwise greatest divisor `<= 512`) so dead
/// const branches always satisfy exact tiling invariants.
#[derive(Clone, Debug)]
pub(crate) struct WaveRows<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for WaveRows<Rows> {
    const NAME: Ident = Ident::new("WaveRows");
    const SIZE: usize = {
        assert!(Rows::SIZE > 0);
        if Rows::SIZE <= WAVE_MAX_ROWS {
            Rows::SIZE
        } else {
            let mut size = WAVE_MAX_ROWS;
            while !Rows::SIZE.is_multiple_of(size) {
                size -= 1;
            }
            size
        }
    };
}

/// Slices per cluster in a single-wave mapping (`<= 256`).
#[derive(Clone, Debug)]
pub(crate) struct WaveSlices<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for WaveSlices<Rows> {
    const NAME: Ident = Ident::new("WaveSlices");
    const SIZE: usize = {
        let rows = WaveRows::<Rows>::SIZE;
        if rows >= 2 && rows.is_multiple_of(2) {
            rows / 2
        } else {
            rows
        }
    };
}

/// Tile height for chunked row loops: [`CHUNK_ROWS`] when `Rows` is divisible by it, else `Rows`.
#[derive(Clone, Debug)]
pub(crate) struct TileHeight<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for TileHeight<Rows> {
    const NAME: Ident = Ident::new("TileHeight");
    const SIZE: usize = if Rows::SIZE.is_multiple_of(CHUNK_ROWS) {
        CHUNK_ROWS
    } else {
        Rows::SIZE
    };
}

/// Rows per cluster inside one [`TileHeight`] tile.
#[derive(Clone, Debug)]
pub(crate) struct TileHalf<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for TileHalf<Rows> {
    const NAME: Ident = Ident::new("TileHalf");
    const SIZE: usize = {
        let h = TileHeight::<Rows>::SIZE;
        if h > 8 && h.is_multiple_of(2) {
            h / 2
        } else {
            h
        }
    };
}

/// Number of feature slices per row (`<= 8`) in 64-row tiled layouts (`32 * parts <= 256` slices).
#[derive(Clone, Debug)]
pub(crate) struct FeatureParts<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for FeatureParts<Hidden> {
    const NAME: Ident = Ident::new("FeatureParts");
    const SIZE: usize = {
        assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(8));
        let units = Hidden::SIZE / 8;
        let mut parts = if units < 8 { units } else { 8 };
        while parts > 1 && !units.is_multiple_of(parts) {
            parts -= 1;
        }
        parts
    };
}

/// Contiguous features held by one slice in a 64-row tiled layout.
#[derive(Clone, Debug)]
pub(crate) struct SliceWidth<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for SliceWidth<Hidden> {
    const NAME: Ident = Ident::new("SliceWidth");
    const SIZE: usize = Hidden::SIZE / FeatureParts::<Hidden>::SIZE;
}

/// Smallest multiple of 8 dividing `Joined<Streams, Hidden>` into at most 256 hardware slices.
#[derive(Clone, Debug)]
pub(crate) struct JoinChunk<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for JoinChunk<Streams, Hidden> {
    const NAME: Ident = Ident::new("JoinChunk");
    const SIZE: usize = {
        let total = Joined::<Streams, Hidden>::SIZE;
        assert!(total > 0 && total.is_multiple_of(8));
        let mut chunk = 8;
        while total / chunk > 256 || !total.is_multiple_of(chunk) {
            chunk += 8;
        }
        chunk
    };
}

/// Rows handled by one hardware slice in [`Sinkhorn`] (`ceil(Rows / 512)`, dividing `Rows`).
#[derive(Clone, Debug)]
pub(crate) struct BalancePerSlice<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BalancePerSlice<Rows> {
    const NAME: Ident = Ident::new("BalancePerSlice");
    const SIZE: usize = {
        assert!(Rows::SIZE > 0);
        let mut per = Rows::SIZE.div_ceil(WAVE_MAX_ROWS);
        while !Rows::SIZE.is_multiple_of(per) {
            per += 1;
        }
        per
    };
}

/// Slices per cluster in [`Sinkhorn`] (`<= 256`).
#[derive(Clone, Debug)]
pub(crate) struct BalanceSlices<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BalanceSlices<Rows> {
    const NAME: Ident = Ident::new("BalanceSlices");
    const SIZE: usize = {
        let total = Rows::SIZE / BalancePerSlice::<Rows>::SIZE;
        if total >= 2 && total.is_multiple_of(2) {
            total / 2
        } else {
            total
        }
    };
}

/// Per-cluster slice count used by [`Coefficients`] and [`HeadWeights`] over joined features.
pub(crate) type JoinSlices<Streams, Hidden> = m![
    { Symbol<Joined<Streams, Hidden>> } / ({ Symbol<JoinChunk<Streams, Hidden>> }) # 256
];

/// Contiguous BF16 hidden rows `[Rows, Hidden]` in HBM.
pub type RowsHbm<Chips, Rows, Hidden> = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

/// Multi-stream BF16 residual tensor `[Rows, Streams, Hidden]` in HBM.
pub type StreamsHbm<Chips, Rows, Streams, Hidden> =
    HbmTensor<bf16, Chips, m![Rows, Streams, Hidden]>;

/// Per-row FP32 vector `[Rows, Width]` in HBM.
pub type RowVecHbm<Chips, Rows, Width> = HbmTensor<f32, Chips, m![Rows, Width]>;

/// Per-row FP32 mixing matrix `[Rows, Source, Target]` in HBM.
pub type MatrixHbm<Chips, Rows, Source, Target> = HbmTensor<f32, Chips, m![Rows, Source, Target]>;

/// Contiguous BF16 hidden row `[Hidden]` resident in DM.
pub type RowsDm<Chips, Cl, Sl, Hidden> = DmTensor<bf16, Chips, Cl, Sl, m![Hidden]>;

/// Multi-stream BF16 residual tensor `[Streams, Hidden]` resident in DM.
pub type StreamsDm<Chips, Cl, Sl, Streams, Hidden> =
    DmTensor<bf16, Chips, Cl, Sl, m![Streams, Hidden]>;

/// Per-row FP32 vector `[Width]` resident in DM.
pub type RowVecDm<Chips, Cl, Sl, Width> = DmTensor<f32, Chips, Cl, Sl, m![Width]>;

/// Per-row FP32 mixing matrix `[Source, Target]` resident in DM.
pub type MatrixDm<Chips, Cl, Sl, Source, Target> = DmTensor<f32, Chips, Cl, Sl, m![Source, Target]>;

/// Power-of-two row prefix extent for hardware-constrained small-batch slicing (`8` or `64`).
#[derive(Clone, Debug)]
pub(crate) struct PrefixRows<const P: usize>;

impl<const P: usize> AxisName for PrefixRows<P> {
    const NAME: Ident = Ident::new("HyperPrefixRows");
    const SIZE: usize = P;
}

/// Largest feature-slice factor `p` fitting `WaveSlices * p <= 256` with 256-byte HBM burst
/// alignment (`(Hidden / p) * 2 % 256 == 0`), falling back to `1` when `Hidden * 2 < 256`.
#[derive(Clone, Debug)]
pub(crate) struct BurstParts<Rows, Hidden>(PhantomData<(Rows, Hidden)>);

impl<Rows: AxisName, Hidden: AxisName> AxisName for BurstParts<Rows, Hidden> {
    const NAME: Ident = Ident::new("BurstParts");
    const SIZE: usize = {
        assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(8));
        let max_by_slices = 256 / WaveSlices::<Rows>::SIZE;
        let max_p = if max_by_slices < 4 { max_by_slices } else { 4 };
        let units = Hidden::SIZE / 8;
        let mut p = if max_p < units { max_p } else { units };
        while p > 1 && (!units.is_multiple_of(p) || !((Hidden::SIZE / p) * 2).is_multiple_of(256)) {
            p -= 1;
        }
        p
    };
}

/// Contiguous features per slice in a 256-byte-burst-aligned single wave.
#[derive(Clone, Debug)]
pub(crate) struct BurstWidth<Rows, Hidden>(PhantomData<(Rows, Hidden)>);

impl<Rows: AxisName, Hidden: AxisName> AxisName for BurstWidth<Rows, Hidden> {
    const NAME: Ident = Ident::new("BurstWidth");
    const SIZE: usize = Hidden::SIZE / BurstParts::<Rows, Hidden>::SIZE;
}

/// Slice-padding stride per row in a burst-aligned single wave (`256 / WaveSlices`).
#[derive(Clone, Debug)]
pub(crate) struct BurstMaxParts<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BurstMaxParts<Rows> {
    const NAME: Ident = Ident::new("BurstMaxParts");
    const SIZE: usize = 256 / WaveSlices::<Rows>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct WaveSlicePad<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for WaveSlicePad<Rows> {
    const NAME: Ident = Ident::new("WaveSlicePad");
    const SIZE: usize = 256 / BurstMaxParts::<Rows>::SIZE;
}

/// Single-wave slice mapping splitting `Hidden` into 256-byte-aligned [`BurstWidth`] segments.
pub(crate) type BurstSlice<Rows, Hidden> = m![
    Rows % ({ Symbol<WaveRows<Rows>> }) % ({ Symbol<WaveSlices<Rows>> })
        # ({ Symbol<WaveSlicePad<Rows>> }),
    Hidden / ({ Symbol<BurstWidth<Rows, Hidden>> }) # ({ Symbol<BurstMaxParts<Rows>> })
];
pub(crate) type BurstDm<D, Chips, Rows, Hidden, E> =
    DmTensor<D, Chips, WaveCluster<Rows>, BurstSlice<Rows, Hidden>, E>;
pub(crate) type BurstVrf<D, Chips, Rows, Hidden, E> =
    VrfTensor<D, Chips, WaveCluster<Rows>, BurstSlice<Rows, Hidden>, E>;

pub(crate) type TileCluster<Rows> =
    m![Rows % ({ Symbol<TileHeight<Rows>> }) / ({ Symbol<TileHalf<Rows>> }) # 2];
pub(crate) type WaveCluster<Rows> =
    m![Rows % ({ Symbol<WaveRows<Rows>> }) / ({ Symbol<WaveSlices<Rows>> }) # 2];
pub(crate) type TiledSlice<Rows, Hidden> =
    m![Rows % ({ Symbol<TileHalf<Rows>> }), Hidden / ({ Symbol<SliceWidth<Hidden>> }) # 8];

pub(crate) type TileDm<D, Chips, Rows, Slices, E> =
    DmTensor<D, Chips, TileCluster<Rows>, Slices, E>;
pub(crate) type TileVrf<D, Chips, Rows, Slices, E> =
    VrfTensor<D, Chips, TileCluster<Rows>, Slices, E>;
pub(crate) type ChunkDm<D, Chips, Rows, Hidden, E> =
    DmTensor<D, Chips, TileCluster<Rows>, TiledSlice<Rows, Hidden>, E>;
pub(crate) type ChunkVrf<D, Chips, Rows, Hidden, E> =
    VrfTensor<D, Chips, TileCluster<Rows>, TiledSlice<Rows, Hidden>, E>;

/// FP32 epsilon decoded from its `usize` bit pattern.
#[inline(always)]
pub(crate) const fn decode_eps<const EPSILON: usize>() -> f32 {
    assert!(EPSILON <= u32::MAX as usize);
    f32::from_bits(EPSILON as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::Load;
    use crate::modules::residual::hyper::{HyperMap, HyperMix, context, uses_single_wave};
    use crate::ops::index::convert::Convert;
    use crate::ops::pointwise::activation::Silu;
    use crate::tensor::axis::Eight;
    use crate::tensor::live::Live;
    use crate::tensor::memory::residency::Residency;
    use crate::tensor::parallel::Chip;
    use crate::tensor::scalar::Value;
    use crate::{Module, Op};
    use furiosa_opt_core::{
        Context, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
    };

    axes![
        S4 = 4,
        H32 = 32,
        H64 = 64,
        H4096 = 4096,
        R16 = 16,
        R512 = 512,
        R1024 = 1024
    ];

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn ref_expand(rows: &[bf16], n_rows: usize, streams: usize, hidden: usize) -> Vec<bf16> {
        let mut out = Vec::with_capacity(n_rows * streams * hidden);
        for r in 0..n_rows {
            let row = &rows[r * hidden..(r + 1) * hidden];
            for _ in 0..streams {
                out.extend_from_slice(row);
            }
        }
        out
    }

    fn ref_collapse(
        streams: &[bf16],
        pre: &[f32],
        n_rows: usize,
        n_streams: usize,
        pre_stride: usize,
        hidden: usize,
    ) -> Vec<bf16> {
        let mut out = vec![bf16::from_f32(0.0); n_rows * hidden];
        for r in 0..n_rows {
            for d in 0..hidden {
                let mut acc = 0.0_f32;
                for s in 0..n_streams {
                    let x = streams[(r * n_streams + s) * hidden + d].to_f32();
                    acc += x * pre[r * pre_stride + s];
                }
                out[r * hidden + d] = bf16::from_f32(acc);
            }
        }
        out
    }

    fn ref_sinkhorn_direct(
        logits: &[f32],
        n_rows: usize,
        streams: usize,
        iters: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; n_rows * streams * streams];
        for r in 0..n_rows {
            let base = r * streams * streams;
            let mut mat = vec![0.0_f32; streams * streams];
            for s in 0..streams {
                let row = &logits[base + s * streams..base + (s + 1) * streams];
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|&v| (v - top).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for t in 0..streams {
                    mat[s * streams + t] = exps[t] / sum + eps;
                }
            }
            if iters >= 1 {
                for t in 0..streams {
                    let col: f32 = (0..streams).map(|s| mat[s * streams + t]).sum();
                    for s in 0..streams {
                        mat[s * streams + t] /= col + eps;
                    }
                }
                for _ in 1..iters {
                    for s in 0..streams {
                        let row: f32 = (0..streams).map(|t| mat[s * streams + t]).sum();
                        for t in 0..streams {
                            mat[s * streams + t] /= row + eps;
                        }
                    }
                    for t in 0..streams {
                        let col: f32 = (0..streams).map(|s| mat[s * streams + t]).sum();
                        for s in 0..streams {
                            mat[s * streams + t] /= col + eps;
                        }
                    }
                }
            }
            out[base..base + streams * streams].copy_from_slice(&mat);
        }
        out
    }

    fn ref_sinkhorn_scaled(
        logits: &[f32],
        n_rows: usize,
        streams: usize,
        iters: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; n_rows * streams * streams];
        let eps_term = eps / streams as f32;
        for r in 0..n_rows {
            let base = r * streams * streams;
            let mut mat = vec![0.0_f32; streams * streams];
            for s in 0..streams {
                let row = &logits[base + s * streams..base + (s + 1) * streams];
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|&v| (v - top).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for t in 0..streams {
                    mat[s * streams + t] = exps[t] / sum + eps;
                }
            }
            if iters == 0 {
                out[base..base + streams * streams].copy_from_slice(&mat);
                continue;
            }
            let mut v = vec![0.0_f32; streams];
            for t in 0..streams {
                let col: f32 = (0..streams).map(|s| mat[s * streams + t] + eps_term).sum();
                v[t] = 1.0 / col;
            }
            if iters == 1 {
                for s in 0..streams {
                    for t in 0..streams {
                        out[base + s * streams + t] = mat[s * streams + t] * v[t];
                    }
                }
                continue;
            }
            let mut u = vec![0.0_f32; streams];
            for s in 0..streams {
                let row: f32 = (0..streams)
                    .map(|t| mat[s * streams + t] * v[t] + eps_term)
                    .sum();
                u[s] = 1.0 / row;
            }
            for t in 0..streams {
                let col: f32 = (0..streams)
                    .map(|s| mat[s * streams + t] * u[s] * v[t] + eps_term)
                    .sum();
                v[t] /= col;
            }
            for _ in 0..iters.saturating_sub(2) {
                for s in 0..streams {
                    let row: f32 = (0..streams)
                        .map(|t| mat[s * streams + t] * u[s] * v[t] + eps_term)
                        .sum();
                    u[s] /= row;
                }
                for t in 0..streams {
                    let col: f32 = (0..streams)
                        .map(|s| mat[s * streams + t] * u[s] * v[t] + eps_term)
                        .sum();
                    v[t] /= col;
                }
            }
            for s in 0..streams {
                for t in 0..streams {
                    out[base + s * streams + t] = mat[s * streams + t] * u[s] * v[t];
                }
            }
        }
        out
    }

    fn ref_mix(
        streams: &[bf16],
        branch: &[bf16],
        h_res: &[f32],
        post: &[f32],
        n_rows: usize,
        n_streams: usize,
        hidden: usize,
    ) -> Vec<bf16> {
        let mut out = vec![bf16::from_f32(0.0); n_rows * n_streams * hidden];
        for r in 0..n_rows {
            for t in 0..n_streams {
                for d in 0..hidden {
                    let mut acc = 0.0_f32;
                    for s in 0..n_streams {
                        let x = streams[(r * n_streams + s) * hidden + d].to_f32();
                        acc += h_res[(r * n_streams + s) * n_streams + t] * x;
                    }
                    acc += post[r * n_streams + t] * branch[r * hidden + d].to_f32();
                    out[(r * n_streams + t) * hidden + d] = bf16::from_f32(acc);
                }
            }
        }
        out
    }

    /// Derived hardware geometry axes stay within slice and packet limits across envelopes.
    #[test]
    fn derived_axes_respect_hardware_slice_limits_across_geometries() {
        assert_eq!(WaveRows::<R16>::SIZE, 16);
        assert_eq!(WaveSlices::<R16>::SIZE, 8);
        assert_eq!(WaveRows::<R512>::SIZE, 512);
        assert_eq!(WaveSlices::<R512>::SIZE, 256);
        assert_eq!(WaveRows::<R1024>::SIZE, 512);
        assert_eq!(WaveSlices::<R1024>::SIZE, 256);

        assert_eq!(TileHeight::<R16>::SIZE, 16);
        assert_eq!(TileHalf::<R16>::SIZE, 8);
        assert_eq!(TileHeight::<R1024>::SIZE, 64);
        assert_eq!(TileHalf::<R1024>::SIZE, 32);

        assert_eq!(FeatureParts::<H32>::SIZE, 4);
        assert_eq!(SliceWidth::<H32>::SIZE, 8);
        assert_eq!(FeatureParts::<H64>::SIZE, 8);
        assert_eq!(SliceWidth::<H64>::SIZE, 8);
        assert_eq!(FeatureParts::<H4096>::SIZE, 8);
        assert_eq!(SliceWidth::<H4096>::SIZE, 512);

        assert_eq!(Joined::<S4, H4096>::SIZE, 16384);
        assert_eq!(JoinChunk::<S4, H4096>::SIZE, 64);
        assert_eq!(JoinChunk::<S4, H64>::SIZE, 8);

        assert_eq!(BalancePerSlice::<R512>::SIZE, 1);
        assert_eq!(BalanceSlices::<R512>::SIZE, 256);
        assert_eq!(BalancePerSlice::<R1024>::SIZE, 2);
        assert_eq!(BalanceSlices::<R1024>::SIZE, 256);

        assert_eq!(Terms::<S4>::SIZE, 5);
        assert_eq!(TermsPad::<S4>::SIZE, 8);
        assert_eq!(Groups::<S4>::SIZE, 6);
    }

    /// Scaling-vector Sinkhorn matches direct FP32 normalization and yields doubly-stochastic rows.
    #[test]
    fn sinkhorn_scaling_vectors_match_direct_normalization_and_are_doubly_stochastic() {
        let eps = Sinkhorn::<S4, SINKHORN_ITERS, EPSILON>::epsilon();
        let logits: Vec<f32> = (0..32)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.5 - 0.3)
            .collect();

        for iters in [0, 1, 2, SINKHORN_ITERS] {
            let direct = ref_sinkhorn_direct(&logits, 2, 4, iters, eps);
            let scaled = ref_sinkhorn_scaled(&logits, 2, 4, iters, eps);
            let max_diff = direct
                .iter()
                .zip(&scaled)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "iters={iters}: direct vs scaled max_diff={max_diff}"
            );
        }

        let balanced = ref_sinkhorn_scaled(&logits, 2, 4, SINKHORN_ITERS, eps);
        for r in 0..2 {
            for s in 0..4 {
                let row_sum: f32 = (0..4).map(|t| balanced[r * 16 + s * 4 + t]).sum();
                assert!((row_sum - 1.0).abs() < 1e-4, "row_sum={row_sum}");
            }
            for t in 0..4 {
                let col_sum: f32 = (0..4).map(|s| balanced[r * 16 + s * 4 + t]).sum();
                assert!((col_sum - 1.0).abs() < 1e-4, "col_sum={col_sum}");
            }
        }
    }

    /// Hyper-connection reference arithmetic matches hi/lo BF16 dot, RMS norm, collapse, and mix.
    #[test]
    fn manifold_hyper_site_reference_arithmetic_matches_bf16_contract() {
        let (n_rows, s, hidden) = (2, 4, 8);
        let eps = f32::from_bits(EPSILON as u32);
        let base_rows: Vec<bf16> = (0..n_rows * hidden)
            .map(|i| bf16::from_f32(((i as f32) * 0.19).cos()))
            .collect();
        let expanded = ref_expand(&base_rows, n_rows, s, hidden);

        let joined = s * hidden;
        let f32_w: Vec<f32> = (0..joined)
            .map(|i| ((i as f32) * 0.13).sin() * 0.25)
            .collect();
        let hi: Vec<bf16> = f32_w.iter().map(|&w| bf16::from_f32(w)).collect();
        let lo: Vec<bf16> = f32_w
            .iter()
            .zip(&hi)
            .map(|(&w, &h)| bf16::from_f32(w - h.to_f32()))
            .collect();
        let row0 = &expanded[..joined];
        let rms = (row0
            .iter()
            .map(|v| {
                let x = v.to_f32();
                x * x
            })
            .sum::<f32>()
            / joined as f32
            + eps)
            .sqrt();
        let dot_f32: f32 = row0
            .iter()
            .zip(&f32_w)
            .map(|(x, w)| (x.to_f32() / rms) * w)
            .sum();
        let dot_hilo: f32 = row0
            .iter()
            .zip(hi.iter().zip(&lo))
            .map(|(x, (h, l))| (x.to_f32() / rms) * (h.to_f32() + l.to_f32()))
            .sum();
        assert!((dot_hilo - dot_f32).abs() < 1e-4);
        assert!((sigmoid(dot_hilo) + eps - (sigmoid(dot_f32) + eps)).abs() < 1e-4);

        let mut pre = vec![0.0_f32; n_rows * 8];
        for r in 0..n_rows {
            for k in 0..s {
                pre[r * 8 + k] = 1.0 / s as f32;
            }
        }
        let collapsed = ref_collapse(&expanded, &pre, n_rows, s, 8, hidden);
        assert_eq!(collapsed, base_rows);

        let mut h_res = vec![0.0_f32; n_rows * s * s];
        for r in 0..n_rows {
            for k in 0..s {
                h_res[r * s * s + k * s + k] = 1.0;
            }
        }
        let post = vec![2.0 * sigmoid(0.0); n_rows * s];
        let mixed = ref_mix(&expanded, &collapsed, &h_res, &post, n_rows, s, hidden);
        for r in 0..n_rows {
            for t in 0..s {
                for d in 0..hidden {
                    let expected = bf16::from_f32(2.0 * base_rows[r * hidden + d].to_f32());
                    assert_eq!(mixed[(r * s + t) * hidden + d], expected);
                }
            }
        }
    }

    /// Real NPU hyper-connection leaves compose inside `HyperMix<4, 1, ...>` over `HyperMap` and `Method`.
    #[test]
    fn hyper_mix_real_leaves_compose_over_core() {
        type SingleWave = HyperMap<R512, H4096, Chip>;
        type ChunkedWave = HyperMap<R1024, H4096, m![4]>;
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type SubBf16 = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;

        type SingleRows = HbmTensor<bf16, Chip, m![R512, H64]>;
        type SingleStreams = HbmTensor<bf16, Chip, m![R512, S4, H64]>;
        type ChunkedRows = HbmTensor<bf16, Chip, m![R1024, H64]>;
        type ChunkedStreams = HbmTensor<bf16, Chip, m![R1024, S4, H64]>;
        type ChunkedLogits = HbmTensor<f32, Chip, m![R1024, S4, { Symbol<Dest<S4>> }]>;

        type PreLeaf = WeightedCollapse<S4, HeadWeights<S4, H64>>;
        type MixLeaf = ManifoldMix<S4, Coefficients<S4, H64, SINKHORN_ITERS>>;
        type LayerHyper = HyperMix<4, 1, PreLeaf, Silu, MixLeaf>;

        fn assert_leaf_traits<T: DeviceSend + Residency>() {}
        fn assert_load_unit<T: for<'a> Load<&'a crate::load::Checkpoint>>() {}

        assert!(uses_single_wave(512));
        assert!(!uses_single_wave(1024));
        assert!(is_legal_mapping::<SingleWave>());
        assert!(fits_sram::<bf16, SingleWave>());
        assert!(fits_sram::<bf16, ChunkedWave>());
        assert!(is_legal_convert::<SingleWave, ChunkedWave>(Transfer::Pdma));
        assert!(!is_legal_convert::<SingleWave, ChunkedWave>(Transfer::Tdma));
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);

        assert_leaf_traits::<StreamExpand<S4>>();
        assert_leaf_traits::<StreamCollapse<S4>>();
        assert_leaf_traits::<Sinkhorn<S4, SINKHORN_ITERS>>();
        assert_leaf_traits::<HeadWeights<S4, H64>>();
        assert_leaf_traits::<Coefficients<S4, H64, SINKHORN_ITERS>>();
        assert_leaf_traits::<ManifoldMix<S4>>();
        assert_leaf_traits::<MixLeaf>();
        assert_leaf_traits::<LayerHyper>();
        assert_load_unit::<StreamExpand<S4>>();
        assert_load_unit::<StreamCollapse<S4>>();
        assert_load_unit::<Sinkhorn<S4, SINKHORN_ITERS>>();
        assert_load_unit::<ManifoldMix<S4>>();

        let _compose_witness: fn(
            &mut Device,
            &LayerHyper,
            SingleRows,
            ChunkedRows,
            Live<ChunkedRows, R1024>,
            Value<Chip>,
            ChunkedLogits,
            &HbmTensor<f32, Chip, m![R512, Eight]>,
        ) -> (SingleStreams, ChunkedStreams, ChunkedLogits) =
            |device, layer, single_rows, chunked_rows, live_rows, count, logits, pre| {
                let expand = StreamExpand::<S4>::new();
                let collapse = StreamCollapse::<S4>::new();
                let sinkhorn = Sinkhorn::<S4, SINKHORN_ITERS>::new();
                let mix = ManifoldMix::<S4>::new();
                let bridge = Convert::<SingleWave, ChunkedWave, { Transfer::Pdma }>::new();

                let single_streams: SingleStreams = Module::forward(
                    &expand,
                    &mut *device,
                    MainBf16::default(),
                    &mut (),
                    &single_rows,
                );
                let _collapsed = Module::forward(
                    &collapse,
                    &mut *device,
                    SubBf16::default(),
                    &mut (),
                    (&single_streams, pre),
                );
                let single_out =
                    layer.forward(&mut *device, SubBf16::default(), &mut (), single_streams);

                let chunked_streams: ChunkedStreams = Module::forward(
                    &expand,
                    &mut *device,
                    MainBf16::default(),
                    &mut (),
                    (&chunked_rows, &count),
                );
                let chunked_streams = Module::forward(
                    &bridge,
                    &mut *device,
                    Method::<{ Context::Pdma }, { Transfer::Pdma }>,
                    &mut (),
                    chunked_streams,
                );
                let chunked_out =
                    layer.forward(&mut *device, SubBf16::default(), &mut (), chunked_streams);

                let live_streams = Module::forward(
                    &expand,
                    &mut *device,
                    MainBf16::default(),
                    &mut (),
                    &live_rows,
                );
                let live_pre = Op::forward(&layer.expand.weights, &mut *device, &live_streams);
                let live_collapsed = Module::forward(
                    &collapse,
                    &mut *device,
                    SubBf16::default(),
                    &mut (),
                    (&live_streams, live_pre.value()),
                );
                let site = Op::forward(&layer.collapse.params, &mut *device, &live_streams);
                let _mixed = Module::forward(
                    &mix,
                    &mut *device,
                    SubBf16::default(),
                    &mut (),
                    (&live_streams, live_collapsed.value(), site.value()),
                );

                let balanced =
                    Module::forward(&sinkhorn, device, SubBf16::default(), &mut (), &logits);
                (single_out, chunked_out, balanced)
            };
        let _ = _compose_witness;
    }

    /// Hyper DM leaves honor `Method<{ Context::Main|Sub }, { Transfer::Noop }, { Quant::Bf16|Inherit }>`
    /// and plain environments on arbitrary legal DM mappings.
    #[test]
    fn hyper_dm_leaves_honor_method_main_and_sub() {
        axes![Chip = 1, Cl = 2, Sl = 16, S4 = 4, H64 = 64, WPad = 8];
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type SubInherit = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Inherit }>;
        type DmRow = RowsDm<m![Chip], m![Cl], m![Sl], H64>;
        type DmStreams = StreamsDm<m![Chip], m![Cl], m![Sl], S4, H64>;
        type DmMat = MatrixDm<m![Chip], m![Cl], m![Sl], S4, Dest<S4>>;
        type DmVec = RowVecDm<m![Chip], m![Cl], m![Sl], WPad>;

        let _witness: fn(&mut Device, &DmRow, &DmVec, &DmMat) -> (DmStreams, DmRow, DmStreams) =
            |device, row, weights, mat| {
                let expand = StreamExpand::<S4>::new();
                let collapse = StreamCollapse::<S4>::new();
                let mix = ManifoldMix::<S4>::new();

                let streams =
                    Module::forward(&expand, &mut *device, SubInherit::default(), &mut (), row);
                let collapsed = Module::forward(
                    &collapse,
                    &mut *device,
                    SubInherit::default(),
                    &mut (),
                    (&streams, weights),
                );
                let mixed = Module::forward(
                    &mix,
                    &mut *device,
                    MainBf16::default(),
                    &mut (),
                    (&streams, &collapsed, mat, weights),
                );
                let _plain = Module::forward(&expand, device, (), &mut (), row);
                (streams, collapsed, mixed)
            };
        let _ = _witness;
    }
}
