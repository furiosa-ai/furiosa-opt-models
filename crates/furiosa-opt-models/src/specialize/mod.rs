//! Values that specialize an op to the hardware, starting with the hardware's own limits: the
//! slices of a cluster and the register bytes of a slice, which an op's tiles budget against.

pub mod attention;
pub(crate) mod contraction;
pub(crate) mod convolution;
pub(crate) mod diffusion;
pub(crate) mod index;
pub(crate) mod normalization;
pub(crate) mod pointwise;
pub(crate) mod vocabulary;

/// Slices of a cluster.
pub(crate) const SLICES: usize = 256;

/// Bytes of the vector register file a slice holds.
pub(crate) const VRF: usize = 8192;

/// Bytes of the tensor register file a slice holds.
pub(crate) const TRF: usize = 65_536;

/// The plan of a pairwise all-reduce: one round for each bit of a chip's index, each adding a
/// chip's partial sum to the partial of the chip whose index differs in that bit.
pub(crate) mod collective {
    /// Streamed FP32 additions allow 1024 rows at 32 features per
    /// stripe. Keep the existing conservative tile bound for shorter inputs.
    pub(crate) const fn residual_rows(rows: usize, split: bool, long_stripe: usize) -> usize {
        if split && long_stripe <= 32 {
            if rows.is_multiple_of(1024) {
                return 1024;
            }
            if rows.is_multiple_of(512) {
                return 512;
            }
        }
        let full = super::VRF / (64 * size_of::<f32>());
        let clusters = if split && rows.is_multiple_of(2) {
            2
        } else {
            1
        };
        let mut tile = if split { 4 * full * clusters } else { full };
        while !rows.is_multiple_of(tile) {
            tile -= clusters;
        }
        tile
    }

    /// Rounds of an all-reduce over `chips` chips, a power of two.
    pub(crate) const fn rounds(chips: usize) -> usize {
        assert!(
            chips.is_power_of_two(),
            "a pairwise all-reduce pairs the chips bit by bit"
        );
        chips.ilog2() as usize
    }
}
