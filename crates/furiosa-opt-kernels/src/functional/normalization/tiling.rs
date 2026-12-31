//! The slices an RMS norm spreads a row over, budgeted against a slice's vector registers.

use crate::primitives::hardware::engine::VRF;

/// VRF bytes of one row's scalar: eight FP32 lanes.
const ROW: usize = 8 * 4;

/// VRF bytes a pass with register operands keeps for its register cache.
const CACHE: usize = 1024;

/// Slices a row of `width` features spans in a norm over HBM rows that keeps `vectors` feature
/// vectors and two row scalars in registers: the fewest, four or more, of whole 16-feature packets.
pub(crate) const fn parts(width: usize, vectors: usize) -> usize {
    let mut parts = 4;
    while !width.is_multiple_of(16 * parts) || vectors * width / parts * 4 + 2 * ROW + CACHE > VRF {
        parts *= 2;
        assert!(parts <= 64, "no part of the row fits the vector registers");
    }
    parts
}
