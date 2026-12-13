//! Tiles of a projection onto a vocabulary: the hidden features each slice contracts and the
//! vocabulary rows one weight pass holds.
//!
//! - Each pass issues the next pass's weights before its own contraction, so the weights stream
//!   under the compute; two passes' weights sit beside the input rows in data memory.
//! - Sixteen slices share a row's contraction where two passes of their chunks fit the weights'
//!   share of a slice's data memory, else thirty-two.

#![deny(clippy::arbitrary_source_item_ordering)]

/// A slice's data memory is sixteen pages of 32 KiB.
const PAGE: usize = 32 * 1024;

/// Data memory two passes of BF16 weights may take: the rest holds a pass's FP32 logits, the
/// resident per-vocabulary vectors and the staged rows.
const WEIGHTS: usize = 9 * PAGE;

/// The most vocabulary rows a pass holds.
pub(crate) const ROWS: usize = 264;

/// A pass's rows come eight at a time, since a per-vocabulary vector holds eight rows a word.
pub(crate) const STEP: usize = 8;

/// BF16 contraction chunks advance in two 256-bit packets.
const INPUT_STEP: usize = 32;

/// The maximum Rows64 stage: eight vector lanes, each holding eight row groups.
const STAGED_ROWS: usize = 8 * 8;

/// Hidden features each slice contracts.
pub(crate) const fn chunk(hidden: usize) -> usize {
    match 2 * ROWS * (hidden / 16) * 2 <= WEIGHTS {
        true if (hidden / 16).is_multiple_of(INPUT_STEP) => hidden / 16,
        true => aligned_chunk(hidden),
        false => hidden / 32,
    }
}

/// The widest 32-feature-aligned chunk that fits the supported Rows64 stage in tensor registers.
const fn aligned_chunk(hidden: usize) -> usize {
    let maximum = super::TRF / (STAGED_ROWS * 2);
    let mut parts = 1;
    while parts <= super::SLICES {
        if hidden.is_multiple_of(parts) {
            let chunk = hidden / parts;
            if chunk <= maximum && chunk.is_multiple_of(INPUT_STEP) {
                return chunk;
            }
        }
        parts *= 2;
    }
    hidden / 32
}

/// The rows a pass holds: the most rows, at most `most` and a multiple of `step`, that split a
/// slice's `block` of vocabulary rows into whole passes while two BF16 weight slabs fit in DM.
pub(crate) const fn pass(block: usize, chunk: usize, most: usize, step: usize) -> usize {
    let weights_rows = WEIGHTS / (chunk * 4);
    let most = if weights_rows < most {
        weights_rows
    } else {
        most
    };
    let mut rows = most - most % step;
    while rows > 0 && !block.is_multiple_of(rows) {
        rows -= step;
    }
    assert!(
        rows > 0,
        "no pass of whole steps splits the vocabulary block"
    );
    rows
}
