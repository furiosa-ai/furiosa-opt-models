//! Causal attention of one prompt chunk over a paged FP8 or BF16 cache, as single-command leaves.
//!
//! - [`streamed`] keeps a block of queries in registers and streams keys and values past them,
//!   which visits half as many pairs above the diagonal.
//! - [`resident`] keeps a wide span of keys and values in registers and streams queries past
//!   them, which loads each key once for every query of the chunk.
//!
//! Both keep a running peak and unnormalized products a query block, so a caller chooses the
//! order of spans and blocks and what runs between them.

use furiosa_opt_std::prelude::*;

mod pages;
pub mod resident;
mod shared;
pub mod streamed;

/// Attended rows as the next projection's codes: tiles of 256 rows, by half head.
pub type HeadSpill<Chips, All, KvHeads, Groups, Head> =
    HbmTensor<f8e4m3, Chips, m![All / 256, KvHeads, Groups, Head / 64, All % 256, Head % 64]>;

pub use pages::{
    BlockTable, CausalChunkMasks, CausalChunkPages, LandPositions, PositionTable, Reach,
};
pub use shared::{LoadHeads, ShareHeads, SharedSpill};
