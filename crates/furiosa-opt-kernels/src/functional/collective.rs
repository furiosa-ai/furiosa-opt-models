//! What the chips of a placement join: sums of their vectors, and every chip's part on every chip.

pub use crate::kernels::collective::{ChipMap, Part, Shard};
pub(crate) use crate::kernels::collective::{
    OutputScalar, Rows, all_reduce_matrix, all_reduce_vector,
};

pub mod gather {
    pub(crate) use crate::kernels::collective::gather::{
        Fresh, all_gather_parts, all_gather_rows, all_gather_tiles,
    };
    pub use crate::kernels::collective::gather::{InTiles, Pieces, Tile, Tiled, Whole};
}

pub mod packed {
    pub(crate) use crate::kernels::collective::packed::Hidden;
    pub use crate::kernels::collective::packed::{Partial, add_partial, reduce_packed};
}
