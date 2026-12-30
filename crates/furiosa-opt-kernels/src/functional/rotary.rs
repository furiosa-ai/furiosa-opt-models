//! Rotary position embedding: each head's channel pairs rotated by the angles of its row.

pub(crate) use crate::kernels::rotary::{
    CoefficientRows, HeadSlice, Qkv, RowAxis, rotate, rotate_heads, rotate_intra, rotate_pair,
    rotate_parts, rotate_rows,
};
pub use crate::kernels::rotary::{Phases, Rotation, Row};

pub(crate) mod ahead {
    pub(crate) use crate::kernels::rotary::ahead::write_live;
}

pub mod group {
    pub(crate) use crate::kernels::rotary::group::{
        Gather, Rotation, Rotations, Tempered, Tile, gather, temper,
    };
    pub use crate::kernels::rotary::group::{InputHalf, OutputHalf, TableIn};
}

pub(crate) mod normalized_heads {
    pub(crate) use crate::kernels::rotary::normalized_heads::{Table, rotate_normalized_heads};
}
