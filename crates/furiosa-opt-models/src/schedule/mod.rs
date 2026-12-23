//! The order a model's leaves run in, kept apart from the tree that holds them and the leaves
//! themselves: a leaf computes, the schedule says when.
//!
//! - [`decoder`]: a decoder's family loops over its layers and its row tiles.

pub mod decoder;
pub mod eval;
pub mod position;
pub mod quote;
pub mod sequencer;

pub use decoder::{Decoder, Tokenwise};

pub mod prelude {
    pub use super::position::{
        CountCarrier, CountProjection, CountRange, DeviceScalarCount, Index, Range, ScalarCount,
        StagedCount,
    };
    pub use super::quote::{DescribeOp, SingleTensor, TensorDesc};
    pub use super::sequencer::{
        EmptyTensor, Handle, Layer, OpId, OutTile, ReduceTile, Row, Sequencer, Tile,
    };
}
