//! The order a model's leaves run in, kept apart from the tree that holds them and the leaves
//! themselves: a leaf computes, the schedule says when.
//!
//! - [`position`]: loop axes, coordinates, ranges, branch conditions, and count carriers.
//! - [`sequencer`]: tagless-final [`Sequencer`] trait and typed handle/operand/carry traits.
//! - [`eval`]: device interpreter executing `Module` leaves directly on hardware.
//! - [`quote`]: host interpreter extracting canonical v1 `ScheduleIr`.
//! - [`decoder`]: a decoder's family loops over its layers and its row tiles.

pub mod decoder;
pub mod eval;
pub mod position;
pub mod quote;
pub mod sequencer;

pub use decoder::{Decoder, Tokenwise};
pub use eval::{Eval, EvalValue};
pub use position::{
    Axis, Condition, CountCarrier, CountProjection, CountRange, DeviceScalarCount, IdxExpr, Index,
    Layer, Out, Range, Reduce, Row, ScalarCount, StagedCount, Tile,
};
pub use quote::{CarryEdge, IdxCond, MergeEdge, Operand, Quote, QuoteVal, ScheduleIr, Stmt};
pub use sequencer::{
    Arg, Args, BlocksRead, Carry, EvalRepr, Handle, OpId, Output, QuoteRepr, Sequencer, ValId,
};
