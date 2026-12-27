//! The order a model's leaves run in, kept apart from the tree that holds them and the leaves
//! themselves: a leaf computes, the schedule says when.
//!
//! - [`decoder`]: a decoder's family loops over its layers and its row tiles.

pub(crate) mod decoder;

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub(crate) struct Begin<T>(pub(crate) T);
