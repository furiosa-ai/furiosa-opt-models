//! Generic module wrappers: they route operands and outputs between child modules and hold no
//! model constants.

pub use choice::Either;
pub use interleave::{Branch, Interleave};
pub(crate) use layers::Collection;
pub use layers::{Layers, Repeat, Rolled, Unrolled};
pub(crate) use order::Order;

mod choice;

mod layers;

mod interleave;

mod order;
