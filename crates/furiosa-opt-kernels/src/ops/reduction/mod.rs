//! Indexed and axis reductions over explicitly supplied device operands.

pub use argmax::{Argmax, Candidates, Elements, Extent, Part, ScatterMax, Selected, Selection};
pub use axis::{Max, PrefixSum, Sum};

mod argmax;
mod axis;
