//! The routing of a mixture of experts: the experts of each row, and their outputs weighted.

pub(crate) use crate::kernels::routing::fold;
pub use crate::kernels::routing::{Probabilities, combine, normalize, top_k};
