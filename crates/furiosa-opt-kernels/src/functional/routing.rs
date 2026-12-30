//! The routing of a mixture of experts: the experts of each row, and their outputs weighted.

pub(crate) use crate::kernels::routing::combine_experts;
pub use crate::kernels::routing::{Probabilities, normalize_l1, reduce_experts, topk};
