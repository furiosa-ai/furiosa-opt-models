//! Completion tracking and reusable residency for typed model weight trees.
//!
//! Host sources, pinned images, optional device copies, and scoped readers have separate owners.

pub use context::{DeviceContext, SharedDevice};
pub use work::{Completion, block_on};

pub(crate) use cell::{Cells, to_cells};
pub(crate) use resident::{Launches, Resident};

mod cell;
mod context;
mod gate;
mod impls;
mod parameter;
mod resident;
mod source;
pub(crate) mod tree;
mod upload;
mod work;
