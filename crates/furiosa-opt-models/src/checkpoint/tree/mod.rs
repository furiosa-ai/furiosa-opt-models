//! Where a kernel weight tree lies, and its moves between memories.
//!
//! - A tree in [`Stored`] keeps validated [`Source`] recipes, which hold no weight bytes; one in
//!   [`Delta`] keeps those of a partial update, `None` for each leaf it lacks.
//! - A tree in [`Staged`] keeps shared, kernel-laid-out host bytes, one image of each layer that every
//!   chip replicates ([`HostLeaf`]).
//! - A leaf of a stack is one tensor whose outermost axis is
//!   [`Depth`](furiosa_opt_kernels::tensor::memory::Depth); a [`Source`] and a [`HostLeaf`] hold its
//!   layers apart, so an update reads and shares one alone.
//! - Each move takes a tree through [`Transfer`](furiosa_opt_kernels::tensor::memory::Transfer) with one
//!   visitor, a `Map` or a `Patch`, which moves the layers of a leaf one at a time.
//! - Tied leaves share one backing in every memory: they name one tie, by which a move finds the first
//!   of them that moved.

mod memory;
mod motion;
mod source;

#[cfg(test)]
pub(crate) use memory::Image;
pub(crate) use memory::{Delta, HostLeaf, Staged, Stored};
pub(crate) use motion::{
    borrow, download, load, load_device, overwrite, overwrite_host, replace, replace_host,
    share_host, stage, upload,
};
pub(crate) use source::{Leaf, Source, depth, layer, next_tie};
