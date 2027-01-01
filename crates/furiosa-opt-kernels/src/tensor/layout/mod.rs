//! What a layout says when the kernel compiles, and the mappings that layouts share.

pub use cells::{Cells, Placed};
pub(crate) use join::{disjoint_axis, join_axis, split_join};
pub(crate) use reflect::{AxisFactor, Named, SizeOf, Switched};
pub(crate) use relate::{
    filled, fronts, has_axis, has_copies, innermost_divisible, leading_axes, matches_broadcast,
    only_axis, renames, same_mapping,
};
pub(crate) use rows::{BroadcastClusters, BroadcastSlices, FetchWidth};
pub use rows::{Clusters, Eight, Flat, Lanes, Packet, Packets, RowGroups, Single, Sixteen, Tile};

mod cells;
mod join;
mod reflect;
mod relate;
mod rows;
