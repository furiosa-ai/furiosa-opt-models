//! What a layout says when the kernel compiles, and the mappings that layouts share.

pub(crate) use join::{disjoint_axis_dividing, join_axis, split_outer_join};
pub(crate) use reflect::{AxisFactor, SizeOf, Switched};
pub(crate) use relate::{
    has_axis, has_copies, leading_axes, matches_broadcast, reduces_only_axis, same_mapping,
};
pub(crate) use rows::{BroadcastClusters, BroadcastSlices, Flat};
pub use rows::{Clusters, Eight, Lanes, Packet, Packets, RowGroups, Single, Sixteen, Tile};

mod join;
mod reflect;
mod relate;
mod rows;
