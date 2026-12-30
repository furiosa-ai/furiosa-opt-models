//! What a layout says when the kernel compiles, and the mappings that layouts share.

pub use map::ConstMap;
pub(crate) use reflect::{AxisFactor, ConstMapping, SizeOf};
pub use reshape::{Dm, Hbm};
pub(crate) use rows::{BroadcastClusters, BroadcastSlices, Flat};
pub use rows::{Clusters, Eight, Lanes, Packet, Packets, RowGroups, Single, Sixteen, Tile};

mod join;
mod map;
mod reflect;
mod relate;
mod reshape;
mod rows;
