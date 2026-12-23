//! Numerical operations and their device layouts.

#![deny(clippy::arbitrary_source_item_ordering)]

pub mod method;
pub mod scaled;
pub mod transfer;

// Elementwise functions.
pub mod pointwise;
pub(crate) mod vector;

// Projection and normalization.
pub mod linear;
pub mod normalization;
pub mod swiglu;

// Attention and sequence mixing.
pub mod attention;
pub mod recurrent;
pub mod rotary;

// Indexing, routing, and communication.
pub mod collective;
/// Rows selected or stored by index, and words copied between device buffers.
pub mod index;
pub mod reduction;
mod reduction_ops;
pub mod routing;

// Image and embedding functions.
pub mod convolution;
pub mod embedding;
pub mod gaussian;

pub mod prelude {
    pub use crate::Op;
    pub use crate::ops::attention::full::paged::PagedAttend;
    pub use crate::ops::attention::{Causal, ClearEmpty, ShiftExp};
    pub use crate::ops::convolution::CausalConv1d;
    pub use crate::ops::index::address::Offsets;
    pub use crate::ops::index::scatter::Scatter;
    pub use crate::ops::linear::contract::Contract;
    pub use crate::ops::linear::{Encode, Magnitude, Scale};
    pub use crate::ops::method::{
        AllGather, ChipSlice, ClusterSwap, Direct, HbmMulticast, Main, Pdma, Sub, Switch, Tdma,
    };
    pub use crate::ops::normalization::rms_norm::Normalize;
    pub use crate::ops::normalization::{InvNorm, RmsNorm, SquareSum};
    pub use crate::ops::pointwise::{
        Convert, Divide, Exp, Multiply, Sigmoid, Silu, Softplus, Subtract, SwiGlu,
        add::{Add, Zero},
    };
    pub use crate::ops::recurrent::{Difference, Mask, Outer, StateDot};
    pub use crate::ops::reduction::{Max, PrefixSum, Sum};
    pub use crate::ops::rotary::Rotary;
    pub use crate::ops::routing::{
        BlockCount, Exclude, Filter, Histogram, MaskActive, Owners, Rank, Slots, Winner,
    };
    pub use crate::ops::scaled::{Fp8Block, Fp8Channel, NvFp4, Scaled};
    pub use crate::ops::transfer::{
        self, Cross4, Gather, Peer, RevRing4, Ring4, Swap2, Swap4, Transfer,
    };
}
