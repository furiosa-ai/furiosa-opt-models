//! The vector engine: the values that stream through a pass, what a pass reads and where it ends.
//!
//! A pass fetches its packets in an order ([`Packets`]), a stage function maps them as a stream of
//! the engine ([`VectorTensor`](furiosa_opt_std::prelude::VectorTensor)) or two of them as a
//! [`VectorTensorPair`](furiosa_opt_std::prelude::VectorTensorPair), and the pass stores the values
//! it returns. A pass has one unit for each operator, so it calls a method once.

pub(in crate::primitives) use fetch::Order;
pub use fetch::{Interleaved, Packets};
pub(crate) use fetch::{Looked, Own, ReadAs, Routed};
pub use layout::{Dense, Turned};
pub(crate) use layout::{Lays, Narrowed, Sink};
pub(in crate::primitives) use stages::{
    EightPair, Function, OwnQuarter, Quarter, QuarterPair, Stages,
};
pub(crate) use stream::{Argument, Eight, Lanes, Stream, cos_first};
pub(in crate::primitives) use stream::{Four, OwnEight};

mod fetch;
mod layout;
mod stages;
mod stream;
pub mod tag;
