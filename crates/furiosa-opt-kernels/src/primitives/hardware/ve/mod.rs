//! The vector engine: the values that stream through a pass, what a pass reads and where it ends.
//!
//! A pass fetches its packets in an order ([`Packets`]), a stage function maps them as a stream of
//! the engine ([`VectorTensor`](furiosa_opt_std::prelude::VectorTensor)) or two of them as a
//! [`VectorTensorPair`](furiosa_opt_std::prelude::VectorTensorPair), and the pass stores the values
//! it returns. A pass has one unit for each operator, so it calls a method once.

pub(in crate::primitives) use call::{Alone, Beside, Call, Twice};
pub use fetch::Packets;
pub(crate) use fetch::{Interleaved, Looked, Own, ReadAs, Routed};
pub(in crate::primitives) use fetch::{Order, Plain, read};
pub use layout::{Dense, Turned};
pub(crate) use layout::{Lays, Narrowed, Sink};
pub(in crate::primitives) use stages::{
    Both, Eights, Fours, Halves, Joined, Quarter, Quarters, Rounds, Split, Stages, Tags, Untagged,
    run, tagging,
};
pub(in crate::primitives) use stream::Four;
pub(crate) use stream::{Eight, Fetched, Lanes, Past8, Stream, cos_first};

mod call;
mod fetch;
mod layout;
mod stages;
mod stream;
pub mod tag;
