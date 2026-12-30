//! The vector engine: the values that stream through a pass, what a pass reads and where it ends.
//!
//! A pass fetches its packets in an order ([`Packets`]), a stage function maps them as a [`Value`],
//! or two of them as a [`Pair`], and the pass stores the values it returns.
//!
//! - A method moves its stream to the stage that computes it, and exists only on a stream that
//!   has not passed that stage. An order the engine cannot run in one pass does not compile.
//! - An operand is a constant, a register tensor or [`Stash`](furiosa_opt_std::prelude::Stash).
//! - Arithmetic in FP32 runs four lanes wide. A stream that starts eight wide takes
//!   [`narrow`](Value::narrow) before it and [`widen`](Value::widen) after it, or
//!   [`first`](Value::first) and [`pad`](Value::pad) where its last four lanes are padding.
//!   Bits, bounds and a last sum take all eight lanes.
//! - A pass has one unit for each operator, so it calls a method once. `add`, `sub` and the
//!   comparisons share one, and so do `and` and `select`.

pub(in crate::primitives) use call::{Alone, Beside, Call, Twice};
pub(crate) use commit::{Sink, Stored, Word};
pub use fetch::Packets;
pub(crate) use fetch::{Interleaved, Looked, Own, ReadAs, Routed};
pub(in crate::primitives) use fetch::{Order, Plain, read};
pub use layout::{Dense, Turned};
pub(crate) use layout::{Lays, Narrowed};
pub use pair::Pair;
pub(in crate::primitives) use reduce::{Four, Reduced};
pub use reduce::{Monoid, Span};
pub(in crate::primitives) use stages::{
    Both, Eights, Fours, Halves, Joined, Quarter, Quarters, Rounds, Split, Stages, Tags, Untagged,
    run, tagging,
};
pub use value::Value;
pub(crate) use value::{Eight, Fetched, Past8, Stream};

mod call;
mod commit;
mod entry;
mod fetch;
mod layout;
mod pair;
mod reduce;
mod stages;
mod value;
mod value_fp;
mod value_fxp;
