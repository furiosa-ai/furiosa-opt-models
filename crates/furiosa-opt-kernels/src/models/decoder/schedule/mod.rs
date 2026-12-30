//! Whole-model device schedules that several models share, a module a family.
//!
//! - [`dense`] and [`channel_fp8`] run every layer as one flat program, by how the weights are
//!   stored; [`serve`] runs the embedding, the final norm and the head around either.
//! - [`tokenwise`] is a decoder's own loop over its layers and row tiles, for any size and form.
//! - A model's `schedule.rs` names one of them for its sizes. None names a model's schedule.

#![deny(clippy::arbitrary_source_item_ordering)]

pub(crate) mod channel_fp8;
pub(crate) mod dense;
pub(crate) mod launch;
pub(crate) mod serve;
mod tokenwise;
