//! Quantized parameters: the forms a checkpoint stores, and those a load makes of BF16 ones.
//!
//! - [`fp8`] reads E4M3 codes with channel or block scales, and [`nvfp4`] E2M1 codes with tensor
//!   scales.
//! - [`online`] quantizes the BF16 projections of a checkpoint to FP8, as the serving frameworks do.
//! - Each reads headers alone and returns a [`Reader`](crate::checkpoint::Reader), which converts the
//!   values and refuses those that are not finite or positive when a transfer runs it.

pub(super) mod fp8;
pub(crate) mod mxfp;
pub(super) mod nvfp4;
pub(crate) mod online;
