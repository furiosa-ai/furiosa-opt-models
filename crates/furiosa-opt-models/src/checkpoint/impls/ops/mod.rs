//! Stage-1 [`Load`](crate::checkpoint::Load), Stage-2 [`Transfer`](crate::checkpoint::Transfer),
//! and [`Footprint`](crate::checkpoint::Footprint) implementations for kernel ops.

mod conv_misc;
mod linear;
mod norm_attn;
