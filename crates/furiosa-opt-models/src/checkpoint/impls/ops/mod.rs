//! Stage-1 [`Load`](crate::checkpoint::Load) and Stage-2 [`Transfer`](crate::checkpoint::Transfer)
//! implementations for kernel ops.

mod conv_misc;
mod linear;
mod norm_attn;

pub(super) use norm_attn::embedding_table;
