//! Minimal Qwen3-8B BF16 single-layer catalog executed through a `@generated` schedule.

use furiosa_opt_std::prelude::*;

use super::{EPSILON, Geometry, Size};
use crate::ops::swiglu;
pub use crate::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, DecoderBlock, Groups, Hidden, KvRows,
    KvWidth, Queries, Rows, SelfAttention,
};

pub type Intermediate = <Size<"8B"> as Geometry>::Intermediate;
pub type GateUp = swiglu::GateUp<Intermediate>;
pub type SwiGluMlp = crate::schedule::decoder::block::SwiGluMlp<Intermediate>;
pub type Block = DecoderBlock<Intermediate, EPSILON>;

impl Block {
    /// Runs this decoder layer through the `furiosa-opt-core` `@generated` schedule.
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut BlockState<'_>,
        x: &BlockRows,
        live: &crate::tensor::scalar::Value,
    ) -> BlockRows {
        crate::schedule::generated::qwen3_block::qwen3_block_step(
            device,
            self,
            state,
            &crate::schedule::decoder::block::LiveRows { rows: x, live },
        )
    }
}
