//! Minimal Qwen3-8B BF16 single-layer catalog executed through a `@generated` schedule.

use furiosa_opt_std::prelude::*;

use super::{EPSILON, Geometry, Head, KvHeads, Size};
use crate::load::Load;
use crate::models::decoder::attention::Windows;
use crate::ops::attention::geometry;
use crate::ops::attention::gqa::{self, Cache};
use crate::ops::linear::Affine;
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::add::Add;
use crate::ops::swiglu;
use crate::schedule::decoder::block::{GateUpAct, GqaAttend, StageIn, StageOut};
use crate::tensor::axis;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

pub type Rows = axis::Rows<64>;
pub type ContextWindows = Windows<2>;
pub type Hidden = <Size<"8B"> as Geometry>::Hidden;
pub type Queries = <Size<"8B"> as Geometry>::Queries;
pub type Groups = <Size<"8B"> as Geometry>::Groups;
pub type Intermediate = <Size<"8B"> as Geometry>::Intermediate;
pub type KvWidth = geometry::ProjectionWidth<1024>;
pub type GateUp = swiglu::GateUp<Intermediate>;

pub type BlockRows = HbmTensor<bf16, Chip, m![Rows, Hidden]>;
pub type KvRows = HbmTensor<bf16, Chip, m![Rows, KvWidth]>;
pub type AttentionBias = HbmTensor<f32, Chip, m![Rows, ContextWindows, Cache]>;

type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;

/// Self-attention projections and paged GQA leaf using checkpoint field names.
#[derive(DeviceSend, Load)]
pub struct SelfAttention {
    pub q_proj: Projection<Hidden, Queries>,
    pub k_proj: Projection<Hidden, KvWidth>,
    pub v_proj: Projection<Hidden, KvWidth>,
    pub attend: GqaAttend,
    pub o_proj: Projection<Queries, Hidden>,
}

/// SwiGLU feed-forward projections and activation using checkpoint field names.
#[derive(DeviceSend, Load)]
pub struct SwiGluMlp {
    pub gate_up: Projection<Hidden, GateUp>,
    pub act: GateUpAct,
    pub down_proj: Projection<Intermediate, Hidden>,
}

/// Runtime KV cache and K/V output buffers for one `M = 64, ctx = 1024` block call.
pub struct BlockState<'a> {
    pub paged: gqa::Paged<'a, Rows, KvHeads, Head, ContextWindows>,
    pub bias: &'a AttentionBias,
    pub rest: &'a Value,
    pub k_out: &'a mut KvRows,
    pub v_out: &'a mut KvRows,
}

/// Minimal Qwen3-8B BF16 decoder layer executed by the `@generated` schedule.
#[derive(DeviceSend, Load)]
pub struct Block {
    pub stage_in: StageIn,
    pub input_layernorm: RmsNorm<Hidden, EPSILON, Chip>,
    pub self_attn: SelfAttention,
    pub attn_add: Add,
    pub post_attention_layernorm: RmsNorm<Hidden, EPSILON, Chip>,
    pub mlp: SwiGluMlp,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

impl Block {
    /// Runs this decoder layer through the `furiosa-opt-core` `@generated` schedule.
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut BlockState<'_>,
        x: &BlockRows,
    ) -> BlockRows {
        crate::schedule::generated::qwen3_block::qwen3_block_step(device, self, state, x)
    }
}
