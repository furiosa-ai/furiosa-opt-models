//! Shared `M = 64` sparse MoE decoder block container composing real [`SoftmaxTopKRouter`] and
//! [`StackedSwiGlu`] leaves for `@generated` schedules across Mixtral, OLMoE, Qwen3-MoE, and
//! DeepSeek-V2.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::load::Load;
use crate::ops::linear::Linear;
use crate::ops::linear::grouped_moe::StackedSwiGlu;
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::add::Add;
use crate::ops::routing::{SoftmaxTopKRouter, UNIT_SCALE};
use crate::ops::swiglu;
use crate::schedule::decoder::block::{
    BlockRows, BlockState, Groups, Hidden, KvWidth, LiveRows, Queries, Rows, SelfAttention,
    StageIn, StageOut,
};
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

pub type MixtralBlock =
    MoeDecoderBlock<Hidden, swiglu::Intermediate<512>, MoeExperts, MoeTopK, MoeWave, EPSILON>;

axes![
    MoeExperts = 64,
    MoeTopK = 8,
    MoeWave = 8,
    RouterPad = 256,
    PadChunks = 4
];

/// Router gate projection mapping HBM `[Rows, H]` activations to `[Rows, E]` logits via padded `Linear`.
#[derive(DeviceSend, Load)]
pub struct GateProj<H: AxisName, E: AxisName>(pub Linear<H, RouterPad, Chip>, pub PhantomData<E>);

impl<H: AxisName, E: AxisName> GateProj<H, E> {
    pub const fn new(linear: Linear<H, RouterPad, Chip>) -> Self {
        Self(linear, PhantomData)
    }
}

/// Pre-norm sparse MoE decoder layer composing paged GQA, [`SoftmaxTopKRouter`], and
/// [`StackedSwiGlu`].
#[derive(DeviceSend, Load)]
pub struct MoeDecoderBlock<
    H: AxisName,
    I: AxisName,
    E: AxisName,
    K: AxisName,
    Wave: AxisName,
    const EPSILON: usize,
    Q: AxisName = Queries,
    KW: AxisName = KvWidth,
    G: AxisName = Groups,
> {
    pub stage_in: StageIn,
    pub input_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub self_attn: SelfAttention<H, Q, KW, G>,
    pub attn_add: Add,
    pub post_attention_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub moe_stage_out: StageOut,
    pub router: SoftmaxTopKRouter<E, K, H, Chip, true, UNIT_SCALE, GateProj<H, E>>,
    pub moe: StackedSwiGlu<Rows, H, I, E, K, Wave, Chip>,
    pub moe_stage_in: StageIn,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

impl<H: AxisName> Op<&HbmTensor<bf16, Chip, m![Rows, H]>> for GateProj<H, MoeExperts> {
    type Output = HbmTensor<bf16, Chip, m![Rows, MoeExperts]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![Rows, H]>,
    ) -> Self::Output {
        let full = Op::forward(&self.0, device, input);
        let mut out = HbmTensor::<bf16, Chip, m![Rows, MoeExperts]>::new();
        // SAFETY: `RouterPad (256) == PadChunks (4) * MoeExperts (64)`.
        unsafe {
            full.view()
                .reshape::<Chip, m![Rows, PadChunks, MoeExperts]>()
        }
        .tile::<m![PadChunks], 1, m![Rows, PadChunks = 1 # 4, MoeExperts]>(0)
        .to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl MixtralBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut BlockState<'_>,
        x: &BlockRows<Hidden>,
        live: &Value,
    ) -> BlockRows<Hidden> {
        crate::schedule::generated::moe_decoder_block::moe_decoder_block_step(
            device,
            self,
            state,
            &LiveRows { rows: x, live },
        )
    }
}
