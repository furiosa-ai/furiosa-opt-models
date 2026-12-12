//! Shared `M = 64` BF16 encoder block containers and boundary adapters for `@generated` schedules
//! across post-norm (BERT / BGE-M3) and pre-norm (Vision / CLIP / Whisper / T5 encoder) families.

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::load::Load;
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::attention::geometry;
use crate::ops::index::scatter::Store;
use crate::ops::linear::Affine;
use crate::ops::normalization::{LayerNorm, Spread};
use crate::ops::pointwise::activation::{Gelu, QuickGelu};
use crate::ops::pointwise::add::Add;
use crate::schedule::decoder::block::{
    BlockRows, BlockState, LiveRows, Rows, SelfAttention, StageIn, StageOut,
};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

const SCALE: usize = geometry::scale(Head::SIZE);

pub type EncoderGroups = geometry::QueryGroups<1>;
pub type EncoderHidden = geometry::Hidden<1024>;
pub type EncoderIntermediate = crate::ops::swiglu::Intermediate<4096>;
pub type EncoderKvWidth = geometry::ProjectionWidth<1024>;
pub type EncoderLayerNorm<H = EncoderHidden> =
    LayerNorm<HbmTensor<bf16, Chip, m![H]>, HbmTensor<f32, Chip, m![1]>>;
pub type EncoderQueries = geometry::QueryWidth<1024>;
pub type EncoderState<'a> = BlockState<'a, KvHeads, Head, EncoderKvWidth>;

type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;
type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;

/// BERT / BGE-M3 post-norm BF16 encoder layer (`H = 1024, I = 4096, M = 64`).
pub type BertLargeBlock = PostNormEncoderBlock<
    EncoderHidden,
    EncoderIntermediate,
    Gelu,
    EncoderLayerNorm,
    EncoderQueries,
    EncoderKvWidth,
>;

/// Vision / CLIP pre-norm BF16 encoder layer (`H = 1024, I = 4096, M = 64`).
pub type VisionLargeBlock = PreNormEncoderBlock<
    EncoderHidden,
    EncoderIntermediate,
    QuickGelu,
    EncoderLayerNorm,
    EncoderQueries,
    EncoderKvWidth,
>;

/// Feed-forward MLP (`up_proj -> act -> down_proj`) over DM feature slices.
#[derive(DeviceSend, Load)]
pub struct EncoderMlp<H: AxisName, I: AxisName, Act> {
    pub up_proj: Projection<H, I>,
    pub act: SpreadActivation<Act>,
    pub down_proj: Projection<I, H>,
}

/// Post-norm bidirectional encoder layer (`attn -> add -> norm -> mlp -> add -> norm`).
#[derive(DeviceSend, Load)]
pub struct PostNormEncoderBlock<
    H: AxisName,
    I: AxisName,
    Act,
    Norm,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    const SCORE_SCALE: usize = SCALE,
> {
    pub stage_in: StageIn,
    pub self_attn: SelfAttention<H, Q, KW, EncoderGroups, SCORE_SCALE>,
    pub attn_add: Add,
    pub attn_norm: Norm,
    pub mlp: EncoderMlp<H, I, Act>,
    pub mlp_add: Add,
    pub mlp_norm: Norm,
    pub stage_out: StageOut,
}

/// Pre-norm encoder layer (`norm -> attn -> add -> norm -> mlp -> add`).
#[derive(DeviceSend, Load)]
pub struct PreNormEncoderBlock<
    H: AxisName,
    I: AxisName,
    Act,
    Norm,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    const SCORE_SCALE: usize = SCALE,
> {
    pub stage_in: StageIn,
    pub norm1: Norm,
    pub self_attn: SelfAttention<H, Q, KW, EncoderGroups, SCORE_SCALE>,
    pub attn_add: Add,
    pub norm2: Norm,
    pub mlp: EncoderMlp<H, I, Act>,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

/// Runs a pointwise HBM activation leaf over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct SpreadActivation<Act>(pub Act);

impl BertLargeBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut EncoderState<'_>,
        x: &BlockRows<EncoderHidden>,
        live: &Value,
    ) -> BlockRows<EncoderHidden> {
        crate::schedule::generated::bert_block::bert_block_step(
            device,
            self,
            state,
            &LiveRows { rows: x, live },
        )
    }
}

impl VisionLargeBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut EncoderState<'_>,
        x: &BlockRows<EncoderHidden>,
        live: &Value,
    ) -> BlockRows<EncoderHidden> {
        crate::schedule::generated::encoder_block::encoder_block_step(
            device,
            self,
            state,
            &LiveRows { rows: x, live },
        )
    }
}

impl<'x, I: AxisName, Act> Op<&'x SpreadRows<I>> for SpreadActivation<Act>
where
    Act: for<'a> Op<
            &'a HbmTensor<bf16, Chip, m![Rows, I]>,
            Output = HbmTensor<bf16, Chip, m![Rows, I]>,
        >,
{
    type Output = SpreadRows<I>;

    fn forward(&self, device: &mut Device, input: &'x SpreadRows<I>) -> Self::Output {
        let hbm: HbmTensor<bf16, Chip, m![Rows, I]> = Op::forward(&Store, &mut *device, input);
        let out = Op::forward(&self.0, &mut *device, &hbm);
        input.with(out.to_dm(&mut device.tdma))
    }
}

impl<I: AxisName, Act> Op<SpreadRows<I>> for SpreadActivation<Act>
where
    Act: for<'a> Op<
            &'a HbmTensor<bf16, Chip, m![Rows, I]>,
            Output = HbmTensor<bf16, Chip, m![Rows, I]>,
        >,
{
    type Output = SpreadRows<I>;

    fn forward(&self, device: &mut Device, input: SpreadRows<I>) -> Self::Output {
        Op::forward(self, device, &input)
    }
}
