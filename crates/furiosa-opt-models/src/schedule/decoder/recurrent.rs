//! Shared `M = 64` recurrent (Mamba / Mamba2) and hybrid (Bamba) decoder block containers for
//! `@generated` schedules over real DM-resident leaves.

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::ops::attention::geometry;
use crate::ops::linear::Affine;
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::add::Add;
use crate::ops::swiglu;
use crate::schedule::decoder::block::{
    BlockRows, GateUpAct, Hidden, LiveRows, StageIn, StageOut, SwiGluMlp,
};
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

pub type BambaScheduledBlock =
    BambaBlock<Hidden, swiglu::Intermediate<8192>, swiglu::Intermediate<14336>, EPSILON>;
pub type MambaHidden = geometry::Hidden<2048>;
pub type MambaScheduledBlock = MambaBlock<MambaHidden, swiglu::Intermediate<4096>, EPSILON>;

type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;

/// Hybrid Bamba layer pairing a gated mixer sub-block with a SwiGLU feed-forward sub-block.
#[derive(DeviceSend, Load)]
pub struct BambaBlock<H: AxisName, SsmI: AxisName, MlpI: AxisName, const EPSILON: usize> {
    pub stage_in: StageIn,
    pub input_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub mixer_in: Projection<H, swiglu::GateUp<SsmI>>,
    pub mixer_act: GateUpAct,
    pub mixer_out: Projection<SsmI, H>,
    pub mixer_add: Add,
    pub post_mixer_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub mlp: SwiGluMlp<MlpI, H>,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

/// Recurrent Mamba / Mamba2 pre-norm gated mixer block over DM feature slices.
#[derive(DeviceSend, Load)]
pub struct MambaBlock<H: AxisName, I: AxisName, const EPSILON: usize> {
    pub stage_in: StageIn,
    pub norm: RmsNorm<H, EPSILON, Chip>,
    pub in_proj: Projection<H, swiglu::GateUp<I>>,
    pub act: GateUpAct,
    pub out_proj: Projection<I, H>,
    pub add: Add,
    pub stage_out: StageOut,
}

impl BambaScheduledBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        x: &BlockRows<Hidden>,
        live: &Value,
    ) -> BlockRows<Hidden> {
        crate::schedule::generated::bamba_block::bamba_block_step(
            device,
            self,
            &mut (),
            &LiveRows { rows: x, live },
        )
    }
}

impl MambaScheduledBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        x: &BlockRows<MambaHidden>,
        live: &Value,
    ) -> BlockRows<MambaHidden> {
        crate::schedule::generated::mamba_block::mamba_block_step(
            device,
            self,
            &mut (),
            &LiveRows { rows: x, live },
        )
    }
}
