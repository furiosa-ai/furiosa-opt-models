//! Shared `M = 64` BF16 adaptive-normalization diffusion block containers for `@generated`
//! schedules across DiT (single-stream) and FLUX (dual-stream) families.

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::attention::geometry;
use crate::ops::normalization::Spread;
use crate::ops::pointwise::activation::NewGelu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::schedule::decoder::block::{
    BlockRows, BlockState, Rows, SelfAttention, StageIn, StageOut,
};
use crate::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries,
};
use crate::tensor::live::Live;
use crate::{Module, Op};

const SCALE: usize = geometry::scale(Head::SIZE);

pub type DitLargeBlock = DitBlock<EncoderHidden, EncoderIntermediate>;
pub type DitLayerState<'a> = AdaptiveState<'a, EncoderHidden, KvHeads, Head, EncoderKvWidth>;
pub type FluxDualBlock = FluxBlock<EncoderHidden, EncoderIntermediate>;
pub type FluxLayerState<'a> = FluxState<'a, EncoderHidden, KvHeads, Head, EncoderKvWidth>;

type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;

/// Runtime attention state plus DM-resident adaLN-Zero shift, scale, and gate factors.
pub struct AdaptiveState<'a, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName> {
    pub attn: BlockState<'a, KH, HD, KW>,
    pub scale_msa: &'a BlockRows<H>,
    pub shift_msa: &'a BlockRows<H>,
    pub gate_msa: &'a BlockRows<H>,
    pub scale_mlp: &'a BlockRows<H>,
    pub shift_mlp: &'a BlockRows<H>,
    pub gate_mlp: &'a BlockRows<H>,
}

/// DiT adaptive-norm single-stream diffusion transformer block.
#[derive(DeviceSend, Load)]
pub struct DitBlock<
    H: AxisName,
    I: AxisName,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    const SCORE_SCALE: usize = SCALE,
> {
    pub stage_in: StageIn,
    pub norm1: EncoderLayerNorm<H>,
    pub mod_attn: ModulateMsa,
    pub self_attn: SelfAttention<H, Q, KW, EncoderGroups, SCORE_SCALE>,
    pub gate_attn: GateAddMsa,
    pub norm2: EncoderLayerNorm<H>,
    pub mod_mlp: ModulateMlp,
    pub mlp: EncoderMlp<H, I, NewGelu>,
    pub gate_mlp: GateAddMlp,
    pub stage_out: StageOut,
}

/// FLUX dual-stream (image + text) adaptive-norm diffusion transformer block.
#[derive(DeviceSend, Load)]
pub struct FluxBlock<
    H: AxisName,
    I: AxisName,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    const SCORE_SCALE: usize = SCALE,
> {
    pub img: DitBlock<H, I, Q, KW, SCORE_SCALE>,
    pub txt: DitBlock<H, I, Q, KW, SCORE_SCALE>,
}

/// Dual-stream attention and adaLN-Zero modulation state for one FLUX layer call.
pub struct FluxState<'a, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName> {
    pub img: AdaptiveState<'a, H, KH, HD, KW>,
    pub txt: AdaptiveState<'a, H, KH, HD, KW>,
}

/// Gated residual addition (`x + gate_mlp * delta`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct GateAddMlp;

/// Gated residual addition (`x + gate_msa * delta`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct GateAddMsa;

/// Adaptive modulation (`x * scale_mlp + shift_mlp`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct ModulateMlp;

/// Adaptive modulation (`x * scale_msa + shift_msa`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct ModulateMsa;

impl DitLargeBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut DitLayerState<'_>,
        x: &BlockRows<EncoderHidden>,
    ) -> BlockRows<EncoderHidden> {
        crate::schedule::generated::dit_block::dit_block_step(device, self, state, x)
    }
}

impl FluxDualBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut FluxLayerState<'_>,
        img_x: &BlockRows<EncoderHidden>,
        txt_x: &BlockRows<EncoderHidden>,
    ) -> (BlockRows<EncoderHidden>, BlockRows<EncoderHidden>) {
        crate::schedule::generated::flux_block::flux_block_step(device, self, state, img_x, txt_x)
    }
}

impl<'x, 'd, 's, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<(&'x SpreadRows<H>, &'d SpreadRows<H>), E, &'s mut AdaptiveState<'a, H, KH, HD, KW>>
    for GateAddMlp
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        (x, delta): (&'x SpreadRows<H>, &'d SpreadRows<H>),
    ) -> Self::Output {
        let gate = x.with(state.gate_mlp.to_dm(&mut device.tdma));
        let scaled = Op::forward(&Multiply, &mut *device, (delta, &gate));
        Op::forward(&Add, device, (x, &scaled))
    }
}

impl<'x, 'd, 's, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<(&'x SpreadRows<H>, &'d SpreadRows<H>), E, &'s mut AdaptiveState<'a, H, KH, HD, KW>>
    for GateAddMsa
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        (x, delta): (&'x SpreadRows<H>, &'d SpreadRows<H>),
    ) -> Self::Output {
        let gate = x.with(state.gate_msa.to_dm(&mut device.tdma));
        let scaled = Op::forward(&Multiply, &mut *device, (delta, &gate));
        Op::forward(&Add, device, (x, &scaled))
    }
}

impl<'x, 's, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<&'x SpreadRows<H>, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>> for ModulateMlp
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        x: &'x SpreadRows<H>,
    ) -> Self::Output {
        let scale = x.with(state.scale_mlp.to_dm(&mut device.tdma));
        let shift = x.with(state.shift_mlp.to_dm(&mut device.tdma));
        let scaled = Op::forward(&Multiply, &mut *device, (x, &scale));
        Op::forward(&Add, device, (&scaled, &shift))
    }
}

impl<'x, 's, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<&'x SpreadRows<H>, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>> for ModulateMsa
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        x: &'x SpreadRows<H>,
    ) -> Self::Output {
        let scale = x.with(state.scale_msa.to_dm(&mut device.tdma));
        let shift = x.with(state.shift_msa.to_dm(&mut device.tdma));
        let scaled = Op::forward(&Multiply, &mut *device, (x, &scale));
        Op::forward(&Add, device, (&scaled, &shift))
    }
}
