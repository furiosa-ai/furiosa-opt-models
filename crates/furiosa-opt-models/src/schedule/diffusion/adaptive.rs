//! Shared BF16 adaptive-normalization diffusion block containers for `@generated`
//! schedules across DiT (single-stream) and FLUX (dual-stream) families.

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::attention::geometry;
use crate::ops::linear::Affine;
use crate::ops::linear::kernel::Band;
use crate::ops::normalization::{Chunk, Cluster, FeatureSlices, Spread};
use crate::ops::pointwise::activation::NewGelu;
use crate::schedule::decoder::block::{
    BlockRows, BlockState, GqaAttend, LiveRows, Rows, SelfAttention, StageIn, StageOut,
};
use crate::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries, SpreadActivation,
};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

const SCALE: usize = geometry::scale(Head::SIZE);

pub type DitLargeBlock = AdaptiveBlock<EncoderHidden, EncoderIntermediate>;
pub type DitLayerState<'a> = AdaptiveState<'a, EncoderHidden, KvHeads, Head, EncoderKvWidth>;
pub type FluxDualBlock = FluxBlock<EncoderHidden, EncoderIntermediate>;
pub type FluxLayerState<'a> = FluxState<'a, EncoderHidden, KvHeads, Head, EncoderKvWidth>;

type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;
type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;

/// Adaptive-norm single-stream diffusion transformer block for zero-hand-edit `@generated` schedules.
#[derive(DeviceSend, Load)]
pub struct AdaptiveBlock<
    H: AxisName,
    I: AxisName,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    const SCORE_SCALE: usize = SCALE,
> {
    pub stage_in: StageIn,
    pub norm1: EncoderLayerNorm<H>,
    pub attend: ModulateMsa,
    pub self_attn: SelfAttention<H, Q, KW, EncoderGroups, SCORE_SCALE>,
    pub mlp: AdaptiveMlp<H, I, NewGelu>,
    pub stage_out: StageOut,
}

/// Adaptive-norm MLP carrying its pre-norm and adaptive modulation/gate leaf.
#[derive(DeviceSend, Load)]
pub struct AdaptiveMlp<H: AxisName, I: AxisName, Act> {
    pub norm: EncoderLayerNorm<H>,
    pub up_proj: Projection<H, I>,
    pub act: SpreadActivation<Act>,
    pub down_proj: Projection<I, H>,
    pub attend: AdaptiveMlpOp,
}

/// Dispatches MLP adaLN-Zero modulation (`&norm`) and gated residual add (`(&x, &down)`).
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct AdaptiveMlpOp;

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
    S = ImgStream,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    const SCORE_SCALE: usize = SCALE,
> {
    pub stage_in: Stream<StageIn, S>,
    pub norm1: EncoderLayerNorm<H>,
    pub mod_attn: Stream<ModulateMsa, S>,
    pub self_attn: StreamAttention<S, H, Q, KW, EncoderGroups, SCORE_SCALE>,
    pub gate_attn: Stream<GateAddMsa, S>,
    pub norm2: EncoderLayerNorm<H>,
    pub mod_mlp: Stream<ModulateMlp, S>,
    pub mlp: EncoderMlp<H, I, NewGelu>,
    pub gate_mlp: Stream<GateAddMlp, S>,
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
    pub img: DitBlock<H, I, ImgStream, Q, KW, SCORE_SCALE>,
    pub txt: DitBlock<H, I, TxtStream, Q, KW, SCORE_SCALE>,
}

/// Dual-stream HBM hidden rows paired with the launch's runtime live-row count.
pub struct FluxLiveRows<'a, H: AxisName = EncoderHidden> {
    pub img: LiveRows<'a, H>,
    pub txt: LiveRows<'a, H>,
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

/// Marker selecting the image stream of a [`FluxState`].
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct ImgStream;

/// Adaptive modulation (`x * scale_mlp + shift_mlp`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct ModulateMlp;

/// Adaptive modulation (`x * scale_msa + shift_msa`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct ModulateMsa;

/// Routes a leaf operation to stream `S` of a [`FluxState`].
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct Stream<T, S>(pub T, core::marker::PhantomData<fn() -> S>);

impl<T, S> Stream<T, S> {
    pub const fn new(inner: T) -> Self {
        Self(inner, core::marker::PhantomData)
    }
}

/// Self-attention projections paired with a stream-tagged paged GQA leaf.
#[derive(DeviceSend, Load)]
pub struct StreamAttention<
    S,
    H: AxisName,
    Q: AxisName = EncoderQueries,
    KW: AxisName = EncoderKvWidth,
    G: AxisName = EncoderGroups,
    const SCORE_SCALE: usize = SCALE,
> {
    pub q_proj: Projection<H, Q>,
    pub k_proj: Projection<H, KW>,
    pub v_proj: Projection<H, KW>,
    pub attend: Stream<GqaAttend<G, SCORE_SCALE>, S>,
    pub o_proj: Projection<Q, H>,
}

/// Selects either the image or text stream without runtime branching.
pub trait StreamTag {
    fn rows<'a, 'b, H: AxisName>(input: &'a FluxLiveRows<'b, H>) -> &'a LiveRows<'b, H>;
    fn state<'a, 'b, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>(
        state: &'a mut FluxState<'b, H, KH, HD, KW>,
    ) -> &'a mut AdaptiveState<'b, H, KH, HD, KW>;
}

/// Marker selecting the text stream of a [`FluxState`].
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct TxtStream;

impl StreamTag for ImgStream {
    fn rows<'a, 'b, H: AxisName>(input: &'a FluxLiveRows<'b, H>) -> &'a LiveRows<'b, H> {
        &input.img
    }

    fn state<'a, 'b, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>(
        state: &'a mut FluxState<'b, H, KH, HD, KW>,
    ) -> &'a mut AdaptiveState<'b, H, KH, HD, KW> {
        &mut state.img
    }
}

impl StreamTag for TxtStream {
    fn rows<'a, 'b, H: AxisName>(input: &'a FluxLiveRows<'b, H>) -> &'a LiveRows<'b, H> {
        &input.txt
    }

    fn state<'a, 'b, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>(
        state: &'a mut FluxState<'b, H, KH, HD, KW>,
    ) -> &'a mut AdaptiveState<'b, H, KH, HD, KW> {
        &mut state.txt
    }
}

impl DitLargeBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut DitLayerState<'_>,
        x: &BlockRows<EncoderHidden>,
        live: &Value,
    ) -> BlockRows<EncoderHidden> {
        crate::schedule::generated::dit_block::dit_block_step(
            device,
            self,
            state,
            &LiveRows { rows: x, live },
        )
    }
}

impl FluxDualBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut FluxLayerState<'_>,
        img_x: &BlockRows<EncoderHidden>,
        txt_x: &BlockRows<EncoderHidden>,
        live: &Value,
    ) -> (BlockRows<EncoderHidden>, BlockRows<EncoderHidden>) {
        let input = FluxLiveRows {
            img: LiveRows { rows: img_x, live },
            txt: LiveRows { rows: txt_x, live },
        };
        crate::schedule::generated::flux_block::flux_block_step(device, self, state, &input)
    }
}

impl<'x, 's, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<&'x SpreadRows<H>, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>> for AdaptiveMlpOp
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        x: &'x SpreadRows<H>,
    ) -> Self::Output {
        ModulateMlp.forward(device, env, state, x)
    }
}

impl<'s, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<SpreadRows<H>, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>> for AdaptiveMlpOp
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        x: SpreadRows<H>,
    ) -> Self::Output {
        ModulateMlp.forward(device, env, state, &x)
    }
}

impl<'x, 'd, 's, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<(&'x SpreadRows<H>, &'d SpreadRows<H>), E, &'s mut AdaptiveState<'a, H, KH, HD, KW>>
    for AdaptiveMlpOp
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        pair: (&'x SpreadRows<H>, &'d SpreadRows<H>),
    ) -> Self::Output {
        GateAddMlp.forward(device, env, state, pair)
    }
}

impl<'q, 'k, 'v, 's, 'a, E, H, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<
        (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
        E,
        &'s mut AdaptiveState<'a, H, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
    H: AxisName,
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: Module<
            (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
            E,
            &'s mut BlockState<'a, KH, HD, KW>,
            Output = SpreadRows<Q>,
        >,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        qkv: (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(self, device, env, &mut state.attn, qkv)
    }
}

impl<'s, 'a, E, H, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<
        (SpreadRows<Q>, SpreadRows<KW>, SpreadRows<KW>),
        E,
        &'s mut AdaptiveState<'a, H, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
    H: AxisName,
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: for<'q, 'k, 'v> Module<
            (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
            E,
            &'s mut BlockState<'a, KH, HD, KW>,
            Output = SpreadRows<Q>,
        >,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        (q, k, v): (SpreadRows<Q>, SpreadRows<KW>, SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(self, device, env, &mut state.attn, (&q, &k, &v))
    }
}

impl<'x, 'd, 's, 'a, E, H, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<(&'x SpreadRows<H>, &'d SpreadRows<H>), E, &'s mut AdaptiveState<'a, H, KH, HD, KW>>
    for GqaAttend<G, SCORE_SCALE>
where
    H: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        pair: (&'x SpreadRows<H>, &'d SpreadRows<H>),
    ) -> Self::Output {
        let out = GateAddMsa.forward(device, env, state, pair);
        let prev = state.gate_msa;
        state.gate_msa = state.gate_mlp;
        state.gate_mlp = prev;
        out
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
        affine_spread(device, delta, state.gate_mlp, Ok(x.value()))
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
        affine_spread(device, delta, state.gate_msa, Ok(x.value()))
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
        affine_spread(device, x, state.scale_mlp, Err(state.shift_mlp))
    }
}

impl<'s, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<SpreadRows<H>, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>> for ModulateMlp
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        x: SpreadRows<H>,
    ) -> Self::Output {
        Module::forward(self, device, env, state, &x)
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
        affine_spread(device, x, state.scale_msa, Err(state.shift_msa))
    }
}

impl<'s, 'a, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName>
    Module<SpreadRows<H>, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>> for ModulateMsa
{
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut AdaptiveState<'a, H, KH, HD, KW>,
        x: SpreadRows<H>,
    ) -> Self::Output {
        Module::forward(self, device, env, state, &x)
    }
}

impl<'x, 'a, H: AxisName, S: StreamTag> Op<&'x FluxLiveRows<'a, H>> for Stream<StageIn, S> {
    type Output = SpreadRows<H>;

    fn forward(&self, device: &mut Device, input: &'x FluxLiveRows<'a, H>) -> Self::Output {
        Op::forward(&self.0, device, S::rows(input))
    }
}

impl<'s, 'a, T, I, E, H: AxisName, KH: AxisName, HD: AxisName, KW: AxisName, S: StreamTag>
    Module<I, E, &'s mut FluxState<'a, H, KH, HD, KW>> for Stream<T, S>
where
    T: Module<I, E, &'s mut AdaptiveState<'a, H, KH, HD, KW>>,
{
    type Output = T::Output;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut FluxState<'a, H, KH, HD, KW>,
        input: I,
    ) -> Self::Output {
        self.0.forward(device, env, S::state(state), input)
    }
}

fn affine_spread<H: AxisName>(
    device: &mut Device,
    x: &SpreadRows<H>,
    scale: &BlockRows<H>,
    addend: Result<&Spread<H, Rows>, &BlockRows<H>>,
) -> SpreadRows<H> {
    const {
        assert!(Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64));
    }
    let mut out = Spread::<H, Rows>::new();
    let bands = x.count::<Band<Rows>>();
    for band in 0..bands {
        let mut x_dm: DmTensor<
            bf16,
            Chip,
            Cluster,
            FeatureSlices<H>,
            m![Rows % 64, H % ({ Symbol<Chunk<H>> })],
        > = DmTensor::new();
        x.value()
            .view()
            .tile::<
                m![Rows / 64],
                1,
                m![Rows / 64 = 1 # (Rows / 64), Rows % 64, H % ({ Symbol<Chunk<H>> })],
            >(band)
            .to_dm_view(&mut device.tdma, x_dm.view_mut());
        let mut s_dm: DmTensor<
            bf16,
            Chip,
            Cluster,
            FeatureSlices<H>,
            m![Rows % 64, H % ({ Symbol<Chunk<H>> })],
        > = DmTensor::new();
        scale
            .view()
            .tile::<m![Rows / 64], 1, m![Rows / 64 = 1 # (Rows / 64), Rows % 64, H]>(band)
            .to_dm_view(&mut device.tdma, s_dm.view_mut());
        let s_vrf: VrfTensor<
            f32,
            Chip,
            Cluster,
            FeatureSlices<H>,
            m![Rows % 64, H % ({ Symbol<Chunk<H>> })],
        > = device
            .sub
            .begin(s_dm.view())
            .fetch::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .to_vrf();
        let prod: DmTensor<
            f32,
            Chip,
            Cluster,
            FeatureSlices<H>,
            m![Rows % 64, H % ({ Symbol<Chunk<H>> })],
        > = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 4], m![H % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &s_vrf)
            .vector_widen_concat::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .vector_final()
            .commit_trim::<m![H % 8]>()
            .commit();
        let add_vrf: VrfTensor<
            f32,
            Chip,
            Cluster,
            FeatureSlices<H>,
            m![Rows % 64, H % ({ Symbol<Chunk<H>> })],
        > = match addend {
            Ok(dm) => {
                let a_b = dm.view().tile::<
                    m![Rows / 64],
                    1,
                    m![Rows / 64 = 1 # (Rows / 64), Rows % 64, H % ({ Symbol<Chunk<H>> })],
                >(band);
                device
                    .sub
                    .begin(a_b)
                    .fetch::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
                    .to_vrf()
            }
            Err(hbm) => {
                let mut a_dm: DmTensor<
                    bf16,
                    Chip,
                    Cluster,
                    FeatureSlices<H>,
                    m![Rows % 64, H % ({ Symbol<Chunk<H>> })],
                > = DmTensor::new();
                hbm.view()
                    .tile::<m![Rows / 64], 1, m![Rows / 64 = 1 # (Rows / 64), Rows % 64, H]>(band)
                    .to_dm_view(&mut device.tdma, a_dm.view_mut());
                device
                    .sub
                    .begin(a_dm.view())
                    .fetch::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
                    .to_vrf()
            }
        };
        let dst = out.view_mut().tile::<
            m![Rows / 64],
            1,
            m![Rows / 64 = 1 #{!} (Rows / 64), Rows % 64, H % ({ Symbol<Chunk<H>> })],
        >(band);
        device
            .main
            .begin(prod.view())
            .fetch::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .collect::<m![Rows % 64, H % ({ Symbol<Chunk<H>> }) / 8], m![H % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &add_vrf)
            .vector_final()
            .cast::<bf16, m![H % 8 # 16]>()
            .commit_trim::<m![H % 8]>()
            .commit_view(dst);
    }
    x.with(out)
}
