//! Shared `M = 64` BF16 encoder-decoder cross-attention block containers for `@generated`
//! schedules across T5 / mT5 and Whisper decoder families.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::attention::Attention;
use crate::ops::attention::geometry;
use crate::ops::attention::gqa;
use crate::ops::index::scatter::Store;
use crate::ops::linear::Affine;
use crate::ops::normalization::{RmsNorm, Spread};
use crate::ops::pointwise::activation::{Gelu, Relu};
use crate::ops::pointwise::add::Add;
use crate::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, GqaAttend, LiveRows, Rows, SelfAttention,
    StageIn, StageOut,
};
use crate::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries,
};
use crate::specialize::attention::Strategy;
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{F32, Value};
use crate::{Module, Op};

const SCALE: usize = geometry::scale(Head::SIZE);
const T5_EPSILON: usize = 1e-6_f32.to_bits() as usize;

pub type CrossDecoderLayerState<'a> = CrossDecoderState<'a, KvHeads, Head, EncoderKvWidth>;
pub type T5LargeBlock = CrossDecoderBlock<
    EncoderHidden,
    EncoderIntermediate,
    Relu,
    RmsNorm<EncoderHidden, T5_EPSILON, Chip>,
    EncoderQueries,
    EncoderKvWidth,
>;
pub type WhisperMediumBlock = CrossDecoderBlock<
    EncoderHidden,
    EncoderIntermediate,
    Gelu,
    EncoderLayerNorm,
    EncoderQueries,
    EncoderKvWidth,
>;

type HeadRows<KH, G, HD> = HbmTensor<bf16, Chip, m![Rows, KH, G, HD]>;
type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;
type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;

/// Paged cross-attention leaf reading immutable encoder KV memory from [`BlockState`].
#[derive(DeviceSend, Load)]
pub struct CrossAttend<G = EncoderGroups, const SCORE_SCALE: usize = SCALE>(PhantomData<G>);

/// Cross-attention query projection, paged encoder-memory attend, and output projection.
#[derive(DeviceSend, Load)]
pub struct CrossAttention<
    H: AxisName,
    Q: AxisName = EncoderQueries,
    G: AxisName = EncoderGroups,
    const SCORE_SCALE: usize = SCALE,
> {
    pub q_proj: Projection<H, Q>,
    pub attend: CrossAttend<G, SCORE_SCALE>,
    pub o_proj: Projection<Q, H>,
}

/// Pre-norm encoder-decoder layer (`self_attn -> cross_attn -> mlp`).
#[derive(DeviceSend, Load)]
pub struct CrossDecoderBlock<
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
    pub self_add: Add,
    pub norm2: Norm,
    pub cross_attn: CrossAttention<H, Q, EncoderGroups, SCORE_SCALE>,
    pub cross_add: Add,
    pub norm3: Norm,
    pub mlp: EncoderMlp<H, I, Act>,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

/// Self-attention and encoder-memory cross-attention runtime state for one decoder layer call.
pub struct CrossDecoderState<'a, KH: AxisName, HD: AxisName, KW: AxisName> {
    pub self_state: BlockState<'a, KH, HD, KW>,
    pub cross_state: BlockState<'a, KH, HD, KW>,
}

impl<G, const SCORE_SCALE: usize> Clone for CrossAttend<G, SCORE_SCALE> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<G, const SCORE_SCALE: usize> Copy for CrossAttend<G, SCORE_SCALE> {}

impl<G, const SCORE_SCALE: usize> Default for CrossAttend<G, SCORE_SCALE> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<'q, 's, 'a, E, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<&'q SpreadRows<Q>, E, &'s mut BlockState<'a, KH, HD, KW>> for CrossAttend<G, SCORE_SCALE>
where
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Attention<PhantomData<(KH, G, HD)>, F32<SCORE_SCALE>, { Strategy::Windows }>: for<'h> Op<
            (
                &'h gqa::Heads<Rows, KH, G, HD>,
                &'h gqa::Paged<'a, Rows, KH, HD, ContextWindows>,
                &'h AttentionBias,
                &'h Value,
                Live<(), Rows>,
            ),
            Output = gqa::Attended<Rows, KH, G, HD>,
        >,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut BlockState<'a, KH, HD, KW>,
        q: &'q SpreadRows<Q>,
    ) -> Self::Output {
        const {
            assert!(Q::SIZE == KH::SIZE * G::SIZE * HD::SIZE);
        }
        let q_hbm: HbmTensor<bf16, Chip, m![Rows, Q]> = Op::forward(&Store, &mut *device, q);
        // SAFETY: compile-time assert above proves `Q == KH * G * HD`.
        let q_heads: gqa::Heads<Rows, KH, G, HD> =
            unsafe { q_hbm.view().reshape::<Chip, m![Rows, KH, G, HD]>() }.to_dm(&mut device.tdma);
        let attended = Op::forward(
            &Attention::<PhantomData<(KH, G, HD)>, F32<SCORE_SCALE>, { Strategy::Windows }>::default(),
            &mut *device,
            (&q_heads, &state.paged, state.bias, state.rest, q.with(())),
        );
        let mut out_hbm: HeadRows<KH, G, HD> = HbmTensor::new();
        attended
            .view()
            .to_hbm_view(&mut device.tdma, out_hbm.view_mut());
        // SAFETY: compile-time assert above proves `Q == KH * G * HD`.
        let out_dm: Spread<Q, Rows> =
            unsafe { out_hbm.view().reshape::<Chip, m![Rows, Q]>() }.to_dm(&mut device.tdma);
        q.with(out_dm)
    }
}

impl<'q, 's, 'a, E, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<&'q SpreadRows<Q>, E, &'s mut CrossDecoderState<'a, KH, HD, KW>>
    for CrossAttend<G, SCORE_SCALE>
where
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: Module<&'q SpreadRows<Q>, E, &'s mut BlockState<'a, KH, HD, KW>, Output = SpreadRows<Q>>,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &'s mut CrossDecoderState<'a, KH, HD, KW>,
        q: &'q SpreadRows<Q>,
    ) -> Self::Output {
        Module::forward(self, device, env, &mut state.cross_state, q)
    }
}

impl<'s, 'a, E, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<SpreadRows<Q>, E, &'s mut CrossDecoderState<'a, KH, HD, KW>>
    for CrossAttend<G, SCORE_SCALE>
where
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: for<'q> Module<
            &'q SpreadRows<Q>,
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
        state: &'s mut CrossDecoderState<'a, KH, HD, KW>,
        q: SpreadRows<Q>,
    ) -> Self::Output {
        Module::forward(self, device, env, &mut state.cross_state, &q)
    }
}

impl<'q, 'k, 'v, 's, 'a, E, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<
        (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
        E,
        &'s mut CrossDecoderState<'a, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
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
        state: &'s mut CrossDecoderState<'a, KH, HD, KW>,
        qkv: (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(self, device, env, &mut state.self_state, qkv)
    }
}

impl<'s, 'a, E, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<
        (SpreadRows<Q>, SpreadRows<KW>, SpreadRows<KW>),
        E,
        &'s mut CrossDecoderState<'a, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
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
        state: &'s mut CrossDecoderState<'a, KH, HD, KW>,
        (q, k, v): (SpreadRows<Q>, SpreadRows<KW>, SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(self, device, env, &mut state.self_state, (&q, &k, &v))
    }
}

impl T5LargeBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut CrossDecoderLayerState<'_>,
        x: &BlockRows<EncoderHidden>,
        live: &Value,
    ) -> BlockRows<EncoderHidden> {
        crate::schedule::generated::t5_block::t5_block_step(
            device,
            self,
            state,
            &LiveRows { rows: x, live },
        )
    }
}

impl WhisperMediumBlock {
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut CrossDecoderLayerState<'_>,
        x: &BlockRows<EncoderHidden>,
        live: &Value,
    ) -> BlockRows<EncoderHidden> {
        crate::schedule::generated::whisper_block::whisper_block_step(
            device,
            self,
            state,
            &LiveRows { rows: x, live },
        )
    }
}
