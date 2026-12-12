//! Shared `M = 64, ctx = 1024` BF16 decoder block containers and boundary adapters for
//! `@generated` schedules across dense decoder families.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::models::decoder::attention::{Head, KvHeads, Windows};
use crate::ops::attention::Attention;
use crate::ops::attention::geometry;
use crate::ops::attention::gqa::{self, Cache};
use crate::ops::index::scatter::Store;
use crate::ops::linear::Affine;
use crate::ops::normalization::{RmsNorm, Spread};
use crate::ops::pointwise::activation::{NewGelu, Silu};
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::swiglu;
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::specialize::attention::Strategy;
use crate::tensor::axis;
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{F32, Value};
use crate::{Module, Op};

const SCALE: usize = geometry::scale(Head::SIZE);

pub type AttentionBias = HbmTensor<f32, Chip, m![Rows, ContextWindows, Cache]>;
pub type BlockRows<H = Hidden> = HbmTensor<bf16, Chip, m![Rows, H]>;
pub type ContextWindows = Windows<64>;
pub type Groups = geometry::QueryGroups<4>;
pub type Hidden = geometry::Hidden<4096>;
pub type KvRows<K = KvWidth> = HbmTensor<bf16, Chip, m![Rows, K]>;
pub type KvWidth = geometry::ProjectionWidth<1024>;
pub type Queries = geometry::QueryWidth<4096>;
pub type Rows = axis::Rows<256>;

type GateUpRows<I> = HbmTensor<bf16, Chip, m![Rows, { Symbol<swiglu::GateUp<I>> }]>;
type HeadRows<KH = KvHeads, G = Groups, HD = Head> = HbmTensor<bf16, Chip, m![Rows, KH, G, HD]>;
type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;
type SplitGateUp<'a, I> = HbmTensorView<'a, bf16, Chip, m![Rows, Term, I]>;
type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;

axes![Term = 2];

/// Runtime KV cache and K/V output buffers for one `M = 64, ctx = 1024` block call.
pub struct BlockState<'a, KH: AxisName = KvHeads, HD: AxisName = Head, KW: AxisName = KvWidth> {
    pub paged: gqa::Paged<'a, Rows, KH, HD, ContextWindows>,
    pub bias: &'a AttentionBias,
    pub rest: &'a Value,
    pub k_out: &'a mut KvRows<KW>,
    pub v_out: &'a mut KvRows<KW>,
}

/// Shared pre-norm BF16 decoder layer parameterized by intermediate width, epsilon, and hidden.
#[derive(DeviceSend, Load)]
pub struct DecoderBlock<Intermediate: AxisName, const EPSILON: usize, H: AxisName = Hidden> {
    pub stage_in: StageIn,
    pub input_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub self_attn: SelfAttention<H>,
    pub attn_add: Add,
    pub post_attention_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub mlp: SwiGluMlp<Intermediate, H>,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

/// Packed gate/up SwiGLU activation (`bf16(silu(gate)) * up`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct GateUpAct;

/// Packed gate/up GeGLU activation (`bf16(new_gelu(gate)) * up`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct GeluGateUpAct;

/// Paged GQA attention over up to `32,768` (`64 x 512`) KV windows with live K/V store.
#[derive(DeviceSend, Load)]
pub struct GqaAttend<G = Groups, const SCORE_SCALE: usize = SCALE>(PhantomData<G>);

/// Borrowed HBM hidden rows paired with the launch's runtime live-row count.
pub struct LiveRows<'a, H: AxisName = Hidden> {
    pub rows: &'a BlockRows<H>,
    pub live: &'a Value,
}

/// Sandwich-norm BF16 decoder layer with pre/post attention and feedforward norms.
#[derive(DeviceSend, Load)]
pub struct SandwichDecoderBlock<
    Intermediate: AxisName,
    const EPSILON: usize,
    H: AxisName = Hidden,
    Q: AxisName = Queries,
    KW: AxisName = KvWidth,
    G: AxisName = Groups,
    Act = GeluGateUpAct,
    const SCORE_SCALE: usize = SCALE,
> {
    pub stage_in: StageIn,
    pub input_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub self_attn: SelfAttention<H, Q, KW, G, SCORE_SCALE>,
    pub post_attention_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub add: Add,
    pub pre_feedforward_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub mlp: SwiGluMlp<Intermediate, H, Act>,
    pub post_feedforward_layernorm: RmsNorm<H, EPSILON, Chip>,
    pub stage_out: StageOut,
}

/// Self-attention projections and paged GQA leaf using checkpoint field names.
#[derive(DeviceSend, Load)]
pub struct SelfAttention<
    H: AxisName = Hidden,
    Q: AxisName = Queries,
    KW: AxisName = KvWidth,
    G: AxisName = Groups,
    const SCORE_SCALE: usize = SCALE,
> {
    pub q_proj: Projection<H, Q>,
    pub k_proj: Projection<H, KW>,
    pub v_proj: Projection<H, KW>,
    pub attend: GqaAttend<G, SCORE_SCALE>,
    pub o_proj: Projection<Q, H>,
}

/// Stage HBM hidden rows into DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct StageIn;

/// Store DM feature-slice hidden rows back to HBM.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct StageOut;

/// Gated feed-forward projections and activation using checkpoint field names.
#[derive(DeviceSend, Load)]
pub struct SwiGluMlp<Intermediate: AxisName, H: AxisName = Hidden, Act = GateUpAct> {
    pub gate_up: Projection<H, swiglu::GateUp<Intermediate>>,
    pub act: Act,
    pub down_proj: Projection<Intermediate, H>,
}

impl<'x, Intermediate: AxisName> Op<&'x SpreadRows<swiglu::GateUp<Intermediate>>> for GateUpAct {
    type Output = SpreadRows<Intermediate>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x SpreadRows<swiglu::GateUp<Intermediate>>,
    ) -> Self::Output {
        let hbm: GateUpRows<Intermediate> = Op::forward(&Store, &mut *device, input);
        // SAFETY: packed gate/up rows lay out gate then up halves contiguously per row.
        let split: SplitGateUp<'_, Intermediate> = unsafe { hbm.view().reshape() };
        let gate: Spread<Intermediate, Rows> = split
            .tile::<m![Term], 1, m![Rows, Term = 1 # 2, Intermediate]>(0)
            .to_dm(&mut device.tdma);
        let up: Spread<Intermediate, Rows> = split
            .tile::<m![Term], 1, m![Rows, Term = 1 # 2, Intermediate]>(1)
            .to_dm(&mut device.tdma);
        let activated = Op::forward(&Silu, &mut *device, &input.with(gate));
        Op::forward(&Multiply, device, (&activated, &input.with(up)))
    }
}

impl<Intermediate: AxisName> Op<SpreadRows<swiglu::GateUp<Intermediate>>> for GateUpAct {
    type Output = SpreadRows<Intermediate>;

    fn forward(
        &self,
        device: &mut Device,
        input: SpreadRows<swiglu::GateUp<Intermediate>>,
    ) -> Self::Output {
        Op::forward(self, device, &input)
    }
}

impl<'x, Intermediate: AxisName> Op<&'x SpreadRows<swiglu::GateUp<Intermediate>>>
    for GeluGateUpAct
{
    type Output = SpreadRows<Intermediate>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x SpreadRows<swiglu::GateUp<Intermediate>>,
    ) -> Self::Output {
        let hbm: GateUpRows<Intermediate> = Op::forward(&Store, &mut *device, input);
        // SAFETY: packed gate/up rows lay out gate then up halves contiguously per row.
        let split: SplitGateUp<'_, Intermediate> = unsafe { hbm.view().reshape() };
        let mut gate_hbm = HbmTensor::<bf16, Chip, m![Rows, Intermediate]>::new();
        split
            .tile::<m![Term], 1, m![Rows, Term = 1 # 2, Intermediate]>(0)
            .to_hbm_view(&mut device.tdma, gate_hbm.view_mut());
        let activated: Spread<Intermediate, Rows> =
            Op::forward(&NewGelu, &mut *device, &gate_hbm).to_dm(&mut device.tdma);
        let up: Spread<Intermediate, Rows> = split
            .tile::<m![Term], 1, m![Rows, Term = 1 # 2, Intermediate]>(1)
            .to_dm(&mut device.tdma);
        Op::forward(&Multiply, device, (&input.with(activated), &input.with(up)))
    }
}

impl<Intermediate: AxisName> Op<SpreadRows<swiglu::GateUp<Intermediate>>> for GeluGateUpAct {
    type Output = SpreadRows<Intermediate>;

    fn forward(
        &self,
        device: &mut Device,
        input: SpreadRows<swiglu::GateUp<Intermediate>>,
    ) -> Self::Output {
        Op::forward(self, device, &input)
    }
}

impl<G, const SCORE_SCALE: usize> Clone for GqaAttend<G, SCORE_SCALE> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<G, const SCORE_SCALE: usize> Copy for GqaAttend<G, SCORE_SCALE> {}

impl<G, const SCORE_SCALE: usize> Default for GqaAttend<G, SCORE_SCALE> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<
    'q,
    'k,
    'v,
    's,
    'a,
    Q,
    KW,
    KH,
    G,
    HD,
    const SCORE_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &'s mut BlockState<'a, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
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
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &'s mut BlockState<'a, KH, HD, KW>,
        (q, k, v): (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GqaAttend executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "GqaAttend requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "GqaAttend requires Quant::Inherit or Quant::Bf16"
            );
            assert!(Q::SIZE == KH::SIZE * G::SIZE * HD::SIZE);
        }
        Op::forward(
            &Store,
            &mut *device,
            ((k.value(), k.with(())), &mut *state.k_out),
        );
        Op::forward(
            &Store,
            &mut *device,
            ((v.value(), v.with(())), &mut *state.v_out),
        );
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

impl<'q, 'k, 'v, 's, 'a, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<
        (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
        (),
        &'s mut BlockState<'a, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: Module<
            (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
            Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            &'s mut BlockState<'a, KH, HD, KW>,
            Output = SpreadRows<Q>,
        >,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        state: &'s mut BlockState<'a, KH, HD, KW>,
        qkv: (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            state,
            qkv,
        )
    }
}

impl<'env_ref, 'q, 'k, 'v, 's, 'a, EnvRef: ?Sized, Q, KW, KH, G, HD, const SCORE_SCALE: usize>
    Module<
        (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
        &'env_ref EnvRef,
        &'s mut BlockState<'a, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: Module<
            (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
            Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            &'s mut BlockState<'a, KH, HD, KW>,
            Output = SpreadRows<Q>,
        >,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        _: &'env_ref EnvRef,
        state: &'s mut BlockState<'a, KH, HD, KW>,
        qkv: (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            state,
            qkv,
        )
    }
}

impl<
    's,
    'a,
    Q,
    KW,
    KH,
    G,
    HD,
    const SCORE_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (SpreadRows<Q>, SpreadRows<KW>, SpreadRows<KW>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &'s mut BlockState<'a, KH, HD, KW>,
    > for GqaAttend<G, SCORE_SCALE>
where
    Q: AxisName,
    KW: AxisName,
    KH: AxisName,
    G: AxisName,
    HD: AxisName,
    Self: for<'q, 'k, 'v> Module<
            (&'q SpreadRows<Q>, &'k SpreadRows<KW>, &'v SpreadRows<KW>),
            Method<CONTEXT, TRANSFER, QUANT>,
            &'s mut BlockState<'a, KH, HD, KW>,
            Output = SpreadRows<Q>,
        >,
{
    type Output = SpreadRows<Q>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &'s mut BlockState<'a, KH, HD, KW>,
        (q, k, v): (SpreadRows<Q>, SpreadRows<KW>, SpreadRows<KW>),
    ) -> Self::Output {
        Module::forward(self, device, method, state, (&q, &k, &v))
    }
}

impl<'x, H: AxisName> Op<&'x BlockRows<H>> for StageIn {
    type Output = SpreadRows<H>;

    fn forward(&self, device: &mut Device, input: &'x BlockRows<H>) -> Self::Output {
        Live::all().with(input.to_dm(&mut device.tdma))
    }
}

impl<'x, 'l, H: AxisName> Op<(&'x BlockRows<H>, &'l Value)> for StageIn {
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        (input, live): (&'x BlockRows<H>, &'l Value),
    ) -> Self::Output {
        Live::read(live).with(input.to_dm(&mut device.tdma))
    }
}

impl<'x, 'a, H: AxisName> Op<&'x LiveRows<'a, H>> for StageIn {
    type Output = SpreadRows<H>;

    fn forward(&self, device: &mut Device, input: &'x LiveRows<'a, H>) -> Self::Output {
        Live::read(input.live).with(input.rows.to_dm(&mut device.tdma))
    }
}

impl<'x, 'a, H: AxisName> Op<(&'x BlockRows<H>, &'x LiveRows<'a, H>)> for StageIn {
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, live): (&'x BlockRows<H>, &'x LiveRows<'a, H>),
    ) -> Self::Output {
        Live::read(live.live).with(rows.to_dm(&mut device.tdma))
    }
}

impl<'x, 'a, H: AxisName> Op<(BlockRows<H>, &'x LiveRows<'a, H>)> for StageIn {
    type Output = SpreadRows<H>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, live): (BlockRows<H>, &'x LiveRows<'a, H>),
    ) -> Self::Output {
        Op::forward(self, device, (&rows, live))
    }
}

impl<'x, H: AxisName> Op<&'x SpreadRows<H>> for StageOut {
    type Output = BlockRows<H>;

    fn forward(&self, device: &mut Device, input: &'x SpreadRows<H>) -> Self::Output {
        Op::forward(&Store, device, input)
    }
}

impl<H: AxisName> Op<SpreadRows<H>> for StageOut {
    type Output = BlockRows<H>;

    fn forward(&self, device: &mut Device, input: SpreadRows<H>) -> Self::Output {
        Op::forward(self, device, &input)
    }
}

impl<'x, 'a, H: AxisName> Op<(&'x SpreadRows<H>, &'x LiveRows<'a, H>)> for StageOut {
    type Output = (BlockRows<H>, &'a Value);

    fn forward(
        &self,
        device: &mut Device,
        (input, live): (&'x SpreadRows<H>, &'x LiveRows<'a, H>),
    ) -> Self::Output {
        (Op::forward(&Store, device, input), live.live)
    }
}

impl<'x, 'a, H: AxisName> Op<(SpreadRows<H>, &'x LiveRows<'a, H>)> for StageOut {
    type Output = (BlockRows<H>, &'a Value);

    fn forward(
        &self,
        device: &mut Device,
        (input, live): (SpreadRows<H>, &'x LiveRows<'a, H>),
    ) -> Self::Output {
        Op::forward(self, device, (&input, live))
    }
}
