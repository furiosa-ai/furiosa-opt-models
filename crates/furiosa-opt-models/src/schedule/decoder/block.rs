//! Shared `M = 64, ctx = 1024` BF16 decoder block container and boundary adapters for `@generated`
//! schedules (Qwen3-8B, Llama-8B).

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
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::swiglu;
use crate::specialize::attention::Strategy;
use crate::tensor::axis;
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{F32, Value};
use crate::{Module, Op};

axes![Term = 2];

const SCALE: usize = geometry::scale(Head::SIZE);

pub type Rows = axis::Rows<64>;
pub type ContextWindows = Windows<2>;
pub type Hidden = geometry::Hidden<4096>;
pub type Queries = geometry::QueryWidth<4096>;
pub type Groups = geometry::QueryGroups<4>;
pub type KvWidth = geometry::ProjectionWidth<1024>;

pub type BlockRows = HbmTensor<bf16, Chip, m![Rows, Hidden]>;
pub type KvRows = HbmTensor<bf16, Chip, m![Rows, KvWidth]>;
pub type AttentionBias = HbmTensor<f32, Chip, m![Rows, ContextWindows, Cache]>;

type Projection<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;
type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;
type HeadRows = HbmTensor<bf16, Chip, m![Rows, KvHeads, Groups, Head]>;
type GateUpRows<I> = HbmTensor<bf16, Chip, m![Rows, { Symbol<swiglu::GateUp<I>> }]>;
type SplitGateUp<'a, I> = HbmTensorView<'a, bf16, Chip, m![Rows, Term, I]>;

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
pub struct SwiGluMlp<Intermediate: AxisName> {
    pub gate_up: Projection<Hidden, swiglu::GateUp<Intermediate>>,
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

/// Shared BF16 decoder layer parameterized by intermediate width and RMSNorm epsilon.
#[derive(DeviceSend, Load)]
pub struct DecoderBlock<Intermediate: AxisName, const EPSILON: usize> {
    pub stage_in: StageIn,
    pub input_layernorm: RmsNorm<Hidden, EPSILON, Chip>,
    pub self_attn: SelfAttention,
    pub attn_add: Add,
    pub post_attention_layernorm: RmsNorm<Hidden, EPSILON, Chip>,
    pub mlp: SwiGluMlp<Intermediate>,
    pub mlp_add: Add,
    pub stage_out: StageOut,
}

/// Stage HBM hidden rows into DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct StageIn;

impl<'x> Op<&'x BlockRows> for StageIn {
    type Output = SpreadRows<Hidden>;

    fn forward(&self, device: &mut Device, input: &'x BlockRows) -> Self::Output {
        Live::all().with(input.to_dm(&mut device.tdma))
    }
}

/// Store DM feature-slice hidden rows back to HBM.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct StageOut;

impl<'x> Op<&'x SpreadRows<Hidden>> for StageOut {
    type Output = BlockRows;

    fn forward(&self, device: &mut Device, input: &'x SpreadRows<Hidden>) -> Self::Output {
        Op::forward(&Store, device, input.value())
    }
}

/// Paged GQA attention over `ctx = 1024` (`2 x 512`) KV windows with live K/V store.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct GqaAttend;

impl<'q, 'k, 'v, 's, 'a, E>
    Module<
        (
            &'q SpreadRows<Queries>,
            &'k SpreadRows<KvWidth>,
            &'v SpreadRows<KvWidth>,
        ),
        E,
        &'s mut BlockState<'a>,
    > for GqaAttend
{
    type Output = SpreadRows<Queries>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        state: &'s mut BlockState<'a>,
        (q, k, v): (
            &'q SpreadRows<Queries>,
            &'k SpreadRows<KvWidth>,
            &'v SpreadRows<KvWidth>,
        ),
    ) -> Self::Output {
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
        let q_hbm: HbmTensor<bf16, Chip, m![Rows, Queries]> =
            Op::forward(&Store, &mut *device, q.value());
        // SAFETY: `Queries` equals `KvHeads * Groups * Head` (8 * 4 * 128 = 4096).
        let q_heads: gqa::Heads<Rows, KvHeads, Groups, Head> = unsafe {
            q_hbm
                .view()
                .reshape::<Chip, m![Rows, KvHeads, Groups, Head]>()
        }
        .to_dm(&mut device.tdma);
        let attended = Op::forward(
            &Attention::<
                PhantomData<(KvHeads, Groups, Head)>,
                F32<SCALE>,
                { Strategy::Windows },
            >::default(),
            &mut *device,
            (&q_heads, &state.paged, state.bias, state.rest, q.with(())),
        );
        let mut out_hbm: HeadRows = HbmTensor::new();
        attended
            .view()
            .to_hbm_view(&mut device.tdma, out_hbm.view_mut());
        // SAFETY: `Queries` equals `KvHeads * Groups * Head` (4096).
        let out_dm: Spread<Queries, Rows> =
            unsafe { out_hbm.view().reshape::<Chip, m![Rows, Queries]>() }.to_dm(&mut device.tdma);
        q.with(out_dm)
    }
}

/// Packed gate/up SwiGLU activation (`bf16(silu(gate)) * up`) over DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct GateUpAct;

impl<'x, Intermediate: AxisName> Op<&'x SpreadRows<swiglu::GateUp<Intermediate>>> for GateUpAct {
    type Output = SpreadRows<Intermediate>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x SpreadRows<swiglu::GateUp<Intermediate>>,
    ) -> Self::Output {
        let hbm: GateUpRows<Intermediate> = Op::forward(&Store, &mut *device, input.value());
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
