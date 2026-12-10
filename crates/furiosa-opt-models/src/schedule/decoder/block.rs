//! Boundary adapters for the `@generated` Qwen3-8B BF16 `M = 64, ctx = 1024` decoder block.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::qwen3::block::{
    BlockRows, BlockState, GateUp, Groups, Hidden, Intermediate, KvWidth, Queries, Rows,
};
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::attention::Attention;
use crate::ops::attention::gqa;
use crate::ops::index::scatter::Store;
use crate::ops::normalization::Spread;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::multiply::Multiply;
use crate::specialize::attention::Strategy;
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use crate::{Module, Op};

axes![Term = 2];

const SCALE: usize = crate::ops::attention::geometry::scale(Head::SIZE);

type SpreadRows<W> = Live<Spread<W, Rows>, Rows>;
type HeadRows = HbmTensor<bf16, Chip, m![Rows, KvHeads, Groups, Head]>;
type SplitGateUp<'a> = HbmTensorView<'a, bf16, Chip, m![Rows, Term, Intermediate]>;

/// Stage HBM hidden rows into DM feature slices.
#[derive(Clone, Copy, Default, DeviceSend, crate::load::Load)]
pub struct StageIn;

impl<'x> Op<&'x BlockRows> for StageIn {
    type Output = SpreadRows<Hidden>;

    fn forward(&self, device: &mut Device, input: &'x BlockRows) -> Self::Output {
        Live::all().with(input.to_dm(&mut device.tdma))
    }
}

/// Store DM feature-slice hidden rows back to HBM.
#[derive(Clone, Copy, Default, DeviceSend, crate::load::Load)]
pub struct StageOut;

impl<'x> Op<&'x SpreadRows<Hidden>> for StageOut {
    type Output = BlockRows;

    fn forward(&self, device: &mut Device, input: &'x SpreadRows<Hidden>) -> Self::Output {
        Op::forward(&Store, device, input.value())
    }
}

/// Paged GQA attention over `ctx = 1024` (`2 x 512`) KV windows with live K/V store.
#[derive(Clone, Copy, Default, DeviceSend, crate::load::Load)]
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
#[derive(Clone, Copy, Default, DeviceSend, crate::load::Load)]
pub struct GateUpAct;

impl<'x> Op<&'x SpreadRows<GateUp>> for GateUpAct {
    type Output = SpreadRows<Intermediate>;

    fn forward(&self, device: &mut Device, input: &'x SpreadRows<GateUp>) -> Self::Output {
        let hbm: HbmTensor<bf16, Chip, m![Rows, { Symbol<GateUp> }]> =
            Op::forward(&Store, &mut *device, input.value());
        // SAFETY: packed gate/up rows lay out gate then up halves contiguously per row.
        let split: SplitGateUp<'_> = unsafe { hbm.view().reshape() };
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
