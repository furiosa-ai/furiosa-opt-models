//! K-EXAONE's sigmoid router and its tensor-parallel NVFP4 expert projections.
use crate::Op;
use crate::load::Load;
use crate::modules::feedforward::moe::{Probabilities, TopK};
use crate::ops::linear::experts::Indices;
use crate::ops::linear::{
    Linear, Matrix,
    kernel::{Contraction, InputBatch, Resident},
};
use crate::tensor::axis::Eight;
use crate::tensor::form::exaone::{Chips, Count as E};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::scalar;
use furiosa_opt_std::prelude::*;

#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use prefill::{check_compact, check_split, dispatch};

mod balance;
mod expert;
mod octet;
mod prefill;
mod router_input;

pub type Tokens<R, H> = HbmTensor<bf16, Chips, m![R, H]>;
pub(crate) type Logits<R> = Each<f32, R>;
type Gate<H> = Resident<H, E, Chips>;
pub type Routes<R> = (Indices<R, Eight, Chips>, Probabilities<R, Eight, Chips>);

/// The FP32 sigmoid of each dot product, plus a correction used only to select eight experts.
/// A tie selects lower IDs first. The weight of a selected expert is its unbiased sigmoid
/// (high 16 bits), normalized across the eight, scaled by 2.5 and rounded to BF16.
#[derive(DeviceSend, Load)]
pub struct Router<H: AxisName, X: Memory = Hbm> {
    pub gate: Linear<H, E, Chips, X::Tensor<bf16, Chips, m![E, H]>>,
    pub e_score_correction_bias: X::Tensor<f32, Chips, m![E]>,
    #[load(rename = "")]
    pub order: TopK<E, Eight, Chips, X::Tensor<i32, Chips, m![E]>>,
}

impl<H: AxisName, R: AxisName> Op<&Tokens<R, H>> for Router<H> {
    type Output = Routes<R>;
    fn forward(&self, device: &mut Device, input: &Tokens<R, H>) -> Self::Output {
        let (ids, weights, ()) = self.route(device, input, None, |_| ());
        (
            ids.to_hbm(&mut device.tdma),
            weights.to_hbm(&mut device.tdma),
        )
    }
}

impl<H: AxisName> Router<H> {
    pub(crate) fn stage(&self, device: &mut Device) -> Gate<H> {
        self.gate.tensor().tile::<Contraction<H, E>>(device, 0)
    }

    /// Short decode already distributes normalized rows as packets of
    /// 32 BF16 values. Broadcast these into TRF without an HBM round trip.
    pub(crate) fn normalized<R: AxisName>(
        &self,
        device: &mut Device,
        weight: &Gate<H>,
        input: &crate::ops::normalization::Spread<H, R, Chips>,
    ) -> Logits<R> {
        let batch = InputBatch::<H, E, R, Chips>::normalized(device, input);
        batch.project_raw(device, weight).to_dm(&mut device.tdma)
    }

    /// Keep the selected IDs and normalized probabilities in the same
    /// per-row DM layout for dispatch, factor lookup and weighted reduction.
    pub(crate) fn route<R: AxisName, T>(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
        logits: Option<Logits<R>>,
        prefetch: impl FnOnce(&mut Device) -> T,
    ) -> (Slots<i32, R>, Slots<f32, R>, T) {
        let logits = if let Some(logits) = logits {
            logits
        } else if const { R::SIZE >= 32 } {
            router_input::scores(device, input, self.gate.tensor())
        } else {
            let weight = self.stage(device);
            let sums = Contraction::<H, E>::prefetched_raw::<R, _>(device, &weight, input.view());
            sums.to_dm(&mut device.tdma)
        };
        select(
            device,
            &logits,
            &self.e_score_correction_bias,
            &self.order.ranks,
            prefetch,
        )
    }
}

type Each<D, R, C = Cluster> = DmTensor<D, Chips, C, m![R # 256], m![E]>;
type Row<D, R, C = Cluster> = DmTensor<D, Chips, C, m![R # 256], m![1 # 8]>;
type Slots<D, R, C = Cluster> = DmTensor<D, Chips, C, m![R # 256], m![Eight,1 # 2]>;
type Reg<D, R, C = Cluster> = VrfTensor<D, Chips, C, m![R # 256], m![E]>;
type Packets = m![E / 8];
type Packet = m![E % 8];
type Halves = m![E / 4];
type Half = m![E % 4];
const YES: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const NO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

axes![Candidate = 128];
type Column<D, R, C> = DmTensor<D, Chips, C, m![R # 256], m![Candidate, 1 # 2]>;
type Spread<D, R, C> = VrfTensor<D, Chips, C, m![R # 256], m![Candidate, 1 # 8]>;

type Parts<R> = m![1#(16/R),Candidate/8,R];

fn register<D: VeScalar, R: AxisName, C: M>(
    device: &mut Device,
    values: &Each<D, R, C>,
) -> Reg<D, R, C> {
    device
        .sub
        .begin(values.view())
        .fetch::<Packets, Packet>()
        .collect::<Packets, Packet>()
        .to_vrf()
}

/// Only the first R slices process a row. Broadcast both router tables to
/// this prefix for decode, keeping the full layout for longer inputs.
fn row_table<D: MaterializableScalar, R: AxisName, C: M>(
    device: &mut Device,
    table: &HbmTensor<D, Chips, m![E]>,
) -> Each<D, R, C> {
    fn load<D: MaterializableScalar, R: AxisName, C: M, S: M>(
        device: &mut Device,
        table: &HbmTensor<D, Chips, m![E]>,
    ) -> Each<D, R, C> {
        let data: DmTensor<D, Chips, C, S, m![E]> = table.to_dm(&mut device.tdma);
        // SAFETY: the padded outer dimension skips trailing slices. Every
        // layout below leaves the first R slices active with identical tables.
        unsafe { data.reshape() }
    }
    if const { R::SIZE == 1 } {
        load::<D, R, C, m![1#256]>(device, table)
    } else if const { R::SIZE <= 4 } {
        load::<D, R, C, m![1#64,4]>(device, table)
    } else if const { R::SIZE <= 16 } {
        load::<D, R, C, m![1#16,16]>(device, table)
    } else if const { R::SIZE <= 32 } {
        load::<D, R, C, m![1#8,32]>(device, table)
    } else if const { R::SIZE <= 64 } {
        load::<D, R, C, m![1#4,64]>(device, table)
    } else if const { R::SIZE <= 128 } {
        load::<D, R, C, m![1#2,128]>(device, table)
    } else {
        load::<D, R, C, m![256]>(device, table)
    }
}

/// Make a column of scalar registers. Each scalar will be broadcast
/// across all 128 peers during the pairwise comparison.
fn column<D: VeScalar, R: AxisName, C: M>(
    device: &mut Device,
    values: &Each<D, R, C>,
) -> (Column<D, R, C>, Spread<D, R, C>) {
    // SAFETY: Candidate and E enumerate the same experts in ID order.
    let values = unsafe {
        values
            .view()
            .reshape::<Chips, C, m![R # 256], m![Candidate]>()
    };
    let column: Column<D, R, C> = device
        .sub
        .begin(values)
        .fetch::<m![Candidate / 8, 1], m![Candidate % 8]>()
        .collect::<m![Candidate / 8, 1], m![Candidate % 8]>()
        .transpose::<m![Candidate], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let register = device
        .sub
        .begin(column.view())
        .fetch::<m![Candidate], m![1 # 2]>()
        .collect::<m![Candidate], m![1 # 8]>()
        .to_vrf();
    (column, register)
}

/// For one or two rows split the 128 candidates across 16 slices.
/// Each slice compares its eight candidates with the same 128 peers.
fn column16<D: VeScalar, R: AxisName, C: M>(
    device: &mut Device,
    values: &Each<D, R, C>,
) -> (
    DmTensor<D, Chips, C, Parts<R>, m![E]>,
    VrfTensor<D, Chips, C, Parts<R>, m![Candidate%8,1#8]>,
) {
    // SAFETY: Candidate and E enumerate the same experts in ID order.
    let values = unsafe {
        values
            .view()
            .reshape::<Chips, C, m![1#(16/R),1#16,R], m![Candidate]>()
    };
    let shards: DmTensor<D, Chips, C, Parts<R>, m![1#16,Candidate % 8]> = device
        .sub
        .begin(values)
        .fetch::<m![Candidate / 8], m![Candidate % 8]>()
        .switch::<Parts<R>, m![1#16]>(SwitchConfig::InterTranspose {
            slice1: 16,
            slice0: R::SIZE,
            time0: 1,
        })
        .collect::<m![1#16], m![Candidate % 8]>()
        .commit_trim::<m![Candidate % 8]>()
        .commit();
    let column: DmTensor<D, Chips, C, Parts<R>, m![Candidate%8,1#2]> = device
        .sub
        .begin(shards.view())
        .fetch::<m![Candidate % 8 / 8, 1], m![Candidate % 8]>()
        .collect::<m![Candidate % 8 / 8, 1], m![Candidate % 8]>()
        .transpose::<m![Candidate % 8], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let register = device
        .sub
        .begin(column.view())
        .fetch::<m![Candidate % 8], m![1 # 2]>()
        .collect::<m![Candidate % 8], m![1 # 8]>()
        .to_vrf();

    let repeated: DmTensor<D, Chips, C, m![1#(16/R),16,R], m![Candidate]> = device
        .sub
        .begin(shards.view())
        .fetch::<m![Candidate % 8 / 8], m![Candidate % 8]>()
        .switch::<m![1#(16/R),16,R], m![Candidate / 8]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: R::SIZE,
        })
        .collect::<m![Candidate / 8], m![Candidate % 8]>()
        .commit_trim::<m![Candidate % 8]>()
        .commit();
    // SAFETY: the broadcast restores all 128 experts in ID order.
    (unsafe { repeated.reshape() }, register)
}

/// Each of the B candidates is compared with all expert scores. Returning
/// the extra rank data avoids re-transposing it for the final selection.
fn compare_positions<B: M, C: M, S: M, T>(
    device: &mut Device,
    scores: &DmTensor<f32, Chips, C, S, m![E]>,
    candidate: VrfTensor<f32, Chips, C, S, m![{B},1#8]>,
    ranks: impl FnOnce(
        &mut Device,
    ) -> (
        VrfTensor<i32, Chips, C, S, m![E]>,
        VrfTensor<i32, Chips, C, S, m![{B},1#8]>,
        T,
    ),
) -> (DmTensor<i32, Chips, C, S, B>, T) {
    type PeerPackets<B> = m![{ B }, E / 8];
    type PeerHalves<B> = m![{ B }, E / 4];
    let diff: DmTensor<f32, Chips, C, S, m![{ B }, E]> = device
        .main
        .begin(scores.view())
        .fetch::<PeerPackets<B>, Packet>()
        .collect::<PeerPackets<B>, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<PeerHalves<B>, Half>()
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &candidate)
        .vector_widen_concat::<PeerPackets<B>, Packet>()
        .vector_final()
        .commit_trim::<Packet>()
        .commit();
    // Each nonzero FP32 difference contributes its sign. Setting bit 7
    // makes subtracting any peer rank in 0..128 preserve that sign.
    // On a tie compare 127 - ID instead, so the lower ID wins. The
    // signed shift yields -1 per better peer and zero otherwise.
    let (peer_rank, candidate_rank, extra) = ranks(device);
    let position: DmTensor<i32, Chips, C, S, B> = device
        .main
        .begin(diff.view())
        .fetch::<PeerPackets<B>, Packet>()
        .collect::<PeerPackets<B>, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(NO, -1).imm(YES, 0))
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NO, 128).rf(YES, &candidate_rank),
        )
        .vector_fxp(FxpBinaryOp::SubFxp, &peer_rank)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
        .vector_narrow_split::<PeerHalves<B>, Half>()
        .vector_intra_slice_reduce::<E, B, m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![{ B } / 2], m![Candidate % 2 # 8]>()
        .commit_trim::<m![Candidate % 2]>()
        .commit();
    (position, extra)
}
/// Count how many peers beat each
/// candidate, then pick the eight payloads in increasing order of count.
fn winners<R: AxisName, C: M>(
    device: &mut Device,
    scores: &Each<f32, R, C>,
    ranks: &Each<i32, R, C>,
    payload: &Each<i32, R, C>,
) -> Slots<i32, R, C> {
    const {
        assert!(Candidate::SIZE == E::SIZE && E::SIZE == 128);
    }
    let (position, rank_column): (Each<i32, R, C>, Column<i32, R, C>) = if const { R::SIZE <= 2 } {
        let (inputs, candidate) = column16(device, scores);
        let (position, ()) =
            compare_positions::<m![Candidate % 8], _, _, _>(device, &inputs, candidate, |device| {
                let (peers, candidate_rank) = column16(device, ranks);
                let peer_rank = device
                    .sub
                    .begin(peers.view())
                    .fetch::<Packets, Packet>()
                    .collect::<Packets, Packet>()
                    .to_vrf::<m![E]>();
                (peer_rank, candidate_rank, ())
            });
        let position: DmTensor<i32, Chips, C, m![1#(16/R),16,R], m![Candidate]> = device
            .sub
            .begin(position.view())
            .fetch::<m![1], m![Candidate % 8]>()
            .switch::<m![1#(16/R),16,R], m![Candidate / 8]>(SwitchConfig::Broadcast1 {
                slice1: 16,
                slice0: R::SIZE,
            })
            .collect::<m![Candidate / 8], m![Candidate % 8]>()
            .commit_trim::<m![Candidate % 8]>()
            .commit();
        // SAFETY: reunite the consecutive eight-candidate groups.
        (unsafe { position.reshape() }, column(device, ranks).0)
    } else {
        let (_, candidate) = column(device, scores);
        let (position, column) =
            compare_positions::<m![Candidate], _, _, _>(device, scores, candidate, |device| {
                let (rank_column, candidate_rank) = column(device, ranks);
                (register(device, ranks), candidate_rank, rank_column)
            });
        // SAFETY: restore the original expert axis after the reduction.
        (unsafe { position.reshape() }, column)
    };
    // Subtract 127 from the first eight reverse ranks to get 0, -1, ..., -7.
    // SAFETY: partition the same contiguous column into groups of eight.
    let rows = unsafe {
        rank_column
            .view()
            .reshape::<Chips, C, m![R # 256], m![Candidate / 8, Eight, 1 # 2]>()
    };
    let slot: VrfTensor<i32, Chips, C, m![R # 256], m![Eight,1 # 8]> = device
        .sub
        .begin(
            rows.tile::<m![Candidate / 8], 1, m![Candidate / 8 = 1 # (Candidate / 8),Eight,1 # 2]>(
                0,
            ),
        )
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, 127)
        .vector_final()
        .to_vrf();
    type Groups = m![Eight, E / 8];
    let matches: DmTensor<i32, Chips, C, m![R # 256], m![Eight, E]> = device
        .main
        .begin(position.view())
        .fetch::<Groups, Packet>()
        .collect::<Groups, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &slot)
        .vector_final()
        .commit_trim::<Packet>()
        .commit();
    let keys = register(device, payload);
    device
        .main
        .begin(matches.view())
        .fetch::<Groups, Packet>()
        .collect::<Groups, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NO, -1).rf(YES, &keys),
        )
        .vector_narrow_split::<m![Eight, E / 4], Half>()
        .vector_intra_slice_reduce::<E, m![Eight], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit()
}
fn select<R: AxisName, C: M, T>(
    device: &mut Device,
    logits: &Each<f32, R, C>,
    bias: &HbmTensor<f32, Chips, m![E]>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
    prefetch: impl FnOnce(&mut Device) -> T,
) -> (Slots<i32, R, C>, Slots<f32, R, C>, T) {
    let bias = row_table::<f32, R, C>(device, bias);
    let ranks = row_table::<i32, R, C>(device, ranks);
    select_resident(device, logits, &bias, &ranks, prefetch)
}

fn select_resident<R: AxisName, C: M, T>(
    device: &mut Device,
    logits: &Each<f32, R, C>,
    bias: &Each<f32, R, C>,
    ranks: &Each<i32, R, C>,
    prefetch: impl FnOnce(&mut Device) -> T,
) -> (Slots<i32, R, C>, Slots<f32, R, C>, T) {
    const {
        assert!(R::SIZE <= 256);
    }

    // Selection has no remaining HBM reads. Start independent transfers
    // before the sigmoid and the pairwise comparisons.
    let pending = prefetch(device);
    let values: Each<f32, R, C> = device
        .main
        .begin(logits.view())
        .fetch::<Packets, Packet>()
        .collect::<Packets, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Halves, Half>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<Packets, Packet>()
        .vector_final()
        .commit_trim::<Packet>()
        .commit();

    let bias = register(device, bias);
    let scores: Each<f32, R, C> = device
        .main
        .begin(values.view())
        .fetch::<Packets, Packet>()
        .collect::<Packets, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
        .commit_trim::<Packet>()
        .commit();

    // The payload fits one signed, positive word. Its upper half carries the reverse ID,
    // its lower half carries the uncorrected sigmoid truncated by the reference's 0xffff0000 mask.
    let high: Each<i32, R, C> = device
        .main
        .begin(ranks.view())
        .fetch::<Packets, Packet>()
        .collect::<Packets, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 16)
        .vector_final()
        .commit_trim::<Packet>()
        .commit();
    let high = register(device, &high);
    let payload: Each<i32, R, C> = device
        .main
        .begin(values.view())
        .fetch::<Packets, Packet>()
        .collect::<Packets, Packet>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_fxp(FxpBinaryOp::ArithRightShift, 16)
        .vector_clip(ClipBinaryOpI32::AddFxp, &high)
        .vector_final()
        .commit_trim::<Packet>()
        .commit();

    let selected = winners(device, &scores, ranks, &payload);
    let ids: Slots<i32, R, C> = device
        .main
        .begin(selected.view())
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 16)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            E::SIZE as i32 - 1,
        )
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let values: Slots<f32, R, C> = device
        .main
        .begin(selected.view())
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 16)
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let sum: Row<f32, R, C> = device
        .main
        .begin(values.view())
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Eight, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-20f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sum = scalar::register(device, &sum);
    let normalized: Slots<f32, R, C> = device
        .main
        .begin(values.view())
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(&sum)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let weights: DmTensor<bf16, Chips, C, m![R # 256], m![Eight,1 # 4]> = device
        .main
        .begin(normalized.view())
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.5f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<m![1 # 4]>()
        .commit();
    let weights: Slots<f32, R, C> = device
        .main
        .begin(weights.view())
        .fetch::<m![Eight], m![1 # 4]>()
        .fetch_cast::<f32>()
        .collect::<m![Eight], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    (ids, weights, pending)
}
