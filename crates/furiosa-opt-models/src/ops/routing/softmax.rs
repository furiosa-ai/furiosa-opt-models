//! Softmax top-K mixture-of-experts router (`logits = x @ router_w` -> `softmax` -> top-K).

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Routes;
use super::group_score::{
    OpExpert, OpRow, PerExpert, PerRow, UNIT_SCALE, ordered_keys, select_topk,
};
use crate::Op;
use crate::load::Load;
use crate::ops::linear::Linear;
use crate::ops::pointwise::Float;
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

type RouterShape<E, K, H, C> = PhantomData<fn() -> (E, K, H, C)>;

#[derive(DeviceSend, Load, Residency)]
#[residency(children(Gate, Ranks))]
pub struct SoftmaxTopKRouter<
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    Chips: M = Chip,
    const RENORMALIZE: bool = true,
    const SCALE: u32 = UNIT_SCALE,
    Gate = Linear<Hidden, Experts, Chips>,
    Ranks = HbmTensor<i32, Chips, m![Experts]>,
> {
    pub gate: Gate,
    pub ranks: Ranks,
    shape: RouterShape<Experts, TopK, Hidden, Chips>,
}

impl<
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    Chips: M,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Gate,
    Ranks,
> SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, Gate, Ranks>
{
    pub const fn new(gate: Gate, ranks: Ranks) -> Self {
        Self {
            gate,
            ranks,
            shape: PhantomData,
        }
    }

    fn route_logits<D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
    ) -> Routes<Rows, TopK, Chips>
    where
        Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
    {
        const {
            assert!(Rows::SIZE > 0 && Rows::SIZE <= 256);
            assert!(Experts::SIZE > 0 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(TopK::SIZE > 0 && TopK::SIZE <= Experts::SIZE);
        }

        let logits: PerExpert<D, Rows, Experts, Chips> = logits.to_dm(&mut device.tdma);
        let logits_f32: PerExpert<f32, Rows, Experts, Chips> = device
            .main
            .begin(logits.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let row_max: PerRow<f32, Rows, Chips> = device
            .main
            .begin(logits_f32.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let row_max_vrf: OpRow<f32, Rows, Chips> = device
            .sub
            .begin(row_max.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let exp_shifted: PerExpert<f32, Rows, Experts, Chips> = device
            .main
            .begin(logits_f32.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &row_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let exp_sum: PerRow<f32, Rows, Chips> = device
            .main
            .begin(exp_shifted.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let exp_sum_vrf: OpRow<f32, Rows, Chips> = device
            .sub
            .begin(exp_sum.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let probs: PerExpert<f32, Rows, Experts, Chips> = device
            .main
            .begin(exp_shifted.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_div(&exp_sum_vrf)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let ranks_dm: DmTensor<i32, Chips, Cluster, m![256], m![Experts]> =
            self.ranks.borrow().to_dm(&mut device.tdma);
        // SAFETY: Every slice holds the same reversed-rank vector.
        let ranks_dm: PerExpert<i32, Rows, Experts, Chips> = unsafe { ranks_dm.reshape() };
        let ranks_vrf: OpExpert<i32, Rows, Experts, Chips> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();

        let eligible = ordered_keys::<Rows, Experts, Chips>(device, &probs);
        select_topk::<Rows, Experts, TopK, RENORMALIZE, SCALE, Chips>(
            device, &probs, eligible, &ranks_dm, &ranks_vrf,
        )
    }
}

impl<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Gate,
    Ranks,
> Op<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>
    for SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, Gate, Ranks>
where
    Gate: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Rows, Experts]>,
        >,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    ) -> Self::Output {
        let logits = self.gate.forward(&mut *device, input);
        self.route_logits(device, &logits)
    }
}

pub fn route_softmax_topk(
    logits: &[f32],
    top_k: usize,
    renormalize: bool,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    assert!(!logits.is_empty() && top_k > 0 && top_k <= logits.len());
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    order.truncate(top_k);

    let mut weights: Vec<f32> = order.iter().map(|&idx| probs[idx]).collect();
    if renormalize {
        let denom: f32 = weights.iter().sum::<f32>() + f32::from_bits(super::NORM_FLOOR);
        for w in &mut weights {
            *w /= denom;
        }
    }
    for w in &mut weights {
        *w *= scale;
    }
    (order.into_iter().map(|idx| idx as i32).collect(), weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Softmax top-K breaks exact ties toward the lower expert index and normalizes probabilities.
    #[test]
    fn softmax_topk_selects_lowest_index_on_tie_and_normalizes() {
        let logits = [0.0, 2.0, 2.0, -1.0, 2.0, 0.5, -2.0, 1.0];
        let (ids, weights) = route_softmax_topk(&logits, 3, true, 1.0);
        assert_eq!(ids, vec![1, 2, 4]);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((weights[0] - weights[1]).abs() < 1e-6);
    }
}
