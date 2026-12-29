//! The routing of a mixture of experts: the experts selected for each row and their probabilities.
//!
//! - A row selects its `K` most probable of `E` experts, best first; experts of an equal logit
//!   (`-0` and `+0` alike) go in ascending order.
//! - Probabilities are FP32.
//! - Routing is generic over the chips its tensors lie on, each chip routing its own rows.

use crate::Module;
use crate::ops::linear::experts::Indices;
use crate::ops::moe::Probabilities;
use crate::tensor::Chip;
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// One row a slice, a row's experts in its elements.
type PerExpert<D, R, E, C> = DmTensor<D, C, Cluster, m![R # 256], m![E]>;

/// One value a row.
type PerRow<D, R, C> = DmTensor<D, C, Cluster, m![R # 256], m![1 # 8]>;

/// One value a row and selection, each in an eight-byte pair.
type PerSelection<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![K, 1 # 2]>;

/// Masks a selected key below every other; key differences stay within 2^25.
const MASKED: i32 = -(1 << 30);

/// The logit's tag of a negative value.
const NEGATIVE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Softmax of each row's BF16 logits over `Experts` experts in FP32, and its `Selected` largest
/// probabilities without renormalizing.
///
/// A key packs a logit's order-preserving bits above the expert's rank `Experts - 1 - expert`,
/// so one integer maximum finds the largest logit and the lower of equal ones.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct TopK<Experts, Selected, C = Chip, Ranks = HbmTensor<i32, C, m![Experts]>> {
    /// `Experts - 1 - expert` for every expert, on every chip.
    pub ranks: Ranks,
    pub experts: PhantomData<fn() -> (Experts, Selected, C)>,
}

impl<Experts, Selected, C, Ranks> TopK<Experts, Selected, C, Ranks> {
    pub const fn new(ranks: Ranks) -> Self {
        Self {
            ranks,
            experts: PhantomData,
        }
    }
}

impl<Experts: AxisName, Selected: AxisName, R: AxisName, C: M>
    Module<&HbmTensor<bf16, C, m![R, Experts]>> for TopK<Experts, Selected, C>
{
    type Output = (Indices<R, Selected, C>, Probabilities<R, Selected, C>);

    fn forward(
        &self,
        device: &mut Device,
        logits: &HbmTensor<bf16, C, m![R, Experts]>,
    ) -> Self::Output {
        use BitReq::{Ignore, One, Zero};
        const {
            assert!(R::SIZE <= 256 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(0 < Selected::SIZE && Selected::SIZE <= Experts::SIZE);
        };
        let logits: PerExpert<bf16, R, Experts, C> = logits.to_dm(&mut device.tdma);
        let ranks: DmTensor<i32, C, Cluster, m![256], m![Experts]> =
            self.ranks.to_dm(&mut device.tdma);
        let ranks: VrfTensor<i32, C, Cluster, m![256], m![Experts]> = device
            .sub
            .begin(ranks.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();
        // SAFETY: every slice holds all ranks, so each row's slice holds its own.
        let ranks: VrfTensor<i32, C, Cluster, m![R # 256], m![Experts]> =
            unsafe { ranks.reshape() };
        // Flipping a negative logit's magnitude bits makes the signed key follow the float.
        let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);
        let keys: PerExpert<i32, R, Experts, C> = device
            .main
            .begin(logits.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0),
                Cmp::Equal(0.0),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_logic(
                LogicBinaryOpI32::BitXor,
                Branched::imm(NEGATIVE, 0x7fff_0000),
            )
            .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
            .vector_fxp(FxpBinaryOp::ArithRightShift, 7)
            .vector_clip(ClipBinaryOpI32::AddFxp, &ranks)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        let mut chosen: PerSelection<i32, R, Selected, C> = DmTensor::new();
        device
            .main
            .begin(keys.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                chosen
                    .view_mut()
                    .tile::<m![Selected], 1, m![Selected = 1 #{!} (Selected), 1 # 2]>(0),
            );
        // Each selection is the largest key below the one before: keys at or above it are masked.
        let selected = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
        #[unroll]
        for at in 0..Selected::SIZE - 1 {
            let previous: VrfTensor<i32, C, Cluster, m![R # 256], m![1 # 8]> = device
                .sub
                .begin(
                    chosen
                        .view()
                        .tile::<m![Selected], 1, m![Selected = 1 # (Selected), 1 # 2]>(at),
                )
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let distance: PerExpert<i32, R, Experts, C> = device
                .main
                .begin(keys.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxp, &previous)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            device
                .main
                .begin(distance.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(selected, MASKED))
                .vector_fxp(FxpBinaryOp::AddFxp, &previous)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    chosen
                        .view_mut()
                        .tile::<m![Selected], 1, m![Selected = 1 #{!} (Selected), 1 # 2]>(at + 1),
                );
        }
        let maximum: PerRow<f32, R, C> = device
            .main
            .begin(logits.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let maximum = scalar::register(device, &maximum);
        let total: PerRow<f32, R, C> = device
            .main
            .begin(logits.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &maximum)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let total = scalar::register(device, &total);
        let indices: PerSelection<i32, R, Selected, C> = device
            .main
            .begin(chosen.view())
            .fetch::<m![Selected], m![1 # 2]>()
            .collect::<m![Selected], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 511)
            .vector_fxp_with_mode(
                FxpBinaryOp::SubFxp,
                BinaryArgMode::Mode10,
                const { Experts::SIZE as i32 - 1 },
            )
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        // A key without its rank, shifted back and unflipped, is the logit's FP32 bits.
        let probabilities: PerSelection<f32, R, Selected, C> = device
            .main
            .begin(chosen.view())
            .fetch::<m![Selected], m![1 # 2]>()
            .collect::<m![Selected], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, -512)
            .vector_logic(
                LogicBinaryOpI32::BitXor,
                Branched::imm(NEGATIVE, 0x00ff_fe00),
            )
            .vector_fxp(FxpBinaryOp::LeftShift, 7)
            .vector_reinterpret::<f32>()
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &maximum)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_fp_div(&total)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        (
            indices.to_hbm(&mut device.tdma),
            probabilities.to_hbm(&mut device.tdma),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::collective::AllReduce;
    use crate::ops::moe::{Normalize, Reduce, Selections};
    use crate::ops::normalization::tests::random;
    use crate::tensor::live;
    use crate::tensor::parallel::{Parallel, Parallelism};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    use crate::modules::feedforward::ExpertMlp;
    use crate::ops::linear::experts::Experts as Bank;
    use crate::ops::pointwise::{activation::Silu, multiply::Multiply};

    axes![Experts = 128, Selected = 8];

    type Rows = live::Rows<64>;

    axes![Model = 1024, Wide = 512, Total = 8, Picked = 4, Eight = 8];

    /// Experts no row selects: on two and four chips, the stand-ins a chip projects a selection of
    /// another chip's expert through. Their gate matrices overflow every row's FP32 product.
    const UNSELECTED: [usize; 2] = [3, 4];

    /// 2^127, the unselected gate matrices' first column: times a row's first feature, 4, it
    /// overflows FP32.
    const HUGE: f32 = 1.7014118e38;

    type Mlp<const L: usize, C> = ExpertMlp<
        Bank<Model, Wide, L, C>,
        Silu,
        Bank<Model, Wide, L, C>,
        Multiply,
        Bank<Wide, Model, L, C>,
    >;

    type Chips<const N: usize> = <Parallel<N> as Parallelism>::Chip;

    /// The block's host values: every expert's gate, up and down matrices, the logits and the rows.
    struct Values {
        gate: Vec<Vec<bf16>>,
        up: Vec<Vec<bf16>>,
        down: Vec<Vec<bf16>>,
        logits: Vec<bf16>,
        input: Vec<bf16>,
    }

    impl Values {
        fn new() -> Self {
            let scaled = |count, seed, scale: f32| -> Vec<bf16> {
                (random(count, seed).into_iter())
                    .map(|v| bf16::from_f32(v.to_f32() * scale))
                    .collect()
            };
            let experts = |seed: u64, scale| -> Vec<Vec<bf16>> {
                (0..Total::SIZE as u64)
                    .map(|e| scaled(Wide::SIZE * Model::SIZE, seed + e, scale))
                    .collect()
            };
            let mut gate = experts(0x100, 0.06);
            let mut logits = scaled(Eight::SIZE * Total::SIZE, 0x400, 4.0);
            for expert in UNSELECTED {
                (gate[expert].iter_mut().step_by(Model::SIZE))
                    .for_each(|v| *v = bf16::from_f32(HUGE));
                (logits.iter_mut().skip(expert).step_by(Total::SIZE))
                    .for_each(|v| *v = bf16::from_f32(-100.0));
            }
            let mut input = scaled(Eight::SIZE * Model::SIZE, 0x500, 1.0);
            (input.iter_mut().step_by(Model::SIZE)).for_each(|v| *v = bf16::from_f32(4.0));
            Self {
                gate,
                up: experts(0x200, 0.06),
                down: experts(0x300, 0.08),
                logits,
                input,
            }
        }
    }

    #[device(chip = 1)]
    fn select(
        device: &mut Device,
        router: &TopK<Experts, Selected>,
        logits: &HbmTensor<bf16, Chip, m![Rows, Experts]>,
    ) -> (Indices<Rows, Selected>, Probabilities<Rows, Selected>) {
        router.forward(device, logits)
    }

    /// Row `row`'s logits: random rows, and rows whose largest logits tie, of either sign and
    /// zero of either sign, so that the lower expert must win each tie.
    fn logits(row: usize) -> Vec<bf16> {
        let values = random(Experts::SIZE, 0x2545_f491 + row as u64);
        let scaled = |value: bf16| bf16::from_f32(value.to_f32() * 8.0);
        let mut logits: Vec<bf16> = values.into_iter().map(scaled).collect();
        match row % 4 {
            1 => logits
                .iter_mut()
                .step_by(5)
                .for_each(|v| *v = bf16::from_f32(9.0)),
            2 => {
                logits
                    .iter_mut()
                    .for_each(|v| *v = bf16::from_f32(-v.to_f32().abs() - 1.0));
                (0..Experts::SIZE).step_by(7).for_each(|at| {
                    logits[at] = bf16::from_f32(if at % 2 == 0 { 0.0 } else { -0.0 });
                });
            }
            3 => logits.iter_mut().for_each(|v| *v = bf16::from_f32(-3.0)),
            _ => {}
        }
        logits
    }

    /// The `Selected` experts of `logits` by Transformers' rule (softmax in FP32, then top-k)
    /// with a tie to the lower expert, and their probabilities in f64.
    fn reference(logits: &[bf16]) -> Vec<(i32, f64)> {
        let values: Vec<f64> = logits.iter().map(|v| f64::from(v.to_f32())).collect();
        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = values.iter().map(|v| (v - top).exp()).sum();
        let mut order: Vec<usize> = (0..values.len()).collect();
        // `partial_cmp` holds -0 and +0 equal, as the device's keys do.
        order.sort_by(|&a, &b| values[b].partial_cmp(&values[a]).unwrap().then(a.cmp(&b)));
        order[..Selected::SIZE]
            .iter()
            .map(|&expert| (expert as i32, (values[expert] - top).exp() / total))
            .collect()
    }

    /// Each row selects its eight most probable of 128 experts, best first and the lower of
    /// equal logits first, with their FP32 softmax probabilities.
    #[tokio::test(flavor = "current_thread")]
    async fn selects_the_most_probable_experts() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(select.topology());
        let ranks: Vec<i32> = (0..Experts::SIZE as i32).rev().collect();
        let router = TopK::<Experts, Selected>::new(
            HostTensor::<i32, m![Experts]>::from_vec(ranks)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let logits: Vec<Vec<bf16>> = (0..Rows::SIZE).map(logits).collect();
        let input = HostTensor::<bf16, m![Rows, Experts]>::from_vec(logits.concat())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let (indices, probabilities) = launch(select, (&mut device, &router, &input))
            .await
            .unwrap();
        let indices = indices
            .to_host::<m![Rows, Selected]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let probabilities = probabilities
            .to_host::<m![Rows, Selected]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, logits) in logits.iter().enumerate() {
            for (at, (expert, probability)) in reference(logits).into_iter().enumerate() {
                let got = row * Selected::SIZE + at;
                assert_eq!(indices[got], expert, "row {row} selection {at}");
                let error = (f64::from(probabilities[got]) - probability).abs();
                assert!(
                    error <= 4e-7 * probability.max(1e-30),
                    "row {row} selection {at}: {} vs {probability}",
                    probabilities[got]
                );
            }
        }
    }

    // # Expert parallelism

    /// A MoE block of `L` experts a chip on the chips of `P`: route, project, weight and sum.
    fn block<const L: usize, P: Parallelism>(
        device: &mut Device,
        router: &TopK<Total, Picked, P::Chip>,
        mlp: &Mlp<L, P::Chip>,
        logits: &HbmTensor<bf16, P::Chip, m![Eight, Total]>,
        input: &HbmTensor<bf16, P::Chip, m![Eight, Model]>,
    ) -> HbmTensor<bf16, P::Chip, m![Eight, Model]>
    where
        AllReduce<P>: Module<
                HbmTensor<bf16, P::Chip, m![{ Symbol<Selections<Eight, Picked>> }, Model]>,
                Output = HbmTensor<bf16, P::Chip, m![{ Symbol<Selections<Eight, Picked>> }, Model]>,
            >,
    {
        let (indices, probabilities) = router.forward(&mut *device, logits);
        let probabilities = Normalize.forward(&mut *device, probabilities);
        let rows = mlp.forward(&mut *device, (input, &indices));
        Reduce::<P>::default().forward(device, (&rows, &probabilities))
    }

    #[device(chip = 1)]
    fn one(
        device: &mut Device,
        router: &TopK<Total, Picked>,
        mlp: &Mlp<8, Chip>,
        logits: &HbmTensor<bf16, Chip, m![Eight, Total]>,
        input: &HbmTensor<bf16, Chip, m![Eight, Model]>,
    ) -> HbmTensor<bf16, Chip, m![Eight, Model]> {
        block::<8, Parallel<1>>(device, router, mlp, logits, input)
    }

    #[device(chip = 2)]
    fn two(
        device: &mut Device,
        router: &TopK<Total, Picked, Chips<2>>,
        mlp: &Mlp<4, Chips<2>>,
        logits: &HbmTensor<bf16, Chips<2>, m![Eight, Total]>,
        input: &HbmTensor<bf16, Chips<2>, m![Eight, Model]>,
    ) -> HbmTensor<bf16, Chips<2>, m![Eight, Model]> {
        block::<4, Parallel<2>>(device, router, mlp, logits, input)
    }

    #[device(chip = 4)]
    fn four(
        device: &mut Device,
        router: &TopK<Total, Picked, Chips<4>>,
        mlp: &Mlp<2, Chips<4>>,
        logits: &HbmTensor<bf16, Chips<4>, m![Eight, Total]>,
        input: &HbmTensor<bf16, Chips<4>, m![Eight, Model]>,
    ) -> HbmTensor<bf16, Chips<4>, m![Eight, Model]> {
        block::<2, Parallel<4>>(device, router, mlp, logits, input)
    }

    /// `values` on every chip of `C`, a copy each.
    async fn replicated<D: MaterializableScalar, C: M, E: M>(
        device: &mut Device,
        values: &[D],
    ) -> HbmTensor<D, C, E> {
        HostTensor::<D, m![{ C }, { E }]>::from_vec(values.repeat(C::SIZE))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    /// `L` of `matrices` on each chip of `C`: chip `c` holds experts `c * L..(c + 1) * L`.
    async fn bank<const L: usize, C: M, O: AxisName, I: AxisName>(
        device: &mut Device,
        matrices: &[Vec<bf16>],
    ) -> Bank<I, O, L, C> {
        let mut weights = Vec::new();
        for local in 0..L {
            let shares: Vec<bf16> = (0..C::SIZE)
                .flat_map(|chip| matrices[chip * L + local].iter().copied())
                .collect();
            let share = HostTensor::<bf16, m![{ C }, O, I]>::from_vec(shares);
            weights.push(share.to_hbm(&mut device.pdma).await.unwrap());
        }
        let firsts: Vec<i32> = (0..C::SIZE).map(|chip| (chip * L) as i32).collect();
        Bank {
            weights: weights.try_into().unwrap(),
            first: HostTensor::<i32, m![{ C }, 1]>::from_vec(firsts)
                .to_hbm::<C, m![1 # 8]>(&mut device.pdma)
                .await
                .unwrap(),
        }
    }

    /// The block's router, its experts and its inputs on the chips of `C`, `L` experts a chip.
    async fn operands<const L: usize, C: M>(
        device: &mut Device,
        values: &Values,
    ) -> (
        TopK<Total, Picked, C>,
        Mlp<L, C>,
        HbmTensor<bf16, C, m![Eight, Total]>,
        HbmTensor<bf16, C, m![Eight, Model]>,
    ) {
        let ranks: Vec<i32> = (0..Total::SIZE as i32).rev().collect();
        let router = TopK::new(replicated::<i32, C, m![Total]>(device, &ranks).await);
        let mlp = ExpertMlp {
            gate: bank::<L, C, Wide, Model>(device, &values.gate).await,
            activation: Silu,
            up: bank::<L, C, Wide, Model>(device, &values.up).await,
            multiply: Multiply,
            down: bank::<L, C, Model, Wide>(device, &values.down).await,
        };
        let logits = replicated::<bf16, C, m![Eight, Total]>(device, &values.logits).await;
        let input = replicated::<bf16, C, m![Eight, Model]>(device, &values.input).await;
        (router, mlp, logits, input)
    }

    /// A block whose experts split whole over two or four chips gives, on every chip, the BF16 rows
    /// of the block of every expert on one chip, bit for bit: the chips' rows add exactly, then
    /// every chip folds them as one chip does. On four chips a chip holds fewer experts than a row
    /// selects, and on both a stand-in's projection overflows.
    #[tokio::test(flavor = "current_thread")]
    async fn splits_the_experts_over_chips_as_one_chip_sums_them() {
        let _lease = DEVICE.lock().await;
        let values = Values::new();
        let unsplit = {
            let mut device = crate::tests::open(one.topology());
            let (router, mlp, logits, input) = operands::<8, Chip>(&mut device, &values).await;
            let rows = launch(one, (&mut device, &router, &mlp, &logits, &input)).await;
            (rows
                .unwrap()
                .to_host::<m![Eight, Model]>(&mut device.pdma)
                .await)
                .unwrap()
                .into_vec()
        };
        let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!((unsplit.iter()).all(|v| v.to_f32().is_finite() && v.to_f32() != 0.0));
        let split = {
            let mut device = crate::tests::open(two.topology());
            let (router, mlp, logits, input) = operands::<4, Chips<2>>(&mut device, &values).await;
            let rows = launch(two, (&mut device, &router, &mlp, &logits, &input)).await;
            (rows
                .unwrap()
                .to_host::<m![{ Chips<2> }, Eight, Model]>(&mut device.pdma)
                .await)
                .unwrap()
                .into_vec()
        };
        assert_eq!(bits(&split), bits(&unsplit.repeat(2)), "two chips");
        let split = {
            let mut device = crate::tests::open(four.topology());
            let (router, mlp, logits, input) = operands::<2, Chips<4>>(&mut device, &values).await;
            let rows = launch(four, (&mut device, &router, &mlp, &logits, &input)).await;
            (rows
                .unwrap()
                .to_host::<m![{ Chips<4> }, Eight, Model]>(&mut device.pdma)
                .await)
                .unwrap()
                .into_vec()
        };
        assert_eq!(bits(&split), bits(&unsplit.repeat(4)), "four chips");
    }
}
