//! The routing of a mixture of experts: the experts selected for each row and their probabilities.
//!
//! - A row selects its `K` largest of `E` logits, best first; experts of an equal logit
//!   (`-0` and `+0` alike) go in ascending order.
//! - Probabilities are FP32.
//! - Every op is generic over the chips its tensors lie on, each chip routing its own rows.

use crate::functional::linear::experts::Indices;
use crate::primitives;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::tag::{self, Guard};
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::{Chip, dm, layout::BroadcastClusters as Cluster, prelude::*, view};

/// Each row's selected logits in FP32, best first, each in the first word of an eight-byte pair.
pub type Logits<R, K, P = Chip> = HbmTensor<f32, P, m![R, K, 1 # 2]>;

/// Each row's FP32 probabilities, paired with its selected experts, each in the first word of an
/// eight-byte pair.
pub type Probabilities<R, K, P = Chip> = HbmTensor<f32, P, m![R, K, 1 # 2]>;

/// One row a slice, a row's experts in its elements.
type PerExpert<D, R, E, P> = DmTensor<D, P, Cluster, m![R # 256], m![E]>;

/// One value a row.
type PerRow<D, R, P> = DmTensor<D, P, Cluster, m![R # 256], m![1 # 8]>;

/// One value a row and selection, each in an eight-byte pair.
type PerSelection<D, R, K, P> = DmTensor<D, P, Cluster, m![R # 256], m![K, 1 # 2]>;

/// A row's experts, eight at a time.
type OfExperts<E> = Packets<m![E / 8], m![E % 8]>;
/// The reduction of a row's experts to one value.
type OverExperts<E, Kept = m![1 # 8]> = Along<E, OfExperts<E>, m![1], Kept>;
/// A row's selections, one a packet, stored as `Kept`.
pub(crate) type OfSelection<K, Kept = m![1 # 2]> =
    Packets<m![{ K }], m![1 # 8], Kept, m![{ K }], m![1 # 2]>;

/// Masks a selected key below every other; key differences stay within 2^25.
const MASKED: i32 = -(1 << 30);

/// The logit's tag of a negative value.
const NEGATIVE: Guard = Guard::set(0);

/// What each row's probabilities come from: [`normalize`].
pub trait Normalize {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// The values, each divided by the sum of its row.
impl<R: AxisName, K: AxisName, P: M> Normalize for Probabilities<R, K, P> {
    type Output = Self;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const { assert!(R::SIZE <= 256) };
        let probabilities =
            contramap::<PerSelection<f32, R, K, P>, { Transport::Tdma }, (), _>(device, &self);
        let sum = primitives::reduce(
            &mut *device,
            primitives::Reduce::<
                { ReduceOp::Sum },
                PerRow<f32, R, P>,
                Along<K, OfSelection<m![K]>, m![1]>,
            >::on(|p| p.first(), |sum| sum.pad()),
            probabilities.view(),
        );
        let sum =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                sum.view(),
            );
        let normalized = map(
            &mut *device,
            Map::<PerSelection<f32, R, K, P>, OfSelection<m![K]>>::on(|p| {
                p.first().div(&sum).pad()
            }),
            probabilities.view(),
        );
        contramap::<Probabilities<R, K, P>, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

/// The chosen logits of each row as their softmax over all its logits.
impl<Experts: AxisName, R: AxisName, K: AxisName, P: M> Normalize
    for (&Logits<R, K, P>, &HbmTensor<bf16, P, m![R, Experts]>)
{
    type Output = Probabilities<R, K, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
        };
        let (values, logits) = self;
        let values =
            contramap::<PerSelection<f32, R, K, P>, { Transport::Tdma }, (), _>(device, values);
        let logits =
            contramap::<PerExpert<bf16, R, Experts, P>, { Transport::Tdma }, (), _>(device, logits);
        let maximum = primitives::reduce(
            &mut *device,
            primitives::Reduce::<{ ReduceOp::Max }, PerRow<f32, R, P>, OverExperts<Experts>>::on(
                |logit| logit.fours(),
                |maximum| maximum.pad(),
            ),
            logits.view(),
        );
        let maximum =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                maximum.view(),
            );
        let total = primitives::reduce(
            &mut *device,
            primitives::Reduce::<{ ReduceOp::Sum }, PerRow<f32, R, P>, OverExperts<Experts>>::on(
                |logit| logit.fours().sub(&maximum).exp(),
                |total| total.pad(),
            ),
            logits.view(),
        );
        let total =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                total.view(),
            );
        let probabilities = map(
            &mut *device,
            Map::<PerSelection<f32, R, K, P>, OfSelection<m![K]>>::on(|value| {
                value.first().sub(&maximum).exp().div(&total).pad()
            }),
            values.view(),
        );
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &probabilities)
    }
}

/// What each row's `Selected` experts come from: [`topk`].
pub trait Topk<Selected: AxisName> {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// Each row's `Selected` largest logits, best first and `-0` as `+0`, and their indices.
impl<Experts: AxisName, Selected: AxisName, R: AxisName, P: M> Topk<Selected>
    for (
        &HbmTensor<bf16, P, m![R, Experts]>,
        &HbmTensor<i32, P, m![Experts]>,
    )
{
    type Output = (Logits<R, Selected, P>, Indices<R, Selected, P>);

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (logits, ranks) = self;
        const {
            assert!(R::SIZE <= 256 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(0 < Selected::SIZE && Selected::SIZE <= Experts::SIZE);
        };
        let logits =
            contramap::<PerExpert<bf16, R, Experts, P>, { Transport::Tdma }, (), _>(device, logits);
        let ranks = contramap::<
            DmTensor<i32, P, Cluster, m![256], m![Experts]>,
            { Transport::Tdma },
            (),
            _,
        >(device, ranks);
        let ranks = contramap::<
            VrfTensor<i32, P, Cluster, m![256], m![Experts]>,
            { Transport::Direct(Tu::Sub) },
            OfExperts<Experts>,
            _,
        >(&mut *device, ranks.view());
        let ranks: VrfTensor<i32, P, Cluster, m![R # 256], m![Experts]> = view::relabel(ranks);
        // Flipping a negative logit's magnitude bits makes the signed key follow the float.
        let zero = Guard::set(1);
        let keys = map(
            &mut *device,
            Map::<PerExpert<i32, R, Experts, P>, OfExperts<Experts>>::tagged(
                [Cmp::Less(0.0f32), Cmp::Equal(0.0), Cmp::False, Cmp::False],
                |logit| {
                    logit
                        .bits()
                        .xor(tag::imm(NEGATIVE, 0x7fff_0000))
                        .and(tag::imm(zero, 0))
                        .sar(7)
                        .plus(&ranks)
                },
            ),
            logits.view(),
        );
        type Choice<Selected> = m![Selected = 1 #{!} (Selected), 1 # 2];
        type Largest<R, Selected, P> = DmTensor<i32, P, Cluster, m![R # 256], Choice<Selected>>;
        let mut chosen: PerSelection<i32, R, Selected, P> = dm();
        primitives::reduce(
            &mut *device,
            primitives::Reduce::<
                { ReduceOp::Max },
                Largest<R, Selected, P>,
                OverExperts<Experts, m![1 # 2]>,
            >::words(|key| key.fours(), |largest| largest.pad()),
            (
                keys.view(),
                view::tile::<m![Selected], 1, Choice<Selected>, _>(chosen.view_mut(), 0),
            ),
        );
        // Each selection is the largest key below the one before: keys at or above it are masked.
        let selected = Guard::clear(0);
        #[unroll]
        for at in 0..Selected::SIZE - 1 {
            let previous = contramap::<
                VrfTensor<i32, P, Cluster, m![R # 256], m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                OfSelection<m![1], m![1 # 8]>,
                _,
            >(
                &mut *device,
                view::tile::<m![Selected], 1, m![Selected = 1 # (Selected), 1 # 2], _>(
                    chosen.view(),
                    at,
                ),
            );
            let distance = map(
                &mut *device,
                Map::<PerExpert<i32, R, Experts, P>, OfExperts<Experts>>::words(|key| {
                    key.sub(&previous)
                }),
                keys.view(),
            );
            primitives::reduce(
                &mut *device,
                primitives::Reduce::<
                    { ReduceOp::Max },
                    Largest<R, Selected, P>,
                    OverExperts<Experts, m![1 # 2]>,
                >::words(
                    |distance| {
                        distance
                            .or(tag::imm(selected, MASKED))
                            .add(&previous)
                            .fours()
                    },
                    |largest| largest.pad(),
                )
                .tagged([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
                (
                    distance.view(),
                    view::tile::<m![Selected], 1, Choice<Selected>, _>(chosen.view_mut(), at + 1),
                ),
            );
        }
        let indices = map(
            &mut *device,
            Map::<PerSelection<i32, R, Selected, P>, OfSelection<m![Selected]>>::words(|key| {
                key.and(511).rsub(const { Experts::SIZE as i32 - 1 })
            }),
            chosen.view(),
        );
        // A key without its rank, shifted back and unflipped, is the logit's FP32 bits.
        let values = map(
            &mut *device,
            Map::<PerSelection<f32, R, Selected, P>, OfSelection<m![Selected]>>::tagged(
                [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False],
                |key| {
                    key.and(-512)
                        .xor(tag::imm(NEGATIVE, 0x00ff_fe00))
                        .shl1(7)
                        .floats()
                },
            ),
            chosen.view(),
        );
        (
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &values),
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &indices),
        )
    }
}

/// Bias-guided `noaux_tc` top-`Selected` routing over FP32 scores, returning selected expert
/// indices and unbiased weights scaled by `scale`.
impl<Experts: AxisName, Selected: AxisName, R: AxisName, P: M, const SCALE: usize> Topk<Selected>
    for (
        &HbmTensor<f32, P, m![R, Experts]>,
        &HbmTensor<f32, P, m![Experts]>,
        &HbmTensor<i32, P, m![Experts]>,
        crate::tensor::scalar::F32<SCALE>,
    )
{
    type Output = (Indices<R, Selected, P>, Probabilities<R, Selected, P>);

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (scores, bias, ranks, scale) = self;
        const {
            assert!(R::SIZE <= 256 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(0 < Selected::SIZE && Selected::SIZE <= Experts::SIZE);
        };
        let scores_dm =
            contramap::<PerExpert<f32, R, Experts, P>, { Transport::Tdma }, (), _>(device, scores);
        let bias_dm = contramap::<
            DmTensor<f32, P, Cluster, m![256], m![Experts]>,
            { Transport::Tdma },
            (),
            _,
        >(device, bias);
        let bias_vrf = contramap::<
            VrfTensor<f32, P, Cluster, m![256], m![Experts]>,
            { Transport::Direct(Tu::Sub) },
            OfExperts<Experts>,
            _,
        >(&mut *device, bias_dm.view());
        let bias_vrf: VrfTensor<f32, P, Cluster, m![R # 256], m![Experts]> =
            view::relabel(bias_vrf);
        let biased: PerExpert<f32, R, Experts, P> = map(
            &mut *device,
            Map::<PerExpert<f32, R, Experts, P>, OfExperts<Experts>>::on(|s| {
                s.fp(|s| s.add(&bias_vrf))
            }),
            scores_dm.view(),
        );
        let ranks_dm = contramap::<
            DmTensor<i32, P, Cluster, m![256], m![Experts]>,
            { Transport::Tdma },
            (),
            _,
        >(device, ranks);
        let ranks_vrf = contramap::<
            VrfTensor<i32, P, Cluster, m![256], m![Experts]>,
            { Transport::Direct(Tu::Sub) },
            OfExperts<Experts>,
            _,
        >(&mut *device, ranks_dm.view());
        let ranks_vrf: VrfTensor<i32, P, Cluster, m![R # 256], m![Experts]> =
            view::relabel(ranks_vrf);
        let zero = Guard::set(1);
        let keys = map(
            &mut *device,
            Map::<PerExpert<i32, R, Experts, P>, OfExperts<Experts>>::tagged(
                [Cmp::Less(0.0f32), Cmp::Equal(0.0), Cmp::False, Cmp::False],
                |val| {
                    val.bits()
                        .xor(tag::imm(NEGATIVE, 0x7fff_fe00))
                        .and(tag::imm(zero, 0).imm(Guard::all().into(), -512))
                        .plus(&ranks_vrf)
                },
            ),
            biased.view(),
        );
        type Choice<Selected> = m![Selected = 1 #{!} (Selected), 1 # 2];
        type Largest<R, Selected, P> = DmTensor<i32, P, Cluster, m![R # 256], Choice<Selected>>;
        type WeightChoice<R, Selected, P> =
            DmTensor<f32, P, Cluster, m![R # 256], Choice<Selected>>;
        type OverExperts<E, Kept = m![1 # 8]> = Along<E, OfExperts<E>, m![1], Kept>;
        let mut chosen: PerSelection<i32, R, Selected, P> = dm();
        primitives::reduce(
            &mut *device,
            primitives::Reduce::<
                { ReduceOp::Max },
                Largest<R, Selected, P>,
                OverExperts<Experts, m![1 # 2]>,
            >::words(|key| key.fours(), |largest| largest.pad()),
            (
                keys.view(),
                view::tile::<m![Selected], 1, Choice<Selected>, _>(chosen.view_mut(), 0),
            ),
        );
        let selected = Guard::clear(0);
        #[unroll]
        for at in 0..Selected::SIZE - 1 {
            let previous = contramap::<
                VrfTensor<i32, P, Cluster, m![R # 256], m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                OfSelection<m![1], m![1 # 8]>,
                _,
            >(
                &mut *device,
                view::tile::<m![Selected], 1, m![Selected = 1 # (Selected), 1 # 2], _>(
                    chosen.view(),
                    at,
                ),
            );
            let distance = map(
                &mut *device,
                Map::<PerExpert<i32, R, Experts, P>, OfExperts<Experts>>::words(|key| {
                    key.sub(&previous)
                }),
                keys.view(),
            );
            primitives::reduce(
                &mut *device,
                primitives::Reduce::<
                    { ReduceOp::Max },
                    Largest<R, Selected, P>,
                    OverExperts<Experts, m![1 # 2]>,
                >::words(
                    |distance| {
                        distance
                            .or(tag::imm(selected, MASKED))
                            .add(&previous)
                            .fours()
                    },
                    |largest| largest.pad(),
                )
                .tagged([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
                (
                    distance.view(),
                    view::tile::<m![Selected], 1, Choice<Selected>, _>(chosen.view_mut(), at + 1),
                ),
            );
        }
        let chosen_ranks = map(
            &mut *device,
            Map::<PerSelection<i32, R, Selected, P>, OfSelection<m![Selected]>>::words(|key| {
                key.and(511)
            }),
            chosen.view(),
        );
        let mut raw_weights: PerSelection<f32, R, Selected, P> = dm();
        let ranks_rows: DmTensorView<'_, i32, P, Cluster, m![R # 256], m![Experts]> =
            view::relabel(ranks_dm.view());
        let hit = Guard::set(0);
        #[unroll]
        for at in 0..Selected::SIZE {
            let target = contramap::<
                VrfTensor<i32, P, Cluster, m![R # 256], m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                OfSelection<m![1], m![1 # 8]>,
                _,
            >(
                &mut *device,
                view::tile::<m![Selected], 1, m![Selected = 1 # (Selected), 1 # 2], _>(
                    chosen_ranks.view(),
                    at,
                ),
            );
            let diff: PerExpert<i32, R, Experts, P> = map(
                &mut *device,
                Map::<PerExpert<i32, R, Experts, P>, OfExperts<Experts>>::words(|r| r.sub(&target)),
                ranks_rows.clone(),
            );
            let mask: PerExpert<f32, R, Experts, P> = map(
                &mut *device,
                Map::<PerExpert<f32, R, Experts, P>, OfExperts<Experts>>::tagged(
                    [Cmp::Equal(0), Cmp::False, Cmp::False, Cmp::False],
                    |d| {
                        d.and(0)
                            .or(tag::imm(hit, 1.0f32.to_bits() as i32).imm(Guard::all().into(), 0))
                            .floats()
                    },
                ),
                diff.view(),
            );
            let mask_vrf = contramap::<
                VrfTensor<f32, P, Cluster, m![R # 256], m![Experts]>,
                { Transport::Direct(Tu::Sub) },
                OfExperts<Experts>,
                _,
            >(&mut *device, mask.view());
            let picked: PerExpert<f32, R, Experts, P> = map(
                &mut *device,
                Map::<PerExpert<f32, R, Experts, P>, OfExperts<Experts>>::on(|s| {
                    s.fp(|s| s.mul(&mask_vrf))
                }),
                scores_dm.view(),
            );
            primitives::reduce(
                &mut *device,
                primitives::Reduce::<
                    { ReduceOp::Sum },
                    WeightChoice<R, Selected, P>,
                    OverExperts<Experts, m![1 # 2]>,
                >::on(|v| v.fours(), |sum| sum.pad()),
                (
                    picked.view(),
                    view::tile::<m![Selected], 1, Choice<Selected>, _>(raw_weights.view_mut(), at),
                ),
            );
        }
        let sum = primitives::reduce(
            &mut *device,
            primitives::Reduce::<
                { ReduceOp::Sum },
                PerRow<f32, R, P>,
                Along<Selected, OfSelection<m![Selected]>, m![1]>,
            >::on(|p| p.first(), |sum| sum.pad()),
            raw_weights.view(),
        );
        let sum = map(
            &mut *device,
            Map::<PerRow<f32, R, P>, Packets<m![1], m![1 # 8]>>::on(|s| s.fp(|s| s.add(1e-20f32))),
            sum.view(),
        );
        let sum =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                sum.view(),
            );
        let factor = f32::from(scale);
        let probabilities = map(
            &mut *device,
            Map::<PerSelection<f32, R, Selected, P>, OfSelection<m![Selected]>>::on(|p| {
                p.first().mul(factor).div(&sum).pad()
            }),
            raw_weights.view(),
        );
        let indices = map(
            &mut *device,
            Map::<PerSelection<i32, R, Selected, P>, OfSelection<m![Selected]>>::words(|key| {
                key.and(511).rsub(const { Experts::SIZE as i32 - 1 })
            }),
            chosen.view(),
        );
        (
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &indices),
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &probabilities),
        )
    }
}

/// Each row's `Selected` largest entries: logits and indices, or bias-guided indices and weights.
#[inline(always)]
pub fn topk<Selected: AxisName, A: Topk<Selected>>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// Each row's values as probabilities.
#[inline(always)]
pub fn normalize<A: Normalize>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::collective::{ChipMap, all_reduce};
    use crate::functional::linear::{experts, linear};
    use crate::functional::normalization::tests::random;
    use crate::models::decoder::mixtral::Renormalize;
    use crate::modules::activation::Silu;
    use crate::modules::elementwise::Multiply;
    use crate::modules::feedforward::ExpertMlp;
    use crate::modules::feedforward::experts::Experts as Bank;
    use crate::modules::feedforward::moe::TopK;
    use crate::tensor::live;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Experts = 128, Selected = 8, Hidden = 2048];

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

    type Chips<const N: usize> = ChipMap<N>;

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

    #[device(chip = 1)]
    fn choose(
        device: &mut Device,
        logits: &HbmTensor<bf16, Chip, m![Rows, Experts]>,
        ranks: &HbmTensor<i32, Chip, m![Experts]>,
    ) -> (Logits<Rows, Selected>, Indices<Rows, Selected>) {
        topk::<Selected, _>(device, (logits, ranks))
    }

    #[device(chip = 1)]
    fn normalize(
        device: &mut Device,
        probabilities: Probabilities<Rows, Selected>,
    ) -> Probabilities<Rows, Selected> {
        Renormalize.forward(device, probabilities)
    }

    #[device(chip = 1)]
    fn reduce(
        device: &mut Device,
        rows: &experts::Rows<Rows, Selected, Hidden>,
        probabilities: &Probabilities<Rows, Selected>,
    ) -> HbmTensor<bf16, Chip, m![Rows, Hidden]> {
        linear(device, (rows, probabilities, &()))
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
    /// equal logits first: `topk` with their logits, the router with their FP32 probabilities.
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
        let (values, chosen) = launch(choose, (&mut device, &input, &router.ranks))
            .await
            .unwrap();
        let values = values
            .to_host::<m![Rows, Selected]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let chosen = chosen
            .to_host::<m![Rows, Selected]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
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
                assert_eq!(chosen[got], expert, "row {row} selection {at}");
                let logit = logits[expert as usize].to_f32();
                assert_eq!(values[got], logit, "row {row} selection {at}");
                let error = (f64::from(probabilities[got]) - probability).abs();
                assert!(
                    error <= 4e-7 * probability.max(1e-30),
                    "row {row} selection {at}: {} vs {probability}",
                    probabilities[got]
                );
            }
        }
    }

    /// Each row's selected probabilities divide by their FP32 sum.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_each_row_to_one() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(normalize.topology());
        let values: Vec<f32> = random(Rows::SIZE * Selected::SIZE, 0x51ed)
            .into_iter()
            .map(|v| (v.to_f32() + 1.0) / 4.0 + 1e-3)
            .collect();
        let input = HostTensor::<f32, m![Rows, Selected]>::from_vec(values.clone())
            .to_hbm::<Chip, m![Rows, Selected, 1 # 2]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(normalize, (&mut device, input))
            .await
            .unwrap()
            .to_host::<m![Rows, Selected]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, (got, values)) in output
            .chunks_exact(Selected::SIZE)
            .zip(values.chunks_exact(Selected::SIZE))
            .enumerate()
        {
            let sum = values.iter().fold(0.0_f32, |sum, v| sum + v);
            for (at, (got, value)) in got.iter().zip(values).enumerate() {
                let expected = value / sum;
                assert!(
                    (got - expected).abs() <= expected * f32::EPSILON,
                    "row {row} selection {at}: {got} vs {expected}"
                );
            }
        }
    }

    /// Each row's sum is the FP32 fold of `probability * row` in choice order rounded once to BF16,
    /// selections of zero probability included.
    #[tokio::test(flavor = "current_thread")]
    async fn sums_the_weighted_selections_in_fp32() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(reduce.topology());
        let rows = random(Rows::SIZE * Selected::SIZE * Hidden::SIZE, 0x9e37);
        let weights: Vec<f32> = (random(Rows::SIZE * Selected::SIZE, 0x7f4a).into_iter())
            .enumerate()
            .map(|(at, v)| {
                if at % 11 == 3 {
                    0.0
                } else {
                    v.to_f32().abs() + 0.25
                }
            })
            .collect();
        let expected: Vec<bf16> = (0..Rows::SIZE * Hidden::SIZE)
            .map(|at| {
                let (row, feature) = (at / Hidden::SIZE, at % Hidden::SIZE);
                let term = |k: usize| {
                    let selection = row * Selected::SIZE + k;
                    weights[selection] * rows[selection * Hidden::SIZE + feature].to_f32()
                };
                bf16::from_f32((0..Selected::SIZE).fold(0.0, |sum, k| sum + term(k)))
            })
            .collect();
        let input = HostTensor::<bf16, m![Rows, Selected, Hidden]>::from_vec(rows)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let weights = HostTensor::<f32, m![Rows, Selected]>::from_vec(weights)
            .to_hbm::<Chip, m![Rows, Selected, 1 # 2]>(&mut device.pdma)
            .await
            .unwrap();
        let sums = launch(reduce, (&mut device, &input, &weights))
            .await
            .unwrap()
            .to_host::<m![Rows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let differ = (sums.iter().zip(&expected))
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        assert_eq!(differ, 0, "{differ} of {} sums differ", sums.len());
    }

    // # Expert parallelism

    /// A MoE block of `L` experts a chip on one chip: route, project, weight and sum.
    #[device(chip = 1)]
    fn one(
        device: &mut Device,
        router: &TopK<Total, Picked>,
        mlp: &Mlp<8, Chip>,
        logits: &HbmTensor<bf16, Chip, m![Eight, Total]>,
        input: &HbmTensor<bf16, Chip, m![Eight, Model]>,
    ) -> HbmTensor<bf16, Chip, m![Eight, Model]> {
        let (indices, probabilities) = router.forward(&mut *device, logits);
        let probabilities = Renormalize.forward(&mut *device, probabilities);
        let rows = mlp.forward(&mut *device, (input, &indices));
        linear(device, (&rows, &probabilities, &()))
    }

    /// A MoE block of `L` experts a chip on the `N` chips of `ChipMap<N>`.
    fn block_sharded<const L: usize, const N: usize>(
        device: &mut Device,
        router: &TopK<Total, Picked, ChipMap<N>>,
        mlp: &Mlp<L, ChipMap<N>>,
        logits: &HbmTensor<bf16, ChipMap<N>, m![Eight, Total]>,
        input: &HbmTensor<bf16, ChipMap<N>, m![Eight, Model]>,
    ) -> HbmTensor<bf16, ChipMap<N>, m![Eight, Model]> {
        let (indices, probabilities) = router.forward(&mut *device, logits);
        let probabilities = Renormalize.forward(&mut *device, probabilities);
        let rows = mlp.forward(&mut *device, (input, &indices));
        let rows = all_reduce(&mut *device, &rows);
        linear(device, (&rows, &probabilities, &()))
    }

    #[device(chip = 2)]
    fn two(
        device: &mut Device,
        router: &TopK<Total, Picked, Chips<2>>,
        mlp: &Mlp<4, Chips<2>>,
        logits: &HbmTensor<bf16, Chips<2>, m![Eight, Total]>,
        input: &HbmTensor<bf16, Chips<2>, m![Eight, Model]>,
    ) -> HbmTensor<bf16, Chips<2>, m![Eight, Model]> {
        block_sharded::<4, 2>(device, router, mlp, logits, input)
    }

    #[device(chip = 4)]
    fn four(
        device: &mut Device,
        router: &TopK<Total, Picked, Chips<4>>,
        mlp: &Mlp<2, Chips<4>>,
        logits: &HbmTensor<bf16, Chips<4>, m![Eight, Total]>,
        input: &HbmTensor<bf16, Chips<4>, m![Eight, Model]>,
    ) -> HbmTensor<bf16, Chips<4>, m![Eight, Model]> {
        block_sharded::<2, 4>(device, router, mlp, logits, input)
    }

    /// `values` on every chip of `P`, a copy each.
    async fn replicated<D: MaterializableScalar, P: M, E: M>(
        device: &mut Device,
        values: &[D],
    ) -> HbmTensor<D, P, E> {
        HostTensor::<D, m![{ P }, { E }]>::from_vec(values.repeat(P::SIZE))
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

    /// The block's router, its experts and its inputs on the chips of `P`, `L` experts a chip.
    async fn operands<const L: usize, P: M>(
        device: &mut Device,
        values: &Values,
    ) -> (
        TopK<Total, Picked, P>,
        Mlp<L, P>,
        HbmTensor<bf16, P, m![Eight, Total]>,
        HbmTensor<bf16, P, m![Eight, Model]>,
    ) {
        let ranks: Vec<i32> = (0..Total::SIZE as i32).rev().collect();
        let router = TopK::new(replicated::<i32, P, m![Total]>(device, &ranks).await);
        let mlp = ExpertMlp {
            router: (),
            gate: bank::<L, P, Wide, Model>(device, &values.gate).await,
            activation: Silu,
            up: bank::<L, P, Wide, Model>(device, &values.up).await,
            multiply: Multiply,
            down: bank::<L, P, Model, Wide>(device, &values.down).await,
        };
        let logits = replicated::<bf16, P, m![Eight, Total]>(device, &values.logits).await;
        let input = replicated::<bf16, P, m![Eight, Model]>(device, &values.input).await;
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

    #[device(chip = 2)]
    fn reduce_two(
        device: &mut Device,
        rows: &experts::Rows<Eight, Picked, Model, Chips<2>>,
        probabilities: &Probabilities<Eight, Picked, Chips<2>>,
    ) -> HbmTensor<bf16, Chips<2>, m![Eight, Model]> {
        let rows = all_reduce(&mut *device, rows);
        linear(device, (&rows, probabilities, &()))
    }

    /// A split set's weighted rows fold on every chip in choice order, as one chip folds them, where
    /// the order decides the sum: selections alternate between two chips, and of the terms
    /// `[2^24 s, s, -2^24 s, s]` the choice-order fold is `s`, the sum of the chips' folds `2 s`.
    #[tokio::test(flavor = "current_thread")]
    async fn folds_split_selections_in_choice_order() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(reduce_two.topology());
        let negative = bf16::from_f32(-0.0);
        // Rows 0..4 cancel at every feature, at its own scale and sign; the others are random, a
        // row of -0 at their first feature.
        let random_rows = random(Eight::SIZE * Picked::SIZE * Model::SIZE, 0x3c6e);
        let rows: Vec<bf16> = (0..Eight::SIZE * Picked::SIZE * Model::SIZE)
            .map(|at| {
                let (row, k, feature) = (
                    at / (Picked::SIZE * Model::SIZE),
                    at / Model::SIZE % Picked::SIZE,
                    at % Model::SIZE,
                );
                let scale =
                    2f32.powi(feature as i32 % 48 - 24) * if feature % 2 == 0 { 1.0 } else { -1.0 };
                match (row, k) {
                    (0..4, _) => {
                        let [big, small] = [2f32.powi(24) * scale, scale];
                        let terms = match row % 2 {
                            0 => [big, small, -big, small],
                            _ => [small, big, small, -big],
                        };
                        bf16::from_f32(terms[k])
                    }
                    _ if feature == 0 => negative,
                    _ => random_rows[at],
                }
            })
            .collect();
        let probabilities: Vec<f32> = (random(Eight::SIZE * Picked::SIZE, 0x5a17).into_iter())
            .enumerate()
            .map(|(at, v)| {
                if at < 4 * Picked::SIZE {
                    1.0
                } else {
                    v.to_f32().abs() + 0.125
                }
            })
            .collect();
        let expected: Vec<u16> = (0..Eight::SIZE * Model::SIZE)
            .map(|at| {
                let (row, feature) = (at / Model::SIZE, at % Model::SIZE);
                let term = |k: usize| {
                    let selection = row * Picked::SIZE + k;
                    probabilities[selection] * rows[selection * Model::SIZE + feature].to_f32()
                };
                bf16::from_f32((0..Picked::SIZE).fold(0.0, |sum, k| sum + term(k))).to_bits()
            })
            .collect();
        // Chip `c` holds selection `k` when `k % 2 == c`, as an expert split makes it: -0 elsewhere.
        let shares: Vec<bf16> = (0..2)
            .flat_map(|chip| {
                let rows = &rows;
                (0..rows.len()).map(
                    move |at| match at / Model::SIZE % Picked::SIZE % 2 == chip {
                        true => rows[at],
                        false => negative,
                    },
                )
            })
            .collect();
        let input = HostTensor::<bf16, m![{ Chips<2> }, Eight, Picked, Model]>::from_vec(shares)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let weights =
            HostTensor::<f32, m![{ Chips<2> }, Eight, Picked]>::from_vec(probabilities.repeat(2))
                .to_hbm::<Chips<2>, m![Eight, Picked, 1 # 2]>(&mut device.pdma)
                .await
                .unwrap();
        let sums = launch(reduce_two, (&mut device, &input, &weights))
            .await
            .unwrap()
            .to_host::<m![{ Chips<2> }, Eight, Model]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bits: Vec<u16> = sums.iter().map(|v| v.to_bits()).collect();
        for (chip, bits) in bits.chunks_exact(expected.len()).enumerate() {
            let differ: Vec<_> = (bits.iter().zip(&expected).enumerate())
                .filter(|(_, (got, want))| got != want)
                .collect();
            let first = differ.first();
            assert!(
                differ.is_empty(),
                "chip {chip}: {} sums differ, first {first:?}",
                differ.len()
            );
        }
    }
}
