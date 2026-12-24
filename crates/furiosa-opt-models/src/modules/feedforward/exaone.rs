//! K-EXAONE routes every replicated input to the same eight experts on all four chips.

use crate::Op;
use crate::load::Load;
use crate::ops::linear::exaone::{Logits, Router, Tokens};
use crate::tensor::axis::{Eight, Sixteen};
use crate::tensor::form::exaone::Experts;
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

/// Every chip's weighted sum of its eight routed down-projection partials, rounded to BF16.
/// Add the shared expert's local output before reducing the combined sum across chips.
#[derive(DeviceSend, Load)]
pub struct Routed<H: AxisName, X: Memory = Hbm> {
    #[load(rename = "")]
    pub router: Router<H, X>,
    pub experts: Experts<H, X>,
}

impl<H: AxisName, R: AxisName> Op<&Tokens<R, H>> for Routed<H> {
    type Output = Tokens<R, H>;
    fn forward(&self, device: &mut Device, input: &Tokens<R, H>) -> Self::Output {
        if const { R::SIZE == 512 } {
            self.wide_prefill(device, input)
        } else {
            self.with_prefetch(
                device,
                input,
                None,
                |_| |_: &mut Device| |_: &mut Device| (),
                |_| (),
            )
            .0
        }
    }
}

impl<H: AxisName> Routed<H> {
    /// Evaluate grouped rows with the decode coefficient rounding order.
    /// The grouped layout shares each restoration across its chosen
    /// tokens, but the global reciprocal precedes the BF16 conversion.
    pub fn verify<R: AxisName>(&self, device: &mut Device, input: &Tokens<R, H>) -> Tokens<R, H> {
        const {
            assert!(matches!(R::SIZE, 32 | 64 | 128));
        }
        if const { R::SIZE == 128 } {
            self.verify_groups::<R, Sixteen>(device, input)
        } else {
            self.verify_groups::<R, Eight>(device, input)
        }
    }

    fn verify_groups<R: AxisName, Group: AxisName>(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
    ) -> Tokens<R, H> {
        let (ids, weights, ()) = self.router.route(device, input, None, |_| ());
        self.experts
            .grouped::<R, Group, _, _, true>(
                device,
                input,
                &ids,
                &self.router.order.ranks,
                &weights,
                |_| (),
                |_| (),
            )
            .0
    }

    /// Read the shared expert weights during routing. The first closure
    /// forms the shared activation and returns the down projection.
    /// Direct decode delays that projection until the last routed step,
    /// when its contraction can overlap the next layer's query transfer.
    pub(crate) fn with_prefetch<
        R: AxisName,
        T,
        S,
        F: FnOnce(&mut Device) -> G,
        G: FnOnce(&mut Device) -> T,
    >(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
        logits: Option<Logits<R>>,
        prefetch: impl FnOnce(&mut Device) -> F,
        next: impl FnOnce(&mut Device) -> S,
    ) -> (Tokens<R, H>, T, S) {
        let (indices, weights, project_shared) = self.router.route(device, input, logits, prefetch);
        if const { R::SIZE >= 64 } {
            self.experts.grouped::<R, Sixteen, _, _, false>(
                device,
                input,
                &indices,
                &self.router.order.ranks,
                &weights,
                |device| project_shared(device)(device),
                next,
            )
        } else if const { matches!(R::SIZE, 8 | 16) } {
            self.experts.grouped::<R, Eight, _, _, true>(
                device,
                input,
                &indices,
                &self.router.order.ranks,
                &weights,
                |device| project_shared(device)(device),
                next,
            )
        } else {
            let (routed, shared, next) =
                self.experts
                    .weighted(device, input, &indices, &weights, project_shared, next);
            (routed.to_hbm(&mut device.tdma), shared, next)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Op;
    use crate::modules::feedforward::moe::TopK;
    use crate::ops::linear::Linear;
    use crate::ops::linear::exaone::{Router, Routes, Tokens};
    use crate::tensor::axis::{Eight, Rows as Width, Single};
    use crate::tensor::form::Weight;
    use crate::tensor::form::exaone::{Chips, Count as E};
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use super::Routed;
    use crate::tensor::form::exaone::{Experts, Groups, Local, Projection, Stripe};
    use furiosa_opt_std::runtime::HostBuffer;

    axes![Hidden = 6144, Rows = 4];

    const ACTIVE: [usize; 8] = [0, 1, 7, 15, 24, 65, 122, 127];
    #[device(chip = 4)]
    fn routed<R: AxisName>(
        device: &mut Device,
        router: &Router<Hidden>,
        input: &Tokens<R, Hidden>,
    ) -> Routes<R> {
        router.forward(device, input)
    }

    async fn replicated<D: MaterializableScalar, V: M>(
        device: &mut Device,
        values: &[D],
    ) -> HbmTensor<D, Chips, V> {
        HostTensor::<D, m![{ Chips }, { V }]>::from_vec(values.repeat(4))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    // Each row selects its own column from the gate. Columns exercise exact ties, all-negative
    // biased scores and very close scores whose ordering BF16 would lose.
    #[tokio::test(flavor = "current_thread")]
    async fn biased_selection_uses_unbiased_weights() {
        let mut device = crate::tests::open(routed.topology());
        // The short path splits the candidate axis. Exercise it with both
        // widths and retain the unsplit comparison at four rows.
        check_selection::<Single>(&mut device).await;
        check_selection::<Width<2>>(&mut device).await;
        check_selection::<Rows>(&mut device).await;
    }

    async fn check_selection<R: AxisName>(device: &mut Device) {
        let mut weight = vec![bf16::from_f32(0.); E::SIZE * Hidden::SIZE];
        let mut x = vec![bf16::from_f32(0.); R::SIZE * Hidden::SIZE];
        let mut bias = vec![-2f32; E::SIZE];
        let mut expected = Vec::new();
        bias[123] = -1.75;
        bias[25] = -1.875;
        bias[120] = -1.9999;
        for r in 0..R::SIZE {
            x[r * Hidden::SIZE + r] = bf16::from_f32(1.);
            let mut scores = Vec::new();
            for e in 0..E::SIZE {
                let logit = bf16::from_f32(match r {
                    0 => 0.0,
                    1 => ((e * 29) % 129) as f32 / 32. - 2.,
                    2 => -4.,
                    _ => {
                        if e > 115 {
                            (e as f32 - 120.) / 512.
                        } else {
                            -6.
                        }
                    }
                });
                weight[e * Hidden::SIZE + r] = logit;
                let score = 1. / (1. + (-logit.to_f32()).exp());
                scores.push((
                    score + bias[e],
                    e as i32,
                    f32::from_bits(score.to_bits() & 0xffff_0000),
                ));
            }
            scores.sort_by(|a, b| b.0.total_cmp(&a.0));
            let total = scores[..8].iter().map(|v| v.2).sum::<f32>() + 1e-20;
            expected.extend(
                scores[..8]
                    .iter()
                    .map(|v| (v.1, bf16::from_f32(v.2 / total * 2.5).to_f32())),
            );
        }
        let mut router = Router {
            gate: Linear::new(Weight::new(replicated(device, &weight).await)),
            e_score_correction_bias: replicated(device, &bias).await,
            order: TopK::new(
                replicated(device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await,
            ),
        };
        let input: Tokens<R, Hidden> = replicated(device, &x).await;
        let (ids, weights) = launch(routed, (&mut *device, &router, &input))
            .await
            .unwrap();
        let ids = ids
            .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let weights = weights
            .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (i, (&id, &weight)) in ids.iter().zip(&weights).enumerate() {
            let (want, probability) = expected[i % expected.len()];
            assert_eq!(id, want, "slot {i}: {ids:?}");
            assert_eq!(weight, probability, "slot {i}");
        }

        // With zero logits the sigmoid is 0.5. The adjacent FP32 biases on
        // either side of -0.5 put three scores above zero, three at zero
        // and five tied below zero for the final two slots.
        let mut correction = vec![-1.; E::SIZE];
        for (indices, value) in [
            (&[100, 32, 5][..], (-0.5f32).next_up()),
            (&[9, 3, 7][..], -0.5),
            (&[127, 31, 8, 123, 2][..], (-0.5f32).next_down()),
        ] {
            for &id in indices {
                correction[id] = value;
            }
        }
        router.e_score_correction_bias = replicated(device, &correction).await;
        x.fill(bf16::from_f32(0.));
        let input: Tokens<R, Hidden> = replicated(device, &x).await;
        let (ids, _) = launch(routed, (&mut *device, &router, &input))
            .await
            .unwrap();
        let ids = ids
            .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in ids.chunks_exact(Eight::SIZE) {
            assert_eq!(row, [5, 32, 100, 3, 7, 9, 2, 8]);
        }
    }

    #[device(chip = 4)]
    fn mixed<R: AxisName>(
        device: &mut Device,
        block: &Routed<Hidden>,
        input: &Tokens<R, Hidden>,
    ) -> Tokens<R, Hidden> {
        if const { R::SIZE == 1024 } {
            block.long(device, input)
        } else {
            block.forward(device, input)
        }
    }

    #[device(chip = 4)]
    fn verify<R: AxisName>(
        device: &mut Device,
        block: &Routed<Hidden>,
        input: &Tokens<R, Hidden>,
    ) -> Tokens<R, Hidden> {
        block.verify(device, input)
    }

    /// Sparse matrices across all four tensor-parallel shards. Every neuron reads exactly
    /// one input. The chosen column exercises the first and last 16-element blocks, both
    /// positions in the packed byte, and all eight selected experts.
    async fn projection<I: AxisName, O: AxisName>(
        device: &mut Device,
        code: f32,
        down: bool,
    ) -> Projection<I, O> {
        let cells = 4 * E::SIZE * O::SIZE * I::SIZE;
        let mut codes = vec![0u8; cells / 2];
        let mut scales = vec![f8e4m3::from_f32(0.0); cells / 16];
        for chip in 0..4 {
            for &expert in &ACTIVE {
                let index = chip * E::SIZE + expert;
                for output in 0..O::SIZE {
                    let column = if down {
                        output % I::SIZE
                    } else if output % 2 == 0 {
                        0
                    } else {
                        I::SIZE - 1
                    };
                    let offset = (index * O::SIZE + output) * I::SIZE + column;
                    // Down codes alternate three-row strips from four bands.
                    // Its scales still follow logical row order.
                    let addr = if down {
                        let at = output / 768 * 768
                            + output % 192 / 3 * 12
                            + output % 768 / 192 * 3
                            + output % 3;
                        (index * O::SIZE + at) * I::SIZE + column
                    } else {
                        offset
                    };
                    codes[addr / 2] = f4e2m1::from_f32(code).to_bits() << (4 * (addr % 2));
                    let block = if down { (chip + 1) as f32 } else { 2.0 };
                    let scale = if down {
                        offset / 16
                    } else {
                        let slice = output / 8 * 4 + column / 1536;
                        (index * Stripe::SIZE + slice) * Groups::SIZE
                            + output % 8 * 96
                            + column % 1536 / 16
                    };
                    scales[scale] = f8e4m3::from_f32(block);
                }
            }
        }
        Projection {
            codes: HostTensor::<f4e2m1, m![{ Chips }, E, O, I]>::try_from(HostBuffer::from_vec(
                codes,
            ))
            .unwrap()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            scales: HostTensor::<f8e4m3, m![{ Chips }, E, Stripe, Groups]>::from_vec(scales)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        }
    }

    async fn check_mixed<R: AxisName>(
        device: &mut Device,
        block: &Routed<Hidden>,
        select: impl Fn(usize) -> Option<usize>,
    ) {
        let mut x = vec![bf16::from_f32(0.); R::SIZE * Hidden::SIZE];
        for (r, row) in x.chunks_exact_mut(Hidden::SIZE).enumerate() {
            if let Some(group) = select(r) {
                row[1 + group] = bf16::from_f32(1.);
            }
            row[0] = bf16::from_f32(1. + (r % 4) as f32);
            row[Hidden::SIZE - 1] = bf16::from_f32(-1. - (r % 3) as f32);
        }
        let input: Tokens<R, Hidden> = replicated(device, &x).await;
        let start = std::time::Instant::now();
        let output = if const { matches!(R::SIZE, 32 | 64) } {
            launch(verify, (&mut *device, block, &input)).await.unwrap()
        } else {
            launch(mixed, (&mut *device, block, &input)).await.unwrap()
        };
        eprintln!("{} local MoE rows {:?}", R::SIZE, start.elapsed());
        let output = output
            .to_host::<m![{ Chips }, R, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bf = |v| bf16::from_f32(v).to_f32();
        for (i, y) in output.iter().enumerate() {
            let chip = i / (R::SIZE * Hidden::SIZE);
            let r = (i / Hidden::SIZE) % R::SIZE;
            let x = x[r * Hidden::SIZE + if i % 2 == 0 { 0 } else { Hidden::SIZE - 1 }].to_f32();
            // gate = x, up = -x/2, down = (chip+1) * (slot+1) / 8, route = 2.5 / 8.
            let value = bf(bf(x / (1. + (-x).exp())) * (-0.5 * x));
            let expected = bf(ACTIVE
                .iter()
                .enumerate()
                .filter(|&(_, e)| select(r).is_none_or(|group| *e / 8 == group))
                .map(|(slot, _)| {
                    bf(value * (chip + 1) as f32 * (slot + 1) as f32 / 8.) * (2.5 / 8.)
                })
                .sum());
            assert_eq!(
                y.to_f32(),
                expected,
                "chip {chip} row {r} output {}",
                i % Hidden::SIZE
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn routes_restored_experts_and_combines_local_partials() {
        let mut device = crate::tests::open(mixed.topology());
        let mut bias = vec![0.0; E::SIZE];
        let mut inverse = vec![0f32; E::SIZE * 8];
        for (slot, &e) in ACTIVE.iter().enumerate() {
            bias[e] = 1.;
            inverse[e * 8] = 0.5;
            inverse[e * 8 + 2] = 0.125;
            inverse[e * 8 + 4] = (slot + 1) as f32 / 8.0;
        }
        let mut block = Routed {
            router: Router {
                gate: Linear::new(Weight::new(
                    replicated(
                        &mut device,
                        &vec![bf16::from_f32(0.); E::SIZE * Hidden::SIZE],
                    )
                    .await,
                )),
                e_score_correction_bias: replicated(&mut device, &bias).await,
                order: TopK::new(
                    replicated(&mut device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await,
                ),
            },
            experts: Experts::<Hidden> {
                // The synthetic scale products are exactly representable with zero residual.
                decode_factors: replicated(&mut device, &inverse).await,
                reciprocal: replicated(&mut device, &inverse).await,
                gate_proj: projection::<Hidden, Local>(&mut device, 1., false).await,
                up_proj: projection::<Hidden, Local>(&mut device, -2., false).await,
                down_proj: projection::<Local, Hidden>(&mut device, 1., true).await,
            },
        };
        check_mixed::<Single>(&mut device, &block, |_| None).await;
        check_mixed::<Width<2>>(&mut device, &block, |_| None).await;
        check_mixed::<Rows>(&mut device, &block, |_| None).await;
        // All eight rows choose the same experts, filling only one octet.
        check_mixed::<Width<8>>(&mut device, &block, |_| None).await;
        check_mixed::<Width<32>>(&mut device, &block, |_| None).await;
        check_mixed::<Width<64>>(&mut device, &block, |_| None).await;
        check_mixed::<Width<128>>(&mut device, &block, |_| None).await;

        // Send each row r to its own eight consecutive experts. These
        // force one to eight full projection steps. Experts 24 and 127
        // produce nonzero outputs in the respective final steps. All
        // weights stay zero outside ACTIVE.
        let mut gate = vec![bf16::from_f32(0.); E::SIZE * Hidden::SIZE];
        for e in 0..E::SIZE {
            gate[e * Hidden::SIZE + 1 + e / 8] = bf16::from_f32(2.);
        }
        block.router.gate = Linear::new(Weight::new(replicated(&mut device, &gate).await));
        block.router.e_score_correction_bias = replicated(&mut device, &[0.; E::SIZE]).await;
        check_mixed::<Width<2>>(&mut device, &block, Some).await;
        check_mixed::<Rows>(&mut device, &block, Some).await;
        check_mixed::<Width<8>>(&mut device, &block, Some).await;
        check_mixed::<Width<16>>(&mut device, &block, Some).await;
        // Exactly 64 assignments per expert, then 88 experts with 84 and
        // 40 with 20. These exercise no tail and all nine short steps.
        type Long = Width<1024>;
        check_mixed::<Long>(&mut device, &block, |r| Some(r % 16)).await;
        check_mixed::<Long>(&mut device, &block, |r| {
            Some(if r < 924 { r % 11 } else { 11 + (r - 924) % 5 })
        })
        .await;
        // Hit every expert, then send all remaining rows to the first
        // eight. The maximum group counts are 144 and 176 respectively.
        let skewed = |r| Some(if r < 16 { r } else { 0 });
        check_mixed::<Width<32>>(&mut device, &block, skewed).await;
        check_mixed::<Width<64>>(&mut device, &block, skewed).await;
        // Leave 120 groups. Experts 122 and 127 must use the short step.
        // Select group 15 twice to check distinct rows in the same expert.
        check_mixed::<Width<16>>(&mut device, &block, |r| Some(15 - r % 15)).await;
    }
}
