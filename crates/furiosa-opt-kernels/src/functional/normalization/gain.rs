//! Unit gain for an RMS norm whose epsilon is data.

use super::{Chunk, Cluster, FeatureSlices, RmsNorm, Spread};
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::{hbm, layout::Tile, prelude::*, view};

/// The FP32 epsilon of a norm whose type does not fix it, in the first cell of a padded vector.
pub type Epsilon<Chips = m![1]> = HbmTensor<f32, Chips, m![1 # 8]>;

type Reduced = m![256];

/// A feature slice's part of every row, eight features at a time.
type RowEights<Width, Rows> =
    Packets<m![Rows, Width % ({ Symbol<Chunk<Width>> }) / 8], m![Width % 8]>;

/// `rows / sqrt(mean(rows²) + epsilon)` per row with FP32 statistics and one BF16 rounding; epsilon
/// joins the whole row's mean square once, as a device operand.
impl<Width: AxisName, Rows: AxisName, Chips: M> RmsNorm
    for (&Spread<Width, Rows, Chips>, &(), &Epsilon<Chips>)
{
    type Output = Spread<Width, Rows, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, (), epsilon) = self;
        let epsilon = contramap::<
            DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, epsilon);
        let epsilon =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                epsilon.view(),
            );
        let variance = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<f32, Chips, Cluster, Reduced, m![Rows, 1 # 8]>,
                Along<Width, RowEights<Width, Rows>, m![Rows], m![1 # 8], true>,
            >::on(
                |x| x.fours().square(),
                |sum| sum.div(const { Width::SIZE as f32 }).pad(),
            ),
            input.view(),
        );
        // Every slice holds the same row scalar; each row keeps its original address.
        let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
            view::relabel(variance);
        let inverse = map(
            &mut *device,
            Map::<
                VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]>,
                Packets<m![Rows], m![1 # 8]>,
                { Tu::Sub },
            >::on(|square| square.first().add(&epsilon).rsqrt().pad()),
            variance.view(),
        );
        map(
            device,
            Map::<Spread<Width, Rows, Chips>, RowEights<Width, Rows>>::fours(|x| {
                x.mul(&inverse).mul1(1.0_f32)
            }),
            input.view(),
        )
    }
}

/// Rows normalized at a time: a row's inverse takes a register flit, beside that of the epsilon.
type Batch<Rows> = Symbol<Tile<Rows, 128>>;

/// Every row of `input` by its RMS and the gain `weight`, 128 rows a tile.
impl<Width: AxisName, Rows: AxisName, Chips: M, Weight> RmsNorm
    for (
        &HbmTensor<bf16, Chips, m![Rows, Width]>,
        &Weight,
        &Epsilon<Chips>,
    )
where
    for<'r> (
        &'r Spread<Width, Tile<Rows, 128>, Chips>,
        &'r Weight,
        &'r Epsilon<Chips>,
    ): RmsNorm<Output = Spread<Width, Tile<Rows, 128>, Chips>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Width]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, epsilon) = self;
        type Batched<Rows, Width> = m![Rows / ({ Batch<Rows> }), { Batch<Rows> }, Width];
        let mut output: HbmTensor<bf16, Chips, Batched<Rows, Width>> = hbm();
        for at in 0..<m![Rows / ({ Batch<Rows> })] as M>::SIZE {
            let rows =
                view::relabel::<HbmTensorView<_, Chips, Batched<Rows, Width>>, _>(input.view());
            let rows = contramap::<Spread<Width, Tile<Rows, 128>, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![Rows / ({ Batch<Rows> })],
                    1,
                    m![ Rows / ({ Batch<Rows> }) = 1 # (Rows / ({ Batch<Rows> })), { Batch<Rows> }, Width ],
                    _,
                >(rows, at),
            );
            let normalized = super::rms_norm(&mut *device, (&rows, weight, epsilon));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    normalized.view(),
                    view::tile::<
                        m![Rows / ({ Batch<Rows> })],
                        1,
                        m![ Rows / ({ Batch<Rows> }) = 1 #{!} (Rows / ({ Batch<Rows> })), { Batch<Rows> }, Width ],
                        _,
                    >(output.view_mut(), at),
                ),
            );
        }
        view::relabel(output)
    }
}

#[cfg(test)]
mod tests {
    use super::Epsilon;
    use crate::Module;
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::normalization::tests::random;
    use crate::modules::normalization::RmsNorm;
    use crate::tests::DEVICE;
    use core::marker::PhantomData;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    type Width = Hidden<1024>;
    type Row = HbmTensor<bf16, m![1], m![Width]>;

    #[device(chip = 1)]
    fn normalized(
        device: &mut Device,
        norm: &RmsNorm<Width, Epsilon, m![1], ()>,
        input: &Row,
    ) -> Row {
        norm.forward(device, input)
    }

    /// A norm adds its own epsilon to the mean square: adding the other one gives other features.
    #[tokio::test]
    async fn adds_the_epsilon_it_is_given() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(normalized.topology());
        let width = Width::SIZE;
        for (epsilon, other, scale) in [(1e-5, 1e-8, 1e-3), (1e-8, 1e-5, 1e-3), (1e-5, 1e-8, 1.0)] {
            let input: Vec<bf16> = random(width, 0x9e37_79b9_7f4a_7c15)
                .into_iter()
                .map(|v| bf16::from_f32(v.to_f32() * scale))
                .collect();
            let norm = RmsNorm {
                weight: (),
                epsilon: HostTensor::<f32, m![1 # 8]>::from_vec(vec![epsilon; 8])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                features: PhantomData,
            };
            let tensor = HostTensor::<bf16, m![Width]>::from_vec(input.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(normalized, (&mut device, &norm, &tensor))
                .await
                .unwrap()
                .to_host::<m![Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let same = |epsilon: f32| {
                let squares = input.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>();
                let inverse = 1.0 / (squares / width as f32 + epsilon).sqrt();
                let expected = input.iter().map(|v| bf16::from_f32(v.to_f32() * inverse));
                (output.iter().zip(expected))
                    .filter(|(got, want)| got.to_bits() == want.to_bits())
                    .count()
            };
            let held = same(epsilon);
            assert!(held >= width - width / 256, "{held} hold epsilon {epsilon}");
            if scale < 1.0 {
                let swapped = same(other);
                assert!(swapped <= width / 8, "{swapped} hold epsilon {other}");
            }
        }
    }
}
