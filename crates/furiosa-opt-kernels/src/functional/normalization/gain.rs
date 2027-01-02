//! RMS norms whose epsilon is data: of unit gain, or of one stored as its offset from a number.

use super::{Chunk, Cluster, FeatureSlices, RmsNorm, Spread};
use crate::primitives::order::{Argument, Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::stage::VeTensorShape;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::{hbm, layout::Tile, prelude::*, scalar::F32, view};

/// The FP32 epsilon of a norm whose type does not fix it, in the first cell of a padded vector.
pub type Epsilon<P = m![1]> = HbmTensor<f32, P, m![1 # 8]>;

type Reduced = m![256];

/// A feature slice's part of every row, eight features at a time.
type RowEights<Width, R> = Packets<m![R, Width % ({ Symbol<Chunk<Width>> }) / 8], m![Width % 8]>;

/// Unit gain: the normalized features themselves.
impl<Width: AxisName, R: AxisName, P: M> RmsNorm for (&Spread<Width, R, P>, &(), &Epsilon<P>) {
    type Output = Spread<Width, R, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (rows, (), epsilon) = self;
        Chunk::<Width>::normalize(device, rows, epsilon, 1.0_f32)
    }
}

/// The gain `SHIFT + w` of weights `w` stored around zero, formed in FP32 before any rounding.
impl<Width: AxisName, R: AxisName, P: M, const SHIFT: usize> RmsNorm
    for (
        &Spread<Width, R, P>,
        &(&HbmTensor<bf16, P, m![Width]>, F32<SHIFT>),
        &Epsilon<P>,
    )
{
    type Output = Spread<Width, R, P>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        type Own<Width> = m![Width % ({ Symbol<Chunk<Width>> })];
        let (rows, (offset, _), epsilon) = self;
        let offset = contramap::<
            DmTensor<bf16, P, Cluster, FeatureSlices<Width>, Own<Width>>,
            { Transport::Tdma },
            (),
            _,
        >(device, *offset);
        let gain =
            map(
                &mut *device,
                Map::<
                    VrfTensor<f32, P, Cluster, FeatureSlices<Width>, Own<Width>>,
                    (),
                    { Tu::Sub },
                >::on(|x| x.add(const { f32::from_bits(SHIFT as u32) })),
                offset.view(),
            );
        Chunk::<Width>::normalize(device, rows, epsilon, &gain)
    }
}

/// The packets a gain multiplies in: each row's features four at a time.
type Normalized<Width, R, P> = VeTensorShape<
    P,
    Cluster,
    FeatureSlices<Width>,
    m![(R, Width % ({ Symbol<Chunk<Width>> }) / 8), Width % 8 / 4],
    m![Width % 8 % 4],
>;

impl<Width: AxisName> Chunk<Width> {
    /// `rows * gain / sqrt(mean(rows²) + epsilon)` per row with FP32 statistics and one BF16
    /// rounding; epsilon joins the whole row's mean square once, as a device operand.
    #[inline(always)]
    fn normalize<R: AxisName, P: M>(
        device: &mut Device,
        input: &Spread<Width, R, P>,
        epsilon: &Epsilon<P>,
        gain: impl Argument<Normalized<Width, R, P>>,
    ) -> Spread<Width, R, P> {
        let epsilon = contramap::<
            DmTensor<f32, P, Cluster, FeatureSlices<Width>, m![1 # 8]>,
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
                DmTensor<f32, P, Cluster, Reduced, m![R, 1 # 8]>,
                Along<Width, RowEights<Width, R>, m![R], m![1 # 8], true>,
            >::on(
                |x| x.fours().square(),
                |sum| sum.div(const { Width::SIZE as f32 }).pad(),
            ),
            input.view(),
        );
        // Every slice holds the same row scalar; each row keeps its original address.
        let variance: DmTensor<f32, P, Cluster, FeatureSlices<Width>, m![R, 1 # 8]> =
            view::relabel(variance);
        let inverse = map(
            &mut *device,
            Map::<
                VrfTensor<f32, P, Cluster, FeatureSlices<Width>, m![R, 1 # 8]>,
                Packets<m![R], m![1 # 8]>,
                { Tu::Sub },
            >::on(|square| square.first().add(&epsilon).rsqrt().pad()),
            variance.view(),
        );
        map(
            device,
            Map::<Spread<Width, R, P>, RowEights<Width, R>>::fours(|x| x.mul(&inverse).mul1(gain)),
            input.view(),
        )
    }
}

/// Rows normalized at a time: a row's inverse takes a register flit, beside that of the epsilon.
type Batch<R> = Symbol<Tile<R, 128>>;

/// Every row of `input` by its RMS and the gain `weight`, 128 rows a tile.
impl<Width: AxisName, R: AxisName, P: M, Weight> RmsNorm
    for (&HbmTensor<bf16, P, m![R, Width]>, &Weight, &Epsilon<P>)
where
    for<'r> (
        &'r Spread<Width, Tile<R, 128>, P>,
        &'r Weight,
        &'r Epsilon<P>,
    ): RmsNorm<Output = Spread<Width, Tile<R, 128>, P>>,
{
    type Output = HbmTensor<bf16, P, m![R, Width]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, epsilon) = self;
        type Batched<R, Width> = m![R / ({ Batch<R> }), { Batch<R> }, Width];
        let mut output: HbmTensor<bf16, P, Batched<R, Width>> = hbm();
        for at in 0..<m![R / ({ Batch<R> })] as M>::SIZE {
            let rows = view::relabel::<HbmTensorView<_, P, Batched<R, Width>>, _>(input.view());
            let rows = contramap::<Spread<Width, Tile<R, 128>, P>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![R / ({ Batch<R> })],
                    1,
                    m![ R / ({ Batch<R> }) = 1 # (R / ({ Batch<R> })), { Batch<R> }, Width ],
                    _,
                >(rows, at),
            );
            let normalized = super::rms_norm(&mut *device, (&rows, weight, epsilon));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    normalized.view(),
                    view::tile::<
                        m![R / ({ Batch<R> })],
                        1,
                        m![ R / ({ Batch<R> }) = 1 #{!} (R / ({ Batch<R> })), { Batch<R> }, Width ],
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
