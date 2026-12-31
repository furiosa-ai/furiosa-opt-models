//! Unit gain for an RMS norm whose epsilon is data.

use super::{Chunk, Cluster, FeatureSlices, RmsNorm, Spread};
use crate::primitives::order::Packets;
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::layout::Tile;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::*;

/// A learned gain stored as its offset from one: the norm multiplies by `1 + w`, summed in FP32.
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Centered<W>(pub W);

/// The FP32 epsilon of a norm whose type does not fix it, in the first cell of a padded vector.
pub type Epsilon<Chips = m![1]> = HbmTensor<f32, Chips, m![1 # 8]>;

impl<Width: AxisName, Rows: AxisName, Chips: M> RmsNorm
    for (
        &Spread<Width, Rows, Chips>,
        &Centered<HbmTensor<bf16, Chips, m![Width]>>,
        &Epsilon<Chips>,
    )
{
    type Output = Spread<Width, Rows, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, centered, epsilon) = self;
        let offset = contramap::<
            DmTensor<
                bf16,
                Chips,
                Cluster,
                FeatureSlices<Width>,
                m![Width % ({ Symbol<Chunk<Width>> })],
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, &centered.0);
        // The FP32 gain `1 + offset` of every feature, formed before any rounding.
        let gain = map(
            &mut *device,
            Map::<Features<Width, Chips>, (), { Tu::Sub }>::on(|x| x.add(1.0_f32)),
            offset.view(),
        );
        Input {
            rows: input,
            epsilon,
        }
        .normalize(device, &gain)
    }
}

/// Unit gain: the normalized features themselves.
impl<Width: AxisName, Rows: AxisName, Chips: M> RmsNorm
    for (&Spread<Width, Rows, Chips>, &(), &Epsilon<Chips>)
{
    type Output = Spread<Width, Rows, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, (), epsilon) = self;
        Input {
            rows: input,
            epsilon,
        }
        .normalize(device, 1.0_f32)
    }
}

type Reduced = m![256];

/// A feature slice's part of every row, eight features at a time.
type RowEights<Width, Rows> =
    Packets<m![Rows, Width % ({ Symbol<Chunk<Width>> }) / 8], m![Width % 8]>;

/// Per-feature FP32 operands of the normalized rows' pass.
type Features<Width, Chips> =
    VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

/// The packets a gain multiplies in: each row's features four at a time.
type Normalized<Width, Rows, Chips> = VeTensorShape<
    Chips,
    Cluster,
    FeatureSlices<Width>,
    m![(Rows, Width % ({ Symbol<Chunk<Width>> }) / 8), Width % 8 / 4],
    m![Width % 8 % 4],
>;

/// Rows normalized at a time: a row's inverse takes a register flit, beside those of the epsilon and
/// the gain.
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
        let mut output: HbmTensor<bf16, Chips, Batched<Rows, Width>> = HbmTensor::new();
        for at in 0..<m![Rows / ({ Batch<Rows> })] as M>::SIZE {
            let rows = input.view().relabel::<Chips, Batched<Rows, Width>>();
            let rows = contramap::<Spread<Width, Tile<Rows, 128>, Chips>, { Transport::Tdma }, (), _>(
                device,
                rows.tile::<m![Rows / ({ Batch<Rows> })], 1, m![
                    Rows / ({ Batch<Rows> }) = 1 # (Rows / ({ Batch<Rows> })),
                    { Batch<Rows> },
                    Width
                ]>(at),
            );
            let normalized = super::rms_norm(&mut *device, (&rows, weight, epsilon));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    normalized.view(),
                    output
                        .view_mut()
                        .tile::<m![Rows / ({ Batch<Rows> })], 1, m![
                            Rows / ({ Batch<Rows> }) = 1 #{!} (Rows / ({ Batch<Rows> })),
                            { Batch<Rows> },
                            Width
                        ]>(at),
                ),
            );
        }
        // SAFETY: the inverse of the split above.
        unsafe { output.reshape() }
    }
}

/// Rows and the epsilon that joins each one's mean square.
struct Input<'a, Width: AxisName, Rows: AxisName, Chips: M> {
    rows: &'a Spread<Width, Rows, Chips>,
    epsilon: &'a Epsilon<Chips>,
}

impl<Width: AxisName, Rows: AxisName, Chips: M> Input<'_, Width, Rows, Chips> {
    /// `rows * gain / sqrt(mean(rows²) + epsilon)` per row with FP32 statistics and one BF16
    /// rounding; epsilon joins the whole row's mean square once, as a device operand.
    #[inline(always)]
    fn normalize<Gain>(self, device: &mut Device, gain: Gain) -> Spread<Width, Rows, Chips>
    where
        Gain: IntoBranchedOperand<f32, Normalized<Width, Rows, Chips>>
            + StashTransition<Fresh, f32, { Way4 }, Next = Fresh>
            + Copy,
    {
        let Self {
            rows: input,
            epsilon,
        } = self;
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
                |x| x.narrow().square(),
                |sum| sum.div(const { Width::SIZE as f32 }).pad(),
            ),
            input.view(),
        );
        // Every slice holds the same row scalar; each row keeps its original address.
        let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
        // SAFETY: every slice the reduction joined holds the same row scalar.
        unsafe { variance.reshape() };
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
            Map::<Spread<Width, Rows, Chips>, RowEights<Width, Rows>>::on(|x| {
                x.narrow().mul(&inverse).mul1(gain).widen()
            }),
            input.view(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{Centered, Epsilon};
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
    fn centered(
        device: &mut Device,
        norm: &RmsNorm<Width, Epsilon, m![1], Centered<Row>>,
        input: &Row,
    ) -> Row {
        norm.forward(device, input)
    }

    /// `BF16(x * gain(w) / sqrt(mean(x²) + epsilon))` of every feature, in FP32.
    fn reference(
        input: &[bf16],
        offsets: &[bf16],
        gain: &dyn Fn(f32) -> f32,
        epsilon: f32,
    ) -> Vec<u16> {
        let mean = input.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / input.len() as f32;
        let inverse = 1.0 / (mean + epsilon).sqrt();
        input
            .iter()
            .zip(offsets)
            .map(|(v, w)| bf16::from_f32(v.to_f32() * inverse * gain(w.to_f32())).to_bits())
            .collect()
    }

    /// A centered norm multiplies by `1 + w` summed in FP32 and adds its own epsilon: rounding
    /// the gain to BF16 first, or adding the other epsilon, gives other features.
    #[tokio::test]
    async fn centered_gain_rounds_once() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(centered.topology());
        let width = Width::SIZE;
        let offsets = random(width, 0x2545_f491_4f6c_dd1d);
        for (epsilon, other, scale) in [(1e-5, 1e-8, 1e-3), (1e-8, 1e-5, 1e-3), (1e-5, 1e-8, 1.0)] {
            let input: Vec<bf16> = random(width, 0x9e37_79b9_7f4a_7c15)
                .into_iter()
                .map(|v| bf16::from_f32(v.to_f32() * scale))
                .collect();
            let norm = RmsNorm {
                weight: Centered(
                    HostTensor::<bf16, m![Width]>::from_vec(offsets.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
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
            let output: Vec<u16> = launch(centered, (&mut device, &norm, &tensor))
                .await
                .unwrap()
                .to_host::<m![Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
                .into_iter()
                .map(bf16::to_bits)
                .collect();
            let same = |gain: &dyn Fn(f32) -> f32, epsilon: f32| {
                let expected = reference(&input, &offsets, gain, epsilon);
                output
                    .iter()
                    .zip(expected)
                    .filter(|(a, b)| **a == *b)
                    .count()
            };
            let summed = same(&|w| 1.0 + w, epsilon);
            assert!(summed >= width - width / 256, "{summed} hold the FP32 gain");
            let rounded = same(&|w| bf16::from_f32(1.0 + w).to_f32(), epsilon);
            assert!(
                rounded <= width - width / 8,
                "{rounded} hold the rounded gain"
            );
            if scale < 1.0 {
                let swapped = same(&|w| 1.0 + w, other);
                assert!(swapped <= width / 8, "{swapped} hold epsilon {other}");
            }
        }
    }
}
