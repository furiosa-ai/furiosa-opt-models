//! HBM operations for the H3 TeaCache probe and residual.

use super::embeddings::{Chips, Width};
use crate::Module;
use crate::ops::pointwise::abs::Abs;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::subtract::Subtract;
use crate::ops::pointwise::sum::{AbsoluteDifference, Sum, Total};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Per-chip FP32 partials for `mean(abs(current - previous))` and `mean(abs(previous))`.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Statistics;

impl<R: AxisName> Module<(&Hidden<R>, &Hidden<R>)> for Statistics {
    type Output = (Total<Chips>, Total<Chips>);

    fn forward(
        &self,
        device: &mut Device,
        (current, previous): (&Hidden<R>, &Hidden<R>),
    ) -> Self::Output {
        let distance = Sum(AbsoluteDifference).forward(&mut *device, (current, previous));
        let magnitude = Sum(Abs).forward(device, previous);
        (distance, magnitude)
    }
}

/// Hidden activations retained by the H3 transformer.
pub type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;

/// The BF16 difference used as the cached full-transformer residual.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Residual;

impl<R: AxisName> Module<(&Hidden<R>, &Hidden<R>)> for Residual {
    type Output = Hidden<R>;

    fn forward(
        &self,
        device: &mut Device,
        (current, previous): (&Hidden<R>, &Hidden<R>),
    ) -> Self::Output {
        Subtract.forward(device, (current, previous))
    }
}

/// Reapply a cached BF16 residual to the current probe.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Reuse;

impl<R: AxisName> Module<(&Hidden<R>, &Hidden<R>)> for Reuse {
    type Output = Hidden<R>;

    fn forward(
        &self,
        device: &mut Device,
        (probe, residual): (&Hidden<R>, &Hidden<R>),
    ) -> Self::Output {
        Add.forward(device, (probe, residual))
    }
}

#[cfg(test)]
mod tests {
    use super::{Chips, Hidden, Residual, Reuse, Statistics, Width};
    use crate::Module;
    use crate::ops::pointwise::sum::Total;
    use furiosa_opt_std::{prelude::*, runtime::launch};

    axes![Rows = 1];

    type Input = Hidden<Rows>;
    type Host = HostTensor<bf16, m![{ Chips }, Rows, Width]>;
    type Partials = (Total<Chips>, Total<Chips>);

    #[device(chip = 4)]
    fn operations(
        device: &mut Device,
        (current, previous): (&Input, &Input),
    ) -> (Partials, Input, Input) {
        let residual = Residual.forward(&mut *device, (current, previous));
        let reused = Reuse.forward(device, (current, &residual));
        (
            Statistics.forward(&mut *device, (current, previous)),
            residual,
            reused,
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn hbm_operations_match_independent_bf16_oracles() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(operations.topology());
        let count = Chips::SIZE * Rows::SIZE * Width::SIZE;
        let current: Vec<_> = (0..count)
            .map(|index| {
                let value = (i32::try_from(index % 31).unwrap() - 15) as f32 / 16.0;
                bf16::from_f32(value)
            })
            .collect();
        let previous: Vec<_> = (0..count)
            .map(|index| {
                let value = (i32::try_from(index % 17).unwrap() - 8) as f32 / 8.0;
                bf16::from_f32(value)
            })
            .collect();
        let current_hbm = Host::from_vec(current.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let previous_hbm = Host::from_vec(previous.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let ((distance, magnitude), residual, reused) =
            launch(operations, (&mut device, (&current_hbm, &previous_hbm)))
                .await
                .unwrap();

        let distance = distance
            .to_host::<m![{ Chips }, 1 # 8]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let magnitude = magnitude
            .to_host::<m![{ Chips }, 1 # 8]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let residual = residual
            .to_host::<m![{ Chips }, Rows, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let reused = reused
            .to_host::<m![{ Chips }, Rows, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let mut distance_sum = 0.0_f32;
        let mut magnitude_sum = 0.0_f32;
        for chip in 0..Chips::SIZE {
            let start = chip * Rows::SIZE * Width::SIZE;
            let end = start + Rows::SIZE * Width::SIZE;
            let (mut expected_distance, mut expected_magnitude) = (0.0_f32, 0.0_f32);
            for index in start..end {
                let difference = bf16::from_f32(current[index].to_f32() - previous[index].to_f32());
                assert_eq!(residual[index].to_bits(), difference.to_bits());
                assert_eq!(
                    reused[index].to_bits(),
                    bf16::from_f32(current[index].to_f32() + difference.to_f32()).to_bits()
                );
                expected_distance += difference.to_f32().abs();
                expected_magnitude += previous[index].to_f32().abs();
            }
            assert_eq!(distance[chip * 8].to_bits(), expected_distance.to_bits());
            assert_eq!(magnitude[chip * 8].to_bits(), expected_magnitude.to_bits());
            distance_sum += expected_distance;
            magnitude_sum += expected_magnitude;
        }
        assert_eq!(
            bf16::from_f32(distance_sum / count as f32).to_bits(),
            bf16::from_f32(distance.iter().step_by(8).copied().sum::<f32>() / count as f32)
                .to_bits()
        );
        assert_eq!(
            bf16::from_f32(magnitude_sum / count as f32).to_bits(),
            bf16::from_f32(magnitude.iter().step_by(8).copied().sum::<f32>() / count as f32)
                .to_bits()
        );
    }
}
