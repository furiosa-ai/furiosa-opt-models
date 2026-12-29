//! Head rows with a constant row added in FP32 before their one rounding to BF16.
//!
//! Adding one row to every key changes a query's scores by one amount, which the softmax drops.
//! Taking a large value all keys share out of them leaves the scores small enough for BF16.

use super::*;

/// A row added to head rows, each head its own features.
pub(crate) struct Center<'a, Head: AxisName, Width: AxisName, Chips: M> {
    pub offset: &'a HbmTensor<f32, Chips, m![Width]>,
    pub head: PhantomData<Head>,
}

/// The features a slice's head adds.
type Offset<C, W, Head, X> = VrfTensor<f32, X, Cluster<C, W, Head>, Groups<C, W, Head>, m![Head]>;

impl<Head: AxisName, Width: AxisName, Chips: M> Center<'_, Head, Width, Chips> {
    /// Each head of each row over its root mean square, times the `norm`'s gain, plus the offset,
    /// rounded once.
    pub(crate) fn normalized<Count: AxisName, Parameter, Epsilon, const EPSILON: usize, Rotated>(
        &self,
        device: &mut Device,
        norm: &super::super::HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>,
        input: &HbmTensor<bf16, Chips, m![Count, Width]>,
    ) -> HbmTensor<bf16, Chips, m![Count, Width]>
    where
        Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
        Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
    {
        let offset = self.staged::<Count>(&mut *device);
        let weight: DmTensor<
            f32,
            Chips,
            Cluster<Count, Width, Head>,
            Groups<Count, Width, Head>,
            m![Head],
        > = norm.weight.borrow().to_dm(&mut device.tdma);
        let weight: Offset<Count, Width, Head, Chips> = device
            .sub
            .begin(weight.view())
            .fetch::<m![Head / 8], m![Head % 8]>()
            .collect::<m![Head / 8], m![Head % 8]>()
            .to_vrf();
        let epsilon: DmTensor<
            f32,
            Chips,
            Cluster<Count, Width, Head>,
            Groups<Count, Width, Head>,
            m![1 # 8],
        > = (norm.epsilon.borrow().view())
            .pad::<m![1 # 8]>()
            .to_dm(&mut device.tdma);
        let epsilon: Scalar<Count, Width, Head, Chips> = device
            .sub
            .begin(epsilon.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let normalize = |device: &mut Device,
                         part: &Part<Count, Width, Head, Chips>,
                         output: &mut Part<Count, Width, Head, Chips>| {
            let mean: Statistic<Count, Width, Head, Chips> =
                Squares::<
                    Norm<Rows<Count, Width, Head>, Head>,
                    Head,
                    Rows<Count, Width, Head>,
                    m![1],
                    0,
                >::of(&mut device.main, part.view())
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let inverse: RowOperand<Count, Width, Head, Chips> =
                Root::<Rows<Count, Width, Head>, m![1 # 8]>::of(
                    &mut device.sub,
                    mean.view(),
                    |square| square.vector_fp_binary(FpBinaryOp::AddF, &epsilon),
                )
                .to_vrf();
            device
                .main
                .begin(part.view())
                .fetch::<m![{ Rows<Count, Width, Head> }, Head / 8], m![Head % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Rows<Count, Width, Head> }, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Rows<Count, Width, Head> }, Head / 8, Head % 8 / 4 % 2],
                    m![Head % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight)
                .vector_widen_concat::<m![{ Rows<Count, Width, Head> }, Head / 8], m![Head % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &offset)
                .vector_final()
                .cast::<bf16, m![Head % 8 # 16]>()
                .commit_trim::<m![Head % 8]>()
                .commit_view(output.view_mut());
        };
        let last = <Bs<Count, Width, Head> as M>::SIZE - 1;
        let mut output = HbmTensor::new();
        let (mut current, mut next): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        fill(&mut *device, input, 0, &mut current);
        fill(&mut *device, input, 1.min(last), &mut next);
        // An odd count's last pair normalizes the last tile twice.
        for pair in 0..(last + 2) / 2 {
            let at = 2 * pair;
            normalize(&mut *device, &current, &mut kept);
            fill(&mut *device, input, (at + 2).min(last), &mut current);
            drain(&mut *device, &kept, &mut output, at);
            normalize(&mut *device, &next, &mut held);
            fill(&mut *device, input, (at + 3).min(last), &mut next);
            drain(&mut *device, &held, &mut output, (at + 1).min(last));
        }
        output
    }

    /// Adds the offset to the rows from `FIRST` on, in place.
    pub(crate) fn add<const FIRST: usize, Count: AxisName>(
        &self,
        device: &mut Device,
        rows: &mut HbmTensor<bf16, Chips, m![Count, Width]>,
    ) {
        const {
            assert!(
                FIRST.is_multiple_of(Block::<Count, Width, Head>::SIZE),
                "the rows start at a norm tile"
            )
        };
        let offset = self.staged::<Count>(&mut *device);
        let (mut part, mut sum): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        for at in FIRST / Block::<Count, Width, Head>::SIZE..Blocks::<Count, Width, Head>::SIZE {
            fill(&mut *device, rows, at, &mut part);
            device
                .main
                .begin(part.view())
                .fetch::<m![{ Rows<Count, Width, Head> }, Head / 8], m![Head % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Rows<Count, Width, Head> }, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &offset)
                .vector_final()
                .cast::<bf16, m![Head % 8 # 16]>()
                .commit_trim::<m![Head % 8]>()
                .commit_view(sum.view_mut());
            drain(&mut *device, &sum, rows, at);
        }
    }

    fn staged<Count: AxisName>(&self, device: &mut Device) -> Offset<Count, Width, Head, Chips> {
        // SAFETY: a row is its heads in order.
        let offset = unsafe {
            self.offset
                .view()
                .reshape::<Chips, m![{ H<Width, Head> }, Head]>()
        };
        let offset: DmTensor<
            f32,
            Chips,
            Cluster<Count, Width, Head>,
            Groups<Count, Width, Head>,
            m![Head],
        > = offset.to_dm(&mut device.tdma);
        device
            .sub
            .begin(offset.view())
            .fetch::<m![Head / 8], m![Head % 8]>()
            .collect::<m![Head / 8], m![Head % 8]>()
            .to_vrf()
    }
}

/// Reads norm tile `at` of the rows.
fn fill<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chips, m![Count, Width]>,
    at: usize,
    part: &mut Part<Count, Width, Head, Chips>,
) {
    // SAFETY: the tiles split the rows in order and a row is its heads in order.
    unsafe { rows.view().reshape::<Chips, Blocked<Count, Width, Head>>() }
        .tile::<m![{ Bs<Count, Width, Head> }], 1, m![
            { Bs<Count, Width, Head> } = 1 # ({ Bs<Count, Width, Head> }),
            { B<Count, Width, Head> },
            { H<Width, Head> },
            Head
        ]>(at)
        .to_dm_view(&mut device.tdma, part.view_mut());
}

/// Writes norm tile `at` of the rows.
fn drain<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    part: &Part<Count, Width, Head, Chips>,
    rows: &mut HbmTensor<bf16, Chips, m![Count, Width]>,
    at: usize,
) {
    part.view().to_hbm_view(
        &mut device.tdma,
        // SAFETY: the tiles split the rows in order and a row is its heads in order.
        unsafe {
            rows.view_mut()
                .reshape::<Chips, Blocked<Count, Width, Head>>()
        }
        .tile::<m![{ Bs<Count, Width, Head> }], 1, m![
            { Bs<Count, Width, Head> } = 1 #{!} ({ Bs<Count, Width, Head> }),
            { B<Count, Width, Head> },
            { H<Width, Head> },
            Head
        ]>(at),
    );
}

#[cfg(test)]
mod tests {
    use super::super::super::HeadNorm;
    use super::Center;
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;
    use std::marker::PhantomData;

    axes![Head = 128, Width = 1536, Count = 3072];

    /// The first row the offset is added to in place.
    const FIRST: usize = 2048;

    type Rows = HbmTensor<bf16, m![1], m![Count, Width]>;

    /// The normalized rows plus the offset, and the same with it added again to the last rows.
    #[device(chip = 1)]
    fn centered(
        device: &mut Device,
        norm: &HeadNorm<Head>,
        offset: &HbmTensor<f32, m![1], m![Width]>,
        input: &Rows,
    ) -> (Rows, Rows) {
        let center = Center::<Head, Width, m![1]> {
            offset,
            head: PhantomData,
        };
        let normalized = center.normalized(&mut *device, norm, input);
        let mut again = center.normalized(&mut *device, norm, input);
        center.add::<FIRST, Count>(device, &mut again);
        (normalized, again)
    }

    /// Each head has its own offset, near what one of its features holds on every row: the small
    /// rest is that of the FP64 definition, not of a value rounded before the offset.
    #[tokio::test(flavor = "current_thread")]
    async fn adds_each_heads_offset_before_rounding() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let gain: Vec<f32> = (0..Head::SIZE)
            .map(|at| {
                if at == 5 {
                    48.5
                } else {
                    1.0 + at as f32 / 64.0
                }
            })
            .collect();
        let sign = |head: usize| if head.is_multiple_of(3) { 1.0 } else { -1.0 };
        let mut input = random(Count::SIZE * Width::SIZE, 0x2545_f491_4f6c_dd1d);
        for (at, head) in input.chunks_exact_mut(Head::SIZE).enumerate() {
            head[5] = bf16::from_f32(sign(at % (Width::SIZE / Head::SIZE)) * 64.0);
        }
        let offset: Vec<f32> = (0..Width::SIZE)
            .map(|at| match (at / Head::SIZE, at % Head::SIZE) {
                (head, 5) => -sign(head) * (Head::SIZE as f32).sqrt() * gain[5],
                (head, 9) => head as f32,
                _ => 0.0,
            })
            .collect();
        let norm = HeadNorm {
            weight: HostTensor::<f32, m![Head]>::from_vec(gain.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            epsilon: HostTensor::<f32, m![1]>::from_vec(vec![1e-6])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            head: PhantomData,
        };
        let on_device = HostTensor::<f32, m![Width]>::from_vec(offset.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let source: Rows = HostTensor::<bf16, m![Count, Width]>::from_vec(input.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let (normalized, added) = launch(centered, (&mut device, &norm, &on_device, &source))
            .await
            .unwrap();
        let mut read = Vec::new();
        for rows in [normalized, added] {
            let host = rows.to_host::<m![Count, Width]>(&mut device.pdma).await;
            read.push(host.unwrap().into_vec());
        }
        for (at, values) in input.chunks_exact(Head::SIZE).enumerate() {
            let squares = values.iter().map(|value| f64::from(value.to_f32()).powi(2));
            let inverse = 1.0 / (squares.sum::<f64>() / Head::SIZE as f64 + 1e-6).sqrt();
            for (feature, value) in values.iter().enumerate() {
                let place = at * Head::SIZE + feature;
                let offset = f64::from(offset[place % Width::SIZE]);
                let value = f64::from(value.to_f32());
                let moved = if place / Width::SIZE < FIRST {
                    0.0
                } else {
                    offset
                };
                let once = value * inverse * f64::from(gain[feature]) + offset;
                for (kind, expected) in [once, once + moved].into_iter().enumerate() {
                    let got = f64::from(read[kind][place].to_f32());
                    assert!(
                        (got - expected).abs() <= (once.abs() + expected.abs()) / 200.0 + 2e-3,
                        "output {kind} row {} feature {}: {got} vs {expected}",
                        place / Width::SIZE,
                        place % Width::SIZE
                    );
                }
            }
        }
    }
}
