//! K-grouped BF16 coefficients and row projections whose Linear retains them.

use core::borrow::Borrow;
use core::marker::PhantomData;

use super::Linear;
use crate::Module;
use crate::tensor::Parameter;
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::memory::{Dram, Memory, Transfer};
use furiosa_opt_std::prelude::*;

const OUTPUT_BLOCK: usize = 32;

/// Coefficients grouped as 32 outputs by one K group of the 256-row tile.
pub type Layout<In, Out> = m![
    Out / { OUTPUT_BLOCK },
    In / ({ Symbol<Chunk<In, Out>> }),
    Out % { OUTPUT_BLOCK },
    In % ({ Symbol<Chunk<In, Out>> })
];

/// Features of one K group in the packed 256-row projection's weight.
#[derive(Clone, Debug)]
pub struct Chunk<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for Chunk<In, Out> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize =
        In::SIZE / crate::ops::linear::tiling::RowConfig::new(In::SIZE, Out::SIZE, 256).parts;
}

/// BF16 coefficients packed by output block and K group, held in memory `Space`.
#[derive(DeviceSend, Transfer)]
pub struct Grouped<In: AxisName, Out: AxisName, Chips: M + 'static = m![1], Space: Memory = Dram> {
    pub weight: Space::Tensor<bf16, Chips, Layout<In, Out>>,
    pub shape: PhantomData<fn() -> (In, Out, Chips)>,
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, Space: Memory>
    Grouped<In, Out, Chips, Space>
{
    /// Retain an already packed matrix without copying it.
    pub fn new(
        weight: Parameter<Layout<In, Out>, Chips, Space::Tensor<bf16, Chips, Layout<In, Out>>>,
    ) -> Self {
        Self {
            weight: weight.into_tensor(),
            shape: PhantomData,
        }
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, Space: Memory> Grouped<In, Out, Chips, Space>
where
    Space::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    /// The packed coefficients of this projection.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, Layout<In, Out>> {
        self.weight.borrow()
    }
}

impl<'x, 'o, In: AxisName, Out: AxisName, R: AxisName, Chips: M + 'static, Space: Memory>
    Module<(
        &'x HbmTensor<bf16, Chips, m![R, In]>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, Space>>
where
    Space::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, In]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) {
        let weight = super::rows::grouped::Packed(self.affine.weight.tensor());
        super::rows::LiveProjection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .forward(device, (input, &mut super::rows::grouped::Output(output)));
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M + 'static, Space: Memory>
    Module<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, Space>>
where
    Space::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

/// Project a checked prefix into caller-owned storage. The grouped coefficient layout always
/// uses 256-row blocks; a different block size fails at compilation. Rows outside the returned
/// interval are untouched, and an empty prefix issues no row or coefficient transfer.
impl<
    'x,
    'r,
    'o,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    B: AxisName,
    Chips: M + 'static,
    Space: Memory,
>
    Module<(
        &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, Space>>
where
    Space::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) -> Live<(), R> {
        const {
            assert!(B::SIZE == 256, "grouped prefixes use 256-row blocks");
            assert!(R::SIZE.is_multiple_of(256));
        }
        let weight = super::rows::grouped::Packed(self.affine.weight.tensor());
        super::rows::LiveProjection::<In, Out, R, Chips, (), bf16, _>::new(&weight, &())
            .prefix::<bf16, _, _, _, _, B>(
                device,
                *input.value(),
                input.with(()),
                &mut super::rows::grouped::Output(output),
            );
        input.interval()
    }
}

/// Allocate the usual row envelope and initialize only its checked work prefix. The owned result
/// carries that interval; allocation rows outside it are not initialized or exposed as work.
impl<
    'x,
    'r,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    B: AxisName,
    Chips: M + 'static,
    Space: Memory,
> Module<&'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, Space>>
where
    Space::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, Out]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
    ) -> Live<HbmTensor<bf16, Chips, m![R, Out]>, R> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output)).with(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
    use crate::tensor::Parameter;
    use crate::tensor::live::Rows;

    type In = Hidden<128>;
    type Out = ProjectionWidth<2048>;
    type R = Rows<768>;

    fn pack<In: AxisName, Out: AxisName, Chips: M>(
        host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
    ) -> HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]> {
        let packed = Tensor::<bf16, m![{ Chips }, { m![Out, In] }]>::from_vec(host.into_vec())
            .transpose::<m![{ Chips }, { Layout<In, Out> }]>(false)
            .into_vec();
        HostTensor::from_vec(packed)
    }

    #[device(chip = 1)]
    fn project(
        device: &mut Device,
        grouped: &Linear<In, Out, m![1], Grouped<In, Out>>,
        input: &HbmTensor<bf16, m![1], m![R, In]>,
    ) -> HbmTensor<bf16, m![1], m![R, Out]> {
        grouped.forward(device, input)
    }

    /// Exact dyadic inputs make every FP32 sum exact, leaving only BF16 rounding.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_against_fp64_dot_products() {
        use furiosa_opt_std::runtime::launch;

        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(project.topology());
        type In = Hidden<128>;
        type Out = ProjectionWidth<2048>;
        type R = Rows<768>;
        let weight: Vec<bf16> = (0..In::SIZE * Out::SIZE)
            .map(|i| bf16::from_f32(((i * 17 % 63) as f32 - 31.0) / 32.0))
            .collect();
        let rows: Vec<bf16> = (0..R::SIZE * In::SIZE)
            .map(|i| bf16::from_f32(((i * 23 % 61) as f32 - 30.0) / 32.0))
            .collect();
        let packed = pack::<In, Out, m![1]>(HostTensor::from_vec(weight.clone()));
        let grouped = Linear::new(Parameter::new(Grouped::new(Parameter::new(
            packed
                .to_hbm::<m![1], Layout<In, Out>>(&mut device.pdma)
                .await
                .unwrap(),
        ))));
        let input = HostTensor::<bf16, m![R, In]>::from_vec(rows.clone())
            .to_hbm::<m![1], m![R, In]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project, (&mut device, &grouped, &input))
            .await
            .unwrap()
            .to_host::<m![R, Out]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in [0, 255, 256, 511, 512, 767] {
            for column in 0..Out::SIZE {
                let expected: f64 = rows[row * In::SIZE..][..In::SIZE]
                    .iter()
                    .zip(&weight[column * In::SIZE..][..In::SIZE])
                    .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                    .sum();
                assert_eq!(
                    output[row * Out::SIZE + column].to_bits(),
                    bf16::from_f32(expected as f32).to_bits(),
                    "row {row}, column {column}"
                );
            }
        }
    }
}

#[cfg(test)]
mod prefix_tests {
    //! Checked runtime prefixes across strict loading, borrowed storage and public grouped Ops.

    use super::{Grouped, Layout};
    use crate::Module;
    use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
    use crate::ops::linear::Linear;
    use crate::tensor::Parameter;
    use crate::tensor::live::{BlockPrefix, Live, Rows};
    use crate::tensor::memory::Dram;
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    type R = Rows<2048>;
    type B = Rows<256>;
    type In = Hidden<128>;
    type Out = ProjectionWidth<2048>;
    type Input = HbmTensor<bf16, m![1], m![R, In]>;
    type Output = HbmTensor<bf16, m![1], m![R, Out]>;
    type Owned = Linear<In, Out, m![1], Grouped<In, Out>>;
    type Borrowed<'a> = Linear<In, Out, m![1], Grouped<In, Out, m![1], &'a Dram>>;

    type FullIn = Hidden<5376>;
    type FullOut = ProjectionWidth<28672>;
    type FullRows = Rows<10496>;
    type FullInput = HbmTensor<bf16, m![1], m![FullRows, FullIn]>;
    type FullOutput = HbmTensor<bf16, m![1], m![FullRows, FullOut]>;
    type FullProjection = Linear<FullIn, FullOut, m![1], Grouped<FullIn, FullOut>>;

    const SENTINEL: f32 = 13.0;
    const POISON: u16 = 0x7fc1;
    const INPUT_PERIOD: usize = 29;
    const OUTPUT_PERIOD: usize = 31;

    #[device(chip = 1)]
    fn into(
        device: &mut Device,
        module: &Borrowed<'_>,
        input: &Input,
        blocks: &Value<m![1]>,
        output: &mut Output,
    ) {
        let prefix = BlockPrefix::<(), R, B>::read(blocks).with(input);
        let _: Live<(), R> = module.forward(device, (&prefix, output));
    }

    #[device(chip = 1)]
    fn owned(device: &mut Device, module: &Owned, input: &Input, blocks: &Value<m![1]>) -> Output {
        let prefix = BlockPrefix::<(), R, B>::read(blocks).with(input);
        let result: Live<Output, R> = module.forward(device, &prefix);
        result.into_value()
    }

    #[device(chip = 1)]
    fn full_prefix(
        device: &mut Device,
        module: &FullProjection,
        input: &FullInput,
        blocks: &Value<m![1]>,
        output: &mut FullOutput,
    ) {
        let prefix = BlockPrefix::<(), FullRows, B>::read(blocks).with(input);
        module.forward(device, (&prefix, output));
    }

    #[device(chip = 1)]
    fn full_fixed(device: &mut Device, module: &FullProjection, input: &FullInput) -> FullOutput {
        module.forward(device, input)
    }

    fn coefficient(column: usize, k: usize) -> bf16 {
        bf16::from_f32(((column * 17 + k * 3) % OUTPUT_PERIOD) as f32 / 16.0 - 15.0 / 16.0)
    }

    fn input(row: usize, k: usize) -> bf16 {
        bf16::from_f32(((row * 11 + k * 5) % INPUT_PERIOD) as f32 / 16.0 - 14.0 / 16.0)
    }

    /// Compute independent FP64 dot products for every distinct row/column class. Periods coprime
    /// to the tile and pass widths keep permutation mistakes observable without repeating the same
    /// FP64 dot millions of times. Dyadic products and these small sums are exactly representable
    /// in FP32, so the final BF16 bits are the complete numerical oracle.
    fn reference() -> Vec<bf16> {
        (0..INPUT_PERIOD * OUTPUT_PERIOD)
            .map(|index| {
                let (row, column) = (index / OUTPUT_PERIOD, index % OUTPUT_PERIOD);
                let dot = (0..In::SIZE)
                    .map(|k| {
                        f64::from(input(row, k).to_f32())
                            * f64::from(coefficient(column, k).to_f32())
                    })
                    .sum::<f64>();
                bf16::from_f32(dot as f32)
            })
            .collect()
    }

    fn check(values: &[bf16], rows: usize, tail: bool, reference: &[bf16]) {
        let allocated = if tail { R::SIZE } else { rows };
        assert_eq!(values.len(), allocated * Out::SIZE);
        for row in 0..allocated {
            for column in 0..Out::SIZE {
                let expected = if row < rows {
                    reference[(row % INPUT_PERIOD) * OUTPUT_PERIOD + column % OUTPUT_PERIOD]
                } else {
                    bf16::from_f32(SENTINEL)
                };
                assert_eq!(
                    values[row * Out::SIZE + column].to_bits(),
                    expected.to_bits(),
                    "row {row}, column {column}, work {rows}"
                );
            }
        }
    }

    /// Refuse invalid work before preparing transport or launching a projection.
    #[test]
    fn grouped_work_refuses_unaligned_or_oversized_prefixes() {
        for rows in [1, 255, 257, R::SIZE + B::SIZE] {
            assert!(
                BlockPrefix::<(), R, B>::try_over(rows).is_none(),
                "rows {rows}"
            );
        }
        for rows in [0, B::SIZE, R::SIZE] {
            let prefix = BlockPrefix::<(), R, B>::try_over(rows).unwrap();
            assert_eq!(prefix.blocks() * B::SIZE, rows);
        }
    }

    /// Check a 5376 -> 28672 runtime prefix against the static grouped projection.
    /// Empty, odd and even work also preserve destination tails.
    #[tokio::test(flavor = "current_thread")]
    async fn full_width_prefix_matches_the_static_grouped_projection() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let canonical = Tensor::<bf16, m![FullOut, FullIn]>::from_vec(
            (0..FullOut::SIZE * FullIn::SIZE)
                .map(|at| coefficient(at / FullIn::SIZE, at % FullIn::SIZE)),
        );
        let packed = canonical
            .transpose::<Layout<FullIn, FullOut>>(false)
            .into_vec();
        let weight = Grouped::new(Parameter::new(
            HostTensor::<bf16, Layout<FullIn, FullOut>>::from_vec(packed)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ));
        let model = FullProjection::new(Parameter::new(weight));
        for rows in [0, 256, 512, 9472, 9728, 9984] {
            let source: FullInput = HostTensor::<bf16, m![FullRows, FullIn]>::from_vec(
                (0..FullRows::SIZE * FullIn::SIZE).map(|at| {
                    if at / FullIn::SIZE < rows {
                        input(at / FullIn::SIZE, at % FullIn::SIZE)
                    } else {
                        bf16::from_bits(POISON)
                    }
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let count: Value<m![1]> = HostTensor::<i32, m![1]>::from_vec([rows as i32 / 256])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mut destination: FullOutput = HostTensor::<bf16, m![FullRows, FullOut]>::from_vec(
                std::iter::repeat_n(bf16::from_f32(SENTINEL), FullRows::SIZE * FullOut::SIZE),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            launch(
                full_prefix,
                (&mut device, &model, &source, &count, &mut destination),
            )
            .await
            .unwrap();
            let actual = destination
                .to_host::<m![FullRows, FullOut]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            if rows > 0 {
                let expected = launch(full_fixed, (&mut device, &model, &source))
                    .await
                    .unwrap()
                    .to_host::<m![FullRows, FullOut]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                for at in 0..rows * FullOut::SIZE {
                    assert_eq!(
                        actual[at].to_bits(),
                        expected[at].to_bits(),
                        "work {rows}, element {at}"
                    );
                }
            }
            assert!(
                actual[rows * FullOut::SIZE..]
                    .iter()
                    .all(|value| value.to_bits() == bf16::from_f32(SENTINEL).to_bits()),
                "work {rows}: allocation tail changed"
            );
        }
    }
}
