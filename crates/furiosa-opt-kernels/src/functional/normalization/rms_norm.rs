//! `x * w / sqrt(mean(x²) + epsilon)` per row, with FP32 statistics and one rounding.

use crate::Module;
pub(crate) use crate::primitives::reduce::SliceReduce;
use crate::tensor::Parameter;
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
pub use gain::InDm;
pub(crate) use gain::Learned;
pub(crate) use rows::{norm_parts, norm_rows};
pub(super) use spread::{Features, normalize};

mod gain;
mod kernel;
mod rows;
mod spread;

/// FP32 bits of the epsilon an [`RmsNorm`] adds when its type names none.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// BF16 rows times learned weights, divided by sqrt(mean(x²) + epsilon).
/// EPSILON stores the FP32 bit pattern in a usize const parameter.
#[derive(DeviceSend, Transfer)]
pub struct RmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    P = Parameter<m![Width], Chips>,
> {
    pub weight: P,
    pub features: PhantomData<(Width, Chips)>,
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, P> RmsNorm<Width, EPSILON, Chips, P> {
    /// Retain one learned BF16 scale per feature on the same chip mapping as the input.
    pub const fn new(weight: P) -> Self {
        Self {
            weight,
            features: PhantomData,
        }
    }

    /// Borrow the retained per-feature scale.
    pub fn weight(&self) -> &P {
        &self.weight
    }
}

/// A copy reading the same scale; written out, as device code cannot clone a `PhantomData`.
impl<Width: AxisName, const EPSILON: usize, Chips: M, P: Clone> Clone
    for RmsNorm<Width, EPSILON, Chips, P>
{
    fn clone(&self) -> Self {
        Self::new(self.weight.clone())
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M> Default
    for RmsNorm<Width, EPSILON, Chips, ()>
{
    fn default() -> Self {
        Self::new(())
    }
}

/// Rows `u` whose true values are `c s u`, `c` a positive factor of each row and `s` of each head,
/// which only a head norm takes: its norm of `u` is the true rows' with epsilon `epsilon (c s)²`.
pub struct Scaled<X>(X);

impl<X> Scaled<X> {
    pub fn new(value: X) -> Self {
        Self(value)
    }

    /// The rows `u`, for a norm that cancels their factors.
    pub fn cancel(self) -> X {
        self.0
    }
}

/// An [`RmsNorm`] of unit gain, whose checkpoint stores no weight: it multiplies by a vector of
/// ones a load places, held as `T`, so it runs the learned norm's kernel.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct UnitRmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
>(pub RmsNorm<Width, EPSILON, Chips, Parameter<m![Width], Chips, T>>);

/// The learned norm a unit norm runs.
type Unit<Width, const EPSILON: usize, Chips, T> =
    RmsNorm<Width, EPSILON, Chips, Parameter<m![Width], Chips, T>>;

impl<Width: AxisName, const EPSILON: usize, Chips: M> UnitRmsNorm<Width, EPSILON, Chips> {
    /// The norm multiplying by `ones`, which must hold one in every feature.
    pub const fn new(ones: Parameter<m![Width], Chips>) -> Self {
        Self(RmsNorm::new(ones))
    }
}

impl<I, Width: AxisName, const EPSILON: usize, Chips: M, T> crate::Module<I>
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    Unit<Width, EPSILON, Chips, T>: crate::Module<I>,
{
    type Output = <Unit<Width, EPSILON, Chips, T> as crate::Module<I>>::Output;

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        Module::forward(&self.0, device, input)
    }
}

/// Typed RMS contract with runtime epsilon, FP32 statistics and source-dtype output.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Rms<Weight, Epsilon> {
    /// Per-feature gain: a learned scale, a [`Centered`](super::Centered) offset from one, or `()`
    /// for unit gain.
    pub weight: Weight,
    /// Device-resident scalar added to the mean square.
    pub epsilon: Epsilon,
}

impl<Weight, Epsilon> Rms<Weight, Epsilon> {
    pub fn new(weight: Weight, epsilon: Epsilon) -> Self {
        Self { weight, epsilon }
    }
}

impl<D: Scalar, Source: Scalar, Width: AxisName, Count: AxisName, Chips: M + 'static>
    Module<&HbmTensor<Source, Chips, m![Count, Width]>>
    for Rms<HbmTensor<D, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>>
{
    type Output = HbmTensor<Source, Chips, m![Count, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: &HbmTensor<Source, Chips, m![Count, Width]>,
    ) -> Self::Output {
        todo!("NPU RMS normalization with FP32 statistics and source-dtype output")
    }
}

/// The epsilon of `EPSILON`'s FP32 bits, split over the `slices` whose mean squares then add up.
pub(super) const fn share<const EPSILON: usize>(slices: usize) -> f32 {
    f32::from_bits(EPSILON as u32) / slices as f32
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use crate::functional::attention::geometry::{Hidden, QueryGroups};
    use crate::functional::attention::{
        Heads,
        tests::{Head, KvHeads},
    };
    use crate::functional::normalization::{
        RowMajor,
        tests::{random, residual},
    };

    use crate::primitives::hardware::layout::{Eight, Single, Sixteen};
    use crate::tensor::live::Live;
    use crate::tests::DEVICE;
    use crate::{functional::normalization::RmsNorm, tensor::Parameter};

    type Chip = m![1];
    type Rows<Width, Count> = HbmTensor<bf16, Chip, RowMajor<Width, Count>>;

    axes![
        Quarters = 2048,
        Residual = 2048,
        Samples = 640,
        Embed = 3840,
        Tokens = 256
    ];

    /// The epsilon of the FP32 rows' norms, as FP32 bits.
    const RESIDUAL_EPSILON: usize = 1e-5_f32.to_bits() as usize;

    /// Row `row` scaled by `scale * 2^row`, so a variance shared across rows misnormalizes every
    /// row but one.
    fn values(rows: usize, width: usize, scale: f32) -> Vec<bf16> {
        (0..rows * width)
            .map(|index| {
                let (row, column) = (index / width, index % width);
                bf16::from_f32(
                    (((column * 37) % 101) as f32 / 25.0 - 2.0) * scale * (1 << row) as f32,
                )
            })
            .collect()
    }

    fn scales(width: usize) -> Vec<bf16> {
        (0..width)
            .map(|index| bf16::from_f32(((index * 13) % 29) as f32 / 24.0 - 0.6))
            .collect()
    }

    /// Each row of `weight.len()` values times its weights over the root of its FP32 mean square
    /// plus epsilon.
    fn definition(rows: &[bf16], weight: &[bf16]) -> Vec<f32> {
        rows.chunks_exact(weight.len())
            .flat_map(|row| {
                let mean =
                    row.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / weight.len() as f32;
                let inverse = 1.0 / (mean + 1e-6).sqrt();
                row.iter()
                    .zip(weight)
                    .map(move |(v, w)| v.to_f32() * inverse * w.to_f32())
            })
            .collect()
    }

    /// Every value within 2% of the definition's, or of one where that is smaller.
    fn assert_close(actual: &[bf16], expected: &[f32], width: usize, scale: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (got, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got.to_f32() - expected).abs() <= 0.02 * expected.abs().max(1.0),
                "scale {scale} row {} column {}: {} vs {expected}",
                index / width,
                index % width,
                got.to_f32(),
            );
        }
    }

    #[device(chip = 1)]
    fn normalized<Width: AxisName, Count: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<Width>,
        input: &Rows<Width, Count>,
        output: &mut Rows<Width, Count>,
    ) {
        let input: crate::functional::normalization::Spread<Width, Count> =
            input.to_dm(&mut device.tdma);
        norm.forward(&mut *device, &input)
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    /// Against the definition on the host, per row. The small scale shrinks the mean square to
    /// epsilon's order, so an epsilon added once per slice instead of once overall fails loudly.
    async fn matches_the_definition_over<Width: AxisName, Count: AxisName>() {
        let mut device = crate::tests::open(normalized.topology());
        for scale in [1.0f32, 1e-3] {
            let values = values(Count::SIZE, Width::SIZE, scale);
            let scales = scales(Width::SIZE);
            let expected = definition(&values, &scales);
            let input = HostTensor::<bf16, RowMajor<Width, Count>>::from_vec(values)
                .to_hbm::<Chip, RowMajor<Width, Count>>(&mut device.pdma)
                .await
                .unwrap();
            let norm = RmsNorm::new(Parameter::new(
                HostTensor::<bf16, m![Width]>::from_vec(scales)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ));
            let mut actual = HostTensor::<bf16, RowMajor<Width, Count>>::zero()
                .to_hbm::<Chip, RowMajor<Width, Count>>(&mut device.pdma)
                .await
                .unwrap();
            launch(normalized, (&mut device, &norm, &input, &mut actual))
                .await
                .unwrap();
            let actual = actual
                .to_host::<RowMajor<Width, Count>>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_close(&actual, &expected, Width::SIZE, scale);
        }
    }

    /// Per-row RMS normalization matches FP32 statistics when epsilon dominates the variance.
    #[tokio::test]
    async fn matches_the_definition() {
        matches_the_definition_over::<Hidden<1024>, Eight>().await;
        matches_the_definition_over::<Hidden<128>, crate::tensor::live::Rows<2>>().await;
    }

    /// Sixteen rows preserve independent statistics across all 256 feature slices.
    #[tokio::test]
    async fn sixteen_rows_match_the_definition() {
        matches_the_definition_over::<Hidden<4096>, Sixteen>().await;
        matches_the_definition_over::<Hidden<128>, Sixteen>().await;
    }

    #[device(chip = 1)]
    fn heads<Kv: AxisName, Group: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<H>,
        input: &HbmTensor<bf16, Chip, m![Sixteen, Kv, Group, H]>,
    ) -> HbmTensor<bf16, Chip, m![Sixteen, Kv, Group, H]> {
        let input: Heads<Sixteen, Kv, Group, H> = input.to_dm(&mut device.tdma);
        let gain = norm.weight.tensor.to_dm(&mut device.tdma);
        RmsNorm::<H, { super::EPSILON }, Chip, ()>::new(())
            .forward(&mut *device, (&input, &gain))
            .to_hbm(&mut device.tdma)
    }

    /// Every `H`-wide head row of `Group` heads for each of `Kv` key/value heads, in the slices a projection writes them
    /// in, against the definition on the host. Mean squares differ from row to row, and the
    /// small scale shrinks them to epsilon's order.
    async fn normalizes_each_head_of<Kv: AxisName, Group: AxisName, H: AxisName>() {
        let mut device = crate::tests::open(heads.topology());
        for scale in [1.0f32, 1e-3] {
            let values: Vec<bf16> = random(
                Sixteen::SIZE * Kv::SIZE * Group::SIZE * H::SIZE,
                0xaaaa_bbbb,
            )
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let row = index / H::SIZE;
                bf16::from_f32(value.to_f32() * scale * (1 + row % 5) as f32)
            })
            .collect();
            let scales = scales(H::SIZE);
            let expected = definition(&values, &scales);
            let input = HostTensor::<bf16, m![Sixteen, Kv, Group, H]>::from_vec(values)
                .to_hbm::<Chip, m![Sixteen, Kv, Group, H]>(&mut device.pdma)
                .await
                .unwrap();
            let norm = RmsNorm::new(Parameter::new(
                HostTensor::<bf16, m![H]>::from_vec(scales)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ));
            let actual = launch(heads, (&mut device, &norm, &input))
                .await
                .unwrap()
                .to_host::<m![Sixteen, Kv, Group, H]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_close(&actual, &expected, H::SIZE, scale);
        }
    }

    /// Head rows 256 wide under eight key/value heads, and 512 wide under one, normalize by their
    /// own statistics.
    #[tokio::test]
    async fn normalizes_each_wide_head() {
        axes![Narrow = 256, Wide = 512];
        normalizes_each_head_of::<KvHeads, QueryGroups<2>, Narrow>().await;
        normalizes_each_head_of::<Single, QueryGroups<16>, Wide>().await;
    }

    /// Query and key head rows each normalize by their own statistics.
    #[tokio::test]
    async fn normalizes_each_head() {
        normalizes_each_head_of::<KvHeads, QueryGroups<2>, Head>().await;
        normalizes_each_head_of::<KvHeads, Single, Head>().await;
    }

    #[device(chip = 1)]
    fn normalized_rows<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        device: &mut Device,
        norm: &RmsNorm<W, RESIDUAL_EPSILON>,
        input: &HbmTensor<D, Chip, m![R, W]>,
    ) -> HbmTensor<bf16, Chip, m![R, W]> {
        norm.forward(device, input)
    }

    /// Each row of `D` is normalized by its own RMS and the learned weight, as the FP64 definition
    /// rounded once to BF16; `cast` stores a value, `round` is the value it stores.
    async fn normalizes<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        cast: fn(f32) -> D,
        round: fn(f32) -> f32,
    ) {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let inputs: Vec<f32> = residual(R::SIZE, W::SIZE).into_iter().map(round).collect();
        let weight: Vec<bf16> = random(W::SIZE, 0x9e37_79b9_7f4a_7c15)
            .iter()
            .map(|v| bf16::from_f32(1.0 + v.to_f32() / 2.0))
            .collect();
        let norm = RmsNorm::<W, RESIDUAL_EPSILON>::new(Parameter::new(
            HostTensor::<bf16, m![W]>::from_vec(weight.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ));
        let input = HostTensor::<D, m![R, W]>::from_vec(
            inputs.iter().map(|v| cast(*v)).collect::<Vec<_>>(),
        )
        .to_hbm::<Chip, m![R, W]>(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(normalized_rows, (&mut device, &norm, &input))
            .await
            .unwrap()
            .to_host::<m![R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, values) in inputs.chunks_exact(W::SIZE).enumerate() {
            let mean = values.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / W::SIZE as f64;
            let inverse = 1.0 / (mean + 1e-5).sqrt();
            for (column, value) in values.iter().enumerate() {
                let expected = f64::from(*value) * inverse * f64::from(weight[column].to_f32());
                let got = f64::from(output[row * W::SIZE + column].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 1e-4,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    /// FP32 rows.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_fp32_rows_into_bf16() {
        normalizes::<f32, Residual, Quarters>(|v| v, |v| v).await;
    }

    /// BF16 rows at the two widths of a multimodal embedder.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_bf16_rows() {
        let round = |v: f32| bf16::from_f32(v).to_f32();
        normalizes::<bf16, Tokens, Samples>(bf16::from_f32, round).await;
        normalizes::<bf16, Tokens, Embed>(bf16::from_f32, round).await;
    }
}
