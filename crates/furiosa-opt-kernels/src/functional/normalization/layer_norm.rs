//! `(x - mean(x)) / sqrt(var(x) + epsilon) * w + b` per row.

use super::{Lines, Operand, Tile, TilePart, TileParts, TileRows};
use crate::Module;

use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Map, Monoid, Reduce, Transport, contramap, map, reduce};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// FP32 bits of the epsilon a [`LayerNorm`] adds when its type names none, `torch.nn.LayerNorm`'s.
pub(crate) const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// Per-row mean/variance normalization, then the checkpoint's `weight` scale and `bias`; `EPSILON`
/// holds epsilon's FP32 bits, which a load places in the `Epsilon` leaf.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct LayerNorm<Weight, Epsilon, const EPSILON: usize = { self::EPSILON }> {
    /// Learned scale per feature.
    pub weight: Weight,
    /// Learned offset per feature.
    pub bias: Weight,
    /// Scalar added to the variance before taking its square root.
    pub epsilon: Epsilon,
}

impl<Weight, Epsilon, const EPSILON: usize> LayerNorm<Weight, Epsilon, EPSILON> {
    pub fn new(weight: Weight, bias: Weight, epsilon: Epsilon) -> Self {
        Self {
            weight,
            bias,
            epsilon,
        }
    }
}

impl<Width: AxisName, Rows: AxisName, const EPSILON: usize>
    Module<&HbmTensor<f32, m![1], m![Rows, Width]>>
    for LayerNorm<HbmTensor<f32, m![1], m![Width]>, HbmTensor<f32, m![1], m![1]>, EPSILON>
{
    type Output = HbmTensor<f32, m![1], m![Rows, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![Rows, Width]>) -> Self::Output {
        todo!("NPU layer normalization of FP32 rows with FP32 parameters")
    }
}

/// The FP32 vectors of the features the normalizing pass keeps in its registers: weight and bias.
const VECTORS: usize = 2;

/// The owned norm runs as its borrowed view.
impl<D, W: AxisName, R: AxisName, Chips: M, const EPSILON: usize>
    Module<&HbmTensor<D, Chips, m![R, W]>>
    for LayerNorm<HbmTensor<bf16, Chips, m![W]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, m![R, W]>) -> Self::Output {
        let view: LayerNorm<_, _, EPSILON> =
            LayerNorm::new(&self.weight, &self.bias, &self.epsilon);
        view.forward(device, input)
    }
}

/// Rows of `D` as `bf16((x - mean) / sqrt(var + eps) * w + b)`, the variance of the centered rows,
/// FP32 inside, tile `t` computing while `t + 1` arrives and `t - 1` is stored.
impl<'w, D, W: AxisName, R: AxisName, Chips: M, const EPSILON: usize>
    Module<&HbmTensor<D, Chips, m![R, W]>>
    for LayerNorm<&'w HbmTensor<bf16, Chips, m![W]>, &'w HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, m![R, W]>) -> Self::Output {
        type T<W> = Symbol<TileRows<W, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<W, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<W, VECTORS>::SIZE
        };
        let feature = |device: &mut Device, vector: &HbmTensor<bf16, Chips, m![W]>| {
            let in_dm = contramap::<Tile<bf16, R, W, VECTORS, Chips>, { Transport::Tdma }, (), _>(
                device,
                vector.view(),
            );
            contramap::<Operand<f32, R, W, VECTORS, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                in_dm.view(),
            )
        };
        let (weight, bias) = (feature(device, self.weight), feature(device, self.bias));
        let epsilon =
            contramap::<Tile<f32, R, W, VECTORS, Chips, m![1 # 8]>, { Transport::Tdma }, (), _>(
                device,
                self.epsilon.view().pad::<m![1 # 8]>(),
            );
        type Statistics<R, W, Chips> = Operand<f32, R, W, VECTORS, Chips, m![1 # 8]>;
        let epsilon = contramap::<Statistics<R, W, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            epsilon.view(),
        );
        let to_dm = |device: &mut Device, at: usize, tile: &mut Tile<D, R, W, VECTORS, Chips>| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (input
                .view()
                .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at), tile.view_mut()));
        };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, W, VECTORS, Chips>,
                         at: usize| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (tile.view(), output
                    .view_mut()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 #{!} (R / ({ T<W> })), R % ({ T<W> }), W]>(at)));
        };
        type Statistic<R, W, Chips> = DmTensor<
            f32,
            Chips,
            m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
            m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
            m![1 # 8],
        >;
        type Eights<W> = Packets<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>;
        type Total<W> = Along<W, Eights<W>, m![1], m![1 # 8], Everywhere>;
        let standardize =
            |device: &mut Device,
             rows: &Tile<D, R, W, VECTORS, Chips>,
             normalized: &mut Tile<bf16, R, W, VECTORS, Chips>| {
                // SAFETY: every slice of a row holds the same statistic.
                let agree =
                    |sums: Statistic<R, W, Chips>| -> Tile<f32, R, W, VECTORS, Chips, m![1 # 8]> {
                        unsafe { sums.reshape() }
                    };
                let total = reduce(
                    &mut *device,
                    Reduce::<{ Monoid::Sum }, Statistic<R, W, Chips>, Total<W>>::on(
                        |x| x.narrow(),
                        |sum| sum.div(const { W::SIZE as f32 }).pad(),
                    ),
                    rows.view(),
                );
                let total = agree(total);
                let mean =
                    contramap::<Statistics<R, W, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
                        &mut *device,
                        total.view(),
                    );
                let spread = reduce(
                    &mut *device,
                    Reduce::<{ Monoid::Sum }, Statistic<R, W, Chips>, Total<W>>::on(
                        |x| x.narrow().sub(&mean).square(),
                        |sum| sum.div(const { W::SIZE as f32 }).pad(),
                    ),
                    rows.view(),
                );
                let spread = agree(spread);
                let inverse = map(
                    &mut *device,
                    Map::<Statistics<R, W, Chips>, Packets<m![1], m![1 # 8]>, { Tu::Sub }>::on(
                        |x| x.first().add(&epsilon).rsqrt().pad(),
                    ),
                    spread.view(),
                );
                map(
                    device,
                    Map::<Tile<bf16, R, W, VECTORS, Chips>, Eights<W>>::on(|x| {
                        x.narrow()
                            .sub(&mean)
                            .mul(&inverse)
                            .mul1(&weight)
                            .widen()
                            .plus(&bias)
                    }),
                    (rows.view(), normalized.view_mut()),
                );
            };
        let (mut first, mut second): (
            Tile<D, R, W, VECTORS, Chips>,
            Tile<D, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Tile<bf16, R, W, VECTORS, Chips>,
            Tile<bf16, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        to_dm(&mut *device, 0, &mut first);
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE > 1 } {
            to_dm(&mut *device, 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            standardize(&mut *device, &first, &mut kept);
            to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            standardize(&mut *device, &second, &mut held);
            to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE % 2 == 1 } {
            standardize(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use super::LayerNorm;
    use crate::Module;
    use crate::functional::normalization::tests::{random, residual};
    use crate::tensor::Chip;
    use crate::tests::DEVICE;

    axes![Width = 2048, Wide = 6912, Count = 2048, Rows = 256];

    type Standard<W> = LayerNorm<HbmTensor<bf16, Chip, m![W]>, HbmTensor<f32, Chip, m![1]>>;

    #[device(chip = 1)]
    fn standardized<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        device: &mut Device,
        norm: &Standard<W>,
        input: &HbmTensor<D, Chip, m![R, W]>,
    ) -> HbmTensor<bf16, Chip, m![R, W]> {
        norm.forward(device, input)
    }

    /// Each row of `D`, its mean far from zero, is standardized, scaled and shifted, as the FP64
    /// definition rounded once to BF16.
    async fn standardizes<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        cast: fn(f32) -> D,
        round: fn(f32) -> f32,
    ) {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let values: Vec<f32> = residual(R::SIZE, W::SIZE)
            .iter()
            .enumerate()
            .map(|(index, v)| round(v + (index / W::SIZE % 13) as f32 - 6.0))
            .collect();
        let feature = |seed: u64, offset: f32| -> Vec<bf16> {
            random(W::SIZE, seed)
                .iter()
                .map(|v| bf16::from_f32(offset + v.to_f32() / 2.0))
                .collect()
        };
        let (weight, bias) = (
            feature(0x9e37_79b9_7f4a_7c15, 1.0),
            feature(0x1405_7b7e_f767_814f, 0.0),
        );
        let upload = async |device: &mut Device, values: &[bf16]| {
            HostTensor::<bf16, m![W]>::from_vec(values.to_vec())
                .to_hbm::<Chip, m![W]>(&mut device.pdma)
                .await
                .unwrap()
        };
        let norm = LayerNorm::new(
            upload(&mut device, &weight).await,
            upload(&mut device, &bias).await,
            HostTensor::<f32, m![1]>::from_vec(vec![1e-5])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let input = HostTensor::<D, m![R, W]>::from_vec(
            values.iter().map(|v| cast(*v)).collect::<Vec<_>>(),
        )
        .to_hbm::<Chip, m![R, W]>(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(standardized, (&mut device, &norm, &input))
            .await
            .unwrap()
            .to_host::<m![R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, values) in values.chunks_exact(W::SIZE).enumerate() {
            let values: Vec<f64> = values.iter().map(|v| f64::from(*v)).collect();
            let mean = values.iter().sum::<f64>() / W::SIZE as f64;
            let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / W::SIZE as f64;
            let inverse = 1.0 / (variance + 1e-5).sqrt();
            for (column, value) in values.iter().enumerate() {
                let expected = (value - mean) * inverse * f64::from(weight[column].to_f32())
                    + f64::from(bias[column].to_f32());
                let got = f64::from(output[row * W::SIZE + column].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 1e-3,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    /// FP32 rows, a quarter of a row a slice.
    #[tokio::test(flavor = "current_thread")]
    async fn standardizes_fp32_rows_into_bf16() {
        standardizes::<f32, Count, Width>(|v| v, |v| v).await;
    }

    /// BF16 rows too wide for a quarter of a row's weight and bias in the registers.
    #[tokio::test(flavor = "current_thread")]
    async fn standardizes_wide_bf16_rows() {
        standardizes::<bf16, Rows, Wide>(bf16::from_f32, |v| bf16::from_f32(v).to_f32()).await;
    }
}
