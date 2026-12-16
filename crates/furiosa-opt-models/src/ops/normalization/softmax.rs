//! The softmax of each row over HBM rows: `exp(x - max) / sum(exp(x - max))`, FP32 inside, rounded
//! once to BF16.
//!
//! - It moves rows in the tiles of [`super::layer_norm`]: a row spans a group of slices, each slice
//!   one contiguous part of it, and tile `t` computes while `t + 1` arrives and `t - 1` is stored.
//! - Three passes over a tile: each row's maximum, its sum of exponentials less the maximum, then
//!   every exponential times the inverse of the sum.

use super::{Lines, Tile, TilePart, TileParts, TileRows};
use crate::Op;
use furiosa_opt_std::prelude::*;

/// Row softmax over the last axis.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Softmax;

/// The softmax keeps no feature vectors in its registers.
const VECTORS: usize = 0;

/// Rows of `D` as `bf16(exp(x - max) / sum(exp(x - max)))`, FP32 inside.
impl<D, W: AxisName, R: AxisName, Chips: M> Op<&HbmTensor<D, Chips, m![R, W]>> for Softmax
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
        let to_dm = |device: &mut Device, at: usize, tile: &mut Tile<D, R, W, VECTORS, Chips>| {
            input
                .view()
                .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at)
                .to_dm_view(&mut device.tdma, tile.view_mut());
        };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, W, VECTORS, Chips>,
                         at: usize| {
            tile.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 #{!} (R / ({ T<W> })), R % ({ T<W> }), W]>(at),
            );
        };
        type Statistic<R, W, Chips> = DmTensor<
            f32,
            Chips,
            m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
            m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
            m![1 # 8],
        >;
        let normalize =
            |device: &mut Device,
             rows: &Tile<D, R, W, VECTORS, Chips>,
             normalized: &mut Tile<bf16, R, W, VECTORS, Chips>| {
                // SAFETY: every slice of a row holds the same statistic.
                let agree =
                    |values: Statistic<R, W, Chips>| -> Tile<f32, R, W, VECTORS, Chips, m![1 # 8]> {
                        unsafe { values.reshape() }
                    };
                let maximum: Statistic<R, W, Chips> = device
                    .main
                    .begin(rows.view())
                    .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
                    .vector_intra_slice_reduce::<W, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<
                        m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
                        m![1],
                    >(InterSliceReduceOpF32::Max)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let maximum = agree(maximum);
                let maximum = device
                    .sub
                    .begin(maximum.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf::<m![1 # 8]>();
                let total: Statistic<R, W, Chips> = device
                    .main
                    .begin(rows.view())
                    .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, &maximum)
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_intra_slice_reduce::<W, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<
                        m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
                        m![1],
                    >(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let total = agree(total);
                let inverse = device
                    .sub
                    .begin(total.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .to_vrf::<m![1 # 8]>();
                device
                    .main
                    .begin(rows.view())
                    .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, &maximum)
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
                    .vector_widen_concat::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                    .vector_final()
                    .cast::<bf16, m![W % 8 # 16]>()
                    .commit_trim::<m![W % 8]>()
                    .commit_view(normalized.view_mut());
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
            normalize(&mut *device, &first, &mut kept);
            to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            normalize(&mut *device, &second, &mut held);
            to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE % 2 == 1 } {
            normalize(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use super::Softmax;
    use crate::Op;
    use crate::ops::normalization::tests::random;
    use crate::tensor::parallel::Chip;
    use crate::tests::DEVICE;

    axes![Keys = 512, Rows = 512];

    #[device(chip = 1)]
    fn normalized(
        device: &mut Device,
        input: &HbmTensor<f32, Chip, m![Rows, Keys]>,
    ) -> HbmTensor<bf16, Chip, m![Rows, Keys]> {
        Softmax.forward(device, input)
    }

    /// Each FP32 row, its values spread over tens as unscaled attention scores are, sums to one
    /// as the FP64 definition rounded once to BF16.
    #[tokio::test]
    async fn rows_match_the_definition() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let values: Vec<f32> = random(Rows::SIZE * Keys::SIZE, 0x9e37_79b9_7f4a_7c15)
            .iter()
            .enumerate()
            .map(|(index, v)| v.to_f32() * 20.0 + (index / Keys::SIZE % 7) as f32 * 30.0)
            .collect();
        let input = HostTensor::<f32, m![Rows, Keys]>::from_vec(values.clone())
            .to_hbm::<Chip, m![Rows, Keys]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(normalized, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Rows, Keys]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let mut worst = 0.0f64;
        for (row, values) in values.chunks_exact(Keys::SIZE).enumerate() {
            let maximum = values.iter().fold(f64::MIN, |m, v| m.max(f64::from(*v)));
            let exps: Vec<f64> = values
                .iter()
                .map(|v| (f64::from(*v) - maximum).exp())
                .collect();
            let total: f64 = exps.iter().sum();
            for (column, e) in exps.iter().enumerate() {
                let expected = e / total;
                let got = f64::from(output[row * Keys::SIZE + column].to_f32());
                worst = worst.max((got - expected).abs() / expected.max(1e-3));
            }
        }
        assert!(worst < 0.02, "worst relative error {worst}");
    }
}
