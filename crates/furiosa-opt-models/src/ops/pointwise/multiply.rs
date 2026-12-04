//! Elementwise products: of two tensors, of a tensor and a scalar, and of rows and per-row scalars.

use super::{Float, Segment, Slices, SpreadPacket, SpreadTime, Width, Window};
use crate::Op;
use crate::load::Load;
use crate::ops::normalization::{Chunk, Spread};
use crate::ops::vector::Zip;
use crate::tensor::memory::residency::Residency;
use crate::tensor::{axis::Single, live::Live, scalar};
use furiosa_opt_std::prelude::*;
use std::num::NonZeroUsize;

/// Multiply a single-chip tensor by an FP32 scalar; the kernel requires eight padded cells.
#[derive(DeviceSend, Load)]
pub struct Scale<Factor = HbmTensor<f32, m![1], m![1]>>(pub Factor);

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for Scale {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU scaling by an unpadded scalar")
    }
}

/// Elementwise product of tensors with identical chip and element mappings.
#[derive(Default, DeviceSend, Load, Residency)]
pub struct Multiply;

impl<D: Float, S: M + 'static, Chips: M> Op<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Window::<S>::map(device, [left, right], |device, [left, right]| {
            Window::<S>::binary(device, [&left, &right], FpBinaryOp::MulF(FpMulAlu::Mul0))
        })
    }
}

/// Multiply the queries of a positioned query/key pair by the step's FP32 scalar; the keys,
/// and so the cache, keep their values.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct QueryScale;

impl<'s, D: Float, S: M + 'static, K, Chips: M + 'static>
    Op<(
        (HbmTensor<D, Chips, S>, K),
        &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
    )> for QueryScale
{
    type Output = (HbmTensor<D, Chips, S>, K);

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), factor): (
            (HbmTensor<D, Chips, S>, K),
            &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
        ),
    ) -> Self::Output {
        (Scale(factor).forward(device, &query), key)
    }
}

/// The query scale `1 + beta * ln(1 + floor(position / original))` of a token, which grows
/// once per `original` positions past the context the model was trained on.
#[derive(Clone, Copy, Debug)]
pub struct Temperature {
    /// Coefficient of the logarithm.
    pub beta: f32,
    /// Positions per step: the context length before extension.
    pub original: NonZeroUsize,
}

impl Temperature {
    /// The scale at a token's sequence position (not its cache slot), computed in FP32 and
    /// rounded to the BF16 the queries are multiplied by.
    pub fn at(&self, position: usize) -> bf16 {
        let steps = (position as f32 / self.original.get() as f32).floor();
        bf16::from_f32(1.0 + self.beta * (1.0 + steps).ln())
    }
}

/// Multiply each contiguous row by its corresponding scalar.
#[derive(Default, DeviceSend)]
pub struct RowScale;

impl<D: Scalar, Rows: AxisName, Width: AxisName, Chips: M + 'static>
    Op<(
        &HbmTensor<D, Chips, m![Rows, Width]>,
        &HbmTensor<D, Chips, m![Rows]>,
    )> for RowScale
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        todo!("NPU multiplication by one scalar per row")
    }
}

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>>
    for Scale<HbmTensor<f32, Chips, m![1 # 8]>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Scale(&self.0).forward(device, input)
    }
}

/// `input` times the FP32 scalar in the first cell of the factor, rounded to `D` once.
impl<D: Float, S: M + 'static, F: M, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>>
    for Scale<&HbmTensor<f32, Chips, F>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, [input], |device, [input]| {
            let scale: DmTensor<f32, Chips, m![1 # 2], Slices<S>, m![1 # 8]> =
                self.0.to_dm(&mut device.tdma);
            let scale = scalar::register(device, &scale);
            Window::<S>::stream(&mut device.main, &input)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit()
        })
    }
}

// The two factors of a product, read interleaved.
axes![Factors = 2];

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
impl<'x, 'y, W: AxisName, R: AxisName, Chips: M + 'static>
    Op<(
        &'x Live<Spread<W, R, Chips>, R>,
        &'y Live<Spread<W, R, Chips>, R>,
    )> for Multiply
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            &'x Live<Spread<W, R, Chips>, R>,
            &'y Live<Spread<W, R, Chips>, R>,
        ),
    ) -> Self::Output {
        type Time<W, R> = m![R, Factors, W % ({ Symbol<Chunk<W>> }) / 8];
        let value = device
            .main
            .begin_interleaved::<Factors, _, _, _, _, _>(left.value().view(), right.value().view())
            .fetch::<Time<W, R>, SpreadPacket<W>>()
            .fetch_cast::<f32>()
            .collect::<Time<W, R>, SpreadPacket<W>>()
            .vector_init()
            .vector_zip::<
                Factors,
                SpreadTime<W, R>,
                m![R, W % ({ Symbol<Chunk<W>> }) / 4],
                m![W % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .cast::<bf16, m![W % 8 # 16]>()
            .commit_trim::<m![W % 8]>()
            .commit();
        left.with(value)
    }
}

#[cfg(test)]
mod tests {
    use super::{QueryScale, Scale, Temperature};
    use crate::Op;
    use crate::tensor::axis::Single;
    use furiosa_opt_std::{prelude::*, runtime::launch};
    use std::num::NonZeroUsize;

    axes![Features = 520];
    type Queries = HbmTensor<bf16, m![1], m![Features]>;
    type Factor = HbmTensor<f32, m![1], m![1 # 8]>;

    #[device(chip = 1)]
    fn scaled(
        device: &mut Device,
        (query, key): (Queries, Queries),
        factor: Factor,
    ) -> (Queries, Queries, Queries) {
        let owned = Scale(factor);
        let product = owned.forward(&mut *device, &query);
        // SAFETY: Single contributes one element, so the factor's eight cells retain their order.
        let factor = unsafe { owned.0.reshape::<m![1], m![Single, 1 # 8]>() };
        let (query, key) = QueryScale.forward(device, ((query, key), &factor));
        // Materialize the returned key for readback without aliasing a launch input.
        (product, query, key.to_hbm(&mut device.tdma))
    }

    /// Owned scaling and query scaling round the non-unit product once; keys retain every bit.
    #[tokio::test(flavor = "current_thread")]
    async fn scales_queries_only() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = Device::new(scaled.topology()).unwrap();
        let queries: Vec<bf16> = (0..Features::SIZE)
            .map(|at| bf16::from_f32(f32::from(u16::try_from(at).unwrap()) / 64.0 - 4.0))
            .collect();
        let keys: Vec<bf16> = queries
            .iter()
            .map(|v| bf16::from_f32(v.to_f32() + 2.0))
            .collect();
        let expected: Vec<u16> = queries
            .iter()
            .map(|v| bf16::from_f32(v.to_f32() * 1.3).to_bits())
            .collect();
        let original: Vec<u16> = keys.iter().map(|v| v.to_bits()).collect();
        let query = HostTensor::<bf16, m![Features]>::from_vec(queries)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let key = HostTensor::<bf16, m![Features]>::from_vec(keys)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let factor =
            HostTensor::<f32, m![1 # 8]>::from_vec([1.3, 0.5, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let (owned, query, key) = launch(scaled, (&mut device, (query, key), factor))
            .await
            .unwrap();
        for result in [owned, query] {
            let result = result
                .to_host::<m![Features]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(
                result.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected
            );
        }
        let key = key
            .to_host::<m![Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(
            key.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            original
        );
    }

    /// The scale steps at multiples of the original context and is BF16 in between.
    #[test]
    fn steps_at_each_original_context() {
        let temperature = Temperature {
            beta: 0.1,
            original: NonZeroUsize::new(16384).unwrap(),
        };
        let scales = [0, 16383, 16384, 32767, 32768].map(|at| temperature.at(at).to_f32());
        assert_eq!(scales, [1.0, 1.0, 1.0703125, 1.0703125, 1.109375]);
    }
}
