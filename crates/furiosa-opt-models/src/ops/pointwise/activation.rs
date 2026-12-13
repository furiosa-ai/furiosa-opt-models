//! Activation functions: each one function of one element.

use super::{Float, Registers, Rows, Segment, SpreadPacket, SpreadTime, Width, Window};
use crate::Op;
use crate::load::Load;
use crate::ops::index::packed::Timestep;
use crate::ops::normalization::{self, Chunk, FeatureSlices, Spread};
use crate::ops::vector::Silu as _;
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

/// Elementwise activation selected by a model's configuration.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// max(x, 0).
    Relu,
    /// x * Phi(x), using the normal cumulative distribution.
    Gelu,
    /// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
    NewGelu,
    /// x * sigmoid(x).
    Silu,
    /// x * sigmoid(1.702 * x).
    QuickGelu,
}

/// max(x, 0) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Load)]
pub struct Relu;

impl<D: Scalar, S: M, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for Relu {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU rectified linear unit")
    }
}

/// x * sigmoid(1.702 * x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Load)]
pub struct QuickGelu;

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for QuickGelu {
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x * sigmoid(1.702 x)` in FP32, `x` held in the stash.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            Window::<S>::stream(&mut device.main, &input)
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.702_f32)
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul1),
                    BinaryArgMode::Mode10,
                    Stash,
                )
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

/// Exact x * Phi(x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Load)]
pub struct Gelu;

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for Gelu {
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x / 2 * (1 + erf(x / sqrt(2)))` in FP32, in two DM round trips: the error
    /// function, then its product with `x`.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            let source: Registers<S, Chips> = device
                .sub
                .begin(input.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .to_vrf();
            let erf: Rows<f32, S, Chips> = Window::<S>::stream(&mut device.main, &input)
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    core::f32::consts::FRAC_1_SQRT_2,
                )
                .vector_fp_unary(FpUnaryOp::Erf)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit();
            device
                .main
                .begin(erf.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Width<S> } % ({ Segment<S> }) / 4],
                    m![{ Width<S> } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::AddF, 1_f32)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.5_f32)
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

/// Tanh GELU approximation on a single-chip tensor, with coefficient 0.044715.
#[derive(Default, Clone, Copy, DeviceSend, Load)]
pub struct NewGelu;

/// Rows of a live GELU tile sized by the normalization VRF budget.
#[derive(Clone, Debug)]
struct GeluTileExtent<W, R>(core::marker::PhantomData<(W, R)>);

impl<W: AxisName, R: AxisName> AxisName for GeluTileExtent<W, R> {
    const NAME: Ident = Ident::new("GeluTileExtent");
    const SIZE: usize = {
        let mut rows = if R::SIZE < normalization::TileRows::<W, 1>::SIZE {
            R::SIZE
        } else {
            normalization::TileRows::<W, 1>::SIZE
        };
        assert!(rows > 0);
        while R::SIZE % rows != 0 {
            rows -= 1;
        }
        assert!(rows * Chunk::<W>::SIZE * core::mem::size_of::<f32>() <= crate::specialize::VRF);
        rows
    };
}

type GeluTileExtentAxis<W, R> = Symbol<GeluTileExtent<W, R>>;
type GeluTileRows<W, R> = m![R % ({ GeluTileExtentAxis<W, R> })];
type GeluTileCount<W, R> = m![R / ({ GeluTileExtentAxis<W, R> })];
type GeluTileElements<W, R> = m![{ GeluTileRows<W, R> }, W % ({ Symbol<Chunk<W>> })];
type GeluTileTime<W, R> = m![{ GeluTileRows<W, R> }, W % ({ Symbol<Chunk<W>> }) / 8];
type GeluTileMap<W, R> = m![
    { GeluTileCount<W, R> } = 1 # ({ GeluTileCount<W, R> }),
    { GeluTileRows<W, R> },
    W % ({ Symbol<Chunk<W>> })
];
type GeluTileOutputMap<W, R> = m![
    { GeluTileCount<W, R> } = 1 #{!} ({ GeluTileCount<W, R> }),
    { GeluTileRows<W, R> },
    W % ({ Symbol<Chunk<W>> })
];

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for NewGelu {
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x / 2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x³)))` in FP32 over three DM
    /// round trips: `1 + 0.044715 x²`, the tanh of it times `sqrt(2/pi) x`, the product.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            let source: Registers<S, Chips> = device
                .sub
                .begin(input.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .to_vrf();
            let output: Rows<f32, S, Chips> = Window::<S>::stream(&mut device.main, &input)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.044715_f32)
                .vector_fp_binary(FpBinaryOp::AddF, 1_f32)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit();
            let output: Rows<f32, S, Chips> = device
                .main
                .begin(output.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Width<S> } % ({ Segment<S> }) / 4],
                    m![{ Width<S> } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.79788456_f32)
                .vector_fp_unary(FpUnaryOp::Tanh)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit();
            device
                .main
                .begin(output.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Width<S> } % ({ Segment<S> }) / 4],
                    m![{ Width<S> } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::AddF, 1_f32)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.5_f32)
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

/// Tanh-approximate GELU over a live spread tensor, without materializing the rows in HBM.
impl<'x, W: AxisName, R: AxisName, Chips: M + 'static> Op<&'x Live<Spread<W, R, Chips>, R>>
    for NewGelu
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<Spread<W, R, Chips>, R>,
    ) -> Self::Output {
        const {
            assert!(R::SIZE.is_multiple_of(GeluTileExtent::<W, R>::SIZE));
        }
        let tiles = R::SIZE / GeluTileExtent::<W, R>::SIZE;
        let mut value = Spread::<W, R, Chips>::new();
        for at in 0..tiles {
            let input = input
                .value()
                .view()
                .tile::<GeluTileCount<W, R>, 1, GeluTileMap<W, R>>(at);
            let source = device
                .sub
                .begin(input.clone())
                .fetch::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .fetch_cast::<f32>()
                .collect::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .to_vrf::<GeluTileElements<W, R>>();
            // Keep both intermediates in DM: scaled square, tanh argument, then final product.
            let scaled_square: DmTensor<
                f32,
                Chips,
                normalization::Cluster,
                FeatureSlices<W>,
                GeluTileElements<W, R>,
            > = device
                .main
                .begin(input)
                .fetch::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .fetch_cast::<f32>()
                .collect::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ GeluTileRows<W, R> }, W % ({ Symbol<Chunk<W>> }) / 4],
                    m![W % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.044715_f32)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                .vector_widen_concat::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .vector_final()
                .commit_trim::<m![W % 8]>()
                .commit();
            let argument: DmTensor<
                f32,
                Chips,
                normalization::Cluster,
                FeatureSlices<W>,
                GeluTileElements<W, R>,
            > = device
                .main
                .begin(scaled_square.view())
                .fetch::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .collect::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ GeluTileRows<W, R> }, W % ({ Symbol<Chunk<W>> }) / 4],
                    m![W % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.79788456_f32)
                .vector_fp_unary(FpUnaryOp::Tanh)
                .vector_widen_concat::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .vector_final()
                .commit_trim::<m![W % 8]>()
                .commit();
            device
                .main
                .begin(argument.view())
                .fetch::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .collect::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ GeluTileRows<W, R> }, W % ({ Symbol<Chunk<W>> }) / 4],
                    m![W % 4],
                >()
                .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &source)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.5_f32)
                .vector_widen_concat::<GeluTileTime<W, R>, SpreadPacket<W>>()
                .vector_final()
                .cast::<bf16, m![W % 8 # 16]>()
                .commit_trim::<m![W % 8]>()
                .commit_view(value.view_mut().tile::<
                    GeluTileCount<W, R>,
                    1,
                    GeluTileOutputMap<W, R>,
                >(at));
        }
        input.with(value)
    }
}

/// x * sigmoid(x), preserving any input chip mapping.
#[derive(Clone, Copy, Default, DeviceSend, Load, Residency)]
pub struct Silu;

impl<D: Float, S: M + 'static, Chips: M> Op<&HbmTensor<D, Chips, S>> for Silu {
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x * sigmoid(x)` in FP32, `x` held in the stash.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            Window::<S>::stream(&mut device.main, &input)
                .vector_silu()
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

/// 1 / (1 + exp(-x)), preserving any input chip mapping.
#[derive(Clone, Copy, Default, DeviceSend, Load)]
pub struct Sigmoid;

impl<D: Float, S: M + 'static, Chips: M> Op<&HbmTensor<D, Chips, S>> for Sigmoid {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            Window::<S>::stream(&mut device.main, &input)
                .vector_fp_unary(FpUnaryOp::Sigmoid)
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

/// Hyperbolic tangent on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Load)]
pub struct Tanh;

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for Tanh {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            Window::<S>::stream(&mut device.main, &input)
                .vector_fp_unary(FpUnaryOp::Tanh)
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

/// `x * sigmoid(x)` of every row of one launch in feature slices, in FP32, rounded to BF16 once;
/// the result keeps their live rows.
impl<'x, W: AxisName, R: AxisName, Chips: M + 'static> Op<&'x Live<Spread<W, R, Chips>, R>>
    for Silu
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<Spread<W, R, Chips>, R>,
    ) -> Self::Output {
        let value = device
            .main
            .begin(input.value().view())
            .fetch::<SpreadTime<W, R>, SpreadPacket<W>>()
            .fetch_cast::<f32>()
            .collect::<SpreadTime<W, R>, SpreadPacket<W>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, W % ({ Symbol<Chunk<W>> }) / 4], m![W % 4]>()
            .vector_silu()
            .vector_widen_concat::<SpreadTime<W, R>, SpreadPacket<W>>()
            .vector_final()
            .cast::<bf16, m![W % 8 # 16]>()
            .commit_trim::<m![W % 8]>()
            .commit();
        input.with(value)
    }
}

/// `bf16(silu(t))` of each timestep's time embedding, FP32 inside and rounded once.
impl<In: AxisName, Chips: M> Op<HbmTensorView<'_, f32, Chips, m![Timestep, In]>> for Silu {
    type Output = DmTensor<bf16, Chips, m![2], m![1 # 256], m![Timestep, In]>;

    fn forward(
        &self,
        device: &mut Device,
        time: HbmTensorView<'_, f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        let in_dm: DmTensor<f32, Chips, m![2], m![1 # 256], m![Timestep, In]> =
            time.to_dm(&mut device.tdma);
        device
            .main
            .begin(in_dm.view())
            .fetch::<m![Timestep, In / 8], m![In % 8]>()
            .collect::<m![Timestep, In / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Timestep, In / 8, In % 8 / 4 % 2], m![In % 4]>()
            .vector_silu()
            .vector_widen_concat::<m![Timestep, In / 8], m![In % 8]>()
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit()
    }
}

#[cfg(test)]
mod tests {
    use super::{Gelu, GeluTileExtent, NewGelu, QuickGelu, Sigmoid, Tanh};
    use crate::Op;
    use crate::tensor::scalar::Value;
    use crate::tests::DEVICE;
    use crate::{ops::index::scatter::Store, ops::normalization::Spread, tensor::live::Live};
    use furiosa_opt_std::{prelude::*, runtime::launch};

    axes![Gates = 4096, Rows = 8, Expanded = 15360];

    type ServedRows = crate::tensor::axis::Rows<64>;

    #[test]
    fn live_new_gelu_tiles_large_batches_to_fit_vrf() {
        type Rows64 = crate::tensor::axis::Rows<64>;
        type Tiles = m![Rows64 / ({ Symbol<GeluTileExtent<Expanded, Rows64>> })];

        assert_eq!(GeluTileExtent::<Expanded, Rows64>::SIZE, 32);
        assert_eq!(Tiles::SIZE, 2);
        let bytes = GeluTileExtent::<Expanded, Rows64>::SIZE
            * crate::ops::normalization::Chunk::<Expanded>::SIZE
            * core::mem::size_of::<f32>();
        assert_eq!(bytes, crate::specialize::VRF);
    }

    #[device(chip = 1)]
    fn sigmoid(
        device: &mut Device,
        input: &HbmTensor<bf16, m![1], m![Gates]>,
    ) -> HbmTensor<bf16, m![1], m![Gates]> {
        Sigmoid.forward(device, input)
    }

    /// The logistic function of each BF16 gate is its FP32 value rounded once, saturating at
    /// both ends.
    #[tokio::test(flavor = "current_thread")]
    async fn sigmoid_rounds_once() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(sigmoid.topology());
        let gates: Vec<bf16> = (0..Gates::SIZE)
            .map(|at| bf16::from_f32((at as f32 - 2048.0) / 50.0))
            .collect();
        let input = HostTensor::<bf16, m![Gates]>::from_vec(gates.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(sigmoid, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Gates]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (gate, output) in gates.iter().zip(output) {
            let expected = bf16::from_f32(1.0 / (1.0 + (-gate.to_f32()).exp()));
            let gate = gate.to_f32();
            assert_eq!(output.to_bits(), expected.to_bits(), "sigmoid({gate})");
        }
    }

    #[device(chip = 1)]
    fn tanh<S: M + 'static>(
        device: &mut Device,
        input: &HbmTensor<f32, m![1], S>,
    ) -> HbmTensor<f32, m![1], S> {
        Tanh.forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn scalar_tanh() {
        let mut device = crate::tests::open(tanh.topology());
        for value in [-3.0_f32, -0.25, 0.0, 0.25, 3.0] {
            let input: HbmTensor<f32, m![1], m![1]> =
                HostTensor::<f32, m![1]>::from_vec(vec![value])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let output = launch(tanh, (&mut device, &input)).await.unwrap();
            let output = output
                .to_host::<m![1]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(output.len(), 1);
            assert!(
                (output[0] - value.tanh()).abs() <= 1e-5,
                "tanh({value}) = {}",
                output[0]
            );
        }
    }

    #[device(chip = 1)]
    fn activated<A, S: M + 'static>(
        device: &mut Device,
        activation: &A,
        input: &HbmTensor<bf16, m![1], S>,
    ) -> HbmTensor<bf16, m![1], S>
    where
        A: DeviceSend
            + for<'x> Op<&'x HbmTensor<bf16, m![1], S>, Output = HbmTensor<bf16, m![1], S>>,
    {
        activation.forward(device, input)
    }

    /// `activation` of each BF16 input of shape `S`, cycling over [-8, 8), on the device, within
    /// one BF16 step of `definition` in FP64, and within 2^-16 of it near zero.
    async fn matches<A, S: M + 'static>(activation: A, definition: fn(f64) -> f64)
    where
        A: DeviceSend
            + for<'x> Op<&'x HbmTensor<bf16, m![1], S>, Output = HbmTensor<bf16, m![1], S>>,
    {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let inputs: Vec<bf16> = (0..S::SIZE)
            .map(|at| bf16::from_f32((at % 4096) as f32 / 256.0 - 8.0))
            .collect();
        let input = HostTensor::<bf16, S>::from_vec(inputs.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(activated, (&mut device, &activation, &input))
            .await
            .unwrap()
            .to_host::<S>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (x, got) in inputs.iter().zip(output) {
            let (x, got) = (f64::from(x.to_f32()), f64::from(got.to_f32()));
            let want = definition(x);
            let step = (want.abs().log2().floor() - 7.0).exp2();
            assert!(
                (got - want).abs() <= step.max(2f64.powi(-16)),
                "{x}: {got} vs {want}"
            );
        }
    }

    /// GELU is `x Phi(x)` through the error function, not its tanh approximation.
    #[tokio::test(flavor = "current_thread")]
    async fn gelu_is_exact() {
        matches::<_, m![Gates]>(Gelu, |x| x / 2.0 * (1.0 + (x / 2f64.sqrt()).erf())).await;
    }

    /// Quick GELU is `x sigmoid(1.702 x)`.
    #[tokio::test(flavor = "current_thread")]
    async fn quick_gelu_is_a_scaled_sigmoid() {
        matches::<_, m![Gates]>(QuickGelu, |x| x / (1.0 + (-1.702 * x).exp())).await;
    }

    /// New GELU is the tanh approximation `x / 2 * (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`, also
    /// over rows of a width no power of two divides.
    #[tokio::test(flavor = "current_thread")]
    async fn new_gelu_is_the_tanh_approximation() {
        let definition = |x: f64| {
            x / 2.0
                * (1.0 + ((2.0 / core::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
        };
        matches::<_, m![Gates]>(NewGelu, definition).await;
        matches::<_, m![Rows, Expanded]>(NewGelu, definition).await;
    }

    #[device(chip = 1)]
    fn new_gelu_live_rows(
        device: &mut Device,
        input: &HbmTensor<bf16, m![1], m![Rows, Gates]>,
        count: &Value,
    ) -> HbmTensor<bf16, m![1], m![Rows, Gates]> {
        let live = Live::<(), Rows>::read(count);
        let input: Live<Spread<Gates, Rows>, Rows> = live.with(input.to_dm(&mut device.tdma));
        let output = NewGelu.forward(&mut *device, &input);
        Store.forward(device, &output)
    }

    #[device(chip = 1)]
    fn new_gelu_served_rows(
        device: &mut Device,
        input: &HbmTensor<bf16, m![1], m![ServedRows, Expanded]>,
        count: &Value,
        output: &mut HbmTensor<bf16, m![1], m![ServedRows, Expanded]>,
    ) {
        let live = Live::<(), ServedRows>::read(count);
        let input: Live<Spread<Expanded, ServedRows>, ServedRows> =
            live.with(input.to_dm(&mut device.tdma));
        let transformed = NewGelu.forward(&mut *device, &input);
        Store.forward(
            device,
            ((transformed.value(), transformed.with(())), output),
        );
    }

    /// The live spread path matches the tanh GELU definition and stores only its live rows.
    #[tokio::test(flavor = "current_thread")]
    async fn new_gelu_activates_live_spread_rows() {
        let _lease = DEVICE.lock().await;
        let mut device = Device::new(new_gelu_live_rows.topology()).unwrap();
        let live_rows = 5;
        let inputs: Vec<bf16> = (0..Rows::SIZE * Gates::SIZE)
            .map(|at| bf16::from_f32((at % 4096) as f32 / 256.0 - 8.0))
            .collect();
        let input = HostTensor::<bf16, m![Rows, Gates]>::from_vec(inputs.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let count = crate::tensor::live::tests::count(live_rows)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(new_gelu_live_rows, (&mut device, &input, &count))
            .await
            .unwrap()
            .to_host::<m![Rows, Gates]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, (x, got)) in inputs[..live_rows * Gates::SIZE]
            .iter()
            .zip(&output[..live_rows * Gates::SIZE])
            .enumerate()
        {
            let x = f64::from(x.to_f32());
            let expected = x / 2.0
                * (1.0
                    + ((2.0 / core::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh());
            let got = f64::from(got.to_f32());
            let step = 2f64.powf(expected.abs().log2().floor() - 7.0);
            assert!(
                (got - expected).abs() <= step.max(2f64.powi(-16)),
                "live GELU at {at}: {got} vs {expected}"
            );
        }
    }

    /// The served feedforward width crosses GELU tiles and preserves every inactive row.
    #[tokio::test(flavor = "current_thread")]
    async fn new_gelu_activates_served_rows_and_preserves_padding() {
        let _lease = DEVICE.lock().await;
        let mut device = Device::new(new_gelu_served_rows.topology()).unwrap();
        let values: Vec<bf16> = (0..ServedRows::SIZE * Expanded::SIZE)
            .map(|at| {
                bf16::from_f32(((at / Expanded::SIZE * 17 + at % 4096) % 4096) as f32 / 256.0 - 8.0)
            })
            .collect();
        let input = HostTensor::<bf16, m![ServedRows, Expanded]>::from_vec(values.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let sentinel = bf16::from_f32(-300.0);
        for rows in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64] {
            let count = crate::tensor::live::tests::count(rows)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mut output = HostTensor::<bf16, m![ServedRows, Expanded]>::from_vec(vec![
                sentinel;
                ServedRows::SIZE * Expanded::SIZE
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            launch(
                new_gelu_served_rows,
                (&mut device, &input, &count, &mut output),
            )
            .await
            .unwrap();
            let output = output
                .to_host::<m![ServedRows, Expanded]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (at, (&value, &got)) in values.iter().zip(&output).enumerate() {
                if at >= rows * Expanded::SIZE {
                    assert_eq!(got, sentinel, "inactive GELU row at {at}, live={rows}");
                    continue;
                }
                let x = f64::from(value.to_f32());
                let expected = x / 2.0
                    * (1.0
                        + ((2.0 / core::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3)))
                            .tanh());
                let step = 2f64.powf(expected.abs().log2().floor() - 7.0);
                assert!(
                    (f64::from(got.to_f32()) - expected).abs() <= step.max(2f64.powi(-16)),
                    "served GELU at {at}, live={rows}: {got:?} vs {expected}"
                );
            }
        }
    }
}
