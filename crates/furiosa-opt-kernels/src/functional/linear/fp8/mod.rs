//! E4M3 projections, named by the granularity of their scales.

use super::kernel::Contraction;
use super::projection::{Block, Cluster, OneRow, Reduced, Slices};
use crate::functional::elementwise::{Cast, cast};
use crate::functional::linear::Linear;
use crate::primitives::order::{Packets, Turned};
use crate::primitives::{Reduce, Transport, ZipWith, contramap, reduce, zip_with};
use crate::tensor::memory::{Dram, Memory};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::scalar::{Code, Float};
use crate::tensor::{Chip, dm, prelude::*, view};
use std::marker::PhantomData;

/// FP32 tensor scale in the first lane of an eight-element padded vector.
pub type Scale<Chips = Chip> = HbmTensor<f32, Chips, m![1 # 8]>;

/// One contiguous feature vector on the selected chip mapping.
pub type Vector<W, D = bf16, Chips = Chip> = HbmTensor<D, Chips, m![W]>;

type Elements<O, const ROWS: usize> = m![O % ({ Block<O> }) = { ROWS }];
type Input<I, O, D, Chips> = DmTensor<D, Chips, Cluster, Slices<I, O>, m![I % (I / 2)]>;

type Tile<I, O, const ROWS: usize, Chips> =
    DmTensor<f8e4m3, Chips, Cluster, Slices<I, O>, m![{ Elements<O, ROWS> }, I % (I / 2)]>;

/// Codes in [output, input] order under one FP32 weight scale per output channel, held in memory
/// `X`.
pub(crate) type ChannelScaled<In, Out, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, m![Out, In]>,
    <X as Memory>::Tensor<f32, Chip, m![Out, 1 # 8]>,
    { Quantization::Fp8Channel },
>;

pub(crate) mod block;
pub(crate) mod rows;

/// E4M3 coefficients in [output, input] order under static tensor scales, whose sums round to `D`:
/// the first scale restores weight units, and the second quantizes the features and restores theirs.
pub type TensorWeight<I, Out, D = bf16> = Scaled<
    HbmTensor<f8e4m3, Chip, m![Out, I]>,
    Scale,
    { Quantization::Fp8Tensor },
    (Scale, PhantomData<D>),
>;

/// Project one contiguous BF16 input row in output tiles of at least one eight-byte SRAM word.
impl<I: AxisName, Out: AxisName, D: Float + Code> Linear
    for (
        HbmTensorView<'_, bf16, Chip, m![I]>,
        &TensorWeight<I, Out, D>,
        &(),
    )
where
    DmTensor<bf16, Chip, Cluster, m![1 # 256], m![Out]>:
        Cast<DmTensor<D, Chip, Cluster, m![1 # 256], m![Out]>>,
{
    type Output = Vector<Out, D>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Vector<Out, D> {
        let (input, weight, ()) = self;
        let Scaled {
            codes: weight,
            scales: weight_scale,
            extra: (input_scale, _),
        } = weight;
        if const { D::BITS != 8 } {
            OneRow::<I, Out>::tiled::<_, D, 4>(device, input, weight, weight_scale, input_scale)
        } else if const { Out::SIZE.is_multiple_of(64 * 8) } {
            OneRow::<I, Out>::tiled::<_, D, 8>(device, input, weight, weight_scale, input_scale)
        } else {
            // Too few rows per slice for eight-byte tiles of 8-bit values: narrow after the fact.
            let output = OneRow::<I, Out>::tiled::<_, bf16, 4>(
                device,
                input,
                weight,
                weight_scale,
                input_scale,
            );
            let wide = contramap::<
                DmTensor<bf16, Chip, Cluster, m![1 # 256], m![Out]>,
                { Transport::Tdma },
                (),
                _,
            >(device, &output);
            let output = cast(device, wide);
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &output)
        }
    }
}

impl<I: AxisName, Out: AxisName> OneRow<I, Out> {
    /// The projection in tiles of `ROWS` outputs of `T` per slice.
    #[inline(always)]
    fn tiled<Chips, T, const ROWS: usize>(
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chips, m![I]>,
        weight: &HbmTensor<f8e4m3, Chips, m![Out, I]>,
        weight_scale: &Scale<Chips>,
        input_scale: &Scale<Chips>,
    ) -> Vector<Out, T, Chips>
    where
        I: AxisName,
        Out: AxisName,
        Chips: M,
        T: Float + Code,
    {
        const {
            assert!(
                Out::SIZE == 256
                    || I::SIZE > 0
                        && Out::SIZE > 0
                        && I::SIZE.is_multiple_of(256)
                        && Out::SIZE.is_multiple_of(64 * ROWS)
                        && ROWS * T::BITS >= 64
            );
        }
        let input = contramap::<
            DmTensor<bf16, Chips, Cluster, m![64, 1 # 2, I / (I / 2)], m![I % (I / 2)]>,
            { Transport::Tdma },
            (),
            _,
        >(device, input);
        let input: Input<I, Out, bf16, Chips> = view::relabel(input);
        let scale = contramap::<
            DmTensor<f32, Chips, Cluster, Slices<I, Out>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, input_scale);
        let scale =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                scale.view(),
            );
        let input: Input<I, Out, f8e4m3, Chips> = zip_with(
            device,
            ZipWith::<DmTensor<f8e4m3, _, _, _, _>>::on(|x, scale| x.div(scale)),
            (input.view(), &scale),
        );
        let input: TrfTensor<f8e4m3, Chips, Cluster, Slices<I, Out>, m![1], m![1, I % (I / 2)]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                input.view(),
            );
        let input_scale = contramap::<
            DmTensor<f32, Chips, Cluster, Reduced<Out>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, input_scale);
        let input_scale =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                input_scale.view(),
            );
        let weight_scale = contramap::<
            DmTensor<f32, Chips, Cluster, Reduced<Out>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, weight_scale);
        let weight_scale =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                weight_scale.view(),
            );
        let mut output: DmTensor<T, Chips, Cluster, Reduced<Out>, m![Out % ({ Block<Out> })]> =
            dm();
        for index in 0..(Out::SIZE / (64 * ROWS)) {
            let index = if const { Out::SIZE == 64 * ROWS } {
                0
            } else {
                ROWS * index
            };
            let weight = contramap::<Tile<I, Out, ROWS, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![Out % ({ Block<Out> })],
                    ROWS,
                    m![Out / ({ Block<Out> }), { Elements<Out, ROWS> } # ({ Block<Out> }), I],
                    _,
                >(weight.view(), index),
            );
            let partial: DmTensor<
                f32,
                Chips,
                Cluster,
                Slices<I, Out>,
                m![{ Elements<Out, ROWS> }, 1 # 8],
            > = Contraction::<I, Out>::contract(&mut *device, (&weight, &input), ());
            let value: DmTensor<T, Chips, Cluster, Reduced<Out>, Elements<Out, ROWS>> = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<_, _, _, _, Elements<Out, ROWS>>,
                    reduce::Slices<
                        Packets<Elements<Out, ROWS>, m![1 # 8], Turned<m![1], Elements<Out, ROWS>>>,
                    >,
                >::after(|x| x.first().mul(&input_scale).mul1(&weight_scale).pad()),
                partial.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    value.view(),
                    view::tile::<
                        m![Out % ({ Block<Out> })],
                        ROWS,
                        m![{ Elements<Out, ROWS> } #{!} ({ Block<Out> })],
                        _,
                    >(output.view_mut(), index),
                ),
            );
        }
        contramap::<Vector<Out, T, Chips>, { Transport::Tdma }, (), _>(device, &output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::activation::swiglu;
    use crate::functional::attention::geometry;
    use crate::functional::normalization::tests::random;
    use crate::functional::normalization::{RowMajor, Spread};
    use crate::tensor::{layout::Sixteen, live::Live, live::tests::count, scalar::Index};
    use furiosa_opt_std::prelude::launch;
    use std::iter;
    use std::marker::PhantomData;

    axes![Input = 256, Output = 256];

    /// Live rows of a partial launch: one whole row group and part of the next.
    const LIVE: usize = 11;

    #[device(chip = 1)]
    fn projected<I: AxisName, O: AxisName, D: Float + Code>(
        device: &mut Device,
        linear: &TensorWeight<I, O, D>,
        input: &Vector<I>,
    ) -> Vector<O, D>
    where
        DmTensor<bf16, Chip, Cluster, m![1 # 256], m![O]>:
            Cast<DmTensor<D, Chip, Cluster, m![1 # 256], m![O]>>,
    {
        linear.forward(device, input)
    }

    /// E4M3 activation rounding and saturation match the host cast before restoring both scales.
    #[tokio::test(flavor = "current_thread")]
    async fn quantizes_at_saturation() {
        let mut device = crate::tests::open(projected.topology());
        for identity in [true, false] {
            let (input_scale, weight_scale) = if identity {
                (0.25, 0.125)
            } else {
                (0.125, 0.0625)
            };
            // At scale 0.25, magnitudes around 112 straddle the finite E4M3 saturation boundary.
            let boundary = [
                -1000.0,
                -113.0,
                -112.0,
                -104.0,
                -0.015625,
                -0.001953125,
                0.0,
                0.00048828125,
                0.015625,
                0.265625,
                0.296875,
                104.0,
                112.0,
                113.0,
                1000.0,
            ];
            let input: Vec<_> = (0..Input::SIZE)
                .map(|index| {
                    bf16::from_f32(if identity {
                        boundary[index % boundary.len()]
                    } else {
                        ((index * 37 + 11) % 257) as f32 / 17.0 - 128.0 / 17.0
                    })
                })
                .collect();
            let weight: Vec<_> = (0..Output::SIZE * Input::SIZE)
                .map(|index| {
                    f8e4m3::from_f32(if identity {
                        f32::from(index / Input::SIZE == index % Input::SIZE)
                    } else {
                        let hash = (index as u32)
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223);
                        ((hash >> 24) % 31) as f32 / 16.0 - 15.0 / 16.0
                    })
                })
                .collect();
            let quantized: Vec<_> = input
                .iter()
                .map(|value| f8e4m3::from_f32(value.to_f32() / input_scale).to_f32())
                .collect();
            let expected: Vec<_> = weight
                .chunks_exact(Input::SIZE)
                .map(|row| {
                    bf16::from_f32(
                        row.iter()
                            .zip(&quantized)
                            .map(|(weight, input)| weight.to_f32() * input)
                            .sum::<f32>()
                            * input_scale
                            * weight_scale,
                    )
                })
                .collect();
            let linear: TensorWeight<Input, Output> = Scaled {
                codes: HostTensor::<f8e4m3, m![Output, Input]>::from_vec(weight)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                scales: HostTensor::<f32, m![1 # 8]>::from_vec([
                    weight_scale,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                extra: (
                    HostTensor::<f32, m![1 # 8]>::from_vec([
                        input_scale,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                    PhantomData,
                ),
            };
            let input = HostTensor::<bf16, m![Input]>::from_vec(input)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(projected, (&mut device, &linear, &input))
                .await
                .unwrap()
                .to_host::<m![Output]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(output, expected);
        }
    }

    #[device(chip = 1)]
    fn channel_rows<I: AxisName, O: AxisName>(
        device: &mut Device,
        affine: &Scaled<
            HbmTensor<f8e4m3, Chip, m![O, I]>,
            HbmTensor<f32, Chip, m![O, 1 # 8]>,
            { Quantization::Fp8Channel },
        >,
        live: &Index,
        input: &HbmTensor<bf16, Chip, RowMajor<I, Sixteen>>,
    ) -> HbmTensor<bf16, Chip, RowMajor<O, Sixteen>> {
        let value = contramap::<Spread<I, Sixteen>, { Transport::Tdma }, (), _>(device, input);
        let output = affine.forward(&mut *device, &Live::<(), Sixteen>::read(live).with(value));
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, output.value())
    }

    /// Every live row is the FP32 sum of its products with the BF16 coefficients each output row
    /// restores by its own scale, `bf16(coefficient * scale)`, within one BF16 rounding of the
    /// sum and the FP32 error of summing in another order.
    async fn writes_the_restored_rows<I: AxisName, O: AxisName>(
        device: &mut Device,
        coefficients: Vec<f8e4m3>,
        scales: Vec<f32>,
    ) {
        let live = count(LIVE).to_hbm(&mut device.pdma).await.unwrap();
        let inputs = random(Sixteen::SIZE * I::SIZE, 0x0b5e_ed11);
        let restored: Vec<bf16> = coefficients
            .iter()
            .enumerate()
            .map(|(index, value)| bf16::from_f32(value.to_f32() * scales[index / I::SIZE]))
            .collect();
        let affine = ChannelScaled::<I, O> {
            codes: HostTensor::<f8e4m3, m![O, I]>::from_vec(coefficients)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<f32, m![O, 1 # 8]>::from_vec(
                scales
                    .iter()
                    .flat_map(|&scale| iter::once(scale).chain([0.0; 7])),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            extra: (),
        };
        let input = HostTensor::<bf16, RowMajor<I, Sixteen>>::from_vec(inputs.clone())
            .to_hbm::<Chip, RowMajor<I, Sixteen>>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(channel_rows, (&mut *device, &affine, &live, &input))
            .await
            .unwrap()
            .to_host::<RowMajor<O, Sixteen>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in 0..LIVE {
            let input = &inputs[row * I::SIZE..][..I::SIZE];
            for (column, weights) in restored.chunks_exact(I::SIZE).enumerate() {
                let (sum, magnitude) =
                    input
                        .iter()
                        .zip(weights)
                        .fold((0.0f32, 0.0f32), |(sum, magnitude), (x, w)| {
                            let term = x.to_f32() * w.to_f32();
                            (sum + term, magnitude + term.abs())
                        });
                let tolerance = sum.abs() / 128.0 + magnitude * I::SIZE as f32 * f32::EPSILON;
                let got = output[row * O::SIZE + column].to_f32();
                assert!(
                    (got - sum).abs() <= tolerance,
                    "{} -> {}, row {row} column {column}: {got} vs {sum}",
                    I::SIZE,
                    O::SIZE,
                );
            }
        }
    }

    /// The live rows of each projection tiling give the host's sums over the restored rows.
    #[tokio::test(flavor = "current_thread")]
    async fn writes_the_restored_rows_at_each_tiling() {
        async fn arbitrary<I: AxisName, O: AxisName>(device: &mut Device) {
            let coefficients: Vec<f8e4m3> = random(O::SIZE * I::SIZE, 0xc0de_f8e4)
                .into_iter()
                .map(|value| f8e4m3::from_f32(value.to_f32() * 8.0))
                .collect();
            let scales: Vec<f32> = (0..O::SIZE)
                .map(|row| 1.0 / 64.0 + (row * 37 % 101) as f32 * 1.7e-4)
                .collect();
            writes_the_restored_rows::<I, O>(device, coefficients, scales).await;
        }
        let mut device = crate::tests::open(channel_rows.topology());
        arbitrary::<geometry::Hidden<2048>, geometry::ProjectionWidth<4096>>(&mut device).await;
        arbitrary::<geometry::Hidden<2560>, geometry::ProjectionWidth<19456>>(&mut device).await;
        arbitrary::<geometry::Hidden<4096>, geometry::ProjectionWidth<24576>>(&mut device).await;
        arbitrary::<geometry::Hidden<3840>, geometry::ProjectionWidth<4096>>(&mut device).await;
        arbitrary::<geometry::Hidden<3840>, geometry::ProjectionWidth<2048>>(&mut device).await;
        arbitrary::<geometry::Hidden<3840>, geometry::ProjectionWidth<8192>>(&mut device).await;
        arbitrary::<geometry::Hidden<3840>, geometry::ProjectionWidth<512>>(&mut device).await;
        arbitrary::<geometry::Hidden<4096>, geometry::ProjectionWidth<3840>>(&mut device).await;
        arbitrary::<geometry::Hidden<8192>, geometry::ProjectionWidth<3840>>(&mut device).await;
    }

    fn quantize_rows(values: &[f32], inputs: usize, per_channel: bool) -> (Vec<f8e4m3>, Vec<f32>) {
        let largest = f32::from(f8e4m3::from_f32(f32::MAX));
        let magnitude = |slice: &[f32]| slice.iter().fold(0.0f32, |max, v| max.max(v.abs()));
        let rows = values.chunks_exact(inputs);
        let scales: Vec<f32> = if per_channel {
            rows.clone().map(|row| magnitude(row) / largest).collect()
        } else {
            vec![magnitude(values) / largest; rows.len()]
        };
        let codes = rows
            .zip(&scales)
            .flat_map(|(row, &scale)| {
                let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                row.iter().map(move |value| {
                    f8e4m3::from_f32((value * reciprocal).clamp(-largest, largest))
                })
            })
            .collect();
        (codes, scales)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn writes_the_restored_rows_of_weights_quantized_at_load() {
        async fn quantized<I: AxisName, O: AxisName>(device: &mut Device) {
            let weight: Vec<f32> = random(O::SIZE * I::SIZE, 0x00f8_0a11)
                .into_iter()
                .enumerate()
                .map(|(index, value)| value.to_f32() / (1 << (index / I::SIZE % 5)) as f32)
                .collect();
            for per_channel in [false, true] {
                let (codes, scales) = quantize_rows(&weight, I::SIZE, per_channel);
                writes_the_restored_rows::<I, O>(device, codes, scales).await;
            }
        }
        let mut device = crate::tests::open(channel_rows.topology());
        type Hidden = geometry::Hidden<1024>;
        type Intermediate = swiglu::Intermediate<3072>;
        quantized::<Hidden, geometry::ProjectionWidth<4096>>(&mut device).await;
        quantized::<geometry::QueryWidth<2048>, Hidden>(&mut device).await;
        quantized::<Hidden, Intermediate>(&mut device).await;
        quantized::<Intermediate, Hidden>(&mut device).await;
    }
}
