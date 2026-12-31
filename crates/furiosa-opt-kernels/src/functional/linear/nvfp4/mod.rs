//! One contiguous row through an NVFP4 projection whose tensor scale multiplies the reduced sum
//! ([`ScalePoint::Late`]), its inputs in BF16 or quantized as the weights are.

use super::kernel::{Contraction, Tiling};
use super::projection::{Block, Cluster, OneRow, Reduced, Slices};
use crate::Module;
use crate::functional::linear::Linear;
use crate::functional::quantization::Quantize;
use crate::functional::quantization::nvfp4::{Group, Layout};
use crate::primitives::contramap::SwitchConfig;
use crate::primitives::order::{Packets, Turned};
use crate::primitives::{Reduce, Transport, contramap, reduce};
use crate::tensor::quantization::{GroupScales, InputScales, ScalePoint, Scaled, TensorScale};
use crate::tensor::{Chip, dm, prelude::*, quantization, view};

pub(crate) mod panels;
pub(crate) mod rows;
pub mod tiled;

/// One contiguous feature vector.
pub(crate) type Vector<W> = HbmTensor<bf16, Chip, m![W]>;

/// The NVFP4 quantization of a slice's input half.
type Single<I> = Layout<
    m![{ Blocks<I> }],
    m![{ Blocks<I> }, Group],
    m![{ Blocks<I> }, Group / 8],
    m![{ Blocks<I> }, Group / 4],
    m![{ Blocks<I> } / 8],
    m![{ Blocks<I> } / 4],
    Blocks<I>,
>;

/// The 16-input blocks of the input half one slice holds.
type Blocks<I> = m![I % (I / 2) / 16];

/// Each slice's input half; every output block's slices hold a copy.
type Halves<I> = m![64, 1 # 2, I / (I / 2)];
pub(crate) type Half<I, D = bf16> = DmTensor<D, Chip, Cluster, Halves<I>, m![I % (I / 2)]>;
type Grouped<I, D> = DmTensor<D, Chip, Cluster, Halves<I>, m![{ Blocks<I> }, Group]>;
type Packet<I> = DmTensor<f32, Chip, Cluster, Halves<I>, m![1 # 8]>;

type Elements<O> = m![O % ({ Block<O> }) = 4];
type Tile<I, O> = DmTensor<bf16, Chip, Cluster, Slices<I, O>, m![{ Elements<O> }, I % (I / 2)]>;

/// `input` with each element replaced by its E2M1 code times its block's E4M3 scale.
impl<I: AxisName> Quantize<Half<I>> for (Half<I>, &InputScales) {
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Half<I> {
        let (
            input,
            InputScales {
                global, restore, ..
            },
        ) = self;
        let input: Grouped<I, bf16> = view::relabel(input);
        let global = contramap::<Packet<I>, { Transport::Tdma }, (), _>(device, global);
        let global =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                global.view(),
            );
        let restore = contramap::<Packet<I>, { Transport::Tdma }, (), _>(device, restore);
        let restore =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                restore.view(),
            );
        let (codes, scale) = Single::<I>::codes(device, || input.view(), (&global, &restore));
        let quantized: Grouped<I, bf16> = Single::<I>::restored(device, codes.view(), &scale, ());
        view::relabel(quantized)
    }
}

/// One contiguous row, both widths positive multiples of 256; two rows' block scales of each
/// slice's input half must fit its 8 KiB of vector registers.
impl<I: AxisName, O: AxisName, A, const Q: quantization::Quantization> Linear
    for (
        HbmTensorView<'_, bf16, Chip, m![I]>,
        &Scaled<
            HbmTensor<f4e2m1, Chip, m![O, I]>,
            HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
            Q,
            (TensorScale, A),
        >,
        &(),
    )
where
    A: Module<Half<I>, Output = Half<I>>,
{
    type Output = Vector<O>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Vector<O> {
        let (input, weight, ()) = self;
        const {
            assert!(matches!(
                Q,
                quantization::Quantization::Nvfp4 {
                    group: 16,
                    scale: ScalePoint::Late,
                    ..
                }
            ));
            assert!(
                I::SIZE > 0
                    && O::SIZE > 0
                    && I::SIZE.is_multiple_of(256)
                    && O::SIZE.is_multiple_of(256)
                    && I::SIZE <= 32768
            )
        };
        // Output rows `index..index + 4` of each slice's block as BF16 code times block scale, two
        // rows a pass so a pass's block scales fit the vector registers.
        let read = |device: &mut Device, index: usize| -> Tile<I, O> {
            let coded = (
                OneRow::<I, O>::stage(device, &weight.codes, index),
                OneRow::<I, O>::stage(device, &weight.scales, index),
            );
            Scaled::<
                HbmTensor<f4e2m1, Chip, m![O, I]>,
                HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
                Q,
                (TensorScale, A),
            >::restore::<_, _, _, _, m![{ Elements<O> } / 2], m![{ Elements<O> } % 2], _, _>(
                device,
                coded,
                |values| values,
            )
        };
        let input = contramap::<Half<I>, { Transport::Tdma }, (), _>(device, input);
        let input = weight.extra.1.forward(&mut *device, input);
        let input: DmTensor<bf16, Chip, Cluster, Slices<I, O>, m![I % (I / 2)]> =
            view::relabel(input);
        let input: TrfTensor<bf16, Chip, Cluster, Slices<I, O>, m![1], m![1, I % (I / 2)]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                input.view(),
            );
        let scale = contramap::<
            DmTensor<f32, Chip, Cluster, Reduced<O>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &weight.extra.0);
        let scale =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                scale.view(),
            );
        let mut output: DmTensor<bf16, Chip, Cluster, Reduced<O>, m![O % ({ Block<O> })]> = dm();
        for index in 0..(O::SIZE / 256) {
            let tile = read(device, 4 * index);
            let partial: DmTensor<f32, Chip, Cluster, Slices<I, O>, m![{ Elements<O> }, 1 # 8]> =
                Contraction::<I, O>::contract(&mut *device, (&tile, &input), ());
            let value: DmTensor<bf16, Chip, Cluster, Reduced<O>, Elements<O>> = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<_, _, _, _, Elements<O>>,
                    reduce::Slices<Packets<Elements<O>, m![1 # 8], Turned<m![1], Elements<O>>>>,
                >::after(|x| x.first().mul(&scale).pad()),
                partial.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    value.view(),
                    view::tile::<
                        m![O % ({ Block<O> })],
                        4,
                        m![{ Elements<O> } #{!} ({ Block<O> })],
                        _,
                    >(output.view_mut(), 4 * index),
                ),
            );
        }
        contramap::<Vector<O>, { Transport::Tdma }, (), _>(device, &output)
    }
}

/// A tensor scale every slice's vector registers take.
struct Everywhere<'a>(&'a TensorScale);

impl Everywhere<'_> {
    /// The scale written in one slice a cluster, then copied by the switch ring, far cheaper than a
    /// DMA into each slice.
    #[inline(always)]
    fn load(self, device: &mut Device) -> VrfTensor<f32, Chip, m![2], m![256], m![1 # 8]> {
        let in_dm = contramap::<
            DmTensor<f32, Chip, m![2], m![1 # 256], m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, self.0);
        contramap::<
            VrfTensor<_, _, _, _, _>,
            { Transport::Switch(Tu::Sub) },
            Packets<m![1], m![1 # 8]>,
            _,
        >(
            device,
            (
                in_dm.view(),
                SwitchConfig::CustomBroadcast { ring_size: 256 },
            ),
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tensor::quantization::{Activations, Quantization};
    use crate::tensor::scalar::Finite;
    use furiosa_opt_std::runtime::launch;
    use std::iter;

    axes![Input = 512, Output = 512, Wide = 21504, Narrow = 256];

    #[device(chip = 1)]
    fn projected<I: AxisName, O: AxisName>(
        device: &mut Device,
        linear: &Scaled<
            HbmTensor<f4e2m1, Chip, m![O, I]>,
            HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
            { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
            (TensorScale, InputScales),
        >,
        input: &Vector<I>,
    ) -> Vector<O> {
        linear.forward(device, input)
    }

    /// Round to the nearest E2M1 value, ties to even, from a value clamped to the E2M1 range.
    fn e2m1(value: f32) -> f32 {
        let magnitude = value.abs();
        let rounded: f32 = match magnitude {
            m if m <= 0.25 => 0.0,
            m if m < 0.75 => 0.5,
            m if m <= 1.25 => 1.0,
            m if m < 1.75 => 1.5,
            m if m <= 2.5 => 2.0,
            m if m < 3.5 => 3.0,
            m if m <= 5.0 => 4.0,
            _ => 6.0,
        };
        rounded.copysign(value)
    }

    /// The reference quantizer's code times block scale for each input: block scales count in
    /// units of the input scale's reciprocal, and an input divides by its block scale returned to
    /// input units.
    pub(super) fn quantized(input: &[bf16], input_scale: f32) -> Vec<f32> {
        let global = 1.0 / input_scale;
        let restore = 1.0 / global;
        input
            .chunks_exact(16)
            .flat_map(|block| {
                let maximum = block
                    .iter()
                    .map(|x| x.to_f32().abs())
                    .fold(0.0f32, f32::max);
                let scale =
                    f8e4m3::from_f32((global * (maximum * (1.0 / 6.0))).min(f8e4m3::LARGEST))
                        .to_f32();
                let reciprocal = 1.0 / (scale * restore);
                block.iter().map(move |x| {
                    if scale == 0.0 {
                        0.0
                    } else {
                        e2m1((x.to_f32() * reciprocal).clamp(-f4e2m1::LARGEST, f4e2m1::LARGEST))
                            * scale
                    }
                })
            })
            .collect()
    }

    pub(super) fn noise(count: usize, mut state: u64) -> impl Iterator<Item = f32> {
        (0..count).map(move |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
    }

    async fn scalar(device: &mut Device, value: f32) -> TensorScale {
        HostTensor::<f32, m![1 # 8]>::from_vec(iter::once(value).chain([0.0; 7]))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    /// The projection of `codes` under E4M3 block `scales` and a checkpoint's tensor scales.
    pub(super) async fn linear<I: AxisName, O: AxisName>(
        device: &mut Device,
        codes: &[f4e2m1],
        scales: &[f8e4m3],
        input_scale: f32,
        weight_scale_2: f32,
    ) -> Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
        (TensorScale, InputScales),
    > {
        let global = 1.0 / input_scale;
        let input = InputScales {
            global: scalar(device, global).await,
            restore: scalar(device, 1.0 / global).await,
        };
        projection(device, codes, scales, input, input_scale * weight_scale_2).await
    }

    /// The projection of `codes` under E4M3 block `scales` whose inputs enter in form `input`,
    /// its sums times `output`.
    pub(crate) async fn projection<I: AxisName, O: AxisName, A, const Q: Quantization>(
        device: &mut Device,
        codes: &[f4e2m1],
        scales: &[f8e4m3],
        input: A,
        output: f32,
    ) -> Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        Q,
        (TensorScale, A),
    > {
        Scaled {
            codes: HostTensor::<f4e2m1, m![O, I]>::from_vec(codes.to_vec())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<f8e4m3, GroupScales<I, O>>::from_vec(scales.to_vec())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            extra: (scalar(device, output).await, input),
        }
    }

    async fn run<I: AxisName, O: AxisName>(
        device: &mut Device,
        linear: &Scaled<
            HbmTensor<f4e2m1, Chip, m![O, I]>,
            HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
            { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
            (TensorScale, InputScales),
        >,
        input: &[bf16],
    ) -> Vec<bf16> {
        let input = HostTensor::<bf16, m![I]>::from_vec(input.to_vec())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(projected, (&mut *device, linear, &input))
            .await
            .unwrap()
            .to_host::<m![O]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }

    /// A weight whose row `o` selects input `o` gives each quantized input times the input scale:
    /// the reference quantizer's code times block scale bit for bit, at E2M1 ties, at zero and
    /// subnormal block scales and where the block scale saturates.
    #[tokio::test(flavor = "current_thread")]
    async fn quantizes_inputs_as_the_reference() {
        let mut device = crate::tests::open(projected.topology());
        let mut codes = vec![f4e2m1::from_bits(0); Output::SIZE * Input::SIZE];
        for row in 0..Output::SIZE {
            codes[row * Input::SIZE + row] = f4e2m1::from_bits(0b0010);
        }
        let scales = vec![f8e4m3::from_f32(1.0); Output::SIZE * Input::SIZE / 16];
        for input_scale in [0.03125, 0.325_892_87] {
            let linear =
                linear::<Input, Output>(&mut device, &codes, &scales, input_scale, 1.0).await;
            let ties = [
                6.0, 0.5, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75,
            ];
            let input: Vec<bf16> = noise(Input::SIZE, 0x2545_f491_4f6c_dd1d)
                .enumerate()
                .map(|(index, value)| {
                    let (block, member) = (index / 16, index % 16);
                    bf16::from_f32(match block {
                        0 => 0.0,
                        // A zero block scale, and an E4M3 subnormal one.
                        1 => value * 1e-6,
                        2 => value * 1e-3,
                        // `x * reciprocal` falls on the E2M1 ties when the input scale is 2^-5.
                        3 => 4.0 * input_scale * ties.get(member).copied().unwrap_or(-2.5),
                        // A block scale above the largest E4M3 value before it saturates.
                        4 => value * 1e4,
                        _ => value * 100.0 * (block % 5) as f32,
                    })
                })
                .collect();
            let expected: Vec<u16> = quantized(&input, input_scale)
                .into_iter()
                .map(|value| bf16::from_f32(input_scale * value).to_bits())
                .collect();
            let output: Vec<u16> = run(&mut device, &linear, &input)
                .await
                .into_iter()
                .map(|value| {
                    if value.to_f32() == 0.0 {
                        0
                    } else {
                        value.to_bits()
                    }
                })
                .collect();
            let expected: Vec<u16> = expected
                .into_iter()
                .map(|bits| {
                    if bf16::from_bits(bits).to_f32() == 0.0 {
                        0
                    } else {
                        bits
                    }
                })
                .collect();
            assert_eq!(output, expected, "input scale {input_scale}");
        }
    }

    /// Random codes, block scales and inputs give the exact sum of the code-times-scale products
    /// times both tensor scales, within one BF16 rounding and the FP32 accumulation's error.
    async fn sums_exactly<I: AxisName, O: AxisName>(device: &mut Device) {
        let mut seeds = noise(2 * O::SIZE * I::SIZE / 16 + I::SIZE, 0x9e37_79b9_7f4a_7c15);
        let codes: Vec<f4e2m1> = (0..O::SIZE * I::SIZE)
            .map(|index| f4e2m1::from_bits((index * 7 + index / 13) as u8 & 15))
            .collect();
        let scales: Vec<f8e4m3> = (0..O::SIZE * I::SIZE / 16)
            .map(|_| f8e4m3::from_f32(2f32.powf(6.0 * seeds.next().unwrap() + 2.0)))
            .collect();
        let (input_scale, weight_scale_2) = (0.042_410_716, 0.000_172_932_95);
        let input: Vec<bf16> = seeds
            .by_ref()
            .take(I::SIZE)
            .map(|value| bf16::from_f32(value * 100.0))
            .collect();
        let linear = linear::<I, O>(device, &codes, &scales, input_scale, weight_scale_2).await;
        let results = run(device, &linear, &input).await;
        let operand = quantized(&input, input_scale);
        let output = f64::from(input_scale) * f64::from(weight_scale_2);
        for (row, got) in results.iter().enumerate() {
            let terms = (0..I::SIZE).map(|column| {
                let weight = codes[row * I::SIZE + column].to_f32()
                    * scales[(row * I::SIZE + column) / 16].to_f32();
                weight as f64 * operand[column] as f64
            });
            let (sum, magnitude) = terms.fold((0.0, 0.0), |(sum, magnitude), term| {
                (sum + term, magnitude + term.abs())
            });
            let exact = sum * output;
            let bound = exact.abs() / 128.0 + magnitude * output / f64::from(1 << 14);
            assert!(
                (got.to_f32() as f64 - exact).abs() <= bound,
                "{}x{} row {row}: {} against {exact}",
                I::SIZE,
                O::SIZE,
                got.to_f32()
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn restores_exact_sums_once() {
        let mut device = crate::tests::open(projected.topology());
        sums_exactly::<Input, Output>(&mut device).await;
        sums_exactly::<Wide, Narrow>(&mut device).await;
    }
}
