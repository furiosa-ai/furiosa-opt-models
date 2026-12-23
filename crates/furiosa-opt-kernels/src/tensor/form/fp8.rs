//! The FP8 block contract of a [`BlockScaled`](super::BlockScaled) weight: E4M3 codes with one
//! FP32 scale per 128 x 128 block, whose inputs quantize at run time in groups of 128; and how a
//! BF16 weight quantizes into E4M3 codes with an FP32 scale per output row ([`Granularity`]).
//!
//! - A group's scale is its largest magnitude times the reciprocal of the largest E4M3 value, never
//!   below `1e-10` times it, so an all-zero group quantizes to zeros instead of dividing by zero.
//! - Each 128-input block contracts on its own; its FP32 sum takes the block's activation scale,
//!   then its weight scale, before the blocks add up.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

// The inputs of one quantization group, apart from the group they belong to.
axes![Group = 128];

/// Inputs that share one activation scale, and each side of a weight block.
pub const GROUP: usize = Group::SIZE;

/// Each 128-input block's FP32 sum takes its activation scale, then its weight scale, before the
/// blocks add up.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Block;

/// One FP32 weight scale per four output rows and 128 inputs, in [output, input] order, with the
/// blocks of each input half padded to an even count: a checkpoint's 128 x 128 block scale repeats
/// over the 32 four-row tiles of its block.
pub type Scales<In, Out> =
    m![Out / 4, In / (In / 2), In % (In / 2) / 128 # ({ Symbol<Blocks<In>> })];

/// The 128-input blocks of one input half, padded to an even count so that a row of FP32 scales
/// fills whole 8-byte SRAM words.
#[derive(Clone, Debug)]
pub struct Blocks<In>(PhantomData<In>);

impl<In: AxisName> AxisName for Blocks<In> {
    const NAME: Ident = Ident::new("Blocks");
    const SIZE: usize = (In::SIZE / (2 * GROUP)).next_multiple_of(2);
}

/// An E4M3 projection of `In` inputs and `Out` outputs in its row-scaled device form: codes `W`
/// and channel scales `S`. `Block` folds checkpoint block scales under each row's largest;
/// `Channel` preserves native checkpoint codes and scales. A form without row scales (`S = ()`)
/// holds each row's scale in its codes, exactly.
#[derive(DeviceSend)]
pub struct Rows<In, Out, W, S = (), Format = Block>(
    pub W,
    pub S,
    pub PhantomData<fn() -> (In, Out, Format)>,
);

impl<In, Out, W, S, Format> Rows<In, Out, W, S, Format> {
    pub fn new(codes: W, scales: S) -> Self {
        Self(codes, scales, PhantomData)
    }
}

/// Native E4M3 codes with separate per-output-channel scales: loading changes only their layout.
pub struct Channel;

/// The row scales of a projection whose rows of one head share one row scale: none kept, as a
/// head norm of the rows its codes give cancels each head's scale but in epsilon.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Cancelled;

/// Which values of a BF16 weight share an E4M3 scale when it quantizes: those of the whole
/// projection and of the projections fused with it, or those of one output row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Granularity {
    Tensor,
    Channel,
}

/// A weight's values in whole rows, every one finite: what quantization accepts.
pub struct Finite {
    values: Vec<f32>,
    inputs: usize,
}

impl Finite {
    /// `values` in rows of `inputs` each, unless one is not finite.
    pub fn new(values: Vec<f32>, inputs: usize) -> Option<Self> {
        assert!(
            inputs > 0 && values.len().is_multiple_of(inputs),
            "whole rows"
        );
        (values.iter().all(|value| value.is_finite())).then_some(Self { values, inputs })
    }

    /// The largest magnitude of the values.
    pub fn largest(&self) -> f32 {
        Self::magnitude(&self.values)
    }

    fn magnitude(values: &[f32]) -> f32 {
        values
            .iter()
            .fold(0.0f32, |max, value| max.max(value.abs()))
    }
}

impl Granularity {
    /// The E4M3 codes of `weight` and each row's FP32 scale, as frameworks quantize online: a
    /// part's scale is its largest magnitude over 448, a tensor's part also covering `fused`, the
    /// largest magnitude of the weights fused with it. A code is its value times the reciprocal of
    /// its scale, saturated, to nearest even; a part of zeros has scale zero and zero codes.
    pub fn quantize(self, weight: &Finite, fused: f32) -> (Vec<f8e4m3>, Vec<f32>) {
        // The largest finite E4M3 value: the conversion saturates there.
        let largest = f32::from(f8e4m3::from_f32(f32::MAX));
        let rows = weight.values.chunks_exact(weight.inputs);
        let scales: Vec<f32> = match self {
            Self::Tensor => vec![weight.largest().max(fused) / largest; rows.len()],
            Self::Channel => (rows.clone())
                .map(|row| Finite::magnitude(row) / largest)
                .collect(),
        };
        let codes = rows
            .zip(&scales)
            .flat_map(|(row, &scale)| {
                let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                row.iter().map(move |value| {
                    f8e4m3::from_f32((value * reciprocal).min(largest).max(-largest))
                })
            })
            .collect();
        (codes, scales)
    }
}

/// A checkpoint's `[out / 128, in / 128]` block scales `grid` in the device form [`Scales`]: each
/// block row once per four output rows, each input half's blocks padded to an even count.
pub fn layout<In: AxisName, Out: AxisName>(grid: &[f32]) -> Vec<f32> {
    let (half, padded) = (In::SIZE / (2 * GROUP), Blocks::<In>::SIZE);
    (0..Out::SIZE / 4)
        .flat_map(|tile| (0..2 * padded).map(move |at| (tile, at / padded, at % padded)))
        .map(|(tile, side, block)| match block < half {
            true => grid[tile * 4 / GROUP * (2 * half) + side * half + block],
            false => 0.0,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A BF16 weight, by bits, and its codes and scales under torch's `float8_e4m3fn` conversion of
    /// `value * (1 / scale)`: the whole weight's scale, then each row's.
    const WEIGHT: [[u16; 8]; 4] = [
        [48978, 16075, 16230, 49074, 48683, 16018, 48932, 48997],
        [15678, 48347, 48494, 15386, 15633, 15695, 15421, 15711],
        [49304, 49017, 16569, 49021, 16152, 16406, 16456, 49163],
        [47452, 47458, 47854, 47541, 47879, 14897, 47789, 47794],
    ];
    const TENSOR: ([[u8; 8]; 4], u32) = (
        [
            [232, 95, 105, 237, 213, 91, 228, 233],
            [70, 192, 201, 52, 67, 72, 54, 72],
            [252, 233, 126, 234, 100, 115, 119, 243],
            [136, 137, 161, 142, 162, 21, 157, 157],
        ],
        0x3c53_6db7,
    );
    const CHANNEL: ([[u8; 8]; 4], [u32; 4]) = (
        [
            [248, 112, 121, 254, 229, 107, 245, 249],
            [123, 245, 254, 105, 121, 124, 107, 125],
            [252, 233, 126, 234, 100, 115, 119, 243],
            [227, 228, 252, 233, 254, 113, 249, 249],
        ],
        [0x3b4b_6db7, 0x3908_0000, 0x3c53_6db7, 0x369a_4925],
    );

    fn weight(rows: &[[u16; 8]]) -> Finite {
        let values = rows
            .as_flattened()
            .iter()
            .map(|&bits| bf16::from_bits(bits).to_f32());
        Finite::new(values.collect(), 8).unwrap()
    }

    fn bits(scales: &[f32]) -> Vec<u32> {
        scales.iter().map(|scale| scale.to_bits()).collect()
    }

    /// The codes and scales of each granularity equal the frameworks' quantizers', and a value at a
    /// midpoint rounds as the reciprocal puts it: `0.3046875` under the scale of `1.625` is 88.
    #[test]
    fn quantizes_as_the_frameworks_quantizers() {
        let (codes, scales) = Granularity::Tensor.quantize(&weight(&WEIGHT), 0.0);
        assert_eq!(f8e4m3::to_buf(&codes), TENSOR.0.as_flattened());
        assert_eq!(bits(&scales), [TENSOR.1; 4]);
        let (codes, scales) = Granularity::Channel.quantize(&weight(&WEIGHT), 0.0);
        assert_eq!(f8e4m3::to_buf(&codes), CHANNEL.0.as_flattened());
        assert_eq!(bits(&scales), CHANNEL.1);
        let pair = Finite::new(vec![1.625, 0.3046875], 2).unwrap();
        let (codes, _) = Granularity::Tensor.quantize(&pair, 0.0);
        assert_eq!(
            f8e4m3::to_buf(&codes),
            f8e4m3::to_buf(&[448.0, 88.0].map(f8e4m3::from_f32))
        );
    }

    /// A tensor scale covers the weights fused with it; a part of zeros keeps zero codes.
    #[test]
    fn shares_a_tensor_scale_with_fused_weights() {
        let (codes, scales) = Granularity::Tensor.quantize(&weight(&WEIGHT[..1]), 448.0);
        assert_eq!(scales, [1.0]);
        let expected: Vec<f8e4m3> = WEIGHT[0]
            .iter()
            .map(|&bits| f8e4m3::from_f32(bf16::from_bits(bits).to_f32()))
            .collect();
        assert_eq!(f8e4m3::to_buf(&codes), f8e4m3::to_buf(&expected));
        let zeros = Finite::new(vec![0.0; 8], 4).unwrap();
        for granularity in [Granularity::Tensor, Granularity::Channel] {
            let (codes, scales) = granularity.quantize(&zeros, 0.0);
            assert_eq!((f8e4m3::to_buf(&codes), scales), (vec![0; 8], vec![0.0; 2]));
        }
    }

    /// A weight holding a value that is not finite has no scale.
    #[test]
    fn refuses_values_that_are_not_finite() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(Finite::new(vec![1.0, value], 2).is_none(), "{value}");
        }
    }
}
