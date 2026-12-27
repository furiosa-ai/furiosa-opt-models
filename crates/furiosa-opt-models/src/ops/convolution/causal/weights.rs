//! Pre-packed weight structs and host packing routines for causal 1D convolutions.

use furiosa_opt_std::prelude::*;

use crate::load::{Context, Load, LoadError};
use crate::tensor::parallel::Chip;

use super::{
    Blocks, Blocks7, Blocks7Full, Chunks, Chunks7, InPart, InPart7, Out8, OutBlock, OutBlock7,
    OutBlock7Full, PartIn, PartIn7, Tap2, Tap3, Tap7, Win14, Within, Within7, Within7Full,
};

/// Pre-packed weight tensor layout `[Tap, Out/OutBlock, In/InPart, Out%OutBlock, In%InPart]`.
pub type PackedWeight<In, Out, Tap> = HbmTensor<
    bf16,
    Chip,
    m![Tap, { Blocks<In, Out> }, { Chunks<In> }, { Within<In, Out> }, { PartIn<In> }],
>;

/// Weights and bias of a dense 1D causal convolution with `Tap` taps.
#[derive(DeviceSend)]
pub struct CausalConv<In: AxisName, Out: AxisName, Tap: AxisName> {
    pub weight: PackedWeight<In, Out, Tap>,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName, Tap: AxisName> CausalConv<In, Out, Tap> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let packed = pack_bf16_taps(
            Out::SIZE,
            In::SIZE,
            Tap::SIZE,
            OutBlock::<In, Out>::SIZE,
            InPart::<In>::SIZE,
            true,
            coeff,
        );
        Ok(Self {
            weight: load_bf16(cx, packed)?,
            bias: load_bias(cx, bias_fn)?,
        })
    }
}

/// Pre-packed `3+3+1` grouped 7-tap causal convolution weights.
#[derive(DeviceSend)]
pub struct CausalConv7<In: AxisName, Out: AxisName> {
    pub g0: HbmTensor<
        bf16,
        Chip,
        m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, Tap3, { PartIn7<In> }],
    >,
    pub g1: HbmTensor<
        bf16,
        Chip,
        m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, Tap3, { PartIn7<In> }],
    >,
    pub g2: HbmTensor<
        bf16,
        Chip,
        m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, { PartIn7<In> }],
    >,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName> CausalConv7<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let (part, block) = (InPart7::<In>::SIZE, OutBlock7::<In, Out>::SIZE);
        let grp = |base: usize, n: usize| {
            pack_bf16_taps(Out::SIZE, In::SIZE, n, block, part, false, |o, t, i| {
                coeff(o, base + t, i)
            })
        };
        Ok(Self {
            g0: load_bf16(cx, grp(0, 3))?,
            g1: load_bf16(cx, grp(3, 3))?,
            g2: load_bf16(cx, grp(6, 1))?,
            bias: load_bias(cx, bias_fn)?,
        })
    }
}

macro_rules! define_packed_full_conv {
    ($(#[$meta:meta])* $name:ident, $tap:ty, $part_ty:ident, $ob_ty:ident, $blocks:ident, $chunks:ident, $within:ident, $part_in:ident) => {
        $(#[$meta])*
        #[derive(DeviceSend)]
        pub struct $name<In: AxisName, Out: AxisName> {
            pub weight: HbmTensor<bf16, Chip, m![{ $blocks<In, Out> }, { $chunks<In> }, { $within<In, Out> }, $tap, { $part_in<In> }]>,
            pub bias: HbmTensor<f32, Chip, m![Out]>,
        }

        impl<In: AxisName, Out: AxisName> $name<In, Out> {
            pub fn pack(
                cx: &mut Context<'_>,
                coeff: impl Fn(usize, usize, usize) -> f32,
                bias_fn: impl Fn(usize) -> f32,
            ) -> Result<Self, LoadError> {
                let packed = pack_bf16_taps(
                    Out::SIZE, In::SIZE, <$tap as AxisName>::SIZE,
                    $ob_ty::<In, Out>::SIZE, $part_ty::<In>::SIZE, false, coeff,
                );
                Ok(Self { weight: load_bf16(cx, packed)?, bias: load_bias(cx, bias_fn)? })
            }
        }
    };
}

define_packed_full_conv!(
    /// Single-TRF 7-tap causal convolution weights (all 7 taps resident in one TRF).
    CausalConv7Full, Tap7, InPart7, OutBlock7Full, Blocks7Full, Chunks7, Within7Full, PartIn7
);
define_packed_full_conv!(
    /// Single-TRF 2-tap transposed convolution weights (both taps resident in one TRF).
    CausalConv2Full, Tap2, InPart, OutBlock, Blocks, Chunks, Within, PartIn
);

/// Packed 7-tap causal 1-channel waveform head weights (`[8, 14, In]` BF16).
#[derive(DeviceSend)]
pub struct OutputConv7<In: AxisName> {
    pub weight: HbmTensor<bf16, Chip, m![Out8, Win14, In]>,
    pub bias: HbmTensor<f32, Chip, m![Out8]>,
}

impl<In: AxisName> OutputConv7<In> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_val: f32,
    ) -> Result<Self, LoadError> {
        const { assert!(In::SIZE.is_multiple_of(16)) };
        Ok(Self {
            weight: load_bf16(cx, pack_output_conv7_bf16(In::SIZE, coeff))?,
            bias: load_bias::<Out8>(cx, |_| bias_val)?,
        })
    }
}

fn load_bf16<E: M + 'static>(
    cx: &mut Context<'_>,
    data: Vec<bf16>,
) -> Result<HbmTensor<bf16, Chip, E>, LoadError> {
    HbmTensor::load(cx, HostTensor::<bf16, E>::from_vec(data))
}

fn load_bias<Out: AxisName>(
    cx: &mut Context<'_>,
    bias_fn: impl Fn(usize) -> f32,
) -> Result<HbmTensor<f32, Chip, m![Out]>, LoadError> {
    HbmTensor::load(
        cx,
        HostTensor::<f32, m![Out]>::from_vec((0..Out::SIZE).map(bias_fn).collect::<Vec<_>>()),
    )
}

fn pack_bf16_taps(
    out_n: usize,
    in_n: usize,
    taps: usize,
    block: usize,
    part: usize,
    tap_outer: bool,
    coeff: impl Fn(usize, usize, usize) -> f32,
) -> Vec<bf16> {
    let (chunks, blocks) = (in_n / part, out_n / block);
    let mut v = Vec::with_capacity(taps * out_n * in_n);
    if tap_outer {
        for t in 0..taps {
            for b in 0..blocks {
                for ch in 0..chunks {
                    for w in 0..block {
                        for p in 0..part {
                            v.push(bf16::from_f32(coeff(b * block + w, t, ch * part + p)));
                        }
                    }
                }
            }
        }
    } else {
        for b in 0..blocks {
            for ch in 0..chunks {
                for w in 0..block {
                    for t in 0..taps {
                        for p in 0..part {
                            v.push(bf16::from_f32(coeff(b * block + w, t, ch * part + p)));
                        }
                    }
                }
            }
        }
    }
    v
}

fn pack_output_conv7_bf16(in_n: usize, coeff: impl Fn(usize, usize) -> f32) -> Vec<bf16> {
    let mut packed = Vec::with_capacity(Out8::SIZE * Win14::SIZE * in_n);
    for j in 0..Out8::SIZE {
        for r in 0..Win14::SIZE {
            for c in 0..in_n {
                packed.push(bf16::from_f32(if r >= j && r < j + 7 {
                    coeff(r - j, c)
                } else {
                    0.0
                }));
            }
        }
    }
    packed
}

#[cfg(test)]
#[allow(clippy::arbitrary_source_item_ordering)]
mod tests {
    use super::super::{
        InPart, InPart7, OutBlock, OutBlock7, OutBlock7Full, OutSlices, OutWaves, RowGroup,
        RowGroup7, RowGroup7Full,
    };
    use super::{pack_bf16_taps, pack_output_conv7_bf16};
    use furiosa_opt_std::prelude::*;

    axes![
        In96 = 96,
        In384 = 384,
        In768 = 768,
        In1536 = 1536,
        Tile32 = 32,
        Tile128 = 128,
        WaveRows = 15360
    ];

    #[test]
    fn causal_axis_tiling_invariants() {
        assert_eq!(InPart::<In96>::SIZE, 96);
        assert_eq!(InPart::<In1536>::SIZE, 48);
        assert_eq!(InPart7::<In768>::SIZE, 48);
        assert_eq!(OutBlock::<In96, In96>::SIZE, 96);
        assert_eq!(OutBlock7::<In384, In384>::SIZE, 192);
        assert_eq!(OutBlock7Full::<In96, In96>::SIZE, 96);
        const {
            assert!(RowGroup::<In1536, In768, Tile32>::SIZE <= Tile32::SIZE);
        }
        const {
            assert!(RowGroup7::<In384, In384, Tile128>::SIZE <= Tile128::SIZE);
        }
        const {
            assert!(RowGroup7Full::<In96, In96, Tile128>::SIZE <= Tile128::SIZE);
        }
        assert_eq!(
            OutWaves::<WaveRows, 1>::SIZE * OutSlices::<WaveRows, 1>::SIZE * 240,
            WaveRows::SIZE
        );
    }

    #[test]
    fn pack_bf16_taps_orders_tap_outer_and_inner() {
        let outer = pack_bf16_taps(16, 32, 2, 8, 16, true, |o, t, i| {
            (t * 1000 + o * 100 + i) as f32
        });
        assert_eq!(outer.len(), 2 * 16 * 32);
        assert_eq!(outer[0].to_f32(), 0.0);
        assert_eq!(outer[16 * 32].to_f32(), 1000.0);

        let inner = pack_bf16_taps(16, 32, 2, 8, 16, false, |o, t, i| {
            (t * 1000 + o * 100 + i) as f32
        });
        assert_eq!(inner.len(), 2 * 16 * 32);
        assert_eq!(inner[16].to_f32(), 1000.0);
    }

    #[test]
    fn pack_output_conv7_toeplitz_band() {
        let packed = pack_output_conv7_bf16(16, |tap, c| (tap * 16 + c + 1) as f32);
        assert_eq!(packed.len(), 8 * 14 * 16);
        assert_eq!(packed[0].to_f32(), 1.0);
        assert_eq!(packed[7 * 16].to_f32(), 0.0);
        assert_eq!(packed[(3 * 14 + 2) * 16].to_f32(), 0.0);
        assert_eq!(packed[(3 * 14 + 3) * 16].to_f32(), 1.0);
    }
}
