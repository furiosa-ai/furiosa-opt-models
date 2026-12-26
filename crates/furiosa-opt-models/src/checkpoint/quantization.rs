//! Host-side FP8 and NVFP4 checkpoint conversion helpers for load-time quantization and packing.
//!
//! - Online FP8 quantization computes E4M3 codes and row scales from BF16 weights under a
//!   [`Granularity`], fusing shared-input projections (`q/k/v`, `gate/up`) for tensor scaling.
//! - [`Quantization`] names the online FP8 forms a load may ask for, and [`read_quantized`] and
//!   [`precision`] give a load its source and projection dtype.
//! - Native FP8 and NVFP4 helpers parse codes, channel scales, block-scale grids, and tensor
//!   scales through [`Loader`].

use std::fmt;
use std::iter;
use std::str::FromStr;

use furiosa_opt_kernels::tensor::quant::fp8::{Blocks, GROUP};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use safetensors::tensor::TensorView;
use serde_json::Value;

use super::{Checkpoint, Children, LoadError, Loader};
use crate::tensor::Dtype;

/// Which values of a BF16 weight share an E4M3 scale when it quantizes: those of the whole
/// projection and of the projections fused with it, or those of one output row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Granularity {
    Tensor,
    Channel,
}

/// The quantization a load gives the projections of a checkpoint that stores them in BF16: E4M3
/// codes, restored to BF16 before each contraction, under FP32 scales of the largest magnitude
/// over 448, each value times its scale's reciprocal rounded to nearest even.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    /// One scale per projection, shared by the projections of one input that vLLM fuses (a layer's
    /// query, key and value; its gate and up): vLLM's `fp8_per_tensor`.
    Fp8PerTensor,
    /// One scale per output channel.
    Fp8PerChannel,
}

impl fmt::Display for Quantization {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Fp8PerTensor => "fp8_per_tensor",
            Self::Fp8PerChannel => "fp8_per_channel",
        })
    }
}

impl FromStr for Quantization {
    type Err = LoadError;

    fn from_str(name: &str) -> Result<Self, LoadError> {
        [Self::Fp8PerTensor, Self::Fp8PerChannel]
            .into_iter()
            .find(|quantization| quantization.to_string() == name)
            .ok_or_else(|| LoadError::InvalidData {
                name: name.into(),
                reason: "a quantization is fp8_per_tensor or fp8_per_channel".into(),
            })
    }
}

/// Projections that read one input and share a tensor scale when quantized online.
const FUSED: [&[&str]; 2] = [&["q_proj", "k_proj", "v_proj"], &["gate_proj", "up_proj"]];

/// Accepted weight-scale spellings, canonical first: both multiply the E4M3 weight.
const SCALE_SPELLINGS: [&str; 2] = ["weight_scale", "weight_scale_inv"];

/// Host E4M3 codes of a channel-scaled `[Out, In]` weight on every chip of `C`.
pub(crate) type Codes<In, Out, C> = HostTensor<f8e4m3, m![{ C }, { m![Out, In] }]>;

/// Host FP32 row scales of a channel-scaled weight on every chip of `C`, each in lane 0 of 8.
pub(crate) type Scales<Out, C> = HostTensor<f32, m![{ C }, { m![Out, 1 # 8] }]>;

/// Host codes and row scales produced by online FP8 quantization.
pub(crate) type Quantized<In, Out, C> = (Codes<In, Out, C>, Scales<Out, C>);

/// A weight's finite FP32 values in whole rows of `inputs`.
pub(crate) struct Finite {
    values: Vec<f32>,
    inputs: usize,
}

impl Finite {
    /// Returns `values` grouped into rows of `inputs`, or `None` if any element is non-finite.
    pub(crate) fn new(values: Vec<f32>, inputs: usize) -> Option<Self> {
        assert!(
            inputs > 0 && values.len().is_multiple_of(inputs),
            "whole rows"
        );
        values
            .iter()
            .all(|value| value.is_finite())
            .then_some(Self { values, inputs })
    }

    /// The largest magnitude across all values.
    pub(crate) fn largest(&self) -> f32 {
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
    pub(crate) fn quantize(self, weight: &Finite, fused: f32) -> (Vec<f8e4m3>, Vec<f32>) {
        let largest = f32::from(f8e4m3::from_f32(f32::MAX));
        let rows = weight.values.chunks_exact(weight.inputs);
        let scales: Vec<f32> = match self {
            Self::Tensor => vec![weight.largest().max(fused) / largest; rows.len()],
            Self::Channel => rows
                .clone()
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

/// A checkpoint's `[out / 128, in / 128]` block scales `grid` in the device form `fp8::Scales`:
/// each block row once per four output rows, each input half's blocks padded to an even count.
pub(crate) fn fp8_block_layout<In: AxisName, Out: AxisName>(grid: &[f32]) -> Vec<f32> {
    let (half, padded) = (In::SIZE / (2 * GROUP), Blocks::<In>::SIZE);
    (0..Out::SIZE / 4)
        .flat_map(|tile| (0..2 * padded).map(move |at| (tile, at / padded, at % padded)))
        .map(|(tile, side, block)| match block < half {
            true => grid[tile * 4 / GROUP * (2 * half) + side * half + block],
            false => 0.0,
        })
        .collect()
}

impl Checkpoint {
    /// Reads the finite `[Out, In]` float weight at `loader`'s current position.
    pub(crate) fn unquantized<In: AxisName, Out: AxisName>(
        &self,
        loader: &mut Loader<'_>,
    ) -> Result<Finite, LoadError> {
        let (name, view) = loader.tensor()?;
        if Self::floats(&view).is_none() {
            return Err(LoadError::InvalidData {
                name,
                reason: format!("stored as {:?}, a load quantizes BF16", view.dtype()),
            });
        }
        let values = Self::value::<f32, m![Out, In], m![Out, In]>(&view, &name)?.into_vec();
        Self::finite(values, In::SIZE, &name)
    }

    /// Validates that `values` are finite in rows of `inputs`.
    pub(crate) fn finite(values: Vec<f32>, inputs: usize, name: &str) -> Result<Finite, LoadError> {
        Finite::new(values, inputs).ok_or_else(|| LoadError::InvalidData {
            name: name.into(),
            reason: "holds a value that is not finite, so it has no scale".into(),
        })
    }

    /// Quantizes `weight` into E4M3 codes and row scales under this checkpoint's granularity,
    /// folding fused sibling projections when tensor-scaled.
    pub(crate) fn channel_scaled<In: AxisName, Out: AxisName, C: M>(
        &self,
        loader: &mut Loader<'_>,
        weight: Finite,
    ) -> Result<Quantized<In, Out, C>, LoadError> {
        let granularity = self.quantization.expect("a load quantizes this checkpoint");
        let fused = match granularity {
            Granularity::Tensor => self.fused(loader)?,
            Granularity::Channel => 0.0,
        };
        let (codes, scales) = granularity.quantize(&weight, fused);
        let name = loader.name();
        let codes = f8e4m3::to_buf(&codes);
        let codes = TensorView::new(Dtype::F8_E4M3, vec![Out::SIZE, In::SIZE], &codes);
        let scales: Vec<u8> = scales
            .iter()
            .flat_map(|scale| scale.to_le_bytes())
            .collect();
        let scales = TensorView::new(Dtype::F32, vec![Out::SIZE], &scales);
        Ok((
            Self::value::<_, m![Out, In], _>(&codes.expect("a code an element"), &name)?,
            Self::value::<_, m![Out, 1 # 8], _>(&scales.expect("a scale a row"), &name)?,
        ))
    }

    fn fused(&self, loader: &mut Loader<'_>) -> Result<f32, LoadError> {
        let name = loader.name();
        let own = name.rsplit('.').next().unwrap_or_default();
        let group = FUSED.iter().find(|group| group.contains(&own));
        let mut siblings = group
            .into_iter()
            .flat_map(|group| group.iter())
            .filter(|&&part| part != own);
        siblings.try_fold(0.0f32, |largest, part| {
            let name = format!("{}.weight", loader.sibling(part));
            loader.read(&name);
            let view = self
                .get(&name)
                .ok_or_else(|| LoadError::Missing(vec![name.clone()]))?;
            let invalid = || LoadError::InvalidData {
                name: name.clone(),
                reason: format!("stored as {:?}, a load quantizes BF16", view.dtype()),
            };
            let values = Self::floats(&view).ok_or_else(invalid)?;
            let inputs = view.shape().last().copied().unwrap_or(1).max(1);
            Ok(largest.max(Self::finite(values, inputs, &name)?.largest()))
        })
    }
}

/// Native E4M3 codes and finite positive channel scales at `loader`'s current position.
pub(crate) fn fp8_channels<In: M, Out: M>(
    loader: &mut Loader<'_>,
) -> Result<(Vec<f8e4m3>, Vec<f32>), LoadError> {
    let (name, weight) = loader.tensor()?;
    let shape = [Out::SIZE, In::SIZE];
    if weight.dtype() != Dtype::F8_E4M3 || weight.shape() != shape {
        return Err(LoadError::InvalidData {
            name,
            reason: format!("expected E4M3 codes of shape {shape:?}"),
        });
    }
    let codes: Vec<_> = weight
        .data()
        .iter()
        .map(|&code| <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]))
        .collect();
    if codes.iter().any(|code| !code.to_f32().is_finite()) {
        return Err(LoadError::InvalidData {
            name,
            reason: "weight codes must be finite".into(),
        });
    }
    let scale_name = loader.sibling("weight_scale");
    loader.read(&scale_name);
    let scale = loader
        .source()
        .get(&scale_name)
        .ok_or_else(|| LoadError::Missing(vec![scale_name.clone()]))?;
    if scale.shape() != [Out::SIZE, 1] || !matches!(scale.dtype(), Dtype::BF16 | Dtype::F32) {
        return Err(LoadError::InvalidData {
            name: scale_name,
            reason: format!(
                "expected BF16 or FP32 channel scales of shape [{}, 1]",
                Out::SIZE
            ),
        });
    }
    let rows = Checkpoint::floats(&scale).expect("scale dtype checked above");
    if rows.iter().any(|scale| !scale.is_finite() || *scale <= 0.0) {
        return Err(LoadError::InvalidData {
            name: scale_name,
            reason: "scale must be finite and positive".into(),
        });
    }
    Ok((codes, rows))
}

/// Native channel scales verified to be exact in BF16 storage without rounding.
pub(crate) fn fp8_channels_bf16<In: M, Out: M>(
    loader: &mut Loader<'_>,
) -> Result<(Vec<f8e4m3>, Vec<bf16>), LoadError> {
    let (codes, scales) = fp8_channels::<In, Out>(loader)?;
    let scales = scales
        .into_iter()
        .map(|scale| {
            let stored = bf16::from_f32(scale);
            if stored.to_f32() == scale {
                Ok(stored)
            } else {
                Err(LoadError::InvalidData {
                    name: loader.sibling("weight_scale"),
                    reason: "channel scale is not exactly representable in BF16 storage".into(),
                })
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((codes, scales))
}

/// Parses an `[out / 128, in / 128]` FP32 or BF16 block-scale grid under one of `names`.
pub(crate) fn fp8_grid<In: M, Out: M>(
    loader: &mut Loader<'_>,
    names: [String; 2],
) -> Result<Vec<f32>, LoadError> {
    let source = loader.source();
    let mut stored = names.iter().filter(|name| source.get(name).is_some());
    let (name, second) = (stored.next(), stored.next());
    let Some(name) = name else {
        loader.read(&names[0]);
        return Err(LoadError::Missing(vec![names[0].clone()]));
    };
    loader.read(name);
    let invalid = |reason: &str| LoadError::InvalidData {
        name: name.clone(),
        reason: reason.into(),
    };
    if second.is_some() {
        return Err(invalid("scale has two spellings"));
    }
    let view = source.get(name).expect("found above");
    let shape = [Out::SIZE.div_ceil(GROUP), In::SIZE.div_ceil(GROUP)];
    if view.shape() != shape {
        return Err(invalid(&format!(
            "expected block scales of shape {shape:?}"
        )));
    }
    let values = match view.dtype() {
        Dtype::F32 | Dtype::BF16 => Checkpoint::floats(&view),
        _ => None,
    };
    let values = values.ok_or_else(|| invalid("expected FP32 or BF16 scales"))?;
    match values.iter().all(|value| value.is_finite() && *value > 0.0) {
        true => Ok(values),
        false => Err(invalid("scale must be finite and positive")),
    }
}

/// Requantizes block-scaled E4M3 codes under each output row's largest block scale.
pub(crate) fn fp8_folded<In: M, Out: M>(
    loader: &mut Loader<'_>,
) -> Result<(Vec<f8e4m3>, Vec<f32>), LoadError> {
    let shape = [Out::SIZE, In::SIZE];
    let mut children = Children::default();
    let codes =
        loader
            .tensor()
            .and_then(|(name, view)| match (view.dtype(), view.shape() == shape) {
                (Dtype::F8_E4M3, true) => Ok(view.data().to_vec()),
                _ => Err(LoadError::InvalidData {
                    name,
                    reason: format!("expected E4M3 codes of shape {shape:?}"),
                }),
            });
    let codes = children.ask(codes)?;
    let names = SCALE_SPELLINGS.map(|spelling| loader.sibling(spelling));
    let blocks = children.ask(fp8_grid::<In, Out>(loader, names))?;
    let (codes, blocks) = children.node(codes.zip(blocks))?;
    let width = In::SIZE.div_ceil(GROUP);
    let rows: Vec<f32> = blocks
        .chunks_exact(width)
        .flat_map(|row| iter::repeat_n(row.iter().copied().fold(0.0, f32::max), GROUP))
        .take(Out::SIZE)
        .collect();
    let folded = codes
        .iter()
        .enumerate()
        .map(|(index, &code)| {
            let (row, column) = (index / In::SIZE, index % In::SIZE);
            let block = blocks[row / GROUP * width + column / GROUP];
            let value = <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]).to_f32();
            f8e4m3::from_f32(value * (block / rows[row]))
        })
        .collect();
    Ok((folded, rows))
}

/// Packed E2M1 codes (`[Out, In / 2]` U8) at `loader`'s current position, replicated on `C`.
pub(crate) fn nvfp4_codes<C: M + 'static, In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostTensor<f4e2m1, m![{ C }, { m![Out, In] }]>, LoadError> {
    let (name, view) = loader.tensor()?;
    let (rows, bytes) = (Out::SIZE, In::SIZE / 2);
    if view.dtype() != Dtype::U8 || view.shape() != [rows, bytes] {
        return Err(LoadError::InvalidData {
            name,
            reason: format!("expected U8 [{rows}, {bytes}], two E2M1 codes a byte"),
        });
    }
    HostTensor::try_from(HostBuffer::from_vec(view.data().repeat(C::SIZE))).map_err(|error| {
        LoadError::InvalidData {
            name,
            reason: error.to_string(),
        }
    })
}

/// Reads `N` finite positive FP32 scalar scales at `leaves`, reporting all absent ones together.
pub(crate) fn nvfp4_scales<const N: usize>(
    loader: &mut Loader<'_>,
    leaves: [&str; N],
) -> Result<[f32; N], LoadError> {
    let mut children = Children::default();
    let read = leaves.into_iter().map(|leaf| {
        let value = loader.field(leaf, leaf, |l| {
            let (name, view) = l.tensor()?;
            let value = match (view.dtype(), view.shape(), view.data()) {
                (Dtype::F32, [] | [1], &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
                _ => {
                    return Err(LoadError::InvalidData {
                        name,
                        reason: "expected one FP32 scale".into(),
                    });
                }
            };
            match value.is_finite() && value > 0.0 {
                true => Ok(value),
                false => Err(LoadError::InvalidData {
                    name,
                    reason: "the scale must be finite and positive".into(),
                }),
            }
        });
        children.ask(value)
    });
    let read = read.collect::<Result<Vec<_>, _>>()?;
    let values = children.node(read.into_iter().collect::<Option<Vec<f32>>>())?;
    Ok(values.try_into().expect("one value per leaf"))
}

/// Packs a single FP32 scale into lane 0 of an 8-lane padded vector on every chip of `C`.
pub(crate) fn nvfp4_factor<C: M + 'static>(
    value: f32,
) -> HostTensor<f32, m![{ C }, { m![1 # 8] }]> {
    HostTensor::from_vec([value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].repeat(C::SIZE))
}

/// Visit `checkpoint`, quantized online when `quantization` requests it.
pub(crate) fn read_quantized<R>(
    checkpoint: &Checkpoint,
    quantization: Option<Quantization>,
    visit: impl FnOnce(&Checkpoint) -> Result<R, LoadError>,
) -> Result<R, LoadError> {
    let granularity = match quantization {
        Some(Quantization::Fp8PerTensor) => Granularity::Tensor,
        Some(Quantization::Fp8PerChannel) => Granularity::Channel,
        None => return visit(checkpoint),
    };
    visit(&checkpoint.quantized(granularity)?)
}

/// Projection weight dtype for `checkpoint`: BF16 for encoders and unquantized checkpoints, U8 for
/// packed NVFP4 codes (W4A4 or W4A16), and F8_E4M3 for all other quantized checkpoints. A decoder
/// checkpoint that declares its quantization only where the engine does not read it is refused
/// rather than taken for BF16; the encoder reads no weight the language model's quantization covers.
pub(crate) fn precision(checkpoint: &Checkpoint, is_encoder: bool) -> Result<Dtype, LoadError> {
    if is_encoder {
        return Ok(Dtype::BF16);
    }
    let declaration = checkpoint.declaration()?;
    if declaration.is_none() && checkpoint.quantization().is_none() {
        return Ok(Dtype::BF16);
    }
    let algo = declaration
        .and_then(|declared| declared.get("quant_algo"))
        .and_then(Value::as_str);
    Ok(match algo {
        Some("NVFP4" | "W4A16_NVFP4") => Dtype::U8,
        _ => Dtype::F8_E4M3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Quantization names round-trip through Display and FromStr; unknown names are invalid.
    #[test]
    fn parses_quantization_names() {
        for quantization in [Quantization::Fp8PerTensor, Quantization::Fp8PerChannel] {
            let parsed: Quantization = quantization.to_string().parse().unwrap();
            assert_eq!(parsed, quantization);
        }
        assert!(matches!(
            "int4".parse::<Quantization>(),
            Err(LoadError::InvalidData { name, .. }) if name == "int4"
        ));
    }
}
