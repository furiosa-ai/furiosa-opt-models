//! Host-side FP8 and NVFP4 checkpoint conversion helpers for load-time quantization and packing.
//!
//! - [`Quantization`] names the online FP8 forms a load may ask for, and computes their E4M3 codes
//!   and row scales from BF16 weights, fusing shared-input projections (`q/k/v`, `gate/up`) for
//!   tensor scaling.
//! - [`read_quantized`] and [`precision`] give a load its source and projection dtype.
//! - Native FP8 and NVFP4 helpers parse codes, channel scales, block-scale grids, and tensor
//!   scales through [`Loader`].
//! - Each helper checks headers and returns a [`Reader`], which converts the values and refuses
//!   those that are not finite or positive when a transfer runs it.

use std::fmt;
use std::iter;
use std::str::FromStr;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::quantization::fp8::{Blocks, GROUP};
use furiosa_opt_std::prelude::*;

use super::config::{self, quantization::Scheme};
use super::{Checkpoint, Children, Loader, Reader, View};
use crate::Error;
use crate::tensor::{Dtype, TensorView};

/// The quantization a load gives the projections of a checkpoint that stores them in BF16: E4M3
/// codes, restored to BF16 before each contraction, under FP32 scales of the largest magnitude
/// over 448, each value times its scale's reciprocal rounded to nearest even.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        [Self::Fp8PerTensor, Self::Fp8PerChannel]
            .into_iter()
            .find(|quantization| quantization.to_string() == name)
            .ok_or_else(|| Error::InvalidData {
                name: name.into(),
                reason: "a quantization is fp8_per_tensor or fp8_per_channel".into(),
            })
    }
}

/// Projections that read one input and share a tensor scale when quantized online.
const FUSED: [&[&str]; 2] = [&["q_proj", "k_proj", "v_proj"], &["gate_proj", "up_proj"]];

/// Accepted weight-scale spellings, canonical first: both multiply the E4M3 weight.
pub(crate) const SCALE_SPELLINGS: [&str; 2] = ["weight_scale", "weight_scale_inv"];

/// The largest finite E4M3 value.
fn largest_code() -> f32 {
    f8e4m3::from_f32(f32::MAX).to_f32()
}

const NOT_FINITE: &str = "holds a value that is not finite, so it has no scale";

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

    /// The E4M3 codes of the rows under `scales`: each value times the reciprocal of its row's scale,
    /// saturated, to nearest even; a row of scale zero has zero codes.
    pub(crate) fn codes(&self, scales: &[f32]) -> Vec<f8e4m3> {
        let largest = largest_code();
        let rows = self.values.chunks_exact(self.inputs).zip(scales);
        rows.flat_map(|(row, &scale)| {
            let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            row.iter()
                .map(move |value| f8e4m3::from_f32((value * reciprocal).min(largest).max(-largest)))
        })
        .collect()
    }

    fn magnitude(values: &[f32]) -> f32 {
        values
            .iter()
            .fold(0.0f32, |max, value| max.max(value.abs()))
    }
}

impl Quantization {
    /// Each row's FP32 scale, as frameworks quantize online: a part's largest magnitude over 448, a
    /// tensor's part also covering `fused`, the largest magnitude of the weights fused with it.
    pub(crate) fn scales(self, weight: &Finite, fused: f32) -> Vec<f32> {
        let rows = weight.values.chunks_exact(weight.inputs);
        match self {
            Self::Fp8PerTensor => vec![weight.largest().max(fused) / largest_code(); rows.len()],
            Self::Fp8PerChannel => rows
                .map(|row| Finite::magnitude(row) / largest_code())
                .collect(),
        }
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

/// Where the E4M3 codes and FP32 row scales of a channel-scaled projection come from.
pub(crate) enum QuantizedSource {
    /// The checkpoint stores both.
    Stored {
        codes: Reader<Vec<f8e4m3>>,
        scales: Reader<Vec<f32>>,
    },
    /// The load computes both from the BF16 weight the checkpoint stores.
    Online(OnlineQuantizer),
}

/// A BF16 weight, how a load quantizes it, and the largest magnitudes of the weights fused with it.
#[derive(Clone)]
pub(crate) struct OnlineQuantizer {
    quantization: Quantization,
    weight: Reader<Finite>,
    fused: Arc<[Reader<f32>]>,
}

impl OnlineQuantizer {
    fn read(&self) -> Result<(Finite, Vec<f32>), Error> {
        // One sibling's values at a time, and none while the weight's own are held.
        let mut largest = 0.0f32;
        for sibling in &*self.fused {
            largest = largest.max(sibling()?);
        }
        let weight = (self.weight)()?;
        let scales = self.quantization.scales(&weight, largest);
        Ok((weight, scales))
    }
}

impl QuantizedSource {
    /// The `[Out, In]` projection at `loader`'s current position.
    pub(crate) fn load<In: AxisName, Out: AxisName>(
        loader: &mut Loader<'_>,
    ) -> Result<Self, Error> {
        let source = loader.source();
        if let Some(quantization) = source.quantization() {
            return loader
                .field("weight", "weight", |l| {
                    let weight = source.unquantized::<In, Out>(l)?;
                    Ok(Self::Online(OnlineQuantizer {
                        quantization,
                        weight,
                        fused: Vec::new().into(),
                    }))
                })
                .and_then(|online| online.fused(loader));
        }
        let mut children = Children::default();
        let codes = children.ask(loader.field("weight", "weight", |l| {
            source.host::<f8e4m3, m![Out, In], m![Out, In]>(l)
        }))?;
        let scales = children.ask(loader.field("weight_scale", "weight_scale", |l| {
            source.host::<f32, m![Out], m![Out]>(l)
        }))?;
        let (codes, scales) = children.node(codes.zip(scales))?;
        Ok(Self::Stored {
            codes: Arc::new(move || Ok(codes()?.into_vec())),
            scales: Arc::new(move || Ok(scales()?.into_vec())),
        })
    }

    /// This source with the weights fused with the one `loader` is at.
    fn fused(self, loader: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(match self {
            Self::Online(online) if online.quantization == Quantization::Fp8PerTensor => {
                Self::Online(OnlineQuantizer {
                    fused: loader.source().fused(loader)?.into(),
                    ..online
                })
            }
            source => source,
        })
    }

    /// Readers of the codes and of the row scales, neither of which holds the other's values.
    pub(crate) fn readers(self) -> (Reader<Vec<f8e4m3>>, Reader<Vec<f32>>) {
        match self {
            Self::Stored { codes, scales } => (codes, scales),
            Self::Online(online) => {
                let scaled = online.clone();
                (
                    Arc::new(move || {
                        let (weight, scales) = online.read()?;
                        Ok(weight.codes(&scales))
                    }),
                    Arc::new(move || Ok(scaled.read()?.1)),
                )
            }
        }
    }
}

impl View<'_> {
    /// A reader of the finite `[Out, In]` float weight at `loader`'s current position.
    pub(crate) fn unquantized<In: AxisName, Out: AxisName>(
        &self,
        loader: &mut Loader<'_>,
    ) -> Result<Reader<Finite>, Error> {
        let (name, (dtype, _)) = loader.header()?;
        if !dtype.is_float() {
            return Err(Error::InvalidData {
                name,
                reason: format!("stored as {dtype}, a load quantizes BF16"),
            });
        }
        let values = self.host::<f32, m![Out, In], m![Out, In]>(loader)?;
        Ok(Arc::new(move || {
            Finite::new(values()?.into_vec(), In::SIZE).ok_or_else(|| Error::InvalidData {
                name: name.clone(),
                reason: NOT_FINITE.into(),
            })
        }))
    }

    /// Readers of the largest magnitude of each weight fused with the one `loader` is at.
    fn fused(&self, loader: &mut Loader<'_>) -> Result<Vec<Reader<f32>>, Error> {
        let name = loader.name();
        let own = name.rsplit('.').next().unwrap_or_default();
        let group = FUSED.iter().find(|group| group.contains(&own));
        let siblings = group
            .into_iter()
            .flat_map(|group| group.iter())
            .filter(|&&part| part != own);
        siblings
            .map(|part| {
                let name = format!("{}.weight", loader.sibling(part));
                loader.reader_of(
                    name,
                    |dtype, _| match dtype.is_float() {
                        true => Ok(()),
                        false => Err(format!("stored as {dtype}, a load quantizes BF16")),
                    },
                    |view| {
                        let values = Checkpoint::floats(view).expect("a float dtype was admitted");
                        let inputs = view.shape().last().copied().unwrap_or(1).max(1);
                        let weight = Finite::new(values, inputs);
                        Ok(weight.ok_or(NOT_FINITE)?.largest())
                    },
                )
            })
            .collect()
    }
}

/// Readers of the native E4M3 codes at `loader`'s current position and of their finite positive
/// channel scales.
pub(crate) fn fp8_channels<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error> {
    let shape = [Out::SIZE, In::SIZE];
    let codes = loader.reader(
        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
            true => Ok(()),
            false => Err(format!("expected E4M3 codes of shape {shape:?}")),
        },
        |view| {
            let codes: Vec<f8e4m3> = view
                .data()
                .iter()
                .map(|&code| <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]))
                .collect();
            match codes.iter().all(|code| code.to_f32().is_finite()) {
                true => Ok(codes),
                false => Err("weight codes must be finite".into()),
            }
        },
    )?;
    let scales = loader.reader_of(
        loader.sibling("weight_scale"),
        |dtype, stored| match stored == [Out::SIZE, 1] && scale_dtype(dtype) {
            true => Ok(()),
            false => Err(format!(
                "expected BF16 or FP32 channel scales of shape [{}, 1]",
                Out::SIZE
            )),
        },
        positive,
    )?;
    Ok((codes, scales))
}

/// Whether channel and block scales are stored in `dtype`.
fn scale_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Bf16 | Dtype::F32)
}

/// The scales `view` stores as [`scale_dtype`] admits, each finite and positive.
fn positive(view: &TensorView<'_>) -> Result<Vec<f32>, String> {
    let scales = Checkpoint::floats(view).expect("a scale dtype was admitted");
    match scales.iter().all(|scale| scale.is_finite() && *scale > 0.0) {
        true => Ok(scales),
        false => Err("scale must be finite and positive".into()),
    }
}

/// [`fp8_channels`] whose scales are read into BF16, refused unless each is exact there.
pub(crate) fn fp8_channels_bf16<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<bf16>>), Error> {
    let (codes, scales) = fp8_channels::<In, Out>(loader)?;
    let name = loader.sibling("weight_scale");
    let scales: Reader<Vec<bf16>> = Arc::new(move || {
        let stored = scales()?;
        let scales: Vec<bf16> = stored.iter().map(|&scale| bf16::from_f32(scale)).collect();
        match scales
            .iter()
            .zip(&stored)
            .all(|(held, &scale)| held.to_f32() == scale)
        {
            true => Ok(scales),
            false => Err(Error::InvalidData {
                name: name.clone(),
                reason: "channel scale is not exactly representable in BF16 storage".into(),
            }),
        }
    });
    Ok((codes, scales))
}

/// A reader of the `[out / 128, in / 128]` FP32 or BF16 block-scale grid under one of `names`.
pub(crate) fn fp8_grid<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
    names: [String; 2],
) -> Result<Reader<Vec<f32>>, Error> {
    let source = loader.source();
    let [canonical, alias] = names;
    let name = match (source.contains(&canonical), source.contains(&alias)) {
        (true, true) => {
            loader.read(&canonical);
            return Err(Error::InvalidData {
                name: canonical,
                reason: "scale has two spellings".into(),
            });
        }
        (false, true) => alias,
        _ => canonical,
    };
    let shape = [Out::SIZE.div_ceil(GROUP), In::SIZE.div_ceil(GROUP)];
    loader.reader_of(
        name,
        |dtype, stored| {
            if stored != shape {
                return Err(format!("expected block scales of shape {shape:?}"));
            }
            match scale_dtype(dtype) {
                true => Ok(()),
                false => Err("expected FP32 or BF16 scales".into()),
            }
        },
        positive,
    )
}

/// Readers of block-scaled E4M3 codes requantized under each output row's largest block scale, and
/// of those row scales.
pub(crate) fn fp8_folded<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error> {
    /// The largest scale of each of `rows` output rows, whose blocks lie `width` a grid row.
    fn largest(blocks: &[f32], width: usize, rows: usize) -> Vec<f32> {
        blocks
            .chunks_exact(width)
            .flat_map(|row| iter::repeat_n(row.iter().copied().fold(0.0, f32::max), GROUP))
            .take(rows)
            .collect()
    }

    let shape = [Out::SIZE, In::SIZE];
    let mut children = Children::default();
    let codes = children.ask(loader.reader(
        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
            true => Ok(()),
            false => Err(format!("expected E4M3 codes of shape {shape:?}")),
        },
        |view| Ok(view.data().to_vec()),
    ))?;
    let names = SCALE_SPELLINGS.map(|spelling| loader.sibling(spelling));
    let blocks = children.ask(fp8_grid::<In, Out>(loader, names))?;
    let (codes, blocks) = children.node(codes.zip(blocks))?;
    let (width, inputs, outputs) = (In::SIZE.div_ceil(GROUP), In::SIZE, Out::SIZE);
    let grid = Arc::clone(&blocks);
    let folded: Reader<Vec<f8e4m3>> = Arc::new(move || {
        let blocks = grid()?;
        let rows = largest(&blocks, width, outputs);
        let folded = codes()?
            .iter()
            .enumerate()
            .map(|(index, &code)| {
                let (row, column) = (index / inputs, index % inputs);
                let block = blocks[row / GROUP * width + column / GROUP];
                let value = <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]).to_f32();
                f8e4m3::from_f32(value * (block / rows[row]))
            })
            .collect();
        Ok(folded)
    });
    let rows: Reader<Vec<f32>> = Arc::new(move || Ok(largest(&blocks()?, width, outputs)));
    Ok((folded, rows))
}

/// A reader of the packed E2M1 codes (`[Out, In / 2]` U8) at `loader`'s current position,
/// replicated on `C`.
pub(crate) fn nvfp4_codes<C: M + 'static, In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<Reader<HostTensor<f4e2m1, m![{ C }, { m![Out, In] }]>>, Error> {
    let (rows, bytes) = (Out::SIZE, In::SIZE / 2);
    loader.reader(
        |dtype, stored| match dtype == Dtype::U8 && stored == [rows, bytes] {
            true => Ok(()),
            false => Err(format!(
                "expected U8 [{rows}, {bytes}], two E2M1 codes a byte"
            )),
        },
        |view| Checkpoint::packed(view.data().repeat(C::SIZE)),
    )
}

/// Reads `N` finite positive FP32 scalar scales at `leaves`, reporting all absent ones together.
pub(crate) fn nvfp4_scales<const N: usize>(
    loader: &mut Loader<'_>,
    leaves: [&str; N],
) -> Result<[f32; N], Error> {
    let mut children = Children::default();
    let read = leaves.into_iter().map(|leaf| {
        let value = loader.field(leaf, leaf, |l| {
            let (name, view) = l.tensor()?;
            let value = match (view.dtype(), view.shape(), view.data()) {
                (Dtype::F32, [] | [1], &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
                _ => {
                    return Err(Error::InvalidData {
                        name,
                        reason: "expected one FP32 scale".into(),
                    });
                }
            };
            match value.is_finite() && value > 0.0 {
                true => Ok(value),
                false => Err(Error::InvalidData {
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

/// Visit `source`, quantized online when `quantization` requests it.
pub(crate) fn read_quantized<R>(
    source: View<'_>,
    quantization: Option<Quantization>,
    visit: impl FnOnce(View<'_>) -> Result<R, Error>,
) -> Result<R, Error> {
    match quantization {
        Some(quantization) => visit(source.quantized(quantization)?),
        None => visit(source),
    }
}

/// The dtype of `source`'s projection weights: that of the scheme its config declares, or E4M3 where
/// the load quantizes them, else BF16.
pub(crate) fn precision(source: View<'_>) -> Result<Dtype, Error> {
    let declared = source
        .declaration()?
        .map(config::quantization::Quantization::read)
        .transpose()
        .map_err(|refusal| refusal.at("config.json:quantization_config"))?;
    Ok(match (declared, source.quantization()) {
        (Some(declared), _) => match declared.scheme {
            Scheme::Nvfp4 => Dtype::U8,
            Scheme::Block | Scheme::ChannelToken => Dtype::F8E4M3,
        },
        (None, Some(_)) => Dtype::F8E4M3,
        (None, None) => Dtype::Bf16,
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

    fn quantize(
        quantization: Quantization,
        rows: &[[u16; 8]],
        fused: f32,
    ) -> (Vec<f8e4m3>, Vec<f32>) {
        let weight = weight(rows);
        let scales = quantization.scales(&weight, fused);
        (weight.codes(&scales), scales)
    }

    fn bits(scales: &[f32]) -> Vec<u32> {
        scales.iter().map(|scale| scale.to_bits()).collect()
    }

    /// The codes and scales of each quantization equal the frameworks' quantizers', and a value at a
    /// midpoint rounds as the reciprocal puts it: `0.3046875` under the scale of `1.625` is 88.
    #[test]
    fn quantizes_as_the_frameworks_quantizers() {
        let (codes, scales) = quantize(Quantization::Fp8PerTensor, &WEIGHT, 0.0);
        assert_eq!(f8e4m3::to_buf(&codes), TENSOR.0.as_flattened());
        assert_eq!(bits(&scales), [TENSOR.1; 4]);
        let (codes, scales) = quantize(Quantization::Fp8PerChannel, &WEIGHT, 0.0);
        assert_eq!(f8e4m3::to_buf(&codes), CHANNEL.0.as_flattened());
        assert_eq!(bits(&scales), CHANNEL.1);
        let pair = Finite::new(vec![1.625, 0.3046875], 2).unwrap();
        let codes = pair.codes(&Quantization::Fp8PerTensor.scales(&pair, 0.0));
        assert_eq!(
            f8e4m3::to_buf(&codes),
            f8e4m3::to_buf(&[448.0, 88.0].map(f8e4m3::from_f32))
        );
    }

    /// A tensor scale covers the weights fused with it; a part of zeros keeps zero codes.
    #[test]
    fn shares_a_tensor_scale_with_fused_weights() {
        let (codes, scales) = quantize(Quantization::Fp8PerTensor, &WEIGHT[..1], 448.0);
        assert_eq!(scales, [1.0]);
        let expected: Vec<f8e4m3> = WEIGHT[0]
            .iter()
            .map(|&bits| f8e4m3::from_f32(bf16::from_bits(bits).to_f32()))
            .collect();
        assert_eq!(f8e4m3::to_buf(&codes), f8e4m3::to_buf(&expected));
        let zeros = Finite::new(vec![0.0; 8], 4).unwrap();
        for quantization in [Quantization::Fp8PerTensor, Quantization::Fp8PerChannel] {
            let scales = quantization.scales(&zeros, 0.0);
            let codes = zeros.codes(&scales);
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
            Err(Error::InvalidData { name, .. }) if name == "int4"
        ));
    }
}
