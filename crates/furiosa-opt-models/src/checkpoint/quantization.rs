//! Host-side FP8 and NVFP4 checkpoint conversion helpers for load-time quantization and packing.
//!
//! - Online FP8 quantization computes E4M3 codes and row scales from BF16 weights under a
//!   [`Granularity`], fusing shared-input projections (`q/k/v`, `gate/up`) for tensor scaling.
//! - Native FP8 and NVFP4 helpers parse codes, channel scales, block-scale grids, and tensor
//!   scales through [`Loader`].

use std::iter;

use furiosa_opt_kernels::tensor::form::fp8::{GROUP, Granularity};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use safetensors::tensor::TensorView;

use super::{Checkpoint, Children, LoadError, Loader};
use crate::tensor::Dtype;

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

/// Quantizes `weight` into E4M3 codes and per-row FP32 scales under `granularity`.
pub(crate) fn quantize(
    granularity: Granularity,
    weight: &Finite,
    fused: f32,
) -> (Vec<f8e4m3>, Vec<f32>) {
    let largest = f32::from(f8e4m3::from_f32(f32::MAX));
    let rows = weight.values.chunks_exact(weight.inputs);
    let scales: Vec<f32> = match granularity {
        Granularity::Tensor => vec![weight.largest().max(fused) / largest; rows.len()],
        Granularity::Channel => rows
            .clone()
            .map(|row| Finite::magnitude(row) / largest)
            .collect(),
    };
    let codes = rows
        .zip(&scales)
        .flat_map(|(row, &scale)| {
            let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            row.iter()
                .map(move |value| f8e4m3::from_f32((value * reciprocal).min(largest).max(-largest)))
        })
        .collect();
    (codes, scales)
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
        let (codes, scales) = quantize(granularity, &weight, fused);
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

/// E4M3 codes under one scale an output row: the checkpoint's own, or its blocks folded.
pub(crate) fn fp8_rows<In: M, Out: M>(
    loader: &mut Loader<'_>,
) -> Result<(Vec<f8e4m3>, Vec<f32>), LoadError> {
    let scale = loader.source().get(&loader.sibling("weight_scale"));
    match scale.is_some_and(|scale| scale.shape() == [Out::SIZE, 1]) {
        true => fp8_channels::<In, Out>(loader),
        false => fp8_folded::<In, Out>(loader),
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
