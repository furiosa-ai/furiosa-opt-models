//! [`Load`] of [`Scaled`] weights of E2M1 codes, whose block scales are E4M3 and tensor scales FP32.

use std::marker::PhantomData;

use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::quantization::{
    Activations, CodePanels, InputScales, PANEL, Quantization, ScalePanels, ScalePoint, Scaled,
    WeightShape,
};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use crate::Error;
use crate::checkpoint::codec::TensorView;
use crate::checkpoint::codec::positive;
use crate::checkpoint::load::{Target, padded};
use crate::checkpoint::tree::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::Dtype;

/// Reads `N` finite positive FP32 scalar scales at `leaves`, reporting all absent ones together.
pub(in crate::checkpoint::load) fn scales<const N: usize>(
    loader: &mut Loader<'_>,
    leaves: [&str; N],
) -> Result<[f32; N], Error> {
    let mut children = Children::default();
    let read = leaves.into_iter().map(|leaf| {
        let value = loader.field(leaf, leaf, |l| {
            let (name, view) = l.tensor()?;
            let scale = match (view.dtype(), view.shape(), view.data()) {
                (Dtype::F32, [] | [1], &[a, b, c, d]) => positive(f32::from_le_bytes([a, b, c, d])),
                _ => Err("expected one FP32 scale".into()),
            };
            scale.map_err(|reason| Error::InvalidData { name, reason })
        });
        children.ask(value)
    });
    let read = read.collect::<Result<Vec<_>, _>>()?;
    let values = children.node(read.into_iter().collect::<Option<Vec<f32>>>())?;
    Ok(values.try_into().expect("one value per leaf"))
}

/// An NVFP4 weight whose codes, two a byte, the checkpoint stores as `name`, and whose tensor
/// scales `extra` loads. `lay` puts `Out` rows of equal bytes in the order of the leaves.
fn load<
    In: AxisName,
    Out: AxisName,
    Codes: M + 'static,
    Scales: M + 'static,
    W,
    S,
    const Q: Quantization,
    Extra,
>(
    loader: &mut Loader<'_>,
    name: &str,
    lay: fn(&[u8]) -> Vec<u8>,
    extra: impl FnOnce(&mut Loader<'_>) -> Result<Extra, Error>,
) -> Result<Scaled<W, S, Q, Extra>, Error>
where
    W: Target<Reader<HostTensor<f4e2m1, m![{ Chip }, { Codes }]>>>,
    S: Target<Reader<HostTensor<f8e4m3, Scales>>>,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let codes = children.ask(l.field("codes", name, |l| {
            l.leaf(|l| {
                let (rows, bytes) = (Out::SIZE, In::SIZE / 2);
                l.reader(
                    |dtype, stored| match dtype == Dtype::U8 && stored == [rows, bytes] {
                        true => Ok(()),
                        false => Err(format!(
                            "expected U8 [{rows}, {bytes}], two E2M1 codes a byte"
                        )),
                    },
                    move |view| TensorView::packed(lay(view.data()).repeat(Chip::SIZE)),
                )
            })
        }))?;
        let scales = children.ask(l.field("scales", "weight_scale", |l| {
            l.leaf(|l| {
                let shape = [Out::SIZE, In::SIZE / 16];
                l.reader(
                    |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
                        true => Ok(()),
                        false => Err(format!("expected F8_E4M3 {shape:?}")),
                    },
                    move |view| match view.data().iter().any(|&v| v & 0x7f == 0x7f || v > 0x80) {
                        true => Err("block scales must be finite and nonnegative".into()),
                        false => TensorView::packed(lay(view.data())),
                    },
                )
            })
        }))?;
        let extra = children.ask(l.field("extra", "", extra))?;
        let ((codes, scales), extra) = children.node(codes.zip(scales).zip(extra))?;
        Ok(Scaled {
            codes,
            scales,
            extra,
        })
    })
}

/// A compressed-tensors projection, whose global scale divides each coefficient.
impl<In: AxisName, Out: AxisName, S, T: Load> Load
    for Scaled<
        Source<f4e2m1, Chip, m![Out, In]>,
        S,
        { Quantization::nvfp4(Activations::Bf16, ScalePoint::Early) },
        T,
    >
where
    S: Target<Reader<HostTensor<f8e4m3, m![Out, In / 16]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<In, Out, m![Out, In], _, _, _, _, _>(loader, "weight_packed", <[u8]>::to_vec, |l| {
            l.ignore("input_scale");
            l.ignore("input_global_scale");
            l.field("scale", "weight_global_scale", T::load)
        })
    }
}

/// A ModelOpt projection of BF16 inputs, whose weight tensor scale multiplies the reduced sum.
impl<In: AxisName, Out: AxisName, S, T: Load> Load
    for Scaled<
        Source<f4e2m1, Chip, m![Out, In]>,
        S,
        { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) },
        (T, ()),
    >
where
    S: Target<Reader<HostTensor<f8e4m3, m![Out, In / 16]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<In, Out, m![Out, In], _, _, _, _, _>(loader, "weight", <[u8]>::to_vec, |l| {
            l.ignore("input_scale");
            l.ignore("input_global_scale");
            Ok((l.field("scale", "weight_scale_2", T::load)?, ()))
        })
    }
}

/// A ModelOpt projection whose inputs quantize too, by the checkpoint's calibrated input scale.
impl<In: AxisName, Out: AxisName, S, T> Load
    for Scaled<
        Source<f4e2m1, Chip, m![Out, In]>,
        S,
        { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
        (T, InputScales<T>),
    >
where
    S: Target<Reader<HostTensor<f8e4m3, m![Out, In / 16]>>>,
    (T, T, T): Target<(
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<In, Out, m![Out, In], _, _, _, _, _>(loader, "weight", <[u8]>::to_vec, calibrated)
    }
}

/// The same projection, which the kernel reads panel by panel.
impl<In: AxisName, Out: AxisName, S, T> Load
    for Scaled<
        Source<f4e2m1, Chip, CodePanels<In, Out>>,
        S,
        { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
        (T, InputScales<T>),
    >
where
    S: Target<Reader<HostTensor<f8e4m3, ScalePanels<In, Out>>>>,
    (T, T, T): Target<(
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<In, Out, CodePanels<In, Out>, _, _, _, _, _>(
            loader,
            "weight",
            |rows| {
                let (row, panels) = (rows.len() / Out::SIZE, In::SIZE / PANEL);
                let width = row / panels;
                (0..panels)
                    .into_par_iter()
                    .flat_map_iter(|at| {
                        (rows.chunks_exact(row)).flat_map(move |row| &row[at * width..][..width])
                    })
                    .copied()
                    .collect()
            },
            calibrated,
        )
    }
}

/// A ModelOpt projection of BF16 inputs that the kernel reads tile by tile.
impl<I: AxisName, O: AxisName, W, B, T> Load
    for Scaled<
        W,
        B,
        { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) },
        (T, WeightShape<I, O>),
    >
where
    W: Target<Reader<HostTensor<f4e2m1, m![{ Chip }, { m![O, I] }]>>>,
    B: Target<Reader<HostTensor<f8e4m3, m![O, I / 16]>>>,
    T: Target<Reader<HostTensor<f32, m![1 # 8]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<I, O, m![O, I], _, _, _, _, _>(loader, "weight", <[u8]>::to_vec, |l| {
            Ok((
                l.leaf(|l| {
                    let [_, output] = scales(l, ["input_scale", "weight_scale_2"])?;
                    Ok(Reader::ready(padded::<8>([output])).host())
                })?,
                PhantomData,
            ))
        })
    }
}

/// The scale of the outputs of a projection whose inputs quantize, and those of its inputs.
fn calibrated<T>(loader: &mut Loader<'_>) -> Result<(T, InputScales<T>), Error>
where
    (T, T, T): Target<(
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
        Reader<HostTensor<f32, m![{ Chip }, { m![1 # 8] }]>>,
    )>,
{
    let (output, global, restore) = loader.leaf(|l| {
        let [input, weight] = scales(l, ["input_scale", "weight_scale_2"])?;
        let global = 1.0 / input;
        let scale = |scale: f32| match positive(scale) {
            Ok(scale) => Ok(Reader::ready(padded::<8>([scale])).host()),
            Err(reason) => Err(Error::InvalidData {
                name: l.name(),
                reason: format!(
                    "input_scale {input:e} and weight_scale_2 {weight:e} derive {scale:e}: {reason}"
                ),
            }),
        };
        Ok((scale(input * weight)?, scale(global)?, scale(1.0 / global)?))
    })?;
    Ok((output, InputScales { global, restore }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::checkpoint::tree::stage;
    use crate::tensor::{Tensor, host};
    use furiosa_opt_kernels::tensor::memory::Memory;
    use std::collections::BTreeMap;

    axes![In = 128, Out = 256];

    type Scale<X> = <X as Memory>::Tensor<f32, Chip, m![1 # 8]>;
    type Calibrated<X = furiosa_opt_kernels::tensor::memory::Dram> = Scaled<
        <X as Memory>::Tensor<f4e2m1, Chip, m![Out, In]>,
        <X as Memory>::Tensor<f8e4m3, Chip, m![Out, In / 16]>,
        { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
        (Scale<X>, InputScales<Scale<X>>),
    >;

    /// Two scales that are finite and positive are refused when one derived from them is not.
    #[test]
    fn refuses_scales_that_derive_no_finite_positive_scale() -> Result<(), Error> {
        let mut missed = Vec::new();
        for (input, weight, valid) in [
            (0.5, 2.0, true),
            (1e-40, 1.0, false),
            (1e30, 1e30, false),
            (1e-30, 1e-30, false),
        ] {
            let scale = |scale: f32| (scale.to_le_bytes().to_vec(), vec![], Dtype::F32);
            let tensors = [
                ("weight", (vec![0; 256 * 64], vec![256, 64], Dtype::U8)),
                (
                    "weight_scale",
                    (vec![0x38; 256 * 8], vec![256, 8], Dtype::F8E4M3),
                ),
                ("input_scale", scale(input)),
                ("weight_scale_2", scale(weight)),
            ];
            let stored = (tensors.into_iter())
                .map(|(name, (bytes, shape, dtype))| {
                    let tensor = Tensor::<host::Storage>::from_bytes(bytes, shape, dtype)?;
                    Ok((format!("proj.{name}"), tensor))
                })
                .collect::<Result<BTreeMap<_, _>, Error>>()?;
            let staged = Loader::new(&Checkpoint::from_tensors(stored))
                .load_at::<Calibrated<host::Storage>>("proj")
                .and_then(|tree| stage::<Calibrated>(&tree));
            let expected = match &staged {
                Ok(_) => valid,
                Err(Error::InvalidData { name, .. }) => !valid && name == "proj",
                Err(_) => false,
            };
            if !expected {
                missed.push(format!("{input:e} * {weight:e}: {:?}", staged.err()));
            }
        }
        assert!(missed.is_empty(), "{missed:#?}");
        Ok(())
    }
}
