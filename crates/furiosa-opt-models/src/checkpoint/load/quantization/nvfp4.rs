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
use crate::checkpoint::codec::positive;
use crate::checkpoint::load::{HostReader, Target, padded};
use crate::checkpoint::tree::Leaf;
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::{Dtype, TensorView};

/// An order in which a kernel stores an NVFP4 weight's codes, and its block scales with them.
trait CodeMatrix: M + Sized + 'static {
    type In: AxisName;
    type Out: AxisName;
    /// One scale for each 16 inputs of an output.
    type Scales: M + 'static;

    /// A checkpoint's values, `Out` rows of equal bytes, in this order.
    fn lay(rows: &[u8]) -> Vec<u8>;
}

impl<In: AxisName, Out: AxisName> CodeMatrix for m![Out, In] {
    type In = In;
    type Out = Out;
    type Scales = m![Out, In / 16];

    fn lay(rows: &[u8]) -> Vec<u8> {
        rows.to_vec()
    }
}

impl<In: AxisName, Out: AxisName> CodeMatrix for CodePanels<In, Out> {
    type In = In;
    type Out = Out;
    type Scales = ScalePanels<In, Out>;

    fn lay(rows: &[u8]) -> Vec<u8> {
        let (row, panels) = (rows.len() / Out::SIZE, In::SIZE / PANEL);
        let width = row / panels;
        (0..panels)
            .into_par_iter()
            .flat_map_iter(|at| {
                (rows.chunks_exact(row)).flat_map(move |row| &row[at * width..][..width])
            })
            .copied()
            .collect()
    }
}

/// A reader of the packed E2M1 codes (`[Out, In / 2]` U8) at `loader`'s current position, in the
/// order `E`, replicated on `C`.
fn codes<C: M + 'static, E: CodeMatrix>(
    loader: &mut Loader<'_>,
) -> Result<Reader<HostTensor<f4e2m1, m![{ C }, { E }]>>, Error> {
    let (rows, bytes) = (E::Out::SIZE, E::In::SIZE / 2);
    loader.reader(
        |dtype, stored| match dtype == Dtype::U8 && stored == [rows, bytes] {
            true => Ok(()),
            false => Err(format!(
                "expected U8 [{rows}, {bytes}], two E2M1 codes a byte"
            )),
        },
        |view| TensorView::packed(E::lay(view.data()).repeat(C::SIZE)),
    )
}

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

/// An NVFP4 weight's scales, one for each 16 inputs of an output, in the order of codes `E`.
fn block_scales<E: CodeMatrix>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, E::Scales>, Error> {
    let shape = [E::Out::SIZE, E::In::SIZE / 16];
    loader.reader(
        |dtype, stored| match dtype == Dtype::F8E4M3 && stored == shape {
            true => Ok(()),
            false => Err(format!("expected F8_E4M3 {shape:?}")),
        },
        |view| match view.data().iter().any(|&v| v & 0x7f == 0x7f || v > 0x80) {
            true => Err("block scales must be finite and nonnegative".into()),
            false => TensorView::packed(E::lay(view.data())),
        },
    )
}

/// An NVFP4 weight whose codes the checkpoint stores as `name` and whose tensor scales `extra`
/// loads.
fn load<E: CodeMatrix, W, S, const Q: Quantization, Extra>(
    loader: &mut Loader<'_>,
    name: &str,
    extra: impl FnOnce(&mut Loader<'_>) -> Result<Extra, Error>,
) -> Result<Scaled<W, S, Q, Extra>, Error>
where
    W: Target<HostReader<f4e2m1, m![{ Chip }, { E }]>>,
    S: Target<HostReader<f8e4m3, E::Scales>>,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let codes = children.ask(l.field("codes", name, |l| l.leaf(codes::<Chip, E>)))?;
        let scales =
            children.ask(l.field("scales", "weight_scale", |l| l.leaf(block_scales::<E>)))?;
        let extra = children.ask(l.field("extra", "", extra))?;
        let ((codes, scales), extra) = children.node(codes.zip(scales).zip(extra))?;
        Ok(Scaled {
            codes,
            scales,
            extra,
        })
    })
}

/// The input calibration that a projection of BF16 inputs has no use for.
fn ignore_inputs(loader: &mut Loader<'_>) {
    loader.ignore("input_scale");
    loader.ignore("input_global_scale");
}

/// A compressed-tensors projection, whose global scale divides each coefficient.
impl<In: AxisName, Out: AxisName, W, S, T: Load> Load
    for Scaled<W, S, { Quantization::nvfp4(Activations::Bf16, ScalePoint::Early) }, T>
where
    W: Leaf<Scalar = f4e2m1, Chip = Chip, Element = m![Out, In]>
        + Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    S: Target<HostReader<f8e4m3, m![Out, In / 16]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<m![Out, In], _, _, _, _>(loader, "weight_packed", |l| {
            ignore_inputs(l);
            l.field("scale", "weight_global_scale", T::load)
        })
    }
}

/// A ModelOpt projection of BF16 inputs, whose weight tensor scale multiplies the reduced sum.
impl<In: AxisName, Out: AxisName, W, S, T: Load> Load
    for Scaled<W, S, { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) }, (T, ())>
where
    W: Leaf<Scalar = f4e2m1, Chip = Chip, Element = m![Out, In]>
        + Target<HostReader<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    S: Target<HostReader<f8e4m3, m![Out, In / 16]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<m![Out, In], _, _, _, _>(loader, "weight", |l| {
            ignore_inputs(l);
            Ok((l.field("scale", "weight_scale_2", T::load)?, ()))
        })
    }
}

/// The scale of the reduced sum, then those that quantize the inputs and restore them.
fn late_scales(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
    ),
    Error,
> {
    let [input, weight] = scales(loader, ["input_scale", "weight_scale_2"])?;
    let global = 1.0 / input;
    let scale = |scale: f32| Reader::ready(padded::<8>([scale])).host();
    Ok((scale(input * weight), scale(global), scale(1.0 / global)))
}

/// A ModelOpt projection whose inputs quantize too, by the checkpoint's calibrated input scale.
impl<W, S, T> Load
    for Scaled<
        W,
        S,
        { Quantization::nvfp4(Activations::Fp4, ScalePoint::Late) },
        (T, InputScales<T>),
    >
where
    W: Leaf<Scalar = f4e2m1, Chip = Chip, Element: CodeMatrix>
        + Target<HostReader<f4e2m1, m![{ Chip }, { W::Element }]>>,
    S: Target<HostReader<f8e4m3, <W::Element as CodeMatrix>::Scales>>,
    (T, T, T): Target<(
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<W::Element, _, _, _, _>(loader, "weight", |l| {
            let (output, global, restore) = l.leaf(late_scales)?;
            Ok((output, InputScales { global, restore }))
        })
    }
}

fn tiled_scale_reader(loader: &mut Loader<'_>) -> Result<HostReader<f32, m![1 # 8]>, Error> {
    let [_, output] = scales(loader, ["input_scale", "weight_scale_2"])?;
    Ok(Reader::ready(padded::<8>([output])).host())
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
    W: Target<HostReader<f4e2m1, m![{ Chip }, { m![O, I] }]>>,
    B: Target<HostReader<f8e4m3, m![O, I / 16]>>,
    T: Target<HostReader<f32, m![1 # 8]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        load::<m![O, I], _, _, _, _>(loader, "weight", |l| {
            Ok((l.leaf(tiled_scale_reader)?, PhantomData))
        })
    }
}
