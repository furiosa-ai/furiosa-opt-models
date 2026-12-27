//! The typed media inputs `Vision` and `Audio` take, as a framework's processor gives them.
//!
//! - An `Image` is merged patches on the model's device, one row each, and each patch's (x, y)
//!   position in its frame; a video's frames are one image each, or one image of all of them.
//! - `Clip` is frames of samples on the model's device, one row each.
//! - `Vision.forward(device, images)` and `Audio.forward(device, clips)` return each item's rows of
//!   the language model's width, in order.
//!
//! These inputs cover positioned patch features and audio-frame rows. Another processor input form
//! needs its own typed API; these classes are not a universal media container.

use super::Error;
use super::tensor::{Element, Tensor};
use furiosa_opt_models::encoder;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Capabilities, topology and tensor widths of a `Vision` or `Audio` encoder.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.encoder")]
#[derive(PartialEq)]
pub(super) struct Spec(pub(super) encoder::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
    /// The upstream architecture name the encoder implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `12B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.0.precision)
    }

    /// The chips the encoder runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// The number of BF16 values in each input row: an image or video patch, or an audio frame.
    #[getter]
    fn input(&self) -> usize {
        self.0.input
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output(&self) -> usize {
        self.0.output
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "Spec(architecture='{}', size='{}', precision='{}', chips={}, input={}, output={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.0.chips,
            self.0.input,
            self.0.output
        ))
    }
}

/// An image or a video's frames: `patches`, merged patch features as BF16 rows `[n, features]`, and the
/// (x, y) position of each patch in its frame.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.encoder")]
pub(super) struct Image(pub(super) encoder::Image);

#[gen_stub_pymethods]
#[pymethods]
impl Image {
    /// `patches` lie on the model's device; `positions` name the valid patches only.
    ///
    /// Raises:
    ///     ValueError: `patches` are not two-dimensional BF16 rows, one for each position, or a
    ///         position is negative.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        patches: &Tensor,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        positions: Vec<[i32; 2]>,
    ) -> Result<Self, Error> {
        let patches = patches.as_device()?.clone();
        Ok(Self(encoder::Image::new(patches, positions)?))
    }
}

/// Audio clip: `frames`, BF16 rows `[n, samples]` of samples each.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.encoder")]
pub(super) struct Clip(pub(super) encoder::Clip);

#[gen_stub_pymethods]
#[pymethods]
impl Clip {
    /// `frames` lie on the model's device.
    ///
    /// Raises:
    ///     ValueError: `frames` are not two-dimensional BF16 rows.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        frames: &Tensor,
    ) -> Result<Self, Error> {
        Ok(Self(encoder::Clip::new(frames.as_device()?.clone())?))
    }
}

/// Adds the encoder spec and the media classes to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Image>()?;
    module.add_class::<Clip>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    /// Media are two-dimensional BF16 rows on a device, one patch for each position; others are
    /// refused with `ValueError`, and a host tensor with `TypeError`.
    #[test]
    fn takes_rows_of_media() {
        crate::tensor::tests::run_on_device(
            c"
Clip, Image = engine.encoder.Clip, engine.encoder.Image
buffer = engine.DramBuffer(device, 16)
rows = engine.Tensor.from_buffer(buffer, [2, 4], 'bfloat16')
Clip(rows)
Image(rows, [(0, 0), (1, 0)])
flat = engine.Tensor.from_buffer(buffer, [2], 'bfloat16')
for call, error in (
    (lambda: Clip(flat), ValueError),
    (lambda: Image(rows, [(0, 0)]), ValueError),
    (lambda: Image(rows, [(0, 0), (-1, 0)]), ValueError),
    (lambda: Clip(engine.Tensor([[1.0]], dtype='bfloat16')), TypeError),
):
    try:
        call()
    except error:
        pass
    else:
        raise AssertionError(f'must raise {error}')
",
        );
    }
}
