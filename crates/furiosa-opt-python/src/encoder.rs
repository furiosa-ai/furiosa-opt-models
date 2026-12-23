//! The typed media inputs `Vision` and `Audio` take, as a framework's processor gives them.
//!
//! - An `Image` is merged patches on the model's device, one row each, and each patch's (x, y)
//!   position in its frame; a video's frames are one image each, or one image of all of them.
//! - `Clip` is frames of samples on the model's device, one row each.
//! - `Vision.forward(images)` and `Audio.forward(clips)` return each item's rows of the language
//!   model's width, in order.
//!
//! These inputs cover positioned patch features and audio-frame rows. Another processor input form
//! needs its own typed API; these classes are not a universal media container.

use super::tensor::Tensor;
use super::{Error, Shared};
use furiosa_opt_kernels::tensor::memory::Dtype;
use furiosa_opt_models::encoder;
use furiosa_opt_std::prelude::HbmBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

/// An image or a video's frames: `patches`, merged patch features as BF16 rows `[n, features]`, and the
/// (x, y) position of each patch in its frame.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.encoder")]
pub(super) struct Image {
    patches: Py<Tensor>,
    positions: Vec<[i32; 2]>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Image {
    /// `patches` lie on the model's device; `positions` name the valid patches only.
    ///
    /// Raises:
    ///     ValueError: `patches` are not two-dimensional BF16 rows, one for each position.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        patches: Bound<'_, Tensor>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        positions: Vec<[i32; 2]>,
    ) -> PyResult<Self> {
        rows(&patches, positions.len())?;
        Ok(Self {
            patches: patches.unbind(),
            positions,
        })
    }
}

impl Image {
    /// This image as a call on the device of `context` reads it; refuses patches on another device.
    pub(super) fn on(&self, context: &Shared) -> Result<encoder::Image, Error> {
        let patches = storage(&self.patches, context)?;
        Ok(encoder::Image::new(patches, self.positions.clone())?)
    }
}

/// Audio clip: `frames`, BF16 rows `[n, samples]` of samples each.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.encoder")]
pub(super) struct Clip {
    frames: Py<Tensor>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Clip {
    /// `frames` lie on the model's device.
    ///
    /// Raises:
    ///     ValueError: `frames` are not two-dimensional BF16 rows.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        frames: Bound<'_, Tensor>,
    ) -> PyResult<Self> {
        let (_, shape, _, _) = frames.get().as_hbm()?;
        let count = shape.first().copied().unwrap_or(0);
        rows(&frames, count)?;
        Ok(Self {
            frames: frames.unbind(),
        })
    }
}

impl Clip {
    /// This clip as a call on the device of `context` reads it; refuses frames on another device.
    pub(super) fn on(&self, context: &Shared) -> Result<encoder::Clip, Error> {
        let (_, shape, _, _) = self.frames.get().as_hbm()?;
        Ok(encoder::Clip::new(
            storage(&self.frames, context)?,
            shape[0],
        ))
    }
}

/// Adds the media classes to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Image>()?;
    module.add_class::<Clip>()?;
    Ok(())
}

/// Refuses `tensor` unless it holds `count` two-dimensional BF16 rows.
fn rows(tensor: &Bound<'_, Tensor>, count: usize) -> PyResult<()> {
    let (_, shape, dtype, _) = tensor.get().as_hbm()?;
    match (dtype, shape) {
        (Dtype::BF16, &[rows, _]) if rows == count => Ok(()),
        _ => Err(PyValueError::new_err(format!(
            "media are {count} BF16 rows, not {dtype:?} {shape:?}",
        ))),
    }
}

/// The storage of `tensor`, refused unless it lies on the device of `context`.
fn storage(tensor: &Py<Tensor>, context: &Shared) -> Result<HbmBuffer, Error> {
    let (buffer, _, _, device) = tensor.get().as_hbm()?;
    if !Arc::ptr_eq(device, context) {
        return Err(PyValueError::new_err("a media tensor lies on another device").into());
    }
    Ok(buffer.alias(..)?)
}
