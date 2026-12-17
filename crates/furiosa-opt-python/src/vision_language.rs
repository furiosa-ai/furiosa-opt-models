//! The media a vision-language model's encoder takes, as a framework's processor gives them.
//!
//! - An `Image` is merged patches on the model's device, one row each, and each patch's (x, y)
//!   position in its frame; a video's frames are one image each, or one image of all of them.
//! - `Audio` is frames of samples on the model's device, one row each.
//! - A loaded `Encoder`'s `vision(images)` and `audio(clips)` return each item's output rows in
//!   order, as tensors retaining completion. The tracked methods return a typed `Submission`
//!   for observing completion and reading the entire accepted call together.

use super::tensor::HbmTensor;
use super::{CompletionLease, Error, Shared};
use furiosa_opt_engine::vision_language;
use furiosa_opt_models::tensor::memory::Dtype;
use furiosa_opt_std::prelude::HbmBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

/// Adds the media classes to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Image>()?;
    module.add_class::<Audio>()?;
    module.add_class::<Submission>()?;
    Ok(())
}

/// Accepted media encoder work and the output rows it writes.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.vision_language")]
pub(super) struct Submission {
    outputs: Vec<Py<HbmTensor>>,
    completion: CompletionLease,
}

impl Submission {
    pub(super) fn new(
        py: Python<'_>,
        mut outputs: Vec<HbmTensor>,
        completion: furiosa_opt_engine::Completion,
        context: &Shared,
    ) -> Result<Py<Self>, Error> {
        let completion = CompletionLease::new(completion, context);
        let keepalive = completion.keepalive();
        let mut wrapped = Vec::with_capacity(outputs.len());
        for mut output in outputs.drain(..) {
            output.completion = Some(CompletionLease::shared(Arc::clone(&keepalive), context));
            match Py::new(py, output) {
                Ok(output) => wrapped.push(output),
                Err(error) => {
                    if let Err(completion_error) = completion.wait(py) {
                        return Err(PyRuntimeError::new_err(format!(
                            "could not wrap vision encoder output: {error}; accepted work also failed while draining: {completion_error}"
                        ))
                        .into());
                    }
                    return Err(error.into());
                }
            }
        }
        match Py::new(
            py,
            Self {
                outputs: wrapped,
                completion: completion.clone(),
            },
        ) {
            Ok(submission) => Ok(submission),
            Err(error) => {
                if let Err(completion_error) = completion.wait(py) {
                    return Err(PyRuntimeError::new_err(format!(
                        "could not wrap vision encoder submission: {error}; accepted work also failed while draining: {completion_error}"
                    ))
                    .into());
                }
                Err(error.into())
            }
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Submission {
    /// One HBM output tensor for each submitted image or clip, in input order.
    #[getter]
    pub(super) fn outputs(&self, py: Python<'_>) -> Vec<Py<HbmTensor>> {
        self.outputs
            .iter()
            .map(|output| output.clone_ref(py))
            .collect()
    }

    /// Whether the accepted device work ended, without waiting.
    ///
    /// Raises:
    ///     RuntimeError: The device work failed.
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        self.completion.done(py)
    }

    /// Wait until the accepted device work ends.
    ///
    /// Raises:
    ///     RuntimeError: The device work failed.
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        self.completion.wait(py)
    }

    /// Wait for this call and copy every output to a host NumPy array in one Python/Rust call.
    #[gen_stub(override_return_type(
        type_repr = "list[numpy.typing.NDArray[numpy.generic]]",
        imports = ("numpy", "numpy.typing")
    ))]
    fn to_host_numpy(&self, py: Python<'_>) -> Result<Vec<Py<PyAny>>, Error> {
        self.completion.wait(py)?;
        self.outputs
            .iter()
            .map(|output| output.borrow(py).to_host_numpy(py))
            .collect()
    }

    /// Wait for this call and return each BF16 output as its lossless uint16 bit pattern.
    ///
    /// Raises:
    ///     ValueError: An output does not have BF16 dtype.
    #[gen_stub(override_return_type(
        type_repr = "list[numpy.typing.NDArray[numpy.uint16]]",
        imports = ("numpy", "numpy.typing")
    ))]
    fn to_host_bfloat16_bits(&self, py: Python<'_>) -> Result<Vec<Py<PyAny>>, Error> {
        self.completion.wait(py)?;
        self.outputs
            .iter()
            .map(|output| output.borrow(py).to_host_bf16_bits(py))
            .collect()
    }
}

/// An image or a video's frames: `pixels`, merged patches as BF16 rows `[n, features]`, and the
/// (x, y) position of each patch in its frame.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.vision_language")]
pub(super) struct Image {
    #[pyo3(get)]
    pixels: Py<HbmTensor>,
    #[pyo3(get)]
    positions: Vec<[i32; 2]>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Image {
    /// `pixels` lie on the model's device; `positions` name the valid patches only.
    ///
    /// Raises:
    ///     ValueError: `pixels` are not two-dimensional BF16 rows, one for each position.
    #[new]
    fn new(
        pixels: Bound<'_, HbmTensor>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        positions: Vec<[i32; 2]>,
    ) -> PyResult<Self> {
        rows(&pixels, positions.len())?;
        Ok(Self {
            pixels: pixels.unbind(),
            positions,
        })
    }
}

impl Image {
    /// This image as a call on the device of `context` reads it; refuses pixels on another device.
    pub(super) fn on(&self, context: &Shared) -> Result<vision_language::Image, Error> {
        let patches = storage(&self.pixels, context)?;
        Ok(vision_language::Image::new(
            patches,
            self.positions.clone(),
        )?)
    }
}

/// Audio: `frames`, BF16 rows `[n, samples]` of samples each.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.vision_language")]
pub(super) struct Audio {
    #[pyo3(get)]
    frames: Py<HbmTensor>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Audio {
    /// `frames` lie on the model's device.
    ///
    /// Raises:
    ///     ValueError: `frames` are not two-dimensional BF16 rows.
    #[new]
    fn new(frames: Bound<'_, HbmTensor>) -> PyResult<Self> {
        let count = frames.get().shape.first().copied().unwrap_or(0);
        rows(&frames, count)?;
        Ok(Self {
            frames: frames.unbind(),
        })
    }
}

impl Audio {
    /// This clip as a call on the device of `context` reads it; refuses frames on another device.
    pub(super) fn on(&self, context: &Shared) -> Result<vision_language::Audio, Error> {
        let count = self.frames.get().shape[0];
        Ok(vision_language::Audio::new(
            storage(&self.frames, context)?,
            count,
        ))
    }
}

/// Refuses `tensor` unless it holds `count` two-dimensional BF16 rows.
fn rows(tensor: &Bound<'_, HbmTensor>, count: usize) -> PyResult<()> {
    let tensor = tensor.get();
    match (tensor.dtype, &tensor.shape[..]) {
        (Dtype::BF16, &[rows, _]) if rows == count => Ok(()),
        _ => Err(PyValueError::new_err(format!(
            "media are {count} BF16 rows, not {:?} {:?}",
            tensor.dtype, tensor.shape
        ))),
    }
}

/// The storage of `tensor`, refused unless it lies on the device of `context`.
fn storage(tensor: &Py<HbmTensor>, context: &Shared) -> Result<HbmBuffer, Error> {
    let tensor = tensor.get();
    if !Arc::ptr_eq(&tensor.context, context) {
        return Err(PyValueError::new_err("a media tensor lies on another device").into());
    }
    Ok(tensor.buffer.alias(..)?)
}
