//! Qwen-Image's transformer: a request's prompts and schedule, then one velocity a call; and the
//! decoder of its latents.

use super::Checkpoint;
use crate::tensor::Device;
use crate::{Error, Shared};
use furiosa_opt_engine::diffusion::qwen_image as engine;
use furiosa_opt_engine::residency::{SharedDevice, block_on};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Transformer>()?;
    module.add_class::<Prompt>()?;
    module.add_class::<Schedule>()?;
    module.add_class::<Step>()?;
    module.add_class::<Decoder>()?;
    Ok(())
}

/// Qwen-Image's transformer on two chips, for 1024x1024 images.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen_image")]
pub(super) struct Transformer {
    inner: engine::Transformer,
    context: Shared,
}

/// A prompt on the device of the transformer that made it.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen_image")]
pub(super) struct Prompt {
    inner: engine::Prompt,
    context: Shared,
}

/// The modulations of a request's steps, in host memory.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen_image")]
pub(super) struct Schedule(engine::Schedule);

/// One step's modulations on the device of the transformer that made them.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen_image")]
pub(super) struct Step {
    inner: engine::Step,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Transformer {
    /// Load the pipeline's `transformer` folder strictly onto `device`.
    ///
    /// Raises:
    ///     ValueError: The config or a tensor is not of the published transformer.
    ///     NotImplementedError: `device` is not two full eight-PE chips, or the config asks for a
    ///         feature the engine does not serve.
    ///     RuntimeError: The device fails.
    #[staticmethod]
    fn load(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let context = device.shared.clone();
        let inner = py.detach(|| -> Result<_, Error> {
            let shared = SharedDevice::bind(context.clone());
            Ok(shared
                .with_device(|device| Ok(engine::Transformer::load(&checkpoint.0, device)))??)
        })?;
        Ok(Self { inner, context })
    }

    /// Upload a prompt: `rows` are the text encoder's features, `[tokens, 3584]` without padding,
    /// for an image of `height` by `width` patches of 16x16 pixels.
    ///
    /// Raises:
    ///     ValueError: The image is not 1024x1024, or the prompt not 1 to 1,024 tokens.
    ///     RuntimeError: The device fails.
    fn prompt(
        &self,
        py: Python<'_>,
        height: usize,
        width: usize,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        rows: PyReadonlyArray2<'_, f32>,
    ) -> Result<Prompt, Error> {
        let rows = values(&rows, engine::Transformer::CAPTION)?;
        let inner = self.call(py, |device| {
            block_on(self.inner.prompt(device, height, width, rows))
        })?;
        Ok(Prompt {
            inner,
            context: self.context.clone(),
        })
    }

    /// The modulations of `levels`, the noise level each step starts at, from 1 down to 0. One
    /// call for all steps takes far less time than one a step.
    fn schedule(&self, py: Python<'_>, levels: Vec<f32>) -> Schedule {
        Schedule(py.detach(|| self.inner.schedule(&levels)))
    }

    /// Upload the modulations of step `step` of `schedule`.
    ///
    /// Raises:
    ///     ValueError: `schedule` has no such step.
    ///     RuntimeError: The device fails.
    fn modulate(&self, py: Python<'_>, schedule: &Schedule, step: usize) -> Result<Step, Error> {
        let inner = self.call(py, |device| {
            block_on(self.inner.modulate(device, &schedule.0, step))
        })?;
        Ok(Step {
            inner,
            context: self.context.clone(),
        })
    }

    /// The velocity of the packed `latents`, `[4096, 64]`, under `prompt` at `step`.
    ///
    /// Raises:
    ///     ValueError: `latents` have another shape, or an operand lies on another device.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn velocity<'py>(
        &self,
        py: Python<'py>,
        prompt: &Prompt,
        step: &Step,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        latents: PyReadonlyArray2<'py, f32>,
    ) -> Result<Bound<'py, PyArray2<f32>>, Error> {
        for context in [&prompt.context, &step.context] {
            if !Arc::ptr_eq(context, &self.context) {
                return Err(PyValueError::new_err("an operand lies on another device").into());
            }
        }
        let shape = [latents.shape()[0], latents.shape()[1]];
        let latents = values(&latents, engine::Transformer::LATENT)?;
        let velocity = self.call(py, |device| {
            block_on(
                self.inner
                    .velocity(device, &prompt.inner, &step.inner, latents),
            )
        })?;
        Ok(numpy::ndarray::Array2::from_shape_vec(shape, velocity)?.into_pyarray(py))
    }
}

impl Transformer {
    /// Runs `call` on the device without the GIL.
    fn call<T: Send>(
        &self,
        py: Python<'_>,
        call: impl FnOnce(&mut furiosa_opt_std::prelude::Device) -> std::io::Result<T> + Send,
    ) -> Result<T, Error> {
        Ok(py.detach(|| SharedDevice::bind(self.context.clone()).with_device(call))?)
    }
}

/// The image decoder of Qwen-Image's autoencoder on two chips, for 1024x1024 images.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen_image")]
pub(super) struct Decoder {
    inner: engine::Decoder,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Decoder {
    /// Load the decoder of the pipeline's `vae` folder strictly onto `device`.
    ///
    /// Raises:
    ///     ValueError: The config or a tensor is not of the published autoencoder.
    ///     NotImplementedError: `device` is not two full eight-PE chips.
    ///     RuntimeError: The device fails.
    #[staticmethod]
    fn load(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let context = device.shared.clone();
        let inner = py.detach(|| -> Result<_, Error> {
            let shared = SharedDevice::bind(context.clone());
            Ok(shared.with_device(|device| Ok(engine::Decoder::load(&checkpoint.0, device)))??)
        })?;
        Ok(Self { inner, context })
    }

    /// The image of `latents`, `[16, 128, 128]` as the autoencoder takes them, scaled by the
    /// config's deviations and shifted by its means: `[3, 1024, 1024]` values from -1 to 1.
    ///
    /// Raises:
    ///     ValueError: `latents` have another shape or are not contiguous.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        latents: PyReadonlyArray3<'py, f32>,
    ) -> Result<Bound<'py, PyArray3<f32>>, Error> {
        let values = match latents.as_slice() {
            Ok(values) if latents.shape() == engine::Decoder::LATENTS => values,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "expected contiguous latents of {:?}, not {:?}",
                    engine::Decoder::LATENTS,
                    latents.shape()
                ))
                .into());
            }
        };
        let image = py.detach(|| {
            SharedDevice::bind(self.context.clone())
                .with_device(|device| block_on(self.inner.decode(device, values)))
        })?;
        let image = numpy::ndarray::Array3::from_shape_vec(engine::Decoder::IMAGE, image)?;
        Ok(image.into_pyarray(py))
    }
}

/// The values of `rows`, refused unless they are contiguous rows of `width` features.
fn values<'a>(rows: &'a PyReadonlyArray2<'_, f32>, width: usize) -> PyResult<&'a [f32]> {
    match rows.as_slice() {
        Ok(values) if rows.shape()[1] == width => Ok(values),
        _ => Err(PyValueError::new_err(format!(
            "expected contiguous rows of {width} features, not {:?}",
            rows.shape()
        ))),
    }
}
