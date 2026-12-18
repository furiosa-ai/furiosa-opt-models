//! FLUX.1-dev's pipeline on one chip: each component a call on host tensors, in the shapes
//! diffusers' components take and return for one 1024 by 1024 image.

use crate::Error;
use crate::tensor::{Device, HostTensor};
use furiosa_opt_engine::diffusion::flux as engine;
use furiosa_opt_engine::residency::SharedDevice;
use furiosa_opt_models::tensor::memory::Dtype;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Pipeline>()
}

/// Prepare the checked checkpoint, then load every component onto the device's one chip.
pub(super) fn load(
    py: Python<'_>,
    options: &furiosa_opt_engine::LoadOptions,
    checkpoint: &furiosa_opt_engine::Checkpoint,
    device: &Device,
) -> Result<Py<PyAny>, Error> {
    let shared = py.detach(|| SharedDevice::bind(device.0.clone()));
    let prepared =
        py.detach(|| options.prepare_pipeline::<engine::Pipeline>(checkpoint, shared.placement()))?;
    let pipeline = py.detach(|| prepared.place(shared))?;
    Ok(Py::new(py, Pipeline(pipeline))?.into_any())
}

/// FLUX.1-dev's text encoders, transformer and VAE decoder in HBM of one chip. Calls serialize on
/// the device; each returns float32 NumPy arrays.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.flux")]
pub(super) struct Pipeline(Arc<engine::Pipeline>);

#[gen_stub_pymethods]
#[pymethods]
impl Pipeline {
    /// CLIP-L's pooled embedding `[768]` of 77 token ids, as `CLIPTextModel(..).pooler_output`.
    ///
    /// Raises:
    ///     ValueError: `input_ids` is not 77 integers.
    ///     RuntimeError: The device fails.
    fn pooled(&self, py: Python<'_>, input_ids: &Bound<'_, PyAny>) -> Result<Py<PyAny>, Error> {
        let ids = integers(input_ids, engine::Pipeline::CLIP_TOKENS, "input_ids")?;
        let pipeline = Arc::clone(&self.0);
        let pooled = py.detach(|| pipeline.pooled(&ids))?;
        Ok(array(py, pooled, &[engine::Pipeline::POOLED])?)
    }

    /// T5-XXL's rows `[512, 4096]` of 512 token ids, as `T5EncoderModel(..)[0]`.
    ///
    /// Raises:
    ///     ValueError: `input_ids` is not 512 integers.
    ///     RuntimeError: The device fails.
    fn prompt(&self, py: Python<'_>, input_ids: &Bound<'_, PyAny>) -> Result<Py<PyAny>, Error> {
        let ids = integers(input_ids, engine::Pipeline::T5_TOKENS, "input_ids")?;
        let pipeline = Arc::clone(&self.0);
        let rows = py.detach(|| pipeline.prompt(&ids))?;
        Ok(array(
            py,
            rows,
            &[engine::Pipeline::T5_TOKENS, engine::Pipeline::ENCODED],
        )?)
    }

    /// The transformer's velocity `[4096, 64]` of packed latents, as `FluxTransformer2DModel`
    /// computes it: `timestep` and `guidance` as the pipeline passes them, before the
    /// transformer scales them by 1000.
    ///
    /// Raises:
    ///     ValueError: A tensor's size or dtype is not the transformer's.
    ///     RuntimeError: The device fails.
    fn velocity(
        &self,
        py: Python<'_>,
        hidden_states: &Bound<'_, PyAny>,
        encoder_hidden_states: &Bound<'_, PyAny>,
        pooled_projections: &Bound<'_, PyAny>,
        timestep: f32,
        guidance: f32,
    ) -> Result<Py<PyAny>, Error> {
        let latents = floats(
            hidden_states,
            engine::Pipeline::IMAGE_ROWS * engine::Pipeline::LATENT,
            "hidden_states",
        )?;
        let prompt = floats(
            encoder_hidden_states,
            engine::Pipeline::T5_TOKENS * engine::Pipeline::ENCODED,
            "encoder_hidden_states",
        )?;
        let pooled = floats(
            pooled_projections,
            engine::Pipeline::POOLED,
            "pooled_projections",
        )?;
        let pipeline = Arc::clone(&self.0);
        let velocity =
            py.detach(|| pipeline.velocity(&latents, &prompt, &pooled, timestep, guidance))?;
        Ok(array(
            py,
            velocity,
            &[engine::Pipeline::IMAGE_ROWS, engine::Pipeline::LATENT],
        )?)
    }

    /// Computes every step's modulations of one generation ahead, and embeds its prompt rows once:
    /// each later `velocity` of the same `pooled_projections` and `guidance` at one of `timesteps`
    /// skips its own modulations, and `scheduled_velocity` of the returned identifier skips both.
    /// `timesteps` as the pipeline passes them to the transformer, at most 128.
    ///
    /// Raises:
    ///     ValueError: `encoder_hidden_states` is not 512 by 4096 floats, `pooled_projections` is
    ///         not 768 floats, or `timesteps` is empty or longer than 128.
    ///     RuntimeError: The device fails.
    fn schedule(
        &self,
        py: Python<'_>,
        timesteps: Vec<f32>,
        encoder_hidden_states: &Bound<'_, PyAny>,
        pooled_projections: &Bound<'_, PyAny>,
        guidance: f32,
    ) -> Result<u64, Error> {
        let prompt = floats(
            encoder_hidden_states,
            engine::Pipeline::T5_TOKENS * engine::Pipeline::ENCODED,
            "encoder_hidden_states",
        )?;
        let pooled = floats(
            pooled_projections,
            engine::Pipeline::POOLED,
            "pooled_projections",
        )?;
        let pipeline = Arc::clone(&self.0);
        Ok(py.detach(|| pipeline.schedule(&timesteps, &prompt, &pooled, guidance))?)
    }

    /// The transformer's velocity `[4096, 64]` of packed latents at `timestep`, as `velocity`
    /// computes it, of the prompt, pooled embedding and guidance scale of schedule `schedule`.
    /// `None` when the schedule is no longer kept or does not hold `timestep`.
    ///
    /// Raises:
    ///     ValueError: `hidden_states` is not 4096 by 64 floats.
    ///     RuntimeError: The device fails.
    fn scheduled_velocity(
        &self,
        py: Python<'_>,
        schedule: u64,
        hidden_states: &Bound<'_, PyAny>,
        timestep: f32,
    ) -> Result<Option<Py<PyAny>>, Error> {
        let latents = floats(
            hidden_states,
            engine::Pipeline::IMAGE_ROWS * engine::Pipeline::LATENT,
            "hidden_states",
        )?;
        let pipeline = Arc::clone(&self.0);
        let Some(velocity) =
            py.detach(|| pipeline.scheduled_velocity(schedule, &latents, timestep))?
        else {
            return Ok(None);
        };
        Ok(Some(array(
            py,
            velocity,
            &[engine::Pipeline::IMAGE_ROWS, engine::Pipeline::LATENT],
        )?))
    }

    /// The VAE decoder's image `[3, 1024, 1024]` of `[16, 128, 128]` latents, unscaled and
    /// unshifted as the pipeline passes them to `vae.decode`.
    ///
    /// Raises:
    ///     ValueError: `latents` is not 16 by 128 by 128 floats.
    ///     RuntimeError: The device fails.
    fn decode(&self, py: Python<'_>, latents: &Bound<'_, PyAny>) -> Result<Py<PyAny>, Error> {
        let side = engine::LATENT_SIDE;
        let latents = floats(latents, engine::CHANNELS * side * side, "latents")?;
        let pipeline = Arc::clone(&self.0);
        let image = py.detach(|| pipeline.decode(&latents))?;
        let side = engine::IMAGE_SIDE;
        Ok(array(py, image, &[3, side, side])?)
    }
}

fn host(value: &Bound<'_, PyAny>) -> PyResult<HostTensor> {
    if let Ok(host) = value.extract::<PyRef<'_, HostTensor>>() {
        return Ok(HostTensor {
            buffer: host.buffer.to_vec().into(),
            shape: host.shape.clone(),
            dtype: host.dtype,
        });
    }
    HostTensor::from_dlpack(value)
}

/// The `count` integers of `value`, any shape, as 32-bit token ids.
fn integers(value: &Bound<'_, PyAny>, count: usize, name: &str) -> PyResult<Vec<i32>> {
    let host = host(value)?;
    let ids = match host.dtype {
        Dtype::I32 => (host.buffer.chunks_exact(4))
            .map(|bytes| Ok(i32::from_le_bytes(bytes.try_into().unwrap())))
            .collect::<PyResult<Vec<_>>>()?,
        Dtype::I64 => (host.buffer.chunks_exact(8))
            .map(|bytes| {
                i32::try_from(i64::from_le_bytes(bytes.try_into().unwrap()))
                    .map_err(|_| PyValueError::new_err(format!("{name}: a token ID exceeds int32")))
            })
            .collect::<PyResult<Vec<_>>>()?,
        _ => {
            return Err(PyValueError::new_err(format!(
                "{name} must be an integer tensor"
            )));
        }
    };
    if ids.len() != count {
        return Err(PyValueError::new_err(format!(
            "{name} must hold {count} token ids, not {}",
            ids.len()
        )));
    }
    Ok(ids)
}

/// The `count` float32 or bfloat16 values of `value`, any shape.
fn floats(value: &Bound<'_, PyAny>, count: usize, name: &str) -> PyResult<Vec<f32>> {
    let host = host(value)?;
    let values: Vec<f32> = match host.dtype {
        Dtype::F32 => (host.buffer.chunks_exact(4))
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect(),
        Dtype::BF16 => (host.buffer.chunks_exact(2))
            .map(|bytes| f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16))
            .collect(),
        _ => {
            return Err(PyValueError::new_err(format!(
                "{name} must be float32 or bfloat16"
            )));
        }
    };
    if values.len() != count {
        return Err(PyValueError::new_err(format!(
            "{name} must hold {count} values, not {}",
            values.len()
        )));
    }
    Ok(values)
}

fn array(py: Python<'_>, values: Vec<f32>, shape: &[usize]) -> PyResult<Py<PyAny>> {
    values
        .into_pyarray(py)
        .call_method1("reshape", (shape.to_vec(),))
        .map(Bound::unbind)
}
