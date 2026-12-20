//! One Wan text-to-video pipeline on the device opened by the framework.

use super::Checkpoint;
use super::diffusion::{Callback, GenerationOutput};
use crate::tensor::Device;
use crate::{Context, Error, Shared};
use furiosa_opt_engine::diffusion::wan as engine;
use furiosa_opt_models::models::diffusion::wan::{
    sampling::{Profile, Steps},
    video::{
        HEIGHT, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH, LocalPatches, RGB_CHANNELS, WIDTH,
    },
};
use numpy::{IntoPyArray, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::PoisonError;

/// A loaded Wan 2.1 T2V 14B or Wan 2.2 T2V A14B model. Calls on its four chips run one at a time.
#[gen_stub_pyclass]
#[pyclass(
    frozen,
    name = "WanPipeline",
    module = "furiosa_opt_engine.diffusion._native"
)]
pub(super) struct Pipeline {
    model: engine::Pipeline,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Pipeline {
    #[classattr]
    fn chips() -> usize {
        engine::Pipeline::CHIPS
    }

    #[classattr]
    fn frames() -> (usize, usize) {
        (engine::Pipeline::FRAMES[0], engine::Pipeline::FRAMES[1])
    }

    #[classattr]
    fn output_size() -> (usize, usize) {
        (WIDTH, HEIGHT)
    }

    #[classattr]
    fn max_steps() -> usize {
        Steps::MAX
    }

    #[staticmethod]
    fn noise_shape(num_frames: usize) -> PyResult<(usize, usize, usize, usize)> {
        let depth = match num_frames {
            9 => LocalPatches::<9>::DEPTH,
            81 => LocalPatches::<81>::DEPTH,
            _ => return Err(PyValueError::new_err("Wan accepts 9 or 81 frames")),
        };
        Ok((LATENT_CHANNELS, depth, LATENT_HEIGHT, LATENT_WIDTH))
    }

    /// Return the compiled steps, flow shift and high/low guidance for an expert boundary.
    #[staticmethod]
    #[pyo3(signature = (boundary_ratio))]
    fn sampling(boundary_ratio: Option<f64>) -> PyResult<(usize, f64, f32, Option<f32>)> {
        let profile = match boundary_ratio {
            None => Profile::Wan21,
            Some(ratio) if Some(ratio) == Profile::Wan22.boundary_ratio() => Profile::Wan22,
            Some(_) => {
                return Err(PyValueError::new_err(
                    "Wan 2.2 requires boundary_ratio=0.875",
                ));
            }
        };
        Ok((
            profile.default_steps(),
            profile.flow_shift(),
            profile.guidance(),
            profile.guidance_2(),
        ))
    }

    /// Validate the registry entry and component documents without opening a device.
    #[staticmethod]
    fn check(checkpoint: &Checkpoint) -> Result<(), Error> {
        engine::Pipeline::check(&checkpoint.0)?;
        Ok(())
    }

    /// Load the complete Wan pipeline on four chips with all eight PEs per chip.
    #[staticmethod]
    fn load(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let model = py.detach(|| {
            let mut shared = device.0.lock().unwrap_or_else(PoisonError::into_inner);
            engine::Pipeline::load(&checkpoint.0, &mut shared.device)
        })?;
        Ok(Self {
            model,
            context: device.0.clone(),
        })
    }

    #[getter]
    fn max_num_seqs(&self) -> usize {
        1
    }

    /// The fraction of training timesteps below which the low-noise expert runs.
    /// Single-transformer checkpoints return None.
    #[getter]
    fn boundary_ratio(&self) -> Option<f64> {
        self.model.profile().boundary_ratio()
    }

    #[getter]
    fn device(&self) -> Device {
        Device(self.context.clone())
    }

    /// Generate one RGB video from two UMT5 ID sequences and a contiguous FP32 noise array.
    ///
    /// Each prompt includes EOS and has at most 512 IDs. For 9 or 81 frames, noise has
    /// shape (16, 3 or 21, 60, 104). Wan 2.1 uses 50 UniPC steps, shift 3 and guidance 5 by default.
    /// Wan 2.2 uses 40 steps, shift 12 and high/low guidance 4 and 3.
    /// The result is a completed FP32 array of shape (frames, 480, 832, 3) with values in [-1, 1].
    #[gen_stub(override_return_type(type_repr = "GenerationOutput"))]
    #[pyo3(signature = (prompt, negative_prompt, noise, *, num_frames, num_inference_steps=None, checkpoint=None))]
    fn generate(
        &self,
        py: Python<'_>,
        prompt: Vec<u32>,
        negative_prompt: Vec<u32>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        noise: PyReadonlyArray4<'_, f32>,
        num_frames: usize,
        num_inference_steps: Option<usize>,
        checkpoint: Option<Py<PyAny>>,
    ) -> Result<GenerationOutput, Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let steps = Steps::try_from(
            num_inference_steps.unwrap_or_else(|| self.model.profile().default_steps()),
        )?;
        let rgb = match num_frames {
            9 => self.run::<9>(py, &prompt, &negative_prompt, noise, steps, &mut control),
            81 => self.run::<81>(py, &prompt, &negative_prompt, noise, steps, &mut control),
            _ => return Err(PyValueError::new_err("Wan accepts 9 or 81 frames").into()),
        };
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        let rgb = rgb?;
        let video = rgb
            .into_pyarray(py)
            .call_method1("reshape", (num_frames, HEIGHT, WIDTH, RGB_CHANNELS))?
            .unbind();
        Ok(GenerationOutput {
            video,
            audio: None,
            trajectory_latents: None,
            trajectory_timesteps: None,
        })
    }
}

impl Pipeline {
    fn run<const F: usize>(
        &self,
        py: Python<'_>,
        prompt: &[u32],
        negative: &[u32],
        noise: PyReadonlyArray4<'_, f32>,
        steps: Steps,
        control: &mut Callback,
    ) -> Result<Vec<f32>, Error> {
        let expected = [
            LATENT_CHANNELS,
            LocalPatches::<F>::DEPTH,
            LATENT_HEIGHT,
            LATENT_WIDTH,
        ];
        if noise.shape() != expected || !noise.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "Wan expects C-contiguous noise with shape {expected:?}"
            ))
            .into());
        }
        // Own the input before releasing the GIL for the complete request.
        let input = noise.as_slice()?.to_vec();
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let data = runtime.block_on(async {
                self.model
                    .generate::<F, _>(device, prompt, negative, &input, steps, control)
                    .await
            })?;
            drop(shared);
            Ok(data.video.into_iter().map(f32::from).collect())
        })
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Pipeline>()
}
