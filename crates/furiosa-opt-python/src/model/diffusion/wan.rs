//! Thin Wan host input conversion, with no runtime ownership or output policy.

use crate::Error;
use furiosa_opt_engine::diffusion::{WanFrames, WanInput};
use numpy::{PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;

pub(in crate::model::diffusion) fn input(
    prompt: Vec<u32>,
    negative_prompt: Vec<u32>,
    noise: PyReadonlyArray4<'_, f32>,
    num_frames: usize,
    num_inference_steps: Option<usize>,
) -> Result<WanInput, Error> {
    let frames = WanFrames::try_from(num_frames)?;
    let expected = frames.noise_shape();
    if noise.shape() != expected || !noise.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "Wan expects C-contiguous noise with shape {expected:?}"
        ))
        .into());
    }
    Ok(WanInput {
        prompt,
        negative_prompt,
        noise: noise.as_slice()?.to_vec(),
        frames,
        steps: num_inference_steps,
    })
}
