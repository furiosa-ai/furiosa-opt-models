//! Thin Wan host input conversion, with no runtime ownership or output policy.

use crate::Error;
use furiosa_opt_engine::diffusion::{Model, Profile, WanFrames, WanInput};
use numpy::{PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;

pub(in crate::model::diffusion) fn input(
    prompt: Vec<u32>,
    negative_prompt: Vec<u32>,
    noise: PyReadonlyArray4<'_, f32>,
    num_frames: usize,
    num_inference_steps: Option<usize>,
) -> Result<WanInput, Error> {
    let Profile::Wan(profile) = Model::Wan21.profile() else {
        unreachable!()
    };
    let expected = profile.noise_shape(num_frames)?;
    if noise.shape() != expected || !noise.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "Wan expects C-contiguous noise with shape {expected:?}"
        ))
        .into());
    }
    let frames = match num_frames {
        9 => WanFrames::Short,
        81 => WanFrames::Full,
        _ => unreachable!(),
    };
    Ok(WanInput {
        prompt,
        negative_prompt,
        noise: noise.as_slice()?.to_vec(),
        frames,
        steps: num_inference_steps,
    })
}
