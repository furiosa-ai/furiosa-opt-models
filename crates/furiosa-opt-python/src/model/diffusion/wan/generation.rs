//! Thin Wan host input/result conversion; Rust owns all model execution.

use super::super::Callback;
use super::Pipeline;
use crate::Error;
use furiosa_opt_engine::diffusion::wan as engine;
use furiosa_opt_engine::residency::block_on;
use furiosa_opt_models::models::diffusion::wan::{
    sampling::Steps,
    video::{LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH, LocalPatches},
};
use numpy::{PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

impl Pipeline {
    pub(super) fn run<const F: usize>(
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
            let frames = match F {
                9 => engine::Frames::Short,
                81 => engine::Frames::Full,
                _ => unreachable!(),
            };
            let data = block_on(self.model.generate(
                engine::GenerationInput {
                    prompt,
                    negative_prompt: negative,
                    noise: &input,
                    steps,
                    frames,
                },
                control,
            ))?;
            Ok(data.video.into_iter().map(f32::from).collect())
        })
    }
}
