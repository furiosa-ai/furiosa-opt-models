//! Mechanical Python conversion for the native H3 generation lifecycle.

use crate::Error;
use crate::tensor::HostTensor;
use furiosa_opt_engine::diffusion as engine;
use furiosa_opt_models::tensor::memory::Dtype;
use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::{io, sync::Mutex};

#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct H3StepInput {
    pub(super) input: Mutex<Option<engine::H3StepInput>>,
}

#[gen_stub_pyclass]
#[pyclass(frozen, get_all, module = "engine.diffusion")]
pub(super) struct H3Prediction {
    pub(super) video_velocity: Py<PyAny>,
    pub(super) audio_velocity: Py<PyAny>,
}

#[gen_stub_pyclass]
#[pyclass(frozen, get_all, module = "engine.diffusion")]
pub(super) struct H3Latents {
    video_rows: Py<PyAny>,
    audio_rows: Py<PyAny>,
}

#[gen_stub_pymethods]
#[pymethods]
impl H3StepInput {
    #[new]
    fn new(
        video_rows: &HostTensor,
        audio_rows: &HostTensor,
        times: (f32, f32),
    ) -> Result<Self, Error> {
        if !times.0.is_finite() || !times.1.is_finite() {
            return Err(PyValueError::new_err("H3 step times must be finite FP32 values").into());
        }
        let rows = host_rows(video_rows, audio_rows)?;
        Ok(Self {
            input: Mutex::new(Some(engine::H3StepInput {
                video_rows: rows.video_rows,
                audio_rows: rows.audio_rows,
                times: [times.0, times.1],
            })),
        })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl H3Latents {
    #[new]
    fn new(
        py: Python<'_>,
        video_rows: &HostTensor,
        audio_rows: &HostTensor,
    ) -> Result<Self, Error> {
        Self::from_engine(py, host_rows(video_rows, audio_rows)?)
    }
}

impl H3Latents {
    pub(super) fn from_engine(py: Python<'_>, rows: engine::H3Latents) -> Result<Self, Error> {
        let (video_rows, audio_rows) = arrays(py, rows.video_rows, rows.audio_rows)?;
        Ok(Self {
            video_rows,
            audio_rows,
        })
    }
    pub(super) fn input(&self, py: Python<'_>) -> Result<engine::H3Latents, Error> {
        let video = self
            .video_rows
            .bind(py)
            .extract::<PyReadonlyArray2<'_, f32>>()
            .map_err(PyErr::from)?;
        let audio = self
            .audio_rows
            .bind(py)
            .extract::<PyReadonlyArray2<'_, f32>>()
            .map_err(PyErr::from)?;
        let shapes = row_shapes();
        if video.shape() != shapes.0 || audio.shape() != shapes.1 {
            return Err(PyValueError::new_err("H3 final latents have invalid row shapes").into());
        }
        Ok(engine::H3Latents {
            video_rows: video.as_slice()?.to_vec(),
            audio_rows: audio.as_slice()?.to_vec(),
        })
    }
}

pub(in crate::model::diffusion) fn input(
    video_noise: &HostTensor,
    audio_noise: &HostTensor,
    tokens: Option<Vec<i32>>,
    num_inference_steps: Option<usize>,
    video_shift: Option<f64>,
    audio_shift: Option<f64>,
    solver: Option<&str>,
    schedule_policy: Option<&str>,
    cache_threshold: Option<f64>,
    cache_coefficients: Option<Vec<f64>>,
    refine: Option<f64>,
    retain_trajectory: bool,
    cache_enabled: bool,
    encoded_prompt: Option<&HostTensor>,
    token_tags: Option<Vec<i64>>,
) -> Result<engine::H3Input, Error> {
    let profile = engine::H3Profile::default();
    if tensor_shape::<5>(video_noise, Dtype::F32, "video_noise")? != profile.noise_shapes.0
        || tensor_shape::<3>(audio_noise, Dtype::F32, "audio_noise")? != profile.noise_shapes.1
    {
        return Err(PyValueError::new_err(
            "H3 requires FP32 video [1,24,37,48,84] and audio [2,207,32] noise",
        )
        .into());
    }
    let cache = if cache_enabled || cache_threshold.is_some() || cache_coefficients.is_some() {
        let mut cache = engine::TeaCache::default();
        if let Some(threshold) = cache_threshold {
            cache.threshold = threshold;
        }
        if let Some(coefficients) = cache_coefficients {
            cache.coefficients = coefficients
                .try_into()
                .map_err(|_| PyValueError::new_err("TeaCache requires five coefficients"))?;
        }
        Some(cache)
    } else {
        None
    };
    let text = text(tokens, encoded_prompt, token_tags)?;
    let input = engine::H3Input {
        text,
        video_noise: floats(video_noise)?,
        audio_noise: floats(audio_noise)?,
        sampling: engine::H3Sampling {
            steps: num_inference_steps.unwrap_or(profile.steps),
            video_shift,
            audio_shift,
            solver: solver.map(str::parse).transpose()?.unwrap_or_default(),
            schedule_policy: schedule_policy
                .map(str::parse)
                .transpose()?
                .unwrap_or_default(),
            cache,
            refine,
            retain_trajectory,
        },
    };
    Ok(input)
}

pub(super) fn text(
    tokens: Option<Vec<i32>>,
    encoded_prompt: Option<&HostTensor>,
    token_tags: Option<Vec<i64>>,
) -> Result<engine::TextInput, Error> {
    validate_text_choice(
        tokens.is_some(),
        encoded_prompt.is_some(),
        token_tags.is_some(),
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let text = if let Some(prompt) = encoded_prompt {
        let shape = tensor_shape::<2>(prompt, Dtype::BF16, "encoded_prompt")?;
        let hidden_states = prompt
            .buffer
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .map(furiosa_opt_std::prelude::bf16::from_bits)
            .collect();
        engine::TextInput::Encoded {
            hidden_states,
            shape,
            token_tags: token_tags
                .ok_or_else(|| PyValueError::new_err("encoded_prompt requires token_tags"))?,
        }
    } else {
        engine::TextInput::Tokens(tokens.ok_or_else(|| {
            PyValueError::new_err("provide exactly one of tokens or encoded_prompt with token_tags")
        })?)
    };
    let profile = engine::H3Profile::default();
    let count = text.count()?;
    if count == 0 || count > profile.max_text_tokens {
        return Err(PyValueError::new_err(format!(
            "H3 text must contain 1..={} tokens",
            profile.max_text_tokens
        ))
        .into());
    }
    Ok(text)
}

pub(super) fn row_shapes() -> ([usize; 2], [usize; 2]) {
    engine::H3Profile::default().row_shapes
}
pub(super) fn arrays(
    py: Python<'_>,
    video: Vec<f32>,
    audio: Vec<f32>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let shapes = row_shapes();
    Ok((
        video
            .into_pyarray(py)
            .call_method1("reshape", (shapes.0,))?
            .unbind(),
        audio
            .into_pyarray(py)
            .call_method1("reshape", (shapes.1,))?
            .unbind(),
    ))
}

fn host_rows(video: &HostTensor, audio: &HostTensor) -> Result<engine::H3Latents, Error> {
    let shapes = row_shapes();
    if tensor_shape::<2>(video, Dtype::F32, "video_rows")? != shapes.0
        || tensor_shape::<2>(audio, Dtype::F32, "audio_rows")? != shapes.1
    {
        return Err(
            PyValueError::new_err("H3 requires complete FP32 video/audio row shapes").into(),
        );
    }
    Ok(engine::H3Latents {
        video_rows: floats(video)?,
        audio_rows: floats(audio)?,
    })
}
fn validate_text_choice(tokens: bool, encoded_prompt: bool, token_tags: bool) -> io::Result<()> {
    if tokens == encoded_prompt {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "provide exactly one of tokens or encoded_prompt with token_tags",
        ));
    }
    if encoded_prompt != token_tags {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "encoded_prompt and token_tags are required together",
        ));
    }
    Ok(())
}

fn tensor_shape<const N: usize>(
    tensor: &HostTensor,
    dtype: Dtype,
    name: &str,
) -> PyResult<[usize; N]> {
    let bytes = tensor
        .shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    if tensor.dtype != dtype || bytes != Some(tensor.buffer.len()) {
        return Err(PyValueError::new_err(format!(
            "{name} must hold contiguous {dtype:?} values"
        )));
    }
    tensor
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} dimensions")))
}

fn floats(host: &HostTensor) -> PyResult<Vec<f32>> {
    if host.dtype != Dtype::F32 {
        return Err(PyValueError::new_err(
            "diffusion inputs must be host float32",
        ));
    }
    Ok(host
        .buffer
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::validate_text_choice;

    #[test]
    fn text_inputs_are_exclusive_and_encoded_tags_are_required() {
        for (tokens, encoded, tags) in [(true, false, false), (false, true, true)] {
            assert!(validate_text_choice(tokens, encoded, tags).is_ok());
        }
        for (tokens, encoded, tags) in [
            (false, false, false),
            (true, true, true),
            (true, false, true),
            (false, true, false),
        ] {
            assert_eq!(
                validate_text_choice(tokens, encoded, tags)
                    .unwrap_err()
                    .kind(),
                std::io::ErrorKind::InvalidInput
            );
        }
    }
}
