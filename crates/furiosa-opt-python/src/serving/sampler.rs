use furiosa_opt_engine::serving::{
    HostLogitsSampler, HostLogitsSamplerSnapshot, LogitsSamplerConfig, RequestId, SamplerContext,
    TokenConstraint,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::{Error, decoder::Submission};

/// Per-request, per-choice sampler backed by the common opt-engine Rust implementation.
#[gen_stub_pyclass]
#[pyclass(module = "engine.serving", name = "LogitsSampler")]
struct PyLogitsSampler {
    inner: HostLogitsSampler,
}

/// Compact sampler checkpoint that rebuilds penalty counts only when rollback restores it.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.serving", name = "LogitsSamplerSnapshot")]
struct PyLogitsSamplerSnapshot {
    inner: HostLogitsSamplerSnapshot,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyLogitsSampler {
    /// Construct the shared sampler with normalized settings and existing request token history.
    #[new]
    #[pyo3(signature = (request_id, choice, prompt_tokens, generated_tokens=None, *, seed=None, min_tokens=0, temperature=0.0, top_p=1.0, top_k=None, min_p=None, stop_token_ids=None, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, logit_bias=None, allowed_token_ids=None))]
    fn new(
        request_id: String,
        choice: usize,
        prompt_tokens: Vec<u32>,
        generated_tokens: Option<Vec<u32>>,
        seed: Option<u64>,
        min_tokens: usize,
        temperature: f32,
        top_p: f32,
        top_k: Option<usize>,
        min_p: Option<f32>,
        stop_token_ids: Option<Vec<u32>>,
        repetition_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        logit_bias: Option<std::collections::HashMap<u32, f32>>,
        allowed_token_ids: Option<Vec<u32>>,
    ) -> Result<Self, Error> {
        let config = LogitsSamplerConfig {
            seed,
            min_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            stop_token_ids: stop_token_ids.unwrap_or_default(),
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            logit_bias: logit_bias.unwrap_or_default(),
            allowed_token_ids,
            logprobs: None,
        };
        let request_id = RequestId::parse(request_id)?;
        Ok(Self {
            inner: HostLogitsSampler::new(
                config,
                &request_id,
                choice,
                &prompt_tokens,
                generated_tokens.as_deref().unwrap_or_default(),
            )?,
        })
    }

    /// Capture compact RNG state; pass retained output tokens to rebuild penalty counts on rollback.
    fn snapshot(&self) -> PyLogitsSamplerSnapshot {
        PyLogitsSamplerSnapshot {
            inner: self.inner.snapshot(),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyLogitsSamplerSnapshot {
    /// Restore this RNG point with generated tokens retained by the frontend.
    fn restore(&self, generated_tokens: Vec<u32>) -> Result<PyLogitsSampler, Error> {
        Ok(PyLogitsSampler {
            inner: self.inner.restore(&generated_tokens)?,
        })
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_sample_batch, module)?)?;
    module.add_function(wrap_pyfunction!(py_sample_hbm_batch, module)?)?;
    module.add_class::<PyLogitsSampler>()?;
    module.add_class::<PyLogitsSamplerSnapshot>()?;
    Ok(())
}

/// Sample selected rows with per-request Rust state in one Python/Rust call.
#[gen_stub_pyfunction(module = "engine.serving")]
#[pyfunction(name = "sample_batch")]
#[pyo3(signature = (samplers, logits, *, allowed_token_masks=None, snapshots=false))]
fn py_sample_batch(
    py: Python<'_>,
    samplers: Vec<Py<PyLogitsSampler>>,
    logits: Vec<PyReadonlyArray1<'_, f32>>,
    allowed_token_masks: Option<PyReadonlyArray2<'_, u8>>,
    snapshots: bool,
) -> Result<(Vec<u32>, Option<Vec<Py<PyLogitsSamplerSnapshot>>>), Error> {
    if samplers.len() != logits.len() {
        return Err(PyValueError::new_err("sampler and logit row counts must match").into());
    }
    let logit_views = logits.iter().map(|row| row.as_array()).collect::<Vec<_>>();
    let vocabulary = logit_views.first().map_or(0, |row| row.len());
    if samplers.len() > 0 && vocabulary == 0 {
        return Err(PyValueError::new_err("logit rows must have a vocabulary").into());
    }
    if logit_views.iter().any(|row| row.len() != vocabulary) {
        return Err(
            PyValueError::new_err("batch sampler logit rows must have equal widths").into(),
        );
    }
    let logit_slices = logit_views
        .iter()
        .map(|row| {
            row.as_slice()
                .ok_or_else(|| PyValueError::new_err("batch sampler logits must be contiguous"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mask_view = allowed_token_masks.as_ref().map(|masks| masks.as_array());
    if mask_view
        .as_ref()
        .is_some_and(|masks| masks.shape() != [samplers.len(), vocabulary.div_ceil(8)])
    {
        return Err(PyValueError::new_err("batch sampler mask shape does not match logits").into());
    }
    let masks = mask_view
        .as_ref()
        .map(|masks| {
            masks
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("batch sampler masks must be contiguous"))
        })
        .transpose()?;
    let snapshots = sampler_snapshots(py, &samplers, snapshots)?;
    let sampled = sample_rows(py, &samplers, &logit_slices, vocabulary, masks)?;
    Ok((sampled, snapshots))
}

/// Sample selected decoder output rows in Rust without exposing vocabulary logits to Python.
#[gen_stub_pyfunction(module = "engine.serving")]
#[pyfunction(name = "sample_hbm_batch")]
#[pyo3(signature = (samplers, submissions, *, rows=None, allowed_token_masks=None, snapshots=false))]
fn py_sample_hbm_batch(
    py: Python<'_>,
    samplers: Vec<Py<PyLogitsSampler>>,
    submissions: Vec<Py<Submission>>,
    rows: Option<Vec<(usize, usize)>>,
    allowed_token_masks: Option<PyReadonlyArray2<'_, u8>>,
    snapshots: bool,
) -> Result<(Vec<u32>, Option<Vec<Py<PyLogitsSamplerSnapshot>>>), Error> {
    let shapes = submissions
        .iter()
        .map(|submission| submission.borrow(py).output_shape(py))
        .collect::<Vec<_>>();
    let Some(vocabulary) = shapes.first().and_then(|shape| shape.get(1)).copied() else {
        if !submissions.is_empty() {
            return Err(PyValueError::new_err("sampler output must have two axes").into());
        }
        if !samplers.is_empty() {
            return Err(PyValueError::new_err("samplers need decoder output rows").into());
        }
        return Ok((Vec::new(), Some(Vec::new()).filter(|_| snapshots)));
    };
    for shape in &shapes {
        if shape.len() != 2 || shape[1] != vocabulary {
            return Err(PyValueError::new_err(
                "sampler submissions must have matching matrix shapes",
            )
            .into());
        }
    }
    if vocabulary == 0 && !samplers.is_empty() {
        return Err(PyValueError::new_err("logit rows must have a vocabulary").into());
    }
    let selected = match rows {
        Some(rows) => rows,
        None => shapes
            .iter()
            .enumerate()
            .flat_map(|(submission, shape)| (0..shape[0]).map(move |row| (submission, row)))
            .collect(),
    };
    if samplers.len() != selected.len() {
        return Err(PyValueError::new_err("sampler count must match selected output rows").into());
    }
    let mut used = vec![false; submissions.len()];
    for &(submission, row) in &selected {
        let Some(shape) = shapes.get(submission) else {
            return Err(PyValueError::new_err("selected submission index is out of range").into());
        };
        if row >= shape[0] {
            return Err(PyValueError::new_err("selected output row is out of range").into());
        }
        used[submission] = true;
    }
    let mask_width = vocabulary.div_ceil(8);
    let mask_view = allowed_token_masks.as_ref().map(|masks| masks.as_array());
    if mask_view
        .as_ref()
        .is_some_and(|masks| masks.shape() != [samplers.len(), mask_width])
    {
        return Err(PyValueError::new_err("batch sampler mask shape does not match logits").into());
    }
    let masks = mask_view
        .as_ref()
        .map(|masks| {
            masks
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("batch sampler masks must be contiguous"))
        })
        .transpose()?;
    let snapshots = sampler_snapshots(py, &samplers, snapshots)?;
    let mut wait_error = None;
    for (index, submission) in submissions.iter().enumerate() {
        if used[index]
            && let Err(error) = submission.borrow(py).wait_for_completion(py)
            && wait_error.is_none()
        {
            wait_error = Some(error);
        }
    }
    if let Some(error) = wait_error {
        return Err(error.into());
    }
    let mut values = (0..submissions.len()).map(|_| None).collect::<Vec<_>>();
    for (index, submission) in submissions.iter().enumerate() {
        if !used[index] {
            continue;
        }
        let (shape, output) = submission.borrow(py).to_host_f32_ready(py)?;
        if shape != shapes[index] {
            return Err(PyValueError::new_err("sampler submission output shape changed").into());
        }
        values[index] = Some(output);
    }
    let logits = selected
        .iter()
        .map(|&(submission, row)| {
            let values = values[submission]
                .as_ref()
                .expect("selected submission was transferred");
            &values[row * vocabulary..(row + 1) * vocabulary]
        })
        .collect::<Vec<_>>();
    Ok((
        sample_rows(py, &samplers, &logits, vocabulary, masks)?,
        snapshots,
    ))
}

fn sampler_snapshots(
    py: Python<'_>,
    samplers: &[Py<PyLogitsSampler>],
    requested: bool,
) -> Result<Option<Vec<Py<PyLogitsSamplerSnapshot>>>, Error> {
    if !requested {
        return Ok(None);
    }
    Ok(Some(
        samplers
            .iter()
            .map(|sampler| {
                let inner = sampler.borrow(py).inner.snapshot();
                Py::new(py, PyLogitsSamplerSnapshot { inner })
            })
            .collect::<PyResult<Vec<_>>>()?,
    ))
}

fn sample_rows(
    py: Python<'_>,
    samplers: &[Py<PyLogitsSampler>],
    logits: &[&[f32]],
    vocabulary: usize,
    masks: Option<&[u8]>,
) -> Result<Vec<u32>, Error> {
    if samplers.len() != logits.len() {
        return Err(PyValueError::new_err("sampler and logit row counts must match").into());
    }
    if logits.iter().any(|row| row.len() != vocabulary) {
        return Err(
            PyValueError::new_err("batch sampler logit rows must have equal widths").into(),
        );
    }
    let mask_width = vocabulary.div_ceil(8);
    if masks.is_some_and(|masks| masks.len() != samplers.len() * mask_width) {
        return Err(PyValueError::new_err("batch sampler masks have an invalid byte count").into());
    }

    let mut sampled = Vec::with_capacity(samplers.len());
    for (index, (row, sampler)) in logits.iter().zip(samplers).enumerate() {
        let start = index * mask_width;
        let token_constraint =
            masks.map(|masks| TokenConstraint::PackedMask(&masks[start..start + mask_width]));
        sampled.push(
            sampler
                .borrow_mut(py)
                .inner
                .sample(row, SamplerContext { token_constraint })?
                .token_id,
        );
    }
    Ok(sampled)
}
