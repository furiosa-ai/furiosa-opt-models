//! The requests and cache of a decoder's calls, as a framework builds them.
//!
//! - A `Request` appends token IDs to one sequence, in the cache blocks its `rows` name.
//! - A loaded decoder describes its cache as a `CacheSpec` on its device; `Cache(spec, blocks)`
//!   allocates `blocks` blocks of every layer there, which the framework assigns to sequences.
//! - A decoder whose projections take LoRA adapters describes them as an `AdapterSpec`;
//!   `Adapter(spec, checkpoint)` loads a PEFT checkpoint onto its device as one.
//! - A decoder's `forward(requests, cache, adapters)` takes a list of requests, the cache they
//!   append to and the adapters they run with, which a request names by index, and returns a
//!   `Submission`: the kept output rows and the completion lease for that accepted call.

use super::model::Checkpoint;
use super::tensor::{HbmBuffer, HbmTensor};
use super::{CompletionLease, Context, Error, Shared};
use furiosa_opt_engine::Submission as EngineSubmission;
use furiosa_opt_engine::decoder::framework::{
    self as framework, PlanningError, RowSelection, ScheduledCall, ScheduledRow,
};
use furiosa_opt_engine::decoder::{self, Served};
use furiosa_opt_models::tensor::memory::Dtype;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{
    gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pyclass_enum, gen_stub_pyfunction,
    gen_stub_pymethods,
};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::ops::Range;
use std::sync::{Arc, PoisonError};

/// Adds the request and cache classes to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_admit_token_ids, module)?)?;
    module.add_function(wrap_pyfunction!(py_validate_framing, module)?)?;
    module.add_function(wrap_pyfunction!(py_prune_submissions, module)?)?;
    module.add_function(wrap_pyfunction!(py_read_outputs, module)?)?;
    module.add_function(wrap_pyfunction!(py_read_tokens, module)?)?;
    module.add_function(wrap_pyfunction!(py_wait_submissions, module)?)?;
    module.add_class::<Request>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Output>()?;
    module.add_class::<CacheSpec>()?;
    module.add_class::<Pool>()?;
    module.add_class::<Group>()?;
    module.add_class::<Kind>()?;
    module.add_class::<Cache>()?;
    module.add_class::<AdapterSpec>()?;
    module.add_class::<Adapter>()?;
    module.add_class::<Submission>()?;
    module.add_class::<ScheduledBatchResult>()?;
    Ok(())
}

fn planning_error(py: Python<'_>, error: PlanningError) -> PyErr {
    match error {
        PlanningError::Framing {
            token_count,
            scheduled,
            lengths,
            totals,
        } => {
            let error = PyValueError::new_err("framework batch framing is invalid");
            let value = error.value(py);
            value.setattr("tokens", token_count).unwrap();
            value.setattr("scheduled", scheduled).unwrap();
            value.setattr("lengths", lengths).unwrap();
            value.setattr("totals", totals).unwrap();
            error
        }
        error => PyValueError::new_err(error.to_string()),
    }
}

/// Validate and convert host IDs before allocating or uploading their HBM source.
fn admit_host_token_ids(
    ids: Option<Vec<i64>>,
    vocabulary: Option<usize>,
) -> PyResult<Option<Vec<i32>>> {
    ids.map(|ids| {
        framework::token_operand(&ids, vocabulary)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    })
    .transpose()
}

/// Validate request token IDs against their selected checkpoint vocabulary.
#[gen_stub_pyfunction(module = "engine.decoder")]
#[pyfunction(name = "admit_token_ids")]
fn py_admit_token_ids(ids: Vec<i64>, vocabulary: Option<usize>) -> PyResult<()> {
    framework::admit_token_ids(&ids, vocabulary)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Validate framing before Python page-table mapping or an empty-batch return.
#[gen_stub_pyfunction(module = "engine.decoder")]
#[pyfunction(name = "_validate_framing")]
fn py_validate_framing(
    py: Python<'_>,
    token_count: usize,
    lengths: Vec<i64>,
    totals: Vec<i64>,
) -> PyResult<()> {
    framework::validate_framing(token_count, &lengths, &totals)
        .map_err(|error| planning_error(py, error))
}

/// Read selected I32 decoder tokens from submissions in one Python/Rust call.
#[gen_stub_pyfunction(module = "engine.decoder")]
#[pyfunction(name = "read_tokens")]
fn py_read_tokens(
    py: Python<'_>,
    submissions: Vec<Py<Submission>>,
    rows: Vec<(usize, usize)>,
) -> Result<Vec<i32>, Error> {
    let shapes = submissions
        .iter()
        .map(|submission| submission.borrow(py).output_shape(py))
        .collect::<Vec<_>>();
    if shapes.iter().any(|shape| shape.len() != 1) {
        return Err(PyValueError::new_err("token submissions have one output axis").into());
    }
    let mut used = vec![false; submissions.len()];
    for &(submission, row) in &rows {
        let Some(shape) = shapes.get(submission) else {
            return Err(PyValueError::new_err("selected submission index is out of range").into());
        };
        if row >= shape[0] {
            return Err(PyValueError::new_err("selected token row is out of range").into());
        }
        used[submission] = true;
    }
    let mut wait_error = None;
    for (index, submission) in submissions.iter().enumerate() {
        if used[index] {
            if let Err(error) = submission.borrow(py).completion.wait(py)
                && wait_error.is_none()
            {
                wait_error = Some(error);
            }
        }
    }
    if let Some(error) = wait_error {
        return Err(error.into());
    }
    let mut outputs = (0..submissions.len()).map(|_| None).collect::<Vec<_>>();
    for (index, submission) in submissions.iter().enumerate() {
        if !used[index] {
            continue;
        }
        let submission = submission.borrow(py);
        let output = submission.output.borrow(py);
        let (shape, tokens) = output.to_host_i32(py)?;
        if shape != shapes[index] {
            return Err(PyValueError::new_err("token submission output shape changed").into());
        }
        outputs[index] = Some(tokens);
    }
    Ok(rows
        .iter()
        .map(|&(submission, row)| {
            outputs[submission]
                .as_ref()
                .expect("selected submission was transferred")[row]
        })
        .collect())
}

/// Read several decoder outputs as host NumPy arrays in one Python/Rust call.
#[gen_stub_pyfunction(module = "engine.decoder")]
#[pyfunction(name = "read_outputs")]
#[gen_stub(override_return_type(
    type_repr = "list[numpy.typing.NDArray[numpy.generic]]",
    imports = ("numpy", "numpy.typing")
))]
fn py_read_outputs(
    py: Python<'_>,
    #[gen_stub(override_type(
        type_repr = "collections.abc.Sequence[Submission]",
        imports = ("collections.abc",)
    ))]
    submissions: Vec<Py<Submission>>,
) -> Result<Vec<Py<PyAny>>, Error> {
    let mut wait_error = None;
    for submission in &submissions {
        if let Err(error) = submission.borrow(py).completion.wait(py)
            && wait_error.is_none()
        {
            wait_error = Some(error);
        }
    }
    if let Some(error) = wait_error {
        return Err(error.into());
    }
    submissions
        .iter()
        .map(|submission| submission.borrow(py).to_host_numpy_ready(py))
        .collect()
}

/// Poll accepted decoder work as one Python/Rust call and return unfinished submissions.
#[gen_stub_pyfunction(module = "engine.decoder")]
#[pyfunction(name = "prune_submissions")]
fn py_prune_submissions(
    py: Python<'_>,
    #[gen_stub(override_type(
        type_repr = "collections.abc.Sequence[Submission]",
        imports = ("collections.abc",)
    ))]
    submissions: Vec<Py<Submission>>,
) -> PyResult<Vec<Py<Submission>>> {
    let mut pending = Vec::with_capacity(submissions.len());
    let mut poll_error = None;
    for submission in &submissions {
        match submission.borrow(py).completion.done(py) {
            Ok(false) => pending.push(submission.clone_ref(py)),
            Ok(true) => {}
            Err(error) if poll_error.is_none() => poll_error = Some(error),
            Err(_) => {}
        }
    }
    if let Some(error) = poll_error {
        return Err(error);
    }
    Ok(pending)
}

/// Wait for accepted decoder work as one Python/Rust call.
#[gen_stub_pyfunction(module = "engine.decoder")]
#[pyfunction(name = "wait_submissions")]
fn py_wait_submissions(
    py: Python<'_>,
    #[gen_stub(override_type(
        type_repr = "collections.abc.Sequence[Submission]",
        imports = ("collections.abc",)
    ))]
    submissions: Vec<Py<Submission>>,
) -> PyResult<()> {
    let mut wait_error = None;
    for submission in submissions {
        if let Err(error) = submission.borrow(py).completion.wait(py)
            && wait_error.is_none()
        {
            wait_error = Some(error);
        }
    }
    if let Some(error) = wait_error {
        return Err(error);
    }
    Ok(())
}

/// Submit one call and keep the accepted device work beside its output until the caller releases it.
pub(super) fn forward(
    py: Python<'_>,
    model: &dyn Served,
    context: &Shared,
    cache: &Cache,
    requests: Vec<PyRef<'_, Request>>,
    adapters: Vec<Option<PyRef<'_, Adapter>>>,
) -> Result<Py<Submission>, Error> {
    let requests = (requests.iter())
        .map(|request| request.on(context))
        .collect::<Result<Vec<_>, Error>>()?;
    submit(py, model, context, cache, requests, &adapters, Vec::new())
}

/// One scheduled row's sequence, position, chunk-final marker, token source and source row.
pub(super) type ScheduledInputRowTuple = (usize, usize, bool, usize, usize);

/// One scheduled sequence's cache blocks and adapter slot.
pub(super) type ScheduledSequenceTuple = (Vec<Vec<u32>>, Option<usize>);

/// Framework token count, scheduled row lengths and total sequence lengths.
pub(super) type TokenFramingTuple = (usize, Vec<i64>, Vec<i64>);

/// One request's owned execution fields after tuple-shaped Python input is unpacked.
pub(super) struct ScheduledRequestInput {
    cache_blocks: Vec<Vec<u32>>,
    cached: usize,
    source_index: usize,
    source_start: usize,
    source_end: usize,
    keep: Kept,
    adapter_index: Option<usize>,
    positions: Option<Py<HbmTensor>>,
    mask: Option<Py<HbmTensor>>,
    overrides: Vec<(usize, Py<HbmTensor>)>,
}

struct ScheduledSequenceInput {
    cache_blocks: Vec<Vec<u32>>,
    adapter_index: Option<usize>,
}

impl From<ScheduledSequenceTuple> for ScheduledSequenceInput {
    fn from((cache_blocks, adapter_index): ScheduledSequenceTuple) -> Self {
        Self {
            cache_blocks,
            adapter_index,
        }
    }
}

/// Submit prepared engine requests with one shared cache and adapter list.
fn submit(
    py: Python<'_>,
    model: &dyn Served,
    context: &Shared,
    cache: &Cache,
    requests: Vec<decoder::Request>,
    adapters: &[Option<PyRef<'_, Adapter>>],
    token_sources: Vec<Py<PyAny>>,
) -> Result<Py<Submission>, Error> {
    if !Arc::ptr_eq(&cache.context, context) {
        return Err(PyValueError::new_err("the cache lies on another device").into());
    }
    let adapters = (adapters.iter())
        .map(|adapter| {
            adapter
                .as_ref()
                .map(|adapter| adapter.on(context))
                .transpose()
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let cache_layers = cache
        .inner
        .layers()
        .iter()
        .map(|layer| layer.alias(..).map_err(Error::from))
        .collect::<Result<Vec<_>, _>>()?;
    let adapter_refs = adapters.iter().map(Option::as_ref).collect::<Vec<_>>();
    let submission = py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(model.forward_tracked(device, &cache.inner, &requests, &adapter_refs))
    })?;
    let EngineSubmission { output, completion } = submission;
    let completion = Arc::new(completion.retain((requests, cache_layers, adapters, token_sources)));
    let completion_guard = [Arc::clone(&completion)];
    let output = match Py::new(
        py,
        HbmTensor {
            buffer: output.buffer,
            shape: output.shape,
            dtype: output.dtype,
            context: context.clone(),
            completion: Some(CompletionLease::shared(Arc::clone(&completion), context)),
        },
    ) {
        Ok(output) => output,
        Err(error) => return Err(construction_error(py, context, error, &completion_guard)),
    };
    match Py::new(
        py,
        Submission {
            output,
            completion: CompletionLease::shared(Arc::clone(&completion), context),
        },
    ) {
        Ok(submission) => Ok(submission),
        Err(error) => Err(construction_error(py, context, error, &completion_guard)),
    }
}

/// Validate and submit every model-limited chunk before returning to Python.
fn submit_chunks(
    py: Python<'_>,
    model: &dyn Served,
    context: &Shared,
    cache: &Cache,
    requests: Vec<Vec<decoder::Request>>,
    token_sources: Vec<Vec<Py<PyAny>>>,
    adapters: &[Option<PyRef<'_, Adapter>>],
) -> Result<Vec<Py<Submission>>, Error> {
    if requests.len() != token_sources.len() {
        return Err(
            PyValueError::new_err("chunk request owners do not match the chunk count").into(),
        );
    }
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    if !Arc::ptr_eq(&cache.context, context) {
        return Err(PyValueError::new_err("the cache lies on another device").into());
    }
    let adapters = Arc::new(
        adapters
            .iter()
            .map(|adapter| {
                adapter
                    .as_ref()
                    .map(|adapter| adapter.on(context))
                    .transpose()
            })
            .collect::<Result<Vec<_>, Error>>()?,
    );
    let adapter_refs = adapters.iter().map(Option::as_ref).collect::<Vec<_>>();
    let cache_layers = Arc::new(
        cache
            .inner
            .layers()
            .iter()
            .map(|layer| layer.alias(..).map_err(Error::from))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let chunks = requests.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let submissions = py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(model.forward_chunks_tracked(device, &cache.inner, &chunks, &adapter_refs))
    })?;

    if submissions.len() != requests.len() {
        let owners = Arc::new((requests, cache_layers, adapters, token_sources));
        let completions = submissions
            .into_iter()
            .map(|submission| {
                let completion = Arc::new(submission.completion.retain(Arc::clone(&owners)));
                completion
            })
            .collect::<Vec<_>>();
        let reason = PyRuntimeError::new_err(format!(
            "engine returned {} chunk submissions for {} requests",
            completions.len(),
            owners.0.len()
        ));
        return Err(construction_error(py, context, reason, &completions));
    }

    let mut tracked = Vec::with_capacity(submissions.len());
    for ((requests, token_sources), submission) in
        requests.into_iter().zip(token_sources).zip(submissions)
    {
        let EngineSubmission { output, completion } = submission;
        let completion = Arc::new(completion.retain((
            requests,
            Arc::clone(&cache_layers),
            Arc::clone(&adapters),
            token_sources,
        )));
        tracked.push((output, completion));
    }
    let completion_guard = tracked
        .iter()
        .map(|(_, completion)| Arc::clone(completion))
        .collect::<Vec<_>>();
    let mut outputs = Vec::with_capacity(tracked.len());
    for (output, completion) in tracked {
        let output = match Py::new(
            py,
            HbmTensor {
                buffer: output.buffer,
                shape: output.shape,
                dtype: output.dtype,
                context: context.clone(),
                completion: Some(CompletionLease::shared(Arc::clone(&completion), context)),
            },
        ) {
            Ok(output) => output,
            Err(error) => return Err(construction_error(py, context, error, &completion_guard)),
        };
        let submission = Py::new(
            py,
            Submission {
                output,
                completion: CompletionLease::shared(Arc::clone(&completion), context),
            },
        );
        match submission {
            Ok(submission) => outputs.push(submission),
            Err(error) => return Err(construction_error(py, context, error, &completion_guard)),
        }
    }
    Ok(outputs)
}

fn drain_completions(
    py: Python<'_>,
    context: &Shared,
    completions: &[Arc<furiosa_opt_engine::Completion>],
) -> Result<(), String> {
    py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { runtime, .. } = &mut *shared;
        let mut first_error = None;
        for completion in completions {
            if let Err(error) = runtime.block_on(completion.ended()) {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), |error| Err(error.to_string()))
    })
}

fn construction_error(
    py: Python<'_>,
    context: &Shared,
    cause: PyErr,
    completions: &[Arc<furiosa_opt_engine::Completion>],
) -> Error {
    match drain_completions(py, context, completions) {
        Ok(()) => cause.into(),
        Err(completion_error) => PyRuntimeError::new_err(format!(
            "Python wrapper construction failed: {cause}; accepted decoder work also failed while draining: {completion_error}"
        ))
        .into(),
    }
}

/// Convert one flat framework descriptor into the engine's owning request views.
fn batch_request_on(
    py: Python<'_>,
    context: &Shared,
    sources: &[Py<PyAny>],
    input: ScheduledRequestInput,
) -> Result<decoder::Request, Error> {
    let ScheduledRequestInput {
        cache_blocks,
        cached,
        source_index,
        source_start,
        source_end,
        keep,
        adapter_index,
        positions,
        mask,
        overrides,
    } = input;
    let source = sources
        .get(source_index)
        .ok_or_else(|| PyValueError::new_err("request token source index is out of range"))?;
    let source = source.bind(py);
    let source = if source.is_instance_of::<HbmTensor>() {
        source
            .extract::<Py<HbmTensor>>()
            .map_err(|error| PyTypeError::new_err(error.to_string()))?
    } else if source.is_instance_of::<Submission>() {
        source
            .extract::<PyRef<'_, Submission>>()
            .map_err(|error| PyTypeError::new_err(error.to_string()))?
            .output
            .clone_ref(py)
    } else {
        return Err(
            PyValueError::new_err("token sources are HBM tensors or decoder submissions").into(),
        );
    };
    let source = source.borrow(py);
    if !Arc::ptr_eq(&source.context, context) {
        return Err(PyValueError::new_err("a request tensor lies on another device").into());
    }
    if source.dtype != Dtype::I32 || source.shape.len() != 1 {
        return Err(PyValueError::new_err("token sources are one-dimensional I32 IDs").into());
    }
    if source_start > source_end || source_end > source.shape[0] {
        return Err(PyValueError::new_err("request token range is out of bounds").into());
    }
    let buffer = |tensor: &Py<HbmTensor>| -> Result<_, Error> {
        let tensor = tensor.get();
        if !Arc::ptr_eq(&tensor.context, context) {
            return Err(PyValueError::new_err("a request tensor lies on another device").into());
        }
        Ok(tensor.buffer.alias(..)?)
    };
    let tokens = decoder::Rows::new(&source.buffer.alias(..)?, source_start..source_end)?;
    Ok(decoder::Request {
        rows: cache_blocks,
        cached,
        tokens,
        keep: keep.0,
        adapter: adapter_index,
        positions: positions
            .as_ref()
            .map(|tensor| buffer(tensor))
            .transpose()?,
        mask: mask.as_ref().map(|tensor| buffer(tensor)).transpose()?,
        overrides: overrides
            .iter()
            .map(|(offset, rows)| {
                let source = rows.get();
                Ok((
                    *offset,
                    decoder::HbmTensor {
                        buffer: buffer(rows)?,
                        shape: source.shape.clone(),
                        dtype: source.dtype,
                    },
                ))
            })
            .collect::<Result<_, Error>>()?,
    })
}

/// Build requests for one decoder-sized slice of a scheduled batch.
fn scheduled_requests(
    py: Python<'_>,
    context: &Shared,
    token_sources: &[Py<PyAny>],
    sequences: &[ScheduledSequenceInput],
    plan: ScheduledCall,
) -> Result<(Vec<decoder::Request>, Vec<usize>), Error> {
    let ScheduledCall {
        requests: planned,
        kept_rows,
    } = plan;
    let requests = planned
        .into_iter()
        .map(|request| {
            let sequence = sequences
                .get(request.sequence_index)
                .ok_or_else(|| PyValueError::new_err("scheduled sequence index is out of range"))?;
            batch_request_on(
                py,
                context,
                token_sources,
                ScheduledRequestInput {
                    cache_blocks: sequence.cache_blocks.clone(),
                    cached: request.cached,
                    source_index: request.source_index,
                    source_start: request.source_rows.start,
                    source_end: request.source_rows.end,
                    keep: Kept(request.keep),
                    adapter_index: sequence.adapter_index,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((requests, kept_rows))
}

/// Plan one framework batch, upload host IDs once, and submit decoder-sized slices without
/// returning to Python between them.
pub(super) fn forward_scheduled_batch(
    py: Python<'_>,
    model: &dyn Served,
    context: &Shared,
    cache: &Cache,
    token_sources: Vec<Py<PyAny>>,
    scheduled_rows: Vec<ScheduledInputRowTuple>,
    sequence_inputs: Vec<ScheduledSequenceTuple>,
    keep_all_rows: bool,
    host_token_ids: Option<Vec<i64>>,
    vocabulary_size: Option<usize>,
    token_framing: Option<TokenFramingTuple>,
    adapters: Vec<Option<PyRef<'_, Adapter>>>,
) -> Result<Vec<Py<ScheduledBatchResult>>, Error> {
    if let Some((token_count, lengths, totals)) = token_framing {
        framework::validate_framing(token_count, &lengths, &totals)
            .map_err(|error| planning_error(py, error))?;
    }
    let mut token_sources = token_sources;
    if let Some(tokens) = admit_host_token_ids(host_token_ids, vocabulary_size)? {
        if !tokens.is_empty() {
            let tensor = HbmTensor::upload_i32(context, py, tokens)?;
            token_sources.push(Py::new(py, tensor)?.into_any());
        }
    }

    let scheduled = scheduled_rows
        .into_iter()
        .map(
            |(sequence_index, position, last_in_sequence_chunk, source_index, source_row)| {
                ScheduledRow {
                    sequence_index,
                    position,
                    last_in_sequence_chunk,
                    source_index,
                    source_row,
                }
            },
        )
        .collect::<Vec<_>>();
    let sequences = sequence_inputs
        .into_iter()
        .map(ScheduledSequenceInput::from)
        .collect::<Vec<_>>();
    let limits = model.limits();
    let selection = if keep_all_rows {
        RowSelection::All
    } else {
        RowSelection::ChunkFinal
    };
    let chunks = ScheduledCall::partition(&scheduled, selection, limits.rows, limits.prompt_slots)
        .map_err(|error| planning_error(py, error))?;
    let mut request_chunks = Vec::with_capacity(chunks.len());
    let mut source_chunks = Vec::with_capacity(chunks.len());
    let mut input_ranges = Vec::with_capacity(chunks.len());
    let mut output_rows = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let input_range = chunk.input_rows.clone();
        let offset = input_range.start;
        let mut source_indexes = chunk
            .call
            .requests
            .iter()
            .map(|request| request.source_index)
            .collect::<Vec<_>>();
        source_indexes.sort_unstable();
        source_indexes.dedup();
        let sources = source_indexes
            .into_iter()
            .map(|index| {
                token_sources
                    .get(index)
                    .map(|source| source.clone_ref(py))
                    .ok_or_else(|| {
                        PyValueError::new_err("request token source index is out of range")
                    })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let (requests, kept) =
            scheduled_requests(py, context, &token_sources, &sequences, chunk.call)?;
        request_chunks.push(requests);
        source_chunks.push(sources);
        input_ranges.push(input_range);
        output_rows.push(kept.into_iter().map(|row| offset + row).collect());
    }
    let submissions = submit_chunks(
        py,
        model,
        context,
        cache,
        request_chunks,
        source_chunks,
        &adapters,
    )?;
    let completion_guard = submissions
        .iter()
        .map(|submission| submission.borrow(py).completion.keepalive())
        .collect::<Vec<_>>();
    let mut results = Vec::with_capacity(submissions.len());
    for ((submission, input_rows), kept_rows) in
        submissions.into_iter().zip(input_ranges).zip(output_rows)
    {
        let result = Py::new(
            py,
            ScheduledBatchResult {
                submission: submission.clone_ref(py),
                input_rows,
                kept_rows,
            },
        );
        match result {
            Ok(result) => results.push(result),
            Err(error) => return Err(construction_error(py, context, error, &completion_guard)),
        }
    }
    Ok(results)
}

/// Accepted device work and the tensor it writes; callers observe completion in batches.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(crate) struct Submission {
    output: Py<HbmTensor>,
    completion: CompletionLease,
}

/// One decoder submission and the scheduled input rows it covers and returns.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(crate) struct ScheduledBatchResult {
    submission: Py<Submission>,
    input_rows: Range<usize>,
    kept_rows: Vec<usize>,
}

#[gen_stub_pymethods]
#[pymethods]
impl ScheduledBatchResult {
    /// The accepted device work for this chunk.
    #[getter]
    fn submission(&self, py: Python<'_>) -> Py<Submission> {
        self.submission.clone_ref(py)
    }

    /// The half-open range of scheduled input rows submitted in this chunk.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "range"))]
    fn input_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyRange>> {
        PyRange::new(
            py,
            self.input_rows.start.try_into()?,
            self.input_rows.end.try_into()?,
        )
    }

    /// Indexes of retained output rows in the original scheduled batch.
    #[getter]
    fn kept_rows(&self) -> Vec<usize> {
        self.kept_rows.clone()
    }
}

impl Submission {
    /// The output dimensions without waiting for the device call.
    pub(crate) fn output_shape(&self, py: Python<'_>) -> Vec<usize> {
        self.output.borrow(py).shape.clone()
    }

    pub(crate) fn wait_for_completion(&self, py: Python<'_>) -> Result<(), Error> {
        Ok(self.completion.wait(py)?)
    }

    /// Wait for this call and copy its F32 logits into Rust memory for shared sampling.
    pub(crate) fn to_host_f32(&self, py: Python<'_>) -> Result<(Vec<usize>, Vec<f32>), Error> {
        self.wait_for_completion(py)?;
        self.to_host_f32_ready(py)
    }

    pub(crate) fn to_host_f32_ready(
        &self,
        py: Python<'_>,
    ) -> Result<(Vec<usize>, Vec<f32>), Error> {
        self.output.borrow(py).to_host_f32(py)
    }

    /// Wait for this call and return its output as a host NumPy array.
    pub(crate) fn to_host_numpy(&self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        self.wait_for_completion(py)?;
        self.to_host_numpy_ready(py)
    }

    /// Copy output after a batched caller has already observed every completion.
    pub(crate) fn to_host_numpy_ready(&self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        self.output.borrow(py).to_host_numpy(py)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Submission {
    /// Output dimensions without waiting for the device call.
    #[getter]
    fn shape(&self, py: Python<'_>) -> Vec<usize> {
        self.output_shape(py)
    }

    /// The output tensor written by this call.
    #[getter]
    fn output(&self, py: Python<'_>) -> Py<HbmTensor> {
        self.output.clone_ref(py)
    }
}

/// One sequence's `tokens` after the `cached` positions its blocks hold: row `i`, position
/// `p = cached + i`, writes slot `p % block` of block `rows[0][p // block]` and attends `0..=p`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Request {
    /// The sequence's block IDs, a list for each group of the cache.
    #[pyo3(get)]
    rows: Vec<Vec<u32>>,
    /// Positions already in the cache.
    #[pyo3(get)]
    cached: usize,
    /// One-dimensional I32 token IDs.
    #[pyo3(get)]
    tokens: Py<HbmTensor>,
    /// The appended rows the call returns.
    #[pyo3(get)]
    keep: Kept,
    /// The slot of the adapter the sequence runs with.
    #[pyo3(get)]
    adapter: Option<usize>,
    /// I32 positions `[R, n]` of the `n` appended rows, where `R` is 1, or 3 for rotary positions
    /// in three sections; `None` is position `cached + i` for row `i`.
    #[pyo3(get)]
    positions: Option<Py<HbmTensor>>,
    /// `[n, n]` booleans: whether appended row `i` sees appended row `j`; every row sees the cached
    /// positions. `None` is causal.
    #[pyo3(get)]
    mask: Option<Py<HbmTensor>>,
    /// BF16 rows of the body's width that replace the embeddings of the appended rows from each
    /// offset on.
    #[pyo3(get)]
    overrides: Vec<(usize, Py<HbmTensor>)>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Request {
    /// `tokens` lie on the model's device. The engine never reads an ID, so the framework keeps
    /// every ID within the model's vocabulary: an ID outside it reads other device memory.
    ///
    /// Raises:
    ///     ValueError: `tokens` are not one-dimensional I32 IDs, or `keep` is a range with a step
    ///         other than 1 or a negative bound.
    #[new]
    #[pyo3(
        signature = (
            rows, cached, tokens, keep=Kept(decoder::Keep::Last),
            *, adapter=None, positions=None, mask=None, overrides=Vec::new(),
        ),
        text_signature = "(rows, cached, tokens, keep=..., *, adapter=None, positions=None, \
                          mask=None, overrides=[])"
    )]
    fn new(
        rows: Vec<Vec<u32>>,
        cached: usize,
        tokens: Bound<'_, HbmTensor>,
        keep: Kept,
        adapter: Option<usize>,
        positions: Option<Py<HbmTensor>>,
        mask: Option<Py<HbmTensor>>,
        overrides: Vec<(usize, Py<HbmTensor>)>,
    ) -> PyResult<Self> {
        let ids = tokens.get();
        if ids.shape.len() != 1 || ids.dtype != Dtype::I32 {
            return Err(PyValueError::new_err("tokens are one-dimensional I32 IDs"));
        }
        Ok(Self {
            rows,
            cached,
            tokens: tokens.unbind(),
            keep,
            adapter,
            positions,
            mask,
            overrides,
        })
    }
}

impl Request {
    /// This request as the call on the device of `context` reads it; refuses a tensor on another
    /// device.
    fn on(&self, context: &Shared) -> Result<decoder::Request, Error> {
        let buffer = |tensor: &Py<HbmTensor>| -> Result<_, Error> {
            let tensor = tensor.get();
            if !Arc::ptr_eq(&tensor.context, context) {
                return Err(
                    PyValueError::new_err("a request tensor lies on another device").into(),
                );
            }
            Ok(tensor.buffer.alias(..)?)
        };
        let tokens = decoder::Rows::new(&buffer(&self.tokens)?, 0..self.tokens.get().shape[0])?;
        Ok(decoder::Request {
            rows: self.rows.clone(),
            cached: self.cached,
            tokens,
            keep: self.keep.0,
            adapter: self.adapter,
            positions: self.positions.as_ref().map(buffer).transpose()?,
            mask: self.mask.as_ref().map(buffer).transpose()?,
            overrides: (self.overrides.iter())
                .map(|(offset, rows)| {
                    let source = rows.get();
                    Ok((
                        *offset,
                        decoder::HbmTensor {
                            buffer: buffer(rows)?,
                            shape: source.shape.clone(),
                            dtype: source.dtype,
                        },
                    ))
                })
                .collect::<Result<_, Error>>()?,
        })
    }
}

/// The appended rows of a request that a call returns; `range(a, b)` returns rows `a` to `b - 1`.
#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "engine.decoder"
)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Keep {
    /// None of them; the call only writes their keys and values.
    None,
    /// The last one.
    Last,
    /// All of them, in position order.
    All,
}

/// What a decoder's call returns of each kept row.
#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "engine.decoder"
)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Output {
    /// Its greedy token ID.
    Tokens,
    /// Its hidden values.
    Hidden,
    /// Its scores.
    Scores,
    /// Its complete vocabulary logits.
    Logits,
}

impl From<decoder::Output> for Output {
    fn from(output: decoder::Output) -> Self {
        match output {
            decoder::Output::Tokens => Self::Tokens,
            decoder::Output::Hidden => Self::Hidden,
            decoder::Output::Scores => Self::Scores,
            decoder::Output::Logits => Self::Logits,
        }
    }
}

/// A `Keep`, or the `range` of the rows a request keeps.
#[derive(Clone, Copy)]
pub(super) struct Kept(pub(super) decoder::Keep);

impl<'a, 'py> FromPyObject<'a, 'py> for Kept {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let Ok(rows) = object.cast::<PyRange>() else {
            return Ok(Self(match *object.extract::<PyRef<'py, Keep>>()? {
                Keep::None => decoder::Keep::None,
                Keep::Last => decoder::Keep::Last,
                Keep::All => decoder::Keep::All,
            }));
        };
        let row = |bound: isize| usize::try_from(bound).ok();
        match (rows.step()?, row(rows.start()?), row(rows.stop()?)) {
            (1, Some(start), Some(stop)) => Ok(Self(decoder::Keep::Range(start, stop))),
            _ => Err(PyValueError::new_err(
                "kept rows are a range of consecutive rows",
            )),
        }
    }
}

impl<'py> IntoPyObject<'py> for Kept {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self.0 {
            decoder::Keep::None => Keep::None.into_bound_py_any(py),
            decoder::Keep::Last => Keep::Last.into_bound_py_any(py),
            decoder::Keep::All => Keep::All.into_bound_py_any(py),
            decoder::Keep::Range(start, stop) => {
                PyRange::new(py, start.try_into()?, stop.try_into()?).map(Bound::into_any)
            }
        }
    }
}

impl PyStubType for Kept {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Keep | range")
    }
}

/// The cache a loaded decoder's calls read: block formats, and the groups of layers that use
/// them. `Cache(spec, blocks)` allocates its storage on the decoder's device.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct CacheSpec {
    inner: decoder::CacheSpec,
    context: Shared,
}

impl CacheSpec {
    /// The cache the calls of `model`, on the device of `context`, read.
    pub(super) fn of(model: &dyn Served, context: &Shared) -> Self {
        Self {
            inner: model.limits().cache,
            context: context.clone(),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl CacheSpec {
    /// Block formats, which groups name by index.
    #[getter]
    fn pools(&self) -> Vec<Pool> {
        self.inner.pools.iter().copied().map(Pool).collect()
    }

    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    #[getter]
    fn groups(&self) -> Vec<Group> {
        self.inner.groups.iter().cloned().map(Group).collect()
    }

    /// Return the block format and layer range for one full-history paged group.
    ///
    /// Raises:
    ///     NotImplementedError: The cache has multiple groups, a non-paged group, a sliding
    ///         window, empty layers or pool, or an invalid pool reference.
    #[gen_stub(override_return_type(type_repr = "tuple[Pool, range | list[int]]"))]
    fn single_full_history_paged<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Pool, Bound<'py, PyAny>)> {
        let layout = self
            .inner
            .single_full_history_paged()
            .map_err(|error| PyNotImplementedError::new_err(error.to_string()))?;
        let layers = layer_indexes(layout.layers.iter().collect(), py)?;
        Ok((Pool(layout.pool), layers))
    }

    /// Maximum equal cache block count for this spec and other caches sharing one rank's memory.
    ///
    /// Raises:
    ///     ValueError: The cache geometry is invalid or its size overflows.
    fn max_blocks_for_budget(
        &self,
        budget_bytes: usize,
        others: Vec<PyRef<'_, CacheSpec>>,
    ) -> PyResult<usize> {
        let others = others.iter().map(|cache| &cache.inner).collect::<Vec<_>>();
        self.inner
            .max_blocks_for_budget(budget_bytes, &others)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

/// A block format.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Pool(decoder::Pool);

#[gen_stub_pymethods]
#[pymethods]
impl Pool {
    /// Tokens one block holds.
    #[getter]
    fn block(&self) -> usize {
        self.0.block
    }

    /// Bytes one block of one layer spans: a page.
    #[getter]
    fn bytes(&self) -> usize {
        self.0.bytes
    }

    /// Validate the model's full-attention key/value row format against this pool.
    ///
    /// Raises:
    ///     ValueError: The dimensions are empty, overflow, or do not match the pool's row stride.
    fn validate_full_attention_row_stride(
        &self,
        kv_heads: usize,
        head_size: usize,
        element_bytes: usize,
    ) -> PyResult<usize> {
        self.0
            .validate_full_attention_row_stride(kv_heads, head_size, element_bytes)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Group(decoder::Group);

#[gen_stub_pymethods]
#[pymethods]
impl Group {
    /// Index of the pool in `CacheSpec.pools`.
    #[getter]
    fn pool(&self) -> usize {
        self.0.pool
    }

    /// The model layers the group caches.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "range | list[int]"))]
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        layer_indexes(self.0.layers.iter().collect(), py)
    }

    /// What the group's blocks hold.
    #[getter]
    fn kind(&self) -> Kind {
        match self.0.kind {
            decoder::Kind::Paged { .. } => Kind::Paged {},
            decoder::Kind::State => Kind::State {},
            decoder::Kind::Cross { length } => Kind::Cross { length },
        }
    }

    /// Positions a row attends back to in a sliding window; `None` attends the whole history.
    #[getter]
    fn window(&self) -> Option<usize> {
        match self.0.kind {
            decoder::Kind::Paged { window } => window,
            decoder::Kind::State | decoder::Kind::Cross { .. } => None,
        }
    }
}

fn layer_indexes<'py>(layers: Vec<usize>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    if let (Some(start), Some(end)) = (
        layers.first().copied(),
        layers.last().and_then(|last| last.checked_add(1)),
    ) && end - start == layers.len()
    {
        return PyRange::new(py, start.try_into()?, end.try_into()?).map(Bound::into_any);
    }
    Ok(pyo3::types::PyList::new(py, layers)?.into_any())
}

/// What the blocks of a group hold.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    Paged {},
    /// A recurrent state a block: the current one, then one for each draft position.
    State {},
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

/// The storage of a `CacheSpec`: `blocks` blocks of every layer it lists, on the device of the
/// decoder it describes. The framework assigns the blocks to sequences.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Cache {
    inner: decoder::Cache,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Cache {
    /// Allocate `blocks` blocks of every layer `spec` lists.
    ///
    /// Raises:
    ///     ValueError: `blocks` is zero or more than a layer's I32 byte offsets reach.
    ///     RuntimeError: The allocation fails.
    #[new]
    fn new(py: Python<'_>, spec: &CacheSpec, blocks: usize) -> Result<Self, Error> {
        let device = &Context::lock(&spec.context, py).device;
        Ok(Self {
            inner: decoder::Cache::new(device, &spec.inner, blocks)?,
            context: spec.context.clone(),
        })
    }

    /// Blocks per layer.
    #[getter]
    fn blocks(&self) -> usize {
        self.inner.blocks()
    }

    /// Each layer's storage, group by group, for host snapshots of assigned blocks; a copy to the
    /// host waits for the calls submitted before it that write these bytes.
    #[getter]
    fn layers(&self) -> Result<Vec<HbmBuffer>, Error> {
        let layer = |layer: &furiosa_opt_std::prelude::HbmBuffer| -> Result<_, Error> {
            Ok(HbmBuffer {
                inner: layer.alias(..)?,
                context: self.context.clone(),
                completion: None,
            })
        };
        self.inner.layers().iter().map(layer).collect()
    }

    /// The spec the cache was allocated for.
    #[getter]
    fn spec(&self) -> CacheSpec {
        CacheSpec {
            inner: self.inner.spec().clone(),
            context: self.context.clone(),
        }
    }
}

/// The LoRA adapters a loaded decoder's calls run their requests with: `RANK`, the rank every
/// update holds, and `SLOTS`, the adapters one call runs with. `Adapter(spec, checkpoint)` loads
/// one onto the decoder's device.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct AdapterSpec {
    load: decoder::Loader,
    context: Shared,
}

impl AdapterSpec {
    /// The adapters of `model`, on the device of `context`; none when its calls run none.
    pub(super) fn of(model: &dyn Served, context: &Shared) -> Option<Self> {
        model.adapters().map(|load| Self {
            load,
            context: context.clone(),
        })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl AdapterSpec {
    /// The rank an adapter's updates hold at most: a checkpoint of a lower rank is zero-padded.
    #[classattr]
    const RANK: usize = furiosa_opt_models::modules::lora::RANK;

    /// The adapters one call runs with at most: the length of the list `forward` takes.
    #[classattr]
    const SLOTS: usize = decoder::SLOTS;
}

/// A PEFT LoRA checkpoint loaded onto a decoder's device as its adapter tree: each adapted
/// module's `lora_A` and `lora_B`, the scale folded in. Nothing changes it, so a call reads it in
/// place; a framework makes it active by putting it in a slot of the list a call takes.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Adapter {
    inner: decoder::Adapter,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Adapter {
    /// Load `checkpoint`, a PEFT LoRA checkpoint opened with its `adapter_config.json` as its
    /// config, as an adapter of the decoder `spec` describes.
    ///
    /// Raises:
    ///     ValueError: A factor is missing, malformed or of another shape, or the checkpoint
    ///         holds a tensor no adapted module reads.
    ///     NotImplementedError: The configuration asks for an update a term does not hold, such as
    ///         DoRA, a bias or a rank past `AdapterSpec.RANK`.
    ///     RuntimeError: The device fails.
    #[new]
    fn new(py: Python<'_>, spec: &AdapterSpec, checkpoint: &Checkpoint) -> Result<Self, Error> {
        let inner = py.detach(|| {
            let mut context = spec.context.lock().unwrap_or_else(PoisonError::into_inner);
            (spec.load)(&checkpoint.0, &mut context.device)
        })?;
        Ok(Self {
            inner,
            context: spec.context.clone(),
        })
    }
}

impl Adapter {
    /// This adapter as a call on the device of `context` reads it; refuses one on another device.
    fn on(&self, context: &Shared) -> Result<decoder::Adapter, Error> {
        if !Arc::ptr_eq(&self.context, context) {
            return Err(PyValueError::new_err("an adapter lies on another device").into());
        }
        Ok(self.inner.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyTypeError;
    use pyo3::types::PyDict;

    /// Kept rows read as a `Keep` or as a range of consecutive rows; a range with another step or
    /// a negative bound is refused with `ValueError`, and another value with `TypeError`.
    #[test]
    fn reads_kept_rows_as_a_keep_or_a_range() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope.set_item("Keep", py.get_type::<Keep>()).unwrap();
            let keep = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap())
                    .extract::<Kept>()
                    .map(|Kept(keep)| keep)
            };
            assert_eq!(keep(c"Keep.LAST").unwrap(), decoder::Keep::Last);
            assert_eq!(keep(c"range(1, 3)").unwrap(), decoder::Keep::Range(1, 3));
            for refused in [c"range(0, 4, 2)", c"range(-1, 2)", c"range(0, -1)"] {
                let error = keep(refused).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py), "{refused:?}");
                let reason = error.value(py).to_string();
                assert_eq!(reason, "kept rows are a range of consecutive rows");
            }
            let error = keep(c"5").unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py), "{error}");
            let reason = error.value(py).to_string();
            assert_eq!(reason, "'int' object cannot be cast as 'Keep'");
        });
    }

    #[test]
    fn admits_host_token_ids_before_upload() {
        Python::initialize();
        Python::attach(|py| {
            assert_eq!(
                admit_host_token_ids(Some(vec![0, 31]), Some(32)).unwrap(),
                Some(vec![0, 31])
            );
            for (ids, vocabulary, expected) in [
                (
                    vec![-1],
                    Some(32),
                    "token ID -1 lies outside the vocabulary of 32 tokens",
                ),
                (
                    vec![32],
                    Some(32),
                    "token ID 32 lies outside the vocabulary of 32 tokens",
                ),
                (
                    vec![0],
                    None,
                    "token ID 0 cannot be checked because the model vocabulary is unavailable",
                ),
            ] {
                let error = admit_host_token_ids(Some(ids), vocabulary).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
                assert_eq!(error.value(py).to_string(), expected);
            }
            let overflowing = i64::from(i32::MAX) + 1;
            let error = admit_host_token_ids(
                Some(vec![overflowing]),
                usize::try_from(overflowing).ok().map(|id| id + 1),
            )
            .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(
                error.value(py).to_string(),
                format!("token ID {overflowing} does not fit the decoder's I32 operand")
            );
        });
    }

    /// A request's tokens are one-dimensional I32 IDs; another rank or dtype is refused with
    /// `ValueError` and why.
    #[test]
    fn takes_one_dimensional_i32_tokens() {
        crate::tensor::tests::run_on_device(
            c"
buffer = engine.HbmBuffer(device, 16)
engine.decoder.Request([[0]], 0, engine.HbmTensor(buffer, [2], 'int32'))
for shape, dtype in (([1, 2], 'int32'), ([2], 'int64')):
    try:
        engine.decoder.Request([[0]], 0, engine.HbmTensor(buffer, shape, dtype))
    except ValueError as error:
        assert str(error) == 'tokens are one-dimensional I32 IDs', (shape, dtype, error)
    else:
        raise AssertionError(f'{shape} {dtype} tokens must be refused')
",
        );
    }
}
