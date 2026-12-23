//! The batches and cache of a decoder's calls, as a framework builds them.
//!
//! - A `Batch` pairs a flat `Input` and `Position` across all appended tokens of a step with one
//!   `Sequence` per sequence, whose `History` names its cached token count and per-group `Slot`s.
//! - A decoder describes its cache as a `CacheSpec`; `Cache(spec, device, blocks)` allocates
//!   `blocks` blocks of every layer on `device`, which the framework assigns to sequences.
//! - A decoder whose projections take LoRA adapters describes them as an `AdapterSpec`;
//!   `Adapter(spec, device, checkpoint)` loads a PEFT checkpoint onto `device` as one.
//! - A decoder's `forward(cache, batch)` takes the cache sequences append to and the flat batch,
//!   and returns the rows they keep as its `Output` names them.

use super::model::Checkpoint;
use super::tensor::{Device, HbmBuffer, Tensor};
use super::{Context, Error, Shared};
use furiosa_opt_engine::{AsyncModule, decoder};
use furiosa_opt_models::tensor::memory::Dtype;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{
    gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pyclass_enum, gen_stub_pymethods,
};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::ops::Range;
use std::sync::{Arc, PoisonError, RwLock};

/// Adds the batch and cache classes to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Batch>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<History>()?;
    module.add_class::<Slot>()?;
    module.add_class::<Input>()?;
    module.add_class::<Override>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Output>()?;
    module.add_class::<CacheSpec>()?;
    module.add_class::<Pool>()?;
    module.add_class::<Group>()?;
    module.add_class::<Kind>()?;
    module.add_class::<Cache>()?;
    module.add_class::<AdapterSpec>()?;
    module.add_class::<Adapter>()?;
    Ok(())
}

fn prepare_batch(context: &Shared, cache: &Cache, batch: &Batch) -> Result<decoder::Batch, Error> {
    if !Arc::ptr_eq(&cache.context, context) {
        return Err(PyValueError::new_err("the cache lies on another device").into());
    }
    batch.on(context)
}

pub(super) fn forward(
    py: Python<'_>,
    model: &RwLock<decoder::Decoder<furiosa_opt_engine::Hbm>>,
    context: &Shared,
    cache: &Cache,
    batch: &Batch,
) -> Result<Tensor, Error> {
    let batch = prepare_batch(context, cache, batch)?;
    let rows = py.detach(|| {
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(model.forward(device, &cache.inner, &batch))
    })?;
    Ok(Tensor::from_engine(rows, context))
}

pub(super) fn forward_causal(
    py: Python<'_>,
    model: &RwLock<decoder::CausalLM<furiosa_opt_engine::Hbm>>,
    context: &Shared,
    cache: &Cache,
    batch: &Batch,
) -> Result<Tensor, Error> {
    let batch = prepare_batch(context, cache, batch)?;
    let output = py.detach(|| {
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(model.forward(device, (), &cache.inner, &batch))
    })?;
    let rows = match output {
        decoder::causal::Output::Tokens(rows)
        | decoder::causal::Output::Logits(rows)
        | decoder::causal::Output::Scored { tokens: rows, .. } => rows,
    };
    Ok(Tensor::from_engine(rows, context))
}

pub(super) fn forward_classifier(
    py: Python<'_>,
    model: &RwLock<decoder::Classifier<furiosa_opt_engine::Hbm>>,
    context: &Shared,
    cache: &Cache,
    batch: &Batch,
) -> Result<Tensor, Error> {
    let batch = prepare_batch(context, cache, batch)?;
    let rows = py.detach(|| {
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(model.forward(device, (), &cache.inner, &batch))
    })?;
    Ok(Tensor::from_engine(rows, context))
}

fn check_ids(ids: &Tensor) -> PyResult<()> {
    let (_, shape, dtype, _) = ids.as_hbm()?;
    if shape.len() != 1 || dtype != Dtype::I32 {
        return Err(PyValueError::new_err("tokens are one-dimensional I32 IDs"));
    }
    Ok(())
}

enum SlotKind {
    Paged(Vec<u32>),
    Mirrored {
        owner: Vec<u32>,
        replicas: Vec<(usize, Vec<u32>)>,
    },
    Recurrent {
        id: u32,
        restore: Option<u32>,
        save: Option<u32>,
    },
    Cross {
        blocks: Vec<u32>,
        write: Option<Py<Tensor>>,
    },
}

/// Per-sequence cache addressing for one cache group.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Slot(SlotKind);

#[gen_stub_pymethods]
#[pymethods]
impl Slot {
    /// Paged cache block IDs in logical position order.
    #[staticmethod]
    fn paged(blocks: Vec<u32>) -> Self {
        Self(SlotKind::Paged(blocks))
    }

    /// Partitioned owner block IDs paired with per-chip replica block IDs.
    #[staticmethod]
    fn mirrored(owner: Vec<u32>, replicas: Vec<(usize, Vec<u32>)>) -> Self {
        Self(SlotKind::Mirrored { owner, replicas })
    }

    /// Recurrent state slot `id`, with optional `restore` and `save` snapshot IDs.
    #[staticmethod]
    #[pyo3(signature = (id, *, restore=None, save=None))]
    fn recurrent(id: u32, restore: Option<u32>, save: Option<u32>) -> Self {
        Self(SlotKind::Recurrent { id, restore, save })
    }

    /// Cross-attention block IDs with optional encoder rows to `write` once.
    #[staticmethod]
    #[pyo3(signature = (blocks, *, write=None))]
    fn cross(
        blocks: Vec<u32>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm] | None", imports = ("engine",)))]
        write: Option<Py<Tensor>>,
    ) -> PyResult<Self> {
        if let Some(tensor) = &write {
            tensor.get().as_hbm()?;
        }
        Ok(Self(SlotKind::Cross { blocks, write }))
    }
}

impl Slot {
    fn on(&self, context: &Shared) -> Result<decoder::cache::Slot, Error> {
        match &self.0 {
            SlotKind::Paged(blocks) => Ok(decoder::cache::Slot::Paged(blocks.clone())),
            SlotKind::Mirrored { owner, replicas } => Ok(decoder::cache::Slot::Mirrored {
                owner: owner.clone(),
                replicas: replicas.clone(),
            }),
            SlotKind::Recurrent { id, restore, save } => Ok(decoder::cache::Slot::Recurrent {
                id: *id,
                restore: *restore,
                save: *save,
            }),
            SlotKind::Cross { blocks, write } => Ok(decoder::cache::Slot::Cross {
                blocks: blocks.clone(),
                write: write
                    .as_ref()
                    .map(|tensor| tensor.get().on(context))
                    .transpose()?,
            }),
        }
    }
}

/// Cached sequence history: previously written token count and per-group cache slots.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct History {
    /// Positions already in the cache.
    #[pyo3(get)]
    tokens: usize,
    /// One cache slot per group of the cache spec.
    #[pyo3(get)]
    groups: Vec<Py<Slot>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl History {
    /// Build cached sequence history from `tokens` written positions and per-group `groups`.
    #[new]
    fn new(tokens: usize, groups: Vec<Py<Slot>>) -> Self {
        Self { tokens, groups }
    }
}

impl History {
    fn on(&self, context: &Shared) -> Result<decoder::History, Error> {
        Ok(decoder::History {
            tokens: self.tokens,
            groups: self
                .groups
                .iter()
                .map(|slot| slot.get().on(context))
                .collect::<Result<_, _>>()?,
        })
    }
}

/// Precomputed BF16 embedding rows `[count, hidden]` or I32 token IDs `[count]` overriding
/// appended batch rows starting at `offset`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Override {
    /// Starting token offset within the flat batch.
    #[pyo3(get)]
    offset: usize,
    rows: Py<Tensor>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Override {
    /// Override tensor on the model's device.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
    fn rows(&self, py: Python<'_>) -> Py<Tensor> {
        self.rows.clone_ref(py)
    }

    /// Build an override replacing batch rows starting at `offset` with `rows`.
    #[new]
    fn new(
        offset: usize,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        rows: Py<Tensor>,
    ) -> PyResult<Self> {
        rows.get().as_hbm()?;
        Ok(Self { offset, rows })
    }
}

impl Override {
    fn on(&self, context: &Shared) -> Result<decoder::Override, Error> {
        Ok(decoder::Override {
            offset: self.offset,
            rows: self.rows.get().on(context)?,
        })
    }
}

enum InputKind {
    Ids(Py<Tensor>),
    Mixed {
        ids: Py<Tensor>,
        overrides: Vec<Py<Override>>,
    },
    Embeds(Py<Tensor>),
}

/// Flat batch input across all appended tokens of a step.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Input(InputKind);

#[gen_stub_pymethods]
#[pymethods]
impl Input {
    /// One-dimensional I32 token IDs across all appended tokens. The engine never reads an ID, so
    /// the framework keeps every ID within the model's vocabulary.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs.
    #[staticmethod]
    fn ids(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        ids: Py<Tensor>,
    ) -> PyResult<Self> {
        check_ids(ids.get())?;
        Ok(Self(InputKind::Ids(ids)))
    }

    /// One-dimensional I32 token IDs with device-side embedding or token-ID `overrides`.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs.
    #[staticmethod]
    fn mixed(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        ids: Py<Tensor>,
        overrides: Vec<Py<Override>>,
    ) -> PyResult<Self> {
        check_ids(ids.get())?;
        Ok(Self(InputKind::Mixed { ids, overrides }))
    }

    /// Two-dimensional BF16 embeddings `[tokens, hidden]` on the device.
    #[staticmethod]
    fn embeds(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        embeds: Py<Tensor>,
    ) -> PyResult<Self> {
        embeds.get().as_hbm()?;
        Ok(Self(InputKind::Embeds(embeds)))
    }
}

impl Input {
    fn on(&self, context: &Shared) -> Result<decoder::Input, Error> {
        match &self.0 {
            InputKind::Ids(ids) => Ok(decoder::Input::Ids(ids.get().on(context)?)),
            InputKind::Mixed { ids, overrides } => Ok(decoder::Input::Mixed {
                ids: ids.get().on(context)?,
                overrides: overrides
                    .iter()
                    .map(|item| item.get().on(context))
                    .collect::<Result<_, _>>()?,
            }),
            InputKind::Embeds(embeds) => Ok(decoder::Input::Embeds(embeds.get().on(context)?)),
        }
    }
}

enum PositionKind {
    Sequential,
    Explicit(Py<Tensor>),
}

/// Flat position specification across a batch's appended tokens.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Position(PositionKind);

#[gen_stub_pymethods]
#[pymethods]
impl Position {
    /// Assign positions `history.tokens .. history.tokens + len` per sequence.
    #[staticmethod]
    fn sequential() -> Self {
        Self(PositionKind::Sequential)
    }

    /// Explicit I32 positions `[tokens]` or `[sections, tokens]`.
    #[staticmethod]
    fn explicit(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        positions: Py<Tensor>,
    ) -> PyResult<Self> {
        positions.get().as_hbm()?;
        Ok(Self(PositionKind::Explicit(positions)))
    }
}

impl Position {
    fn on(&self, context: &Shared) -> Result<decoder::Position, Error> {
        match &self.0 {
            PositionKind::Sequential => Ok(decoder::Position::Sequential),
            PositionKind::Explicit(positions) => {
                Ok(decoder::Position::Explicit(positions.get().on(context)?))
            }
        }
    }
}

enum MaskKind {
    Causal,
    Full,
    Spans(Vec<Range<usize>>),
    Custom(Py<Tensor>),
}

/// In-step attention visibility mask for one sequence's appended rows.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Mask(MaskKind);

#[gen_stub_pymethods]
#[pymethods]
impl Mask {
    /// Standard causal visibility among appended rows.
    #[staticmethod]
    fn causal() -> Self {
        Self(MaskKind::Causal)
    }

    /// Bidirectional visibility across all appended rows.
    #[staticmethod]
    fn full() -> Self {
        Self(MaskKind::Full)
    }

    /// Causal visibility with bidirectional attention inside each `range` span.
    ///
    /// Raises:
    ///     ValueError: A span has a step other than 1, a negative bound, or ends before it starts.
    #[staticmethod]
    fn spans(
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[range]",
            imports = ("collections.abc",)
        ))]
        spans: Vec<Bound<'_, PyRange>>,
    ) -> PyResult<Self> {
        let bound = |value: isize| usize::try_from(value).ok();
        let ranges = spans
            .iter()
            .map(
                |span| match (span.step()?, bound(span.start()?), bound(span.stop()?)) {
                    (1, Some(start), Some(stop)) if start <= stop => Ok(start..stop),
                    _ => Err(PyValueError::new_err(
                        "mask spans are ranges of consecutive rows",
                    )),
                },
            )
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(MaskKind::Spans(ranges)))
    }

    /// Arbitrary `[len, len]` boolean or uint8 visibility matrix.
    #[staticmethod]
    fn custom(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Hbm]", imports = ("engine",)))]
        mask: Py<Tensor>,
    ) -> PyResult<Self> {
        mask.get().as_hbm()?;
        Ok(Self(MaskKind::Custom(mask)))
    }
}

impl Mask {
    fn on(&self, context: &Shared) -> Result<decoder::Mask, Error> {
        match &self.0 {
            MaskKind::Causal => Ok(decoder::Mask::Causal),
            MaskKind::Full => Ok(decoder::Mask::Full),
            MaskKind::Spans(spans) => Ok(decoder::Mask::Spans(spans.clone())),
            MaskKind::Custom(mask) => Ok(decoder::Mask::Custom(mask.get().on(context)?)),
        }
    }
}

/// One sequence's slice of a flat `Batch`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Sequence {
    /// Number of appended tokens for this sequence.
    #[pyo3(get)]
    len: usize,
    /// Cached history and per-group cache slots for this sequence.
    #[pyo3(get)]
    history: Py<History>,
    /// The appended rows the call returns.
    #[pyo3(get)]
    keep: Kept,
    /// In-step attention visibility mask for this sequence's appended rows.
    #[pyo3(get)]
    mask: Py<Mask>,
    /// Optional LoRA adapter this sequence runs with.
    #[pyo3(get)]
    adapter: Option<Py<Adapter>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Sequence {
    /// Build one sequence slice of `len` tokens after `history`, keeping `keep` rows.
    ///
    /// Raises:
    ///     ValueError: `keep` is a range with a step other than 1 or a negative bound.
    #[new]
    #[pyo3(
        signature = (len, history, keep=Kept(decoder::Keep::Last), *, mask=None, adapter=None),
        text_signature = "(len, history, keep=..., *, mask=None, adapter=None)"
    )]
    fn new(
        py: Python<'_>,
        len: usize,
        history: Py<History>,
        keep: Kept,
        mask: Option<Py<Mask>>,
        adapter: Option<Py<Adapter>>,
    ) -> PyResult<Self> {
        let mask = match mask {
            Some(mask) => mask,
            None => Py::new(py, Mask::causal())?,
        };
        Ok(Self {
            len,
            history,
            keep,
            mask,
            adapter,
        })
    }
}

impl Sequence {
    fn on(&self, context: &Shared) -> Result<decoder::Sequence, Error> {
        Ok(decoder::Sequence {
            len: self.len,
            history: self.history.get().on(context)?,
            mask: self.mask.get().on(context)?,
            keep: self.keep.0,
            adapter: self
                .adapter
                .as_ref()
                .map(|adapter| adapter.get().on(context).cloned())
                .transpose()?,
        })
    }
}

/// Flat call batch pairing shared input and positions with per-sequence metadata.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Batch {
    /// Flat input across all appended tokens in this step.
    #[pyo3(get)]
    input: Py<Input>,
    /// Position specification across all appended tokens in this step.
    #[pyo3(get)]
    position: Py<Position>,
    /// Per-sequence slices whose lengths sum to the batch token count.
    #[pyo3(get)]
    sequences: Vec<Py<Sequence>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Batch {
    /// Build a flat batch from `input`, per-sequence `sequences`, and optional `position`.
    #[new]
    #[pyo3(signature = (input, sequences, *, position=None))]
    fn new(
        py: Python<'_>,
        input: Py<Input>,
        sequences: Vec<Py<Sequence>>,
        position: Option<Py<Position>>,
    ) -> PyResult<Self> {
        let position = match position {
            Some(position) => position,
            None => Py::new(py, Position::sequential())?,
        };
        Ok(Self {
            input,
            position,
            sequences,
        })
    }
}

impl Batch {
    fn on(&self, context: &Shared) -> Result<decoder::Batch, Error> {
        Ok(decoder::Batch {
            input: self.input.get().on(context)?,
            position: self.position.get().on(context)?,
            sequences: self
                .sequences
                .iter()
                .map(|sequence| sequence.get().on(context))
                .collect::<Result<_, _>>()?,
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
}

impl From<decoder::Output> for Output {
    fn from(output: decoder::Output) -> Self {
        match output {
            decoder::Output::Tokens => Self::Tokens,
            decoder::Output::Hidden => Self::Hidden,
            decoder::Output::Scores => Self::Scores,
        }
    }
}

/// A `Keep`, or the `range` of the rows a request keeps.
#[derive(Clone, Copy)]
struct Kept(decoder::Keep);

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

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
/// `Cache(spec, device, blocks)` allocates its storage on `device`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct CacheSpec {
    inner: decoder::Spec,
}

impl CacheSpec {
    /// The cache the calls of `model` read.
    pub(super) fn of<M>(model: &decoder::Decoder<M>) -> Self {
        Self {
            inner: model.limits().cache,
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
    #[gen_stub(override_return_type(type_repr = "range"))]
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyRange>> {
        let layers = &self.0.layers;
        PyRange::new(py, layers.start.try_into()?, layers.end.try_into()?)
    }

    /// What the group's blocks hold.
    #[getter]
    fn kind(&self) -> Kind {
        match self.0.kind {
            decoder::Kind::Paged => Kind::Paged {},
            decoder::Kind::Recurrent => Kind::Recurrent {},
            decoder::Kind::Cross { length } => Kind::Cross { length },
        }
    }

    /// Positions a row attends back to in a sliding window; `None` attends the whole history.
    #[getter]
    fn window(&self) -> Option<usize> {
        match self.0.window {
            decoder::cache::Window::Full => None,
            decoder::cache::Window::Sliding(window) | decoder::cache::Window::Chunked(window) => {
                Some(window)
            }
            decoder::cache::Window::Groups { size, count } => Some(size * count),
        }
    }
}

/// What the blocks of a group hold.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    Paged {},
    /// A recurrent state a block: the current one, then one for each draft position.
    Recurrent {},
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

/// The storage of a `CacheSpec`: `blocks` blocks of every layer it lists, on a `Device`. The
/// framework assigns the blocks to sequences.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Cache {
    inner: decoder::Cache,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Cache {
    /// Allocate `blocks` blocks of every layer `spec` lists on `device`.
    ///
    /// Raises:
    ///     ValueError: `blocks` is zero or more than a layer's I32 byte offsets reach.
    ///     RuntimeError: The allocation fails.
    #[new]
    fn new(
        py: Python<'_>,
        spec: &CacheSpec,
        device: &Device,
        blocks: usize,
    ) -> Result<Self, Error> {
        let context = &device.shared;
        let device = &Context::lock(context, py).device;
        Ok(Self {
            inner: decoder::Cache::new(device, &spec.inner, blocks)?,
            context: context.clone(),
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
            })
        };
        self.inner.layers().iter().map(layer).collect()
    }

    /// The spec the cache was allocated for.
    #[getter]
    fn spec(&self) -> CacheSpec {
        CacheSpec {
            inner: self.inner.spec().clone(),
        }
    }
}

/// The LoRA adapters a decoder's calls run their sequences with: `RANK`, the rank every update
/// holds, and `SLOTS`, the distinct adapters one call runs with at most.
/// `Adapter(spec, device, checkpoint)` loads one onto `device`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct AdapterSpec {
    load: decoder::Loader,
}

impl AdapterSpec {
    /// The adapters of `model`; none when its calls run none.
    pub(super) fn of<M>(model: &decoder::Decoder<M>) -> Option<Self> {
        model.adapters().map(|load| Self { load })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl AdapterSpec {
    /// The rank an adapter's updates hold at most: a checkpoint of a lower rank is zero-padded.
    #[classattr]
    const RANK: usize = furiosa_opt_models::modules::lora::RANK;

    /// The distinct adapters one call runs with at most.
    #[classattr]
    const SLOTS: usize = decoder::SLOTS;
}

/// A PEFT LoRA checkpoint loaded onto a `Device` as a decoder's adapter tree: each adapted
/// module's `lora_A` and `lora_B`, the scale folded in. Nothing changes it, so a call reads it in
/// place; a framework binds it directly on `Sequence.adapter`.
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
    /// config, onto `device` as an adapter of the decoder `spec` describes.
    ///
    /// Raises:
    ///     ValueError: A factor is missing, malformed or of another shape, or the checkpoint
    ///         holds a tensor no adapted module reads.
    ///     NotImplementedError: The configuration asks for an update a term does not hold, such as
    ///         DoRA, a bias or a rank past `AdapterSpec.RANK`.
    ///     RuntimeError: The device fails.
    #[new]
    fn new(
        py: Python<'_>,
        spec: &AdapterSpec,
        device: &Device,
        checkpoint: &Checkpoint,
    ) -> Result<Self, Error> {
        let inner = py.detach(|| {
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            (spec.load)(&checkpoint.0, &mut context.device)
        })?;
        Ok(Self {
            inner,
            context: device.shared.clone(),
        })
    }
}

impl Adapter {
    /// This adapter as a call on the device of `context` reads it; refuses one on another device.
    fn on(&self, context: &Shared) -> Result<&decoder::Adapter, Error> {
        if !Arc::ptr_eq(&self.context, context) {
            return Err(PyValueError::new_err("an adapter lies on another device").into());
        }
        Ok(&self.inner)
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

    /// Batch token IDs are one-dimensional I32 tensors in HBM; another rank or dtype is refused
    /// with `ValueError` and why, and a host tensor is refused with `TypeError`.
    #[test]
    fn takes_one_dimensional_i32_tokens() {
        crate::tensor::tests::run_on_device(
            c"
buffer = engine.HbmBuffer(device, 16)
slot = engine.decoder.Slot.paged([0])
history = engine.decoder.History(0, [slot])
seq = engine.decoder.Sequence(2, history)
engine.decoder.Batch(engine.decoder.Input.ids(engine.Tensor.from_buffer(buffer, [2], 'int32')), [seq])
host = engine.Tensor([1, 2])
for call in (
    lambda: engine.decoder.Input.ids(host),
    lambda: engine.decoder.Input.embeds(host),
    lambda: engine.decoder.Override(0, host),
    lambda: engine.decoder.Position.explicit(host),
    lambda: engine.decoder.Mask.custom(host),
    lambda: engine.decoder.Slot.cross([0], write=host),
):
    try:
        call()
    except TypeError:
        pass
    else:
        raise AssertionError('Host Tensor operand must be refused with TypeError')
for shape, dtype in (([1, 2], 'int32'), ([2], 'int64')):
    try:
        engine.decoder.Input.ids(engine.Tensor.from_buffer(buffer, shape, dtype))
    except ValueError as error:
        assert str(error) == 'tokens are one-dimensional I32 IDs', (shape, dtype, error)
    else:
        raise AssertionError(f'{shape} {dtype} tokens must be refused')
",
        );
    }
}
