//! The batches and cache of a decoder's calls, as a framework builds them.
//!
//! - A `Batch` pairs a flat `Input` and `Position` across all appended tokens of a step with one
//!   `Sequence` per sequence, whose `History` names its cached token count and per-group `Slot`s.
//! - A root's `spec` is a `Spec`: its architecture, precision and `Limits`, whose `CacheSpec`
//!   describes the cache its calls read. `Cache(spec, device, blocks)` allocates `blocks` blocks of
//!   every layer on `device`, which the framework assigns to sequences.
//! - A root's `forward(device, cache, batch)` takes the cache sequences append to and the flat
//!   batch, and returns the rows they keep.

use super::Error;
use super::model::Adapter;
use super::tensor::{Context, Device, DramBuffer, Element, Tensor};
use furiosa_opt_models::{self as models, Dtype, Tensor as EngineTensor, decoder};
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{
    gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pyclass_enum, gen_stub_pymethods,
};
use pyo3_stub_gen::{PyStubType, TypeInfo, module_variable};
use std::num::NonZeroUsize;
use std::sync::{PoisonError, RwLock};

module_variable!("engine.decoder", "RANK", usize, decoder::RANK);
module_variable!("engine.decoder", "SLOTS", usize, decoder::SLOTS);

/// Adds the batch and cache classes, and the limits of an adapter, to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("RANK", decoder::RANK)?;
    module.add("SLOTS", decoder::SLOTS)?;
    module.add_class::<Batch>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<History>()?;
    module.add_class::<Slot>()?;
    module.add_class::<Input>()?;
    module.add_class::<EmbeddingOverride>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Spec>()?;
    module.add_class::<ClassifierSpec>()?;
    module.add_class::<Tiling>()?;
    module.add_class::<Limits>()?;
    module.add_class::<CacheSpec>()?;
    module.add_class::<Pool>()?;
    module.add_class::<Group>()?;
    module.add_class::<Kind>()?;
    module.add_class::<Window>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

/// A model root on a device whose calls run batches on a cache.
pub(super) trait Run: Send + Sync {
    async fn run(
        &self,
        device: &mut NpuDevice,
        cache: &decoder::Cache,
        batch: &decoder::Batch,
    ) -> Result<EngineTensor, models::Error>;
}

macro_rules! impl_run {
    ($($root:ident),+) => {$(
        impl Run for models::$root {
            async fn run(
                &self,
                device: &mut NpuDevice,
                cache: &decoder::Cache,
                batch: &decoder::Batch,
            ) -> Result<EngineTensor, models::Error> {
                self.forward(device, cache, batch).await
            }
        }
    )+};
}

impl_run!(Decoder, CausalLM, Classifier);

/// Runs `batch` on `cache` with `model`, which lies on `device`.
pub(super) fn forward_with<M: Run>(
    py: Python<'_>,
    model: &RwLock<M>,
    device: &Device,
    cache: &Cache,
    batch: &Batch,
) -> Result<Tensor, Error> {
    let sequences = batch
        .sequences
        .iter()
        .map(|sequence| sequence.get().read())
        .collect::<Result<Vec<_>, _>>()?;
    let batch = decoder::Batch::new(
        batch.input.get().0.clone(),
        batch.position.get().0.clone(),
        sequences,
    )?;
    let rows = device.run(py, |Context { device, runtime }| {
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        runtime.block_on(model.run(device, &cache.0, &batch))
    })?;
    Ok(Tensor::from_device(rows))
}

/// The one-dimensional I32 token IDs `tensor` holds on a device.
fn token_ids(tensor: &Tensor) -> PyResult<EngineTensor> {
    let ids = tensor.as_device()?;
    match (ids.dtype(), ids.shape()) {
        (Dtype::I32, [_]) => Ok(ids.clone()),
        _ => Err(PyValueError::new_err("tokens are one-dimensional I32 IDs")),
    }
}

/// The two-dimensional BF16 embedding rows `tensor` holds on a device.
fn embedding_rows(tensor: &Tensor) -> PyResult<EngineTensor> {
    let rows = tensor.as_device()?;
    match (rows.dtype(), rows.shape()) {
        (Dtype::Bf16, [_, _]) => Ok(rows.clone()),
        _ => Err(PyValueError::new_err(
            "embeddings are two-dimensional BF16 rows",
        )),
    }
}

/// Whether two device tensors read the same bytes as the same values.
fn same(one: &EngineTensor, other: &EngineTensor) -> bool {
    one.buffer().addr() == other.buffer().addr()
        && one.shape() == other.shape()
        && one.dtype() == other.dtype()
}

fn describe(tensor: &EngineTensor) -> String {
    format!("<{} {:?}>", tensor.dtype(), tensor.shape())
}

fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "None".to_owned(), |value| value.to_string())
}

/// Per-sequence cache addressing for one cache group.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
pub(super) struct Slot(decoder::cache::Slot);

impl PartialEq for Slot {
    fn eq(&self, other: &Self) -> bool {
        use decoder::cache::Slot::{Cross, Mirrored, Paged, Recurrent};
        match (&self.0, &other.0) {
            (Paged(blocks), Paged(others)) => blocks == others,
            (
                Mirrored { owner, replicas },
                Mirrored {
                    owner: other,
                    replicas: others,
                },
            ) => owner == other && replicas == others,
            (
                Recurrent { id, restore, save },
                Recurrent {
                    id: other,
                    restore: from,
                    save: into,
                },
            ) => (id, restore, save) == (other, from, into),
            (
                Cross { blocks, write },
                Cross {
                    blocks: others,
                    write: rows,
                },
            ) => {
                blocks == others
                    && match (write, rows) {
                        (Some(write), Some(rows)) => same(write, rows),
                        (write, rows) => write.is_none() && rows.is_none(),
                    }
            }
            _ => false,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Slot {
    /// Paged cache block IDs in logical position order.
    #[staticmethod]
    fn paged(blocks: Vec<u32>) -> Self {
        Self(decoder::cache::Slot::Paged(blocks))
    }

    /// Partitioned owner block IDs paired with per-chip replica block IDs.
    #[staticmethod]
    fn mirrored(owner: Vec<u32>, replicas: Vec<(usize, Vec<u32>)>) -> Self {
        Self(decoder::cache::Slot::Mirrored { owner, replicas })
    }

    /// Recurrent state slot `id`, with optional `restore` and `save` snapshot IDs.
    #[staticmethod]
    #[pyo3(signature = (id, *, restore=None, save=None))]
    fn recurrent(id: u32, restore: Option<u32>, save: Option<u32>) -> Self {
        Self(decoder::cache::Slot::Recurrent { id, restore, save })
    }

    /// Cross-attention block IDs with optional encoder rows to `write` once.
    #[staticmethod]
    #[pyo3(signature = (blocks, *, write=None))]
    fn cross(
        blocks: Vec<u32>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram] | None", imports = ("engine",)))]
        write: Option<&Tensor>,
    ) -> PyResult<Self> {
        let write = write.map(|rows| rows.as_device().cloned()).transpose()?;
        Ok(Self(decoder::cache::Slot::Cross { blocks, write }))
    }

    fn __repr__(&self) -> String {
        use decoder::cache::Slot::{Cross, Mirrored, Paged, Recurrent};
        match &self.0 {
            Paged(blocks) => format!("Slot.paged({blocks:?})"),
            Mirrored { owner, replicas } => format!("Slot.mirrored({owner:?}, {replicas:?})"),
            Recurrent { id, restore, save } => format!(
                "Slot.recurrent({id}, restore={}, save={})",
                optional(*restore),
                optional(*save)
            ),
            Cross { blocks, write } => format!(
                "Slot.cross({blocks:?}, write={})",
                optional(write.as_ref().map(describe))
            ),
            slot => format!("{slot:?}"),
        }
    }
}

/// Cached sequence history: previously written token count and per-group cache slots.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
pub(super) struct History {
    /// Positions already in the cache.
    #[pyo3(get)]
    tokens: usize,
    /// One cache slot per group of the cache spec.
    #[pyo3(get)]
    groups: Vec<Py<Slot>>,
}

impl PartialEq for History {
    fn eq(&self, other: &Self) -> bool {
        self.tokens == other.tokens
            && (self.groups.iter().map(Py::get)).eq(other.groups.iter().map(Py::get))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl History {
    /// Build cached sequence history from `tokens` written positions and per-group `groups`.
    #[new]
    fn new(tokens: usize, groups: Vec<Py<Slot>>) -> Self {
        Self { tokens, groups }
    }

    fn __repr__(&self) -> String {
        let groups: Vec<_> = (self.groups.iter())
            .map(|slot| slot.get().__repr__())
            .collect();
        format!(
            "History(tokens={}, groups=[{}])",
            self.tokens,
            groups.join(", ")
        )
    }
}

/// Embeddings, BF16 `[count, hidden]`, that `count` appended rows from `offset` take instead of
/// those of their token IDs.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct EmbeddingOverride(decoder::EmbeddingOverride);

#[gen_stub_pymethods]
#[pymethods]
impl EmbeddingOverride {
    /// Starting token offset within the flat batch.
    #[getter]
    fn offset(&self) -> usize {
        self.0.offset
    }

    /// The embedding rows.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
    fn embeddings(&self) -> Tensor {
        Tensor::from_device(self.0.embeddings.clone())
    }

    /// Build an override replacing the embeddings of the rows starting at `offset`.
    ///
    /// Raises:
    ///     ValueError: `embeddings` are not two-dimensional BF16 rows.
    #[new]
    fn new(
        offset: usize,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        embeddings: &Tensor,
    ) -> PyResult<Self> {
        let embeddings = embedding_rows(embeddings)?;
        Ok(Self(decoder::EmbeddingOverride { offset, embeddings }))
    }
}

/// Flat batch input across all appended tokens of a step.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
pub(super) struct Input(decoder::Input);

impl PartialEq for Input {
    fn eq(&self, other: &Self) -> bool {
        use decoder::Input::{Embeddings, Ids, Mixed};
        match (&self.0, &other.0) {
            (Ids(one), Ids(other)) | (Embeddings(one), Embeddings(other)) => same(one, other),
            (
                Mixed { ids, overrides },
                Mixed {
                    ids: other,
                    overrides: others,
                },
            ) => {
                same(ids, other)
                    && overrides.len() == others.len()
                    && overrides.iter().zip(others).all(|(one, other)| {
                        one.offset == other.offset && same(&one.embeddings, &other.embeddings)
                    })
            }
            _ => false,
        }
    }
}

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
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        ids: &Tensor,
    ) -> PyResult<Self> {
        token_ids(ids).map(decoder::Input::Ids).map(Self)
    }

    /// One-dimensional I32 token IDs with the embedding rows of `overrides` in place of some.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs.
    #[staticmethod]
    fn mixed(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        ids: &Tensor,
        overrides: Vec<Py<EmbeddingOverride>>,
    ) -> PyResult<Self> {
        Ok(Self(decoder::Input::Mixed {
            ids: token_ids(ids)?,
            overrides: overrides.iter().map(|item| item.get().0.clone()).collect(),
        }))
    }

    /// Two-dimensional BF16 embeddings `[tokens, hidden]` on the device.
    ///
    /// Raises:
    ///     ValueError: `embeddings` are not two-dimensional BF16 rows.
    #[staticmethod]
    fn embeddings(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        embeddings: &Tensor,
    ) -> PyResult<Self> {
        embedding_rows(embeddings)
            .map(decoder::Input::Embeddings)
            .map(Self)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Input::Ids(ids) => format!("Input.ids({})", describe(ids)),
            decoder::Input::Mixed { ids, overrides } => {
                let overrides: Vec<_> = overrides
                    .iter()
                    .map(|item| {
                        let rows = describe(&item.embeddings);
                        format!("EmbeddingOverride({}, {rows})", item.offset)
                    })
                    .collect();
                format!("Input.mixed({}, [{}])", describe(ids), overrides.join(", "))
            }
            decoder::Input::Embeddings(rows) => format!("Input.embeddings({})", describe(rows)),
            input => format!("{input:?}"),
        }
    }
}

/// Flat position specification across a batch's appended tokens.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
pub(super) struct Position(decoder::Position);

impl PartialEq for Position {
    fn eq(&self, other: &Self) -> bool {
        use decoder::Position::{Explicit, Sequential};
        match (&self.0, &other.0) {
            (Sequential, Sequential) => true,
            (Explicit(one), Explicit(other)) => same(one, other),
            _ => false,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Position {
    /// Assign positions `history.tokens .. history.tokens + len` per sequence.
    #[staticmethod]
    fn sequential() -> Self {
        Self(decoder::Position::Sequential)
    }

    /// Explicit I32 positions `[tokens]` or `[sections, tokens]`.
    #[staticmethod]
    fn explicit(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        positions: &Tensor,
    ) -> PyResult<Self> {
        let positions = positions.as_device()?.clone();
        Ok(Self(decoder::Position::Explicit(positions)))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Position::Sequential => "Position.sequential()".to_owned(),
            decoder::Position::Explicit(rows) => format!("Position.explicit({})", describe(rows)),
            position => format!("{position:?}"),
        }
    }
}

/// In-step attention visibility mask for one sequence's appended rows.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
pub(super) struct Mask(decoder::Mask);

impl PartialEq for Mask {
    fn eq(&self, other: &Self) -> bool {
        use decoder::Mask::{Causal, Custom, Full, Spans};
        match (&self.0, &other.0) {
            (Causal, Causal) | (Full, Full) => true,
            (Spans(spans), Spans(others)) => spans == others,
            (Custom(one), Custom(other)) => same(one, other),
            _ => false,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Mask {
    /// Standard causal visibility among appended rows.
    #[staticmethod]
    fn causal() -> Self {
        Self(decoder::Mask::Causal)
    }

    /// Bidirectional visibility across all appended rows.
    #[staticmethod]
    fn full() -> Self {
        Self(decoder::Mask::Full)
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
        Ok(Self(decoder::Mask::Spans(ranges)))
    }

    /// Arbitrary `[len, len]` boolean or uint8 visibility matrix.
    #[staticmethod]
    fn custom(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        mask: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(decoder::Mask::Custom(mask.as_device()?.clone())))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Mask::Causal => "Mask.causal()".to_owned(),
            decoder::Mask::Full => "Mask.full()".to_owned(),
            decoder::Mask::Spans(spans) => {
                let spans: Vec<_> = spans
                    .iter()
                    .map(|span| format!("range({}, {})", span.start, span.end))
                    .collect();
                format!("Mask.spans([{}])", spans.join(", "))
            }
            decoder::Mask::Custom(mask) => format!("Mask.custom({})", describe(mask)),
            mask => format!("{mask:?}"),
        }
    }
}

/// One sequence's slice of a flat `Batch`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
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

impl PartialEq for Sequence {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self.history.get() == other.history.get()
            && self.keep == other.keep
            && self.mask.get() == other.mask.get()
            && match (&self.adapter, &other.adapter) {
                (Some(one), Some(other)) => one.is(other),
                (one, other) => one.is_none() && other.is_none(),
            }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Sequence {
    /// Build one sequence slice of `len` tokens after `history`, keeping `keep` rows.
    ///
    /// Raises:
    ///     TypeError: `adapter` is not in `device.Dram`.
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
        #[gen_stub(override_type(type_repr = "engine.Adapter[engine.device.Dram] | None", imports = ("engine",)))]
        adapter: Option<Py<Adapter>>,
    ) -> PyResult<Self> {
        if let Some(adapter) = &adapter {
            adapter.get().as_device()?;
        }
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

    fn __repr__(&self) -> String {
        format!(
            "Sequence(len={}, history={}, keep={}, mask={}, adapter={})",
            self.len,
            self.history.get().__repr__(),
            self.keep.describe(),
            self.mask.get().__repr__(),
            optional(self.adapter.as_ref().map(|_| "<Adapter>"))
        )
    }
}

impl Sequence {
    /// This sequence as the engine reads it.
    fn read(&self) -> Result<decoder::Sequence, Error> {
        let History { tokens, groups } = self.history.get();
        Ok(decoder::Sequence {
            len: NonZeroUsize::new(self.len)
                .ok_or_else(|| models::Error::InvalidInput("request has no tokens".into()))?,
            history: decoder::History {
                tokens: *tokens,
                groups: groups.iter().map(|slot| slot.get().0.clone()).collect(),
            },
            mask: self.mask.get().0.clone(),
            keep: self.keep.0.clone(),
            adapter: (self.adapter.as_ref())
                .map(|adapter| adapter.get().as_device().cloned())
                .transpose()?,
        })
    }
}

/// Flat call batch pairing shared input and positions with per-sequence metadata.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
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

impl PartialEq for Batch {
    fn eq(&self, other: &Self) -> bool {
        self.input.get() == other.input.get()
            && self.position.get() == other.position.get()
            && (self.sequences.iter().map(Py::get)).eq(other.sequences.iter().map(Py::get))
    }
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

    fn __repr__(&self) -> String {
        let sequences: Vec<_> = (self.sequences.iter())
            .map(|sequence| sequence.get().__repr__())
            .collect();
        format!(
            "Batch(input={}, sequences=[{}], position={})",
            self.input.get().__repr__(),
            sequences.join(", "),
            self.position.get().__repr__()
        )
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

/// A `Keep`, or the `range` of the rows a request keeps.
#[derive(Clone, PartialEq)]
struct Kept(decoder::Keep);

impl Kept {
    fn describe(&self) -> String {
        match &self.0 {
            decoder::Keep::None => "Keep.NONE".to_owned(),
            decoder::Keep::Last => "Keep.LAST".to_owned(),
            decoder::Keep::All => "Keep.ALL".to_owned(),
            decoder::Keep::Range(rows) => format!("range({}, {})", rows.start, rows.end),
        }
    }
}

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
            (1, Some(start), Some(stop)) => Ok(Self(decoder::Keep::Range(start..stop))),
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
            decoder::Keep::Range(rows) => {
                PyRange::new(py, rows.start.try_into()?, rows.end.try_into()?).map(Bound::into_any)
            }
        }
    }
}

impl PyStubType for Kept {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Keep | range")
    }
}

/// How a call tiles the attention of its rows.
#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "engine.decoder"
)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Tiling {
    /// By all rows of the call together, so a row's sums depend on the rows beside it.
    Adaptive,
    /// Each row by its own history alone, so its bits do not change with the rows beside it.
    Fixed,
}

/// Capabilities and compiled limits of a `Decoder` or a `CausalLM`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) struct Spec(pub(super) decoder::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
    /// The upstream architecture name the model implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.0.precision)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        Element(self.0.kv_cache)
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// How a call tiles the attention of its rows.
    #[getter]
    fn tiling(&self) -> Tiling {
        match self.0.tiling {
            decoder::Tiling::Adaptive => Tiling::Adaptive,
            decoder::Tiling::Fixed => Tiling::Fixed,
        }
    }

    /// What one call may hold.
    #[getter]
    fn limits(&self) -> Limits {
        Limits(self.0.limits.clone())
    }

    fn __repr__(&self) -> PyResult<String> {
        let tiling = match self.0.tiling {
            decoder::Tiling::Adaptive => "Tiling.ADAPTIVE",
            decoder::Tiling::Fixed => "Tiling.FIXED",
        };
        Ok(format!(
            "Spec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
             tiling={tiling}, limits={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.kv_cache().name()?,
            self.0.chips,
            self.limits().__repr__()
        ))
    }
}

/// Capabilities and compiled limits of a `Classifier`, and its labels.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) struct ClassifierSpec(pub(super) decoder::ClassifierSpec);

#[gen_stub_pymethods]
#[pymethods]
impl ClassifierSpec {
    /// The upstream architecture name the model implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.0.precision)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        Element(self.0.kv_cache)
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// How a call tiles the attention of its rows.
    #[getter]
    fn tiling(&self) -> Tiling {
        match self.0.tiling {
            decoder::Tiling::Adaptive => Tiling::Adaptive,
            decoder::Tiling::Fixed => Tiling::Fixed,
        }
    }

    /// What one call may hold.
    #[getter]
    fn limits(&self) -> Limits {
        Limits(self.0.limits.clone())
    }

    /// Labels each kept row is scored on.
    #[getter]
    fn num_labels(&self) -> usize {
        self.0.num_labels
    }

    fn __repr__(&self) -> PyResult<String> {
        let tiling = match self.0.tiling {
            decoder::Tiling::Adaptive => "Tiling.ADAPTIVE",
            decoder::Tiling::Fixed => "Tiling.FIXED",
        };
        Ok(format!(
            "ClassifierSpec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
             tiling={tiling}, limits={}, num_labels={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.kv_cache().name()?,
            self.0.chips,
            self.limits().__repr__(),
            self.0.num_labels
        ))
    }
}

/// What one call of a decoder may hold.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) struct Limits(decoder::Limits);

#[gen_stub_pymethods]
#[pymethods]
impl Limits {
    /// Positions a request reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.0.window
    }

    /// Rows of one call at most, across its requests.
    #[getter]
    fn rows(&self) -> usize {
        self.0.rows
    }

    /// Multi-row requests per call, or `None` when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.0.prompt_slots
    }

    /// The cache the calls read.
    #[getter]
    fn cache(&self) -> CacheSpec {
        CacheSpec(self.0.cache.clone())
    }

    /// Distinct LoRA adapters one call runs with at most; zero for a model that runs none.
    #[getter]
    fn adapters(&self) -> usize {
        self.0.adapters
    }

    fn __repr__(&self) -> String {
        format!(
            "Limits(window={}, rows={}, prompt_slots={}, cache={}, adapters={})",
            self.0.window,
            self.0.rows,
            optional(self.0.prompt_slots),
            self.cache().__repr__(),
            self.0.adapters
        )
    }
}

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
/// `Cache(spec, device, blocks)` allocates its storage on `device`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) struct CacheSpec(decoder::cache::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl CacheSpec {
    /// Block formats, which groups name by index.
    #[getter]
    fn pools(&self) -> Vec<Pool> {
        self.0.pools.iter().copied().map(Pool).collect()
    }

    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    #[getter]
    fn groups(&self) -> Vec<Group> {
        self.0.groups.iter().cloned().map(Group).collect()
    }

    /// Blocks a `Cache` of this spec holds at most, whatever its memory: every layer addresses its
    /// blocks by I32 byte offsets.
    #[getter]
    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    /// Bytes one block spans on each chip, across all layers of all groups.
    #[getter]
    fn block_bytes(&self) -> usize {
        self.0.block_bytes()
    }

    /// Blocks whose layers fit `bytes_per_chip` together, `capacity` at most.
    fn blocks(&self, bytes_per_chip: usize) -> usize {
        self.0.blocks(bytes_per_chip)
    }

    fn __repr__(&self) -> String {
        let pools: Vec<_> = self.pools().iter().map(Pool::__repr__).collect();
        let groups: Vec<_> = self.groups().iter().map(Group::__repr__).collect();
        format!(
            "CacheSpec(pools=[{}], groups=[{}])",
            pools.join(", "),
            groups.join(", ")
        )
    }
}

/// A block format.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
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

    fn __repr__(&self) -> String {
        format!("Pool(block={}, bytes={})", self.0.block, self.0.bytes)
    }
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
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

    /// Attention history window enforced on the group.
    #[getter]
    fn window(&self) -> Window {
        match self.0.window {
            decoder::cache::Window::Full => Window::Full {},
            decoder::cache::Window::Sliding(width) => Window::Sliding { width },
            decoder::cache::Window::Chunked(width) => Window::Chunked { width },
            decoder::cache::Window::Groups { size, count } => Window::Groups { size, count },
        }
    }

    fn __repr__(&self) -> String {
        let (pool, layers) = (self.0.pool, &self.0.layers);
        format!(
            "Group(pool={pool}, layers=range({}, {}), kind={}, window={})",
            layers.start,
            layers.end,
            self.kind().__repr__(),
            self.window().__repr__()
        )
    }
}

/// What the blocks of a group hold.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    Paged {},
    /// A recurrent state a block: the current one, then one for each draft position.
    Recurrent {},
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

#[gen_stub_pymethods]
#[pymethods]
impl Kind {
    fn __repr__(&self) -> String {
        match self {
            Self::Paged {} => "Kind.Paged()".to_owned(),
            Self::Recurrent {} => "Kind.Recurrent()".to_owned(),
            Self::Cross { length } => format!("Kind.Cross({length})"),
        }
    }
}

/// Attention history window enforced on a cache group.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) enum Window {
    /// Attends to the entire cached history.
    Full {},
    /// Sliding window covering the `width` most recent positions.
    Sliding { width: usize },
    /// Fixed-size chunks of `width` positions.
    Chunked { width: usize },
    /// Grouped window of `count` groups, each spanning `size` positions.
    Groups { size: usize, count: usize },
}

#[gen_stub_pymethods]
#[pymethods]
impl Window {
    fn __repr__(&self) -> String {
        match self {
            Self::Full {} => "Window.Full()".to_owned(),
            Self::Sliding { width } => format!("Window.Sliding({width})"),
            Self::Chunked { width } => format!("Window.Chunked({width})"),
            Self::Groups { size, count } => format!("Window.Groups({size}, {count})"),
        }
    }
}

/// The storage of a `CacheSpec`: `blocks` blocks of every layer it lists, on a `Device`. The
/// framework assigns the blocks to sequences.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Cache(decoder::Cache);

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
        let context = device.lock(py);
        Ok(Self(decoder::Cache::new(&context.device, &spec.0, blocks)?))
    }

    /// Blocks per layer.
    #[getter]
    fn blocks(&self) -> usize {
        self.0.blocks()
    }

    /// HBM bytes all layers hold together on each chip.
    #[getter]
    fn bytes(&self) -> usize {
        self.0.bytes()
    }

    /// Each layer's storage, group by group, for host snapshots of assigned blocks; a copy to the
    /// host waits for the calls submitted before it that write these bytes.
    #[getter]
    fn layers(&self) -> Result<Vec<DramBuffer>, Error> {
        (self.0.layers().iter())
            .map(|layer| Ok(DramBuffer(layer.alias(..)?)))
            .collect()
    }

    /// The spec the cache was allocated for.
    #[getter]
    fn spec(&self) -> CacheSpec {
        CacheSpec(self.0.spec().clone())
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
            assert_eq!(keep(c"range(1, 3)").unwrap(), decoder::Keep::Range(1..3));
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

    /// Batch token IDs are one-dimensional I32 tensors on a device and embeddings two-dimensional
    /// BF16 ones; another rank or dtype is refused with `ValueError` and why, and a host tensor
    /// with `TypeError`.
    #[test]
    fn takes_device_tensors_of_each_operand() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
buffer = engine.DramBuffer(device, 16)
tensor = lambda shape, dtype: engine.Tensor.from_buffer(buffer, shape, dtype)
history = decoder.History(0, [decoder.Slot.paged([0])])
decoder.Batch(decoder.Input.ids(tensor([2], 'int32')), [decoder.Sequence(2, history)])
rows = tensor([2, 4], 'bfloat16')
override = decoder.EmbeddingOverride(1, rows)
assert (override.offset, override.embeddings.shape) == (1, [2, 4])
host = engine.Tensor([1, 2])
for call in (
    lambda: decoder.Input.ids(host),
    lambda: decoder.Input.embeddings(host),
    lambda: decoder.EmbeddingOverride(0, host),
    lambda: decoder.Position.explicit(host),
    lambda: decoder.Mask.custom(host),
    lambda: decoder.Slot.cross([0], write=host),
):
    try:
        call()
    except TypeError:
        pass
    else:
        raise AssertionError('a host tensor operand must be refused with TypeError')
tokens = 'tokens are one-dimensional I32 IDs'
embeddings = 'embeddings are two-dimensional BF16 rows'
for take, shape, dtype, reason in (
    (decoder.Input.ids, [1, 2], 'int32', tokens),
    (decoder.Input.ids, [2], 'int64', tokens),
    (decoder.Input.embeddings, [2], 'bfloat16', embeddings),
    (decoder.Input.embeddings, [1, 2], 'float16', embeddings),
    (lambda rows: decoder.EmbeddingOverride(0, rows), [2], 'int32', embeddings),
):
    try:
        take(tensor(shape, dtype))
    except ValueError as error:
        assert str(error) == reason, (shape, dtype, error)
    else:
        raise AssertionError(f'{shape} {dtype} must be refused')
",
        );
    }

    /// Batches and their parts compare by content, a tensor by the bytes it views, and print as the
    /// calls that build them.
    #[test]
    fn compares_and_prints_batches_by_content() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
buffer = engine.DramBuffer(device, 32)
def batch(blocks=(0, 1), offset=0, **options):
    ids = engine.Tensor.from_buffer(buffer.slice(offset, 8), [2], 'int32')
    history = decoder.History(3, [decoder.Slot.paged(list(blocks))])
    return decoder.Batch(decoder.Input.ids(ids), [decoder.Sequence(2, history, **options)])
assert batch() == batch()
for other in (
    batch(blocks=(0, 2)),
    batch(offset=8),
    batch(keep=decoder.Keep.ALL),
    batch(mask=decoder.Mask.full()),
):
    assert batch() != other, other
assert repr(batch()) == (
    'Batch(input=Input.ids(<I32 [2]>), sequences=[Sequence(len=2, '
    'history=History(tokens=3, groups=[Slot.paged([0, 1])]), keep=Keep.LAST, '
    'mask=Mask.causal(), adapter=None)], position=Position.sequential())'
), batch()
Slot = decoder.Slot
rows = engine.Tensor.from_buffer(buffer, [1, 4], 'bfloat16')
slots = [
    Slot.paged([1]),
    Slot.mirrored([1], [(1, [2])]),
    Slot.recurrent(1, save=2),
    Slot.cross([1]),
    Slot.cross([1], write=rows),
]
for index, slot in enumerate(slots):
    assert [slot == other for other in slots] == [index == at for at in range(len(slots))]
assert repr(slots[2]) == 'Slot.recurrent(1, restore=None, save=2)'
Window, Kind = decoder.Window, decoder.Kind
assert Window.Sliding(8) == Window.Sliding(8) != Window.Sliding(4)
assert Window.Full() != Window.Sliding(8) and Kind.Paged() == Kind.Paged() != Kind.Cross(1)
assert repr(Window.Sliding(8)) == 'Window.Sliding(8)'
",
        );
    }
}
