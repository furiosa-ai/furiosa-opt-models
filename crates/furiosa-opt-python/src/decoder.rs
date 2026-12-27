//! The batches and caches of a decoder's calls, as a framework builds them.
//!
//! - A `Batch` pairs a flat `Input` and `Position` across all appended tokens of a step with one
//!   `Sequence` per sequence, which names its `past` cached tokens and a `Table` for each cache.
//! - A root's `spec` is a `Spec`: its architecture, precision and `Limits`, which list a
//!   `CacheSpec` for each cache its calls take. `Cache(spec, device, count)` allocates `count`
//!   entries of every layer on `device`, which the framework assigns to sequences.
//! - A root's `forward(device, caches, batch)` takes the caches sequences append to and the flat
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
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::num::NonZeroUsize;
use std::sync::{PoisonError, RwLock};

/// Adds the batch, cache and spec classes to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Batch>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<Table>()?;
    module.add_class::<Input>()?;
    module.add_class::<EmbeddingOverride>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Spec>()?;
    module.add_class::<ClassifierSpec>()?;
    module.add_class::<Tiling>()?;
    module.add_class::<Limits>()?;
    module.add_class::<AdapterLimits>()?;
    module.add_class::<CacheSpec>()?;
    module.add_class::<Window>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

/// A model root on a device whose calls run batches on caches.
pub(super) trait Run: Send + Sync {
    async fn run(
        &self,
        device: &mut NpuDevice,
        caches: &[&decoder::Cache],
        batch: &decoder::Batch,
    ) -> Result<EngineTensor, models::Error>;
}

macro_rules! impl_run {
    ($($root:ident),+) => {$(
        impl Run for models::$root {
            async fn run(
                &self,
                device: &mut NpuDevice,
                caches: &[&decoder::Cache],
                batch: &decoder::Batch,
            ) -> Result<EngineTensor, models::Error> {
                self.forward(device, caches, batch).await
            }
        }
    )+};
}

impl_run!(Decoder, CausalLM, Classifier);

/// Runs `batch` on `caches` with `model`, which lies on `device`.
pub(super) fn forward_with<M: Run>(
    py: Python<'_>,
    model: &RwLock<M>,
    device: &Device,
    caches: &[PyRef<'_, Cache>],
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
    let caches: Vec<&decoder::Cache> = caches.iter().map(|cache| &cache.0).collect();
    let rows = device.run(py, |Context { device, runtime }| {
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        runtime.block_on(model.run(device, &caches, &batch))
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

/// The entries of one `Cache` that a sequence reads and writes.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) enum Table {
    /// The blocks that hold the sequence's positions, in position order.
    Paged { blocks: Vec<u32> },
    /// The state the appended tokens start from, a zero state for `None`, and the states they
    /// write: one after the last token, or one after each token.
    Recurrent { read: Option<u32>, write: Vec<u32> },
}

#[gen_stub_pymethods]
#[pymethods]
impl Table {
    /// The `blocks` of a paged cache that hold the sequence's positions, in position order.
    #[staticmethod]
    fn paged(blocks: Vec<u32>) -> Self {
        Self::Paged { blocks }
    }

    /// The states of a recurrent cache that the appended tokens `write`, one after the last token
    /// or one after each token, starting from the state `read`, or from a zero state.
    #[staticmethod]
    #[pyo3(signature = (write, *, read=None))]
    fn recurrent(write: Vec<u32>, read: Option<u32>) -> Self {
        Self::Recurrent { read, write }
    }

    fn __repr__(&self) -> String {
        match self {
            Self::Paged { blocks } => format!("Table.paged({blocks:?})"),
            Self::Recurrent { read, write } => {
                format!("Table.recurrent({write:?}, read={})", optional(*read))
            }
        }
    }
}

impl From<&Table> for decoder::cache::Table {
    fn from(table: &Table) -> Self {
        match table {
            Table::Paged { blocks } => Self::Paged(blocks.clone()),
            Table::Recurrent { read, write } => Self::Recurrent {
                read: *read,
                write: write.clone(),
            },
        }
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
    /// Assign positions `past .. past + len` per sequence.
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
    /// Positions the sequence already holds in the caches.
    #[pyo3(get)]
    past: usize,
    /// The entries the sequence reads and writes of each cache of the call, in order.
    #[pyo3(get)]
    cache: Vec<Py<Table>>,
    /// In-step attention visibility mask for this sequence's appended rows.
    #[pyo3(get)]
    mask: Py<Mask>,
    /// The appended rows the call returns.
    #[pyo3(get)]
    keep: Kept,
    /// Optional LoRA adapter this sequence runs with.
    #[pyo3(get)]
    adapter: Option<Py<Adapter>>,
}

impl PartialEq for Sequence {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self.past == other.past
            && (self.cache.iter().map(Py::get)).eq(other.cache.iter().map(Py::get))
            && self.mask.get() == other.mask.get()
            && self.keep == other.keep
            && match (&self.adapter, &other.adapter) {
                (Some(one), Some(other)) => one.is(other),
                (one, other) => one.is_none() && other.is_none(),
            }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Sequence {
    /// Build one sequence slice of `len` tokens after `past` cached ones, which reads and writes
    /// the entries `cache` names, a `Table` for each cache of the call. `mask` is causal unless
    /// given.
    ///
    /// Raises:
    ///     TypeError: `adapter` is not in `device.Dram`.
    ///     ValueError: `keep` is a range with a step other than 1 or a negative bound.
    #[new]
    #[pyo3(
        signature = (len, past, cache, *, mask=None, keep=Kept(decoder::Keep::Last), adapter=None),
        text_signature = "(len, past, cache, *, mask=None, keep=..., adapter=None)"
    )]
    fn new(
        py: Python<'_>,
        len: usize,
        past: usize,
        cache: Vec<Py<Table>>,
        mask: Option<Py<Mask>>,
        keep: Kept,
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
            past,
            cache,
            mask,
            keep,
            adapter,
        })
    }

    fn __repr__(&self) -> String {
        let tables: Vec<_> = (self.cache.iter())
            .map(|table| table.get().__repr__())
            .collect();
        format!(
            "Sequence(len={}, past={}, cache=[{}], mask={}, keep={}, adapter={})",
            self.len,
            self.past,
            tables.join(", "),
            self.mask.get().__repr__(),
            self.keep.describe(),
            optional(self.adapter.as_ref().map(|_| "<Adapter>"))
        )
    }
}

impl Sequence {
    /// This sequence as the engine reads it.
    fn read(&self) -> Result<decoder::Sequence, Error> {
        Ok(decoder::Sequence {
            len: NonZeroUsize::new(self.len)
                .ok_or_else(|| models::Error::InvalidInput("request has no tokens".into()))?,
            past: self.past,
            cache: (self.cache.iter())
                .map(|table| table.get().into())
                .collect(),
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

    /// The caches the calls take, in order.
    #[getter]
    fn cache(&self) -> Vec<CacheSpec> {
        self.0.cache.iter().cloned().map(CacheSpec::from).collect()
    }

    /// What LoRA adapters one call may run, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterLimits> {
        self.0.adapters.map(AdapterLimits)
    }

    fn __repr__(&self) -> String {
        let cache: Vec<_> = self.cache().iter().map(CacheSpec::__repr__).collect();
        format!(
            "Limits(window={}, rows={}, prompt_slots={}, cache=[{}], adapters={})",
            self.0.window,
            self.0.rows,
            optional(self.0.prompt_slots),
            cache.join(", "),
            optional(self.adapters().map(|adapters| adapters.__repr__()))
        )
    }
}

/// What LoRA adapters one call of a decoder may run.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) struct AdapterLimits(decoder::AdapterLimits);

#[gen_stub_pymethods]
#[pymethods]
impl AdapterLimits {
    /// Distinct adapters one call runs at most.
    #[getter]
    fn slots(&self) -> usize {
        self.0.slots
    }

    /// The largest rank of an adapter.
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank
    }

    fn __repr__(&self) -> String {
        format!(
            "AdapterLimits(slots={}, rank={})",
            self.0.slots, self.0.rank
        )
    }
}

/// The layers and the entry format of one `Cache`. `Cache(spec, device, count)` allocates its
/// storage on `device`.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(PartialEq)]
pub(super) enum CacheSpec {
    /// Keys and values: an entry is a block of `block_size` positions, `block_bytes` in one layer.
    Paged {
        layers: Vec<usize>,
        block_size: usize,
        block_bytes: usize,
        window: Window,
    },
    /// Recurrent states: an entry is one state, `state_bytes` in one layer.
    Recurrent {
        layers: Vec<usize>,
        state_bytes: usize,
    },
}

#[gen_stub_pymethods]
#[pymethods]
impl CacheSpec {
    /// The model layers the cache holds, in storage order.
    #[getter]
    fn layers(&self) -> Vec<usize> {
        decoder::cache::Spec::from(self).layers().to_vec()
    }

    /// Bytes one entry spans in one layer, on each chip.
    #[getter]
    fn entry_bytes(&self) -> usize {
        decoder::cache::Spec::from(self).entry_bytes()
    }

    /// Bytes one entry spans across all layers, on each chip.
    #[getter]
    fn total_entry_bytes(&self) -> usize {
        decoder::cache::Spec::from(self).total_entry_bytes()
    }

    /// Entries a `Cache` of this spec holds at most, whatever its memory: every layer addresses its
    /// entries by I32 byte offsets.
    #[getter]
    fn capacity(&self) -> usize {
        decoder::cache::Spec::from(self).capacity()
    }

    /// Keys and values of `layers` in blocks of `block_size` positions, `block_bytes` in one layer,
    /// of which each row attends to those in `window`, all of them unless given.
    #[staticmethod]
    #[pyo3(signature = (layers, block_size, block_bytes, window=None))]
    fn paged(
        layers: Vec<usize>,
        block_size: usize,
        block_bytes: usize,
        window: Option<Window>,
    ) -> Self {
        Self::Paged {
            layers,
            block_size,
            block_bytes,
            window: window.unwrap_or(Window::Full {}),
        }
    }

    /// Recurrent states of `layers`, `state_bytes` in one layer.
    #[staticmethod]
    fn recurrent(layers: Vec<usize>, state_bytes: usize) -> Self {
        Self::Recurrent {
            layers,
            state_bytes,
        }
    }

    /// Entries whose layers fit `bytes_per_chip` together, `capacity` at most.
    fn fit(&self, bytes_per_chip: usize) -> usize {
        decoder::cache::Spec::from(self).fit(bytes_per_chip)
    }

    fn __repr__(&self) -> String {
        match self {
            Self::Paged {
                layers,
                block_size,
                block_bytes,
                window,
            } => format!(
                "CacheSpec.paged({layers:?}, block_size={block_size}, block_bytes={block_bytes}, \
                 window={})",
                window.__repr__()
            ),
            Self::Recurrent {
                layers,
                state_bytes,
            } => format!("CacheSpec.recurrent({layers:?}, state_bytes={state_bytes})"),
        }
    }
}

impl From<decoder::cache::Spec> for CacheSpec {
    fn from(spec: decoder::cache::Spec) -> Self {
        match spec {
            decoder::cache::Spec::Paged {
                layers,
                block_size,
                block_bytes,
                window,
            } => Self::Paged {
                layers,
                block_size,
                block_bytes,
                window: match window {
                    decoder::cache::Window::Full => Window::Full {},
                    decoder::cache::Window::Sliding(width) => Window::Sliding { width },
                    decoder::cache::Window::Chunked(width) => Window::Chunked { width },
                },
            },
            decoder::cache::Spec::Recurrent {
                layers,
                state_bytes,
            } => Self::Recurrent {
                layers,
                state_bytes,
            },
            spec => unreachable!("no binding of {spec:?}"),
        }
    }
}

impl From<&CacheSpec> for decoder::cache::Spec {
    fn from(spec: &CacheSpec) -> Self {
        match spec {
            CacheSpec::Paged {
                layers,
                block_size,
                block_bytes,
                window,
            } => Self::Paged {
                layers: layers.clone(),
                block_size: *block_size,
                block_bytes: *block_bytes,
                window: match *window {
                    Window::Full {} => decoder::cache::Window::Full,
                    Window::Sliding { width } => decoder::cache::Window::Sliding(width),
                    Window::Chunked { width } => decoder::cache::Window::Chunked(width),
                },
            },
            CacheSpec::Recurrent {
                layers,
                state_bytes,
            } => Self::Recurrent {
                layers: layers.clone(),
                state_bytes: *state_bytes,
            },
        }
    }
}

/// The cached positions the layers of a paged cache attend to.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "engine.decoder")]
#[derive(Clone, PartialEq)]
pub(super) enum Window {
    /// All of them.
    Full {},
    /// The `width` most recent ones.
    Sliding { width: usize },
    /// Those of the row's own chunk, of `width` positions each.
    Chunked { width: usize },
}

#[gen_stub_pymethods]
#[pymethods]
impl Window {
    fn __repr__(&self) -> String {
        match self {
            Self::Full {} => "Window.Full()".to_owned(),
            Self::Sliding { width } => format!("Window.Sliding({width})"),
            Self::Chunked { width } => format!("Window.Chunked({width})"),
        }
    }
}

/// The storage of one `CacheSpec`: `count` entries of every layer it lists, on a `Device`. The
/// framework assigns the entries to sequences.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Cache(decoder::Cache);

#[gen_stub_pymethods]
#[pymethods]
impl Cache {
    /// Allocate `count` entries of every layer `spec` lists on `device`.
    ///
    /// Raises:
    ///     ValueError: `count` is zero or more than the spec's `capacity`.
    ///     RuntimeError: The allocation fails.
    #[new]
    fn new(py: Python<'_>, spec: &CacheSpec, device: &Device, count: usize) -> Result<Self, Error> {
        let context = device.lock(py);
        Ok(Self(decoder::Cache::new(
            &context.device,
            &spec.into(),
            count,
        )?))
    }

    /// A cache on the storage of `layers`, which it shares: a buffer for each layer of `spec`, in
    /// its order, all of one length that is a whole number of entries. The buffers of a paged cache
    /// follow one another in memory, as slices of one `DramBuffer` do.
    ///
    /// Raises:
    ///     ValueError: `layers` do not hold the layers of `spec`.
    #[staticmethod]
    fn from_layers(
        spec: &CacheSpec,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[engine.DramBuffer]", imports = ("collections.abc", "engine")))]
        layers: Vec<PyRef<'_, DramBuffer>>,
    ) -> Result<Self, Error> {
        let layers = (layers.iter())
            .map(|layer| layer.0.alias(..))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self(decoder::Cache::from_layers(&spec.into(), layers)?))
    }

    /// The spec the cache was built for.
    #[getter]
    fn spec(&self) -> CacheSpec {
        self.0.spec().clone().into()
    }

    /// Entries per layer.
    #[getter]
    fn count(&self) -> usize {
        self.0.count()
    }

    /// HBM bytes all layers hold together on each chip.
    #[getter]
    fn bytes(&self) -> usize {
        self.0.bytes()
    }

    /// Each layer's storage, in spec order, for host snapshots of assigned entries; a copy to the
    /// host waits for the calls submitted before it that write these bytes.
    #[getter]
    fn layers(&self) -> Result<Vec<DramBuffer>, Error> {
        (self.0.layers().iter())
            .map(|layer| Ok(DramBuffer(layer.alias(..)?)))
            .collect()
    }

    /// The storage of model layer `layer_id`, or `None` when the spec does not list it.
    fn layer(&self, layer_id: usize) -> Result<Option<DramBuffer>, Error> {
        let layer = self.0.layer(layer_id).map(|layer| layer.alias(..));
        Ok(layer.transpose()?.map(DramBuffer))
    }

    /// Entries per layer.
    fn __len__(&self) -> usize {
        self.0.count()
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
sequence = decoder.Sequence(2, 0, [decoder.Table.paged([0])])
decoder.Batch(decoder.Input.ids(tensor([2], 'int32')), [sequence])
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
    sequence = decoder.Sequence(2, 3, [decoder.Table.paged(blocks)], **options)
    return decoder.Batch(decoder.Input.ids(ids), [sequence])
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
    'past=3, cache=[Table.paged([0, 1])], mask=Mask.causal(), keep=Keep.LAST, '
    'adapter=None)], position=Position.sequential())'
), batch()
",
        );
    }

    /// Tables, cache specs and windows compare by content, match as the variants they are and
    /// print as the calls that build them.
    #[test]
    fn matches_cache_variants() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "decoder").unwrap();
            register(&module).unwrap();
            let code = c"
tables = [Table.paged([1]), Table.recurrent([1]), Table.recurrent([1, 2], read=0)]
specs = [
    CacheSpec.paged([0, 1], 16, 64),
    CacheSpec.paged([0, 1], 16, 64, Window.Sliding(8)),
    CacheSpec.recurrent([2], 32),
]
windows = [Window.Full(), Window.Sliding(8), Window.Sliding(4), Window.Chunked(8)]
for values in (tables, specs, windows):
    for index, value in enumerate(values):
        assert [value == other for other in values] == [index == at for at in range(len(values))]
        assert eval(repr(value)) == value, value
assert repr(tables[2]) == 'Table.recurrent([1, 2], read=0)'
match tables[2]:
    case Table.Recurrent(read, write):
        assert (read, write) == (0, [1, 2])
    case _:
        raise AssertionError(tables[2])
match specs[1]:
    case CacheSpec.Paged(layers, block_size, block_bytes, Window.Sliding(width)):
        assert (layers, block_size, block_bytes, width) == ([0, 1], 16, 64, 8)
    case _:
        raise AssertionError(specs[1])
assert specs[0] == CacheSpec.Paged([0, 1], 16, 64, Window.Full())
assert specs[2] == CacheSpec.Recurrent([2], 32) and specs[2].layers == [2]
assert (specs[0].entry_bytes, specs[0].total_entry_bytes, specs[0].fit(300)) == (64, 128, 2)
assert specs[0].capacity == 2**25
";
            py.run(code, Some(&module.dict()), None).unwrap();
        });
    }

    /// A cache on the caller's buffers shares their bytes, finds a layer by its model index and is
    /// as long as its entries; buffers that are not its layers are refused.
    #[test]
    fn holds_the_callers_layers() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
spec = decoder.CacheSpec.paged([3, 5], 16, 64)
pool = engine.DramBuffer(device, 384)
cache = decoder.Cache.from_layers(spec, [pool.slice(0, 192), pool.slice(192, 192)])
assert (cache.spec, len(cache), cache.count, cache.bytes) == (spec, 3, 3, 384)
assert [layer.addr for layer in cache.layers] == [pool.addr, pool.addr + 192]
assert cache.layer(5).addr == pool.addr + 192 and cache.layer(0) is None
assert len(decoder.Cache(spec, device, 2)) == 2
for call in (
    lambda: decoder.Cache(spec, device, 0),
    lambda: decoder.Cache.from_layers(spec, [pool]),
):
    try:
        call()
    except ValueError:
        pass
    else:
        raise AssertionError('must be refused')
",
        );
    }
}
