//! The batches and caches of a decoder's calls, as a framework builds them.
//!
//! - A `Batch` pairs a flat `Input` and `Position` across all appended tokens of a step with one
//!   `Sequence` per sequence, which names its `past` cached tokens and a `Table` for each cache.
//! - A root's `spec` is a `Spec`: its architecture, precision and the limits of a call, with a
//!   `cache.Spec` for each cache its calls take. The submodule `cache` holds those caches.
//! - A root's `forward(device, caches, batch)` takes the caches sequences append to and the flat
//!   batch, and returns the rows they keep.

use super::Error;
use super::model::Adapter;
use super::tensor::{Context, Device, Element, Tensor};
use cache::Table;
use furiosa_opt_models::{self as models, Dtype, Tensor as EngineTensor, decoder};
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::num::NonZeroUsize;
use std::sync::{PoisonError, RwLock};

pub(crate) mod cache;

pub(super) use cache::Cache;

pyo3_stub_gen::reexport_module_members!("engine.decoder" from "engine.decoder.cache"; "Cache");

/// Adds the batch and spec classes, and `Cache`, to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Batch>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<Input>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Spec>()?;
    module.add_class::<ClassifierSpec>()?;
    module.add_class::<AdapterLimits>()?;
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

fn describe(tensor: &EngineTensor) -> String {
    format!("<{} {:?}>", tensor.dtype(), tensor.shape())
}

fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "None".to_owned(), |value| value.to_string())
}

/// Flat batch input across all appended tokens of a step.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Input(decoder::Input);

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

    /// One-dimensional I32 token IDs, of which some rows take embeddings instead: each of `overrides`
    /// is an offset within the flat batch and the BF16 rows `[count, hidden]` that the `count` rows
    /// from it take.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs, or an override's rows are not
    ///         two-dimensional BF16 ones.
    #[staticmethod]
    fn mixed(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.device.Dram]", imports = ("engine",)))]
        ids: &Tensor,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, engine.Tensor[engine.device.Dram]]]", imports = ("collections.abc", "engine")))]
        overrides: Vec<(usize, PyRef<'_, Tensor>)>,
    ) -> PyResult<Self> {
        let overrides = (overrides.iter())
            .map(|(offset, rows)| Ok((*offset, embedding_rows(rows)?)))
            .collect::<PyResult<_>>()?;
        Ok(Self(decoder::Input::Mixed {
            ids: token_ids(ids)?,
            overrides,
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
                    .map(|(offset, rows)| format!("({offset}, {})", describe(rows)))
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
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Position(decoder::Position);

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
#[pyclass(frozen, module = "engine.decoder")]
pub(super) struct Mask(decoder::Mask);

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
#[pyclass(frozen, module = "engine.decoder")]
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
    fn cache(&self) -> Vec<cache::Spec> {
        self.0.cache.iter().cloned().map(Into::into).collect()
    }

    /// What LoRA adapters one call may run, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterLimits> {
        self.0.adapters.map(AdapterLimits)
    }

    fn __repr__(&self) -> PyResult<String> {
        let cache: Vec<_> = self.cache().iter().map(cache::Spec::__repr__).collect();
        Ok(format!(
            "Spec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
             window={}, rows={}, prompt_slots={}, cache=[{}], adapters={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.kv_cache().name()?,
            self.0.chips,
            self.0.window,
            self.0.rows,
            optional(self.0.prompt_slots),
            cache.join(", "),
            optional(self.adapters().map(|adapters| adapters.__repr__())),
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
    fn cache(&self) -> Vec<cache::Spec> {
        self.0.cache.iter().cloned().map(Into::into).collect()
    }

    /// What LoRA adapters one call may run, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterLimits> {
        self.0.adapters.map(AdapterLimits)
    }

    /// Labels each kept row is scored on.
    #[getter]
    fn num_labels(&self) -> usize {
        self.0.num_labels
    }

    fn __repr__(&self) -> PyResult<String> {
        let cache: Vec<_> = self.cache().iter().map(cache::Spec::__repr__).collect();
        Ok(format!(
            "ClassifierSpec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
             window={}, rows={}, prompt_slots={}, cache=[{}], adapters={}, num_labels={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.kv_cache().name()?,
            self.0.chips,
            self.0.window,
            self.0.rows,
            optional(self.0.prompt_slots),
            cache.join(", "),
            optional(self.adapters().map(|adapters| adapters.__repr__())),
            self.0.num_labels
        ))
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
tensor = lambda shape, dtype: engine.Tensor.empty(shape, dtype, device=device)
ids = tensor([2], 'int32')
sequence = decoder.Sequence(2, 0, [decoder.cache.Table.paged([0])])
decoder.Batch(decoder.Input.ids(tensor([2], 'int32')), [sequence])
mixed = decoder.Input.mixed(ids, [(1, tensor([1, 4], 'bfloat16'))])
assert repr(mixed) == 'Input.mixed(<I32 [2]>, [(1, <BF16 [1, 4]>)])', mixed
host = engine.Tensor([1, 2])
for call in (
    lambda: decoder.Input.ids(host),
    lambda: decoder.Input.embeddings(host),
    lambda: decoder.Input.mixed(ids, [(0, host)]),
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
    (lambda rows: decoder.Input.mixed(ids, [(0, rows)]), [2], 'int32', embeddings),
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

    /// Batches print as the calls that build them. One equals only itself, as do the parts that hold
    /// device tensors: equal addresses on two devices name different values.
    #[test]
    fn prints_batches_and_compares_them_by_identity() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
ids = engine.Tensor.empty([2], 'int32', device=device)
sequence = decoder.Sequence(2, 3, [decoder.cache.Table.paged([0, 1])])
batch = decoder.Batch(decoder.Input.ids(ids), [sequence])
for one, other in (
    (batch, decoder.Batch(batch.input, [sequence])),
    (decoder.Input.ids(ids), decoder.Input.ids(ids)),
    (decoder.Position.explicit(ids), decoder.Position.explicit(ids)),
    (decoder.Mask.custom(ids), decoder.Mask.custom(ids)),
):
    assert one == one and one != other, one
assert repr(batch) == (
    'Batch(input=Input.ids(<I32 [2]>), sequences=[Sequence(len=2, '
    'past=3, cache=[Table.paged([0, 1])], mask=Mask.causal(), keep=Keep.LAST, '
    'adapter=None)], position=Position.sequential())'
), batch
",
        );
    }
}
