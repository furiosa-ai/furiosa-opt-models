//! What a decoder root serves: its architecture, precision and the limits of a call.

use super::{Sequence, cache, optional, partition};
use crate::Error;
use crate::tensor::Element;
use furiosa_opt_models::decoder;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Capabilities and compiled limits of a `Decoder`, a `CausalLM` or a `Classifier`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder")]
#[derive(PartialEq)]
pub(crate) struct Spec(pub(crate) decoder::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
    /// Partition the sequences in this step into flat row ranges within this model's row and
    /// prompt-slot limits, using its cache geometry.
    /// A call separates sequences whose physical cache blocks have a read/write or write/write
    /// conflict, including partial blocks. Shared committed prefixes remain in one call.
    /// The ranges preserve framework order; this method separates physical accesses but does not
    /// reorder requests to infer dependencies. In these step-level inputs, `past` counts positions
    /// committed to the cache before the current step.
    ///
    /// Raises:
    ///     ValueError: A row limit or cache table is invalid.
    #[gen_stub(override_return_type(type_repr = "list[range]"))]
    fn partition<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[Sequence]", imports = ("collections.abc",)))]
        sequences: Vec<PyRef<'py, Sequence>>,
    ) -> Result<Vec<Bound<'py, PyRange>>, Error> {
        partition::partition(py, &self.0, sequences)
    }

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

    /// Labels a `Classifier` scores each kept row on, or `None` for another root.
    #[getter]
    fn num_labels(&self) -> Option<usize> {
        self.0.num_labels
    }

    fn __repr__(&self) -> PyResult<String> {
        let cache: Vec<_> = self.cache().iter().map(cache::Spec::__repr__).collect();
        Ok(format!(
            "Spec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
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
            optional(self.0.num_labels),
        ))
    }
}

/// What LoRA adapters one call of a decoder may run.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder")]
#[derive(PartialEq)]
pub(crate) struct AdapterLimits(decoder::AdapterLimits);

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
