//! The caches a decoder's calls attend to, as a framework allocates and assigns them.
//!
//! - A `Spec` is the layers and the entry format of one cache; a root's `spec.cache` lists one for
//!   each cache its calls take.
//! - `Cache(spec, device, count)` allocates `count` entries of every layer on `device`, which the
//!   framework assigns to sequences.
//! - A `Table` names the entries of one cache that a sequence reads and writes.

use super::optional;
use crate::Error;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::decoder::cache;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pymethods};

/// Adds the cache classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Window>()?;
    module.add_class::<Table>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

/// The entries of one `Cache` that a sequence reads and writes.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder.cache")]
#[derive(PartialEq)]
pub(crate) enum Table {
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

    pub(super) fn __repr__(&self) -> String {
        match self {
            Self::Paged { blocks } => format!("Table.paged({blocks:?})"),
            Self::Recurrent { read, write } => {
                format!("Table.recurrent({write:?}, read={})", optional(*read))
            }
        }
    }
}

impl From<&Table> for cache::Table {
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

/// The layers and the entry format of one `Cache`. `Cache(spec, device, count)` allocates its
/// storage on `device`.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder.cache")]
#[derive(PartialEq)]
pub(crate) enum Spec {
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
impl Spec {
    /// The model layers the cache holds, in storage order.
    #[getter]
    fn layers(&self) -> Vec<usize> {
        cache::Spec::from(self).layers().to_vec()
    }

    /// Bytes one entry spans in one layer, on each chip.
    #[getter]
    fn entry_bytes(&self) -> usize {
        cache::Spec::from(self).entry_bytes()
    }

    /// Bytes one entry spans across all layers, on each chip.
    #[getter]
    fn total_entry_bytes(&self) -> usize {
        cache::Spec::from(self).total_entry_bytes()
    }

    /// Entries a `Cache` of this spec holds at most, whatever its memory: every layer addresses its
    /// entries by I32 byte offsets.
    #[getter]
    fn capacity(&self) -> usize {
        cache::Spec::from(self).capacity()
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
        cache::Spec::from(self).fit(bytes_per_chip)
    }

    pub(super) fn __repr__(&self) -> String {
        match self {
            Self::Paged {
                layers,
                block_size,
                block_bytes,
                window,
            } => format!(
                "Spec.paged({layers:?}, block_size={block_size}, block_bytes={block_bytes}, \
                 window={})",
                window.__repr__()
            ),
            Self::Recurrent {
                layers,
                state_bytes,
            } => format!("Spec.recurrent({layers:?}, state_bytes={state_bytes})"),
        }
    }
}

impl From<cache::Spec> for Spec {
    fn from(spec: cache::Spec) -> Self {
        match spec {
            cache::Spec::Paged {
                layers,
                block_size,
                block_bytes,
                window,
            } => Self::Paged {
                layers,
                block_size,
                block_bytes,
                window: match window {
                    cache::Window::Full => Window::Full {},
                    cache::Window::Sliding(width) => Window::Sliding { width },
                    cache::Window::Chunked(width) => Window::Chunked { width },
                },
            },
            cache::Spec::Recurrent {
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

impl From<&Spec> for cache::Spec {
    fn from(spec: &Spec) -> Self {
        match spec {
            Spec::Paged {
                layers,
                block_size,
                block_bytes,
                window,
            } => Self::Paged {
                layers: layers.clone(),
                block_size: *block_size,
                block_bytes: *block_bytes,
                window: match *window {
                    Window::Full {} => cache::Window::Full,
                    Window::Sliding { width } => cache::Window::Sliding(width),
                    Window::Chunked { width } => cache::Window::Chunked(width),
                },
            },
            Spec::Recurrent {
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
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder.cache")]
#[derive(Clone, PartialEq)]
pub(crate) enum Window {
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

/// The storage of one `Spec`: `count` entries of every layer it lists, on a `Device`. The
/// framework assigns the entries to sequences.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct Cache(pub(super) cache::Cache);

#[gen_stub_pymethods]
#[pymethods]
impl Cache {
    /// Allocate `count` entries of every layer `spec` lists on `device`.
    ///
    /// Raises:
    ///     ValueError: `count` is zero or more than the spec's `capacity`.
    ///     RuntimeError: The allocation fails.
    #[new]
    fn new(py: Python<'_>, spec: &Spec, device: &Device, count: usize) -> Result<Self, Error> {
        let context = device.lock(py)?;
        Ok(Self(cache::Cache::new(
            &context.device,
            &spec.into(),
            count,
        )?))
    }

    /// A cache on the storage of `layers`, which it shares: a uint8 `[count, entry_bytes]` tensor
    /// for each layer of `spec`, in its order, all of one `count`. The tensors of a paged cache
    /// follow one another in memory, as slices of one tensor do.
    ///
    /// Raises:
    ///     TypeError: A layer is not in `device.Dram`.
    ///     ValueError: `layers` do not hold the layers of `spec`.
    #[staticmethod]
    fn from_layers(
        spec: &Spec,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]", imports = ("collections.abc", "furiosa_opt_models")))]
        layers: Vec<PyRef<'_, Tensor>>,
    ) -> Result<Self, Error> {
        let layers = (layers.iter())
            .map(|layer| layer.as_device().cloned())
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(cache::Cache::from_layers(&spec.into(), layers)?))
    }

    /// The spec the cache was built for.
    #[getter]
    fn spec(&self) -> Spec {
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

    /// Each layer's entries as uint8 `[count, entry_bytes]`, in spec order, for host snapshots of
    /// assigned entries; a copy to the host waits for the calls submitted before it that write them.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "builtins.list[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]", imports = ("builtins", "furiosa_opt_models")))]
    fn layers(&self) -> Vec<Tensor> {
        (self.0.layers().iter().cloned())
            .map(Tensor::from_device)
            .collect()
    }

    /// The entries of model layer `layer_id`, or `None` when the spec does not list it.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
    fn layer(&self, layer_id: usize) -> Option<Tensor> {
        self.0.layer(layer_id).cloned().map(Tensor::from_device)
    }

    /// Entries per layer.
    fn __len__(&self) -> usize {
        self.0.count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tables, cache specs and windows compare by content, match as the variants they are and
    /// print as the calls that build them.
    #[test]
    fn matches_cache_variants() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "cache").unwrap();
            register(&module).unwrap();
            let code = c"
tables = [Table.paged([1]), Table.recurrent([1]), Table.recurrent([1, 2], read=0)]
specs = [
    Spec.paged([0, 1], 16, 64),
    Spec.paged([0, 1], 16, 64, Window.Sliding(8)),
    Spec.recurrent([2], 32),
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
    case Spec.Paged(layers, block_size, block_bytes, Window.Sliding(width)):
        assert (layers, block_size, block_bytes, width) == ([0, 1], 16, 64, 8)
    case _:
        raise AssertionError(specs[1])
assert specs[0] == Spec.Paged([0, 1], 16, 64, Window.Full())
assert specs[2] == Spec.Recurrent([2], 32) and specs[2].layers == [2]
assert (specs[0].entry_bytes, specs[0].total_entry_bytes, specs[0].fit(300)) == (64, 128, 2)
assert specs[0].capacity == 2**25
";
            py.run(code, Some(&module.dict()), None).unwrap();
        });
    }

    /// A cache on the caller's tensors shares their bytes, finds a layer by its model index and is
    /// as long as its entries; tensors that are not its layers are refused.
    #[test]
    fn holds_the_callers_layers() {
        crate::tensor::tests::run_on_device(
            c"
cache = engine.decoder.cache
spec = cache.Spec.paged([3, 5], 16, 64)
pool = engine.Tensor.empty([6, 64], 'uint8', device=device)
held = cache.Cache.from_layers(spec, [pool[:3], pool[3:]])
assert (held.spec, len(held), held.count, held.bytes) == (spec, 3, 3, 384)
assert [layer.shape for layer in held.layers] == [[3, 64], [3, 64]]
engine.Tensor([[7] * 64], dtype='uint8').to_device(device, held.layer(5)[2:]).wait()
assert bytes(pool[5:].to_host(device)) == bytes([7]) * 64 and held.layer(0) is None
assert len(engine.decoder.Cache(spec, device, 2)) == 2
for call in (
    lambda: cache.Cache(spec, device, 0),
    lambda: cache.Cache.from_layers(spec, [pool]),
    lambda: cache.Cache.from_layers(spec, [pool[3:], pool[:3]]),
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
