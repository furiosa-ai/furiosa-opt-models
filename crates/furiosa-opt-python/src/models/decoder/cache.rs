//! The caches a decoder's calls attend to, as a framework allocates and assigns them.
//!
//! - A `Spec` is the layers and the entry format of one cache; a root's `spec.cache` lists one for
//!   each cache its calls take.
//! - `Cache(spec, device, count)` allocates `count` entries of every layer on `device`, which the
//!   framework assigns to sequences.
//! - A `Table` names the entries of one cache that a sequence reads and writes.
//! - A `Pages` places the blocks of one cache in device memory. A block spans a page, or a part of
//!   one, in each of several layers, so one `(pages, block)` operand of `Device.to_host` or
//!   `Device.to_device` copies them all.

use super::optional;
use crate::Error;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::decoder::cache;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pymethods};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::sync::{Arc, PoisonError, RwLock};

/// The storage of one `Spec`: `count` entries of every layer it lists, on a `Device`. The
/// framework assigns the entries to sequences.
#[gen_stub_pyclass]
#[pyclass(module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct Cache(pub(super) cache::Cache);

#[gen_stub_pymethods]
#[pymethods]
impl Cache {
    /// Allocate `count` entries of every layer `spec` lists on `device`.
    ///
    /// Raises:
    ///     ValueError: `count` is zero or more than the spec's `capacity`, or not the pages of a
    ///         partitioned one.
    ///     RuntimeError: The allocation fails.
    #[new]
    fn new(py: Python<'_>, spec: &Spec, device: &Device, count: usize) -> Result<Self, Error> {
        let spec = spec.into();
        (device.with(py, |device| cache::Cache::new(device, &spec, count))).map(Self)
    }

    /// A cache on the storage of `layers`, which it shares: a uint8 `[count, entry_bytes]` tensor
    /// for each layer of `spec`, in its order, all of one `count`. The tensors of a paged cache
    /// follow one another in memory, as slices of one tensor do. A partitioned cache allocates its
    /// own storage.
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

    /// Bytes of `device.Dram` all layers hold together on each chip.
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

    /// Block IDs each chip holds of its own in a partitioned cache; every chip holds all `count`
    /// entries of another one.
    #[getter]
    fn run(&self) -> usize {
        self.0.run()
    }

    /// Where the entries of table `group` lie, for `Device.to_host` and `Device.to_device`: the one
    /// table of a paged or recurrent cache, or that of a role of a partitioned one. Roles that share
    /// a table each name the pages of all their records.
    ///
    /// Raises:
    ///     ValueError: The cache has no table `group`.
    ///     NotImplementedError: No model lays out a partitioned cache of this spec.
    fn pages(&self, group: usize) -> Result<Pages, Error> {
        Ok(Pages(Arc::new(self.0.pages(group)?)))
    }

    /// Which of its two records each of `blocks` holds its latest sums in, for a partitioned cache
    /// that sums into open blocks: the one the last submitted call wrote or `commit` named, `None`
    /// for a block neither did.
    ///
    /// Raises:
    ///     NotImplementedError: The cache sums into no open block.
    fn committed(&self, py: Python<'_>, blocks: Vec<u32>) -> Result<Vec<Option<u8>>, Error> {
        Ok(py.detach(|| self.0.committed(&blocks))?)
    }

    /// Make record `versions[i]`, 0 or 1, the one that holds the latest sums of `blocks[i]`, as
    /// after a copy of the block from another cache.
    ///
    /// Raises:
    ///     ValueError: `blocks` and `versions` differ in length, or a version is neither 0 nor 1.
    ///     NotImplementedError: The cache sums into no open block.
    fn commit(&self, py: Python<'_>, blocks: Vec<u32>, versions: Vec<u8>) -> Result<(), Error> {
        Ok(py.detach(|| self.0.commit(&blocks, &versions))?)
    }

    /// Entries per layer.
    fn __len__(&self) -> usize {
        self.0.count()
    }

    fn __repr__(&self) -> String {
        format!("Cache({}, count={})", self.spec().__repr__(), self.count())
    }
}

/// Where the blocks of one table lie in device memory. `(pages, block)` stands for a block in a
/// batch of `Device.to_host` or `Device.to_device`, against a host tensor of `len(pages)` bytes.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct Pages(pub(crate) Arc<cache::Pages>);

#[gen_stub_pymethods]
#[pymethods]
impl Pages {
    /// Blocks that take one page of each of `layers`, block `j` at byte `j * page` of a layer. A
    /// cache places its own blocks: see `Cache.pages`.
    ///
    /// Args:
    ///     layers: Each layer's storage and the bytes of its page.
    ///     run: Blocks each chip holds of its own, one chip after another, so that block `j` is page
    ///         `j % run` of chip `j // run`; `None` when every chip holds every block.
    ///
    /// Raises:
    ///     TypeError: A layer is not in `device.Dram`.
    ///     ValueError: `layers` is empty or spans devices of unequal chips, a page is not a positive
    ///         multiple of 8 bytes, or `run` is zero or more pages than a layer holds.
    #[new]
    #[pyo3(signature = (layers, run=None))]
    fn new(
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram], int]]",
            imports = ("collections.abc", "furiosa_opt_models")
        ))]
        layers: Vec<(PyRef<'_, Tensor>, usize)>,
        run: Option<usize>,
    ) -> Result<Self, Error> {
        let layers = (layers.iter())
            .map(|(layer, page)| Ok((layer.as_device()?, *page)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(Arc::new(cache::Pages::new(&layers, run)?)))
    }

    /// Host bytes a block takes: its bytes on the chip that holds it, or on every chip in turn.
    fn __len__(&self) -> usize {
        self.0.size()
    }
}

/// The layers and the entry format of one `Cache`. `Cache(spec, device, count)` allocates its
/// storage on `device`.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder.cache")]
#[derive(PartialEq)]
pub(crate) enum Spec {
    /// Keys and values: an entry is a block of `block_size` positions, `block_bytes` in one layer,
    /// and a row attends to the positions in `window`, all of them unless given.
    #[pyo3(constructor = (layers, block_size, block_bytes, window=Window::Full {}))]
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
    /// Records of several `roles` in one pool of `pages` pages a chip, `page_bytes` in one layer.
    /// Block IDs start at one; block `j` lies on chip `j // blocks`, and of a chip's `blocks` IDs
    /// the last `halves` name half a page each.
    Partitioned {
        layers: Vec<usize>,
        page_bytes: usize,
        pages: usize,
        blocks: usize,
        halves: usize,
        chips: usize,
        roles: Vec<Role>,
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
                "Spec.Paged({layers:?}, block_size={block_size}, block_bytes={block_bytes}, \
                 window={})",
                window.__repr__()
            ),
            Self::Recurrent {
                layers,
                state_bytes,
            } => format!("Spec.Recurrent({layers:?}, state_bytes={state_bytes})"),
            Self::Partitioned {
                layers,
                page_bytes,
                pages,
                blocks,
                halves,
                chips,
                roles,
            } => {
                let roles: Vec<_> = roles.iter().map(Role::__repr__).collect();
                format!(
                    "Spec.Partitioned({layers:?}, page_bytes={page_bytes}, pages={pages}, \
                     blocks={blocks}, halves={halves}, chips={chips}, roles=[{}])",
                    roles.join(", ")
                )
            }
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
                window: window.into(),
            },
            cache::Spec::Recurrent {
                layers,
                state_bytes,
            } => Self::Recurrent {
                layers,
                state_bytes,
            },
            cache::Spec::Partitioned {
                layers,
                page_bytes,
                pages,
                blocks,
                halves,
                chips,
                roles,
            } => Self::Partitioned {
                layers,
                page_bytes,
                pages,
                blocks,
                halves,
                chips,
                roles: roles.into_iter().map(Into::into).collect(),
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
                window: window.into(),
            },
            Spec::Recurrent {
                layers,
                state_bytes,
            } => Self::Recurrent {
                layers: layers.clone(),
                state_bytes: *state_bytes,
            },
            Spec::Partitioned {
                layers,
                page_bytes,
                pages,
                blocks,
                halves,
                chips,
                roles,
            } => Self::Partitioned {
                layers: layers.clone(),
                page_bytes: *page_bytes,
                pages: *pages,
                blocks: *blocks,
                halves: *halves,
                chips: *chips,
                roles: roles.iter().map(Into::into).collect(),
            },
        }
    }
}

/// What one kind of block of a partitioned cache holds: `block_size` positions, attended to within
/// `window`; blocks of a role with `halves` may be half a page. Roles of one block size and window
/// share a table.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder.cache")]
#[derive(Clone, PartialEq)]
pub(crate) struct Role {
    #[pyo3(get)]
    block_size: usize,
    #[pyo3(get)]
    window: Window,
    #[pyo3(get)]
    halves: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl Role {
    #[new]
    fn new(block_size: usize, window: Window, halves: bool) -> Self {
        Self {
            block_size,
            window,
            halves,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Role(block_size={}, window={}, halves={})",
            self.block_size,
            self.window.__repr__(),
            if self.halves { "True" } else { "False" }
        )
    }
}

impl From<cache::Role> for Role {
    fn from(role: cache::Role) -> Self {
        Self {
            block_size: role.block_size,
            window: role.window.into(),
            halves: role.halves,
        }
    }
}

impl From<&Role> for cache::Role {
    fn from(role: &Role) -> Self {
        Self {
            block_size: role.block_size,
            window: (&role.window).into(),
            halves: role.halves,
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

impl From<cache::Window> for Window {
    fn from(window: cache::Window) -> Self {
        match window {
            cache::Window::Full => Self::Full {},
            cache::Window::Sliding(width) => Self::Sliding { width },
            cache::Window::Chunked(width) => Self::Chunked { width },
        }
    }
}

impl From<&Window> for cache::Window {
    fn from(window: &Window) -> Self {
        match *window {
            Window::Full {} => Self::Full,
            Window::Sliding { width } => Self::Sliding(width),
            Window::Chunked { width } => Self::Chunked(width),
        }
    }
}

/// The entries of one `Cache` that a sequence reads and writes.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder.cache")]
#[derive(PartialEq)]
pub(crate) enum Table {
    /// The blocks that hold the sequence's positions, in position order.
    Paged { blocks: Vec<u32> },
    /// The states the appended tokens `write`, one after the last token or one after each token,
    /// and the state `read` they start from, a zero state for `None`.
    #[pyo3(constructor = (write, *, read=None))]
    Recurrent { write: Vec<u32>, read: Option<u32> },
    /// The blocks of each role of a partitioned cache, in spec order, each in position order; zero
    /// where the sequence holds none.
    Partitioned { tables: SharedTables },
}

#[gen_stub_pymethods]
#[pymethods]
impl Table {
    /// The blocks of each role of a partitioned cache, in spec order, each in position order; zero
    /// where the sequence holds none.
    #[staticmethod]
    fn partitioned(tables: Vec<Vec<u32>>) -> Self {
        Self::Partitioned {
            tables: SharedTables::new(tables),
        }
    }

    /// A partitioned `Table` of these blocks and those `added` for each role after them.
    ///
    /// Raises:
    ///     TypeError: This table is not partitioned.
    ///     ValueError: `added` names another number of roles.
    fn extend(&self, added: Vec<Vec<u32>>) -> PyResult<Self> {
        let tables = self.shared()?.clone();
        tables.append(added)?;
        Ok(Self::Partitioned { tables })
    }

    /// Append the blocks `added` for each role to this partitioned `Table`, without a copy of the
    /// ones before them unless a call or an extended table shares those. A call packed before keeps
    /// the blocks it was packed on.
    ///
    /// Raises:
    ///     TypeError: This table is not partitioned.
    ///     ValueError: `added` names another number of roles.
    fn append(&self, added: Vec<Vec<u32>>) -> PyResult<()> {
        self.shared()?.append(added)
    }

    pub(super) fn __repr__(&self) -> String {
        match self {
            Self::Paged { blocks } => format!("Table.Paged({blocks:?})"),
            Self::Recurrent { write, read } => {
                format!("Table.Recurrent({write:?}, read={})", optional(*read))
            }
            Self::Partitioned { tables } => format!("Table.Partitioned({:?})", tables.snapshot()),
        }
    }
}

impl Table {
    /// The blocks of a partitioned table, which alone grows.
    fn shared(&self) -> PyResult<&SharedTables> {
        match self {
            Self::Partitioned { tables } => Ok(tables),
            Self::Paged { .. } | Self::Recurrent { .. } => {
                Err(PyTypeError::new_err("expected a Table.Partitioned"))
            }
        }
    }
}

impl From<&Table> for cache::Table {
    fn from(table: &Table) -> Self {
        match table {
            Table::Paged { blocks } => Self::Paged(blocks.clone()),
            Table::Recurrent { write, read } => Self::Recurrent {
                read: *read,
                write: write.clone(),
            },
            Table::Partitioned { tables } => Self::Partitioned(tables.snapshot()),
        }
    }
}

/// The block IDs of a partitioned `Table`, by role. A call holds the ones it was packed on,
/// whatever a sequence appends later.
#[derive(Debug)]
pub(crate) struct SharedTables(RwLock<Arc<[Vec<u32>]>>);

impl SharedTables {
    fn new(tables: Vec<Vec<u32>>) -> Self {
        Self(RwLock::new(tables.into()))
    }

    /// The blocks as they are now.
    fn snapshot(&self) -> Arc<[Vec<u32>]> {
        Arc::clone(&self.0.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Appends the blocks `added` for each role: in place, or to a copy while a call or another
    /// table shares them.
    fn append(&self, added: Vec<Vec<u32>>) -> PyResult<()> {
        if added.iter().all(Vec::is_empty) {
            return Ok(());
        }
        let mut held = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if added.len() != held.len() {
            return Err(PyValueError::new_err(format!(
                "expected blocks for {} roles, got {}",
                held.len(),
                added.len()
            )));
        }
        for (role, added) in Arc::make_mut(&mut held).iter_mut().zip(added) {
            role.extend(added);
        }
        Ok(())
    }
}

/// Shares the blocks until either one appends.
impl Clone for SharedTables {
    fn clone(&self) -> Self {
        Self(RwLock::new(self.snapshot()))
    }
}

impl PartialEq for SharedTables {
    fn eq(&self, other: &Self) -> bool {
        self.snapshot() == other.snapshot()
    }
}

impl PyStubType for SharedTables {
    fn type_output() -> TypeInfo {
        <Vec<Vec<u32>>>::type_output()
    }

    fn type_input() -> TypeInfo {
        <Vec<Vec<u32>>>::type_input()
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for SharedTables {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        object.extract().map(Self::new)
    }
}

impl<'py> IntoPyObject<'py> for SharedTables {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        (&self).into_pyobject(py)
    }
}

impl<'py> IntoPyObject<'py> for &SharedTables {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        self.snapshot().to_vec().into_pyobject(py)
    }
}

/// Adds the cache classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Role>()?;
    module.add_class::<Window>()?;
    module.add_class::<Table>()?;
    module.add_class::<Pages>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tables, specs and windows compare by content, match as variants and print as their calls.
    #[test]
    fn matches_cache_variants() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "cache").unwrap();
            register(&module).unwrap();
            let code = c"
tables = [
    Table.Paged([1]),
    Table.Recurrent([1]),
    Table.Recurrent([1, 2], read=0),
    Table.Partitioned([[1, 2], [0]]),
]
specs = [
    Spec.Paged([0, 1], 16, 64),
    Spec.Paged([0, 1], 16, 64, Window.Sliding(8)),
    Spec.Recurrent([2], 32),
    Spec.Partitioned([0, 1], 64, 8, 6, 2, 4, [Role(16, Window.Sliding(8), False)]),
    Spec.Partitioned([0, 1], 64, 8, 6, 2, 4, [Role(16, Window.Sliding(8), True)]),
]
windows = [Window.Full(), Window.Sliding(8), Window.Sliding(4), Window.Chunked(8)]
for values in (tables, specs, windows):
    for index, value in enumerate(values):
        assert [value == other for other in values] == [index == at for at in range(len(values))]
        assert eval(repr(value)) == value, value
assert repr(tables[2]) == 'Table.Recurrent([1, 2], read=0)'
match tables[2]:
    case Table.Recurrent(write, read):
        assert (write, read) == ([1, 2], 0)
    case _:
        raise AssertionError(tables[2])
match specs[1]:
    case Spec.Paged(layers, block_size, block_bytes, Window.Sliding(width)):
        assert (layers, block_size, block_bytes, width) == ([0, 1], 16, 64, 8)
    case _:
        raise AssertionError(specs[1])
assert specs[0] == Spec.Paged([0, 1], 16, 64, Window.Full())
assert specs[2].layers == [2]
assert (specs[0].entry_bytes, specs[0].total_entry_bytes, specs[0].fit(300)) == (64, 128, 2)
assert specs[0].capacity == 2**25
assert tables[3] == Table.partitioned([[1, 2], [0]])
longer = tables[3].extend([[3], []])
assert (tables[3].tables, longer.tables) == ([[1, 2], [0]], [[1, 2, 3], [0]])
tables[3].append([[3], []])
assert tables[3] == longer
for call, error in (
    (lambda: tables[3].append([[4]]), ValueError),
    (lambda: tables[3].extend([[4]]), ValueError),
    (lambda: tables[0].append([[4]]), TypeError),
):
    try:
        call()
    except error:
        pass
    else:
        raise AssertionError('must be refused')
";
            py.run(code, Some(&module.dict()), None).unwrap();
        });
    }

    /// A cache on the caller's tensors shares them; tensors that are not its layers are refused.
    #[test]
    fn holds_the_callers_layers() {
        crate::tensor::tests::run_on_device(
            c"
cache = engine.decoder.cache
spec = cache.Spec.Paged([3, 5], 16, 64)
pool = engine.Tensor.empty([6, 64], 'uint8', device=device)
held = cache.Cache.from_layers(spec, [pool[:3], pool[3:]])
assert (held.spec, len(held), held.count, held.bytes) == (spec, 3, 3, 384)
assert repr(held) == f'Cache({spec}, count=3)', held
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

    /// `(pages, block)` operands copy exactly their blocks both ways, at once or in bulk, alone or
    /// beside a tensor; a host tensor of another length and a block past the storage are refused
    /// with `ValueError`.
    #[test]
    fn copies_blocks_between_host_and_device() {
        crate::tensor::tests::run_on_device(
            c"
u8 = lambda values: engine.Tensor(list(values), dtype='uint8')
for bulk in (False, True):
    layers = [u8([0] * size).to_device(device) for size in (32, 64)]
    pages = engine.decoder.cache.Pages([(layers[0], 8), (layers[1], 16)], 4)
    assert len(pages) == 24
    host = u8(range(1, 49))
    loads = [(host[:24], (pages, 2)), (host[24:], (pages, 0))]
    device.to_device(loads, bulk=bulk).wait()
    held = [bytes(layer.to_host(device)) for layer in layers]
    assert held[0] == bytes(range(25, 33)) + bytes(8) + bytes(range(1, 9)) + bytes(8)
    assert held[1] == bytes(range(33, 49)) + bytes(16) + bytes(range(9, 25)) + bytes(16)
    back = engine.Tensor.empty([56], 'uint8')
    stores = [
        ((pages, 0), back[32:]),
        (layers[0][16:24], back[24:32]),
        ((pages, 2), back[:24]),
    ]
    device.to_host(stores, bulk=bulk).wait()
    assert bytes(back) == bytes(range(1, 25)) + bytes(range(1, 9)) + bytes(range(25, 49))
for block, size in ((0, 16), (0, 32), (4, 24)):
    host = engine.Tensor.empty([size], 'uint8')
    for refused in (
        lambda: device.to_host([((pages, block), host)]),
        lambda: device.to_device([(host, (pages, block))]),
    ):
        try:
            refused()
        except ValueError:
            pass
        else:
            raise AssertionError(f'block {block} against {size} bytes must be refused')
",
        );
    }

    /// A cache places the blocks of its table as slices of its layers do, and one that sums into no
    /// open block keeps no versions.
    #[test]
    fn copies_blocks_of_a_cache() {
        crate::tensor::tests::run_on_device(
            c"
module = engine.decoder.cache
cache = module.Cache(module.Spec.Paged([3, 5], 16, 64), device, 3)
pages = cache.pages(0)
assert (len(pages), cache.run) == (128, 3)
host = engine.Tensor(list(range(128)), dtype='uint8')
device.to_device([(host, (pages, 1))]).wait()
for layer, start in ((3, 0), (5, 64)):
    held = bytes(cache.layer(layer)[1:2].to_host(device))
    assert held == bytes(range(start, start + 64))
for refused, error in (
    (lambda: cache.pages(1), ValueError),
    (lambda: cache.commit([1], [2]), ValueError),
    (lambda: cache.commit([1, 2], [0]), ValueError),
    (lambda: cache.committed([1]), NotImplementedError),
):
    try:
        refused()
    except error:
        pass
    else:
        raise AssertionError('must be refused')
",
        );
    }

    /// Blocks append in place while nothing shares them, and to a copy while a call does; an append
    /// of no block changes nothing.
    #[test]
    fn copies_shared_blocks_on_append() {
        let tables = SharedTables::new(vec![vec![1], vec![2]]);
        let place = Arc::as_ptr(&tables.snapshot());
        tables.append(vec![vec![], vec![3]]).unwrap();
        assert_eq!(Arc::as_ptr(&tables.snapshot()), place);
        let call = tables.snapshot();
        tables.append(vec![vec![], vec![]]).unwrap();
        assert!(Arc::ptr_eq(&tables.snapshot(), &call));
        tables.append(vec![vec![4], vec![]]).unwrap();
        assert_eq!(*call, [vec![1], vec![2, 3]]);
        assert_eq!(*tables.snapshot(), [vec![1, 4], vec![2, 3]]);
        assert!(tables.append(vec![vec![5]]).is_err());
    }
}
