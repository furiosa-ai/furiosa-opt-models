//! Model roots: `Decoder`, `CausalLM`, `Classifier`, `Diffusion`, `Vision` and `Audio`, and the
//! LoRA `Adapter` a decoder root opens.
//!
//! - A framework validates a model root from a `Checkpoint` in `host.Storage` without a device, then
//!   stages its weights in `host.Dram` or loads them into `device.Dram` to run calls.
//! - A Python class holds its root in a [`ModelMemory`], which moves it between those memories and
//!   updates its weights.

use crate::Error;
use crate::checkpoint::named_tensors;
use crate::tensor::{Context, Device, Submitted};
use furiosa_opt_models as models;
use furiosa_opt_std::prelude;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::collections::BTreeMap;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

/// Evaluates `$use` with the value of `$held`, an [`InMemory`], bound to `$model` whichever memory
/// holds it; the second form also binds `$memory` to that memory's variant.
macro_rules! match_memory {
    ($held:expr, $model:ident => $use:expr) => {
        match $held {
            $crate::models::InMemory::Storage($model) => $use,
            $crate::models::InMemory::Host($model) => $use,
            $crate::models::InMemory::Device($model) => $use,
        }
    };
    ($held:expr, $memory:ident($model:ident) => $use:expr) => {
        match $held {
            $crate::models::InMemory::Storage($model) => {
                use $crate::models::InMemory::Storage as $memory;
                $use
            }
            $crate::models::InMemory::Host($model) => {
                use $crate::models::InMemory::Host as $memory;
                $use
            }
            $crate::models::InMemory::Device($model) => {
                use $crate::models::InMemory::Device as $memory;
                $use
            }
        }
    };
}

/// The `pymethods` of `$class`: `$methods`, then a `forward`, which calling the object runs too. The
/// operands of `forward` come twice, by name and as they are declared; `as` types what it returns.
macro_rules! callable {
    ($class:ident { $($methods:tt)* }) => {
        #[pyo3_stub_gen::derive::gen_stub_pymethods]
        #[pyo3::pymethods]
        impl $class {
            $($methods)*
        }
    };
    (
        $class:ident { $($methods:tt)* }
        $(#[$docs:meta])*
        fn forward($this:ident, $py:ident, $device:ident, $($operand:ident),+; $($operands:tt)+)
            -> { $($output:tt)+ } $(as [$($typed:tt)+])? { $($body:tt)+ }
    ) => {
        callable! {
            $class {
                $($methods)*

                $(#[$docs])*
                $(#[gen_stub(override_return_type($($typed)+))])?
                fn forward(
                    &$this,
                    $py: pyo3::Python<'_>,
                    $device: &$crate::tensor::Device,
                    $($operands)+
                ) -> $($output)+ {
                    $($body)+
                }

                /// Alias for `forward`.
                $(#[gen_stub(override_return_type($($typed)+))])?
                fn __call__(
                    &$this,
                    $py: pyo3::Python<'_>,
                    $device: &$crate::tensor::Device,
                    $($operands)+
                ) -> $($output)+ {
                    $this.forward($py, $device, $($operand),+)
                }
            }
        }
    };
}

/// The model root `$class`, with its own `$methods` and `forward`, if it has one, beside those that
/// move and update the weights of any root.
macro_rules! root {
    ($(#[$meta:meta])* $class:ident { $($methods:tt)* } $($forward:tt)*) => {
        $(#[$meta])*
        #[pyo3_stub_gen::derive::gen_stub_pyclass]
        #[pyo3::pyclass(frozen, generic, module = "furiosa_opt_models")]
        pub(crate) struct $class(
            $crate::models::ModelMemory<
                furiosa_opt_models::$class<furiosa_opt_models::host::Storage>,
                furiosa_opt_models::$class<furiosa_opt_models::host::Dram>,
                furiosa_opt_models::$class<furiosa_opt_models::device::Dram>,
            >,
        );

        callable! {
            $class {
                $($methods)*

                /// Stage this model's weights from its checkpoint, or download them from `device`,
                /// which holds them, into host memory.
                ///
                /// Raises:
                ///     TypeError: This model is already in `host.Dram`, or `device` is given without
                ///         one in `device.Dram` or missing with one.
                ///     ValueError: A tensor is missing, unexpected or malformed.
                ///     RuntimeError: The device fails.
                #[pyo3(signature = (device=None))]
                fn to_host(
                    &self,
                    py: pyo3::Python<'_>,
                    #[gen_stub(override_type(type_repr = "Device | None"))]
                    device: Option<&$crate::tensor::Device>,
                ) -> Result<Self, $crate::Error> {
                    self.0.to_host(py, device).map(Self)
                }

                /// Load this model's weights from its checkpoint or host memory into the memory of
                /// `device`.
                ///
                /// Raises:
                ///     TypeError: This model is already in `device.Dram`.
                ///     ValueError: A tensor is missing, unexpected or malformed.
                ///     NotImplementedError: The model does not run on the chips of `device`.
                ///     RuntimeError: The device fails.
                fn to_device(
                    &self,
                    py: pyo3::Python<'_>,
                    device: &$crate::tensor::Device,
                ) -> Result<Self, $crate::Error> {
                    self.0.to_device(py, device).map(Self)
                }

                /// Build a new model in the same memory from the tensors of `updates`, by their
                /// checkpoint names, sharing every other leaf zero-copy.
                ///
                /// Raises:
                ///     TypeError: This model is in `host.Storage`, or `device` is given without one in
                ///         `device.Dram` or missing with one.
                ///     ValueError: An update is malformed or incomplete.
                ///     RuntimeError: The device fails.
                #[pyo3(signature = (updates, *, device=None))]
                fn replace(
                    &self,
                    py: pyo3::Python<'_>,
                    updates: $crate::models::Updates,
                    #[gen_stub(override_type(type_repr = "Device | None"))]
                    device: Option<&$crate::tensor::Device>,
                ) -> Result<Self, $crate::Error> {
                    self.0.replace(py, &updates, device).map(Self)
                }

                /// Overwrite this model's weights in place with the tensors of `updates`, by their
                /// checkpoint names.
                ///
                /// Raises:
                ///     TypeError: This model is in `host.Storage`, or `device` is given without one in
                ///         `device.Dram` or missing with one.
                ///     ValueError: An update is malformed, incomplete, or shared with another handle.
                ///     RuntimeError: The device fails.
                #[pyo3(signature = (updates, *, device=None))]
                fn overwrite(
                    &self,
                    py: pyo3::Python<'_>,
                    updates: $crate::models::Updates,
                    #[gen_stub(override_type(type_repr = "Device | None"))]
                    device: Option<&$crate::tensor::Device>,
                ) -> Result<(), $crate::Error> {
                    self.0.overwrite(py, &updates, device)
                }
            }
            $($forward)*
        }
    };
}

/// The `Metadata` of a call as `$held` packs it, in the submodule `$module`.
macro_rules! metadata {
    ($(#[$meta:meta])* $held:ident in $module:tt) => {
        $(#[$meta])*
        #[pyo3_stub_gen::derive::gen_stub_pyclass]
        #[pyo3::pyclass(frozen, generic, module = $module)]
        pub(crate) struct Metadata(
            $crate::models::InMemory<
                std::convert::Infallible,
                $held::Metadata<furiosa_opt_models::host::Dram>,
                $crate::models::Shared<$held::Metadata>,
            >,
        );

        #[pyo3_stub_gen::derive::gen_stub_pymethods]
        #[pyo3::pymethods]
        impl Metadata {
            /// Uninitialized memory of `device` that holds what `packed` does, which `to_device` of
            /// packed metadata fills as its `out`; no call may read it before.
            ///
            /// Raises:
            ///     TypeError: `packed` is not in `host.Dram`.
            ///     RuntimeError: The device fails.
            #[staticmethod]
            fn empty(
                py: pyo3::Python<'_>,
                #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
                device: &$crate::tensor::Device,
                #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
                packed: &Metadata,
            ) -> Result<Self, $crate::Error> {
                let packed = packed.0.staged("packed")?;
                let placed = furiosa_opt_models::Metadata::empty(&device.lock(py)?.device, packed)?;
                Ok(Self($crate::models::InMemory::Device($crate::models::Shared::new(placed))))
            }

            /// Copy to the memory of `device` in one transfer: into new memory, returned once the
            /// copy is submitted, or into `out`, returning a `Submitted` handle. A call that reads
            /// the metadata waits for it on the device.
            ///
            /// Raises:
            ///     TypeError: This metadata is already in `device.Dram`, or `out` is not.
            ///     RuntimeError: `out` has no room for this metadata, or the device fails.
            #[pyo3(signature = (device, out=None))]
            #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.device.Dram] | furiosa_opt_models.Submitted", imports = ("furiosa_opt_models",)))]
            fn to_device(
                &self,
                py: pyo3::Python<'_>,
                #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
                device: &$crate::tensor::Device,
                #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
                out: Option<&Metadata>,
            ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                use pyo3::IntoPyObjectExt;

                let packed = self.0.staged("metadata")?;
                if let Some(out) = out {
                    let copy = device.refill_metadata(py, packed, out.0.placed("out")?)?;
                    return copy.into_py_any(py);
                }
                let placed = device.place_metadata(py, packed)?;
                Self($crate::models::InMemory::Device(placed)).into_py_any(py)
            }
        }
    };
}

pub(crate) mod decoder;
pub(crate) mod diffusion;
pub(crate) mod encoder;

pub(crate) use decoder::{Adapter, CausalLM, Classifier, Decoder, Quantization};
pub(crate) use diffusion::Diffusion;
pub(crate) use encoder::{Audio, Vision};

/// The tensors of a `replace` or `overwrite` by their checkpoint names: stored ones as they are, and
/// a snapshot of each in `host.Dram`.
struct Updates(BTreeMap<String, models::Tensor<models::host::Storage>>);

impl<'a, 'py> FromPyObject<'a, 'py> for Updates {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        named_tensors(&object, |tensor| Ok(tensor.snapshot(object.py())?)).map(Self)
    }
}

/// `dict` is invariant, so one of mixed memories is a type of its own.
impl PyStubType for Updates {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified(
            "dict[str, Tensor[host.Storage]] | dict[str, Tensor[host.Dram]] \
             | dict[str, Tensor[host.Storage] | Tensor[host.Dram]]",
        )
    }
}

/// A value in the memory it lies in: stored, on the host, or on a device.
enum InMemory<S, H, D> {
    Storage(S),
    Host(H),
    Device(D),
}

impl<S, H, D> InMemory<S, H, D> {
    /// The value, refused unless it lies in host memory.
    fn staged(&self, kind: &str) -> PyResult<&H> {
        match self {
            Self::Host(value) => Ok(value),
            Self::Storage(_) => Err(PyTypeError::new_err(format!(
                "{kind} is in host.Storage; call to_host() first"
            ))),
            Self::Device(_) => Err(PyTypeError::new_err(format!(
                "{kind} is already in device.Dram"
            ))),
        }
    }

    /// The value, refused unless it lies on a device.
    fn placed(&self, kind: &str) -> PyResult<&D> {
        match self {
            Self::Device(value) => Ok(value),
            Self::Storage(_) | Self::Host(_) => Err(PyTypeError::new_err(format!(
                "{kind} is not in device.Dram; call to_device(device) first"
            ))),
        }
    }
}

/// A value that threads without the GIL read, and one at a time overwrites; a panic in one leaves it to
/// the next.
struct Shared<M>(RwLock<M>);

impl<M: Send + Sync> Shared<M> {
    fn new(value: M) -> Self {
        Self(RwLock::new(value))
    }

    /// The value, for a thread without the GIL.
    fn read(&self) -> RwLockReadGuard<'_, M> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// The value, for a thread that holds the GIL: while another thread overwrites it, this one waits
    /// for it without the GIL.
    fn read_attached(&self, py: Python<'_>) -> RwLockReadGuard<'_, M> {
        loop {
            match self.0.try_read() {
                Ok(value) => return value,
                Err(TryLockError::Poisoned(value)) => return value.into_inner(),
                Err(TryLockError::WouldBlock) => py.detach(|| drop(self.0.read())),
            }
        }
    }

    /// The value to overwrite, for a thread without the GIL.
    fn write(&self) -> RwLockWriteGuard<'_, M> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A root or an adapter in any memory, which another thread may overwrite outside `host.Storage`.
struct ModelMemory<S, H, D> {
    /// What messages call the model.
    kind: &'static str,
    held: InMemory<S, Shared<H>, Shared<D>>,
}

impl<S: Sync, H: Send + Sync, D: Send + Sync> ModelMemory<S, H, D> {
    fn stored(kind: &'static str, model: S) -> Self {
        let held = InMemory::Storage(model);
        Self { kind, held }
    }

    /// The model, refused unless it lies on a device.
    fn placed(&self) -> PyResult<&Shared<D>> {
        self.held.placed(self.kind)
    }

    /// The model in host memory, as `stage` reads it from its checkpoint or `download` from the
    /// device that holds it.
    fn move_to_host(
        &self,
        py: Python<'_>,
        device: Option<&Device>,
        stage: impl FnOnce(&S) -> Result<H, models::Error> + Send,
        download: impl FnOnce(&D, &mut prelude::Device) -> Result<H, models::Error> + Send,
    ) -> Result<Self, Error> {
        let host = match &self.held {
            InMemory::Storage(model) => {
                Device::refuse(device, self.kind)?;
                py.detach(|| stage(model))?
            }
            InMemory::Host(_) => return Err(self.already("host.Dram")),
            InMemory::Device(model) => Device::require(device, self.kind)?
                .run(py, |context| download(&model.read(), &mut context.device))?,
        };
        Ok(Self {
            kind: self.kind,
            held: InMemory::Host(Shared::new(host)),
        })
    }

    /// The model on `device`, as `load` reads it from its checkpoint or `upload` from host memory.
    fn move_to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        load: impl FnOnce(&S, &mut prelude::Device) -> Result<D, models::Error> + Send,
        upload: impl FnOnce(&H, &mut prelude::Device) -> Result<D, models::Error> + Send,
    ) -> Result<Self, Error> {
        let placed = match &self.held {
            InMemory::Storage(model) => {
                device.run(py, |context| load(model, &mut context.device))?
            }
            InMemory::Host(model) => {
                device.run(py, |context| upload(&model.read(), &mut context.device))?
            }
            InMemory::Device(_) => return Err(self.already("device.Dram")),
        };
        Ok(Self {
            kind: self.kind,
            held: InMemory::Device(Shared::new(placed)),
        })
    }

    /// The model, for a thread that holds the GIL.
    fn read(&self, py: Python<'_>) -> InMemory<&S, RwLockReadGuard<'_, H>, RwLockReadGuard<'_, D>> {
        match &self.held {
            InMemory::Storage(model) => InMemory::Storage(model),
            InMemory::Host(model) => InMemory::Host(model.read_attached(py)),
            InMemory::Device(model) => InMemory::Device(model.read_attached(py)),
        }
    }

    /// The refusal to move the model into `memory`, where it already lies.
    fn already(&self, memory: &str) -> Error {
        PyTypeError::new_err(format!("{} is already in {memory}", self.kind)).into()
    }

    /// The refusal to update the weights of a model that has loaded none.
    fn unloaded(&self) -> Error {
        PyTypeError::new_err(format!(
            "{} is in host.Storage; load it with to_host() or to_device(device) first",
            self.kind
        ))
        .into()
    }
}

impl<K: Clone + Send + Sync>
    ModelMemory<
        models::Model<K, models::host::Storage>,
        models::Model<K, models::host::Dram>,
        models::Model<K, models::device::Dram>,
    >
{
    fn to_host(&self, py: Python<'_>, device: Option<&Device>) -> Result<Self, Error> {
        self.move_to_host(
            py,
            device,
            |model| model.to_host(),
            |model, device| model.to_host(device),
        )
    }

    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.move_to_device(
            py,
            device,
            |model, device| model.to_device(device),
            |model, device| model.to_device(device),
        )
    }

    fn replace(
        &self,
        py: Python<'_>,
        updates: &Updates,
        device: Option<&Device>,
    ) -> Result<Self, Error> {
        let held = match &self.held {
            InMemory::Storage(_) => return Err(self.unloaded()),
            InMemory::Host(model) => {
                Device::refuse(device, self.kind)?;
                let next = py.detach(|| model.read().replace(&updates.0))?;
                InMemory::Host(Shared::new(next))
            }
            InMemory::Device(model) => {
                let device = Device::require(device, self.kind)?;
                let next = device.run(py, |context| {
                    model.read().replace(&mut context.device, &updates.0)
                })?;
                InMemory::Device(Shared::new(next))
            }
        };
        Ok(Self {
            kind: self.kind,
            held,
        })
    }

    fn overwrite(
        &self,
        py: Python<'_>,
        updates: &Updates,
        device: Option<&Device>,
    ) -> Result<(), Error> {
        match &self.held {
            InMemory::Storage(_) => return Err(self.unloaded()),
            InMemory::Host(model) => {
                Device::refuse(device, self.kind)?;
                py.detach(|| {
                    let mut model = model.write();
                    model.overwrite(&updates.0)
                })?;
            }
            InMemory::Device(model) => {
                Device::require(device, self.kind)?.run(py, |context| {
                    let mut model = model.write();
                    model.overwrite(&mut context.device, &updates.0)
                })?;
            }
        }
        Ok(())
    }
}

impl Device {
    /// Submits the copy of the `packed` metadata of a call and returns the placed one, which the device
    /// fills before a call reads it.
    fn place_metadata<L: Send + Sync + 'static>(
        &self,
        py: Python<'_>,
        packed: &models::Metadata<L, models::host::Dram>,
    ) -> Result<Shared<models::Metadata<L>>, Error> {
        let (placed, copy) = self.transfer(py, async |device| {
            let mut placed = models::Metadata::<L>::empty(device, packed)?;
            let copy = packed.to_device(device).output(&mut placed).submit();
            Ok::<_, Error>((placed, copy))
        })?;
        // A copy that already failed raises here; a later failure raises where a result is read.
        Submitted::new(py, copy)?;
        Ok(Shared::new(placed))
    }

    /// Submits the copy of the `packed` metadata of a call into `placed`, which lies on this device.
    fn refill_metadata<L: Send + Sync + 'static>(
        &self,
        py: Python<'_>,
        packed: &models::Metadata<L, models::host::Dram>,
        placed: &Shared<models::Metadata<L>>,
    ) -> Result<Submitted, Error> {
        let copy = self.transfer(py, async |device| {
            Ok::<_, Error>(
                packed
                    .to_device(device)
                    .output(&mut *placed.write())
                    .submit(),
            )
        })?;
        Ok(Submitted::new(py, copy)?)
    }

    /// What `call` returns of the launches it submits, which the device's runtime drives.
    fn launch<T: Send>(
        &self,
        py: Python<'_>,
        call: impl FnOnce(&mut prelude::Device) -> Result<T, models::Error> + Send,
    ) -> Result<T, Error> {
        self.run(py, |Context { device, runtime }| {
            let _entered = runtime.enter();
            call(device)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint;
    use crate::tensor::memory::{device, host};

    /// Updates are a `dict` of host or stored tensors by name; anything else raises `TypeError`.
    #[test]
    fn reads_updates_from_named_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = checkpoint::tests::scope(py);
            let read = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap()).extract::<Updates>()
            };
            let stored = c"{'w': Tensor.from_bytes('uint8', [2], b'ab')}";
            let Updates(updates) = read(stored).unwrap();
            let tensor = &updates["w"];
            assert_eq!((tensor.shape(), tensor.bytes()), (&[2][..], &b"ab"[..]));
            for code in [
                c"{'w': Tensor([97, 98], dtype='uint8')}",
                c"{'w': Tensor([97, 98], dtype='uint8'), 'v': Tensor.from_bytes('uint8', [1], b'a')}",
            ] {
                let Updates(updates) = read(code).unwrap();
                let tensor = &updates["w"];
                assert_eq!(tensor.shape(), [2]);
                assert_eq!(tensor.bytes(), b"ab");
            }
            for refused in [
                c"None",
                c"1",
                c"{'w': 1}",
                c"{1: Tensor([1])}",
                c"Checkpoint({}, {'w': Tensor([1])})",
            ] {
                let error = read(refused).err().unwrap();
                assert!(error.is_instance_of::<PyTypeError>(py), "{refused:?}");
            }
        });
    }

    /// A value that is not in host memory is refused by the memory it lies in.
    #[test]
    fn names_the_memory_of_a_value_not_staged() {
        Python::initialize();
        Python::attach(|py| {
            for (held, reason) in [
                (
                    InMemory::Storage(()),
                    "metadata is in host.Storage; call to_host() first",
                ),
                (InMemory::Device(()), "metadata is already in device.Dram"),
            ] {
                let held: InMemory<(), (), ()> = held;
                let error = held.staged("metadata").unwrap_err();
                assert_eq!(error.value(py).to_string(), reason);
            }
        });
    }

    /// A root opens its own checkpoints, and in `host.Storage` refuses calls that need weights.
    #[test]
    fn opens_each_root_in_storage() {
        Python::initialize();
        Python::attach(|py| {
            let scope = checkpoint::tests::scope(py);
            let classes = [
                ("Stored", py.get_type::<host::Storage>()),
                ("Staged", py.get_type::<host::Dram>()),
                ("Placed", py.get_type::<device::Dram>()),
                ("Decoder", py.get_type::<Decoder>()),
                ("CausalLM", py.get_type::<CausalLM>()),
                ("Classifier", py.get_type::<Classifier>()),
                ("Adapter", py.get_type::<Adapter>()),
                ("Diffusion", py.get_type::<Diffusion>()),
                ("Vision", py.get_type::<Vision>()),
                ("Audio", py.get_type::<Audio>()),
            ];
            for (name, class) in classes {
                scope.set_item(name, class).unwrap();
            }
            let code = c"
for root in (Decoder, CausalLM, Classifier, Adapter, Diffusion, Vision, Audio, Tensor):
    for memory in (Stored, Staged, Placed):
        assert root[memory].__origin__ is root
qwen3 = {
    'hidden_size': 1024,
    'intermediate_size': 3072,
    'num_hidden_layers': 28,
    'num_attention_heads': 16,
    'num_key_value_heads': 8,
    'head_dim': 128,
    'vocab_size': 151936,
    'rms_norm_eps': 1e-6,
    'max_position_embeddings': 40960,
    'rope_scaling': None,
    'rope_theta': 1000000,
    'tie_word_embeddings': True,
    'use_sliding_window': False,
    'attention_bias': False,
}
def refuses(call, error, reason=None):
    try:
        call()
    except error as raised:
        assert reason is None or str(raised) == reason, raised
    else:
        raise AssertionError(reason or error)
def checkpoint(architecture):
    return Checkpoint({'config.json': {**qwen3, 'architectures': [architecture]}})
roots = {
    Decoder: (checkpoint('Qwen3Model'), 'decoder'),
    CausalLM: (checkpoint('Qwen3ForCausalLM'), 'causal language model'),
    Classifier: (checkpoint('Qwen3ForSequenceClassification'), 'sequence classifier'),
}
unloaded = '{} is in host.Storage; load it with to_host() or to_device(device) first'
opened = {}
for root, (source, kind) in roots.items():
    opened[root] = model = root(source)
    assert model.spec.architecture == source.configs['config.json']['architectures'][0]
    refuses(lambda: model.replace({}), TypeError, unloaded.format(kind))
    refuses(lambda: model.overwrite({}), TypeError, unloaded.format(kind))
    refuses(lambda: model(None, None, None, None), TypeError)
    refuses(lambda: model.metadata([], []), TypeError)
    for other, (source, _) in roots.items():
        if other is not root:
            refuses(lambda: root(source), NotImplementedError)
labelled = opened[Classifier].spec
assert labelled.num_labels == 2 and labelled == Classifier(roots[Classifier][0]).spec
assert repr(labelled).startswith(\"Spec(architecture='Qwen3ForSequenceClassification', \")
assert repr(labelled).endswith(', num_labels=2)'), labelled
spec = opened[CausalLM].spec
assert spec == CausalLM(roots[CausalLM][0]).spec != opened[Decoder].spec
(cache,) = spec.cache
assert cache.layers == list(range(28))
assert repr(cache).startswith('Spec.Paged([0, 1, '), cache
assert repr(spec).startswith(\"Spec(architecture='Qwen3ForCausalLM', \"), spec
assert repr(cache) in repr(spec) and spec.rows > 0 and spec.window > 0, spec
assert cache.fit(0) == 0 and 0 < cache.fit(2**30) <= cache.capacity
assert spec.adapters.slots > 0 and spec.adapters.rank > 0
assert repr(spec.adapters) in repr(spec), spec
assert spec.num_labels is None and labelled.adapters is None
adapter = opened[CausalLM].adapter(Checkpoint({'adapter_config.json': {'peft_type': 'LORA', 'r': 8}}))
assert type(adapter) is Adapter
for refused in ({'adapter_config.json': {'peft_type': 'LOHA'}}, {'config.json': {'r': 8}}):
    refuses(lambda: opened[CausalLM].adapter(Checkpoint(refused)), ValueError)
media = Checkpoint({'config.json': {
    'model_type': 'gemma4_unified',
    'text_config': {'hidden_size': 3840},
    'vision_config': {
        'mm_embed_dim': 3840,
        'mm_posemb_size': 1120,
        'patch_size': 16,
        'pooling_kernel_size': 3,
        'rms_norm_eps': 1e-6,
    },
    'audio_config': {'audio_embed_dim': 640, 'rms_norm_eps': 1e-6},
    'architectures': ['Gemma4UnifiedForConditionalGeneration'],
}})
for root, width in ((Vision, 6912), (Audio, 640)):
    model = root(media)
    assert repr(model.spec) == (
        \"Spec(architecture='Gemma4UnifiedForConditionalGeneration', size='12B', \"
        f\"precision='bfloat16', chips=1, input={width}, output=3840)\"
    ), model.spec
    assert model.spec == root(media).spec
    refuses(lambda: root(media, chips=2), NotImplementedError)
    refuses(lambda: model(None, []), TypeError)
    refuses(lambda: model.replace({}), TypeError)
    refuses(lambda: model.overwrite({}), TypeError)
pipeline = Checkpoint({'model_index.json': {'_class_name': 'MiniMaxH3Pipeline'}})
refuses(lambda: Diffusion(pipeline, chips=0), ValueError)
refuses(lambda: Diffusion(pipeline, architecture='Unknown'), NotImplementedError)
refuses(
    lambda: Diffusion(pipeline, chips=4, architecture='MiniMaxH3Pipeline'),
    ValueError,
    'missing from the checkpoint: model_index.json:transformer',
)
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
