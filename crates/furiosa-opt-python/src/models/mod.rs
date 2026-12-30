//! Model roots: `Decoder`, `CausalLM`, `Classifier`, `Diffusion`, `Vision` and `Audio`, and the
//! LoRA `Adapter` a decoder root opens.
//!
//! - A framework validates a model root from a `Checkpoint` in `host.Storage` without a device, then
//!   stages its parameters in `host.Dram` or loads them into `device.Dram` to run calls.
//! - A Python class holds its root as an [`InMemory`], which moves it between those memories and
//!   updates its parameters.

use crate::Error;
use crate::checkpoint::named_tensors;
use crate::tensor::Device;
use furiosa_opt_models::{self as models, Model, device, host};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::RwLockExt;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::collections::BTreeMap;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The model root `$class`, which messages call `$kind`: its own `$methods` and, as PyO3 takes those
/// of a class in one block, the ones that move and update the parameters of any root.
macro_rules! root {
    ($(#[$meta:meta])* $class:ident: $kind:literal { $($methods:tt)* }) => {
        $(#[$meta])*
        #[pyo3_stub_gen::derive::gen_stub_pyclass]
        #[pyo3::pyclass(frozen, generic, module = "furiosa_opt_models")]
        pub(crate) struct $class(
            $crate::models::InMemory<
                furiosa_opt_models::$class<furiosa_opt_models::host::Storage>,
                $crate::models::Shared<furiosa_opt_models::$class<furiosa_opt_models::host::Dram>>,
                $crate::models::Shared<furiosa_opt_models::$class<furiosa_opt_models::device::Dram>>,
            >,
        );

        #[pyo3_stub_gen::derive::gen_stub_pymethods]
        #[pyo3::pymethods]
        impl $class {
            $($methods)*

            /// Load this model's parameters from its checkpoint or host memory into the memory of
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
                self.0.to_device(py, $kind, device).map(Self)
            }

            /// Stage this model's parameters from its checkpoint, or download them from `device`,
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
                self.0.to_host(py, $kind, device).map(Self)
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
                self.0.replace(py, $kind, &updates, device).map(Self)
            }

            /// Overwrite this model's parameters in place with the tensors of `updates`, by their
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
                self.0.overwrite(py, $kind, &updates, device)
            }
        }
    };
}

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

pub(crate) mod decoder;
pub(crate) mod diffusion;
pub(crate) mod encoder;

pub(crate) use decoder::{Adapter, CausalLM, Classifier, Decoder, Quantization};
pub(crate) use diffusion::Diffusion;
pub(crate) use encoder::{Audio, Vision};

/// A value in the memory it lies in: stored, on the host, or on a device. Refusals call it a `kind`.
enum InMemory<S, H, D> {
    Storage(S),
    Host(H),
    Device(D),
}

impl<K: Clone + Send + Sync>
    InMemory<Model<K, host::Storage>, Shared<Model<K, host::Dram>>, Shared<Model<K, device::Dram>>>
{
    fn to_device(&self, py: Python<'_>, kind: &str, device: &Device) -> Result<Self, Error> {
        let placed = match self {
            Self::Storage(model) => device.with(py, |device| model.to_device(device))?,
            Self::Host(model) => device.with(py, |device| model.read().to_device(device))?,
            Self::Device(_) => {
                let refused = format!("{kind} is already in device.Dram");
                return Err(PyTypeError::new_err(refused).into());
            }
        };
        Ok(Self::Device(Shared::new(placed)))
    }

    fn to_host(&self, py: Python<'_>, kind: &str, device: Option<&Device>) -> Result<Self, Error> {
        let staged = match (self, device) {
            (Self::Storage(model), None) => py.detach(|| model.to_host())?,
            (Self::Device(model), Some(device)) => {
                device.with(py, |device| model.read().to_host(device))?
            }
            (Self::Host(_), _) => {
                let refused = format!("{kind} is already in host.Dram");
                return Err(PyTypeError::new_err(refused).into());
            }
            (Self::Storage(_), Some(_)) | (Self::Device(_), None) => {
                return Err(Device::refusal(device, kind).into());
            }
        };
        Ok(Self::Host(Shared::new(staged)))
    }

    fn replace(
        &self,
        py: Python<'_>,
        kind: &str,
        Updates(updates): &Updates,
        device: Option<&Device>,
    ) -> Result<Self, Error> {
        Ok(match (self, device) {
            (Self::Host(model), None) => {
                Self::Host(Shared::new(py.detach(|| model.read().replace(updates))?))
            }
            (Self::Device(model), Some(device)) => {
                let next = device.with(py, |device| model.read().replace(device, updates))?;
                Self::Device(Shared::new(next))
            }
            _ => return Err(self.refuse_update(kind, device).into()),
        })
    }

    fn overwrite(
        &self,
        py: Python<'_>,
        kind: &str,
        Updates(updates): &Updates,
        device: Option<&Device>,
    ) -> Result<(), Error> {
        match (self, device) {
            (Self::Host(model), None) => py.detach(|| model.write().overwrite(updates))?,
            (Self::Device(model), Some(device)) => {
                device.with(py, |device| model.write().overwrite(device, updates))?;
            }
            _ => return Err(self.refuse_update(kind, device).into()),
        }
        Ok(())
    }

    /// Why no update of this model runs with `device`.
    fn refuse_update(&self, kind: &str, device: Option<&Device>) -> PyErr {
        match self {
            Self::Storage(_) => PyTypeError::new_err(format!(
                "{kind} is in host.Storage; load it with to_host() or to_device(device) first"
            )),
            Self::Host(_) | Self::Device(_) => Device::refusal(device, kind),
        }
    }
}

impl<S, H, D> InMemory<S, Shared<H>, Shared<D>> {
    /// The value, for a thread that holds the GIL.
    fn read(&self, py: Python<'_>) -> InMemory<&S, RwLockReadGuard<'_, H>, RwLockReadGuard<'_, D>> {
        match self {
            Self::Storage(value) => InMemory::Storage(value),
            Self::Host(value) => InMemory::Host(value.read_attached(py)),
            Self::Device(value) => InMemory::Device(value.read_attached(py)),
        }
    }
}

impl<S, H, D> InMemory<S, H, D> {
    /// The value, refused unless it lies on a device.
    fn placed(&self, kind: &str) -> PyResult<&D> {
        match self {
            Self::Device(value) => Ok(value),
            Self::Storage(_) | Self::Host(_) => Err(PyTypeError::new_err(format!(
                "{kind} is not in device.Dram; call to_device(device) first"
            ))),
        }
    }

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
}

/// A value that threads read, and one at a time overwrites; a panic in one leaves it to the next.
struct Shared<M>(RwLock<M>);

impl<M> Shared<M> {
    fn new(value: M) -> Self {
        Self(RwLock::new(value))
    }

    /// The value, for a thread without the GIL.
    fn read(&self) -> RwLockReadGuard<'_, M> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// The value, for a thread that holds the GIL, which it releases while another overwrites it.
    fn read_attached(&self, py: Python<'_>) -> RwLockReadGuard<'_, M> {
        (self.0.read_py_attached(py)).unwrap_or_else(PoisonError::into_inner)
    }

    /// The value to overwrite, for a thread without the GIL.
    fn write(&self) -> RwLockWriteGuard<'_, M> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The tensors of a `replace` or `overwrite` by their checkpoint names: stored ones as they are, and
/// a snapshot of each in `host.Dram`.
struct Updates(BTreeMap<String, models::Tensor<host::Storage>>);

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

    /// A root opens its own checkpoints, and in `host.Storage` refuses calls that need parameters.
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
assert CausalLM(roots[CausalLM][0], rows=spec.rows).spec == spec
refuses(lambda: CausalLM(roots[CausalLM][0], rows=spec.rows + 1), NotImplementedError)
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
