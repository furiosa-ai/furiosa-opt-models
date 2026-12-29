//! Model roots: `Decoder`, `CausalLM`, `Classifier`, `Diffusion`, `Vision` and `Audio`, and the
//! LoRA `Adapter` a decoder root opens.
//!
//! - A framework validates a model root from a `Checkpoint` in `host.Storage` without a device, then
//!   stages its weights in `host.Dram` or loads them into `device.Dram` to run calls.
//! - A Python class holds its root in a [`ModelMemory`], which moves it between those memories and
//!   updates its weights.

use crate::Error;
use crate::checkpoint::named_tensors;
use crate::tensor::Device;
use furiosa_opt_models as models;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::collections::BTreeMap;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, TryLockError};

/// Evaluates `$use` with the value of `$tier`, whichever memory holds it, bound to `$model`; the
/// second form also binds `$held` to that memory's variant of [`Tier`].
macro_rules! each_tier {
    ($tier:expr, $model:ident => $use:expr) => {
        match $tier {
            $crate::models::Tier::Storage($model) => $use,
            $crate::models::Tier::Host($model) => $use,
            $crate::models::Tier::Device($model) => $use,
        }
    };
    ($tier:expr, $held:ident($model:ident) => $use:expr) => {
        match $tier {
            $crate::models::Tier::Storage($model) => {
                use $crate::models::Tier::Storage as $held;
                $use
            }
            $crate::models::Tier::Host($model) => {
                use $crate::models::Tier::Host as $held;
                $use
            }
            $crate::models::Tier::Device($model) => {
                use $crate::models::Tier::Device as $held;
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

/// The tensors of a `replace` or `overwrite` by their checkpoint names, all in one memory: stored
/// ones as they are, or, once one lies in `host.Dram`, a snapshot of each there.
enum Updates {
    Storage(BTreeMap<String, models::Tensor<models::host::Storage>>),
    Dram(BTreeMap<String, models::Tensor<models::host::Dram>>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for Updates {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(stored) = named_tensors(&object, |tensor| tensor.as_storage().cloned()) {
            return Ok(Self::Storage(stored));
        }
        named_tensors(&object, |tensor| Ok(tensor.snapshot(object.py())?)).map(Self::Dram)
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
enum Tier<S, H, D> {
    Storage(S),
    Host(H),
    Device(D),
}

impl<S, H, D> Tier<S, H, D> {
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

/// A root or an adapter in any memory, which another thread may overwrite outside `host.Storage`.
struct ModelMemory<S, H, D>(Tier<S, RwLock<H>, RwLock<D>>);

impl<S, H: Send + Sync, D: Send + Sync> ModelMemory<S, H, D> {
    fn stored(model: S) -> Self {
        Self(Tier::Storage(model))
    }

    /// The model, for a thread that holds the GIL: while another thread overwrites it, this one
    /// waits for it without the GIL.
    fn read(&self, py: Python<'_>) -> Tier<&S, RwLockReadGuard<'_, H>, RwLockReadGuard<'_, D>> {
        fn read<'a, M: Send + Sync>(
            model: &'a RwLock<M>,
            py: Python<'_>,
        ) -> RwLockReadGuard<'a, M> {
            loop {
                match model.try_read() {
                    Ok(model) => return model,
                    Err(TryLockError::Poisoned(model)) => return model.into_inner(),
                    Err(TryLockError::WouldBlock) => py.detach(|| drop(model.read())),
                }
            }
        }
        match &self.0 {
            Tier::Storage(model) => Tier::Storage(model),
            Tier::Host(model) => Tier::Host(read(model, py)),
            Tier::Device(model) => Tier::Device(read(model, py)),
        }
    }
}

/// The model in `model`, for a thread without the GIL.
fn shared<M>(model: &RwLock<M>) -> RwLockReadGuard<'_, M> {
    model.read().unwrap_or_else(PoisonError::into_inner)
}

/// The refusal to move a `kind` into `memory`, where it already lies.
fn already(kind: &str, memory: &str) -> Error {
    PyTypeError::new_err(format!("{kind} is already in {memory}")).into()
}

/// The refusal to update the weights of a `kind` that has loaded none.
fn unloaded(kind: &str) -> Error {
    PyTypeError::new_err(format!(
        "{kind} is in host.Storage; load it with to_host() or to_device(device) first"
    ))
    .into()
}

/// Moves each `$root` of the models crate, which messages call `$kind`, between its memories. The
/// crate types a root by its memory, so these methods are the same text for each, not one generic.
macro_rules! transfers {
    ($($root:ident: $kind:literal),+ $(,)?) => {$(
        impl
            ModelMemory<
                models::$root<models::host::Storage>,
                models::$root<models::host::Dram>,
                models::$root<models::device::Dram>,
            >
        {
            const KIND: &'static str = $kind;

            fn to_host(&self, py: Python<'_>, device: Option<&Device>) -> Result<Self, Error> {
                let host = match &self.0 {
                    Tier::Storage(model) => {
                        Device::refuse(device, Self::KIND)?;
                        py.detach(|| model.to_host())?
                    }
                    Tier::Host(_) => return Err(already(Self::KIND, "host.Dram")),
                    Tier::Device(model) => Device::require(device, Self::KIND)?
                        .run(py, |context| shared(model).to_host(&mut context.device))?,
                };
                Ok(Self(Tier::Host(RwLock::new(host))))
            }

            fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
                let placed = match &self.0 {
                    Tier::Storage(model) => {
                        device.run(py, |context| model.to_device(&mut context.device))?
                    }
                    Tier::Host(model) => {
                        device.run(py, |context| shared(model).to_device(&mut context.device))?
                    }
                    Tier::Device(_) => return Err(already(Self::KIND, "device.Dram")),
                };
                Ok(Self(Tier::Device(RwLock::new(placed))))
            }

            /// The model, refused unless it lies on a device.
            fn placed(&self) -> PyResult<&RwLock<models::$root<models::device::Dram>>> {
                self.0.placed(Self::KIND)
            }
        }
    )+};
}

/// Updates the weights of each `$root` that `transfers` moves.
macro_rules! updates {
    ($($root:ident),+ $(,)?) => {$(
        impl
            ModelMemory<
                models::$root<models::host::Storage>,
                models::$root<models::host::Dram>,
                models::$root<models::device::Dram>,
            >
        {
            fn replace(
                &self,
                py: Python<'_>,
                updates: &Updates,
                device: Option<&Device>,
            ) -> Result<Self, Error> {
                let tier = match &self.0 {
                    Tier::Storage(_) => return Err(unloaded(Self::KIND)),
                    Tier::Host(model) => {
                        Device::refuse(device, Self::KIND)?;
                        let next = py.detach(|| match updates {
                            Updates::Storage(updates) => shared(model).replace(updates),
                            Updates::Dram(updates) => shared(model).replace(updates),
                        })?;
                        Tier::Host(RwLock::new(next))
                    }
                    Tier::Device(model) => {
                        let device = Device::require(device, Self::KIND)?;
                        let next = device.run(py, |context| match updates {
                            Updates::Storage(updates) => {
                                shared(model).replace(&mut context.device, updates)
                            }
                            Updates::Dram(updates) => {
                                shared(model).replace(&mut context.device, updates)
                            }
                        })?;
                        Tier::Device(RwLock::new(next))
                    }
                };
                Ok(Self(tier))
            }

            fn overwrite(
                &self,
                py: Python<'_>,
                updates: &Updates,
                device: Option<&Device>,
            ) -> Result<(), Error> {
                match &self.0 {
                    Tier::Storage(_) => return Err(unloaded(Self::KIND)),
                    Tier::Host(model) => {
                        Device::refuse(device, Self::KIND)?;
                        py.detach(|| {
                            let mut model = model.write().unwrap_or_else(PoisonError::into_inner);
                            match updates {
                                Updates::Storage(updates) => model.overwrite(updates),
                                Updates::Dram(updates) => model.overwrite(updates),
                            }
                        })?;
                    }
                    Tier::Device(model) => {
                        Device::require(device, Self::KIND)?.run(py, |context| {
                            let mut model = model.write().unwrap_or_else(PoisonError::into_inner);
                            let device = &mut context.device;
                            match updates {
                                Updates::Storage(updates) => model.overwrite(device, updates),
                                Updates::Dram(updates) => model.overwrite(device, updates),
                            }
                        })?;
                    }
                }
                Ok(())
            }
        }
    )+};
}

transfers! {
    Adapter: "adapter",
    Audio: "audio encoder",
    CausalLM: "causal language model",
    Classifier: "sequence classifier",
    Decoder: "decoder",
    Diffusion: "diffusion pipeline",
    Vision: "vision encoder",
}

updates!(Audio, CausalLM, Classifier, Decoder, Diffusion, Vision);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint;
    use crate::tensor::memory::{device, host};

    /// A weight update is a `dict` of stored tensors, which it shares, or one with host tensors, of
    /// which it takes a snapshot; anything else is refused with `TypeError`.
    #[test]
    fn reads_updates_from_named_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = checkpoint::tests::scope(py);
            let read = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap()).extract::<Updates>()
            };
            let stored = c"{'w': Tensor.from_bytes('uint8', [2], b'ab')}";
            let Updates::Storage(updates) = read(stored).unwrap() else {
                panic!("stored tensors stay stored");
            };
            let tensor = &updates["w"];
            assert_eq!((tensor.shape(), tensor.bytes()), (&[2][..], &b"ab"[..]));
            for code in [
                c"{'w': Tensor([97, 98], dtype='uint8')}",
                c"{'w': Tensor([97, 98], dtype='uint8'), 'v': Tensor.from_bytes('uint8', [1], b'a')}",
            ] {
                let Updates::Dram(updates) = read(code).unwrap() else {
                    panic!("a host tensor is read in host memory");
                };
                let tensor = &updates["w"];
                assert_eq!(tensor.shape(), [2]);
                assert_eq!(tensor.bytes().unwrap(), b"ab");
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

    /// Each root opens the checkpoints of its own output alone and describes them in `spec`; loaded layers are a range of consecutive ones, and a root in `host.Storage`
    /// refuses every call that needs weights with `TypeError`.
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
    refuses(lambda: model(None, None, None), TypeError)
    for other, (source, _) in roots.items():
        if other is not root:
            refuses(lambda: root(source), NotImplementedError)
labelled = opened[Classifier].spec
assert labelled.num_labels == 2 and labelled == Classifier(roots[Classifier][0]).spec
assert repr(labelled).startswith(\"ClassifierSpec(architecture='Qwen3ForSequenceClassification', \")
assert repr(labelled).endswith(', num_labels=2)'), labelled
causal = roots[CausalLM][0]
for layers in (range(0, 4, 2), range(-1, 2), range(0, -1)):
    reason = 'layers are a range of consecutive layers'
    refuses(lambda: CausalLM(causal, layers=layers), ValueError, reason)
refuses(
    lambda: CausalLM(causal, layers=range(2, 4)),
    NotImplementedError,
    'layers: unsupported, every implementation loads whole',
)
spec = opened[CausalLM].spec
assert spec == CausalLM(causal).spec != opened[Decoder].spec
(cache,) = spec.cache
assert cache.layers == list(range(28))
assert repr(cache).startswith('Spec.Paged([0, 1, '), cache
assert repr(spec).startswith(\"Spec(architecture='Qwen3ForCausalLM', \"), spec
assert repr(cache) in repr(spec) and spec.rows > 0 and spec.window > 0, spec
assert cache.fit(0) == 0 and 0 < cache.fit(2**30) <= cache.capacity
assert spec.adapters.slots > 0 and spec.adapters.rank > 0
assert repr(spec.adapters) in repr(spec), spec
assert opened[Classifier].spec.adapters is None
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
    refuses(lambda: model(None, []), TypeError)
    refuses(lambda: model.replace({}), TypeError)
    refuses(lambda: model.overwrite({}), TypeError)
pipeline = Checkpoint({'model_index.json': {'_class_name': 'MiniMaxH3Pipeline'}})
refuses(lambda: Diffusion(pipeline, chips=0), ValueError)
refuses(lambda: Diffusion(pipeline, chips=1), NotImplementedError)
refuses(lambda: Diffusion(pipeline, architecture='Unknown'), ValueError)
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
