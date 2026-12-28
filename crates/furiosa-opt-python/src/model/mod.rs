//! Model roots: `Decoder`, `CausalLM`, `Classifier`, `Diffusion`, `Vision` and `Audio`, and the
//! LoRA `Adapter` a decoder root opens.
//!
//! A framework validates a model root from a `Checkpoint` in `host.Storage` without a device, then
//! stages its weights in `host.Dram` or loads them into `device.Dram` to run calls.

use super::Error;
use super::tensor::{Device, Tensor};
use furiosa_opt_models as models;
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::collections::BTreeMap;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, TryLockError};

/// Evaluates `$use` with the root in `$memory`, whichever memory holds it, bound to `$model`.
macro_rules! with_model {
    ($memory:expr, $py:expr, $model:ident => $use:expr) => {
        match &$memory.0 {
            $crate::model::Tier::Storage($model) => $use,
            $crate::model::Tier::Host(inner) => {
                let $model = $crate::model::read_model(inner, $py);
                $use
            }
            $crate::model::Tier::Device(inner) => {
                let $model = $crate::model::read_model(inner, $py);
                $use
            }
        }
    };
}

mod adapter;
pub(super) mod checkpoint;
mod classifier;
mod decoder;
pub(super) mod diffusion;
mod encoder;

pub(crate) use adapter::Adapter;
pub(crate) use checkpoint::Checkpoint;
pub(crate) use classifier::Classifier;
pub(crate) use decoder::{CausalLM, Decoder, Quantization};
pub(crate) use diffusion::Diffusion;
pub(crate) use encoder::{Audio, Vision};

type Load<T> = Result<T, models::Error>;

type Stored = models::Tensor<models::host::Storage>;

/// The tensors of a `replace` or `overwrite`, by their checkpoint names.
type Updates = BTreeMap<String, Stored>;

/// The tensors of the `dict` `tensors` by name, each as `read` stores it.
fn named_tensors(
    tensors: &Bound<'_, PyAny>,
    read: impl Fn(&Tensor) -> PyResult<Stored>,
) -> PyResult<BTreeMap<String, Stored>> {
    tensors
        .cast::<PyDict>()?
        .iter()
        .map(|(name, tensor)| {
            let tensor = read(tensor.cast::<Tensor>()?.get())?;
            Ok((name.extract::<String>()?, tensor))
        })
        .collect()
}

/// The device and tensors of a `replace` or `overwrite`: `(device, updates)` for a root in
/// `device.Dram`, and `(updates)` for one in `host.Dram`. Host values are copied.
fn update_operands<'py>(
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Option<Bound<'py, Device>>, Updates)> {
    let mut device: Option<Bound<'py, PyAny>> = None;
    let mut updates: Option<Bound<'py, PyAny>> = None;
    match args.len() {
        0 => {}
        1 => device = Some(args.get_item(0)?),
        2 => {
            device = Some(args.get_item(0)?);
            updates = Some(args.get_item(1)?);
        }
        n => {
            return Err(PyTypeError::new_err(format!(
                "expected at most 2 positional arguments, got {n}"
            )));
        }
    }
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            let name = key.extract::<String>()?;
            match name.as_str() {
                "device" => {
                    if device.is_some() {
                        return Err(PyTypeError::new_err(
                            "got multiple values for argument 'device'",
                        ));
                    }
                    device = Some(value);
                }
                "updates" => {
                    if updates.is_some() {
                        return Err(PyTypeError::new_err(
                            "got multiple values for argument 'updates'",
                        ));
                    }
                    updates = Some(value);
                }
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "unexpected keyword argument '{name}'"
                    )));
                }
            }
        }
    }
    let device = device.filter(|value| !value.is_none());
    let updates = updates.filter(|value| !value.is_none());
    let (device, updates) = match (device, updates) {
        (Some(updates), None) if args.len() == 1 => (None, updates),
        (device, Some(updates)) => (device, updates),
        (Some(_), None) | (None, None) => return Err(PyTypeError::new_err("updates are required")),
    };
    let device = device.map(Bound::cast_into::<Device>).transpose()?;
    let updates = named_tensors(&updates, |tensor| tensor.to_storage(updates.py()))?;
    Ok((device, updates))
}

/// A value in the memory it lies in: stored, on the host, or on a device.
enum Tier<S, H, D> {
    Storage(S),
    Host(H),
    Device(D),
}

impl<S: Sync, H: Send + Sync, D: Send + Sync> Tier<S, H, D> {
    fn to_host(
        &self,
        py: Python<'_>,
        device: Option<&Device>,
        kind: &str,
        stage: impl FnOnce(&S) -> Load<H> + Send,
        download: impl FnOnce(&D, &mut NpuDevice) -> Load<H> + Send,
    ) -> Result<Self, Error> {
        let host = match self {
            Self::Storage(value) => {
                Device::refuse(device, kind)?;
                py.detach(|| stage(value))?
            }
            Self::Host(_) => {
                return Err(PyTypeError::new_err(format!("{kind} is already in host.Dram")).into());
            }
            Self::Device(value) => {
                let device = Device::require(device, kind)?;
                device.run(py, |context| download(value, &mut context.device))?
            }
        };
        Ok(Self::Host(host))
    }

    fn to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        kind: &str,
        load: impl FnOnce(&S, &mut NpuDevice) -> Load<D> + Send,
        upload: impl FnOnce(&H, &mut NpuDevice) -> Load<D> + Send,
    ) -> Result<Self, Error> {
        let placed = match self {
            Self::Storage(value) => device.run(py, |context| load(value, &mut context.device))?,
            Self::Host(value) => device.run(py, |context| upload(value, &mut context.device))?,
            Self::Device(_) => {
                let reason = format!("{kind} is already in device.Dram");
                return Err(PyTypeError::new_err(reason).into());
            }
        };
        Ok(Self::Device(placed))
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

trait Placed {
    const KIND: &'static str;
    type Storage: Send + Sync;
    type Host: Send + Sync;
    type Device: Send + Sync;

    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host>;
    fn device_to_host(model: &Self::Device, device: &mut NpuDevice) -> Load<Self::Host>;
    fn storage_to_device(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Device>;
    fn host_to_device(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Device>;
    fn replace_host(model: &Self::Host, updates: &Updates) -> Load<Self::Host>;
    fn replace_device(
        model: &Self::Device,
        device: &mut NpuDevice,
        updates: &Updates,
    ) -> Load<Self::Device>;
    fn overwrite_host(model: &mut Self::Host, updates: &Updates) -> Load<()>;
    fn overwrite_device(
        model: &mut Self::Device,
        device: &mut NpuDevice,
        updates: &Updates,
    ) -> Load<()>;
}

/// A root in any memory, which another thread may overwrite outside `host.Storage`.
struct ModelMemory<T: Placed>(Tier<T::Storage, RwLock<T::Host>, RwLock<T::Device>>);

/// The model in `inner`, for a thread that holds the GIL: while another thread overwrites the
/// model, this one waits for it without the GIL.
fn read_model<'a, M: Send + Sync>(inner: &'a RwLock<M>, py: Python<'_>) -> RwLockReadGuard<'a, M> {
    loop {
        match inner.try_read() {
            Ok(model) => return model,
            Err(TryLockError::Poisoned(model)) => return model.into_inner(),
            Err(TryLockError::WouldBlock) => py.detach(|| drop(inner.read())),
        }
    }
}

impl<T: Placed> ModelMemory<T> {
    fn stored(model: T::Storage) -> Self {
        Self(Tier::Storage(model))
    }

    fn to_host(&self, py: Python<'_>, device: Option<&Device>) -> Result<Self, Error> {
        let tier = self.0.to_host(
            py,
            device,
            T::KIND,
            |model| T::storage_to_host(model).map(RwLock::new),
            |model, device| {
                let model = model.read().unwrap_or_else(PoisonError::into_inner);
                T::device_to_host(&model, device).map(RwLock::new)
            },
        )?;
        Ok(Self(tier))
    }

    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        let tier = self.0.to_device(
            py,
            device,
            T::KIND,
            |model, device| T::storage_to_device(model, device).map(RwLock::new),
            |model, device| {
                let model = model.read().unwrap_or_else(PoisonError::into_inner);
                T::host_to_device(&model, device).map(RwLock::new)
            },
        )?;
        Ok(Self(tier))
    }

    fn replace(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<Self, Error> {
        let (device, updates) = update_operands(args, kwargs)?;
        let device = device.as_ref().map(Bound::get);
        let tier = match &self.0 {
            Tier::Storage(_) => return Err(Self::unloaded()),
            Tier::Host(model) => {
                Device::refuse(device, T::KIND)?;
                Tier::Host(RwLock::new(py.detach(|| {
                    let model = model.read().unwrap_or_else(PoisonError::into_inner);
                    T::replace_host(&model, &updates)
                })?))
            }
            Tier::Device(model) => {
                let device = Device::require(device, T::KIND)?;
                Tier::Device(RwLock::new(device.run(py, |context| {
                    let model = model.read().unwrap_or_else(PoisonError::into_inner);
                    T::replace_device(&model, &mut context.device, &updates)
                })?))
            }
        };
        Ok(Self(tier))
    }

    fn overwrite(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<(), Error> {
        let (device, updates) = update_operands(args, kwargs)?;
        let device = device.as_ref().map(Bound::get);
        match &self.0 {
            Tier::Storage(_) => return Err(Self::unloaded()),
            Tier::Host(model) => {
                Device::refuse(device, T::KIND)?;
                py.detach(|| {
                    let mut model = model.write().unwrap_or_else(PoisonError::into_inner);
                    T::overwrite_host(&mut model, &updates)
                })?;
            }
            Tier::Device(model) => {
                let device = Device::require(device, T::KIND)?;
                device.run(py, |context| {
                    let mut model = model.write().unwrap_or_else(PoisonError::into_inner);
                    T::overwrite_device(&mut model, &mut context.device, &updates)
                })?;
            }
        }
        Ok(())
    }

    fn placed(&self) -> PyResult<&RwLock<T::Device>> {
        self.0.placed(T::KIND)
    }

    fn unloaded() -> Error {
        let kind = T::KIND;
        PyTypeError::new_err(format!(
            "{kind} is in host.Storage; load it with to_host() or to_device(device) first"
        ))
        .into()
    }
}

macro_rules! impl_placed {
    ($name:ident, $root:ident, $kind:literal) => {
        struct $name;

        impl Placed for $name {
            const KIND: &'static str = $kind;
            type Storage = models::$root<models::host::Storage>;
            type Host = models::$root<models::host::Dram>;
            type Device = models::$root<models::device::Dram>;

            fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
                model.to_host()
            }
            fn device_to_host(model: &Self::Device, device: &mut NpuDevice) -> Load<Self::Host> {
                model.to_host(device)
            }
            fn storage_to_device(
                model: &Self::Storage,
                device: &mut NpuDevice,
            ) -> Load<Self::Device> {
                model.to_device(device)
            }
            fn host_to_device(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Device> {
                model.to_device(device)
            }
            fn replace_host(model: &Self::Host, updates: &Updates) -> Load<Self::Host> {
                model.replace(updates)
            }
            fn replace_device(
                model: &Self::Device,
                device: &mut NpuDevice,
                updates: &Updates,
            ) -> Load<Self::Device> {
                model.replace(device, updates)
            }
            fn overwrite_host(model: &mut Self::Host, updates: &Updates) -> Load<()> {
                model.overwrite(updates)
            }
            fn overwrite_device(
                model: &mut Self::Device,
                device: &mut NpuDevice,
                updates: &Updates,
            ) -> Load<()> {
                model.overwrite(device, updates)
            }
        }
    };
}

impl_placed!(DecoderModel, Decoder, "decoder");
impl_placed!(CausalModel, CausalLM, "causal language model");
impl_placed!(ClassifierModel, Classifier, "sequence classifier");
impl_placed!(VisionModel, Vision, "vision encoder");
impl_placed!(AudioModel, Audio, "audio encoder");
impl_placed!(DiffusionModel, Diffusion, "diffusion pipeline");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{device, host};

    /// A weight update reads a `dict` of stored or host tensors by name, after the device when it
    /// is given one, and refuses anything else with `TypeError`.
    #[test]
    fn reads_updates_from_named_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = checkpoint::tests::scope(py);
            let eval = |code| py.eval(code, Some(&scope), None).unwrap();
            let empty = PyTuple::empty(py);
            for code in [
                c"{'w': Tensor.from_bytes('uint8', [2], b'ab')}",
                c"{'w': Tensor([97, 98], dtype='uint8')}",
            ] {
                let named = eval(code);
                let positional = PyTuple::new(py, [&named]).unwrap();
                let keyword = PyDict::new(py);
                keyword.set_item("updates", &named).unwrap();
                for (args, kwargs) in [(&positional, None), (&empty, Some(&keyword))] {
                    let (device, updates) = update_operands(args, kwargs).unwrap();
                    assert!(device.is_none());
                    assert_eq!(updates.len(), 1, "{code:?}");
                    let tensor = &updates["w"];
                    assert_eq!((tensor.shape(), tensor.bytes()), (&[2][..], &b"ab"[..]));
                }
            }
            let named = eval(c"{'w': Tensor([1])}");
            for refused in [
                c"1",
                c"{'w': 1}",
                c"{1: Tensor([1])}",
                c"Checkpoint({}, {'w': Tensor([1])})",
            ] {
                let refused = eval(refused);
                let one = PyTuple::new(py, [&refused]).unwrap();
                let two = PyTuple::new(py, [&refused, &named]).unwrap();
                let keyword = PyDict::new(py);
                keyword.set_item("updates", &refused).unwrap();
                for (args, kwargs) in [(&one, None), (&empty, Some(&keyword)), (&two, None)] {
                    let error = update_operands(args, kwargs).err().unwrap();
                    assert!(error.is_instance_of::<PyTypeError>(py), "{refused:?}");
                }
            }
            let error = update_operands(&empty, None).err().unwrap();
            assert_eq!(error.value(py).to_string(), "updates are required");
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
assert repr(cache).startswith('Spec.paged([0, 1, '), cache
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
