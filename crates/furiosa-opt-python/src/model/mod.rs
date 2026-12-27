//! Checkpoints, memory markers (`Storage`, `Host`, `Hbm`), and model roots
//! (`Decoder`, `CausalLM`, `Classifier`, `Diffusion`, `Vision`, `Audio`).
//!
//! A framework opens a `Checkpoint`, validates a model root in `Storage` without a device, then
//! stages weights in `Host` or loads them into `Hbm` to run calls.

use super::tensor::{Device, Tensor};
use super::{Error, Shared};
use furiosa_opt_models as models;
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::gen_stub_pyclass;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::collections::BTreeMap;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, TryLockError};

/// Evaluates `$use` with the root in `$memory`, whichever memory holds it, bound to `$model`.
macro_rules! with_model {
    ($memory:expr, $py:expr, $model:ident => $use:expr) => {
        match &$memory {
            $crate::model::ModelMemory::Storage($model) => $use,
            $crate::model::ModelMemory::Host(inner) => {
                let $model = $crate::model::read_model(inner, $py);
                $use
            }
            $crate::model::ModelMemory::Hbm { inner, .. } => {
                let $model = $crate::model::read_model(inner, $py);
                $use
            }
        }
    };
}

mod checkpoint;
mod classifier;
mod decoder;
pub(super) mod diffusion;
mod encoder;

pub(crate) use checkpoint::Checkpoint;
pub(crate) use classifier::Classifier;
pub(crate) use decoder::{CausalLM, Decoder};
pub(crate) use diffusion::Diffusion;
pub(crate) use encoder::{Audio, Vision};

/// Memory marker for checkpoints and unallocated model roots on storage.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Storage;

/// Memory marker for tensors and buffers resident in host memory.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Host;

/// Memory marker for tensors, buffers, and models resident in device HBM.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Hbm;

type Load<T> = Result<T, models::Error>;

/// The tensors of a `replace` or `overwrite`, by their checkpoint names.
type Updates = BTreeMap<String, models::Tensor<models::host::Storage>>;

/// The `delta` of a `replace` or `overwrite`: a `Checkpoint`, or a `dict` of tensors in `Storage`
/// or `Host`, whose host values are copied.
struct Delta(Updates);

impl<'a, 'py> FromPyObject<'a, 'py> for Delta {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(checkpoint) = object.cast::<Checkpoint>() {
            return Ok(Self(checkpoint.get().0.tensors.clone()));
        }
        let Ok(tensors) = object.cast::<PyDict>() else {
            return Err(PyTypeError::new_err(
                "delta must be a Checkpoint or a dict of named tensors",
            ));
        };
        tensors
            .iter()
            .map(|(name, tensor)| {
                let tensor = tensor.cast::<Tensor>()?.get().to_storage(object.py())?;
                Ok((name.extract::<String>()?, tensor))
            })
            .collect::<PyResult<_>>()
            .map(Self)
    }
}

impl PyStubType for Delta {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Checkpoint | dict[str, Tensor[Storage]] | dict[str, Tensor[Host]]")
    }
}

trait Placed {
    const KIND: &'static str;
    type Storage: Send + Sync;
    type Host: Send + Sync;
    type Hbm: Send + Sync;
    type Config;

    fn storage_config(model: &Self::Storage) -> &Self::Config;
    fn host_config(model: &Self::Host) -> &Self::Config;
    fn hbm_config(model: &Self::Hbm) -> &Self::Config;
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host>;
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host>;
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm>;
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm>;
    fn replace_host(model: &Self::Host, updates: &Updates) -> Load<Self::Host>;
    fn replace_hbm(model: &Self::Hbm, device: &mut NpuDevice, updates: &Updates)
    -> Load<Self::Hbm>;
    fn overwrite_host(model: &mut Self::Host, updates: &Updates) -> Load<()>;
    fn overwrite_hbm(model: &mut Self::Hbm, device: &mut NpuDevice, updates: &Updates) -> Load<()>;
}

enum ModelMemory<T: Placed> {
    Storage(T::Storage),
    Host(RwLock<T::Host>),
    Hbm {
        inner: RwLock<T::Hbm>,
        context: Shared,
    },
}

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
    fn memory_error(detail: &str) -> Error {
        PyTypeError::new_err(format!("{} {detail}", T::KIND)).into()
    }

    fn with_config<R>(&self, py: Python<'_>, read: impl FnOnce(&T::Config) -> R) -> R {
        match self {
            Self::Storage(model) => read(T::storage_config(model)),
            Self::Host(inner) => read(T::host_config(&read_model(inner, py))),
            Self::Hbm { inner, .. } => read(T::hbm_config(&read_model(inner, py))),
        }
    }

    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        let host = match self {
            Self::Storage(model) => py.detach(|| T::storage_to_host(model))?,
            Self::Host(_) => return Err(Self::memory_error("is already in Host")),
            Self::Hbm { inner, context } => py.detach(|| {
                let model = inner.read().unwrap_or_else(PoisonError::into_inner);
                let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
                T::hbm_to_host(&model, &mut shared.device)
            })?,
        };
        Ok(Self::Host(RwLock::new(host)))
    }

    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        let inner = match self {
            Self::Storage(model) => py.detach(|| {
                let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
                T::storage_to_hbm(model, &mut context.device)
            })?,
            Self::Host(model) => py.detach(|| {
                let model = model.read().unwrap_or_else(PoisonError::into_inner);
                let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
                T::host_to_hbm(&model, &mut context.device)
            })?,
            Self::Hbm { .. } => return Err(Self::memory_error("is already in HBM")),
        };
        Ok(Self::Hbm {
            inner: RwLock::new(inner),
            context: device.shared.clone(),
        })
    }

    fn replace(&self, py: Python<'_>, delta: &Delta) -> Result<Self, Error> {
        match self {
            Self::Storage(_) => Err(Self::memory_error(
                "is in Storage; load to Host or HBM first",
            )),
            Self::Host(model) => {
                let replaced = py.detach(|| {
                    let model = model.read().unwrap_or_else(PoisonError::into_inner);
                    T::replace_host(&model, &delta.0)
                })?;
                Ok(Self::Host(RwLock::new(replaced)))
            }
            Self::Hbm { inner, context } => {
                let replaced = py.detach(|| {
                    let model = inner.read().unwrap_or_else(PoisonError::into_inner);
                    let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
                    T::replace_hbm(&model, &mut shared.device, &delta.0)
                })?;
                Ok(Self::Hbm {
                    inner: RwLock::new(replaced),
                    context: context.clone(),
                })
            }
        }
    }

    fn overwrite(&self, py: Python<'_>, delta: &Delta) -> Result<(), Error> {
        match self {
            Self::Storage(_) => Err(Self::memory_error(
                "is in Storage; load to Host or HBM first",
            )),
            Self::Host(model) => {
                py.detach(|| {
                    let mut model = model.write().unwrap_or_else(PoisonError::into_inner);
                    T::overwrite_host(&mut model, &delta.0)
                })?;
                Ok(())
            }
            Self::Hbm { inner, context } => {
                py.detach(|| {
                    let mut model = inner.write().unwrap_or_else(PoisonError::into_inner);
                    let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
                    T::overwrite_hbm(&mut model, &mut shared.device, &delta.0)
                })?;
                Ok(())
            }
        }
    }

    fn hbm(&self) -> Result<(&RwLock<T::Hbm>, &Shared), Error> {
        match self {
            Self::Hbm { inner, context } => Ok((inner, context)),
            Self::Storage(_) | Self::Host(_) => Err(Self::memory_error(
                "is not in HBM; call to_hbm(device) first",
            )),
        }
    }
}

macro_rules! impl_placed {
    ($name:ident, $($root:ident)::+, $kind:literal, $config:ty) => {
        struct $name;

        impl Placed for $name {
            const KIND: &'static str = $kind;
            type Storage = $($root)::+<models::host::Storage>;
            type Host = $($root)::+<models::host::Dram>;
            type Hbm = $($root)::+<models::device::Dram>;
            type Config = $config;

            fn storage_config(model: &Self::Storage) -> &Self::Config {
                model.spec()
            }
            fn host_config(model: &Self::Host) -> &Self::Config {
                model.spec()
            }
            fn hbm_config(model: &Self::Hbm) -> &Self::Config {
                model.spec()
            }
            fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
                model.to_host()
            }
            fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host> {
                model.to_host(device)
            }
            fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm> {
                model.to_device(device)
            }
            fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm> {
                model.to_device(device)
            }
            fn replace_host(model: &Self::Host, updates: &Updates) -> Load<Self::Host> {
                model.replace(updates)
            }
            fn replace_hbm(
                model: &Self::Hbm,
                device: &mut NpuDevice,
                updates: &Updates,
            ) -> Load<Self::Hbm> {
                model.replace(device, updates)
            }
            fn overwrite_host(model: &mut Self::Host, updates: &Updates) -> Load<()> {
                model.overwrite(updates)
            }
            fn overwrite_hbm(
                model: &mut Self::Hbm,
                device: &mut NpuDevice,
                updates: &Updates,
            ) -> Load<()> {
                model.overwrite(device, updates)
            }
        }
    };
}

impl_placed!(
    DecoderModel,
    decoder::AnyDecoder,
    "decoder",
    models::decoder::Spec
);
impl_placed!(
    CausalModel,
    models::CausalLM,
    "causal language model",
    models::decoder::Spec
);
impl_placed!(
    ClassifierModel,
    models::Classifier,
    "sequence classifier",
    models::decoder::Spec
);
impl_placed!(
    VisionModel,
    models::Vision,
    "vision encoder",
    models::encoder::Spec
);
impl_placed!(
    AudioModel,
    models::Audio,
    "audio encoder",
    models::encoder::Spec
);

#[cfg(test)]
mod tests {
    use super::*;

    /// A weight update reads a `Checkpoint`, or a `dict` of `Storage` or `Host` tensors by name,
    /// and refuses anything else with `TypeError`.
    #[test]
    fn reads_updates_from_a_checkpoint_or_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            let classes = [
                ("Checkpoint", py.get_type::<Checkpoint>()),
                ("Tensor", py.get_type::<Tensor>()),
            ];
            for (name, class) in classes {
                scope.set_item(name, class).unwrap();
            }
            let read = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap())
                    .extract::<Delta>()
                    .map(|Delta(updates)| updates)
            };
            for code in [
                c"Checkpoint.from_tensors({'w': Tensor.from_bytes('uint8', [2], b'ab')})",
                c"{'w': Tensor.from_bytes('uint8', [2], b'ab')}",
                c"{'w': Tensor([97, 98], dtype='uint8')}",
            ] {
                let updates = read(code).unwrap();
                assert_eq!(updates.len(), 1, "{code:?}");
                let tensor = &updates["w"];
                assert_eq!((tensor.shape(), tensor.bytes()), (&[2][..], &b"ab"[..]));
            }
            for refused in [c"1", c"{'w': 1}", c"{1: Tensor([1])}"] {
                let error = read(refused).unwrap_err();
                assert!(error.is_instance_of::<PyTypeError>(py), "{refused:?}");
            }
        });
    }

    /// A config that Python's `json` writes with a `NaN` is refused with `ValueError` and where it
    /// stops parsing, loaded layers are a range of consecutive ones, `Checkpoint` exposes `keys`,
    /// `__getitem__`, and `from_tensors`, and `Storage` models refuse `replace`, `overwrite`,
    /// and `forward` with `TypeError`. `Decoder.open` opens a model of every output, and its cache
    /// spec compares and prints by content.
    #[test]
    fn refuses_configs_and_layers_it_cannot_read() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            let classes = [
                ("Storage", py.get_type::<Storage>()),
                ("Host", py.get_type::<Host>()),
                ("Hbm", py.get_type::<Hbm>()),
                ("Checkpoint", py.get_type::<Checkpoint>()),
                ("Decoder", py.get_type::<Decoder>()),
                ("CausalLM", py.get_type::<CausalLM>()),
                ("Classifier", py.get_type::<Classifier>()),
                ("Diffusion", py.get_type::<Diffusion>()),
                ("Vision", py.get_type::<Vision>()),
                ("Audio", py.get_type::<Audio>()),
            ];
            for (name, class) in classes {
                scope.set_item(name, class).unwrap();
            }
            let code = c"
assert Decoder[Storage].__origin__ is Decoder
assert Decoder[Host].__origin__ is Decoder
assert CausalLM[Host].__origin__ is CausalLM
assert CausalLM[Hbm].__origin__ is CausalLM
assert Classifier[Storage].__origin__ is Classifier
assert Classifier[Host].__origin__ is Classifier
assert Diffusion[Storage].__origin__ is Diffusion
assert Diffusion[Host].__origin__ is Diffusion
assert Diffusion[Hbm].__origin__ is Diffusion
assert Vision[Host].__origin__ is Vision
assert Audio[Storage].__origin__ is Audio
qwen3 = {
    'architectures': ['Qwen3ForCausalLM'],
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
checkpoint = Checkpoint('.', qwen3)
scorer = Checkpoint('.', {**qwen3, 'architectures': ['Qwen3ForSequenceClassification']})
assert isinstance(checkpoint.keys(), list)
try:
    checkpoint['__missing__']
except KeyError:
    pass
else:
    raise AssertionError('missing tensor must raise KeyError')
cases = (
    (lambda: Checkpoint('.', {'a': float('nan')}), 'config: expected value at line 1 column 7'),
    (lambda: Decoder.open(checkpoint, layers=range(0, 4, 2)), 'layers are a range of consecutive layers'),
    (lambda: Decoder.open(checkpoint, layers=range(-1, 2)), 'layers are a range of consecutive layers'),
    (lambda: Decoder.open(checkpoint, layers=range(0, -1)), 'layers are a range of consecutive layers'),
)
for refused, reason in cases:
    try:
        refused()
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(reason)
model = Decoder.open(checkpoint)
assert model.architecture == 'Qwen3ForCausalLM'
causal = CausalLM.open(checkpoint)
assert causal.architecture == 'Qwen3ForCausalLM'
spec = model.cache
assert spec == causal.cache and spec.pools == causal.cache.pools
assert repr(spec) == f'CacheSpec(pools={spec.pools}, groups={spec.groups})', spec
assert spec.blocks(0) == 0 and 0 < spec.blocks(2**30) <= spec.capacity
classifier = Classifier.open(scorer)
assert classifier.architecture == 'Qwen3ForSequenceClassification'
base = Decoder.open(Checkpoint('.', {**qwen3, 'architectures': ['Qwen3Model']}))
assert base.architecture == 'Qwen3Model'
assert (base.num_labels, model.num_labels, Decoder.open(scorer).num_labels) == (None, None, 2)
for root in (base, model, causal):
    assert root.adapters is not None, root.architecture
assert classifier.adapters is None
try:
    Classifier.open(checkpoint)
except NotImplementedError:
    pass
else:
    raise AssertionError('causal checkpoint must be refused by Classifier.open')
try:
    Decoder.open(checkpoint, layers=range(2, 4))
except NotImplementedError as error:
    assert str(error) == 'layers: unsupported, every implementation loads whole', error
else:
    raise AssertionError('partial layer loading must be refused as unsupported')
for call, expected in (
    (lambda: model.replace(checkpoint), 'decoder is in Storage; load to Host or HBM first'),
    (lambda: model.overwrite(checkpoint), 'decoder is in Storage; load to Host or HBM first'),
    (lambda: causal.replace(checkpoint), 'causal language model is in Storage; load to Host or HBM first'),
    (lambda: causal.overwrite(checkpoint), 'causal language model is in Storage; load to Host or HBM first'),
    (lambda: classifier.replace(scorer), 'sequence classifier is in Storage; load to Host or HBM first'),
    (lambda: classifier.overwrite(scorer), 'sequence classifier is in Storage; load to Host or HBM first'),
):
    try:
        call()
    except TypeError as error:
        assert str(error) == expected, error
    else:
        raise AssertionError(expected)
media = Checkpoint('.', {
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
})
vision = Vision.open(media)
assert (vision.input_width, vision.output_width, vision.chips) == (6912, 3840, 1)
audio = Audio.open(media)
assert (audio.input_width, audio.output_width, audio.chips) == (640, 3840, 1)
for call in (
    lambda: model(None, None),
    lambda: causal(None, None),
    lambda: classifier(None, None),
    lambda: vision([]),
    lambda: vision.replace(media),
    lambda: vision.overwrite(media),
    lambda: audio([]),
    lambda: audio.replace(media),
    lambda: audio.overwrite(media),
):
    try:
        call()
    except TypeError:
        pass
    else:
        raise AssertionError('Storage model call must raise TypeError')
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
