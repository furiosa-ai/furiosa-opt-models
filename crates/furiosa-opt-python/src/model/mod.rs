//! Checkpoints, memory markers (`Storage`, `Host`, `Hbm`), and model roots
//! (`Decoder`, `CausalLM`, `Classifier`, `Diffusion`, `Vision`, `Audio`).
//!
//! A framework opens a `Checkpoint`, validates a model root in `Storage` without a device, then
//! stages weights in `Host` or loads them into `Hbm` to run calls.

use super::decoder::{self, AdapterSpec, Batch, Cache, CacheSpec, Output};
use super::encoder::{Clip, Image};
use super::tensor::{Device, Element, Tensor};
use super::{Context, Error, Shared};
use furiosa_opt_models as models;
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{PoisonError, RwLock};

pub(super) mod diffusion;
pub(crate) use diffusion::Diffusion;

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

/// The tensors of a checkpoint directory, mapped or read into host memory, and the config of its
/// model.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Checkpoint(pub(super) models::Checkpoint);

#[gen_stub_pymethods]
#[pymethods]
impl Checkpoint {
    /// Map the checkpoint's indexed weights and configuration at `path`, including pipeline
    /// components, with `config` as the model's config when it is given.
    ///
    /// Raises:
    ///     ValueError: The config or a file is malformed, or two files hold one tensor.
    ///     OSError: A file cannot be read.
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        #[gen_stub(override_type(type_repr = "dict[str, typing.Any] | None", imports = ("typing",)))]
        config: Option<&Bound<'_, PyAny>>,
    ) -> Result<Self, Error> {
        // Python's `json` spells an infinite float as a bare `Infinity`, as the reader expects.
        let config = match config {
            Some(config) => {
                let text: String = py
                    .import("json")?
                    .call_method1("dumps", (config,))?
                    .extract()?;
                let parsed = models::Checkpoint::parse_config(text.as_bytes());
                Some(parsed.map_err(|error| PyValueError::new_err(format!("config: {error}")))?)
            }
            None => None,
        };
        Ok(Self(py.detach(|| models::Checkpoint::new(path, config))?))
    }

    /// Build an in-memory checkpoint from named `Tensor[Storage]` entries, with no config.
    ///
    /// Raises:
    ///     TypeError: A key is not `str` or a value is not `Tensor[Storage]`.
    #[staticmethod]
    fn from_tensors(
        #[gen_stub(override_type(type_repr = "dict[str, Tensor[Storage]]"))] tensors: &Bound<
            '_,
            PyDict,
        >,
    ) -> Result<Self, Error> {
        let map = tensors
            .iter()
            .map(|(name, tensor)| {
                let name = name.extract::<String>()?;
                let tensor = tensor.cast::<Tensor>()?.get().as_storage()?.clone();
                Ok((name, tensor))
            })
            .collect::<PyResult<BTreeMap<_, _>>>()?;
        Ok(Self(models::Checkpoint::from_tensors(map)))
    }

    /// This checkpoint with every tensor copied into host memory, where neither the page cache's
    /// eviction nor a later change to its files reaches them.
    fn read(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.read()))
    }

    /// Tensor names in the checkpoint, in order.
    fn keys(&self) -> Vec<String> {
        self.0.names()
    }

    /// Stored tensor named `name`.
    ///
    /// Raises:
    ///     KeyError: `name` is not present in the checkpoint.
    #[gen_stub(override_return_type(type_repr = "Tensor[Storage]"))]
    fn __getitem__(&self, name: &str) -> PyResult<Tensor> {
        self.0
            .tensor(name)
            .map(Tensor::from_storage)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
}

type Load<T> = Result<T, models::LoadError>;

trait Placed {
    const KIND: &'static str;
    type Storage: Send + Sync;
    type Host: Send + Sync;
    type Hbm: Send + Sync;
    type Meta;

    fn storage_meta(model: &Self::Storage) -> Self::Meta;
    fn host_meta(model: &Self::Host) -> Self::Meta;
    fn hbm_meta(model: &Self::Hbm) -> Self::Meta;
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host>;
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host>;
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm>;
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm>;
    fn replace_host(model: &Self::Host, delta: &models::Checkpoint) -> Load<Self::Host>;
    fn replace_hbm(
        model: &Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<Self::Hbm>;
    fn overwrite_host(model: &mut Self::Host, delta: &models::Checkpoint) -> Load<()>;
    fn overwrite_hbm(
        model: &mut Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<()>;
}

enum ModelMemory<T: Placed> {
    Storage(T::Storage),
    Host(RwLock<T::Host>),
    Hbm {
        inner: RwLock<T::Hbm>,
        context: Shared,
    },
}

impl<T: Placed> ModelMemory<T> {
    fn memory_error(detail: &str) -> Error {
        PyTypeError::new_err(format!("{} {detail}", T::KIND)).into()
    }

    fn meta(&self) -> T::Meta {
        match self {
            Self::Storage(model) => T::storage_meta(model),
            Self::Host(inner) => {
                T::host_meta(&inner.read().unwrap_or_else(PoisonError::into_inner))
            }
            Self::Hbm { inner, .. } => {
                T::hbm_meta(&inner.read().unwrap_or_else(PoisonError::into_inner))
            }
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

    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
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

    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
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

struct DecoderMeta {
    architecture: &'static str,
    size: &'static str,
    precision: Element,
    chips: usize,
    kv_cache: Element,
    cache: CacheSpec,
    window: usize,
    rows: usize,
    prompt_slots: Option<usize>,
    output: Output,
    num_labels: Option<usize>,
    adapters: Option<AdapterSpec>,
}

impl DecoderMeta {
    fn of<M>(model: &models::Decoder<M>) -> Self {
        let config = model.config();
        Self {
            architecture: config.architecture,
            size: config.size,
            precision: Element(config.precision),
            chips: config.chips,
            kv_cache: Element(config.kv_cache),
            cache: CacheSpec::of(model),
            window: config.limits.window,
            rows: config.limits.rows,
            prompt_slots: config.limits.prompt_slots,
            output: config.output.into(),
            num_labels: config.num_labels,
            adapters: AdapterSpec::of(model),
        }
    }
}

struct DecoderModel;

impl Placed for DecoderModel {
    const KIND: &'static str = "decoder";
    type Storage = models::Decoder<models::Storage>;
    type Host = models::Decoder<models::Host>;
    type Hbm = models::Decoder<models::Hbm>;
    type Meta = DecoderMeta;

    fn storage_meta(model: &Self::Storage) -> Self::Meta {
        DecoderMeta::of(model)
    }
    fn host_meta(model: &Self::Host) -> Self::Meta {
        DecoderMeta::of(model)
    }
    fn hbm_meta(model: &Self::Hbm) -> Self::Meta {
        DecoderMeta::of(model)
    }
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
        model.to_host()
    }
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host> {
        model.to_host(device)
    }
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn replace_host(model: &Self::Host, delta: &models::Checkpoint) -> Load<Self::Host> {
        model.replace(delta)
    }
    fn replace_hbm(
        model: &Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<Self::Hbm> {
        model.replace(device, delta)
    }
    fn overwrite_host(model: &mut Self::Host, delta: &models::Checkpoint) -> Load<()> {
        model.overwrite(delta)
    }
    fn overwrite_hbm(
        model: &mut Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<()> {
        model.overwrite(device, delta)
    }
}

struct CausalModel;

impl Placed for CausalModel {
    const KIND: &'static str = "causal language model";
    type Storage = models::CausalLM<models::Storage>;
    type Host = models::CausalLM<models::Host>;
    type Hbm = models::CausalLM<models::Hbm>;
    type Meta = DecoderMeta;

    fn storage_meta(model: &Self::Storage) -> Self::Meta {
        DecoderMeta::of(model.model())
    }
    fn host_meta(model: &Self::Host) -> Self::Meta {
        DecoderMeta::of(model.model())
    }
    fn hbm_meta(model: &Self::Hbm) -> Self::Meta {
        DecoderMeta::of(model.model())
    }
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
        model.to_host()
    }
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host> {
        model.to_host(device)
    }
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn replace_host(model: &Self::Host, delta: &models::Checkpoint) -> Load<Self::Host> {
        model.replace(delta)
    }
    fn replace_hbm(
        model: &Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<Self::Hbm> {
        model.replace(device, delta)
    }
    fn overwrite_host(model: &mut Self::Host, delta: &models::Checkpoint) -> Load<()> {
        model.overwrite(delta)
    }
    fn overwrite_hbm(
        model: &mut Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<()> {
        model.overwrite(device, delta)
    }
}

struct ClassifierModel;

impl Placed for ClassifierModel {
    const KIND: &'static str = "sequence classifier";
    type Storage = models::Classifier<models::Storage>;
    type Host = models::Classifier<models::Host>;
    type Hbm = models::Classifier<models::Hbm>;
    type Meta = DecoderMeta;

    fn storage_meta(model: &Self::Storage) -> Self::Meta {
        DecoderMeta::of(model.model())
    }
    fn host_meta(model: &Self::Host) -> Self::Meta {
        DecoderMeta::of(model.model())
    }
    fn hbm_meta(model: &Self::Hbm) -> Self::Meta {
        DecoderMeta::of(model.model())
    }
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
        model.to_host()
    }
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host> {
        model.to_host(device)
    }
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn replace_host(model: &Self::Host, delta: &models::Checkpoint) -> Load<Self::Host> {
        model.replace(delta)
    }
    fn replace_hbm(
        model: &Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<Self::Hbm> {
        model.replace(device, delta)
    }
    fn overwrite_host(model: &mut Self::Host, delta: &models::Checkpoint) -> Load<()> {
        model.overwrite(delta)
    }
    fn overwrite_hbm(
        model: &mut Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<()> {
        model.overwrite(device, delta)
    }
}

struct VisionModel;

impl Placed for VisionModel {
    const KIND: &'static str = "vision encoder";
    type Storage = models::Vision<models::Storage>;
    type Host = models::Vision<models::Host>;
    type Hbm = models::Vision<models::Hbm>;
    type Meta = models::encoder::Config;

    fn storage_meta(model: &Self::Storage) -> Self::Meta {
        *model.config()
    }
    fn host_meta(model: &Self::Host) -> Self::Meta {
        *model.config()
    }
    fn hbm_meta(model: &Self::Hbm) -> Self::Meta {
        *model.config()
    }
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
        model.to_host()
    }
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host> {
        model.to_host(device)
    }
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn replace_host(model: &Self::Host, delta: &models::Checkpoint) -> Load<Self::Host> {
        model.replace(delta)
    }
    fn replace_hbm(
        model: &Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<Self::Hbm> {
        model.replace(device, delta)
    }
    fn overwrite_host(model: &mut Self::Host, delta: &models::Checkpoint) -> Load<()> {
        model.overwrite(delta)
    }
    fn overwrite_hbm(
        model: &mut Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<()> {
        model.overwrite(device, delta)
    }
}

struct AudioModel;

impl Placed for AudioModel {
    const KIND: &'static str = "audio encoder";
    type Storage = models::Audio<models::Storage>;
    type Host = models::Audio<models::Host>;
    type Hbm = models::Audio<models::Hbm>;
    type Meta = models::encoder::Config;

    fn storage_meta(model: &Self::Storage) -> Self::Meta {
        *model.config()
    }
    fn host_meta(model: &Self::Host) -> Self::Meta {
        *model.config()
    }
    fn hbm_meta(model: &Self::Hbm) -> Self::Meta {
        *model.config()
    }
    fn storage_to_host(model: &Self::Storage) -> Load<Self::Host> {
        model.to_host()
    }
    fn hbm_to_host(model: &Self::Hbm, device: &mut NpuDevice) -> Load<Self::Host> {
        model.to_host(device)
    }
    fn storage_to_hbm(model: &Self::Storage, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn host_to_hbm(model: &Self::Host, device: &mut NpuDevice) -> Load<Self::Hbm> {
        model.to_hbm(device)
    }
    fn replace_host(model: &Self::Host, delta: &models::Checkpoint) -> Load<Self::Host> {
        model.replace(delta)
    }
    fn replace_hbm(
        model: &Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<Self::Hbm> {
        model.replace(device, delta)
    }
    fn overwrite_host(model: &mut Self::Host, delta: &models::Checkpoint) -> Load<()> {
        model.overwrite(delta)
    }
    fn overwrite_hbm(
        model: &mut Self::Hbm,
        device: &mut NpuDevice,
        delta: &models::Checkpoint,
    ) -> Load<()> {
        model.overwrite(device, delta)
    }
}

/// Decoder root (`Decoder[Storage]`, `Decoder[Host]`, or `Decoder[Hbm]`): validates config in
/// `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`, and serves requests
/// via `forward` or `__call__` in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(super) struct Decoder(ModelMemory<DecoderModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Decoder {
    /// Select and validate a decoder implementation from `checkpoint`'s config and options in
    /// `Storage`, reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Decoder[Storage]"))]
    #[pyo3(signature = (
        checkpoint,
        *,
        chips=None,
        kv_cache=None,
        architecture=None,
        layers=None,
        batch_invariant=false,
        quantization=None,
        adapters=false,
    ))]
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let opts = decoder_options(
            chips,
            kv_cache,
            architecture,
            layers,
            batch_invariant,
            quantization,
            adapters,
        )?;
        let inner = models::Decoder::<models::Storage>::open(&checkpoint.0, opts)?;
        Ok(Self(ModelMemory::Storage(inner)))
    }

    /// The upstream architecture name the decoder implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.meta().architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.meta().size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        self.0.meta().precision
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.meta().chips
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        self.0.meta().kv_cache
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self) -> CacheSpec {
        self.0.meta().cache
    }

    /// Positions a request reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.0.meta().window
    }

    /// Rows of one call at most, across its requests.
    #[getter]
    fn rows(&self) -> usize {
        self.0.meta().rows
    }

    /// Multi-row requests per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.0.meta().prompt_slots
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self) -> Output {
        self.0.meta().output
    }

    /// Number of score labels when this decoder has a sequence score head, or None.
    #[getter]
    fn num_labels(&self) -> Option<usize> {
        self.0.meta().num_labels
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterSpec> {
        self.0.meta().adapters
    }

    /// Stage this decoder's weights from `Storage` or download them from `Hbm` into host memory.
    ///
    /// Raises:
    ///     TypeError: This decoder is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        self.0.to_host(py).map(Self)
    }

    /// Load this decoder's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This decoder is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_hbm(py, device).map(Self)
    }

    /// Build a new decoder in the same memory replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        self.0.replace(py, delta).map(Self)
    }

    /// Overwrite this decoder's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.0.overwrite(py, delta)
    }

    /// The rows `batch` keeps, in sequence order and then position order, as `output` names them:
    /// one-dimensional I32 token IDs, `[rows, hidden]` BF16 hidden values or `[rows, 256]` FP32
    /// score storage, whose first `num_labels` columns are the labels and whose remaining columns
    /// are unspecified. They are returned once the device accepted the call; reading them waits for
    /// it. Each sequence binds its own LoRA adapter via `Sequence.adapter`.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: The batch breaks a rule of the call, exceeds `AdapterSpec.SLOTS` distinct
    ///         adapters, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn forward(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        let (inner, context) = self.0.hbm()?;
        decoder::forward(py, inner, context, cache, batch)
    }

    /// Alias for `forward(cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn __call__(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        self.forward(py, cache, batch)
    }
}

/// Causal language model root (`CausalLM[Storage]`, `CausalLM[Host]`, or `CausalLM[Hbm]`):
/// validates config in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`,
/// and serves batches via `forward` or `__call__` in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(super) struct CausalLM(ModelMemory<CausalModel>);

#[gen_stub_pymethods]
#[pymethods]
impl CausalLM {
    /// Select and validate a causal language model from `checkpoint`'s config and options in
    /// `Storage`, reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve a causal language model, or the
    ///         registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "CausalLM[Storage]"))]
    #[pyo3(signature = (
        checkpoint,
        *,
        chips=None,
        kv_cache=None,
        architecture=None,
        layers=None,
        batch_invariant=false,
        quantization=None,
        adapters=false,
    ))]
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let opts = decoder_options(
            chips,
            kv_cache,
            architecture,
            layers,
            batch_invariant,
            quantization,
            adapters,
        )?;
        let inner = models::CausalLM::<models::Storage>::open(&checkpoint.0, opts)?;
        Ok(Self(ModelMemory::Storage(inner)))
    }

    /// The upstream architecture name the causal language model implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.meta().architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.meta().size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        self.0.meta().precision
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.meta().chips
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        self.0.meta().kv_cache
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self) -> CacheSpec {
        self.0.meta().cache
    }

    /// Positions a sequence reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.0.meta().window
    }

    /// Rows of one call at most, across its sequences.
    #[getter]
    fn rows(&self) -> usize {
        self.0.meta().rows
    }

    /// Multi-row sequences per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.0.meta().prompt_slots
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self) -> Output {
        self.0.meta().output
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterSpec> {
        self.0.meta().adapters
    }

    /// Stage this causal language model's weights from `Storage` or download them from `Hbm` into
    /// host memory.
    ///
    /// Raises:
    ///     TypeError: This causal language model is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        self.0.to_host(py).map(Self)
    }

    /// Load this causal language model's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This causal language model is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_hbm(py, device).map(Self)
    }

    /// Build a new causal language model in the same memory replacing leaves present in `delta` and
    /// sharing untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        self.0.replace(py, delta).map(Self)
    }

    /// Overwrite this causal language model's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.0.overwrite(py, delta)
    }

    /// Run `batch` on `cache`, returning kept greedy token IDs once the device accepted the call;
    /// reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This causal language model is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: The batch breaks a rule of the call, exceeds `AdapterSpec.SLOTS` distinct
    ///         adapters, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn forward(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        let (inner, context) = self.0.hbm()?;
        decoder::forward_causal(py, inner, context, cache, batch)
    }

    /// Alias for `forward(cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn __call__(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        self.forward(py, cache, batch)
    }
}

/// Sequence classifier root (`Classifier[Storage]`, `Classifier[Host]`, or `Classifier[Hbm]`):
/// validates config in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`,
/// and scores batches via `forward` or `__call__` in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(super) struct Classifier(ModelMemory<ClassifierModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Classifier {
    /// Select and validate a sequence classifier from `checkpoint`'s config and options in
    /// `Storage`, reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve a sequence classifier, or the
    ///         registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Classifier[Storage]"))]
    #[pyo3(signature = (
        checkpoint,
        *,
        chips=None,
        kv_cache=None,
        architecture=None,
        layers=None,
        batch_invariant=false,
        quantization=None,
        adapters=false,
    ))]
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let opts = decoder_options(
            chips,
            kv_cache,
            architecture,
            layers,
            batch_invariant,
            quantization,
            adapters,
        )?;
        let inner = models::Classifier::<models::Storage>::open(&checkpoint.0, opts)?;
        Ok(Self(ModelMemory::Storage(inner)))
    }

    /// The upstream architecture name the sequence classifier implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.meta().architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.meta().size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        self.0.meta().precision
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.meta().chips
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        self.0.meta().kv_cache
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self) -> CacheSpec {
        self.0.meta().cache
    }

    /// Positions a sequence reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.0.meta().window
    }

    /// Rows of one call at most, across its sequences.
    #[getter]
    fn rows(&self) -> usize {
        self.0.meta().rows
    }

    /// Multi-row sequences per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.0.meta().prompt_slots
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self) -> Output {
        self.0.meta().output
    }

    /// Number of score labels.
    #[getter]
    fn num_labels(&self) -> usize {
        match &self.0 {
            ModelMemory::Storage(model) => model.config().num_labels,
            ModelMemory::Host(inner) => {
                inner
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .config()
                    .num_labels
            }
            ModelMemory::Hbm { inner, .. } => {
                inner
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .config()
                    .num_labels
            }
        }
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterSpec> {
        self.0.meta().adapters
    }

    /// Stage this sequence classifier's weights from `Storage` or download them from `Hbm` into
    /// host memory.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        self.0.to_host(py).map(Self)
    }

    /// Load this sequence classifier's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_hbm(py, device).map(Self)
    }

    /// Build a new sequence classifier in the same memory replacing leaves present in `delta` and
    /// sharing untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        self.0.replace(py, delta).map(Self)
    }

    /// Overwrite this sequence classifier's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.0.overwrite(py, delta)
    }

    /// Run `batch` on `cache`, returning `[rows, columns]` FP32 scores with the label columns
    /// first once the device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: The batch breaks a rule of the call, exceeds `AdapterSpec.SLOTS` distinct
    ///         adapters, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn forward(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        let (inner, context) = self.0.hbm()?;
        decoder::forward_classifier(py, inner, context, cache, batch)
    }

    /// Alias for `forward(cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn __call__(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        self.forward(py, cache, batch)
    }
}

/// Vision encoder root (`Vision[Storage]`, `Vision[Host]`, or `Vision[Hbm]`): validates config
/// in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`, and embeds images
/// in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(super) struct Vision(ModelMemory<VisionModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Vision {
    /// Select and validate a vision encoder from `checkpoint`'s config and options in `Storage`,
    /// reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, the encoder has no vision
    ///         path, or a requested option is unsupported.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Vision[Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let opts = encoder_options(chips, architecture)?;
        let inner = models::Vision::<models::Storage>::open(&checkpoint.0, opts)?;
        Ok(Self(ModelMemory::Storage(inner)))
    }

    /// The number of BF16 values in each image or video patch row.
    #[getter]
    fn input_width(&self) -> usize {
        self.0.meta().input
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output_width(&self) -> usize {
        self.0.meta().output
    }

    /// The chips the vision encoder runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.meta().chips
    }

    /// Stage this vision encoder's weights from `Storage` or download them from `Hbm` into host
    /// memory.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Vision[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        self.0.to_host(py).map(Self)
    }

    /// Load this vision encoder's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Vision[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_hbm(py, device).map(Self)
    }

    /// Build a new vision encoder in the same memory replacing leaves present in `delta` and
    /// sharing untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Vision[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        self.0.replace(py, delta).map(Self)
    }

    /// Overwrite this vision encoder's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.0.overwrite(py, delta)
    }

    /// The rows of each of `images`, `[patches, width]` BF16 in order, returned once the device
    /// accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: A patch is not of the model's features, a position is outside those the
    ///         model places, or a tensor lies on another device.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[Hbm]]", imports = ("builtins",)))]
    fn forward(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
        images: Vec<PyRef<'_, Image>>,
    ) -> Result<Vec<Tensor>, Error> {
        let (inner, context) = self.0.hbm()?;
        let images = images
            .iter()
            .map(|image| image.on(context))
            .collect::<Result<Vec<_>, Error>>()?;
        forward_encoder(py, inner, context, images, |model, cx, images| {
            cx.runtime.block_on(model.forward(&mut cx.device, images))
        })
    }

    /// Alias for `forward(images)`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[Hbm]]", imports = ("builtins",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
        images: Vec<PyRef<'_, Image>>,
    ) -> Result<Vec<Tensor>, Error> {
        self.forward(py, images)
    }
}

/// Audio encoder root (`Audio[Storage]`, `Audio[Host]`, or `Audio[Hbm]`): validates config in
/// `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`, and embeds audio
/// clips in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(super) struct Audio(ModelMemory<AudioModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Audio {
    /// Select and validate an audio encoder from `checkpoint`'s config and options in `Storage`,
    /// reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, the encoder has no audio
    ///         path, or a requested option is unsupported.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Audio[Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let opts = encoder_options(chips, architecture)?;
        let inner = models::Audio::<models::Storage>::open(&checkpoint.0, opts)?;
        Ok(Self(ModelMemory::Storage(inner)))
    }

    /// The number of BF16 values in each audio frame.
    #[getter]
    fn input_width(&self) -> usize {
        self.0.meta().input
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output_width(&self) -> usize {
        self.0.meta().output
    }

    /// The chips the audio encoder runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.meta().chips
    }

    /// Stage this audio encoder's weights from `Storage` or download them from `Hbm` into host
    /// memory.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Audio[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        self.0.to_host(py).map(Self)
    }

    /// Load this audio encoder's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Audio[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_hbm(py, device).map(Self)
    }

    /// Build a new audio encoder in the same memory replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Audio[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        self.0.replace(py, delta).map(Self)
    }

    /// Overwrite this audio encoder's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.0.overwrite(py, delta)
    }

    /// The rows of each of `clips`, `[frames, width]` BF16 in order, returned once the device
    /// accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: A frame is not of the model's samples, or a tensor lies on another device.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[Hbm]]", imports = ("builtins",)))]
    fn forward(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
        clips: Vec<PyRef<'_, Clip>>,
    ) -> Result<Vec<Tensor>, Error> {
        let (inner, context) = self.0.hbm()?;
        let clips = clips
            .iter()
            .map(|clip| clip.on(context))
            .collect::<Result<Vec<_>, Error>>()?;
        forward_encoder(py, inner, context, clips, |model, cx, clips| {
            cx.runtime.block_on(model.forward(&mut cx.device, clips))
        })
    }

    /// Alias for `forward(clips)`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[Hbm]]", imports = ("builtins",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
        clips: Vec<PyRef<'_, Clip>>,
    ) -> Result<Vec<Tensor>, Error> {
        self.forward(py, clips)
    }
}

fn decoder_options(
    chips: Option<usize>,
    kv_cache: Option<Element>,
    architecture: Option<String>,
    layers: Option<&Bound<'_, PyRange>>,
    batch_invariant: bool,
    quantization: Option<String>,
    adapters: bool,
) -> Result<models::decoder::Options, Error> {
    let mut opts = models::decoder::Options::new();
    if let Some(chips) = chips {
        opts = opts.chips(chips)?;
    }
    if let Some(dtype) = kv_cache {
        opts = opts.kv_cache(dtype.0);
    }
    if let Some(name) = architecture {
        opts = opts.architecture(&name)?;
    }
    if let Some(range) = layers {
        opts = opts.layers(layer_range(range)?);
    }
    if batch_invariant {
        opts = opts.batch_invariant();
    }
    if let Some(name) = quantization {
        opts = opts.quantization(name.parse()?);
    }
    if adapters {
        opts = opts.adapters();
    }
    Ok(opts)
}

fn encoder_options(
    chips: Option<usize>,
    architecture: Option<String>,
) -> Result<models::encoder::Options, Error> {
    let mut opts = models::encoder::Options::new();
    if let Some(chips) = chips {
        opts = opts.chips(chips)?;
    }
    if let Some(name) = architecture {
        opts = opts.architecture(&name)?;
    }
    Ok(opts)
}

fn forward_encoder<M, I>(
    py: Python<'_>,
    inner: &RwLock<M>,
    context: &Shared,
    inputs: Vec<I>,
    run: impl FnOnce(&M, &mut Context, &[I]) -> std::io::Result<Vec<models::Tensor<models::Hbm>>> + Send,
) -> Result<Vec<Tensor>, Error>
where
    M: Send + Sync,
    I: Send + Sync,
{
    let rows = py.detach(|| {
        let model = inner.read().unwrap_or_else(PoisonError::into_inner);
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        run(&model, &mut shared, inputs.as_slice())
    })?;
    Ok(rows
        .into_iter()
        .map(|row| Tensor::from_engine(row, context))
        .collect())
}

fn layer_range(layers: &Bound<'_, PyRange>) -> PyResult<Range<usize>> {
    let layer = |bound: isize| usize::try_from(bound).ok();
    match (
        layers.step()?,
        layer(layers.start()?),
        layer(layers.stop()?),
    ) {
        (1, Some(start), Some(stop)) => Ok(start..stop),
        _ => Err(PyValueError::new_err(
            "layers are a range of consecutive layers",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config that Python's `json` writes with a `NaN` is refused with `ValueError` and where it
    /// stops parsing, loaded layers are a range of consecutive ones, `Checkpoint` exposes `keys`,
    /// `__getitem__`, and `from_tensors`, and `Storage` models refuse `replace`, `overwrite`,
    /// and `forward` with `TypeError`.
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
classifier = Classifier.open(scorer)
assert classifier.architecture == 'Qwen3ForSequenceClassification'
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

    /// `Checkpoint.from_tensors` builds an in-memory checkpoint from `dict[str, Tensor[Storage]]`
    /// (including `Tensor.from_bytes`) and refuses invalid inputs with `TypeError` or
    /// `ValueError`.
    #[test]
    fn builds_checkpoint_from_storage_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope
                .set_item("Checkpoint", py.get_type::<Checkpoint>())
                .unwrap();
            scope.set_item("Tensor", py.get_type::<Tensor>()).unwrap();
            let code = c"
import json
import pathlib
import struct
import tempfile

empty = Checkpoint.from_tensors({})
assert empty.keys() == []
raw = struct.pack('<2f', 3.5, -1.25)
created = Tensor.from_bytes('float32', [2], raw)
assert created.shape == [2] and created.dtype == 'float32'
assert created.to_host().numpy().tobytes() == raw
from_mem = Checkpoint.from_tensors({'w': created})
assert from_mem.keys() == ['w']
assert from_mem['w'].to_host().numpy().tobytes() == raw
for bad_args in (('float32', [3], raw), ('nope', [2], raw)):
    try:
        Tensor.from_bytes(*bad_args)
    except ValueError:
        pass
    else:
        raise AssertionError(f'{bad_args!r} must raise ValueError')
try:
    Tensor.from_bytes('float32', [2], 123)
except TypeError:
    pass
else:
    raise AssertionError('non-buffer data must raise TypeError')
with tempfile.TemporaryDirectory() as tmp:
    header = json.dumps({'w': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()
    (pathlib.Path(tmp) / 'model.safetensors').write_bytes(
        struct.pack('<Q', len(header)) + header + struct.pack('<2f', 1.0, 2.0)
    )
    (pathlib.Path(tmp) / 'config.json').write_text('{}')
    source = Checkpoint(tmp)
    rebuilt = Checkpoint.from_tensors({'a': source['w']})
    assert rebuilt.keys() == ['a']
    assert rebuilt['a'].shape == [2] and rebuilt['a'].dtype == 'float32'
    for bad in ({'a': 1}, {'a': Tensor([1.0, 2.0])}, {1: source['w']}):
        try:
            Checkpoint.from_tensors(bad)
        except TypeError:
            pass
        else:
            raise AssertionError(f'{bad!r} must raise TypeError')
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
