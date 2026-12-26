//! Encoder roots (`Vision`, `Audio`): models that embed images or audio clips.

use super::{AudioModel, Checkpoint, Load, ModelMemory, VisionModel};
use crate::encoder::{Clip, Image};
use crate::tensor::{Device, Tensor};
use crate::{Context, Error, Shared};
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::{PoisonError, RwLock};

/// Vision encoder root (`Vision[Storage]`, `Vision[Host]`, or `Vision[Hbm]`): validates config
/// in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`, and embeds images
/// in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Vision(ModelMemory<VisionModel>);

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
    fn input_width(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.input)
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output_width(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.output)
    }

    /// The chips the vision encoder runs on.
    #[getter]
    fn chips(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.chips)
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
pub(crate) struct Audio(ModelMemory<AudioModel>);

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
    fn input_width(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.input)
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output_width(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.output)
    }

    /// The chips the audio encoder runs on.
    #[getter]
    fn chips(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.chips)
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
    run: impl FnOnce(&M, &mut Context, &[I]) -> Load<Vec<models::Tensor<models::Hbm>>> + Send,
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
