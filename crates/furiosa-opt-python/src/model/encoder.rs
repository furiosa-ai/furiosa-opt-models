//! Encoder roots (`Vision`, `Audio`): models that embed images or audio clips.

use super::{AudioModel, Checkpoint, ModelMemory, VisionModel};
use crate::Error;
use crate::encoder::{Clip, Image, Spec};
use crate::tensor::{Context, Device, Tensor};
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::{PoisonError, RwLock};

/// Vision encoder root in the memory its type names, which embeds images.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Vision(ModelMemory<VisionModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Vision {
    /// Select and validate a vision encoder from `checkpoint`'s config and options, reading no
    /// weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, the encoder has no vision
    ///         path, or a requested option is unsupported.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Vision[host.Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn from_checkpoint(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let options = encoder_options(chips, architecture);
        let model =
            models::Vision::<models::host::Storage>::from_checkpoint(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Topology and input and output widths of this vision encoder.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        with_model!(self.0, py, model => Spec(*model.spec()))
    }

    /// Stage this vision encoder's weights from its checkpoint, or download them from `device`,
    /// which holds them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is already in `host.Dram`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "Vision[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.to_host(py, device).map(Self)
    }

    /// Load this vision encoder's weights from its checkpoint or host memory into the memory of
    /// `device`.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is already in `device.Dram`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Vision[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_device(py, device).map(Self)
    }

    /// Build a new vision encoder in the same memory from the tensors of `updates`, by their
    /// checkpoint names, sharing every other leaf zero-copy.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None, updates=None))]
    #[gen_stub(override_return_type(type_repr = "Vision[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Updates | None"))] updates: Option<&Bound<'_, PyAny>>,
    ) -> Result<Self, Error> {
        self.0.replace(py, device, updates).map(Self)
    }

    /// Overwrite this vision encoder's weights in place with the tensors of `updates`, by their
    /// checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None, updates=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Updates | None"))] updates: Option<&Bound<'_, PyAny>>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, device, updates)
    }

    /// The rows of each image of `inputs`, `[patches, width]` BF16 in order, returned once the
    /// device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is not in `device.Dram`.
    ///     ValueError: A patch is not of the model's features, a position is outside those the
    ///         model places, or the model or a tensor lies on another device.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
        inputs: Vec<PyRef<'_, Image>>,
    ) -> Result<Vec<Tensor>, Error> {
        let inputs: Vec<_> = inputs.iter().map(|image| image.0.clone()).collect();
        embed(py, self.0.placed()?, device, &inputs)
    }

    /// Alias for `forward(device, inputs)`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
        inputs: Vec<PyRef<'_, Image>>,
    ) -> Result<Vec<Tensor>, Error> {
        self.forward(py, device, inputs)
    }
}

/// Audio encoder root in the memory its type names, which embeds audio clips.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Audio(ModelMemory<AudioModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Audio {
    /// Select and validate an audio encoder from `checkpoint`'s config and options, reading no
    /// weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, the encoder has no audio
    ///         path, or a requested option is unsupported.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Audio[host.Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn from_checkpoint(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let options = encoder_options(chips, architecture);
        let model =
            models::Audio::<models::host::Storage>::from_checkpoint(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Topology and input and output widths of this audio encoder.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        with_model!(self.0, py, model => Spec(*model.spec()))
    }

    /// Stage this audio encoder's weights from its checkpoint, or download them from `device`,
    /// which holds them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is already in `host.Dram`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "Audio[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.to_host(py, device).map(Self)
    }

    /// Load this audio encoder's weights from its checkpoint or host memory into the memory of
    /// `device`.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is already in `device.Dram`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Audio[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_device(py, device).map(Self)
    }

    /// Build a new audio encoder in the same memory from the tensors of `updates`, by their
    /// checkpoint names, sharing every other leaf zero-copy.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None, updates=None))]
    #[gen_stub(override_return_type(type_repr = "Audio[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Updates | None"))] updates: Option<&Bound<'_, PyAny>>,
    ) -> Result<Self, Error> {
        self.0.replace(py, device, updates).map(Self)
    }

    /// Overwrite this audio encoder's weights in place with the tensors of `updates`, by their
    /// checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None, updates=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Updates | None"))] updates: Option<&Bound<'_, PyAny>>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, device, updates)
    }

    /// The rows of each clip of `inputs`, `[frames, width]` BF16 in order, returned once the device
    /// accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is not in `device.Dram`.
    ///     ValueError: A frame is not of the model's samples, or the model or a tensor lies on
    ///         another device.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
        inputs: Vec<PyRef<'_, Clip>>,
    ) -> Result<Vec<Tensor>, Error> {
        let inputs: Vec<_> = inputs.iter().map(|clip| clip.0.clone()).collect();
        embed(py, self.0.placed()?, device, &inputs)
    }

    /// Alias for `forward(device, inputs)`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
        inputs: Vec<PyRef<'_, Clip>>,
    ) -> Result<Vec<Tensor>, Error> {
        self.forward(py, device, inputs)
    }
}

fn encoder_options(chips: Option<usize>, architecture: Option<String>) -> models::encoder::Options {
    let mut opts = models::encoder::Options::new();
    if let Some(chips) = chips {
        opts = opts.chips(chips);
    }
    if let Some(name) = architecture {
        opts = opts.architecture(name);
    }
    opts
}

fn embed<I: Send + Sync>(
    py: Python<'_>,
    model: &RwLock<models::encoder::Encoder<I>>,
    device: &Device,
    inputs: &[I],
) -> Result<Vec<Tensor>, Error> {
    let rows = device.run(py, |Context { device, runtime }| {
        let model = model.read().unwrap_or_else(PoisonError::into_inner);
        runtime.block_on(model.forward(device, inputs))
    })?;
    Ok(rows.into_iter().map(Tensor::from_device).collect())
}
