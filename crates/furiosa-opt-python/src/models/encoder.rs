//! Encoder roots (`Vision`, `Audio`): models that embed images or audio clips, and the typed media
//! inputs they take, as a framework's processor gives them.
//!
//! - An `Image` is merged patches on the model's device, one row each, and each patch's (x, y)
//!   position in its frame; a video's frames are one image each, or one image of all of them.
//! - `Clip` is frames of samples on the model's device, one row each.
//! - `Vision.metadata(images)` and `Audio.metadata(clips)` hold a call's media and pack what it reads
//!   beside them on the host alone, and the `to_device` of that `Metadata` places it in one transfer.
//! - `forward(device, metadata)` returns each item's rows of the language model's width, in order.
//!
//! These inputs cover positioned patch features and audio-frame rows. Another processor input form
//! needs its own typed API; these classes are not a universal media container.

use super::{ModelMemory, Tier, Updates, place, shared};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Context, Device, Element, Tensor, describe};
use furiosa_opt_models::{self as models, encoder};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::convert::Infallible;

/// Adds the encoder spec and the media classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Image>()?;
    module.add_class::<Clip>()?;
    module.add_class::<Metadata>()?;
    Ok(())
}

/// Vision encoder root in the memory its type names, which embeds images.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Vision(
    ModelMemory<
        models::Vision<models::host::Storage>,
        models::Vision<models::host::Dram>,
        models::Vision<models::device::Dram>,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Vision {
    /// Select and validate a vision encoder from `checkpoint`'s config and options, reading no
    /// weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, the encoder has no vision
    ///         path, or a requested option is unsupported.
    #[new]
    #[gen_stub(override_return_type(type_repr = "Vision[host.Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn new(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let options = encoder_options(chips, architecture);
        let model = models::Vision::<models::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Capabilities, topology, and input and output widths of this vision encoder.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        each_tier!(self.0.read(py), model => Spec(*model.spec()))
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
    #[pyo3(signature = (updates, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "Vision[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.replace(py, &updates, device).map(Self)
    }

    /// Overwrite this vision encoder's weights in place with the tensors of `updates`, by their
    /// checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (updates, *, device=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, &updates, device)
    }

    /// Pack the call that embeds `inputs` on the host alone: another call may run on the device
    /// meanwhile.
    ///
    /// Raises:
    ///     ValueError: A patch is not of the model's features, or a position is outside those the
    ///         model places.
    #[gen_stub(override_return_type(type_repr = "encoder.Metadata[host.Dram]"))]
    fn metadata(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
        inputs: Vec<PyRef<'_, Image>>,
    ) -> Result<Metadata, Error> {
        let images: Vec<_> = inputs.iter().map(|input| input.image.clone()).collect();
        let packed = each_tier!(self.0.read(py), model => model.metadata(&images))?;
        Ok(Metadata(Tier::Host(Media::Images(images, packed))))
    }

    /// The rows of each image `metadata` packs, `[patches, width]` BF16 in order, returned once the
    /// device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This vision encoder is not in `device.Dram`, or `metadata` is not.
    ///     ValueError: Another encoder packed `metadata`, or the model or a tensor lies on another
    ///         device.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "encoder.Metadata[device.Dram]"))] metadata: &Metadata,
    ) -> Result<Vec<Tensor>, Error> {
        let model = self.0.placed()?;
        let Media::Images(images, metadata) = metadata.0.placed("metadata")? else {
            return Err(foreign());
        };
        embed(py, device, |device| {
            shared(model).forward(device, images, metadata)
        })
    }

    /// Alias for `forward(device, metadata)`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "encoder.Metadata[device.Dram]"))] metadata: &Metadata,
    ) -> Result<Vec<Tensor>, Error> {
        self.forward(py, device, metadata)
    }
}

/// Audio encoder root in the memory its type names, which embeds audio clips.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Audio(
    ModelMemory<
        models::Audio<models::host::Storage>,
        models::Audio<models::host::Dram>,
        models::Audio<models::device::Dram>,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Audio {
    /// Select and validate an audio encoder from `checkpoint`'s config and options, reading no
    /// weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, the encoder has no audio
    ///         path, or a requested option is unsupported.
    #[new]
    #[gen_stub(override_return_type(type_repr = "Audio[host.Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn new(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let options = encoder_options(chips, architecture);
        let model = models::Audio::<models::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Capabilities, topology, and input and output widths of this audio encoder.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        each_tier!(self.0.read(py), model => Spec(*model.spec()))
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
    #[pyo3(signature = (updates, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "Audio[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.replace(py, &updates, device).map(Self)
    }

    /// Overwrite this audio encoder's weights in place with the tensors of `updates`, by their
    /// checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (updates, *, device=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, &updates, device)
    }

    /// Hold the clips of the call that embeds `inputs`, which reads nothing beside them.
    #[gen_stub(override_return_type(type_repr = "encoder.Metadata[host.Dram]"))]
    fn metadata(
        &self,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
        inputs: Vec<PyRef<'_, Clip>>,
    ) -> Metadata {
        let clips = inputs.iter().map(|input| input.clip.clone()).collect();
        Metadata(Tier::Host(Media::Clips(clips)))
    }

    /// The rows of each clip `metadata` holds, `[frames, width]` BF16 in order, returned once the
    /// device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This audio encoder is not in `device.Dram`, or `metadata` is not.
    ///     ValueError: A frame is not of the model's samples, another encoder packed `metadata`, or
    ///         the model or a tensor lies on another device.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "encoder.Metadata[device.Dram]"))] metadata: &Metadata,
    ) -> Result<Vec<Tensor>, Error> {
        let model = self.0.placed()?;
        let Media::Clips(clips) = metadata.0.placed("metadata")? else {
            return Err(foreign());
        };
        embed(py, device, |device| shared(model).forward(device, clips))
    }

    /// Alias for `forward(device, metadata)`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "encoder.Metadata[device.Dram]"))] metadata: &Metadata,
    ) -> Result<Vec<Tensor>, Error> {
        self.forward(py, device, metadata)
    }
}

fn encoder_options(chips: Option<usize>, architecture: Option<String>) -> encoder::Options {
    let mut opts = encoder::Options::new();
    if let Some(chips) = chips {
        opts = opts.chips(chips);
    }
    if let Some(name) = architecture {
        opts = opts.architecture(name);
    }
    opts
}

/// The metadata of one call in the memory its type names, which `metadata` of a root packs and
/// `forward` reads: the media it embeds, and where each of their rows goes.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.encoder")]
pub(crate) struct Metadata(
    Tier<Infallible, Media<models::host::Dram>, Media<models::device::Dram>>,
);

/// The media of one call, images beside what the call reads of them in memory `X`.
enum Media<X: models::Memory> {
    Images(Vec<encoder::Image>, encoder::Metadata<X>),
    Clips(Vec<encoder::Clip>),
}

#[gen_stub_pymethods]
#[pymethods]
impl Metadata {
    /// Copy to the memory of `device` in one transfer, returning once it is submitted; a call that
    /// reads the metadata waits for it on the device.
    ///
    /// Raises:
    ///     TypeError: This metadata is already in `device.Dram`.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
    ) -> Result<Self, Error> {
        let placed = match self.0.staged("metadata")? {
            Media::Images(images, packed) => {
                Media::Images(images.clone(), place(py, packed, device)?)
            }
            Media::Clips(clips) => Media::Clips(clips.clone()),
        };
        Ok(Self(Tier::Device(placed)))
    }
}

/// The refusal of the metadata of another modality.
fn foreign() -> Error {
    models::Error::InvalidInput("metadata of another model".into()).into()
}

/// The rows `call` submits on `device`, a tensor for each input.
fn embed(
    py: Python<'_>,
    device: &Device,
    call: impl FnOnce(
        &mut furiosa_opt_std::prelude::Device,
    ) -> Result<Vec<models::Tensor>, models::Error>
    + Send,
) -> Result<Vec<Tensor>, Error> {
    let rows = device.run(py, |Context { device, runtime }| {
        // The runtime drives the launches the call submits.
        let _entered = runtime.enter();
        call(device)
    })?;
    Ok(rows.into_iter().map(Tensor::from_device).collect())
}

/// Capabilities, topology and tensor widths of a `Vision` or `Audio` encoder.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.encoder")]
#[derive(PartialEq)]
pub(crate) struct Spec(encoder::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
    /// The upstream architecture name the encoder implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `12B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.0.precision)
    }

    /// The chips the encoder runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// The number of BF16 values in each input row: an image or video patch, or an audio frame.
    #[getter]
    fn input(&self) -> usize {
        self.0.input
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output(&self) -> usize {
        self.0.output
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "Spec(architecture='{}', size='{}', precision='{}', chips={}, input={}, output={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.0.chips,
            self.0.input,
            self.0.output
        ))
    }
}

/// An image or a video's frames: `patches`, merged patch features as BF16 rows `[n, features]`, and the
/// (x, y) position of each patch in its frame.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.encoder")]
pub(crate) struct Image {
    image: encoder::Image,
    /// The patches, as `repr` shows them.
    patches: String,
}

#[gen_stub_pymethods]
#[pymethods]
impl Image {
    /// `patches` lie on the model's device; `positions` name the valid patches only.
    ///
    /// Raises:
    ///     ValueError: `patches` are not two-dimensional BF16 rows, one for each position, or a
    ///         position is negative.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        patches: &Tensor,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        positions: Vec<[i32; 2]>,
    ) -> Result<Self, Error> {
        let tensor = patches.as_device()?;
        let patches = describe(tensor);
        let image = encoder::Image::new(tensor.clone(), positions)?;
        Ok(Self { image, patches })
    }

    fn __repr__(&self) -> String {
        format!("Image({})", self.patches)
    }
}

/// Audio clip: `frames`, BF16 rows `[n, samples]` of samples each.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.encoder")]
pub(crate) struct Clip {
    clip: encoder::Clip,
    /// The frames, as `repr` shows them.
    frames: String,
}

#[gen_stub_pymethods]
#[pymethods]
impl Clip {
    /// `frames` lie on the model's device.
    ///
    /// Raises:
    ///     ValueError: `frames` are not two-dimensional BF16 rows.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        frames: &Tensor,
    ) -> Result<Self, Error> {
        let tensor = frames.as_device()?;
        let frames = describe(tensor);
        let clip = encoder::Clip::new(tensor.clone())?;
        Ok(Self { clip, frames })
    }

    fn __repr__(&self) -> String {
        format!("Clip({})", self.frames)
    }
}

#[cfg(test)]
mod tests {
    /// Media are two-dimensional BF16 rows on a device, one patch for each position; others are
    /// refused with `ValueError`, and a host tensor with `TypeError`.
    #[test]
    fn takes_rows_of_media() {
        crate::tensor::tests::run_on_device(
            c"
Clip, Image = engine.encoder.Clip, engine.encoder.Image
rows = engine.Tensor.empty([2, 4], 'bfloat16', device=device)
assert repr(Clip(rows)) == 'Clip(<bfloat16 [2, 4]>)'
assert repr(Image(rows, [(0, 0), (1, 0)])) == 'Image(<bfloat16 [2, 4]>)'
flat = engine.Tensor.empty([2], 'bfloat16', device=device)
for call, error in (
    (lambda: Clip(flat), ValueError),
    (lambda: Image(rows, [(0, 0)]), ValueError),
    (lambda: Image(rows, [(0, 0), (-1, 0)]), ValueError),
    (lambda: Clip(engine.Tensor([[1.0]], dtype='bfloat16')), TypeError),
):
    try:
        call()
    except error:
        pass
    else:
        raise AssertionError(f'must raise {error}')
",
        );
    }
}
