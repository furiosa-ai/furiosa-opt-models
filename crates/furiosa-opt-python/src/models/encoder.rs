//! Encoder roots (`Vision`, `Audio`): models that embed images or audio clips, and the typed media
//! inputs they take, as a framework's processor gives them.
//!
//! - An `Image` is merged patches on the model's device, one row each, and each patch's (x, y)
//!   position in its frame; a video's frames are one image each, or one image of all of them.
//! - `Clip` is frames of samples on the model's device, one row each.
//! - `Vision.metadata(images)` packs what a call reads beside its images on the host alone, and the
//!   `to_device` of that `Metadata` places it in one transfer.
//! - `Vision.forward(device, images, metadata)` and `Audio.forward(device, clips)` return each item's
//!   rows of the language model's width, in order.
//!
//! These inputs cover positioned patch features and audio-frame rows. Another processor input form
//! needs its own typed API; these classes are not a universal media container.

use super::{InMemory, Shared};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Device, Element, Submitted, Tensor};
use furiosa_opt_models::{self as models, encoder, host};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::convert::Infallible;

root! {
    /// Vision encoder root in the memory its type names, which embeds images.
    Vision: "vision encoder" {
        /// Select and validate an encoder from `checkpoint`'s config and options, reading no parameters
        /// and opening no device.
        ///
        /// Raises:
        ///     ValueError: The config names no architecture, no listed encoder serves the checkpoint,
        ///         or an option value is invalid.
        ///     NotImplementedError: The registry refuses the architecture, the checkpoint has no
        ///         encoder of this kind, or a requested option is unsupported.
        #[new]
        #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
        fn new(
            checkpoint: Checkpoint,
            chips: Option<usize>,
            architecture: Option<String>,
        ) -> Result<Self, Error> {
            let mut options = encoder::Options::new();
            if let Some(chips) = chips {
                options = options.chips(chips);
            }
            if let Some(architecture) = architecture {
                options = options.architecture(architecture);
            }
            Ok(Self(InMemory::Storage(models::Vision::new(&checkpoint.0, options)?)))
        }

        /// Pack the call that embeds `images` on the host alone: another call may run on the device
        /// meanwhile.
        ///
        /// Raises:
        ///     ValueError: A patch is not of the model's features, or a position is outside those
        ///         the model places.
        #[gen_stub(override_return_type(type_repr = "encoder.Metadata[host.Dram]"))]
        fn metadata(
            &self,
            py: Python<'_>,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
            images: Vec<PyRef<'_, Image>>,
        ) -> Result<Metadata, Error> {
            let images: Vec<_> = images.iter().map(|image| image.image.clone()).collect();
            let packed = match_memory!(self.0.read(py), model => model.metadata(&images))?;
            Ok(Metadata(InMemory::Host(packed)))
        }

        /// Embed `images`, which `metadata` was packed for, into `[patches, width]` BF16 rows, a tensor
        /// each in order, returned once the device accepted the call; reading them waits for it.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`, or `metadata` is not.
        ///     ValueError: `metadata` was packed for other images, or the model or a tensor lies on
        ///         another device.
        ///     RuntimeError: The device refuses the call.
        #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
        fn forward(
            &self,
            py: Python<'_>,
            device: &Device,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
            images: Vec<PyRef<'_, Image>>,
            #[gen_stub(override_type(type_repr = "encoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
        ) -> Result<Vec<Tensor>, Error> {
            let model = self.0.placed("vision encoder")?;
            let metadata = metadata.0.placed("metadata")?;
            let images: Vec<_> = images.iter().map(|image| image.image.clone()).collect();
            let rows = device.with(py, |device| {
                model.read().forward(device, &images, &metadata.read())
            })?;
            Ok(rows.into_iter().map(Tensor::from_device).collect())
        }

        /// Alias for `forward`.
        #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
        fn __call__(
            &self,
            py: Python<'_>,
            device: &Device,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
            images: Vec<PyRef<'_, Image>>,
            #[gen_stub(override_type(type_repr = "encoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
        ) -> Result<Vec<Tensor>, Error> {
            self.forward(py, device, images, metadata)
        }

        /// Capabilities, topology, and input and output widths of this encoder.
        #[getter]
        fn spec(&self, py: Python<'_>) -> Spec {
            match_memory!(self.0.read(py), model => Spec(*model.spec()))
        }
    }
}

root! {
    /// Audio encoder root in the memory its type names, which embeds audio clips.
    Audio: "audio encoder" {
        /// Select and validate an encoder from `checkpoint`'s config and options, reading no parameters
        /// and opening no device.
        ///
        /// Raises:
        ///     ValueError: The config names no architecture, no listed encoder serves the checkpoint,
        ///         or an option value is invalid.
        ///     NotImplementedError: The registry refuses the architecture, the checkpoint has no
        ///         encoder of this kind, or a requested option is unsupported.
        #[new]
        #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
        fn new(
            checkpoint: Checkpoint,
            chips: Option<usize>,
            architecture: Option<String>,
        ) -> Result<Self, Error> {
            let mut options = encoder::Options::new();
            if let Some(chips) = chips {
                options = options.chips(chips);
            }
            if let Some(architecture) = architecture {
                options = options.architecture(architecture);
            }
            Ok(Self(InMemory::Storage(models::Audio::new(&checkpoint.0, options)?)))
        }

        /// Embed `clips` into `[frames, width]` BF16 rows, a tensor each in order, returned once the
        /// device accepted the call; reading them waits for it.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`.
        ///     ValueError: A frame is not of the model's samples, or the model or a tensor lies on
        ///         another device.
        ///     RuntimeError: The device refuses the call.
        #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
        fn forward(
            &self,
            py: Python<'_>,
            device: &Device,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
            clips: Vec<PyRef<'_, Clip>>,
        ) -> Result<Vec<Tensor>, Error> {
            let model = self.0.placed("audio encoder")?;
            let clips: Vec<_> = clips.iter().map(|clip| clip.clip.clone()).collect();
            let rows = device.with(py, |device| model.read().forward(device, &clips))?;
            Ok(rows.into_iter().map(Tensor::from_device).collect())
        }

        /// Alias for `forward`.
        #[gen_stub(override_return_type(type_repr = "builtins.list[Tensor[device.Dram]]", imports = ("builtins",)))]
        fn __call__(
            &self,
            py: Python<'_>,
            device: &Device,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Clip]", imports = ("collections.abc",)))]
            clips: Vec<PyRef<'_, Clip>>,
        ) -> Result<Vec<Tensor>, Error> {
            self.forward(py, device, clips)
        }

        /// Capabilities, topology, and input and output widths of this encoder.
        #[getter]
        fn spec(&self, py: Python<'_>) -> Spec {
            match_memory!(self.0.read(py), model => Spec(*model.spec()))
        }
    }
}

/// The metadata of one call of a `Vision` encoder in the memory its type names, which `metadata`
/// packs and `forward` reads: the batches its images run in, and where each patch lies.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.encoder")]
pub(crate) struct Metadata(
    InMemory<Infallible, encoder::Metadata<host::Dram>, Shared<encoder::Metadata>>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Metadata {
    /// Copy to the memory of `device` in one transfer: into new memory, returned once the copy is
    /// submitted, or into `out`, returning a `Submitted` handle. A call that reads the metadata waits
    /// for it on the device.
    ///
    /// Raises:
    ///     TypeError: This metadata is already in `device.Dram`, or `out` is not.
    ///     ValueError: `out` lies on another device or has no room for this metadata.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device, out=None))]
    #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.device.Dram] | furiosa_opt_models.Submitted", imports = ("furiosa_opt_models",)))]
    fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
        out: Option<&Metadata>,
    ) -> PyResult<Py<PyAny>> {
        let packed = self.0.staged("metadata")?;
        let Some(out) = out else {
            let placed = Self::empty(py, device, self)?;
            // A copy that already failed raises here; a later failure raises where a result is read.
            self.to_device(py, device, Some(&placed))?;
            return placed.into_py_any(py);
        };
        let placed = out.0.placed("out")?;
        let copy = device.block_on(py, async |device| {
            let mut placed = placed.write();
            Ok::<_, Error>(packed.to_device(device).output(&mut *placed).submit())
        })?;
        Submitted::new(py, copy)?.into_py_any(py)
    }

    /// Uninitialized memory of `device` that holds what `packed` does, which `to_device` of packed
    /// metadata fills as its `out`; no call may read it before.
    ///
    /// Raises:
    ///     TypeError: `packed` is not in `host.Dram`.
    ///     RuntimeError: The device fails.
    #[staticmethod]
    fn empty(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        packed: &Metadata,
    ) -> Result<Self, Error> {
        let packed = packed.0.staged("packed")?;
        let placed = device.with(py, |device| encoder::Metadata::empty(device, packed))?;
        Ok(Self(InMemory::Device(Shared::new(placed))))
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
        let patches = Tensor::describe(tensor);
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
        let frames = Tensor::describe(tensor);
        let clip = encoder::Clip::new(tensor.clone())?;
        Ok(Self { clip, frames })
    }

    fn __repr__(&self) -> String {
        format!("Clip({})", self.frames)
    }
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

    /// The dtype of the projections' parameters.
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

/// Adds the encoder spec and the media classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Image>()?;
    module.add_class::<Clip>()?;
    module.add_class::<Metadata>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    /// Rows of media lie on a device; other shapes raise `ValueError` and host tensors `TypeError`.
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
