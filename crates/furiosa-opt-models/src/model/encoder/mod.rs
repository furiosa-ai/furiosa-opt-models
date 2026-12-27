//! Serve each modality a model's encoder supports: framework inputs become rows of the model's
//! output width, which the framework places at the media's placeholder tokens.
//!
//! - An [`Image`] is merged patches in HBM, one row each, with each patch's (x, y) position in its
//!   frame; the frames of a video are one image each, or one image of all their patches.
//! - [`Clip`] is frames of samples in HBM, one row each.
//! - [`Vision`] and [`Audio`] validate a checkpoint's config and [`Options`] without a device,
//!   stage weights in host memory, or load them onto a device to embed images and audio clips.
//!
//! These input types cover positioned patch features and audio-frame rows. Another processor input
//! form needs its own typed capability; the runtime API does not erase distinct media into a generic
//! container.

mod plan;
mod run;

pub(crate) use run::{CHIPS, serve_audio, serve_vision};

use crate::Error;
use crate::checkpoint::{self, Checkpoint, View};
use crate::model::decoder::Rows;
use crate::registry::{self, ErasedEncoder, Implementation};
use crate::{Dtype, HostMemory, Tensor, device, host};
use furiosa_opt_std::prelude::*;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

/// Media encoder root of `Input` media in memory `M`.
pub struct Encoder<Input, M = device::Dram> {
    spec: Spec,
    backend: Box<dyn ErasedEncoder<Input>>,
    _memory: PhantomData<M>,
}

/// Vision encoder root, which embeds each [`Image`].
pub type Vision<M = device::Dram> = Encoder<Image, M>;

/// Audio encoder root, which embeds each [`Clip`].
pub type Audio<M = device::Dram> = Encoder<Clip, M>;

impl<Input, M> fmt::Debug for Encoder<Input, M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Encoder")
            .field("memory", &self._memory)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl<Input, M> Encoder<Input, M> {
    /// Capabilities, topology and tensor widths of this encoder.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    fn with_backend<N>(&self, backend: Box<dyn ErasedEncoder<Input>>) -> Encoder<Input, N> {
        Encoder {
            spec: self.spec,
            backend,
            _memory: PhantomData,
        }
    }
}

impl Encoder<Image, host::Storage> {
    /// Validate `checkpoint`'s vision config and `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(checkpoint, options, "vision", Implementation::serve_vision)
    }
}

impl Encoder<Clip, host::Storage> {
    /// Validate `checkpoint`'s audio config and `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(checkpoint, options, "audio", Implementation::serve_audio)
    }
}

impl<Input> Encoder<Input, host::Storage> {
    /// Stage this encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Encoder<Input, host::Dram>, Error> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    /// Load this encoder's weights into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Encoder<Input, device::Dram>, Error> {
        Ok(self.with_backend(self.backend.to_device(device)?))
    }
}

impl<Input> Encoder<Input, host::Dram> {
    /// Upload this encoder's host weights into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Encoder<Input, device::Dram>, Error> {
        Ok(self.with_backend(self.backend.to_device(device)?))
    }

    /// Build a new host encoder from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<M: HostMemory>(
        &self,
        updates: &BTreeMap<String, Tensor<M>>,
    ) -> Result<Self, Error> {
        let updates = View::from_tensors(updates);
        Ok(self.with_backend(self.backend.replace(None, updates)?))
    }

    /// Overwrite this host encoder atomically with the tensors of `updates`.
    pub fn overwrite<M: HostMemory>(
        &mut self,
        updates: &BTreeMap<String, Tensor<M>>,
    ) -> Result<(), Error> {
        self.backend.overwrite(None, View::from_tensors(updates))
    }
}

impl<Input> Encoder<Input, device::Dram> {
    /// Download this encoder's weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Encoder<Input, host::Dram>, Error> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    /// Build a new device encoder from the tensors of `updates`, by their checkpoint names,
    /// aliasing every other leaf zero-copy.
    pub fn replace<M: HostMemory>(
        &self,
        device: &mut Device,
        updates: &BTreeMap<String, Tensor<M>>,
    ) -> Result<Self, Error> {
        let updates = View::from_tensors(updates);
        Ok(self.with_backend(self.backend.replace(Some(device), updates)?))
    }

    /// Overwrite this device encoder in place with the tensors of `updates`, refusing shared
    /// aliases.
    pub fn overwrite<M: HostMemory>(
        &mut self,
        device: &mut Device,
        updates: &BTreeMap<String, Tensor<M>>,
    ) -> Result<(), Error> {
        self.backend
            .overwrite(Some(device), View::from_tensors(updates))
    }

    /// Embed `inputs` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        inputs: &[Input],
    ) -> Result<Vec<Tensor>, Error> {
        self.backend.embed(device, inputs).await
    }
}

/// An image or a video's frames as a processor gives them: merged patches in HBM, one row each,
/// and each patch's (x, y) position in its frame.
#[derive(Clone, Debug)]
pub struct Image {
    patches: Tensor,
    positions: Vec<[i32; 2]>,
}

impl Image {
    /// BF16 `patches`, `[count, width]`, one for each of `positions`; refuses a negative position,
    /// as a processor's padding patches are not an image's.
    pub fn new(patches: Tensor, positions: Vec<[i32; 2]>) -> Result<Self, Error> {
        let count = count(&patches)?;
        if count != positions.len() {
            return Err(Error::InvalidInput(format!(
                "{count} patches do not match {} positions",
                positions.len()
            )));
        }
        if positions.iter().flatten().any(|&coordinate| coordinate < 0) {
            return Err(Error::InvalidInput(
                "a patch position is negative: pass the image's valid patches only".into(),
            ));
        }
        Ok(Self { patches, positions })
    }

    /// The image's patches, of the width `Row` maps.
    fn patches<Row: M>(&self) -> Result<Rows<bf16, Row>, Error> {
        rows(&self.patches)
    }
}

/// Audio as a processor gives it: frames of samples in HBM, one row each.
#[derive(Clone, Debug)]
pub struct Clip {
    frames: Tensor,
}

impl Clip {
    /// BF16 `frames`, `[count, width]`.
    pub fn new(frames: Tensor) -> Result<Self, Error> {
        count(&frames)?;
        Ok(Self { frames })
    }

    /// The clip's frames, of the width `Row` maps.
    fn frames<Row: M>(&self) -> Result<Rows<bf16, Row>, Error> {
        rows(&self.frames)
    }
}

fn open<Input>(
    checkpoint: &Checkpoint,
    options: Options,
    modality: &'static str,
    serve: fn(&Implementation, Checkpoint, &'static str) -> Option<Box<dyn ErasedEncoder<Input>>>,
) -> Result<Encoder<Input, host::Storage>, Error> {
    let asked = options.chips.map(registry::non_zero_chips).transpose()?;
    let named = options
        .architecture
        .as_deref()
        .map(registry::listed_architecture)
        .transpose()?;
    let source = checkpoint.view();
    let (architecture, implementations) = registry::resolve_architecture(source, named)?;
    let precision = checkpoint::precision(source, true)?;
    let (implementation, scope) =
        Implementation::choose_encoder(architecture, implementations, source)?;
    let chips = implementation.chips();
    if asked.is_some_and(|asked| asked.get() != chips) {
        return Err(Error::Unsupported {
            name: "chips".into(),
            reason: "every implementation runs on one chip".into(),
        });
    }
    let backend =
        serve(implementation, checkpoint.clone(), scope).ok_or_else(|| Error::Unsupported {
            name: modality.into(),
            reason: format!("this encoder has no {modality} path"),
        })?;
    let spec = Spec {
        architecture,
        size: implementation.size(),
        precision,
        chips,
        input: backend.input_width(),
        output: backend.output_width(),
    };
    Ok(Encoder {
        spec,
        backend,
        _memory: PhantomData,
    })
}

/// Capabilities, topology and tensor widths of a [`Vision`] or an [`Audio`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub architecture: &'static str,
    pub size: &'static str,
    pub precision: Dtype,
    pub chips: usize,
    /// Values of an input row: a patch, or a frame of samples.
    pub input: usize,
    /// Values of an output row: the language model's width.
    pub output: usize,
}

/// Choices for opening a [`Vision`] or [`Audio`] media encoder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    chips: Option<usize>,
    architecture: Option<String>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected encoder allows; opening
    /// refuses zero.
    pub fn chips(self, chips: usize) -> Self {
        Self {
            chips: Some(chips),
            ..self
        }
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names; opening
    /// refuses a name the registry does not serve.
    pub fn architecture(self, name: impl Into<String>) -> Self {
        Self {
            architecture: Some(name.into()),
            ..self
        }
    }
}

/// The rows of `tensor`, refused unless it is two-dimensional BF16.
fn count(tensor: &Tensor) -> Result<usize, Error> {
    match (tensor.dtype(), tensor.shape()) {
        (Dtype::Bf16, &[count, _]) => Ok(count),
        (dtype, shape) => Err(Error::InvalidInput(format!(
            "media are two-dimensional BF16 rows, not {dtype} {shape:?}"
        ))),
    }
}

/// The rows of `tensor`, refused unless each is of the width `Row` maps.
fn rows<Row: M>(tensor: &Tensor) -> Result<Rows<bf16, Row>, Error> {
    match tensor.shape() {
        &[count, width] if width == Row::SIZE => Rows::new(tensor.buffer(), 0..count),
        shape => Err(Error::InvalidInput(format!(
            "media of shape {shape:?} are not rows of {} values",
            Row::SIZE
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{Audio, Clip, Image, Options, Spec, Vision};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::{Dtype, Tensor, device, host};
    use furiosa_opt_std::prelude::*;
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    /// `Vision` and `Audio` roots resolve modality widths from config alone and refuse invalid or
    /// unsupported options before opening a device.
    #[test]
    fn constructs_stateless_encoder_without_a_device() {
        assert_handle_traits::<Vision<host::Storage>>();
        assert_handle_traits::<Vision<host::Dram>>();
        assert_handle_traits::<Vision<device::Dram>>();
        assert_handle_traits::<Audio<host::Storage>>();
        assert_handle_traits::<Audio<host::Dram>>();
        assert_handle_traits::<Audio<device::Dram>>();
        assert_handle_traits::<Image>();
        assert_handle_traits::<Clip>();

        let checkpoint = Checkpoint {
            configs: [(
                "config.json".into(),
                json!({
                    "model_type": "gemma4_unified",
                    "text_config": {"hidden_size": 3840},
                    "vision_config": {
                        "mm_embed_dim": 3840,
                        "mm_posemb_size": 1120,
                        "patch_size": 16,
                        "pooling_kernel_size": 3,
                        "rms_norm_eps": 1e-6,
                    },
                    "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
                    "architectures": ["Gemma4UnifiedForConditionalGeneration"],
                }),
            )]
            .into(),
            ..Default::default()
        };

        let vision_spec = Spec {
            architecture: "Gemma4UnifiedForConditionalGeneration",
            size: "12B",
            precision: Dtype::Bf16,
            chips: 1,
            input: 6912,
            output: 3840,
        };
        let audio_spec = Spec {
            input: 640,
            ..vision_spec
        };
        assert_eq!(
            *Vision::<host::Storage>::new(&checkpoint, Options::new())
                .unwrap()
                .spec(),
            vision_spec
        );
        assert_eq!(
            *Audio::<host::Storage>::new(&checkpoint, Options::new())
                .unwrap()
                .spec(),
            audio_spec
        );

        assert!(matches!(
            Vision::<host::Storage>::new(&checkpoint, Options::new().chips(0)),
            Err(Error::InvalidInput(reason)) if reason.starts_with("chips: ")
        ));
        assert!(matches!(
            Vision::<host::Storage>::new(
                &checkpoint,
                Options::new().architecture("UnknownEncoder")
            ),
            Err(Error::InvalidInput(reason)) if reason.starts_with("UnknownEncoder: ")
        ));
        let two_chips = Options::new().chips(2);
        let qwen = Options::new().architecture("Qwen3ForCausalLM");
        let missing_arch = Checkpoint {
            configs: [("config.json".into(), json!({}))].into(),
            ..Default::default()
        };
        assert!(matches!(
            Vision::<host::Storage>::new(&checkpoint, two_chips.clone()),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Audio::<host::Storage>::new(&checkpoint, two_chips),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Vision::<host::Storage>::new(&checkpoint, qwen.clone()),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<host::Storage>::new(&checkpoint, qwen),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Vision::<host::Storage>::new(&missing_arch, Options::new()),
            Err(Error::InvalidData { .. })
        ));
        assert!(matches!(
            Audio::<host::Storage>::new(&missing_arch, Options::new()),
            Err(Error::InvalidData { .. })
        ));
    }

    /// Media are two-dimensional BF16 rows of the encoder's width, one patch for each position, and
    /// no position is negative.
    #[test]
    fn refuses_media_that_are_not_rows() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let hold = |shape: &[usize], dtype: Dtype| {
            let bytes = shape.iter().product::<usize>() * dtype.size();
            let buffer = HbmBuffer::alloc(&device, bytes).map_err(Error::device("encoder"))?;
            Tensor::<device::Dram>::new(buffer, shape.to_vec(), dtype)
        };
        let rows = hold(&[2, 4], Dtype::Bf16)?;
        let image = Image::new(rows.clone(), vec![[0, 0], [1, 0]])?;
        assert_eq!(image.patches::<m![4]>()?.len(), 2);
        let clip = Clip::new(rows.clone())?;
        assert_eq!(clip.frames::<m![4]>()?.len(), 2);

        let refused = |error: Option<Error>| matches!(error, Some(Error::InvalidInput(_)));
        assert!(refused(image.patches::<m![8]>().err()));
        assert!(refused(clip.frames::<m![8]>().err()));
        for positions in [vec![[0, 0]], vec![[0, 0], [-1, 0]]] {
            assert!(refused(Image::new(rows.clone(), positions).err()));
        }
        for (shape, dtype) in [(&[2, 4][..], Dtype::F16), (&[2], Dtype::Bf16)] {
            let media = hold(shape, dtype)?;
            assert!(refused(Image::new(media.clone(), vec![[0, 0]; 2]).err()));
            assert!(refused(Clip::new(media).err()));
        }
        Ok(())
    }
}
