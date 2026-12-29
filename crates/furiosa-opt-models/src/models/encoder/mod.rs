//! Serve each modality a model's encoder supports: framework inputs become rows of the model's
//! output width, which the framework places at the media's placeholder tokens.
//!
//! - An [`Image`] is merged patches in HBM, one row each, with each patch's (x, y) position in its
//!   frame; the frames of a video are one image each, or one image of all their patches.
//! - [`Clip`] is frames of samples in HBM, one row each.
//! - [`Vision`] and [`Audio`] validate a checkpoint's config and [`Options`] without a device,
//!   stage weights in host memory, or load them onto a device to embed images and audio clips.
//! - A call packs its media with `metadata` on the host alone, places that with
//!   `Metadata::to_device` in one transfer, and embeds them with `forward`, which only submits.
//!
//! These input types cover positioned patch features and audio-frame rows. Another processor input
//! form needs its own typed capability; the runtime API does not erase distinct media into a generic
//! container.

mod launch;
mod metadata;

pub use super::Options;
pub(crate) use launch::Calls;
pub use metadata::{Layout, Metadata};

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::registry::{self, Candidate, erased::HostTensors};
use crate::tensor::Rows;
use crate::{Dtype, Tensor, device, host};
use furiosa_opt_std::prelude::*;
use launch::{Pack, Root};
use std::fmt;
use std::marker::PhantomData;

/// Media encoder root of `Input` media in memory `X`.
pub struct Encoder<Input, X = device::Dram> {
    spec: Spec,
    pack: Pack<Input>,
    root: Root,
    _memory: PhantomData<X>,
}

/// Vision encoder root, which embeds each [`Image`].
pub type Vision<X = device::Dram> = Encoder<Image, X>;

/// Audio encoder root, which embeds each [`Clip`].
pub type Audio<X = device::Dram> = Encoder<Clip, X>;

impl<Input, X> fmt::Debug for Encoder<Input, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Encoder")
            .field("memory", &self._memory)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl<Input, X> Encoder<Input, X> {
    /// Capabilities, topology and tensor widths of this encoder.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Pack the call that embeds `inputs` on the host alone: the launches that take their rows, and
    /// each patch's place in the position table. It refuses rows of another width.
    pub fn metadata(&self, inputs: &[Input]) -> Result<Metadata<host::Dram>, Error> {
        (self.pack)(inputs)
    }

    fn with<N>(&self, root: Root) -> Encoder<Input, N> {
        Encoder {
            spec: self.spec,
            pack: self.pack,
            root,
            _memory: PhantomData,
        }
    }
}

impl Encoder<Image, host::Storage> {
    /// Validate `checkpoint`'s vision config and `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(registry::VISION_ENCODERS, checkpoint, &options)
    }
}

impl Encoder<Clip, host::Storage> {
    /// Validate `checkpoint`'s audio config and `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(registry::AUDIO_ENCODERS, checkpoint, &options)
    }
}

impl<Input> Encoder<Input, host::Storage> {
    /// Stage this encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Encoder<Input, host::Dram>, Error> {
        Ok(self.with(self.root.to_host(None)?))
    }

    /// Load this encoder's weights into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Encoder<Input, device::Dram>, Error> {
        Ok(self.with(self.root.to_device(device)?))
    }
}

impl<Input> Encoder<Input, host::Dram> {
    /// Upload this encoder's host weights into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Encoder<Input, device::Dram>, Error> {
        Ok(self.with(self.root.to_device(device)?))
    }

    /// Build a new host encoder from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<'a>(&self, updates: impl Into<HostTensors<'a>>) -> Result<Self, Error> {
        Ok(self.with(self.root.replace(None, updates.into())?))
    }

    /// Overwrite this host encoder atomically with the tensors of `updates`.
    pub fn overwrite<'a>(&mut self, updates: impl Into<HostTensors<'a>>) -> Result<(), Error> {
        self.root.overwrite(None, updates.into())
    }
}

impl<Input> Encoder<Input, device::Dram> {
    /// Download this encoder's weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Encoder<Input, host::Dram>, Error> {
        Ok(self.with(self.root.to_host(Some(device))?))
    }

    /// Build a new device encoder from the tensors of `updates`, by their checkpoint names,
    /// aliasing every other leaf zero-copy.
    pub fn replace<'a>(
        &self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<Self, Error> {
        Ok(self.with(self.root.replace(Some(device), updates.into())?))
    }

    /// Overwrite this device encoder in place with the tensors of `updates`, refusing shared
    /// aliases.
    pub fn overwrite<'a>(
        &mut self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<(), Error> {
        self.root.overwrite(Some(device), updates.into())
    }

    /// Embed the inputs `metadata` holds into rows of the language model's width, a tensor each in
    /// their order, returned once the device accepted the launches; it waits for no transfer.
    pub fn forward(&self, device: &mut Device, metadata: &Metadata) -> Result<Vec<Tensor>, Error> {
        self.root.forward(device, metadata)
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
}

fn open<Input>(
    candidates: &'static [Candidate<Options, Calls<Input>>],
    checkpoint: &Checkpoint,
    options: &Options,
) -> Result<Encoder<Input, host::Storage>, Error> {
    let listed = registry::select(candidates, checkpoint.view(), options)?;
    Ok(Encoder {
        spec: Spec {
            architecture: listed.architecture,
            size: listed.size,
            precision: Dtype::Bf16,
            chips: listed.chips,
            input: listed.calls.input,
            output: listed.calls.output,
        },
        pack: listed.calls.pack,
        root: (listed.calls.open)(checkpoint.clone(), listed.scope),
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
    use super::{Audio, Clip, Image, Options, Spec, Vision, rows};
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
            Err(Error::Unsupported { name, .. }) if name == "UnknownEncoder"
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
            Err(Error::Unsupported { name, .. }) if name == "Qwen3ForCausalLM"
        ));
        assert!(matches!(
            Audio::<host::Storage>::new(&checkpoint, qwen),
            Err(Error::Unsupported { name, .. }) if name == "Qwen3ForCausalLM"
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
            Tensor::<device::Dram>::empty(&device, shape.to_vec(), dtype)
        };
        let media = hold(&[2, 4], Dtype::Bf16)?;
        Image::new(media.clone(), vec![[0, 0], [1, 0]])?;
        Clip::new(media.clone())?;
        assert_eq!(rows::<m![4]>(&media)?.len(), 2);

        let refused = |error: Option<Error>| matches!(error, Some(Error::InvalidInput(_)));
        assert!(refused(rows::<m![8]>(&media).err()));
        for positions in [vec![[0, 0]], vec![[0, 0], [-1, 0]]] {
            assert!(refused(Image::new(media.clone(), positions).err()));
        }
        for (shape, dtype) in [(&[2, 4][..], Dtype::F16), (&[2], Dtype::Bf16)] {
            let media = hold(shape, dtype)?;
            assert!(refused(Image::new(media.clone(), vec![[0, 0]; 2]).err()));
            assert!(refused(Clip::new(media).err()));
        }
        Ok(())
    }
}
