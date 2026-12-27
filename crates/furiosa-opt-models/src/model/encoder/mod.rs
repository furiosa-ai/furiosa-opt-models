//! Serve each modality a model's encoder supports: framework inputs become rows of the model's
//! output width, which the framework places at the media's placeholder tokens.
//!
//! - An [`Image`] is merged patches in HBM, one row each, with each patch's (x, y) position in its
//!   frame; the frames of a video are one image each, or one image of all their patches.
//! - [`Clip`] is frames of samples in HBM, one row each.
//! - [`Vision`] and [`Audio`] validate a checkpoint's config and [`Options`] in `Storage`, stage
//!   weights in `Host`, or load weights into `Hbm` to embed images and audio clips.
//!
//! These input types cover positioned patch features and audio-frame rows. Another processor input
//! form needs its own typed capability; the runtime API does not erase distinct media into a generic
//! container.

mod plan;
mod run;

pub(crate) use run::{CHIPS, serve_audio, serve_vision};

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::model::decoder::Rows;
use crate::registry::{self, ErasedEncoder, Implementation};
use crate::{Dtype, Hbm, Host, Storage, Tensor};
use furiosa_opt_std::prelude::*;
use std::fmt;
use std::marker::PhantomData;

/// Media encoder root of `Input` media, parameterized by memory ([`Storage`], [`Host`], or
/// [`Hbm`]).
pub struct Encoder<Input, M = Hbm> {
    config: Config,
    backend: Box<dyn ErasedEncoder<Input>>,
    _memory: PhantomData<M>,
}

/// Vision encoder root, which embeds each [`Image`].
pub type Vision<M = Hbm> = Encoder<Image, M>;

/// Audio encoder root, which embeds each [`Clip`].
pub type Audio<M = Hbm> = Encoder<Clip, M>;

impl<Input, M> fmt::Debug for Encoder<Input, M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Encoder")
            .field("memory", &self._memory)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<Input, M> Encoder<Input, M> {
    /// Topology and input/output widths of this encoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn with_backend<N>(&self, backend: Box<dyn ErasedEncoder<Input>>) -> Encoder<Input, N> {
        Encoder {
            config: self.config,
            backend,
            _memory: PhantomData,
        }
    }
}

impl Encoder<Image, Storage> {
    /// Validate `checkpoint`'s vision config and `options` without opening a device.
    pub fn from_checkpoint(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(checkpoint, options, "vision", Implementation::serve_vision)
    }
}

impl Encoder<Clip, Storage> {
    /// Validate `checkpoint`'s audio config and `options` without opening a device.
    pub fn from_checkpoint(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(checkpoint, options, "audio", Implementation::serve_audio)
    }
}

impl<Input> Encoder<Input, Storage> {
    /// Stage this encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Encoder<Input, Host>, Error> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    /// Load this encoder's weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Encoder<Input, Hbm>, Error> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }
}

impl<Input> Encoder<Input, Host> {
    /// Upload this encoder's host weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Encoder<Input, Hbm>, Error> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }

    /// Build a new host encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Self, Error> {
        Ok(self.with_backend(self.backend.replace(None, delta)?))
    }

    /// Overwrite this host encoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), Error> {
        self.backend.overwrite(None, delta)
    }
}

impl<Input> Encoder<Input, Hbm> {
    /// Download this encoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Encoder<Input, Host>, Error> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    /// Build a new HBM encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, device: &mut Device, delta: &Checkpoint) -> Result<Self, Error> {
        Ok(self.with_backend(self.backend.replace(Some(device), delta)?))
    }

    /// Overwrite this HBM encoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), Error> {
        self.backend.overwrite(Some(device), delta)
    }

    /// Embed `inputs` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        inputs: &[Input],
    ) -> Result<Vec<Tensor<HbmBuffer>>, Error> {
        self.backend.embed(device, inputs).await
    }
}

/// An image or a video's frames as a processor gives them: merged patches in HBM, one row each,
/// and each patch's (x, y) position in its frame.
#[derive(Clone, Debug)]
pub struct Image {
    patches: Tensor<HbmBuffer>,
    positions: Vec<[i32; 2]>,
}

impl Image {
    /// BF16 `patches`, `[count, width]`, one for each of `positions`; refuses a negative position,
    /// as a processor's padding patches are not an image's.
    pub fn new(patches: Tensor<HbmBuffer>, positions: Vec<[i32; 2]>) -> Result<Self, Error> {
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
    frames: Tensor<HbmBuffer>,
}

impl Clip {
    /// BF16 `frames`, `[count, width]`.
    pub fn new(frames: Tensor<HbmBuffer>) -> Result<Self, Error> {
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
) -> Result<Encoder<Input, Storage>, Error> {
    let asked = options.chips.map(registry::non_zero_chips).transpose()?;
    let named = options
        .architecture
        .as_deref()
        .map(registry::listed_architecture)
        .transpose()?;
    let source = checkpoint.view();
    let (architecture, implementations) = registry::resolve_architecture(source, named)?;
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
    let config = Config {
        chips,
        input: backend.input_width(),
        output: backend.output_width(),
    };
    Ok(Encoder {
        config,
        backend,
        _memory: PhantomData,
    })
}

/// Topology and tensor widths of a media encoder modality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub chips: usize,
    pub input: usize,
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
fn count(tensor: &Tensor<HbmBuffer>) -> Result<usize, Error> {
    match (tensor.dtype(), tensor.shape()) {
        (Dtype::Bf16, &[count, _]) => Ok(count),
        (dtype, shape) => Err(Error::InvalidInput(format!(
            "media are two-dimensional BF16 rows, not {dtype} {shape:?}"
        ))),
    }
}

/// The rows of `tensor`, refused unless each is of the width `Row` maps.
fn rows<Row: M>(tensor: &Tensor<HbmBuffer>) -> Result<Rows<bf16, Row>, Error> {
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
    use super::{Audio, Clip, Config, Image, Options, Vision};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::{Dtype, Hbm, Host, Storage, Tensor};
    use furiosa_opt_std::prelude::*;
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    /// `Vision` and `Audio` roots resolve modality widths from config alone and refuse invalid or
    /// unsupported options before opening a device.
    #[test]
    fn constructs_stateless_encoder_without_a_device() {
        assert_handle_traits::<Vision<Storage>>();
        assert_handle_traits::<Vision<Host>>();
        assert_handle_traits::<Vision<Hbm>>();
        assert_handle_traits::<Audio<Storage>>();
        assert_handle_traits::<Audio<Host>>();
        assert_handle_traits::<Audio<Hbm>>();
        assert_handle_traits::<Image>();
        assert_handle_traits::<Clip>();

        let checkpoint = Checkpoint::default().with_config(json!({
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
        }));

        let vision_config = Config {
            chips: 1,
            input: 6912,
            output: 3840,
        };
        let audio_config = Config {
            chips: 1,
            input: 640,
            output: 3840,
        };
        assert_eq!(
            *Vision::<Storage>::from_checkpoint(&checkpoint, Options::new())
                .unwrap()
                .config(),
            vision_config
        );
        assert_eq!(
            *Audio::<Storage>::from_checkpoint(&checkpoint, Options::new())
                .unwrap()
                .config(),
            audio_config
        );

        assert!(matches!(
            Vision::<Storage>::from_checkpoint(&checkpoint, Options::new().chips(0)),
            Err(Error::InvalidInput(reason)) if reason.starts_with("chips: ")
        ));
        assert!(matches!(
            Vision::<Storage>::from_checkpoint(&checkpoint, Options::new().architecture("UnknownEncoder")),
            Err(Error::InvalidInput(reason)) if reason.starts_with("UnknownEncoder: ")
        ));
        let two_chips = Options::new().chips(2);
        let qwen = Options::new().architecture("Qwen3ForCausalLM");
        let missing_arch = Checkpoint::default().with_config(json!({}));
        assert!(matches!(
            Vision::<Storage>::from_checkpoint(&checkpoint, two_chips.clone()),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Audio::<Storage>::from_checkpoint(&checkpoint, two_chips),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Vision::<Storage>::from_checkpoint(&checkpoint, qwen.clone()),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<Storage>::from_checkpoint(&checkpoint, qwen),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Vision::<Storage>::from_checkpoint(&missing_arch, Options::new()),
            Err(Error::InvalidData { .. })
        ));
        assert!(matches!(
            Audio::<Storage>::from_checkpoint(&missing_arch, Options::new()),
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
            Tensor::<HbmBuffer>::new(buffer, shape.to_vec(), dtype)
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
