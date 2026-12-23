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

macro_rules! define_encoder {
    (
        name: $name:ident,
        modality: $modality:literal,
        input: $input:ty,
        param: $param:ident,
        serve: $serve:path,
    ) => {
        #[doc = concat!("Three-tier ", $modality, " encoder root ([`Storage`], [`Host`], or [`Hbm`]).")]
        pub struct $name<M = Hbm> {
            config: Config,
            backing: super::Backing<$input>,
            _tier: std::marker::PhantomData<M>,
        }

        impl<M> $name<M> {
            #[doc = concat!("Topology and input/output widths of this ", $modality, " encoder.")]
            pub fn config(&self) -> &Config {
                &self.config
            }

            fn with_backing<N>(&self, backing: super::Backing<$input>) -> $name<N> {
                $name {
                    config: self.config,
                    backing,
                    _tier: std::marker::PhantomData,
                }
            }
        }

        impl $name<Storage> {
            #[doc = concat!("Validate `checkpoint`'s ", $modality, " config and `options` without opening a device.")]
            pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
                let (config, backing) =
                    super::Backing::open(checkpoint, options, $modality, $serve)?;
                Ok(Self {
                    config,
                    backing,
                    _tier: std::marker::PhantomData,
                })
            }

            #[doc = concat!("Stage this ", $modality, " encoder's weights into host memory.")]
            pub fn to_host(&self) -> Result<$name<Host>, LoadError> {
                let (served, scope, checkpoint) = self.backing.storage();
                Ok(self.with_backing(super::Backing::Host(served.load_host(checkpoint, scope)?)))
            }

            #[doc = concat!("Load this ", $modality, " encoder's weights into HBM of `device`.")]
            pub fn to_hbm(&self, device: &mut Device) -> Result<$name<Hbm>, LoadError> {
                let (served, scope, checkpoint) = self.backing.storage();
                let loaded = served.load_hbm(device, checkpoint, scope)?;
                Ok(self.with_backing(super::Backing::Hbm(crate::load::HbmWeights::new(loaded))))
            }
        }

        impl $name<Host> {
            #[doc = concat!("Upload this ", $modality, " encoder's host weights into HBM of `device`.")]
            pub fn to_hbm(&self, device: &mut Device) -> Result<$name<Hbm>, LoadError> {
                Transfer::transfer(self, device, Hbm)
            }

            #[doc = concat!("Build a new host ", $modality, " encoder replacing leaves in `delta` zero-copy.")]
            pub fn replace(&self, delta: &Checkpoint) -> Result<$name<Host>, LoadError> {
                Ok(self.with_backing(super::Backing::Host(self.backing.host().replace(delta)?)))
            }

            #[doc = concat!("Overwrite this host ", $modality, " encoder atomically from `delta`.")]
            pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
                *self = self.replace(delta)?;
                Ok(())
            }
        }

        impl Transfer<Hbm> for $name<Host> {
            type Output = $name<Hbm>;
            type Error = LoadError;

            fn transfer(&self, device: &mut Device, _: Hbm) -> Result<$name<Hbm>, LoadError> {
                let loaded = self.backing.host().to_hbm(device)?;
                Ok(self.with_backing(super::Backing::Hbm(crate::load::HbmWeights::new(loaded))))
            }
        }

        impl $name<Hbm> {
            #[doc = concat!("Download this ", $modality, " encoder's HBM weights into host memory.")]
            pub fn to_host(&self, device: &mut Device) -> Result<$name<Host>, LoadError> {
                Transfer::transfer(self, device, Host)
            }

            #[doc = concat!("Build a new HBM ", $modality, " encoder replacing leaves in `delta` zero-copy.")]
            pub fn replace(
                &self,
                device: &mut Device,
                delta: &Checkpoint,
            ) -> Result<$name<Hbm>, LoadError> {
                let backing = self
                    .backing
                    .hbm()
                    .replace(|loaded| loaded.replace(device, delta))?;
                Ok(self.with_backing(super::Backing::Hbm(backing)))
            }

            #[doc = concat!("Overwrite this HBM ", $modality, " encoder in place from `delta`, refusing shared aliases.")]
            pub fn overwrite(
                &mut self,
                device: &mut Device,
                delta: &Checkpoint,
            ) -> Result<(), LoadError> {
                self.backing
                    .hbm_mut()
                    .overwrite(|loaded| loaded.overwrite(device, delta))
            }
        }

        impl Transfer<Host> for $name<Hbm> {
            type Output = $name<Host>;
            type Error = LoadError;

            fn transfer(&self, device: &mut Device, _: Host) -> Result<$name<Host>, LoadError> {
                let loaded = self.backing.hbm().check_load()?.to_host(device)?;
                Ok(self.with_backing(super::Backing::Host(loaded)))
            }
        }

        impl<'a> AsyncModule<&'a [$input], (), ()> for $name<Hbm> {
            type Output = Vec<Tensor<Hbm>>;

            async fn forward(
                &self,
                device: &mut Device,
                (): (),
                (): (),
                $param: &'a [$input],
            ) -> io::Result<Vec<Tensor<Hbm>>> {
                self.backing.hbm().check_io()?.embed(device, $param).await
            }
        }
    };
}

pub mod audio;
mod plan;
mod run;
pub mod vision;

pub use audio::Audio;
pub(crate) use run::{Embed, serve};
pub use vision::Vision;

use crate::decoder::Rows;
use crate::load;
use crate::registry::Implementation;
use crate::{Hbm, Tensor};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_std::prelude::*;
use std::io;
use std::num::NonZeroUsize;
use std::pin::Pin;

/// An image or a video's frames as a processor gives them: merged patches in HBM, one row each,
/// and each patch's (x, y) position in its frame.
pub struct Image {
    patches: HbmBuffer,
    positions: Vec<[i32; 2]>,
}

impl Image {
    /// The patches stored from the start of `patches`, one for each of `positions`; refuses a
    /// negative position, as a processor's padding patches are not an image's.
    pub fn new(patches: HbmBuffer, positions: Vec<[i32; 2]>) -> io::Result<Self> {
        if positions.iter().flatten().any(|&coordinate| coordinate < 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a patch position is negative: pass the image's valid patches only",
            ));
        }
        Ok(Self { patches, positions })
    }

    /// The image's patches, of the width `Row` maps.
    fn patches<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.patches, self.positions.len())
    }
}

/// Audio as a processor gives it: frames of samples in HBM, one row each.
pub struct Clip {
    frames: HbmBuffer,
    count: usize,
}

impl Clip {
    /// The first `count` frames stored from the start of `frames`.
    pub fn new(frames: HbmBuffer, count: usize) -> Self {
        Self { frames, count }
    }

    /// The clip's frames, of the width `Row` maps.
    fn frames<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.frames, self.count)
    }
}

pub(super) enum Backing<I> {
    Storage {
        served: Box<dyn Served<I>>,
        scope: &'static str,
        checkpoint: Checkpoint,
    },
    Host(Box<dyn LoadedHost<I>>),
    Hbm(load::HbmWeights<Box<dyn LoadedHbm<I>>>),
}

impl<I> Backing<I> {
    pub(super) fn open(
        checkpoint: &Checkpoint,
        options: Options,
        modality: &'static str,
        serve: fn(&Implementation) -> Option<Box<dyn Served<I>>>,
    ) -> Result<(Config, Self), LoadError> {
        let (architecture, implementations) =
            load::resolve_architecture(checkpoint, options.architecture)?;
        let (implementation, scope) =
            Implementation::choose_encoder(architecture, implementations, checkpoint)?;
        let chips = implementation.chips();
        if options.chips.is_some_and(|chosen| chosen.get() != chips) {
            return Err(LoadError::Unsupported {
                name: "chips".into(),
                reason: "every implementation runs on one chip".into(),
            });
        }
        let served = serve(implementation).ok_or_else(|| LoadError::Unsupported {
            name: modality.into(),
            reason: format!("this encoder has no {modality} path"),
        })?;
        let config = Config {
            chips,
            input: served.input_width(),
            output: served.output_width(),
        };
        Ok((
            config,
            Self::Storage {
                served,
                scope,
                checkpoint: checkpoint.clone(),
            },
        ))
    }

    pub(super) fn storage(&self) -> (&dyn Served<I>, &'static str, &Checkpoint) {
        let Self::Storage {
            served,
            scope,
            checkpoint,
        } = self
        else {
            unreachable!("storage tier holds a checkpoint");
        };
        (served.as_ref(), scope, checkpoint)
    }

    pub(super) fn host(&self) -> &dyn LoadedHost<I> {
        let Self::Host(loaded) = self else {
            unreachable!("host tier holds host weights");
        };
        loaded.as_ref()
    }

    pub(super) fn hbm(&self) -> &load::HbmWeights<Box<dyn LoadedHbm<I>>> {
        let Self::Hbm(loaded) = self else {
            unreachable!("HBM tier holds device weights");
        };
        loaded
    }

    pub(super) fn hbm_mut(&mut self) -> &mut load::HbmWeights<Box<dyn LoadedHbm<I>>> {
        let Self::Hbm(loaded) = self else {
            unreachable!("HBM tier holds device weights");
        };
        loaded
    }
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
#[derive(Clone, Debug, Default)]
pub struct Options {
    chips: Option<NonZeroUsize>,
    architecture: Option<&'static str>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected encoder allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, LoadError> {
        Ok(Self {
            chips: Some(load::non_zero_chips(chips)?),
            ..self
        })
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self {
            architecture: Some(load::listed_architecture(name)?),
            ..self
        })
    }
}

/// Host-tier loaded encoder weights supporting HBM upload and checkpoint deltas.
pub(crate) trait LoadedHost<I>: Send + Sync {
    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn LoadedHbm<I>>, LoadError>;
    fn replace(&self, delta: &Checkpoint) -> Result<Box<dyn LoadedHost<I>>, LoadError>;
}

/// HBM-tier loaded encoder weights supporting execution, host download, and checkpoint deltas.
pub(crate) trait LoadedHbm<I>: Send + Sync {
    fn to_host(&self, device: &mut Device) -> Result<Box<dyn LoadedHost<I>>, LoadError>;
    fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn LoadedHbm<I>>, LoadError>;
    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError>;
    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [I],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>>;
}

/// Stateless modality backend stored in the storage tier of [`Vision`] or [`Audio`].
pub(crate) trait Served<I>: Send + Sync {
    fn input_width(&self) -> usize;
    fn output_width(&self) -> usize;
    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn LoadedHost<I>>, LoadError>;
    fn load_hbm(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn LoadedHbm<I>>, LoadError>;
}

/// The first `count` rows of `buffer`, refused unless the buffer holds exactly them.
fn rows<Row: M>(buffer: &HbmBuffer, count: usize) -> io::Result<Rows<bf16, Row>> {
    let bytes = count
        .checked_mul(Rows::<bf16, Row>::bytes())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "media input size overflows usize",
            )
        })?;
    if buffer.size() != bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} bytes do not hold {count} rows of {} BF16 values",
                buffer.size(),
                Row::SIZE
            ),
        ));
    }
    Rows::new(buffer, 0..count)
}

#[cfg(test)]
mod tests {
    use super::{Audio, Config, Options, Vision};
    use crate::transfer::{Hbm, Host, Storage};
    use furiosa_opt_models::load::{Checkpoint, LoadError};
    use serde_json::json;

    fn assert_send_sync<T: Send + Sync>() {}

    /// `Vision` and `Audio` roots resolve modality widths from config alone and refuse invalid or
    /// unsupported options before opening a device.
    #[test]
    fn constructs_stateless_encoder_without_a_device() {
        assert_send_sync::<Vision<Storage>>();
        assert_send_sync::<Vision<Host>>();
        assert_send_sync::<Vision<Hbm>>();
        assert_send_sync::<Audio<Storage>>();
        assert_send_sync::<Audio<Host>>();
        assert_send_sync::<Audio<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::new(
            empty.path(),
            Some(json!({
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
            })),
        )
        .unwrap();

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
            *Vision::<Storage>::open(&checkpoint, Options::new())
                .unwrap()
                .config(),
            vision_config
        );
        assert_eq!(
            *Audio::<Storage>::open(&checkpoint, Options::new())
                .unwrap()
                .config(),
            audio_config
        );

        assert!(matches!(
            Options::new().chips(0),
            Err(LoadError::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Options::new().architecture("UnknownEncoder"),
            Err(LoadError::InvalidData { name, .. }) if name == "UnknownEncoder"
        ));
        let two_chips = Options::new().chips(2).unwrap();
        let qwen = Options::new().architecture("Qwen3ForCausalLM").unwrap();
        let missing_arch = Checkpoint::new(empty.path(), Some(json!({}))).unwrap();
        assert!(matches!(
            Vision::<Storage>::open(&checkpoint, two_chips.clone()),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&checkpoint, two_chips),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&checkpoint, qwen.clone()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&checkpoint, qwen),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&missing_arch, Options::new()),
            Err(LoadError::InvalidData { .. })
        ));
        assert!(matches!(
            Audio::<Storage>::open(&missing_arch, Options::new()),
            Err(LoadError::InvalidData { .. })
        ));
    }
}
