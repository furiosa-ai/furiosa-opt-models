//! Qwen-Image's transformer and image decoder on two chips, for a framework that runs the rest of
//! the pipeline.
//!
//! - [`Transformer::load`] and [`Decoder::load`] check the config and the placement, then load the
//!   weights strictly: every tensor by name, dtype and shape.
//! - A request uploads its prompts once ([`Transformer::prompt`]) and computes the modulations of
//!   all its noise levels at once ([`Transformer::schedule`]), which reads each host weight once.
//! - A step uploads its modulations ([`Transformer::modulate`]), then takes one velocity a prompt.
//!   The scheduler and guidance stay in the framework.
//! - [`Decoder::decode`] turns the last latents into an image.

use crate::load;
use crate::registry::{Implementation, Pipeline};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::diffusion::qwen_image::autoencoder;
use furiosa_opt_models::models::diffusion::qwen_image::denoiser::{self, Modulations};
use furiosa_opt_models::models::diffusion::qwen_image::host::{Grid, Modulation};
use furiosa_opt_models::models::diffusion::qwen_image::weights::{Host, Weights};
use furiosa_opt_models::models::diffusion::qwen_image::{
    Autoencoder, CHIPS, Caption, Latent, Size,
};
use furiosa_opt_models::models::{Class, Family, Implements};
use furiosa_opt_models::tensor::memory::Hbm;
use furiosa_opt_std::prelude::{AxisName, Device, Placement};
use std::io;

/// The transformer's weights: the blocks in HBM, the modulations' on host.
pub struct Transformer {
    weights: Box<Weights<Hbm, Host>>,
}

/// A prompt on the device, its text padded to the smaller bucket that holds it.
pub struct Prompt(Bucket);

enum Bucket {
    Short(denoiser::Prompt<256>),
    Long(denoiser::Prompt<1024>),
}

/// The modulations of a request's steps, on host.
pub struct Schedule(Vec<Modulation>);

/// One step's modulations on the device.
pub struct Step(Modulations);

impl Implements for Transformer {
    const SIZE: &'static str = "20B";
    const CLASS: Class = Class {
        family: "qwen_image",
        name: "Transformer",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        scope(Size::<"20B">::parse(source.config()))
    }
}

impl Pipeline for Transformer {
    const CHIPS: usize = CHIPS;
    type Inputs = ();
    type Prepared = ();

    /// The config is the only document, which [`Implements::scope`] checks.
    fn inputs(_: &Checkpoint) -> Result<(), LoadError> {
        Ok(())
    }

    /// Weights go to HBM as they are read, so none are prepared on host.
    fn prepare(_: &Checkpoint, (): ()) -> Result<(), LoadError> {
        Ok(())
    }

    fn check_placement(placement: &Placement) -> Result<(), LoadError> {
        two_chips(placement)
    }
}

impl Transformer {
    /// Features of a prompt's token.
    pub const CAPTION: usize = Caption::SIZE;
    /// Features of a packed latent patch.
    pub const LATENT: usize = Latent::SIZE;

    /// Checks that the registry serves `checkpoint` with this transformer on `placement`.
    pub fn check(checkpoint: &Checkpoint, placement: &Placement) -> Result<(), LoadError> {
        let (name, implementations) = load::resolve_architecture(checkpoint, None)?;
        Implementation::choose_pipeline::<Self>(name, implementations, checkpoint)?;
        Self::check_placement(placement)
    }

    /// Loads the weights onto `device` after [`Self::check`].
    pub fn load(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self, LoadError> {
        Self::check(checkpoint, device.placement())?;
        Ok(Self {
            weights: Box::new(checkpoint.load(device)?),
        })
    }

    /// Uploads a prompt of `rows`, the text encoder's features of each token, for an image of
    /// `height` by `width` patches.
    pub async fn prompt(
        &self,
        device: &mut Device,
        height: usize,
        width: usize,
        rows: &[f32],
    ) -> io::Result<Prompt> {
        let grid = Grid { height, width };
        let bucket = if rows.len() <= 256 * Self::CAPTION {
            Bucket::Short(denoiser::Prompt::new(device, &self.weights, grid, rows).await?)
        } else {
            Bucket::Long(denoiser::Prompt::new(device, &self.weights, grid, rows).await?)
        };
        Ok(Prompt(bucket))
    }

    /// The modulations of `levels`, the noise level each step starts at, from 1 down to 0.
    pub fn schedule(&self, levels: &[f32]) -> Schedule {
        Schedule(Modulation::schedule(&self.weights, levels))
    }

    /// Uploads the modulations of step `step` of `schedule`.
    pub async fn modulate(
        &self,
        device: &mut Device,
        schedule: &Schedule,
        step: usize,
    ) -> io::Result<Step> {
        let Some(modulation) = schedule.0.get(step) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("step {step} of a schedule of {}", schedule.0.len()),
            ));
        };
        Ok(Step(Modulations::upload(device, modulation).await?))
    }

    /// The velocity of the packed `latents` under `prompt`, at the noise level of `step`.
    pub async fn velocity(
        &self,
        device: &mut Device,
        prompt: &Prompt,
        step: &Step,
        latents: &[f32],
    ) -> io::Result<Vec<f32>> {
        match &prompt.0 {
            Bucket::Short(prompt) => {
                prompt
                    .velocity(device, &self.weights, &step.0, latents)
                    .await
            }
            Bucket::Long(prompt) => {
                prompt
                    .velocity(device, &self.weights, &step.0, latents)
                    .await
            }
        }
    }
}

/// The autoencoder's image decoder, its weights in HBM.
pub struct Decoder(Box<autoencoder::Decoder>);

impl Implements for Decoder {
    /// Parameters of the published autoencoder, encoder included.
    const SIZE: &'static str = "127M";
    const CLASS: Class = Class {
        family: "qwen_image",
        name: "Decoder",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        scope(Autoencoder::parse(source.config()))
    }
}

impl Pipeline for Decoder {
    const CHIPS: usize = CHIPS;
    type Inputs = ();
    type Prepared = ();

    /// The config is the only document, which [`Implements::scope`] checks.
    fn inputs(_: &Checkpoint) -> Result<(), LoadError> {
        Ok(())
    }

    /// Weights go to HBM as they are read, so none are prepared on host.
    fn prepare(_: &Checkpoint, (): ()) -> Result<(), LoadError> {
        Ok(())
    }

    fn check_placement(placement: &Placement) -> Result<(), LoadError> {
        two_chips(placement)
    }
}

impl Decoder {
    /// Channels, rows and columns of the latents.
    pub const LATENTS: [usize; 3] = [Latent::SIZE / 4, autoencoder::LATENT, autoencoder::LATENT];
    /// Channels, rows and columns of the image.
    pub const IMAGE: [usize; 3] = [
        autoencoder::COLORS,
        autoencoder::PIXELS,
        autoencoder::PIXELS,
    ];

    /// Checks that the registry serves `checkpoint` with this decoder on `placement`.
    pub fn check(checkpoint: &Checkpoint, placement: &Placement) -> Result<(), LoadError> {
        let (name, implementations) = load::resolve_architecture(checkpoint, None)?;
        Implementation::choose_pipeline::<Self>(name, implementations, checkpoint)?;
        Self::check_placement(placement)
    }

    /// Loads the weights onto `device` after [`Self::check`].
    pub fn load(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self, LoadError> {
        Self::check(checkpoint, device.placement())?;
        Ok(Self(Box::new(checkpoint.load(device)?)))
    }

    /// The image of `latents`, both in channel, row, column order. The latents are scaled by the
    /// config's deviations and shifted by its means; the image lies between -1 and 1.
    pub async fn decode(&self, device: &mut Device, latents: &[f32]) -> io::Result<Vec<f32>> {
        self.0.decode(device, latents).await
    }
}

/// The scope of a checkpoint whose config parsed, the whole one, or why it is not served.
fn scope<T>(parsed: io::Result<T>) -> Result<&'static str, LoadError> {
    parsed.map(|_| "").map_err(|error| {
        let (name, reason) = ("config.json".into(), error.to_string());
        match error.kind() {
            io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
            _ => LoadError::InvalidData { name, reason },
        }
    })
}

fn two_chips(placement: &Placement) -> Result<(), LoadError> {
    if placement.chips.len() != CHIPS || placement.pes != (0..8) {
        return Err(LoadError::Unsupported {
            name: "placement".into(),
            reason: "Qwen-Image requires two chips with all eight PEs per chip".into(),
        });
    }
    Ok(())
}
