//! Host-staged weight trees for H3's denoiser, media decoders, and text encoder.

use crate::Error;
use crate::checkpoint::config::minimax_h3::Inputs;
use crate::checkpoint::transfer::{replace_host, share_host, stage};
use crate::checkpoint::{self, Children, Host, Load, Loader, Storage, View};
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::Denoiser;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, video};

/// Partial weight updates parsed from a tensor map under the pipeline's component prefixes.
pub(crate) struct Delta {
    pub(super) denoiser: Denoiser<checkpoint::Delta>,
    pub(super) video: video::Decoder<Chips, checkpoint::Delta>,
    pub(super) audio: audio::Decoder<Chips, checkpoint::Delta>,
    pub(super) text: super::text::Delta,
}

impl Delta {
    pub(crate) fn from_inputs(updates: View<'_>, inputs: &Inputs) -> Result<Self, Error> {
        Loader::delta(updates).strict(|loader| {
            let text = super::text::Parameters::load_delta(loader, inputs)?;
            let layout = inputs.layout.clone();
            let mut children = Children::default();
            let denoiser =
                children.ask(loader.field("denoiser", &layout.transformer.prefix, |l| {
                    l.ignore("rope.inv_freq");
                    Denoiser::<checkpoint::Delta>::load(l)
                }))?;
            let video = children.ask(loader.field("video", &layout.video_vae.prefix, |l| {
                l.strict(|l| {
                    l.ignore("encoder");
                    l.ignore("quant_conv");
                    l.ignore("decoder.mask_token");
                    video::Decoder::<Chips, checkpoint::Delta>::load(l)
                })
            }))?;
            let audio = children.ask(loader.field("audio", &layout.audio_vae.prefix, |l| {
                l.strict(|l| {
                    for prefix in ["encoder", "pre_block", "logs_proj", "mean_proj"] {
                        l.ignore(prefix);
                    }
                    audio::Decoder::<Chips, checkpoint::Delta>::load(l)
                })
            }))?;
            let ((denoiser, video), audio) = children.node(denoiser.zip(video).zip(audio))?;
            Ok(Self {
                denoiser,
                video,
                audio,
                text,
            })
        })
    }
}

/// One strict traversal prepares all pipeline weights in host memory without opening a device.
pub(crate) struct HostParameters {
    pub(super) inputs: Inputs,
    pub(super) denoiser: Denoiser<Host>,
    pub(super) video: video::Decoder<Chips, Host>,
    pub(super) audio: audio::Decoder<Chips, Host>,
    pub(super) text: super::text::Parameters,
}

/// Shares every host leaf.
impl Clone for HostParameters {
    fn clone(&self) -> Self {
        Self {
            inputs: self.inputs.clone(),
            denoiser: share_host::<Denoiser>(&self.denoiser),
            video: share_host::<video::Decoder>(&self.video),
            audio: share_host::<audio::Decoder>(&self.audio),
            text: self.text.clone(),
        }
    }
}

impl HostParameters {
    pub(crate) fn replace(&self, updates: View<'_>) -> Result<Self, Error> {
        let delta = Delta::from_inputs(updates, &self.inputs)?;
        Ok(Self {
            inputs: self.inputs.clone(),
            denoiser: replace_host::<Denoiser>(&self.denoiser, &delta.denoiser)?,
            video: replace_host::<video::Decoder>(&self.video, &delta.video)?,
            audio: replace_host::<audio::Decoder>(&self.audio, &delta.audio)?,
            text: self.text.replace(&delta.text)?,
        })
    }

    /// Stages the weights of `source`, whose documents say `inputs`.
    pub(crate) fn from_inputs(source: View<'_>, inputs: Inputs) -> Result<Self, Error> {
        Loader::new(source).strict(|loader| {
            // Load the encoder first so a short position limit fails before reading larger trees.
            let text = super::text::Parameters::load(loader, &inputs)?;
            let layout = inputs.layout.clone();
            let mut children = Children::default();
            let denoiser =
                children.ask(loader.field("denoiser", &layout.transformer.prefix, |l| {
                    // Rotations come from rope_theta; ignore the stored inverse-frequency buffer.
                    l.ignore("rope.inv_freq");
                    Denoiser::<Storage>::load(l)
                }))?;
            let video = children.ask(loader.field("video", &layout.video_vae.prefix, |l| {
                l.strict(|l| {
                    l.ignore("encoder");
                    l.ignore("quant_conv");
                    l.ignore("decoder.mask_token");
                    video::Decoder::<Chips, Storage>::load(l)
                })
            }))?;
            let audio = children.ask(loader.field("audio", &layout.audio_vae.prefix, |l| {
                l.strict(|l| {
                    for prefix in ["encoder", "pre_block", "logs_proj", "mean_proj"] {
                        l.ignore(prefix);
                    }
                    audio::Decoder::<Chips, Storage>::load(l)
                })
            }))?;
            let ((denoiser, video), audio) = children.node(denoiser.zip(video).zip(audio))?;
            let denoiser = stage::<Denoiser>(&denoiser)?;
            let video = stage::<video::Decoder>(&video)?;
            let audio = stage::<audio::Decoder>(&audio)?;
            Ok(Self {
                inputs,
                denoiser,
                video,
                audio,
                text,
            })
        })
    }
}
