//! Host-staged weight trees for H3's denoiser, media decoders, and text encoder.

use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::Inputs;
use crate::checkpoint::{Children, Load, Loader, View, clone_host, replace_host, to_host};
use crate::tensor::{Lazy, Staged};
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::Denoiser;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::DEFAULT_MAX_TEXT;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, video};

/// Partial weight updates parsed from a tensor map under the pipeline's component prefixes.
pub(crate) struct Delta {
    pub(super) denoiser: Denoiser<crate::tensor::Delta>,
    pub(super) video: video::Decoder<Chips, crate::tensor::Delta>,
    pub(super) audio: audio::Decoder<Chips, crate::tensor::Delta>,
    pub(super) text: super::text::Delta,
}

impl Delta {
    pub(crate) fn from_inputs(updates: View<'_>, inputs: &Inputs) -> Result<Self, Error> {
        Loader::delta(updates).strict(|loader| {
            let text = super::text::Weights::load_delta(loader, inputs)?;
            let layout = inputs.layout();
            let mut children = Children::default();
            let denoiser = children.ask(loader.field(
                "denoiser",
                layout.transformer().tensor_prefix(),
                |l| {
                    l.ignore("rope.inv_freq");
                    Denoiser::<crate::tensor::Delta>::load(l)
                },
            ))?;
            let video =
                children.ask(
                    loader.field("video", layout.video_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            l.ignore("encoder");
                            l.ignore("quant_conv");
                            l.ignore("decoder.mask_token");
                            video::Decoder::<Chips, crate::tensor::Delta>::load(l)
                        })
                    }),
                )?;
            let audio =
                children.ask(
                    loader.field("audio", layout.audio_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            for prefix in ["encoder", "pre_block", "logs_proj", "mean_proj"] {
                                l.ignore(prefix);
                            }
                            audio::Decoder::<Chips, crate::tensor::Delta>::load(l)
                        })
                    }),
                )?;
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
pub(crate) struct Prepared {
    pub(super) inputs: Inputs,
    pub(super) denoiser: Denoiser<Staged>,
    pub(super) video: video::Decoder<Chips, Staged>,
    pub(super) audio: audio::Decoder<Chips, Staged>,
    pub(super) text: super::text::Weights,
}

/// Shares every host leaf.
impl Clone for Prepared {
    fn clone(&self) -> Self {
        Self {
            inputs: self.inputs.clone(),
            denoiser: clone_host::<Denoiser>(&self.denoiser),
            video: clone_host::<video::Decoder>(&self.video),
            audio: clone_host::<audio::Decoder>(&self.audio),
            text: self.text.clone(),
        }
    }
}

impl Prepared {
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
    /// Reuses checked documents from the open boundary; no second sidecar read.
    pub(crate) fn from_inputs(source: View<'_>, inputs: Inputs) -> Result<Self, Error> {
        Loader::new(source).strict(|loader| {
            // Check text capacity first so invalid capacities fail before reading larger trees.
            let text = super::text::Weights::load(loader, &inputs, DEFAULT_MAX_TEXT)?;
            let layout = inputs.layout();
            let mut children = Children::default();
            let denoiser = children.ask(loader.field(
                "denoiser",
                layout.transformer().tensor_prefix(),
                |l| {
                    // Rotations come from rope_theta; ignore the stored inverse-frequency buffer.
                    l.ignore("rope.inv_freq");
                    Denoiser::<Lazy>::load(l)
                },
            ))?;
            let video =
                children.ask(
                    loader.field("video", layout.video_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            l.ignore("encoder");
                            l.ignore("quant_conv");
                            l.ignore("decoder.mask_token");
                            video::Decoder::<Chips, Lazy>::load(l)
                        })
                    }),
                )?;
            let audio =
                children.ask(
                    loader.field("audio", layout.audio_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            for prefix in ["encoder", "pre_block", "logs_proj", "mean_proj"] {
                                l.ignore(prefix);
                            }
                            audio::Decoder::<Chips, Lazy>::load(l)
                        })
                    }),
                )?;
            let ((denoiser, video), audio) = children.node(denoiser.zip(video).zip(audio))?;
            let denoiser = to_host::<Denoiser>(&denoiser)?;
            let video = to_host::<video::Decoder>(&video)?;
            let audio = to_host::<audio::Decoder>(&audio)?;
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
