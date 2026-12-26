//! Host-staged weight trees for H3's denoiser, media decoders, and text encoder.

use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::Inputs;
use crate::checkpoint::{Checkpoint, Children, Load, Loader, clone_host, to_host};
use crate::tensor::{Host, Storage};
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::Denoiser;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::DEFAULT_MAX_TEXT;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, video};

/// One strict traversal prepares all pipeline weights in host memory without opening a device.
pub(crate) struct Prepared {
    pub(super) inputs: Inputs,
    pub(super) denoiser: Denoiser<Host>,
    pub(super) video: video::Decoder<Chips, Host>,
    pub(super) audio: audio::Decoder<Chips, Host>,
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
    /// Reuses checked documents from the open boundary; no second sidecar read.
    pub(crate) fn from_inputs(source: &Checkpoint, inputs: Inputs) -> Result<Self, Error> {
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
                    Denoiser::<Storage>::load(l)
                },
            ))?;
            let video =
                children.ask(
                    loader.field("video", layout.video_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            l.ignore("encoder");
                            l.ignore("quant_conv");
                            l.ignore("decoder.mask_token");
                            video::Decoder::<Chips, Storage>::load(l)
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
                            audio::Decoder::<Chips, Storage>::load(l)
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
