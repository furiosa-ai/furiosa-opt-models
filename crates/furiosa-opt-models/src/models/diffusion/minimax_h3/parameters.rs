//! Host-staged weight trees for H3's denoiser, media decoders, and text encoder.

use crate::Error;
use crate::checkpoint::config::diffusion::minimax_h3::Inputs;
use crate::checkpoint::tree::{replace_host, share_host, stage};
use crate::checkpoint::{self, Children, Load, Loader, Staged, Stored, View};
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
    pub(super) denoiser: Denoiser<Staged>,
    pub(super) video: video::Decoder<Chips, Staged>,
    pub(super) audio: audio::Decoder<Chips, Staged>,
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
                    Denoiser::<Stored>::load(l)
                }))?;
            let video = children.ask(loader.field("video", &layout.video_vae.prefix, |l| {
                l.strict(|l| {
                    l.ignore("encoder");
                    l.ignore("quant_conv");
                    l.ignore("decoder.mask_token");
                    video::Decoder::<Chips, Stored>::load(l)
                })
            }))?;
            let audio = children.ask(loader.field("audio", &layout.audio_vae.prefix, |l| {
                l.strict(|l| {
                    for prefix in ["encoder", "pre_block", "logs_proj", "mean_proj"] {
                        l.ignore(prefix);
                    }
                    audio::Decoder::<Chips, Stored>::load(l)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::config::diffusion::minimax_h3::{check, tests::documents};
    use crate::{Dtype, Tensor, host};
    use std::collections::BTreeMap;

    /// An update reads the weights of any component without a document, passes over those no
    /// component reads, and refuses a name or a shape the pipeline does not hold.
    #[test]
    fn parses_an_update_of_some_weights() {
        // An unoptimized build moves the trees through frames larger than a test thread's stack.
        let parse = std::thread::Builder::new().stack_size(64 << 20);
        let parsed = parse.spawn(check_update).unwrap().join().unwrap();
        parsed.unwrap();
    }

    fn check_update() -> Result<(), Error> {
        let inputs = check(documents().view())?;
        let parse = |name: &str, shape: &[usize]| {
            let bytes = vec![0; Dtype::Bf16.size() * shape.iter().product::<usize>()];
            let stored =
                Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::Bf16).unwrap();
            let updates = BTreeMap::from([(name.to_owned(), stored)]);
            Delta::from_inputs(View::from_tensors(&updates), &inputs)
        };
        let gate = "video_vae.source.decoder.transformer_blocks.0.norm1.weight";
        let delta = parse(gate, &[2048])?;
        assert!(delta.video.layers[0].norm1.weight.tensor.is_some());
        assert!(delta.video.layers[1].norm1.weight.tensor.is_none());
        for ignored in [
            "transformer.rope.inv_freq",
            "video_vae.source.encoder.weight",
            "video_vae.source.quant_conv.weight",
            "video_vae.source.decoder.mask_token",
            "audio_vae.encoder.weight",
            "audio_vae.pre_block.weight",
            "audio_vae.logs_proj.weight",
            "audio_vae.mean_proj.weight",
            "text_encoder.lm_head.weight",
            "text_encoder.model.visual.weight",
            "text_encoder.model.language_model.layers.63.weight",
        ] {
            parse(ignored, &[1])?;
        }
        for unread in ["video_vae.decoder.weight", "transformer.other", "other"] {
            assert!(matches!(
                parse(unread, &[1]),
                Err(Error::Unexpected(names)) if names == [unread]
            ));
        }
        assert!(matches!(
            parse(gate, &[1024]),
            Err(Error::InvalidData { name, .. }) if name == gate
        ));
        Ok(())
    }
}
