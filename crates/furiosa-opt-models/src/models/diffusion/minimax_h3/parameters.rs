//! Host-staged weight trees for H3's denoiser, media decoders, and text encoder.

use super::text;
use crate::Error;
use crate::checkpoint::config::diffusion::minimax_h3::{Inputs, Layout};
use crate::checkpoint::pipeline::Component;
use crate::checkpoint::tree::{replace_host, share_host, stage};
use crate::checkpoint::{self, Children, Load, Loader, Staged, Stored, View};
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::Denoiser;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, video};

/// The weights of `layout` beside the text encoder's, each a tree of its component's.
fn components<Denoiser: Load, Video: Load, Audio: Load>(
    loader: &mut Loader<'_>,
    layout: &Layout,
) -> Result<(Denoiser, Video, Audio), Error> {
    /// A component's tree, whose weights under `unread` no component reads.
    fn component<T: Load>(
        loader: &mut Loader<'_>,
        tree: &str,
        component: &Component,
        unread: &[&str],
    ) -> Result<T, Error> {
        loader.field(tree, &component.prefix, |l| {
            l.strict(|l| {
                for prefix in unread {
                    l.ignore(prefix);
                }
                T::load(l)
            })
        })
    }

    let mut children = Children::default();
    // Rotations come from the config's base, not the stored inverse frequencies.
    let unread = ["rope.inv_freq"];
    let denoiser = children.ask(component(loader, "denoiser", &layout.transformer, &unread))?;
    let unread = ["encoder", "quant_conv", "decoder.mask_token"];
    let video = children.ask(component(loader, "video", &layout.video_vae, &unread))?;
    let unread = ["encoder", "pre_block", "logs_proj", "mean_proj"];
    let audio = children.ask(component(loader, "audio", &layout.audio_vae, &unread))?;
    let ((denoiser, video), audio) = children.node(denoiser.zip(video).zip(audio))?;
    Ok((denoiser, video, audio))
}

/// Partial weight updates parsed from a tensor map under the pipeline's component prefixes.
pub(crate) struct Delta {
    pub(super) denoiser: Denoiser<checkpoint::Delta>,
    pub(super) video: video::Decoder<Chips, checkpoint::Delta>,
    pub(super) audio: audio::Decoder<Chips, checkpoint::Delta>,
    pub(super) text: text::Delta,
}

impl Delta {
    pub(super) fn read(updates: View<'_>, inputs: &Inputs) -> Result<Self, Error> {
        Loader::delta(updates).strict(|loader| {
            let text = text::Parameters::load_delta(loader, inputs)?;
            let (denoiser, video, audio) = components(loader, &inputs.layout)?;
            Ok(Self {
                denoiser,
                video,
                audio,
                text,
            })
        })
    }
}

/// The weights of a whole pipeline in host memory.
pub(crate) struct HostParameters {
    pub(super) denoiser: Denoiser<Staged>,
    pub(super) video: video::Decoder<Chips, Staged>,
    pub(super) audio: audio::Decoder<Chips, Staged>,
    pub(super) text: text::Parameters,
}

/// Shares every host leaf.
impl Clone for HostParameters {
    fn clone(&self) -> Self {
        Self {
            denoiser: share_host::<Denoiser>(&self.denoiser),
            video: share_host::<video::Decoder>(&self.video),
            audio: share_host::<audio::Decoder>(&self.audio),
            text: self.text.clone(),
        }
    }
}

impl HostParameters {
    pub(super) fn replace(&self, delta: &Delta) -> Result<Self, Error> {
        Ok(Self {
            denoiser: replace_host::<Denoiser>(&self.denoiser, &delta.denoiser)?,
            video: replace_host::<video::Decoder>(&self.video, &delta.video)?,
            audio: replace_host::<audio::Decoder>(&self.audio, &delta.audio)?,
            text: self.text.replace(&delta.text)?,
        })
    }

    /// Stages the weights of `source`, whose documents say `inputs`, in one strict traversal.
    pub(super) fn read(source: View<'_>, inputs: &Inputs) -> Result<Self, Error> {
        Loader::new(source).strict(|loader| {
            // Load the encoder first so a short position limit fails before reading larger trees.
            let text = text::Parameters::load(loader, inputs)?;
            let (denoiser, video, audio): (
                Denoiser<Stored>,
                video::Decoder<Chips, Stored>,
                audio::Decoder<Chips, Stored>,
            ) = components(loader, &inputs.layout)?;
            Ok(Self {
                denoiser: stage::<Denoiser>(&denoiser)?,
                video: stage::<video::Decoder>(&video)?,
                audio: stage::<audio::Decoder>(&audio)?,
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
            Delta::read(View::from_tensors(&updates), &inputs)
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
