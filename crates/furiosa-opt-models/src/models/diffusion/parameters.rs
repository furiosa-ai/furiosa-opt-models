//! The parameter trees of a pipeline's text encoder, denoiser and media decoders.

use crate::checkpoint::config::diffusion::minimax_h3::{Inputs, Layout};
use crate::checkpoint::pipeline::Component;
use crate::checkpoint::tree::{replace_host, share_host, stage};
use crate::checkpoint::{Children, Load, Loader, View};
use crate::{Error, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    Chips, DEFAULT_MAX_TEXT, Denoiser,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio_vae, text_encoder, video_vae};
use furiosa_opt_kernels::tensor::memory::Memory;

/// The parameters of a whole pipeline in memory `X`, a tree a component.
pub(crate) struct Trees<X: Memory> {
    pub(super) denoiser: Denoiser<X>,
    pub(super) video: video_vae::Decoder<Chips, X>,
    pub(super) audio: audio_vae::Decoder<Chips, X>,
    pub(super) text: text_encoder::Body<X>,
}

impl Trees<host::Storage> {
    /// The parameters that `updates` holds under the pipeline's component prefixes; it needs no
    /// document.
    pub(super) fn update(updates: View<'_>, inputs: &Inputs) -> Result<Self, Error> {
        Loader::delta(updates).strict(|loader| {
            let text = Self::text(loader, inputs)?;
            Self::beside(text, loader, &inputs.layout)
        })
    }

    /// The parameters of `source`, whose documents say `inputs`, in one strict traversal.
    pub(super) fn read(source: View<'_>, inputs: &Inputs) -> Result<Self, Error> {
        let positions = inputs.text_encoder.positions;
        if positions.is_some_and(|positions| positions.get() < DEFAULT_MAX_TEXT) {
            return Err(Error::Unsupported {
                name: "text_encoder.capacity".into(),
                reason: format!("the checkpoint's position limit is below {DEFAULT_MAX_TEXT}"),
            });
        }
        Loader::new(source).strict(|loader| {
            let config = inputs.layout.text_encoder.config_name();
            let text = loader.configured(&config, |l| {
                // The checked text schema accepts the nested and the flat form.
                let nested = l.source().config().get("text_config").is_some();
                let config = if nested { "text_config" } else { "" };
                l.config(config, |l| Self::text(l, inputs))
            })?;
            Self::beside(text, loader, &inputs.layout)
        })
    }

    /// The trees of a pipeline of `layout` whose text encoder's is `text`.
    fn beside(
        text: text_encoder::Body<host::Storage>,
        loader: &mut Loader<'_>,
        layout: &Layout,
    ) -> Result<Self, Error> {
        /// A component's tree, whose parameters under `unread` no component reads.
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
        Ok(Self {
            denoiser,
            video,
            audio,
            text,
        })
    }

    /// The text encoder's tree. The scope stays strict when it is read alone; in a full traversal its
    /// exact exclusions take part in the parent's strict accounting.
    fn text(
        loader: &mut Loader<'_>,
        inputs: &Inputs,
    ) -> Result<text_encoder::Body<host::Storage>, Error> {
        /// What the language model names the output projection of its attention.
        const NAMES: &[(&str, &str)] = &[("out_proj", "o_proj")];
        loader.field("text_encoder", &inputs.layout.text_encoder.prefix, |l| {
            l.strict(|l| {
                for prefix in [
                    "model.visual",
                    "visual",
                    "lm_head",
                    "model.language_model.norm",
                ] {
                    l.ignore(prefix);
                }
                for at in text_encoder::LAYERS..inputs.text_encoder.layers {
                    l.ignore(&format!("model.language_model.layers.{at}"));
                }
                l.family(NAMES, |l| {
                    l.field("body", "model.language_model", Load::load)
                })
            })
        })
    }

    pub(super) fn stage(&self) -> Result<Trees<host::Dram>, Error> {
        Ok(Trees {
            denoiser: stage::<Denoiser>(&self.denoiser)?,
            video: stage::<video_vae::Decoder>(&self.video)?,
            audio: stage::<audio_vae::Decoder>(&self.audio)?,
            text: stage::<text_encoder::Body>(&self.text)?,
        })
    }
}

/// Shares every host leaf.
impl Clone for Trees<host::Dram> {
    fn clone(&self) -> Self {
        Self {
            denoiser: share_host::<Denoiser>(&self.denoiser),
            video: share_host::<video_vae::Decoder>(&self.video),
            audio: share_host::<audio_vae::Decoder>(&self.audio),
            text: share_host::<text_encoder::Body>(&self.text),
        }
    }
}

impl Trees<host::Dram> {
    pub(super) fn replace(&self, delta: &Trees<host::Storage>) -> Result<Self, Error> {
        Ok(Self {
            denoiser: replace_host::<Denoiser>(&self.denoiser, &delta.denoiser)?,
            video: replace_host::<video_vae::Decoder>(&self.video, &delta.video)?,
            audio: replace_host::<audio_vae::Decoder>(&self.audio, &delta.audio)?,
            text: replace_host::<text_encoder::Body>(&self.text, &delta.text)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::config::diffusion::minimax_h3::{check, tests::documents};
    use crate::{Dtype, Tensor, host};
    use std::collections::BTreeMap;

    /// An update reads the parameters of any component without a document, passes over those no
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
            Trees::update(View::from_tensors(&updates), &inputs)
        };
        let gate = "video_vae.source.decoder.transformer_blocks.0.norm1.weight";
        let delta = parse(gate, &[2048])?;
        assert!(!delta.video.layers[0].norm1.weight.tensor.is_absent());
        assert!(delta.video.layers[1].norm1.weight.tensor.is_absent());
        for (name, shape) in [
            ("self_attn.k_proj", &[1024, 5120][..]),
            ("self_attn.v_proj", &[1024, 5120]),
            ("self_attn.q_norm", &[128]),
            ("self_attn.k_norm", &[128]),
            ("mlp.gate_proj", &[25600, 5120]),
            ("mlp.down_proj", &[5120, 25600]),
            ("post_attention_layernorm", &[5120]),
        ] {
            let layer = "text_encoder.model.language_model.layers.3";
            parse(&format!("{layer}.{name}.weight"), shape)?;
        }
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
