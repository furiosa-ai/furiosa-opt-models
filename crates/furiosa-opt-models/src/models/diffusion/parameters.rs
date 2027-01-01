//! The parameter trees of a pipeline's components, each named as the checkpoint names it.

use crate::checkpoint::config::diffusion::minimax_h3::{Inputs, Layout};
use crate::checkpoint::pipeline::Component;
use crate::checkpoint::transfer::{restage, share, stage};
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::{Error, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    Chips, DEFAULT_MAX_TEXT, Denoiser,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio_vae, text_encoder, video_vae};
use furiosa_opt_kernels::tensor::memory::Memory;

/// The parameters of a whole pipeline in memory `X`, a tree a component.
pub(crate) struct Trees<X: Memory> {
    pub(super) text_encoder: text_encoder::Body<X>,
    pub(super) transformer: Denoiser<X>,
    pub(super) video_vae: video_vae::Decoder<Chips, X>,
    pub(super) audio_vae: audio_vae::Decoder<Chips, X>,
}

impl Trees<host::Storage> {
    /// The parameters of `source`, whose documents say `inputs`, in one strict traversal.
    pub(super) fn read(source: &Checkpoint, inputs: &Inputs) -> Result<Self, Error> {
        let positions = inputs.text_encoder.positions;
        if positions.is_some_and(|positions| positions.get() < DEFAULT_MAX_TEXT) {
            return Err(Error::Unsupported {
                name: "text_encoder.capacity".into(),
                reason: format!("the checkpoint's position limit is below {DEFAULT_MAX_TEXT}"),
            });
        }
        // The text encoder alone reads a config.
        let mut loader =
            Loader::new(source).configured(&inputs.layout.text_encoder.config_name())?;
        // The checked text schema accepts the nested and the flat form.
        let nested = loader.document().1.get("text_config").is_some();
        let config = if nested { "text_config" } else { "" };
        loader.strict(|loader| {
            let text_encoder = loader.config(config, |l| Self::text_encoder(l, inputs))?;
            Self::beside(text_encoder, loader, &inputs.layout)
        })
    }

    /// The parameters that `updates` holds under the pipeline's component prefixes; it needs no
    /// document.
    pub(super) fn update(updates: &Checkpoint, inputs: &Inputs) -> Result<Self, Error> {
        Loader::delta(updates).strict(|loader| {
            let text_encoder = Self::text_encoder(loader, inputs)?;
            Self::beside(text_encoder, loader, &inputs.layout)
        })
    }

    pub(super) fn stage(&self) -> Result<Trees<host::Dram>, Error> {
        Ok(Trees {
            text_encoder: stage::<text_encoder::Body>(&self.text_encoder)?,
            transformer: stage::<Denoiser>(&self.transformer)?,
            video_vae: stage::<video_vae::Decoder>(&self.video_vae)?,
            audio_vae: stage::<audio_vae::Decoder>(&self.audio_vae)?,
        })
    }

    /// The trees of a pipeline of `layout` whose text encoder's is `text_encoder`.
    fn beside(
        text_encoder: text_encoder::Body<host::Storage>,
        loader: &mut Loader<'_>,
        layout: &Layout,
    ) -> Result<Self, Error> {
        /// A component's tree, whose parameters under `unread` no component reads.
        fn component<T: Load>(
            loader: &mut Loader<'_>,
            component: &Component,
            unread: &[&str],
        ) -> Result<T, Error> {
            loader.field(&component.prefix, |l| {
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
        let transformer = children.ask(component(loader, &layout.transformer, &unread))?;
        let unread = ["encoder", "quant_conv", "decoder.mask_token"];
        let video_vae = children.ask(component(loader, &layout.video_vae, &unread))?;
        let unread = ["encoder", "pre_block", "logs_proj", "mean_proj"];
        let audio_vae = children.ask(component(loader, &layout.audio_vae, &unread))?;
        let ((transformer, video_vae), audio_vae) =
            children.node(transformer.zip(video_vae).zip(audio_vae))?;
        Ok(Self {
            text_encoder,
            transformer,
            video_vae,
            audio_vae,
        })
    }

    /// The text encoder's tree. The scope stays strict when it is read alone; in a full traversal its
    /// exact exclusions take part in the parent's strict accounting.
    fn text_encoder(
        loader: &mut Loader<'_>,
        inputs: &Inputs,
    ) -> Result<text_encoder::Body<host::Storage>, Error> {
        /// What the language model names the output projection of its attention.
        const NAMES: &[(&str, &str)] = &[("out_proj", "o_proj")];
        loader.field(&inputs.layout.text_encoder.prefix, |l| {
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
                l.family(NAMES, |l| l.field("model.language_model", Load::load))
            })
        })
    }
}

/// Shares every host leaf.
impl Clone for Trees<host::Dram> {
    fn clone(&self) -> Self {
        Self {
            text_encoder: share::<text_encoder::Body>(&self.text_encoder),
            transformer: share::<Denoiser>(&self.transformer),
            video_vae: share::<video_vae::Decoder>(&self.video_vae),
            audio_vae: share::<audio_vae::Decoder>(&self.audio_vae),
        }
    }
}

impl Trees<host::Dram> {
    pub(super) fn replace(&self, delta: &Trees<host::Storage>) -> Result<Self, Error> {
        Ok(Self {
            text_encoder: restage::<text_encoder::Body>(&self.text_encoder, &delta.text_encoder)?,
            transformer: restage::<Denoiser>(&self.transformer, &delta.transformer)?,
            video_vae: restage::<video_vae::Decoder>(&self.video_vae, &delta.video_vae)?,
            audio_vae: restage::<audio_vae::Decoder>(&self.audio_vae, &delta.audio_vae)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::config::diffusion::minimax_h3::{check, tests::documents};
    use crate::{Dtype, Tensor, host};

    /// An update reads the parameters of any component without a document, passes over those no
    /// component reads, and refuses a name or a shape the pipeline does not hold.
    #[test]
    fn parses_an_update_of_some_parameters() {
        // An unoptimized build moves the trees through frames larger than a test thread's stack.
        let parse = std::thread::Builder::new().stack_size(64 << 20);
        let parsed = parse.spawn(check_update).unwrap().join().unwrap();
        parsed.unwrap();
    }

    fn check_update() -> Result<(), Error> {
        let inputs = check(&documents())?;
        let parse = |name: &str, shape: &[usize]| {
            let bytes = vec![0; Dtype::Bf16.size() * shape.iter().product::<usize>()];
            let stored =
                Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::Bf16).unwrap();
            let updates = Checkpoint::from_tensors([(name.to_owned(), stored)].into());
            Trees::update(&updates, &inputs)
        };
        let gate = "video_vae.source.decoder.transformer_blocks.0.norm1.weight";
        let delta = parse(gate, &[2048])?;
        assert!(!delta.video_vae.layers[0].norm1.weight.tensor.is_absent());
        assert!(delta.video_vae.layers[1].norm1.weight.tensor.is_absent());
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
