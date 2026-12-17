//! FLUX.1-dev on one chip: its text encoders, transformer and VAE decoder, each a call the
//! framework's pipeline makes.

use furiosa_opt_models::load::{Checkpoint, LoadError, Part};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use safetensors::Dtype;

mod runtime;

pub use runtime::{CHANNELS, IMAGE_SIDE, LATENT_SIDE, Pipeline, Prepared};

/// The components the pipeline loads, by their folders.
const COMPONENTS: [(&str, &str); 4] = [
    ("text_encoder", "CLIPTextModel"),
    ("text_encoder_2", "T5EncoderModel"),
    ("transformer", "FluxTransformer2DModel"),
    ("vae", "AutoencoderKL"),
];

impl Implements for Pipeline {
    const SIZE: &'static str = "dev";
    const CLASS: Class = Pipeline::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        if source.config()["_class_name"].as_str() != Some("FluxPipeline") {
            return Err(LoadError::InvalidData {
                name: "config.json:_class_name".into(),
                reason: "expected FluxPipeline".into(),
            });
        }
        Ok("")
    }
}

impl crate::registry::Pipeline for Pipeline {
    const CHIPS: usize = Pipeline::CHIPS;
    type Inputs = ();
    type Prepared = Prepared;

    fn reads(part: Part) -> Result<(), LoadError> {
        match part {
            Part::Whole => Ok(()),
            Part::Encoder => Err(LoadError::Unsupported {
                name: "encoder".into(),
                reason: "FLUX.1-dev loads as one complete pipeline".into(),
            }),
        }
    }

    fn options(
        chips: Option<usize>,
        kv_cache: Option<Dtype>,
        quantization: Option<crate::Quantization>,
        _: Tiling,
    ) -> Result<(), LoadError> {
        let unsupported = |name: &str, reason: &str| LoadError::Unsupported {
            name: name.into(),
            reason: reason.into(),
        };
        if chips.is_some_and(|chosen| chosen != Pipeline::CHIPS) {
            return Err(unsupported("chips", "FLUX.1-dev runs on one chip"));
        }
        if kv_cache.is_some() {
            return Err(unsupported("kv_cache", "FLUX.1-dev has no KV cache"));
        }
        if quantization.is_some() {
            return Err(unsupported(
                "quantization",
                "FLUX.1-dev computes on its BF16 weights",
            ));
        }
        Ok(())
    }

    /// Each component the pipeline reads is the class FLUX.1-dev's is, and the transformer embeds
    /// learned guidance.
    fn inputs(source: &Checkpoint) -> Result<(), LoadError> {
        let config = source.config();
        for (folder, class) in COMPONENTS {
            if config[folder]["_class_name"].as_str() != Some(class)
                && config[folder]["architectures"][0].as_str() != Some(class)
            {
                return Err(LoadError::InvalidData {
                    name: format!("{folder}/config.json"),
                    reason: format!("expected {class}"),
                });
            }
        }
        if config["transformer"]["guidance_embeds"].as_bool() != Some(true) {
            return Err(LoadError::Unsupported {
                name: "transformer/config.json:guidance_embeds".into(),
                reason: "only FLUX.1-dev's guidance-embedding transformer is served".into(),
            });
        }
        Ok(())
    }

    fn prepare(source: &Checkpoint, (): ()) -> Result<Prepared, LoadError> {
        Ok(Prepared::new(source))
    }

    fn check_placement(placement: &furiosa_opt_std::Placement) -> Result<(), LoadError> {
        if placement.chips.len() != Pipeline::CHIPS || placement.pes != (0..8) {
            return Err(LoadError::Unsupported {
                name: "placement".into(),
                reason: "FLUX.1-dev requires one chip with all eight PEs".into(),
            });
        }
        Ok(())
    }
}
