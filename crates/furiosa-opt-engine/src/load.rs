//! The choices one load makes: the registry implementation a checkpoint loads as, its chips, its KV
//! cache and the quantization it gives a BF16 checkpoint, each checked against the checkpoint's
//! config and names before any weight is read.
//!
//! - The architecture is the one the options name, else the first of the config's `architectures`,
//!   then its `_class_name`, that the registry lists, since a framework's fallback names may precede
//!   the native one; the registry then chooses the one implementation of it whose scope serves the
//!   checkpoint.
//! - A load reads the whole model, or its media encoder alone, which the registry lists as an
//!   implementation of its own.
//! - Every implementation runs on one chip, caches keys and values in BF16 and loads whole; any
//!   other choice is unsupported until the registry holds an implementation that makes it.
//! - A batch-invariant load asks every implementation's calls to tile their attention fixed, which
//!   they serve as an `Instance` of their decoder.
//! - A quantization reads the checkpoint quantized, so only an implementation whose projections a
//!   load quantizes serves it; every other one holds BF16 projections.
//! - A load for calls that run LoRA adapters selects only an implementation whose projections take
//!   them.

use std::fmt;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::str::FromStr;

use crate::registry::{Implementation, Model, Pipeline};
use furiosa_opt_models::load::{Checkpoint, Context, LoadError, Part};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::tensor::form::fp8::Granularity;
use furiosa_opt_std::prelude::{Device, Placement};
use safetensors::Dtype;
use serde_json::Value;

/// Choices shared by decoder and encoder loads.
#[derive(Clone, Debug, Default)]
struct CommonOptions {
    chips: Option<NonZeroUsize>,
    architecture: Option<&'static str>,
    quantization: Option<Quantization>,
}

/// Decoder-only choices that the common load path validates.
#[derive(Clone, Debug, Default)]
struct DecoderOptions {
    common: CommonOptions,
    kv_cache: Option<Dtype>,
    layers: Option<Range<usize>>,
    tiling: Tiling,
    adapters: bool,
}

/// The common choices for loading the media encoder alone.
#[derive(Clone, Debug, Default)]
struct EncoderOptions {
    common: CommonOptions,
}

/// Choices for loading a decoder; a choice the registry refuses is reported before any weight is
/// read.
#[derive(Clone, Debug, Default)]
pub struct DecoderLoadOptions(DecoderOptions);

/// Choices for loading a media encoder alone. Its type makes the loaded part explicit and keeps
/// decoder-only choices out of the encoder load API.
#[derive(Clone, Debug)]
pub struct EncoderLoadOptions(EncoderOptions);

/// The quantization a load gives the projections of a checkpoint that stores them in BF16: E4M3
/// codes, restored to BF16 before each contraction, under FP32 scales of the largest magnitude
/// over 448, each value times its scale's reciprocal rounded to nearest even.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    /// One scale per projection, shared by the projections of one input that vLLM fuses (a layer's
    /// query, key and value; its gate and up): vLLM's `fp8_per_tensor`.
    Fp8PerTensor,
    /// One scale per output channel.
    Fp8PerChannel,
}

/// The implementation a checkpoint loads as, under the architecture it implements, the part of
/// the model it reads, the form of its weights and of its KV cache, the chips it loads onto, and
/// the tiling its calls attend with.
#[derive(Clone, Debug)]
pub struct Config {
    architecture: &'static str,
    implementation: &'static Implementation,
    part: Part,
    precision: Dtype,
    kv_cache: Dtype,
    chips: usize,
    tiling: Tiling,
}

impl CommonOptions {
    /// Load onto `chips` chips instead of the one count the selected model allows; refuses zero.
    fn chips(self, chips: usize) -> Result<Self, LoadError> {
        let chips = NonZeroUsize::new(chips).ok_or_else(|| LoadError::InvalidData {
            name: "chips".into(),
            reason: "a model loads onto at least one chip".into(),
        })?;
        Ok(Self {
            chips: Some(chips),
            ..self
        })
    }

    /// Load the architecture `name` instead of the one the checkpoint's config names; refuses a
    /// name the registry does not hold as invalid, and one it lists no implementation of as
    /// unsupported.
    fn architecture(self, name: &str) -> Result<Self, LoadError> {
        let (name, _) = Implementation::listed(&[name])?;
        Ok(Self {
            architecture: Some(name),
            ..self
        })
    }

    /// Quantize a BF16 checkpoint's projections at load as `quantization` says.
    fn quantization(self, quantization: Quantization) -> Self {
        Self {
            quantization: Some(quantization),
            ..self
        }
    }

    /// The implementation `checkpoint` loads as with these choices, from its config and its names
    /// alone: no weight is read and no device is needed.
    fn parse(
        &self,
        checkpoint: &Checkpoint,
        part: Part,
        kv_cache: Option<Dtype>,
        tiling: Tiling,
        validate: impl FnOnce(&Config) -> Result<(), LoadError>,
    ) -> Result<Config, LoadError> {
        self.read(checkpoint, part, |checkpoint| {
            let config = self.select(checkpoint, kv_cache, tiling)?;
            validate(&config)?;
            Ok(config)
        })
    }

    /// Load a selected model after common and part-specific choices pass validation.
    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        part: Part,
        kv_cache: Option<Dtype>,
        tiling: Tiling,
        validate: impl FnOnce(&Config) -> Result<(), LoadError>,
    ) -> Result<Model, LoadError> {
        self.read(checkpoint, part, |checkpoint| {
            let config = self.select(checkpoint, kv_cache, tiling)?;
            validate(&config)?;
            config
                .implementation
                .load(&mut Context::new(device), checkpoint, config.tiling)
        })
    }

    /// Visit the selected model part, quantized when these common choices request it.
    fn read<R>(
        &self,
        checkpoint: &Checkpoint,
        part: Part,
        visit: impl FnOnce(&Checkpoint) -> Result<R, LoadError>,
    ) -> Result<R, LoadError> {
        let encoder = (part == Part::Encoder).then(|| checkpoint.encoder());
        let checkpoint = encoder.as_ref().unwrap_or(checkpoint);
        let granularity = match self.quantization {
            Some(Quantization::Fp8PerTensor) => Granularity::Tensor,
            Some(Quantization::Fp8PerChannel) => Granularity::Channel,
            None => return visit(checkpoint),
        };
        visit(&checkpoint.quantized(granularity)?)
    }

    /// The implementation the load of `checkpoint`, as it reads it, selects.
    fn select(
        &self,
        checkpoint: &Checkpoint,
        kv_cache: Option<Dtype>,
        tiling: Tiling,
    ) -> Result<Config, LoadError> {
        let config = checkpoint.config();
        let names: Vec<&str> = match self.architecture {
            Some(name) => vec![name],
            None => (config["architectures"].as_array().into_iter().flatten())
                .chain([&config["_class_name"]])
                .filter_map(Value::as_str)
                .collect(),
        };
        if names.is_empty() {
            return Err(LoadError::InvalidData {
                name: "config.json:architectures".into(),
                reason: "the config names no architecture".into(),
            });
        }
        let (architecture, implementations) = Implementation::listed(&names)?;
        let implementation = Implementation::choose(architecture, implementations, checkpoint)?;
        implementation.options(
            self.chips.map(NonZeroUsize::get),
            kv_cache,
            self.quantization,
            tiling,
        )?;
        Ok(Config {
            architecture,
            implementation,
            part: checkpoint.part(),
            // Packed NVFP4 codes occupy U8 containers (two E2M1 values a byte); this
            // safetensors version has no FP4 dtype. Other quantized lines hold E4M3.
            precision: match (
                checkpoint.part(),
                checkpoint.declaration(),
                checkpoint.quantization(),
            ) {
                (Part::Encoder, ..) | (Part::Whole, None, None) => Dtype::BF16,
                (_, Some(declared), _)
                    if declared
                        .get("quant_algo")
                        .and_then(serde_json::Value::as_str)
                        == Some("NVFP4") =>
                {
                    Dtype::U8
                }
                _ => Dtype::F8_E4M3,
            },
            kv_cache: Dtype::BF16,
            chips: 1,
            tiling,
        })
    }
}

impl DecoderOptions {
    fn chips(mut self, chips: usize) -> Result<Self, LoadError> {
        self.common = self.common.chips(chips)?;
        Ok(self)
    }

    fn kv_cache(mut self, dtype: Dtype) -> Self {
        self.kv_cache = Some(dtype);
        self
    }

    fn architecture(mut self, name: &str) -> Result<Self, LoadError> {
        self.common = self.common.architecture(name)?;
        Ok(self)
    }

    fn layers(mut self, layers: Range<usize>) -> Self {
        self.layers = Some(layers);
        self
    }

    fn batch_invariant(mut self) -> Self {
        self.tiling = Tiling::Fixed;
        self
    }

    fn quantization(mut self, quantization: Quantization) -> Self {
        self.common = self.common.quantization(quantization);
        self
    }

    fn adapters(mut self) -> Self {
        self.adapters = true;
        self
    }

    fn validate(&self, config: &Config) -> Result<(), LoadError> {
        let unsupported = |name: &str, reason: &str| LoadError::Unsupported {
            name: name.into(),
            reason: reason.into(),
        };
        if self.kv_cache.is_some_and(|dtype| dtype != Dtype::BF16) {
            return Err(unsupported(
                "kv_cache",
                "every implementation caches keys and values in BF16",
            ));
        }
        if self.layers.is_some() {
            return Err(unsupported("layers", "every implementation loads whole"));
        }
        if self.adapters && config.implementation.adapters() == 0 {
            return Err(LoadError::Unsupported {
                name: "adapters".into(),
                reason: format!(
                    "the {} {} implementation takes no adapter",
                    config.architecture,
                    config.implementation.size()
                ),
            });
        }
        Ok(())
    }

    fn parse(&self, checkpoint: &Checkpoint) -> Result<Config, LoadError> {
        self.common.parse(
            checkpoint,
            Part::Whole,
            self.kv_cache,
            self.tiling,
            |config| self.validate(config),
        )
    }

    fn load(&self, device: &mut Device, checkpoint: &Checkpoint) -> Result<Model, LoadError> {
        self.common.load(
            device,
            checkpoint,
            Part::Whole,
            self.kv_cache,
            self.tiling,
            |config| self.validate(config),
        )
    }

    fn prepare_pipeline<P: Pipeline>(
        &self,
        checkpoint: &Checkpoint,
        placement: &Placement,
    ) -> Result<P::Prepared, LoadError> {
        self.common.read(checkpoint, Part::Whole, |checkpoint| {
            let config = self.common.select(checkpoint, self.kv_cache, self.tiling)?;
            self.validate(&config)?;
            if !config.implementation.is_pipeline_type::<P>() {
                return Err(LoadError::Unsupported {
                    name: "pipeline".into(),
                    reason: "the selected implementation is not this pipeline type".into(),
                });
            }
            P::check_placement(placement)?;
            P::prepare(checkpoint, P::inputs(checkpoint)?)
        })
    }
}

impl EncoderOptions {
    fn chips(mut self, chips: usize) -> Result<Self, LoadError> {
        self.common = self.common.chips(chips)?;
        Ok(self)
    }

    fn architecture(mut self, name: &str) -> Result<Self, LoadError> {
        self.common = self.common.architecture(name)?;
        Ok(self)
    }

    fn quantization(mut self, quantization: Quantization) -> Self {
        self.common = self.common.quantization(quantization);
        self
    }

    fn parse(&self, checkpoint: &Checkpoint) -> Result<Config, LoadError> {
        self.common
            .parse(checkpoint, Part::Encoder, None, Tiling::default(), |_| {
                Ok(())
            })
    }

    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
    ) -> Result<Box<dyn crate::encoder::Encoder>, LoadError> {
        match self.common.load(
            device,
            checkpoint,
            Part::Encoder,
            None,
            Tiling::default(),
            |_| Ok(()),
        )? {
            Model::Encoder(encoder) => Ok(encoder),
            Model::Decoder(_) => {
                unreachable!("encoder load options select a media encoder implementation")
            }
        }
    }
}

impl EncoderLoadOptions {
    pub fn new() -> Self {
        Self(EncoderOptions::default())
    }

    /// Load onto `chips` chips instead of the one count the selected encoder allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, LoadError> {
        Ok(Self(self.0.chips(chips)?))
    }

    /// Load the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self(self.0.architecture(name)?))
    }

    /// Quantize a BF16 checkpoint's projections at load as `quantization` says.
    pub fn quantization(self, quantization: Quantization) -> Self {
        Self(self.0.quantization(quantization))
    }

    /// The encoder implementation `checkpoint` loads as with these choices, from config and names
    /// alone: no weight is read and no device is needed.
    pub fn parse(&self, checkpoint: &Checkpoint) -> Result<Config, LoadError> {
        self.0.parse(checkpoint)
    }

    /// Load the media encoder `checkpoint` selects strictly into HBM of `device`.
    pub fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
    ) -> Result<Box<dyn crate::encoder::Encoder>, LoadError> {
        self.0.load(device, checkpoint)
    }
}

impl Default for EncoderLoadOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoderLoadOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load onto `chips` chips instead of the one count the selected model allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, LoadError> {
        Ok(Self(self.0.chips(chips)?))
    }

    /// Cache keys and values as `dtype` instead of BF16.
    pub fn kv_cache(self, dtype: Dtype) -> Self {
        Self(self.0.kv_cache(dtype))
    }

    /// Load the architecture `name` instead of the one the checkpoint's config names; refuses a
    /// name the registry does not hold as invalid, and one it lists no implementation of as
    /// unsupported.
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self(self.0.architecture(name)?))
    }

    /// Load only the layers `layers`, at their positions in the whole model.
    pub fn layers(self, layers: Range<usize>) -> Self {
        Self(self.0.layers(layers))
    }

    /// Serve calls whose rows keep their values' bits whatever other rows share the calls: their
    /// attention tiles each row's history by itself alone, `Tiling::Fixed`.
    pub fn batch_invariant(self) -> Self {
        Self(self.0.batch_invariant())
    }

    /// Quantize a BF16 checkpoint's projections at load as `quantization` says.
    pub fn quantization(self, quantization: Quantization) -> Self {
        Self(self.0.quantization(quantization))
    }

    /// Load for calls that run LoRA adapters: an implementation whose projections take none is
    /// unsupported.
    pub fn adapters(self) -> Self {
        Self(self.0.adapters())
    }

    /// The implementation `checkpoint` loads as with these choices, from its config and names
    /// alone: no weight is read and no device is needed.
    pub fn parse(&self, checkpoint: &Checkpoint) -> Result<Config, LoadError> {
        self.0.parse(checkpoint)
    }

    /// Load the decoder implementation `checkpoint` selects strictly into HBM of `device`.
    pub fn load(&self, device: &mut Device, checkpoint: &Checkpoint) -> Result<Model, LoadError> {
        self.0.load(device, checkpoint)
    }

    /// Prepare a selected pipeline's host weights after checking its exact registered type and
    /// placement, before reading component documents or weights. Its family places the prepared
    /// tree on the caller's retained device outside the engine context lock.
    pub fn prepare_pipeline<P: Pipeline>(
        &self,
        checkpoint: &Checkpoint,
        placement: &Placement,
    ) -> Result<P::Prepared, LoadError> {
        self.0.prepare_pipeline::<P>(checkpoint, placement)
    }
}

impl Config {
    /// The architecture as the registry spells it.
    pub fn architecture(&self) -> &'static str {
        self.architecture
    }

    /// The implementation's size, as the hub spells it.
    pub fn size(&self) -> &'static str {
        self.implementation.size()
    }

    /// The class of the implementation's type.
    pub fn class(&self) -> furiosa_opt_models::models::Class {
        self.implementation.class()
    }

    /// The part of the model the implementation reads.
    pub fn part(&self) -> Part {
        self.part
    }

    /// Whether the selected implementation requires pipeline preparation and placement.
    pub fn is_pipeline(&self) -> bool {
        self.implementation.is_pipeline()
    }

    /// The form of the implementation's projection weights.
    pub fn precision(&self) -> Dtype {
        self.precision
    }

    /// The form its KV cache stores keys and values in.
    pub fn kv_cache(&self) -> Dtype {
        self.kv_cache
    }

    pub fn chips(&self) -> usize {
        self.chips
    }

    /// How the implementation's calls tile each row's attention.
    pub fn tiling(&self) -> Tiling {
        self.tiling
    }
}

impl fmt::Display for Quantization {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Fp8PerTensor => "fp8_per_tensor",
            Self::Fp8PerChannel => "fp8_per_channel",
        })
    }
}

impl FromStr for Quantization {
    type Err = LoadError;

    fn from_str(name: &str) -> Result<Self, LoadError> {
        [Self::Fp8PerTensor, Self::Fp8PerChannel]
            .into_iter()
            .find(|quantization| quantization.to_string() == name)
            .ok_or_else(|| LoadError::InvalidData {
                name: name.into(),
                reason: "a quantization is fp8_per_tensor or fp8_per_channel".into(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{DecoderLoadOptions, EncoderLoadOptions};
    use furiosa_opt_models::load::{Checkpoint, LoadError, Part};
    use serde_json::json;

    /// A typed encoder load reads the encoder part; decoder choices continue to read the whole.
    #[test]
    fn reads_the_encoder_part_only_through_encoder_options() {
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

        let encoder = EncoderLoadOptions::new().parse(&checkpoint).unwrap();
        assert_eq!(encoder.part(), Part::Encoder);
        assert_eq!(
            encoder.architecture(),
            "Gemma4UnifiedForConditionalGeneration"
        );
        assert!(matches!(
            DecoderLoadOptions::new().parse(&checkpoint),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
    }

    /// A config's architecture is the first of its `architectures`, then its `_class_name`, that the
    /// registry lists, refused or not, past any unknown name; names it lists none of are invalid.
    #[test]
    fn selects_the_first_listed_architecture() {
        let empty = tempfile::tempdir().unwrap();
        let refusal = |config| {
            let checkpoint = Checkpoint::new(empty.path(), Some(config)).unwrap();
            match DecoderLoadOptions::new().parse(&checkpoint) {
                Err(LoadError::InvalidData { name, .. }) => ("invalid", name),
                Err(LoadError::Unsupported { name, .. }) => ("unsupported", name),
                other => panic!("{:?}", other.map(|chosen| chosen.architecture())),
            }
        };
        let unknown = "UnknownForCausalLM";
        for (config, (kind, name)) in [
            // Every Qwen3 implementation refuses a config without dimensions, under the chosen name.
            (
                json!({"architectures": [unknown, "Qwen3ForCausalLM"]}),
                ("invalid", "Qwen3ForCausalLM"),
            ),
            (
                json!({"architectures": [unknown, "ApertusForCausalLM", "Qwen3ForCausalLM"]}),
                ("unsupported", "ApertusForCausalLM"),
            ),
            (
                json!({"architectures": [unknown], "_class_name": "FluxPipeline"}),
                ("unsupported", "FluxPipeline"),
            ),
            (
                json!({"architectures": [unknown, "UnknownModel"]}),
                ("invalid", "UnknownForCausalLM, UnknownModel"),
            ),
        ] {
            assert_eq!(refusal(config), (kind, name.to_owned()));
        }
    }

    /// An unregistered type cannot prepare a selected pipeline by copying its class and size.
    #[test]
    fn refuses_a_different_pipeline_type_before_documents_and_weights() {
        use crate::diffusion::minimax_h3;
        use crate::registry::Pipeline;
        use furiosa_opt_models::load::Part;
        use furiosa_opt_models::models::{Class, Implements};
        use furiosa_opt_models::ops::attention::full::paged::Tiling;
        use furiosa_opt_std::prelude::Placement;
        use safetensors::Dtype;

        struct OtherPipeline;

        impl Implements for OtherPipeline {
            const SIZE: &'static str = <minimax_h3::Pipeline as Implements>::SIZE;
            const CLASS: Class = minimax_h3::Pipeline::CLASS;

            fn scope(_: &Checkpoint) -> Result<&'static str, LoadError> {
                panic!("an unregistered pipeline must not be selected")
            }
        }

        impl Pipeline for OtherPipeline {
            const CHIPS: usize = minimax_h3::Pipeline::CHIPS;
            type Inputs = ();
            type Prepared = ();

            fn reads(_: Part) -> Result<(), LoadError> {
                panic!("an unregistered pipeline must not be selected")
            }

            fn options(
                _: Option<usize>,
                _: Option<Dtype>,
                _: Option<crate::Quantization>,
                _: Tiling,
            ) -> Result<(), LoadError> {
                panic!("an unregistered pipeline must not be selected")
            }

            fn inputs(_: &Checkpoint) -> Result<Self::Inputs, LoadError> {
                panic!("type refusal must precede component documents")
            }

            fn prepare(_: &Checkpoint, _: Self::Inputs) -> Result<Self::Prepared, LoadError> {
                panic!("type refusal must precede weight preparation")
            }

            fn check_placement(_: &Placement) -> Result<(), LoadError> {
                panic!("type refusal must precede placement checking")
            }
        }

        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::new(
            empty.path(),
            Some(json!({"_class_name": "MiniMaxH3Pipeline"})),
        )
        .unwrap();
        let placement = Placement {
            chips: vec![4, 5, 6, 7],
            pes: 0..8,
        };
        let refused =
            DecoderLoadOptions::new().prepare_pipeline::<OtherPipeline>(&checkpoint, &placement);
        assert!(
            matches!(&refused, Err(LoadError::Unsupported { name, reason })
                if name == "pipeline"
                    && reason == "the selected implementation is not this pipeline type"),
            "{refused:?}"
        );
    }
}
