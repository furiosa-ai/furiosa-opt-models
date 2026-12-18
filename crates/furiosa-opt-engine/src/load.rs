//! Shared checkpoint resolution and load-time quantization helpers used by decoders, media
//! encoders, and pipelines.
//!
//! - The architecture is the caller's override when given, else the first of the config's
//!   `architectures`, then its `_class_name`, that the registry lists.
//! - A quantization reads a BF16 checkpoint quantized so only implementations whose projections
//!   accept that granularity serve it.

use std::fmt;
use std::num::NonZeroUsize;
use std::str::FromStr;

use crate::registry::Implementation;
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::tensor::form::fp8::Granularity;
use safetensors::Dtype;
use serde_json::Value;

/// The quantization a load gives the projections of a checkpoint that stores them in BF16: E4M3
/// codes, restored to BF16 before each contraction, under FP32 scales of the largest magnitude
/// over 448, each value times its scale's reciprocal rounded to nearest even. Batch-invariant
/// per-tensor execution rounds the restoration scale to BF16 after quantizing the codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    /// One scale per projection, shared by the projections of one input that vLLM fuses (a layer's
    /// query, key and value; its gate and up): vLLM's `fp8_per_tensor`.
    Fp8PerTensor,
    /// One scale per output channel.
    Fp8PerChannel,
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

/// Resolve the registry architecture and implementations for `checkpoint`, using `override_arch`
/// when provided or the config's `architectures` followed by `_class_name`.
pub(crate) fn resolve_architecture(
    checkpoint: &Checkpoint,
    override_arch: Option<&'static str>,
) -> Result<(&'static str, &'static [Implementation]), LoadError> {
    let config = checkpoint.config();
    let names: Vec<&str> = match override_arch {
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
    Implementation::listed(&names)
}

/// Visit `checkpoint`, quantized online when `quantization` requests it. Batch-invariant
/// per-tensor FP8 restores weights under BF16 scales, as vLLM's W8A16 fallback does.
pub(crate) fn read_quantized<R>(
    checkpoint: &Checkpoint,
    quantization: Option<Quantization>,
    batch_invariant: bool,
    visit: impl FnOnce(&Checkpoint) -> Result<R, LoadError>,
) -> Result<R, LoadError> {
    let granularity = match quantization {
        Some(Quantization::Fp8PerTensor) if batch_invariant => Granularity::TensorBf16,
        Some(Quantization::Fp8PerTensor) => Granularity::Tensor,
        Some(Quantization::Fp8PerChannel) => Granularity::Channel,
        None => return visit(checkpoint),
    };
    visit(&checkpoint.quantized(granularity)?)
}

/// Projection weight dtype for `checkpoint`: BF16 for encoders and unquantized checkpoints, U8 for
/// packed NVFP4 codes, and F8_E4M3 for all other quantized checkpoints.
pub(crate) fn precision(checkpoint: &Checkpoint, is_encoder: bool) -> Dtype {
    if is_encoder || (checkpoint.declaration().is_none() && checkpoint.quantization().is_none()) {
        return Dtype::BF16;
    }
    if checkpoint
        .declaration()
        .and_then(|declared| declared.get("quant_algo"))
        .and_then(Value::as_str)
        == Some("NVFP4")
    {
        return Dtype::U8;
    }
    Dtype::F8_E4M3
}

/// Parse a positive chip count, refusing zero as invalid data.
pub(crate) fn non_zero_chips(chips: usize) -> Result<NonZeroUsize, LoadError> {
    NonZeroUsize::new(chips).ok_or_else(|| LoadError::InvalidData {
        name: "chips".into(),
        reason: "a model loads onto at least one chip".into(),
    })
}

/// Validate that `name` is a supported registry architecture and return its canonical spelling.
pub(crate) fn listed_architecture(name: &str) -> Result<&'static str, LoadError> {
    Implementation::listed(&[name]).map(|(listed, _)| listed)
}

#[cfg(test)]
mod tests {
    use super::{Quantization, resolve_architecture};
    use crate::decoder::{self, Decoder};
    use crate::encoder::{self, Encoder};
    use crate::registry::{Implementation, Pipeline};
    use furiosa_opt_models::load::{Checkpoint, LoadError};
    use furiosa_opt_models::models::{Class, Implements};
    use furiosa_opt_std::prelude::Placement;
    use safetensors::Dtype;
    use serde_json::json;

    /// A config's architecture is the first of its `architectures`, then its `_class_name`, that
    /// the registry lists, refused or not, past any unknown name; names it lists none of are
    /// invalid.
    #[test]
    fn selects_the_first_listed_architecture() {
        let empty = tempfile::tempdir().unwrap();
        let refusal = |config| {
            let checkpoint = Checkpoint::new(empty.path(), Some(config)).unwrap();
            match Decoder::new(&checkpoint, decoder::Options::new()) {
                Err(LoadError::InvalidData { name, .. }) => ("invalid", name),
                Err(LoadError::Unsupported { name, .. }) => ("unsupported", name),
                other => panic!("{:?}", other.map(|chosen| chosen.architecture())),
            }
        };
        let unknown = "UnknownForCausalLM";
        for (config, (kind, name)) in [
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
            (json!({}), ("invalid", "config.json:architectures")),
        ] {
            assert_eq!(refusal(config), (kind, name.to_owned()));
        }
    }

    /// Media encoders, decoders, and pipelines refuse construction through another interface
    /// without opening a device.
    #[test]
    fn refuses_cross_interface_models_without_a_device() {
        let empty = tempfile::tempdir().unwrap();
        let media = Checkpoint::new(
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

        let encoder = Encoder::new(&media, encoder::Options::new()).unwrap();
        assert_eq!(
            encoder.architecture(),
            "Gemma4UnifiedForConditionalGeneration"
        );
        assert_eq!(encoder.size(), "12B");
        assert_eq!(encoder.precision(), Dtype::BF16);
        assert_eq!(encoder.chips(), 1);
        assert_eq!(encoder.output_width(), 3840);
        assert_eq!(encoder.vision_input_width(), Some(6912));
        assert_eq!(encoder.audio_input_width(), Some(640));

        assert!(matches!(
            Decoder::new(&media, decoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder" && reason == "a media encoder loads alone; use Encoder"
        ));

        let qwen3 = Checkpoint::new(
            empty.path(),
            Some(json!({"architectures": ["Qwen3ForCausalLM"]})),
        )
        .unwrap();
        assert!(matches!(
            Encoder::new(&qwen3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder"
                    && reason == "this architecture holds no media encoder that loads alone"
        ));

        let h3 = Checkpoint::new(
            empty.path(),
            Some(json!({"_class_name": "MiniMaxH3Pipeline"})),
        )
        .unwrap();
        assert!(matches!(
            Decoder::new(&h3, decoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "pipeline" && reason == "a pipeline loads through its family"
        ));
        assert!(matches!(
            Encoder::new(&h3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
    }

    /// An unregistered pipeline type is refused before inspecting component documents or weights.
    #[test]
    fn refuses_a_different_pipeline_type_before_documents_and_weights() {
        use crate::diffusion::minimax_h3;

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
        let (name, implementations) = resolve_architecture(&checkpoint, None).unwrap();
        let refused =
            Implementation::choose_pipeline::<OtherPipeline>(name, implementations, &checkpoint);
        assert!(
            matches!(&refused, Err(LoadError::Unsupported { name, reason })
                if name == "pipeline"
                    && reason == "the selected implementation is not this pipeline type"),
            "{refused:?}"
        );
    }

    /// Quantization names round-trip through Display and FromStr; unknown names are invalid.
    #[test]
    fn parses_quantization_names() {
        for quantization in [Quantization::Fp8PerTensor, Quantization::Fp8PerChannel] {
            let parsed: Quantization = quantization.to_string().parse().unwrap();
            assert_eq!(parsed, quantization);
        }
        assert!(matches!(
            "int4".parse::<Quantization>(),
            Err(LoadError::InvalidData { name, .. }) if name == "int4"
        ));
    }

    /// Fixed online tensor FP8 changes restoration precision alone; other quantizations retain
    /// their existing scale contracts.
    #[test]
    fn fixed_tensor_quantization_selects_bf16_restoration_scales() {
        use furiosa_opt_models::tensor::form::fp8::Granularity;

        for (quantization, fixed, expected) in [
            (
                Some(Quantization::Fp8PerTensor),
                true,
                Some(Granularity::TensorBf16),
            ),
            (
                Some(Quantization::Fp8PerTensor),
                false,
                Some(Granularity::Tensor),
            ),
            (
                Some(Quantization::Fp8PerChannel),
                true,
                Some(Granularity::Channel),
            ),
            (None, true, None),
        ] {
            super::read_quantized(&Default::default(), quantization, fixed, |source| {
                assert_eq!(source.quantization(), expected);
                Ok(())
            })
            .unwrap();
        }
    }
}
