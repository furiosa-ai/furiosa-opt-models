//! Shared checkpoint resolution and load-time quantization helpers used by decoders, media
//! encoders, and pipelines.
//!
//! - The architecture is the caller's override when given, else the first of the config's
//!   `architectures`, then its `_class_name`, that the registry lists.
//! - A quantization reads a BF16 checkpoint quantized so only implementations whose projections
//!   accept that granularity serve it.

use std::fmt;
use std::io;
use std::num::NonZeroUsize;
use std::str::FromStr;
use std::sync::Arc;

use crate::checkpoint::{Checkpoint, Granularity, LoadError};
use crate::registry::Implementation;
use crate::tensor::Dtype;
use serde_json::Value;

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
    if let Some(name) = override_arch {
        return Implementation::listed(&[name]);
    }
    let config = checkpoint.config();
    let names: Vec<&str> = config["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .chain([&config["_class_name"]])
        .filter_map(Value::as_str)
        .collect();
    if names.is_empty() {
        return Err(LoadError::InvalidData {
            name: "config.json:architectures".into(),
            reason: "the config names no architecture".into(),
        });
    }
    Implementation::listed(&names)
}

/// Visit `checkpoint`, quantized online when `quantization` requests it.
pub(crate) fn read_quantized<R>(
    checkpoint: &Checkpoint,
    quantization: Option<Quantization>,
    visit: impl FnOnce(&Checkpoint) -> Result<R, LoadError>,
) -> Result<R, LoadError> {
    let granularity = match quantization {
        Some(Quantization::Fp8PerTensor) => Granularity::Tensor,
        Some(Quantization::Fp8PerChannel) => Granularity::Channel,
        None => return visit(checkpoint),
    };
    visit(&checkpoint.quantized(granularity)?)
}

/// Projection weight dtype for `checkpoint`: BF16 for encoders and unquantized checkpoints, U8 for
/// packed NVFP4 codes (W4A4 or W4A16), and F8_E4M3 for all other quantized checkpoints. A decoder
/// checkpoint that declares its quantization only where the engine does not read it is refused
/// rather than taken for BF16; the encoder reads no weight the language model's quantization covers.
pub(crate) fn precision(checkpoint: &Checkpoint, is_encoder: bool) -> Result<Dtype, LoadError> {
    if is_encoder {
        return Ok(Dtype::BF16);
    }
    let declaration = checkpoint.declaration()?;
    if declaration.is_none() && checkpoint.quantization().is_none() {
        return Ok(Dtype::BF16);
    }
    if declaration.is_some_and(|q| q["format"] == "nvfp4-pack-quantized") {
        return Ok(Dtype::U8);
    }
    let algo = declaration
        .and_then(|declared| declared.get("quant_algo"))
        .and_then(Value::as_str);
    Ok(match algo {
        Some("NVFP4" | "W4A16_NVFP4") => Dtype::U8,
        _ => Dtype::F8_E4M3,
    })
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

/// Exclusive ownership and poison state for HBM-resident weight trees.
pub(crate) struct HbmWeights<T> {
    inner: T,
    ownership: Arc<()>,
    poisoned: bool,
}

impl<T> HbmWeights<T> {
    pub(crate) fn new(inner: T) -> Self {
        Self {
            inner,
            ownership: Arc::new(()),
            poisoned: false,
        }
    }

    pub(crate) fn get(&self) -> &T {
        &self.inner
    }

    fn check(&self) -> Result<&T, ()> {
        (!self.poisoned).then_some(&self.inner).ok_or(())
    }

    pub(crate) fn check_load(&self) -> Result<&T, LoadError> {
        self.check().map_err(|()| LoadError::Device {
            path: "weights".into(),
            source: furiosa_opt_std::Error::Poisoned,
        })
    }

    pub(crate) fn check_io(&self) -> io::Result<&T> {
        self.check()
            .map_err(|()| io::Error::other("HBM weights are poisoned after a failed overwrite"))
    }

    pub(crate) fn replace(
        &self,
        build: impl FnOnce(&T) -> Result<T, LoadError>,
    ) -> Result<Self, LoadError> {
        Ok(Self {
            inner: build(self.check_load()?)?,
            ownership: Arc::clone(&self.ownership),
            poisoned: false,
        })
    }

    pub(crate) fn overwrite(
        &mut self,
        write: impl FnOnce(&mut T) -> Result<(), LoadError>,
    ) -> Result<(), LoadError> {
        self.check_load()?;
        if Arc::strong_count(&self.ownership) > 1 {
            return Err(LoadError::InvalidData {
                name: "weights".into(),
                reason: "HBM weights are shared with another handle; use replace instead".into(),
            });
        }
        write(&mut self.inner).inspect_err(|_| self.poisoned = true)
    }
}

#[cfg(test)]
mod tests {
    use super::{Quantization, resolve_architecture};
    use crate::Storage;
    use crate::checkpoint::{Checkpoint, Load, LoadError, Loader};
    use crate::decoder::{self, Decoder};
    use crate::encoder::{self, Audio, Vision};
    use crate::registry::{Class, Implementation, Pipeline};
    use crate::tensor::Source;
    use furiosa_opt_std::prelude::Placement;
    use serde_json::json;

    /// A config's architecture is the first of its `architectures`, then its `_class_name`, that
    /// the registry lists, refused or not, past any unknown name; names it lists none of are
    /// invalid.
    #[test]
    fn selects_the_first_listed_architecture() {
        let empty = tempfile::tempdir().unwrap();
        let refusal = |config| {
            let checkpoint = Checkpoint::new(empty.path(), Some(config)).unwrap();
            match Decoder::<Storage>::open(&checkpoint, decoder::Options::new()) {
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

        let vision = Vision::<Storage>::open(&media, encoder::Options::new()).unwrap();
        assert_eq!(vision.config().chips, 1);
        assert_eq!(vision.config().input, 6912);
        assert_eq!(vision.config().output, 3840);
        let audio = Audio::<Storage>::open(&media, encoder::Options::new()).unwrap();
        assert_eq!(audio.config().chips, 1);
        assert_eq!(audio.config().input, 640);
        assert_eq!(audio.config().output, 3840);

        assert!(matches!(
            Decoder::<Storage>::open(&media, decoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder" && reason == "a media encoder loads alone; use Vision or Audio"
        ));

        let qwen3 = Checkpoint::new(
            empty.path(),
            Some(json!({"architectures": ["Qwen3ForCausalLM"]})),
        )
        .unwrap();
        assert!(matches!(
            Vision::<Storage>::open(&qwen3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "encoder"
                    && reason == "this architecture holds no media encoder that loads alone"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&qwen3, encoder::Options::new()),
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
            Decoder::<Storage>::open(&h3, decoder::Options::new()),
            Err(LoadError::Unsupported { name, reason })
                if name == "pipeline" && reason == "a pipeline loads through its family"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&h3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&h3, encoder::Options::new()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
    }

    /// An unregistered pipeline type is refused before inspecting component documents or weights.
    #[test]
    fn refuses_a_different_pipeline_type_before_documents_and_weights() {
        use crate::diffusion::minimax_h3;

        struct OtherPipeline;

        impl Pipeline for OtherPipeline {
            const SIZE: &'static str = <minimax_h3::Pipeline as Pipeline>::SIZE;
            const CLASS: Class = minimax_h3::Pipeline::CLASS;
            const CHIPS: usize = minimax_h3::Pipeline::CHIPS;
            type Inputs = ();
            type Prepared = ();

            fn scope(_: &Checkpoint) -> Result<&'static str, LoadError> {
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

    /// `HbmWeights::overwrite` refuses shared aliases before writing and resumes once exclusive.
    #[test]
    fn refuses_overwrite_when_hbm_weights_are_shared() {
        use super::HbmWeights;

        let mut parent = HbmWeights::new(0usize);
        parent
            .overwrite(|writes| {
                *writes += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(*parent.get(), 1);

        let mut child = parent.replace(|&writes| Ok(writes)).unwrap();
        let mut touched = false;
        let refused = parent.overwrite(|_| {
            touched = true;
            Ok(())
        });
        assert!(matches!(
            refused,
            Err(LoadError::InvalidData { name, .. }) if name == "weights"
        ));
        assert!(!touched);

        let refused_child = child.overwrite(|_| {
            touched = true;
            Ok(())
        });
        assert!(matches!(
            refused_child,
            Err(LoadError::InvalidData { name, .. }) if name == "weights"
        ));
        assert!(!touched);

        let mut grandchild = child.replace(|&writes| Ok(writes)).unwrap();
        drop(child);
        assert!(matches!(
            grandchild.overwrite(|_| Ok(())),
            Err(LoadError::InvalidData { name, .. }) if name == "weights"
        ));

        drop(parent);
        grandchild
            .overwrite(|writes| {
                *writes += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(*grandchild.get(), 2);
    }

    /// Any error returned by `HbmWeights::overwrite` poisons all later operations so torn HBM
    /// weights can never be served.
    #[test]
    fn poisons_hbm_weights_on_any_overwrite_error() {
        use super::HbmWeights;

        let check_poisoned = |weights: &mut HbmWeights<usize>| {
            assert!(matches!(
                weights.check_load(),
                Err(LoadError::Device {
                    source: furiosa_opt_std::Error::Poisoned,
                    ..
                })
            ));
            assert!(
                weights
                    .check_io()
                    .unwrap_err()
                    .to_string()
                    .contains("poisoned")
            );
            let mut ran = false;
            assert!(matches!(
                weights.replace(|_| {
                    ran = true;
                    Ok(0)
                }),
                Err(LoadError::Device {
                    source: furiosa_opt_std::Error::Poisoned,
                    ..
                })
            ));
            assert!(matches!(
                weights.overwrite(|_| {
                    ran = true;
                    Ok(())
                }),
                Err(LoadError::Device {
                    source: furiosa_opt_std::Error::Poisoned,
                    ..
                })
            ));
            assert!(!ran);
        };

        for error in [
            LoadError::InvalidData {
                name: "weight".into(),
                reason: "bad shape".into(),
            },
            LoadError::Unexpected(vec!["extra".into()]),
            LoadError::Device {
                path: "layers.0.weight".into(),
                source: furiosa_opt_std::Error::Poisoned,
            },
        ] {
            let expected = std::mem::discriminant(&error);
            let mut weights = HbmWeights::new(0usize);
            let returned = weights
                .overwrite(|writes| {
                    *writes += 1;
                    Err(error)
                })
                .unwrap_err();
            assert_eq!(std::mem::discriminant(&returned), expected);
            check_poisoned(&mut weights);
        }
    }

    /// Stage-1 header parsing refuses a non-float dtype or a wrong shape without reading values.
    #[test]
    fn rejects_invalid_declared_headers() {
        use furiosa_opt_kernels::ops::attention::full::head::Replicated;
        use furiosa_opt_std::prelude::*;

        axes![Head = 4];
        type Leaf = Source<bf16, m![1], Replicated<Head>>;
        for (dtype, shape, bytes) in [("U8", vec![4], 4), ("BF16", vec![2, 2], 8)] {
            let folder = tempfile::tempdir().unwrap();
            std::fs::write(folder.path().join("config.json"), b"{}").unwrap();
            let header = serde_json::to_vec(&json!({
                "weight": {"dtype": dtype, "shape": shape, "data_offsets": [0, bytes]},
            }))
            .unwrap();
            let length = u64::try_from(header.len()).unwrap().to_le_bytes();
            std::fs::write(
                folder.path().join("model.safetensors"),
                [&length[..], &header].concat(),
            )
            .unwrap();
            let checkpoint = Checkpoint::declared(folder.path()).unwrap();
            let result = Loader::new(&checkpoint)
                .strict(|loader| loader.field("weight", "weight", Leaf::load));
            assert!(matches!(
                result,
                Err(LoadError::InvalidData { name, .. }) if name == "weight"
            ));
        }
    }
}
