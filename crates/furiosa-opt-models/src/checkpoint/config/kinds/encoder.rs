//! Hugging Face configuration schemas and [`Family`] implementations for encoder model families.

pub(crate) mod bert {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::ops::pointwise::activation::Activation;
    use serde::{Deserialize, de::IgnoredAny};
    use std::{collections::BTreeMap, io, num::NonZeroUsize};

    /// Prediction contract selected by the checkpoint's caller.
    #[derive(Clone, Copy)]
    pub(crate) enum Head {
        /// Hidden features, with a pooler when its checkpoint weights exist.
        Hidden,
        /// Masked-token vocabulary logits.
        Masked,
        /// Sequence-label logits from caller-selected rows.
        SequenceClassification,
        /// Per-token label logits.
        TokenClassification,
    }

    /// Parsed encoder geometry and prediction-head settings.
    #[derive(Clone)]
    pub(crate) struct Config {
        /// Requested prediction contract.
        pub head: Head,
        /// Hidden feature width.
        pub hidden: usize,
        /// Feed-forward expansion width.
        pub intermediate: usize,
        /// Number of token embeddings.
        pub vocabulary: usize,
        /// Number of absolute position embeddings.
        pub positions: usize,
        /// Number of token-type embeddings.
        pub segments: usize,
        /// Attention heads per layer.
        pub heads: usize,
        /// Encoder layer count.
        pub layers: usize,
        /// Number of classifier output labels.
        pub labels: usize,
        /// Checkpoint feed-forward activation.
        pub activation: Activation,
        /// Layer-normalization epsilon.
        pub epsilon: f64,
        /// Whether the masked head shares token embedding weights.
        pub tied: bool,
        /// The checkpoint's `model_type`, which names its position convention.
        pub model_type: Option<String>,
        /// The padding token's index, by which RoBERTa offsets its positions.
        pub padding: Option<i64>,
    }

    impl Family for Config {
        type Hf = Hf;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }

    /// A bidirectional encoder's checkpoint configuration.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        architectures: Option<Vec<String>>,
        model_type: Option<String>,
        pad_token_id: Option<i64>,
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        max_position_embeddings: usize,
        type_vocab_size: Option<usize>,
        num_attention_heads: usize,
        num_hidden_layers: usize,
        num_labels: Option<usize>,
        id2label: Option<BTreeMap<String, IgnoredAny>>,
        hidden_act: Option<String>,
        layer_norm_eps: Option<f64>,
        tie_word_embeddings: Option<bool>,
        position_embedding_type: Option<String>,
        is_decoder: Option<bool>,
    }

    impl TryFrom<Hf> for Config {
        type Error = io::Error;

        /// Narrows a bidirectional encoder checkpoint to the prediction head its architecture
        /// declares.
        fn try_from(hf: Hf) -> io::Result<Self> {
            // The first declared name that names a head decides it, since a framework's fallback
            // names may precede the native one.
            let head = (hf.architectures.iter().flatten())
                .find_map(|name| match name.as_str() {
                    "BertForMaskedLM" => Some(Head::Masked),
                    "BertForSequenceClassification" => Some(Head::SequenceClassification),
                    "BertForTokenClassification" => Some(Head::TokenClassification),
                    _ => None,
                })
                .unwrap_or(Head::Hidden);
            if hf.position_embedding_type.as_deref().unwrap_or("absolute") != "absolute"
                || hf.is_decoder.unwrap_or(false)
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "this encoder uses absolute positions and bidirectional attention",
                ));
            }
            let dimension = |name: &str, value: usize| {
                NonZeroUsize::new(value)
                    .map(NonZeroUsize::get)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("{name}: expected positive dimension"),
                        )
                    })
            };
            let labels = hf
                .num_labels
                .unwrap_or_else(|| hf.id2label.map_or(2, |labels| labels.len()));
            let config = Self {
                head,
                hidden: dimension("hidden_size", hf.hidden_size)?,
                intermediate: dimension("intermediate_size", hf.intermediate_size)?,
                vocabulary: dimension("vocab_size", hf.vocab_size)?,
                positions: dimension("max_position_embeddings", hf.max_position_embeddings)?,
                segments: dimension("type_vocab_size", hf.type_vocab_size.unwrap_or(2))?,
                heads: dimension("num_attention_heads", hf.num_attention_heads)?,
                layers: dimension("num_hidden_layers", hf.num_hidden_layers)?,
                labels: dimension("num_labels", labels)?,
                activation: match hf.hidden_act.as_deref().unwrap_or("gelu") {
                    "gelu" => Activation::Gelu,
                    "gelu_new" | "gelu_pytorch_tanh" => Activation::NewGelu,
                    "relu" => Activation::Relu,
                    "silu" | "swish" => Activation::Silu,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "unimplemented encoder activation",
                        ));
                    }
                },
                epsilon: hf.layer_norm_eps.unwrap_or(1e-12),
                tied: hf.tie_word_embeddings.unwrap_or(true),
                model_type: hf.model_type,
                padding: hf.pad_token_id,
            };
            if config.hidden % config.heads != 0
                || !config.epsilon.is_finite()
                || config.epsilon <= 0.0
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid attention width or normalization epsilon",
                ));
            }
            Ok(config)
        }
    }
}

pub(crate) mod bge_m3 {
    use super::bert;
    use crate::checkpoint::config::{Constant, Family, Literal, flattened};
    use furiosa_opt_kernels::modules::language;
    use serde::Deserialize;
    use std::io;

    /// XLM-RoBERTa encoder configuration and retrieval output choice.
    #[derive(Clone)]
    pub(crate) struct Config {
        /// Shared bidirectional encoder geometry.
        pub encoder: bert::Config,
        /// Requested retrieval heads.
        pub head: language::RetrievalHead<bool, bool, bool>,
    }

    impl Family for Config {
        type Hf = Hf;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }

    /// An XLM-RoBERTa encoder's checkpoint configuration.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        #[serde(flatten, deserialize_with = "flattened")]
        encoder: bert::Hf,
        #[serde(flatten, deserialize_with = "flattened")]
        positions: Positions,
    }

    /// XLM-RoBERTa's position convention, which offsets each position past the padding index.
    #[derive(Deserialize)]
    struct Positions {
        model_type: Literal<"xlm-roberta">,
        pad_token_id: Constant<1>,
    }

    impl TryFrom<Hf> for Config {
        type Error = io::Error;

        /// Narrows the encoder, requesting every retrieval head.
        fn try_from(hf: Hf) -> io::Result<Self> {
            let Hf {
                encoder,
                positions:
                    Positions {
                        model_type: Literal,
                        pad_token_id: Constant,
                    },
            } = hf;
            Ok(Self {
                encoder: encoder.try_into()?,
                head: language::RetrievalHead {
                    dense: true,
                    tokens: true,
                    sparse: true,
                },
            })
        }
    }
}

pub(crate) mod clip {
    use crate::checkpoint::config::{self, Family};
    use furiosa_opt_kernels::ops::pointwise::activation::Activation;
    use serde::Deserialize;
    use std::{io, num::NonZeroUsize};

    /// Parsed text encoder dimensions, normalization and projection choice.
    #[derive(Clone)]
    pub(crate) struct Config {
        /// Hidden feature width.
        pub hidden: usize,
        /// Feed-forward expansion width.
        pub intermediate: usize,
        /// Attention heads per layer.
        pub heads: usize,
        /// Encoder layer count.
        pub layers: usize,
        /// Number of token embeddings.
        pub vocabulary: usize,
        /// Number of absolute position embeddings.
        pub positions: usize,
        /// Layer-normalization epsilon.
        pub epsilon: f64,
        /// Checkpoint feed-forward activation.
        pub activation: Activation,
        /// Output width when a learned text projection is requested.
        pub projection: Option<usize>,
    }

    impl Family for Config {
        type Hf = Hf;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }

    /// A text encoder's checkpoint configuration.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        architectures: Option<Vec<String>>,
        model_type: Option<String>,
        projection_dim: Option<usize>,
        #[serde(flatten, deserialize_with = "config::text")]
        text: Tower,
    }

    impl TryFrom<Hf> for Config {
        type Error = io::Error;

        /// Narrows text geometry with whether the declared architecture has a projection head.
        fn try_from(hf: Hf) -> io::Result<Self> {
            let projected = (hf.architectures.iter().flatten())
                .any(|name| matches!(name.as_str(), "CLIPTextModelWithProjection" | "CLIPModel"));
            let siglip = hf
                .model_type
                .as_deref()
                .is_some_and(|kind| matches!(kind, "siglip" | "siglip_text_model"));
            let text = hf.text;
            let dimension = |name: &str, value: Option<usize>, default| {
                NonZeroUsize::new(value.unwrap_or(default))
                    .map(NonZeroUsize::get)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("{name}: expected positive dimension"),
                        )
                    })
            };
            let default = if siglip {
                "gelu_pytorch_tanh"
            } else {
                "quick_gelu"
            };
            let activation = match text.hidden_act.as_deref().unwrap_or(default) {
                "quick_gelu" => Activation::QuickGelu,
                "gelu" => Activation::Gelu,
                "gelu_new" | "gelu_pytorch_tanh" => Activation::NewGelu,
                "relu" => Activation::Relu,
                "silu" | "swish" => Activation::Silu,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "unimplemented feedforward activation",
                    ));
                }
            };
            let config = Self {
                activation,
                hidden: dimension(
                    "hidden_size",
                    text.hidden_size,
                    if siglip { 768 } else { 512 },
                )?,
                intermediate: dimension(
                    "intermediate_size",
                    text.intermediate_size,
                    if siglip { 3072 } else { 2048 },
                )?,
                heads: dimension(
                    "num_attention_heads",
                    text.num_attention_heads,
                    if siglip { 12 } else { 8 },
                )?,
                layers: dimension("num_hidden_layers", text.num_hidden_layers, 12)?,
                vocabulary: dimension(
                    "vocab_size",
                    text.vocab_size,
                    if siglip { 32000 } else { 49408 },
                )?,
                positions: dimension(
                    "max_position_embeddings",
                    text.max_position_embeddings,
                    if siglip { 64 } else { 77 },
                )?,
                epsilon: text
                    .layer_norm_eps
                    .unwrap_or(if siglip { 1e-6 } else { 1e-5 }),
                projection: projected
                    .then(|| match hf.projection_dim {
                        Some(dimension) => NonZeroUsize::new(dimension)
                            .map(NonZeroUsize::get)
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "projection_dim must be positive",
                                )
                            }),
                        None => dimension("projection_dim", text.projection_dim, 512),
                    })
                    .transpose()?,
            };
            if config.hidden % config.heads != 0
                || !config.epsilon.is_finite()
                || config.epsilon <= 0.0
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid text encoder dimensions or normalization",
                ));
            }
            Ok(config)
        }
    }

    /// The text tower's geometry, each field defaulting by the model type.
    #[derive(Deserialize)]
    struct Tower {
        hidden_size: Option<usize>,
        intermediate_size: Option<usize>,
        num_attention_heads: Option<usize>,
        num_hidden_layers: Option<usize>,
        vocab_size: Option<usize>,
        max_position_embeddings: Option<usize>,
        hidden_act: Option<String>,
        layer_norm_eps: Option<f64>,
        projection_dim: Option<usize>,
    }
}

pub(crate) mod vision {
    use crate::checkpoint::config;
    use serde::Deserialize;
    use std::io;

    /// Image tower family and its embedding and pooling conventions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Family {
        /// Class-token image encoding.
        Clip,
        /// Patch-only encoding with optional attention pooling.
        Siglip,
    }

    /// Parsed image geometry and feature-readout settings.
    #[derive(Clone)]
    pub(crate) struct Config {
        /// Image tower family.
        pub family: Family,
        /// Input pixel channels.
        pub channels: usize,
        /// Image height and width in pixels.
        pub image: [usize; 2],
        /// Square patch side length in pixels.
        pub patch: usize,
        /// Hidden feature width.
        pub width: usize,
        /// Feed-forward expansion width.
        pub intermediate: usize,
        /// Attention heads per layer.
        pub heads: usize,
        /// Encoder layer count.
        pub layers: usize,
        /// Layer-normalization epsilon.
        pub epsilon: f32,
        /// CLIP projection output width, when requested.
        pub projection: Option<usize>,
        /// Checkpoint `vision_use_head` flag, used to select SigLIP attention pooling.
        pub pool: bool,
    }

    impl config::Family for Config {
        type Hf = Hf;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }

    /// An image tower's checkpoint configuration.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        architectures: Option<Vec<String>>,
        model_type: Option<String>,
        projection_dim: Option<usize>,
        #[serde(flatten, deserialize_with = "config::vision")]
        tower: Tower,
    }

    impl TryFrom<Hf> for Config {
        type Error = io::Error;

        /// Narrows an image tower configuration with the projection its architecture declares.
        fn try_from(hf: Hf) -> io::Result<Self> {
            let projected = (hf.architectures.iter().flatten())
                .any(|name| matches!(name.as_str(), "CLIPVisionModelWithProjection" | "CLIPModel"));
            let tower = hf.tower;
            let family = match tower.model_type.as_deref().or(hf.model_type.as_deref()) {
                Some("clip" | "clip_vision_model") => Family::Clip,
                Some("siglip" | "siglip_vision_model") => Family::Siglip,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected CLIP or SigLIP vision config",
                    ));
                }
            };
            let dimension = |name: &str, value: Option<usize>, default: usize| {
                Some(value.unwrap_or(default))
                    .filter(|&value| value > 0)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("{name}: expected positive dimension"),
                        )
                    })
            };
            let pair = |name: &str, value: Option<Size>, default: usize| match value {
                Some(Size::Pair(axes)) if axes.iter().all(|&axis| axis > 0) => Ok(axes),
                Some(Size::Pair(_)) => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{name}: expected two positive dimensions"),
                )),
                Some(Size::Side(side)) => dimension(name, Some(side), default).map(|n| [n, n]),
                None => dimension(name, None, default).map(|n| [n, n]),
            };
            let image = pair("image_size", tower.image_size, 224)?;
            let patch = pair(
                "patch_size",
                tower.patch_size,
                if family == Family::Clip { 32 } else { 16 },
            )?;
            let activation = tower
                .hidden_act
                .as_deref()
                .unwrap_or(if family == Family::Clip {
                    "quick_gelu"
                } else {
                    "gelu_pytorch_tanh"
                });
            if patch[0] != patch[1]
                || image.iter().any(|size| size % patch[0] != 0)
                || !matches!(
                    (family, activation),
                    (Family::Clip, "quick_gelu")
                        | (Family::Siglip, "gelu_pytorch_tanh" | "gelu_new")
                )
                || (projected && family != Family::Clip)
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "unsupported vision patch, activation, or projection",
                ));
            }
            let epsilon =
                tower
                    .layer_norm_eps
                    .unwrap_or(if family == Family::Clip { 1e-5 } else { 1e-6 })
                    as f32;
            let width = dimension("hidden_size", tower.hidden_size, 768)?;
            let heads = dimension("num_attention_heads", tower.num_attention_heads, 12)?;
            if !epsilon.is_finite() || epsilon <= 0.0 || width % heads != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid vision attention or normalization dimensions",
                ));
            }
            let projection = projected
                .then(|| {
                    Some(hf.projection_dim.or(tower.projection_dim).unwrap_or(512))
                        .filter(|&dimension| dimension > 0)
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "projection_dim must be positive",
                            )
                        })
                })
                .transpose()?;
            Ok(Self {
                family,
                channels: dimension("num_channels", tower.num_channels, 3)?,
                image,
                patch: patch[0],
                width,
                intermediate: dimension("intermediate_size", tower.intermediate_size, 3072)?,
                heads,
                layers: dimension("num_hidden_layers", tower.num_hidden_layers, 12)?,
                epsilon,
                projection,
                pool: tower.vision_use_head.unwrap_or(true),
            })
        }
    }

    /// The image tower's geometry, each field defaulting by the tower's family.
    #[derive(Deserialize)]
    struct Tower {
        model_type: Option<String>,
        projection_dim: Option<usize>,
        image_size: Option<Size>,
        patch_size: Option<Size>,
        num_channels: Option<usize>,
        hidden_size: Option<usize>,
        intermediate_size: Option<usize>,
        num_attention_heads: Option<usize>,
        num_hidden_layers: Option<usize>,
        hidden_act: Option<String>,
        layer_norm_eps: Option<f64>,
        vision_use_head: Option<bool>,
    }

    /// A square image or patch side, or its `[height, width]`.
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Size {
        Side(usize),
        Pair([usize; 2]),
    }

    impl Config {
        /// Whether the parsed head flag or projection requests a pooled output.
        pub(crate) fn pooled(&self) -> bool {
            self.pool || self.projection.is_some()
        }
    }
}

pub(crate) mod contrastive {
    use super::{clip, vision};
    use crate::checkpoint::config::{Family, flattened};
    use serde::{Deserialize, de::IgnoredAny};
    use std::{collections::BTreeMap, io};

    /// Text and image tower configurations with their shared retrieval family.
    #[derive(Clone)]
    pub(crate) struct Config {
        /// Checkpoint family selecting both towers and the logit head.
        pub family: vision::Family,
        /// Text tower configuration.
        pub text: clip::Config,
        /// Image tower configuration.
        pub image: vision::Config,
        /// SigLIP text projection width, required to match the image output width.
        pub text_projection: usize,
    }

    impl Family for Config {
        type Hf = Hf;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }

    /// A full contrastive checkpoint's configuration: its family and both towers.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        #[serde(flatten, deserialize_with = "flattened")]
        pair: Pair,
        #[serde(flatten, deserialize_with = "flattened")]
        text: clip::Hf,
        #[serde(flatten, deserialize_with = "flattened")]
        image: vision::Hf,
    }

    /// The fields of a dual encoder's checkpoint configuration that pair its towers.
    #[derive(Deserialize)]
    struct Pair {
        model_type: Option<String>,
        text_config: Option<Tower>,
        vision_config: Option<BTreeMap<String, IgnoredAny>>,
    }

    /// The text tower's output width: its projection, else its hidden width.
    #[derive(Deserialize)]
    struct Tower {
        projection_size: Option<usize>,
        hidden_size: Option<usize>,
    }

    impl TryFrom<Hf> for Config {
        type Error = io::Error;

        /// Narrows both towers of a full contrastive checkpoint configuration.
        fn try_from(Hf { pair, text, image }: Hf) -> io::Result<Self> {
            let family = match pair.model_type.as_deref() {
                Some("clip") => vision::Family::Clip,
                Some("siglip") => vision::Family::Siglip,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected full CLIP or SigLIP configuration",
                    ));
                }
            };
            let (Some(tower), Some(_)) = (pair.text_config, pair.vision_config) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing text_config or vision_config",
                ));
            };
            let text_projection = Some(tower.projection_size.or(tower.hidden_size).unwrap_or(768))
                .filter(|&size| size > 0)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "projection_size must be positive",
                    )
                })?;
            Ok(Self {
                family,
                text: text.try_into()?,
                image: image.try_into()?,
                text_projection,
            })
        }
    }
}
