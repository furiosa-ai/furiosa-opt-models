//! Hugging Face configuration schemas and [`Family`] implementations for vision-language model
//! families.

pub(crate) mod gemma4_unified {
    use crate::checkpoint::config::{self, Constant, Family, Literal};
    use furiosa_opt_kernels::models::vision_language::gemma4_unified::{
        Embed, Positions, Samples, Text,
    };
    use serde::Deserialize;
    use std::io;

    const EPSILON: usize = 1e-6_f32.to_bits() as usize;

    /// Checked media-embedder configuration for `gemma4_unified`.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Config;

    /// The config values the embedders' widths are fixed to: the text width, the vision embedding
    /// width, the position table, a merged patch of 3 x 16 x 16 pixels pooled 3 x 3, and the audio
    /// frame.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        model_type: Literal<"gemma4_unified">,
        text_config: TextHf,
        vision_config: VisionHf,
        audio_config: AudioHf,
    }

    #[derive(Deserialize)]
    struct TextHf {
        hidden_size: config::Size<Text>,
    }

    #[derive(Deserialize)]
    struct VisionHf {
        mm_embed_dim: config::Size<Embed>,
        mm_posemb_size: config::Size<Positions>,
        patch_size: Constant<16>,
        pooling_kernel_size: Constant<3>,
        rms_norm_eps: f64,
    }

    #[derive(Deserialize)]
    struct AudioHf {
        audio_embed_dim: config::Size<Samples>,
        rms_norm_eps: f64,
    }

    impl TryFrom<Hf> for Config {
        type Error = io::Error;

        fn try_from(hf: Hf) -> io::Result<Self> {
            let Hf {
                model_type: Literal,
                text_config:
                    TextHf {
                        hidden_size: config::Size { .. },
                    },
                vision_config:
                    VisionHf {
                        mm_embed_dim: config::Size { .. },
                        mm_posemb_size: config::Size { .. },
                        patch_size: Constant,
                        pooling_kernel_size: Constant,
                        rms_norm_eps: vision,
                    },
                audio_config:
                    AudioHf {
                        audio_embed_dim: config::Size { .. },
                        rms_norm_eps: audio,
                    },
            } = hf;
            let compiled = f64::from(f32::from_bits(EPSILON as u32));
            config::compiled("vision_config.rms_norm_eps", vision as f32 as f64, compiled)?;
            config::compiled("audio_config.rms_norm_eps", audio as f32 as f64, compiled)?;
            Ok(Self)
        }
    }

    impl Family for Config {
        type Hf = Hf;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }

    /// Parse a checkpoint config, refusing widths or norm epsilons the embedders do not compile.
    pub(crate) fn parse_config(document: &serde_json::Value) -> io::Result<()> {
        Config::parse(document).map(drop)
    }
}

pub(crate) mod llava {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::decoder::Geometry;
    use furiosa_opt_kernels::models::vision_language::llava::Size;
    use serde::Deserialize;
    use std::io;

    const IMAGE_TOKEN: i64 = 32000;
    const FEATURE_LAYER: i64 = -2;

    pub(crate) mod vision {
        use furiosa_opt_kernels::models::vision_language::llava::vision::{
            Channels, Embedding, Heads, Height, Intermediate, LAYERS, Patch,
        };
        use furiosa_opt_std::prelude::AxisName;
        use serde::Deserialize;
        use std::io;

        const EPSILON: f32 = 1e-5;

        /// What the image tower's `vision_config` declares that the size fixes, and the features
        /// the tower does not serve; an absent key holds `CLIPVisionConfig`'s default.
        #[derive(Deserialize)]
        #[serde(default)]
        pub(crate) struct Config {
            model_type: String,
            hidden_size: usize,
            intermediate_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            num_channels: usize,
            image_size: usize,
            patch_size: usize,
            layer_norm_eps: f64,
            hidden_act: String,
        }

        /// `CLIPVisionConfig`'s defaults, the model type a LLaVA config's image half names when it
        /// names none.
        impl Default for Config {
            fn default() -> Self {
                Self {
                    model_type: "clip_vision_model".into(),
                    hidden_size: 768,
                    intermediate_size: 3072,
                    num_hidden_layers: 12,
                    num_attention_heads: 12,
                    num_channels: 3,
                    image_size: 224,
                    patch_size: 32,
                    layer_norm_eps: 1e-5,
                    hidden_act: "quick_gelu".into(),
                }
            }
        }

        impl Config {
            /// Refuses a vision config the tower does not serve: a value it does not hold is
            /// invalid, an activation it does not have unsupported.
            pub(crate) fn check(&self) -> io::Result<()> {
                let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
                if self.model_type != "clip_vision_model" {
                    return Err(invalid(format!(
                        "model_type: {}, the tower is clip_vision_model",
                        self.model_type
                    )));
                }
                let fixed = [
                    ("hidden_size", self.hidden_size, Embedding::SIZE),
                    (
                        "intermediate_size",
                        self.intermediate_size,
                        Intermediate::SIZE,
                    ),
                    ("num_hidden_layers", self.num_hidden_layers, LAYERS),
                    ("num_attention_heads", self.num_attention_heads, Heads::SIZE),
                    ("num_channels", self.num_channels, Channels::SIZE),
                    ("image_size", self.image_size, Height::SIZE),
                    ("patch_size", self.patch_size, Patch::SIZE),
                ];
                if let Some((key, declared, held)) = fixed
                    .into_iter()
                    .find(|(_, declared, held)| declared != held)
                {
                    return Err(invalid(format!(
                        "{key}: {declared}, the tower holds {held}"
                    )));
                }
                if self.layer_norm_eps as f32 != EPSILON {
                    return Err(invalid(format!(
                        "layer_norm_eps: {}, the tower holds {EPSILON}",
                        self.layer_norm_eps
                    )));
                }
                match self.hidden_act.as_str() {
                    "quick_gelu" => Ok(()),
                    _ => Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "hidden_act: the tower's feed-forward is quick GELU",
                    )),
                }
            }
        }
    }

    pub(crate) mod language {
        use furiosa_opt_kernels::models::vision_language::llava::language::{
            Head, Heads, Hidden, Intermediate, LAYERS, Queries, Vocabulary,
        };
        use furiosa_opt_std::prelude::AxisName;
        use serde::Deserialize;
        use serde_json::Value;
        use std::io;

        const EPSILON: f32 = 1e-5;
        const THETA: f64 = 10000.0;
        const POSITIONS: usize = 4096;

        /// What the language model's `text_config` declares that the size fixes, and the features
        /// the decoder does not serve; an absent key holds `LlamaConfig`'s default.
        #[derive(Deserialize)]
        #[serde(default)]
        pub(crate) struct Config {
            model_type: String,
            hidden_size: usize,
            intermediate_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            num_key_value_heads: Option<usize>,
            head_dim: Option<usize>,
            vocab_size: usize,
            rms_norm_eps: f64,
            max_position_embeddings: usize,
            rope_theta: Option<f64>,
            rope_scaling: Option<Value>,
            rope_parameters: Option<Rope>,
            hidden_act: String,
            attention_bias: bool,
            mlp_bias: bool,
            tie_word_embeddings: bool,
        }

        /// A rotation as Transformers 5 writes it: its type and its base.
        #[derive(Deserialize)]
        pub(crate) struct Rope {
            rope_type: String,
            rope_theta: Option<f64>,
        }

        /// `LlamaConfig`'s defaults, the model type a LLaVA config's text half names when it names
        /// none.
        impl Default for Config {
            fn default() -> Self {
                Self {
                    model_type: "llama".into(),
                    hidden_size: 4096,
                    intermediate_size: 11008,
                    num_hidden_layers: 32,
                    num_attention_heads: 32,
                    num_key_value_heads: None,
                    head_dim: None,
                    vocab_size: 32000,
                    rms_norm_eps: 1e-6,
                    max_position_embeddings: 2048,
                    rope_theta: None,
                    rope_scaling: None,
                    rope_parameters: None,
                    hidden_act: "silu".into(),
                    attention_bias: false,
                    mlp_bias: false,
                    tie_word_embeddings: false,
                }
            }
        }

        impl Config {
            /// Refuses a text config the decoder does not serve: a value it does not hold is
            /// invalid, a feature it does not have unsupported.
            pub(crate) fn check(&self) -> io::Result<()> {
                let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
                let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
                if self.model_type != "llama" {
                    return Err(invalid(format!(
                        "model_type: {}, the decoder is llama",
                        self.model_type
                    )));
                }
                let heads = self.num_attention_heads;
                let fixed = [
                    ("hidden_size", self.hidden_size, Hidden::SIZE),
                    (
                        "intermediate_size",
                        self.intermediate_size,
                        Intermediate::SIZE,
                    ),
                    ("num_hidden_layers", self.num_hidden_layers, LAYERS),
                    ("num_attention_heads", heads, Queries::SIZE),
                    (
                        "num_key_value_heads",
                        self.num_key_value_heads.unwrap_or(heads),
                        Heads::SIZE,
                    ),
                    (
                        "head_dim",
                        self.head_dim.unwrap_or(self.hidden_size / heads.max(1)),
                        Head::SIZE,
                    ),
                ];
                if let Some((key, declared, held)) = fixed
                    .into_iter()
                    .find(|(_, declared, held)| declared != held)
                {
                    return Err(invalid(format!(
                        "{key}: {declared}, the decoder holds {held}"
                    )));
                }
                if !(1..=Vocabulary::SIZE).contains(&self.vocab_size) {
                    return Err(invalid(format!(
                        "vocab_size: {}, the decoder compiles {} rows",
                        self.vocab_size,
                        Vocabulary::SIZE
                    )));
                }
                if self.rms_norm_eps as f32 != EPSILON {
                    return Err(invalid(format!(
                        "rms_norm_eps: {}, the decoder holds {EPSILON}",
                        self.rms_norm_eps
                    )));
                }
                let rope = self.rope_parameters.as_ref();
                let theta = rope
                    .and_then(|rope| rope.rope_theta)
                    .or(self.rope_theta)
                    .unwrap_or(THETA);
                if theta != THETA {
                    return Err(invalid(format!(
                        "rope_theta: {theta}, the decoder holds {THETA}"
                    )));
                }
                if self.tie_word_embeddings {
                    return Err(invalid(
                        "tie_word_embeddings: true, the decoder's head is its own".into(),
                    ));
                }
                if self.max_position_embeddings > POSITIONS {
                    return Err(unsupported(
                        "max_position_embeddings: past the decoder's 4096 positions",
                    ));
                }
                match (
                    self.rope_scaling.as_ref(),
                    rope.map(|rope| rope.rope_type.as_str()),
                ) {
                    (Some(Value::Null) | None, None | Some("default")) => {}
                    (Some(Value::Null) | None, Some(_)) => {
                        return Err(unsupported(
                            "rope_parameters.rope_type: the decoder rotates without scaling",
                        ));
                    }
                    (Some(_), _) => {
                        return Err(unsupported(
                            "rope_scaling: the decoder rotates without scaling",
                        ));
                    }
                }
                match (self.hidden_act.as_str(), self.attention_bias, self.mlp_bias) {
                    ("silu", false, false) => Ok(()),
                    ("silu", true, _) => Err(unsupported(
                        "attention_bias: the decoder projects without biases",
                    )),
                    ("silu", false, true) => {
                        Err(unsupported("mlp_bias: the decoder projects without biases"))
                    }
                    (_, _, _) => Err(unsupported(
                        "hidden_act: the decoder's feed-forward is SiLU",
                    )),
                }
            }
        }
    }

    /// What a LLaVA checkpoint's config declares that its size fixes, and the features the size
    /// does not serve; an absent key holds `LlavaConfig`'s default.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        model_type: String,
        image_token_index: Option<i64>,
        vision_feature_layer: Option<i64>,
        vision_feature_select_strategy: Option<String>,
        projector_hidden_act: Option<String>,
        multimodal_projector_bias: Option<bool>,
        tie_word_embeddings: Option<bool>,
        text_config: language::Config,
        vision_config: vision::Config,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;
        type Checked = Self;

        /// A config is of a size when its root, its text half and its image half each declare the
        /// size's values; a nested key is named by its dotted path.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let nested = |key: &str, error: io::Error| {
                io::Error::new(error.kind(), format!("{key}.{error}"))
            };
            if config.model_type != "llava" {
                return Err(invalid(format!(
                    "model_type: {}, the size {N} is llava",
                    config.model_type
                )));
            }
            let image = config.image_token_index.unwrap_or(IMAGE_TOKEN);
            if image != IMAGE_TOKEN {
                return Err(invalid(format!(
                    "image_token_index: {image}, the size {N} holds {IMAGE_TOKEN}"
                )));
            }
            let layer = config.vision_feature_layer.unwrap_or(FEATURE_LAYER);
            if layer != FEATURE_LAYER {
                return Err(invalid(format!(
                    "vision_feature_layer: {layer}, the size {N} reads {FEATURE_LAYER}"
                )));
            }
            if !config.multimodal_projector_bias.unwrap_or(true) {
                return Err(invalid(
                    "multimodal_projector_bias: false, the size's projector has biases".into(),
                ));
            }
            if config.tie_word_embeddings.unwrap_or(false) {
                return Err(invalid(format!(
                    "tie_word_embeddings: true, the size {N} ties: false"
                )));
            }
            match config.vision_feature_select_strategy.as_deref() {
                None | Some("default") => {}
                Some(_) => {
                    return Err(unsupported(
                        "vision_feature_select_strategy: the size drops the class row",
                    ));
                }
            }
            match config.projector_hidden_act.as_deref() {
                None | Some("gelu") => {}
                Some(_) => return Err(unsupported("projector_hidden_act: the projector is GELU")),
            }
            config
                .text_config
                .check()
                .map_err(|error| nested("text_config", error))?;
            config
                .vision_config
                .check()
                .map_err(|error| nested("vision_config", error))?;
            Ok(Size)
        }
    }
}

pub(crate) mod mllama {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::vision_language::mllama::{
        Channels, Head, Heads, Height, Hidden, Intermediate, KvWidth, PatchHeight, Size, Tiles,
        VisionHeads, VisionIntermediate, VisionWidth, Vocabulary, text, vision,
    };
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    const IMAGE_TOKEN: usize = Vocabulary::SIZE;
    const TEXT_LAYERS: usize = 40;
    const VISION_LAYERS: usize = 32;
    const GLOBAL_LAYERS: usize = 8;
    const EPSILON: f32 = 1e-5;
    const THETA: f64 = 500000.0;
    const FACTOR: f64 = 8.0;
    const HIGH_FACTOR: f64 = 4.0;
    const LOW_FACTOR: f64 = 1.0;
    const ORIGINAL_POSITIONS: usize = 8192;
    const POSITIONS: usize = 131072;
    const ASPECT_RATIOS: [[usize; 2]; 8] = [
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 4],
        [2, 1],
        [2, 2],
        [3, 1],
        [4, 1],
    ];

    /// What an Mllama checkpoint's config declares that its size fixes, and the features the size
    /// does not serve; an absent key holds `MllamaConfig`'s default.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        model_type: String,
        image_token_index: Option<usize>,
        text_config: Text,
        vision_config: Vision,
    }

    /// The text model's `text_config`; an absent key holds `MllamaTextConfig`'s default.
    #[derive(Deserialize)]
    #[serde(default)]
    pub(crate) struct Text {
        model_type: String,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        vocab_size: usize,
        cross_attention_layers: Vec<usize>,
        rms_norm_eps: f64,
        rope_theta: Option<f64>,
        rope_scaling: Option<Rope>,
        rope_parameters: Option<Rope>,
        max_position_embeddings: usize,
        hidden_act: String,
        tie_word_embeddings: bool,
    }

    /// A rotation's frequencies: Llama 3's, which stretch the low frequencies by `factor`.
    #[derive(Deserialize)]
    pub(crate) struct Rope {
        #[serde(alias = "type")]
        rope_type: String,
        rope_theta: Option<f64>,
        factor: Option<f64>,
        high_freq_factor: Option<f64>,
        low_freq_factor: Option<f64>,
        original_max_position_embeddings: Option<usize>,
    }

    /// The image tower's `vision_config`; an absent key holds `MllamaVisionConfig`'s default.
    #[derive(Deserialize)]
    #[serde(default)]
    pub(crate) struct Vision {
        model_type: String,
        hidden_size: usize,
        intermediate_size: usize,
        attention_heads: usize,
        num_hidden_layers: usize,
        num_global_layers: usize,
        num_channels: usize,
        image_size: usize,
        patch_size: usize,
        max_num_tiles: usize,
        vision_output_dim: usize,
        norm_eps: f64,
        intermediate_layers_indices: Vec<usize>,
        supported_aspect_ratios: Vec<[usize; 2]>,
        hidden_act: String,
    }

    /// `MllamaTextConfig`'s defaults, the model type an Mllama config's text half names when it
    /// names none.
    impl Default for Text {
        fn default() -> Self {
            Self {
                model_type: "mllama_text_model".into(),
                hidden_size: 4096,
                intermediate_size: 14336,
                num_hidden_layers: 40,
                num_attention_heads: 32,
                num_key_value_heads: 8,
                vocab_size: 128256,
                cross_attention_layers: text::CROSS.to_vec(),
                rms_norm_eps: 1e-5,
                rope_theta: None,
                rope_scaling: None,
                rope_parameters: None,
                max_position_embeddings: 131072,
                hidden_act: "silu".into(),
                tie_word_embeddings: false,
            }
        }
    }

    /// `MllamaVisionConfig`'s defaults, the model type an Mllama config's image half names when it
    /// names none.
    impl Default for Vision {
        fn default() -> Self {
            Self {
                model_type: "mllama_vision_model".into(),
                hidden_size: 1280,
                intermediate_size: 5120,
                attention_heads: 16,
                num_hidden_layers: 32,
                num_global_layers: 8,
                num_channels: 3,
                image_size: 448,
                patch_size: 14,
                max_num_tiles: 4,
                vision_output_dim: 7680,
                norm_eps: 1e-5,
                intermediate_layers_indices: vision::CAPTURES.to_vec(),
                supported_aspect_ratios: ASPECT_RATIOS.to_vec(),
                hidden_act: "gelu".into(),
            }
        }
    }

    impl Text {
        /// Refuses a text config the size does not serve: a value it does not hold is invalid, a
        /// feature it does not have unsupported.
        fn check(&self) -> io::Result<()> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            if self.model_type != "mllama_text_model" {
                return Err(invalid(format!(
                    "model_type: {}, the text model is mllama_text_model",
                    self.model_type
                )));
            }
            let fixed = [
                ("hidden_size", self.hidden_size, Hidden::SIZE),
                (
                    "intermediate_size",
                    self.intermediate_size,
                    Intermediate::SIZE,
                ),
                ("num_hidden_layers", self.num_hidden_layers, TEXT_LAYERS),
                ("num_attention_heads", self.num_attention_heads, Heads::SIZE),
                (
                    "num_key_value_heads",
                    self.num_key_value_heads,
                    KvWidth::SIZE / Head::SIZE,
                ),
                ("vocab_size", self.vocab_size, Vocabulary::SIZE),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!("{key}: {declared}, the size holds {held}")));
            }
            if self.cross_attention_layers != text::CROSS {
                return Err(invalid(format!(
                    "cross_attention_layers: {:?}, the size holds {:?}",
                    self.cross_attention_layers,
                    text::CROSS
                )));
            }
            if self.rms_norm_eps as f32 != EPSILON {
                return Err(invalid(format!(
                    "rms_norm_eps: {}, the size holds {EPSILON}",
                    self.rms_norm_eps
                )));
            }
            if self.tie_word_embeddings {
                return Err(invalid(
                    "tie_word_embeddings: true, the text model's head is its own".into(),
                ));
            }
            if self.max_position_embeddings > POSITIONS {
                return Err(unsupported(
                    "max_position_embeddings: past the text model's 131072 positions",
                ));
            }
            if self.hidden_act != "silu" {
                return Err(unsupported(
                    "hidden_act: the text model's feed-forward is SiLU",
                ));
            }
            let (key, rope) = match (&self.rope_parameters, &self.rope_scaling) {
                (Some(rope), _) => ("rope_parameters", rope),
                (None, Some(rope)) => ("rope_scaling", rope),
                (None, None) => {
                    return Err(invalid(
                        "rope_scaling: absent, the size rotates with Llama 3's frequencies".into(),
                    ));
                }
            };
            if rope.rope_type != "llama3" {
                return Err(unsupported(&format!(
                    "{key}.rope_type: the text model rotates with Llama 3's frequencies"
                )));
            }
            let shown =
                |value: Option<f64>| value.map_or("absent".into(), |value| value.to_string());
            let factors = [
                ("factor", rope.factor, FACTOR),
                ("high_freq_factor", rope.high_freq_factor, HIGH_FACTOR),
                ("low_freq_factor", rope.low_freq_factor, LOW_FACTOR),
            ];
            if let Some((name, declared, held)) = factors
                .into_iter()
                .find(|(_, declared, held)| *declared != Some(*held))
            {
                return Err(invalid(format!(
                    "{key}.{name}: {}, the size holds {held}",
                    shown(declared)
                )));
            }
            match rope.original_max_position_embeddings {
                Some(ORIGINAL_POSITIONS) => {}
                original => {
                    return Err(invalid(format!(
                        "{key}.original_max_position_embeddings: {}, the size holds \
                         {ORIGINAL_POSITIONS}",
                        original.map_or("absent".into(), |original| original.to_string())
                    )));
                }
            }
            match rope.rope_theta.or(self.rope_theta) {
                Some(THETA) => Ok(()),
                theta => Err(invalid(format!(
                    "rope_theta: {}, the size holds {THETA}",
                    shown(theta)
                ))),
            }
        }
    }

    impl Vision {
        /// Refuses a vision config the size does not serve: a value it does not hold is invalid,
        /// an activation it does not have unsupported.
        fn check(&self) -> io::Result<()> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            if self.model_type != "mllama_vision_model" {
                return Err(invalid(format!(
                    "model_type: {}, the tower is mllama_vision_model",
                    self.model_type
                )));
            }
            let fixed = [
                ("hidden_size", self.hidden_size, VisionWidth::SIZE),
                (
                    "intermediate_size",
                    self.intermediate_size,
                    VisionIntermediate::SIZE,
                ),
                ("attention_heads", self.attention_heads, VisionHeads::SIZE),
                ("num_hidden_layers", self.num_hidden_layers, VISION_LAYERS),
                ("num_global_layers", self.num_global_layers, GLOBAL_LAYERS),
                ("num_channels", self.num_channels, Channels::SIZE),
                ("image_size", self.image_size, Height::SIZE),
                ("patch_size", self.patch_size, PatchHeight::SIZE),
                ("max_num_tiles", self.max_num_tiles, Tiles::SIZE),
                (
                    "vision_output_dim",
                    self.vision_output_dim,
                    VisionWidth::SIZE * (vision::CAPTURES.len() + 1),
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!("{key}: {declared}, the size holds {held}")));
            }
            if self.norm_eps as f32 != EPSILON {
                return Err(invalid(format!(
                    "norm_eps: {}, the size holds {EPSILON}",
                    self.norm_eps
                )));
            }
            if self.intermediate_layers_indices != vision::CAPTURES {
                return Err(invalid(format!(
                    "intermediate_layers_indices: {:?}, the size holds {:?}",
                    self.intermediate_layers_indices,
                    vision::CAPTURES
                )));
            }
            if self.supported_aspect_ratios != ASPECT_RATIOS {
                return Err(invalid(format!(
                    "supported_aspect_ratios: {:?}, the size holds {ASPECT_RATIOS:?}",
                    self.supported_aspect_ratios
                )));
            }
            match self.hidden_act.as_str() {
                "gelu" => Ok(()),
                _ => Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "hidden_act: the tower's feed-forward is GELU",
                )),
            }
        }
    }

    /// A config is of the size when its root, its text half and its image half each declare the
    /// size's values; a nested key is named by its dotted path.
    impl TryFrom<Config> for Size<"11B"> {
        type Error = io::Error;

        fn try_from(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let nested = |key: &str, error: io::Error| {
                io::Error::new(error.kind(), format!("{key}.{error}"))
            };
            if config.model_type != "mllama" {
                return Err(invalid(format!(
                    "model_type: {}, the size 11B is mllama",
                    config.model_type
                )));
            }
            let image = config.image_token_index.unwrap_or(IMAGE_TOKEN);
            if image != IMAGE_TOKEN {
                return Err(invalid(format!(
                    "image_token_index: {image}, the size 11B holds {IMAGE_TOKEN}"
                )));
            }
            config
                .text_config
                .check()
                .map_err(|error| nested("text_config", error))?;
            config
                .vision_config
                .check()
                .map_err(|error| nested("vision_config", error))?;
            Ok(Size)
        }
    }

    impl Family for Size<"11B"> {
        type Hf = Config;
        type Checked = Self;

        fn narrow(hf: Self::Hf) -> io::Result<Self> {
            Self::try_from(hf)
        }
    }
}

pub(crate) mod qwen3_vl {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::decoder::Geometry;
    use furiosa_opt_kernels::models::vision_language::qwen3_vl::Size;
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Qwen3-VL checkpoint's config declares that its size fixes, and the features its text
    /// model does not serve.
    #[derive(Deserialize)]
    pub(crate) struct Config {
        text_config: Text,
        #[serde(default)]
        tie_word_embeddings: bool,
    }

    /// The text model's part of a Qwen3-VL config.
    #[derive(Deserialize)]
    struct Text {
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        vocab_size: usize,
        rms_norm_eps: f64,
        #[serde(default)]
        rope_scaling: Option<RopeScaling>,
        #[serde(default)]
        attention_bias: bool,
    }

    /// The rotation's sections, interleaved across the head.
    #[derive(Deserialize)]
    struct RopeScaling {
        #[serde(default)]
        mrope_interleaved: bool,
        #[serde(default)]
        rope_type: Option<String>,
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;
        type Checked = Self;

        /// A config is of a size when its text model declares the size's values and at most its
        /// compiled vocabulary rows, and none of the features the text model does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            let text = config.text_config;
            let heads = <Self as Geometry>::KvHeads::SIZE;
            let fixed = [
                (
                    "hidden_size",
                    text.hidden_size,
                    <Self as Geometry>::Hidden::SIZE,
                ),
                (
                    "intermediate_size",
                    text.intermediate_size,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                ("num_hidden_layers", text.num_hidden_layers, Self::LAYERS),
                ("num_key_value_heads", text.num_key_value_heads, heads),
                (
                    "num_attention_heads",
                    text.num_attention_heads,
                    heads * <Self as Geometry>::Groups::SIZE,
                ),
                ("head_dim", text.head_dim, <Self as Geometry>::Head::SIZE),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "text_config.{key}: {declared}, the size {N} holds {held}"
                )));
            }
            let rows = <Self as Geometry>::Vocabulary::SIZE;
            if !(1..=rows).contains(&text.vocab_size) {
                return Err(invalid(format!(
                    "text_config.vocab_size: {}, the size compiles {rows} rows",
                    text.vocab_size
                )));
            }
            if (text.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
                return Err(invalid(format!(
                    "text_config.rms_norm_eps: {}, another than the size's",
                    text.rms_norm_eps
                )));
            }
            if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
                return Err(invalid(format!(
                    "tie_word_embeddings: {}, the size ties: {}",
                    config.tie_word_embeddings,
                    Self::TIED_EMBEDDINGS
                )));
            }
            let interleaved = |rotation: &RopeScaling| {
                rotation.mrope_interleaved
                    && rotation.rope_type.as_deref().is_none_or(|t| t == "default")
            };
            match (text.rope_scaling, text.attention_bias) {
                (Some(rotation), _) if !interleaved(&rotation) => Err(unsupported(
                    "text_config.rope_scaling: the text model rotates its interleaved sections alone",
                )),
                (_, true) => Err(unsupported(
                    "text_config.attention_bias: the text model projects without biases",
                )),
                _ => Ok(Size),
            }
        }
    }
}
