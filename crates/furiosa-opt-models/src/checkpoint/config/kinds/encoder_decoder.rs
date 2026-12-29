//! Hugging Face configuration schemas and [`Family`] implementations for encoder-decoder model
//! families.

pub(crate) mod t5 {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::encoder_decoder::t5::{Buckets, FORMS, Geometry, Head, Size};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    const DISTANCE: usize = 128;
    const EPSILON: usize = 1e-6_f32.to_bits() as usize;

    /// A T5 or mT5 checkpoint's config; an absent key holds its config class's default.
    #[derive(Deserialize)]
    pub(crate) struct Hf {
        model_type: String,
        vocab_size: Option<usize>,
        d_model: Option<usize>,
        d_kv: Option<usize>,
        d_ff: Option<usize>,
        num_layers: Option<usize>,
        num_decoder_layers: Option<usize>,
        num_heads: Option<usize>,
        relative_attention_num_buckets: Option<usize>,
        relative_attention_max_distance: Option<usize>,
        layer_norm_epsilon: Option<f64>,
        feed_forward_proj: Option<String>,
        tie_word_embeddings: Option<bool>,
        scale_decoder_outputs: Option<bool>,
    }

    /// A config class's defaults for the keys a checkpoint's config may omit; `num_decoder_layers`
    /// defaults to `num_layers`.
    pub(crate) struct Defaults {
        pub vocab_size: usize,
        pub d_model: usize,
        pub d_kv: usize,
        pub d_ff: usize,
        pub num_layers: usize,
        pub num_heads: usize,
        pub relative_attention_num_buckets: usize,
        pub relative_attention_max_distance: usize,
        pub layer_norm_epsilon: f64,
        pub feed_forward_proj: &'static str,
    }

    /// `T5Config`'s defaults: T5-small's geometry, with a ReLU feed-forward.
    pub(crate) const DEFAULTS: Defaults = Defaults {
        vocab_size: 32128,
        d_model: 512,
        d_kv: 64,
        d_ff: 2048,
        num_layers: 6,
        num_heads: 8,
        relative_attention_num_buckets: 32,
        relative_attention_max_distance: 128,
        layer_norm_epsilon: 1e-6,
        feed_forward_proj: "relu",
    };

    impl Hf {
        /// Refuses a config, absent keys read as `defaults`, whose values the size `G` does not
        /// hold (invalid) or whose feed-forward form [`FORMS`] lacks (unsupported).
        pub(crate) fn check<G: Geometry>(&self, defaults: &Defaults) -> io::Result<()> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            if self.model_type != G::MODEL_TYPE {
                return Err(invalid(format!(
                    "model_type: {}, the size {} is {}",
                    self.model_type,
                    G::SIZE,
                    G::MODEL_TYPE
                )));
            }
            let layers = self.num_layers.unwrap_or(defaults.num_layers);
            let fixed = [
                (
                    "vocab_size",
                    self.vocab_size.unwrap_or(defaults.vocab_size),
                    G::Vocabulary::SIZE,
                ),
                (
                    "d_model",
                    self.d_model.unwrap_or(defaults.d_model),
                    G::Hidden::SIZE,
                ),
                ("d_kv", self.d_kv.unwrap_or(defaults.d_kv), Head::SIZE),
                (
                    "d_ff",
                    self.d_ff.unwrap_or(defaults.d_ff),
                    G::Intermediate::SIZE,
                ),
                (
                    "num_heads",
                    self.num_heads.unwrap_or(defaults.num_heads),
                    G::Heads::SIZE,
                ),
                ("num_layers", layers, G::LAYERS),
                (
                    "num_decoder_layers",
                    self.num_decoder_layers.unwrap_or(layers),
                    G::DECODER_LAYERS,
                ),
                (
                    "relative_attention_num_buckets",
                    self.relative_attention_num_buckets
                        .unwrap_or(defaults.relative_attention_num_buckets),
                    Buckets::SIZE,
                ),
                (
                    "relative_attention_max_distance",
                    self.relative_attention_max_distance
                        .unwrap_or(defaults.relative_attention_max_distance),
                    DISTANCE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {} holds {held}",
                    G::SIZE
                )));
            }
            let epsilon = self
                .layer_norm_epsilon
                .unwrap_or(defaults.layer_norm_epsilon);
            if (epsilon as f32).to_bits() as usize != EPSILON {
                return Err(invalid(format!(
                    "layer_norm_epsilon: {epsilon}, the size {} holds 1e-6",
                    G::SIZE
                )));
            }
            let form = self
                .feed_forward_proj
                .as_deref()
                .unwrap_or(defaults.feed_forward_proj);
            match (form == G::FEED_FORWARD, FORMS.contains(&form)) {
                (true, _) => Ok(()),
                (false, true) => Err(invalid(format!(
                    "feed_forward_proj: {form}, the size {} holds {}",
                    G::SIZE,
                    G::FEED_FORWARD
                ))),
                (false, false) => Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "feed_forward_proj: {form}, T5 serves {}",
                        FORMS.join(" and ")
                    ),
                )),
            }
        }
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Hf;
        type Checked = Self;

        /// A config of the size's values and tying: a tied head scales the decoder's rows unless
        /// `scale_decoder_outputs`, or else `tie_word_embeddings`, is false.
        fn narrow(hf: Hf) -> io::Result<Self> {
            hf.check::<Self>(&DEFAULTS)?;
            let (key, tied) = match (hf.scale_decoder_outputs, hf.tie_word_embeddings) {
                (Some(scaled), _) => ("scale_decoder_outputs", scaled),
                (None, tied) => ("tie_word_embeddings", tied.unwrap_or(true)),
            };
            match tied == Self::TIED_EMBEDDINGS {
                true => Ok(Size),
                false => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "{key}: {tied}, the size {N} ties: {}",
                        Self::TIED_EMBEDDINGS
                    ),
                )),
            }
        }
    }
}

pub(crate) mod mt5 {
    use super::t5::{Defaults, Hf};
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::encoder_decoder::mt5::Size;
    use furiosa_opt_kernels::models::encoder_decoder::t5::{FORMS, Geometry};
    use std::io;

    /// `MT5Config`'s defaults: mT5-small's geometry, with a gated GELU feed-forward.
    pub(crate) const DEFAULTS: Defaults = Defaults {
        vocab_size: 250112,
        d_model: 512,
        d_kv: 64,
        d_ff: 1024,
        num_layers: 8,
        num_heads: 6,
        relative_attention_num_buckets: 32,
        relative_attention_max_distance: 128,
        layer_norm_epsilon: 1e-6,
        feed_forward_proj: FORMS[1],
    };

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Hf;
        type Checked = Self;

        /// A config is of a size when it declares the size's values.
        fn narrow(hf: Hf) -> io::Result<Self> {
            hf.check::<Self>(&DEFAULTS).map(|()| Size)
        }
    }
}

pub(crate) mod whisper {
    use crate::checkpoint::config::Family;
    use furiosa_opt_kernels::models::encoder_decoder::whisper::{Geometry, Size};
    use furiosa_opt_std::prelude::AxisName;
    use serde::Deserialize;
    use std::io;

    /// What a Whisper checkpoint's config declares that its size fixes, and the features Whisper
    /// does not serve; an absent key holds `WhisperConfig`'s default, whisper-tiny's.
    #[derive(Deserialize)]
    #[serde(default)]
    pub(crate) struct Config {
        model_type: String,
        d_model: usize,
        encoder_layers: usize,
        decoder_layers: usize,
        encoder_attention_heads: usize,
        decoder_attention_heads: usize,
        encoder_ffn_dim: usize,
        decoder_ffn_dim: usize,
        num_mel_bins: usize,
        max_source_positions: usize,
        max_target_positions: usize,
        vocab_size: usize,
        tie_word_embeddings: bool,
        activation_function: String,
        scale_embedding: bool,
    }

    /// `WhisperConfig`'s defaults; a config without its `model_type` names none.
    impl Default for Config {
        fn default() -> Self {
            Self {
                model_type: String::new(),
                d_model: 384,
                encoder_layers: 4,
                decoder_layers: 4,
                encoder_attention_heads: 6,
                decoder_attention_heads: 6,
                encoder_ffn_dim: 1536,
                decoder_ffn_dim: 1536,
                num_mel_bins: 80,
                max_source_positions: 1500,
                max_target_positions: 448,
                vocab_size: 51865,
                tie_word_embeddings: true,
                activation_function: "gelu".into(),
                scale_embedding: false,
            }
        }
    }

    impl<const N: &'static str> Family for Size<N>
    where
        Self: Geometry,
    {
        type Hf = Config;
        type Checked = Self;

        /// A config is of a size when it declares the size's values, a head tied to the token
        /// table and none of the features Whisper does not serve.
        fn narrow(config: Config) -> io::Result<Self> {
            let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
            let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
            if config.model_type != "whisper" {
                return Err(invalid(format!(
                    "model_type: {}, the size {N} is whisper",
                    config.model_type
                )));
            }
            let fixed = [
                ("d_model", config.d_model, <Self as Geometry>::Hidden::SIZE),
                ("encoder_layers", config.encoder_layers, Self::LAYERS),
                (
                    "decoder_layers",
                    config.decoder_layers,
                    Self::DECODER_LAYERS,
                ),
                (
                    "encoder_attention_heads",
                    config.encoder_attention_heads,
                    <Self as Geometry>::Heads::SIZE,
                ),
                (
                    "decoder_attention_heads",
                    config.decoder_attention_heads,
                    <Self as Geometry>::Heads::SIZE,
                ),
                (
                    "encoder_ffn_dim",
                    config.encoder_ffn_dim,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                (
                    "decoder_ffn_dim",
                    config.decoder_ffn_dim,
                    <Self as Geometry>::Intermediate::SIZE,
                ),
                (
                    "num_mel_bins",
                    config.num_mel_bins,
                    <Self as Geometry>::Mels::SIZE,
                ),
                (
                    "max_source_positions",
                    config.max_source_positions,
                    <Self as Geometry>::Frames::SIZE,
                ),
                (
                    "max_target_positions",
                    config.max_target_positions,
                    <Self as Geometry>::Positions::SIZE,
                ),
                (
                    "vocab_size",
                    config.vocab_size,
                    <Self as Geometry>::Vocabulary::SIZE,
                ),
            ];
            if let Some((key, declared, held)) = fixed
                .into_iter()
                .find(|(_, declared, held)| declared != held)
            {
                return Err(invalid(format!(
                    "{key}: {declared}, the size {N} holds {held}"
                )));
            }
            if !config.tie_word_embeddings {
                return Err(invalid(
                    "tie_word_embeddings: false, the size ties: true".into(),
                ));
            }
            match (config.activation_function.as_str(), config.scale_embedding) {
                ("gelu", false) => Ok(Size),
                ("gelu", true) => Err(unsupported(
                    "scale_embedding: Whisper embeds tokens unscaled",
                )),
                (_, _) => Err(unsupported(
                    "activation_function: Whisper's feed-forward is GELU",
                )),
            }
        }
    }
}
