//! Owned MiniMax H3 checkpoint schemas and host-side document resolution, checked against the
//! supported H3 execution geometry.

use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::{self as schema, Constant, Family, Literal, Size};
use furiosa_opt_kernels::models::decoder::catalog::Geometry;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio, denoiser, embeddings, text, transformer, video,
};
use furiosa_opt_kernels::models::vision_language::qwen3_vl;
use furiosa_opt_kernels::ops::{
    attention::flash,
    convolution::frames::Stereo,
    linear::{modulation, split},
};
use serde::Deserialize;
use serde_json::Value;
use std::path::{Component as PathComponent, Path, PathBuf};
use std::{io, num::NonZeroUsize};

const REFINER_DEPTH: usize = 2;
const FREQUENCIES: usize = 16;

type TextLanguage = qwen3_vl::Size<"32B">;
type TextKvHeads = <TextLanguage as Geometry>::KvHeads;
type TextHead = <TextLanguage as Geometry>::Head;

/// Noise schedule shifts read from the pipeline configuration, not a scheduler component.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shifts {
    video: f64,
    audio: f64,
}

impl Shifts {
    pub(crate) fn video(&self) -> f64 {
        self.video
    }
    pub(crate) fn audio(&self) -> f64 {
        self.audio
    }
}

/// Finite latent means and positive finite deviations, retained at their checkpoint precision.
/// These values do not imply an additional normalization operation or a parameter fold.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Statistics<const CHANNELS: usize> {
    mean: [f64; CHANNELS],
    std: [f64; CHANNELS],
}

impl<const CHANNELS: usize> Statistics<CHANNELS> {
    pub(crate) fn mean(&self) -> &[f64; CHANNELS] {
        &self.mean
    }
    pub(crate) fn std(&self) -> &[f64; CHANNELS] {
        &self.std
    }
}

#[derive(Deserialize)]
struct StatisticsHf {
    latents_mean: Vec<f64>,
    latents_std: Vec<f64>,
}

impl<const CHANNELS: usize> TryFrom<StatisticsHf> for Statistics<CHANNELS> {
    type Error = io::Error;

    fn try_from(raw: StatisticsHf) -> io::Result<Self> {
        let array = |key: &str, values: Vec<f64>| -> io::Result<[f64; CHANNELS]> {
            let count = values.len();
            values.try_into().map_err(|_| {
                invalid(format!(
                    "{key}: found {count} channels, expected {CHANNELS}",
                ))
            })
        };
        let mean = array("latents_mean", raw.latents_mean)?;
        let std = array("latents_std", raw.latents_std)?;
        for (channel, &value) in mean.iter().enumerate() {
            if !value.is_finite() {
                return Err(invalid(format!("latents_mean[{channel}]: must be finite")));
            }
        }
        for (channel, &value) in std.iter().enumerate() {
            positive(&format!("latents_std[{channel}]"), value)?;
        }
        Ok(Self { mean, std })
    }
}

/// Checked pipeline settings from the actual merged pipeline document.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Config {
    shifts: Shifts,
}

impl Config {
    pub(crate) fn shifts(&self) -> &Shifts {
        &self.shifts
    }
}

/// The pipeline index fields retained by the public checkpoint's merged configuration.
#[derive(Deserialize)]
pub(crate) struct PipelineHf {
    #[serde(rename = "_class_name")]
    class: Literal<"MiniMaxH3Pipeline">,
    #[serde(rename = "_minimax_h3")]
    h3: Section,
    scheduler: Option<Value>,
}

#[derive(Deserialize)]
struct Section {
    #[serde(default, rename = "schema_version")]
    _schema_version: Option<Constant<1>>,
    partition: Literal<"fl2va">,
    sigma_shift_scales: ShiftsHf,
}

#[derive(Deserialize)]
struct ShiftsHf {
    video: f64,
    audio: f64,
}

impl TryFrom<PipelineHf> for Config {
    type Error = io::Error;

    fn try_from(raw: PipelineHf) -> io::Result<Self> {
        let PipelineHf {
            class: Literal,
            h3,
            scheduler,
        } = raw;
        let Section {
            _schema_version: _,
            partition: Literal,
            sigma_shift_scales: shifts,
        } = h3;
        if scheduler.is_some_and(|value| !value.is_null()) {
            return Err(unsupported(
                "scheduler: H3 uses the pipeline's sigma_shift_scales",
            ));
        }
        positive("_minimax_h3.sigma_shift_scales.video", shifts.video)?;
        positive("_minimax_h3.sigma_shift_scales.audio", shifts.audio)?;
        Ok(Self {
            shifts: Shifts {
                video: shifts.video,
                audio: shifts.audio,
            },
        })
    }
}

impl Family for Config {
    type Hf = PipelineHf;

    fn narrow(hf: Self::Hf) -> io::Result<Self> {
        Self::try_from(hf)
    }
}

/// Checked joint-transformer geometry and rotary base.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Transformer {
    rope_theta: f32,
}

impl Transformer {
    pub(crate) fn rope_theta(&self) -> f32 {
        self.rope_theta
    }
}

/// The transformer's checkpoint configuration, checked against the compiled composition.
#[derive(Deserialize)]
pub(crate) struct TransformerHf {
    hidden_size: Size<embeddings::Width>,
    num_layers: Constant<{ denoiser::DEPTH }>,
    token_refiner_num_layers: Constant<REFINER_DEPTH>,
    num_attention_heads: Size<transformer::Heads<transformer::Attended>>,
    attention_head_dim: Size<flash::Head>,
    ffn_hidden_size: Size<transformer::Expanded>,
    latents_dim: Constant<{ video::tiling::LATENT_SHAPE[1] }>,
    audio_latents_dim: Size<embeddings::Latent>,
    patch_size: [usize; 3],
    text_dim: Size<embeddings::Condition>,
    timestep_input_dim: Size<split::Sinusoid>,
    time_embed_hidden_size: Size<embeddings::Width>,
    time_embed_dim: Size<embeddings::Time>,
    adaln_out_features: Size<modulation::Modulations<embeddings::Width>>,
    final_adaln_out_features: Size<modulation::ShiftScale<embeddings::Width>>,
    rope_inv_freq_len: Constant<FREQUENCIES>,
    norm_eps: f64,
    qk_norm_eps: f64,
    final_norm_eps: f64,
    #[serde(default = "default_theta")]
    rope_theta: f64,
    quantization_config: Option<Value>,
}

impl TryFrom<TransformerHf> for Transformer {
    type Error = io::Error;

    fn try_from(raw: TransformerHf) -> io::Result<Self> {
        let TransformerHf {
            hidden_size: Size { .. },
            num_layers: Constant,
            token_refiner_num_layers: Constant,
            num_attention_heads: Size { .. },
            attention_head_dim: Size { .. },
            ffn_hidden_size: Size { .. },
            latents_dim: Constant,
            audio_latents_dim: Size { .. },
            patch_size,
            text_dim: Size { .. },
            timestep_input_dim: Size { .. },
            time_embed_hidden_size: Size { .. },
            time_embed_dim: Size { .. },
            adaln_out_features: Size { .. },
            final_adaln_out_features: Size { .. },
            rope_inv_freq_len: Constant,
            norm_eps,
            qk_norm_eps,
            final_norm_eps,
            rope_theta,
            quantization_config,
        } = raw;
        schema::compiled("patch_size", patch_size, [1, 2, 2])?;
        schema::compiled("norm_eps", norm_eps, 1e-5)?;
        schema::compiled("qk_norm_eps", qk_norm_eps, 1e-5)?;
        schema::compiled("final_norm_eps", final_norm_eps, 1e-5)?;
        positive("rope_theta", rope_theta)?;
        let theta = rope_theta as f32;
        if !theta.is_finite() || theta <= 0. {
            return Err(invalid("rope_theta: must fit a positive finite FP32 value"));
        }
        unquantized(quantization_config)?;
        Ok(Self { rope_theta: theta })
    }
}

impl Family for Transformer {
    type Hf = TransformerHf;

    fn narrow(hf: Self::Hf) -> io::Result<Self> {
        Self::try_from(hf)
    }
}

/// Qwen3-VL language configuration for the first 50 layers, before final normalization.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextEncoder {
    layers: usize,
    positions: Option<NonZeroUsize>,
}

impl TextEncoder {
    pub(crate) const READ_LAYERS: usize = 50;
    pub(crate) const ROPE_THETA: f32 = 5e6;
    pub(crate) fn checkpoint_layers(&self) -> usize {
        self.layers
    }
    pub(crate) fn positions(&self) -> Option<NonZeroUsize> {
        self.positions
    }
}

/// The actual text component, with the language model nested or flattened as public config handles.
#[derive(Deserialize)]
pub(crate) struct TextHf {
    #[serde(flatten, deserialize_with = "schema::text")]
    language: LanguageHf,
    quantization_config: Option<Value>,
}

#[derive(Deserialize)]
struct LanguageHf {
    #[serde(rename = "hidden_size")]
    _hidden_size: Size<text::Hidden>,
    #[serde(rename = "num_attention_heads")]
    _num_attention_heads: Size<text::Queries>,
    #[serde(rename = "num_key_value_heads")]
    _num_key_value_heads: Size<TextKvHeads>,
    #[serde(rename = "head_dim")]
    _head_dim: Size<TextHead>,
    #[serde(rename = "intermediate_size")]
    _intermediate_size: Size<text::Intermediate>,
    num_hidden_layers: NonZeroUsize,
    rope_theta: f64,
    rms_norm_eps: f64,
    hidden_act: Option<String>,
    attention_bias: Option<bool>,
    #[serde(rename = "vocab_size")]
    _vocab_size: Option<Size<text::Vocabulary>>,
    max_position_embeddings: Option<NonZeroUsize>,
    rope_scaling: Option<RotationHf>,
    quantization_config: Option<Value>,
}

#[derive(Deserialize)]
struct RotationHf {
    mrope_interleaved: bool,
    rope_type: Literal<"default">,
}

impl TryFrom<TextHf> for TextEncoder {
    type Error = io::Error;

    fn try_from(raw: TextHf) -> io::Result<Self> {
        unquantized(raw.quantization_config)?;
        let LanguageHf {
            num_hidden_layers,
            rope_theta,
            rms_norm_eps,
            hidden_act,
            attention_bias,
            max_position_embeddings,
            rope_scaling,
            quantization_config,
            ..
        } = raw.language;
        let layers = num_hidden_layers.get();
        if layers < Self::READ_LAYERS {
            return Err(unsupported(format!(
                "num_hidden_layers: H3 reads the first {} layers, found {layers}",
                Self::READ_LAYERS,
            )));
        }
        schema::compiled("rope_theta", rope_theta, f64::from(Self::ROPE_THETA))?;
        schema::compiled("rms_norm_eps", rms_norm_eps, 1e-6)?;
        schema::compiled(
            "hidden_act",
            hidden_act.as_deref().unwrap_or("silu"),
            "silu",
        )?;
        schema::compiled("attention_bias", attention_bias.unwrap_or(false), false)?;
        if let Some(RotationHf {
            mrope_interleaved,
            rope_type: Literal,
        }) = rope_scaling
        {
            schema::compiled("rope_scaling.mrope_interleaved", mrope_interleaved, true)?;
        }
        unquantized(quantization_config)?;
        Ok(Self {
            layers,
            positions: max_position_embeddings,
        })
    }
}

impl Family for TextEncoder {
    type Hf = TextHf;

    fn narrow(hf: Self::Hf) -> io::Result<Self> {
        Self::try_from(hf)
    }
}

/// Video wrapper settings and latent statistics. Source architecture is checked independently.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Video {
    statistics: Statistics<24>,
}

impl Video {
    pub(crate) fn statistics(&self) -> &Statistics<24> {
        &self.statistics
    }
}

/// Configuration of the video wrapper, distinct from its source model's configuration.
#[derive(Deserialize)]
pub(crate) struct VideoHf {
    latent_channels: Constant<24>,
    vae_tile_size: Constant<{ video::tiling::TILE_SIZE }>,
    vae_tile_overlap_min: Constant<{ video::tiling::MIN_OVERLAP }>,
    vae_clip_length: Constant<{ video::tiling::CLIP_FRAMES }>,
    #[serde(flatten, deserialize_with = "schema::flattened")]
    statistics: StatisticsHf,
}

impl TryFrom<VideoHf> for Video {
    type Error = io::Error;
    fn try_from(raw: VideoHf) -> io::Result<Self> {
        let VideoHf {
            latent_channels: Constant,
            vae_tile_size: Constant,
            vae_tile_overlap_min: Constant,
            vae_clip_length: Constant,
            statistics,
        } = raw;
        Ok(Self {
            statistics: statistics.try_into()?,
        })
    }
}

impl Family for Video {
    type Hf = VideoHf;

    fn narrow(hf: Self::Hf) -> io::Result<Self> {
        Self::try_from(hf)
    }
}

/// Configuration beside the video decoder's weights.
#[derive(Deserialize)]
struct VideoSourceHf {
    use_vit_decoder: bool,
    embed_dim: Constant<{ video::tiling::LATENT_SHAPE[1] }>,
    vae_ratio: Constant<{ video::tiling::SPATIAL_RATIO }>,
    vae_ratio_t: Constant<{ video::tiling::TEMPORAL_RATIO }>,
    pixel_norm_type: Literal<"imagenet">,
    vit_decoder_kwargs: VitHf,
    quantization_config: Option<Value>,
}

#[derive(Deserialize)]
struct VitHf {
    dim_head: Size<video::HeadWidth>,
    heads: Size<video::Heads>,
    num_layers: Constant<{ video::DEPTH }>,
    rope_theta: f64,
    rope_dim_ratio: f64,
    norm_type: Literal<"rms_norm">,
    qk_norm_type: Literal<"rms_norm">,
    qk_norm_affine: bool,
    norm_affine: bool,
    ffn_use_gated: bool,
    ffn_activation_fn: Literal<"silu">,
}

/// Stereo 32 kHz audio wrapper settings and latent statistics.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Audio {
    statistics: Statistics<32>,
}

impl Audio {
    pub(crate) fn statistics(&self) -> &Statistics<32> {
        &self.statistics
    }
}

/// Configuration of the audio wrapper, separate from its decoder metadata.
#[derive(Deserialize)]
pub(crate) struct AudioHf {
    latent_channels: Size<embeddings::Latent>,
    sample_rate: Constant<32000>,
    output_channel: Size<Stereo>,
    #[serde(flatten, deserialize_with = "schema::flattened")]
    statistics: StatisticsHf,
}

impl TryFrom<AudioHf> for Audio {
    type Error = io::Error;
    fn try_from(raw: AudioHf) -> io::Result<Self> {
        let AudioHf {
            latent_channels: Size { .. },
            sample_rate: Constant,
            output_channel: Size { .. },
            statistics,
        } = raw;
        Ok(Self {
            statistics: statistics.try_into()?,
        })
    }
}

impl Family for Audio {
    type Hf = AudioHf;

    fn narrow(hf: Self::Hf) -> io::Result<Self> {
        Self::try_from(hf)
    }
}

/// The actual audio `metadata.json` document; it is not merged into wrapper configuration.
#[derive(Deserialize)]
struct AudioMetadataHf {
    metadata: MetadataHf,
}

#[derive(Deserialize)]
struct MetadataHf {
    kwargs: DecoderHf,
}

#[derive(Deserialize)]
struct DecoderHf {
    decoder_type: Literal<"bigvgan">,
    decoder_dim: Size<audio::C1024>,
    decoder_rates: Vec<usize>,
    vae_latent_channels: Size<embeddings::Latent>,
    latent_dim: Constant<2048>,
}

/// Check the source architecture when constructing the checked pipeline inputs.
fn check_video_source(document: &Value) -> io::Result<()> {
    let VideoSourceHf {
        use_vit_decoder,
        embed_dim: Constant,
        vae_ratio: Constant,
        vae_ratio_t: Constant,
        pixel_norm_type: Literal,
        vit_decoder_kwargs: vit,
        quantization_config,
    } = schema::parse(document)?;
    let VitHf {
        dim_head: Size { .. },
        heads: Size { .. },
        num_layers: Constant,
        rope_theta,
        rope_dim_ratio,
        norm_type: Literal,
        qk_norm_type: Literal,
        qk_norm_affine,
        norm_affine,
        ffn_use_gated,
        ffn_activation_fn: Literal,
    } = vit;
    schema::compiled("use_vit_decoder", use_vit_decoder, true)?;
    schema::compiled("vit_decoder_kwargs.rope_theta", rope_theta, 100.)?;
    schema::compiled("vit_decoder_kwargs.rope_dim_ratio", rope_dim_ratio, 0.75)?;
    schema::compiled("vit_decoder_kwargs.qk_norm_affine", qk_norm_affine, false)?;
    schema::compiled("vit_decoder_kwargs.norm_affine", norm_affine, true)?;
    schema::compiled("vit_decoder_kwargs.ffn_use_gated", ffn_use_gated, true)?;
    unquantized(quantization_config)
}

/// Check the separate decoder metadata when constructing the checked pipeline inputs.
fn check_audio_metadata(document: &Value) -> io::Result<()> {
    let AudioMetadataHf {
        metadata: MetadataHf { kwargs },
    } = schema::parse(document)?;
    let DecoderHf {
        decoder_type: Literal,
        decoder_dim: Size { .. },
        decoder_rates,
        vae_latent_channels: Size { .. },
        latent_dim: Constant,
    } = kwargs;
    schema::compiled(
        "metadata.kwargs.decoder_rates",
        decoder_rates,
        vec![5, 5, 2, 2, 2, 2, 2],
    )?;
    Ok(())
}

fn default_theta() -> f64 {
    10_000.
}

fn positive(key: &str, value: f64) -> io::Result<()> {
    if !value.is_finite() || value <= 0. {
        return Err(invalid(format!("{key}: must be positive and finite")));
    }
    Ok(())
}

fn unquantized(value: Option<Value>) -> io::Result<()> {
    if value.is_some_and(|value| !value.is_null()) {
        return Err(unsupported(
            "quantization_config: H3 reads unquantized parameters",
        ));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn unsupported(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.into())
}

/// A component's physical folder and weight prefix in the public checkpoint.
/// Both are relative to the checkpoint root, including a wrapper's optional `source_path`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Component {
    directory: PathBuf,
    weights: PathBuf,
    prefix: String,
    source: Option<String>,
}

impl Component {
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }
    #[cfg(test)]
    fn weights_directory(&self) -> &Path {
        &self.weights
    }
    pub(crate) fn tensor_prefix(&self) -> &str {
        &self.prefix
    }

    fn wrapper<'a>(&self, merged: &'a Value) -> &'a Value {
        // Construction checked that this single component folder has an object configuration.
        &merged[self
            .directory
            .to_str()
            .expect("constructed from a JSON string")]
    }

    fn config_name(&self) -> String {
        format!("config.json:{}", self.directory.display())
    }

    fn source_config<'a>(&self, merged: &'a Value) -> Result<&'a Value, Error> {
        let wrapper = self.wrapper(merged);
        match &self.source {
            None => Ok(wrapper),
            Some(name) => object_at(wrapper, name, &format!("{}.{}", self.config_name(), name)),
        }
    }
}

/// Required component paths resolved from original index declarations and merged wrapper configs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    transformer: Component,
    text_encoder: Component,
    video_vae: Component,
    audio_vae: Component,
}

impl Layout {
    pub(crate) fn transformer(&self) -> &Component {
        &self.transformer
    }
    pub(crate) fn text_encoder(&self) -> &Component {
        &self.text_encoder
    }
    pub(crate) fn video_vae(&self) -> &Component {
        &self.video_vae
    }
    pub(crate) fn audio_vae(&self) -> &Component {
        &self.audio_vae
    }

    fn resolve(merged: &Value, index: &Value) -> Result<Self, Error> {
        let DeclaredIndex { class: Literal } = parse::<DeclaredIndex>(index, "model_index.json")?;
        Ok(Self {
            transformer: component(merged, index, "transformer", "MiniMaxH3DiTModel")?,
            text_encoder: component(merged, index, "text_encoder", "MiniMaxH3Qwen3VLHFEncoder")?,
            video_vae: component(merged, index, "video_vae", "MiniMaxH3VideoVAE")?,
            audio_vae: component(merged, index, "audio_vae", "MiniMaxH3AudioVAE")?,
        })
    }
}

#[derive(Deserialize)]
struct DeclaredIndex {
    #[serde(rename = "_class_name")]
    class: Literal<"MiniMaxH3Pipeline">,
}

/// Checked inputs for one full four-chip pipeline, retaining no checkpoint tensors or JSON borrows.
/// Text is required; separate stages receiving precomputed text are not full pipeline inputs.
/// Construction checks the video source config and audio decoder metadata as well as the wrappers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Inputs {
    config: Config,
    transformer: Transformer,
    text_encoder: TextEncoder,
    video: Video,
    audio: Audio,
    layout: Layout,
}

impl Inputs {
    /// Read the original index and the metadata beside the audio weights, which a checkpoint's
    /// config keeps under `_model_index` and, at the weights' path, `_metadata`.
    pub(crate) fn read(source: View<'_>) -> Result<Self, Error> {
        let config = source.config();
        let missing = |name: &Path| Error::Missing(vec![name.to_string_lossy().into_owned()]);
        let index = config
            .get("_model_index")
            .ok_or_else(|| missing(Path::new("model_index.json")))?;
        let prepared = prepare(config, index)?;
        let weights = &prepared.layout.audio_vae.weights;
        let metadata = weights
            .iter()
            .try_fold(config, |value, folder| value.get(folder.to_str()?))
            .and_then(|folder| folder.get("_metadata"))
            .ok_or_else(|| missing(&weights.join("metadata.json")))?;
        prepared.finish(metadata)
    }

    /// Check explicit borrowed documents without reading files or inventing merged sidecar keys.
    /// `merged` is the public checkpoint's config, `index` the original model_index.json, and
    /// `audio_metadata` the document beside the resolved audio weights. Values are owned on return.
    pub(crate) fn from_documents(
        merged: &Value,
        index: &Value,
        audio_metadata: &Value,
    ) -> Result<Self, Error> {
        prepare(merged, index)?.finish(audio_metadata)
    }

    pub(crate) fn config(&self) -> &Config {
        &self.config
    }
    pub(crate) fn transformer(&self) -> &Transformer {
        &self.transformer
    }
    pub(crate) fn text_encoder(&self) -> &TextEncoder {
        &self.text_encoder
    }
    pub(crate) fn video(&self) -> &Video {
        &self.video
    }
    pub(crate) fn audio(&self) -> &Audio {
        &self.audio
    }
    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }
}

struct Prepared {
    config: Config,
    transformer: Transformer,
    text_encoder: TextEncoder,
    video: Video,
    audio: Audio,
    layout: Layout,
}

impl Prepared {
    fn finish(self, metadata: &Value) -> Result<Inputs, Error> {
        let document = self.layout.audio_vae.weights.join("metadata.json");
        check_audio_metadata(metadata)
            .map_err(|error| located(&document.to_string_lossy(), error))?;
        Ok(Inputs {
            config: self.config,
            transformer: self.transformer,
            text_encoder: self.text_encoder,
            video: self.video,
            audio: self.audio,
            layout: self.layout,
        })
    }
}

fn prepare(merged: &Value, index: &Value) -> Result<Prepared, Error> {
    let layout = Layout::resolve(merged, index)?;
    let config = family(merged, "config.json")?;
    let transformer = family(
        layout.transformer.wrapper(merged),
        &layout.transformer.config_name(),
    )?;
    let text_encoder = family(
        layout.text_encoder.wrapper(merged),
        &layout.text_encoder.config_name(),
    )?;
    let video = family(
        layout.video_vae.wrapper(merged),
        &layout.video_vae.config_name(),
    )?;
    let source_name = match &layout.video_vae.source {
        Some(source) => format!("{}.{}", layout.video_vae.config_name(), source),
        None => layout.video_vae.config_name(),
    };
    check_video_source(layout.video_vae.source_config(merged)?)
        .map_err(|error| located(&source_name, error))?;
    let audio = family(
        layout.audio_vae.wrapper(merged),
        &layout.audio_vae.config_name(),
    )?;
    Ok(Prepared {
        config,
        transformer,
        text_encoder,
        video,
        audio,
        layout,
    })
}

fn component(merged: &Value, index: &Value, name: &str, class: &str) -> Result<Component, Error> {
    let key = format!("model_index.json:{name}");
    let value = index
        .get(name)
        .filter(|v| !v.is_null())
        .ok_or_else(|| Error::Missing(vec![key.clone()]))?;
    let array = value
        .as_array()
        .ok_or_else(|| invalid_load(&key, "expected a component declaration array"))?;
    if array.iter().all(Value::is_null) {
        return Err(Error::Missing(vec![key]));
    }
    let folder = match array.as_slice() {
        [Value::String(_), Value::String(found)] if found == class => name,
        [Value::String(_), Value::String(found), Value::Object(spec)] if found == class => spec
            .get("subfolder")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_load(&key, "modular component requires a string subfolder"))?,
        [Value::String(_), Value::String(found), ..] if found != class => {
            return Err(invalid_load(
                &key,
                format!("expected {class}, found {found}"),
            ));
        }
        _ => {
            return Err(invalid_load(
                &key,
                "expected [library, class] or [library, class, {subfolder}]",
            ));
        }
    };
    single_entry(folder, &key)?;
    let config_name = format!("config.json:{folder}");
    let wrapper = object_at(merged, folder, &config_name)?;
    let source = wrapper
        .get("source_path")
        .map(|value| {
            let name = format!("{config_name}.source_path");
            let entry = value
                .as_str()
                .ok_or_else(|| invalid_load(&name, "expected one filename"))?;
            single_entry(entry, &name)?;
            Ok::<_, Error>(entry.to_owned())
        })
        .transpose()?;
    let directory = PathBuf::from(folder);
    let weights = source
        .as_ref()
        .map_or_else(|| directory.clone(), |source| directory.join(source));
    let prefix = source
        .as_ref()
        .map_or_else(|| folder.to_owned(), |source| format!("{folder}.{source}"));
    Ok(Component {
        directory,
        weights,
        prefix,
        source,
    })
}

fn single_entry(entry: &str, name: &str) -> Result<(), Error> {
    let mut components = Path::new(entry).components();
    if !matches!(components.next(), Some(PathComponent::Normal(_)))
        || components.next().is_some()
        || Path::new(entry)
            .file_name()
            .is_none_or(|file| file != entry)
    {
        return Err(invalid_load(
            name,
            "expected one normal filename, without parent, absolute or nested paths",
        ));
    }
    Ok(())
}

fn object_at<'a>(parent: &'a Value, key: &str, name: &str) -> Result<&'a Value, Error> {
    let value = parent
        .get(key)
        .ok_or_else(|| Error::Missing(vec![name.to_owned()]))?;
    if !value.is_object() {
        return Err(invalid_load(name, "expected a configuration object"));
    }
    Ok(value)
}

fn family<T: Family>(document: &Value, name: &str) -> Result<T, Error> {
    T::parse(document).map_err(|error| located(name, error))
}

fn parse<T: serde::de::DeserializeOwned>(document: &Value, name: &str) -> Result<T, Error> {
    schema::parse(document).map_err(|error| located(name, error))
}

fn located(name: &str, error: io::Error) -> Error {
    match error.kind() {
        io::ErrorKind::Unsupported => Error::Unsupported {
            name: name.into(),
            reason: error.to_string(),
        },
        _ => invalid_load(name, error.to_string()),
    }
}

fn invalid_load(name: &str, reason: impl Into<String>) -> Error {
    Error::InvalidData {
        name: name.into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use serde_json::json;

    /// Synthetic configuration values only: no weights, outputs or captured latent statistics.
    fn documents() -> (Value, Value, Value) {
        let index = json!({
            "_class_name": "MiniMaxH3Pipeline",
            "_minimax_h3": {"schema_version": 1, "partition": "fl2va",
                "sigma_shift_scales": {"video": 2.0, "audio": 1.0}},
            "scheduler": null,
            "transformer": ["diffusers", "MiniMaxH3DiTModel"],
            "text_encoder": ["transformers", "MiniMaxH3Qwen3VLHFEncoder"],
            "video_vae": ["diffusers", "MiniMaxH3VideoVAE"],
            "audio_vae": ["diffusers", "MiniMaxH3AudioVAE"],
        });
        let mut merged = index.clone();
        merged["transformer"] = json!({
            "hidden_size": 5376, "num_layers": 50, "token_refiner_num_layers": 2,
            "num_attention_heads": 56, "attention_head_dim": 128, "ffn_hidden_size": 14336,
            "latents_dim": 24, "audio_latents_dim": 32, "patch_size": [1, 2, 2], "text_dim": 5120,
            "timestep_input_dim": 256, "time_embed_hidden_size": 5376, "time_embed_dim": 2688,
            "adaln_out_features": 96768, "final_adaln_out_features": 10752, "rope_inv_freq_len": 16,
            "norm_eps": 1e-5, "qk_norm_eps": 1e-5, "final_norm_eps": 1e-5,
        });
        merged["text_encoder"] = json!({"text_config": {
            "hidden_size": 5120, "num_attention_heads": 64, "num_key_value_heads": 8,
            "head_dim": 128, "intermediate_size": 25600, "num_hidden_layers": 64,
            "rope_theta": 5e6, "rms_norm_eps": 1e-6, "vocab_size": 151936,
            "max_position_embeddings": 4096,
            "rope_scaling": {"mrope_interleaved": true, "rope_type": "default", "mrope_section": [24, 20, 20]},
        }});
        merged["video_vae"] = json!({
            "source_path": "source", "latent_channels": 24, "vae_tile_size": 256,
            "vae_tile_overlap_min": 64, "vae_clip_length": 17,
            "latents_mean": vec![0.; 24], "latents_std": vec![1.; 24],
            "source": {"use_vit_decoder": true, "embed_dim": 24, "vae_ratio": 16, "vae_ratio_t": 4,
                "pixel_norm_type": "imagenet", "vit_decoder_kwargs": {
                    "dim_head": 64, "heads": 32, "num_layers": 36, "rope_theta": 100., "rope_dim_ratio": 0.75,
                    "norm_type": "rms_norm", "qk_norm_type": "rms_norm", "qk_norm_affine": false,
                    "norm_affine": true, "ffn_use_gated": true, "ffn_activation_fn": "silu"}},
        });
        merged["audio_vae"] = json!({"latent_channels": 32, "sample_rate": 32000, "output_channel": 2,
            "latents_mean": vec![0.; 32], "latents_std": vec![1.; 32]});
        let metadata = json!({"metadata": {"kwargs": {"decoder_type": "bigvgan", "decoder_dim": 1024,
            "decoder_rates": [5, 5, 2, 2, 2, 2, 2], "vae_latent_channels": 32, "latent_dim": 2048}}});
        (merged, index, metadata)
    }

    fn refuses<T: Family>(document: &Value, kind: io::ErrorKind, field: &str) {
        assert_refusal(T::parse(document), kind, field);
    }

    fn assert_refusal<T>(result: io::Result<T>, kind: io::ErrorKind, field: &str) {
        let error = result.err().expect("configuration must be refused");
        assert_eq!(error.kind(), kind, "{error}");
        assert!(error.to_string().contains(field), "{error}");
    }

    fn error_name(error: Error) -> String {
        match error {
            Error::Missing(names) => {
                assert_eq!(names.len(), 1);
                names[0].clone()
            }
            Error::InvalidData { name, .. } | Error::Unsupported { name, .. } => name,
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn checks_pipeline_partition_scheduler_and_positive_finite_shifts() {
        let (merged, _, _) = documents();
        let checked = Config::parse(&merged).unwrap();
        assert_eq!(
            (checked.shifts().video(), checked.shifts().audio()),
            (2., 1.)
        );
        for (path, value, kind, field) in [
            (
                "/_class_name",
                json!("Other"),
                io::ErrorKind::Unsupported,
                "_class_name",
            ),
            (
                "/_minimax_h3/partition",
                json!("other"),
                io::ErrorKind::Unsupported,
                "partition",
            ),
            (
                "/_minimax_h3/schema_version",
                json!(2),
                io::ErrorKind::Unsupported,
                "schema_version",
            ),
            (
                "/scheduler",
                json!(["lib", "Scheduler"]),
                io::ErrorKind::Unsupported,
                "scheduler",
            ),
            (
                "/_minimax_h3/sigma_shift_scales/video",
                json!(0),
                io::ErrorKind::InvalidData,
                "video",
            ),
            (
                "/_minimax_h3/sigma_shift_scales/audio",
                json!(-1),
                io::ErrorKind::InvalidData,
                "audio",
            ),
            (
                "/_minimax_h3/sigma_shift_scales/video",
                serde_json::from_str("1e9999").unwrap(),
                io::ErrorKind::InvalidData,
                "video",
            ),
        ] {
            let mut document = merged.clone();
            *document.pointer_mut(path).unwrap() = value;
            refuses::<Config>(&document, kind, field);
        }
    }

    #[test]
    fn checks_every_transformer_extent_and_epsilon_before_loading() {
        let (merged, _, _) = documents();
        let source = &merged["transformer"];
        assert_eq!(Transformer::parse(source).unwrap().rope_theta(), 10_000.);
        for key in [
            "hidden_size",
            "num_layers",
            "token_refiner_num_layers",
            "num_attention_heads",
            "attention_head_dim",
            "ffn_hidden_size",
            "latents_dim",
            "audio_latents_dim",
            "text_dim",
            "timestep_input_dim",
            "time_embed_hidden_size",
            "time_embed_dim",
            "adaln_out_features",
            "final_adaln_out_features",
            "rope_inv_freq_len",
        ] {
            let mut document = source.clone();
            document[key] = json!(1);
            refuses::<Transformer>(&document, io::ErrorKind::Unsupported, key);
        }
        for key in ["norm_eps", "qk_norm_eps", "final_norm_eps"] {
            let mut document = source.clone();
            document[key] = json!(1e-6);
            refuses::<Transformer>(&document, io::ErrorKind::Unsupported, key);
        }
        let mut document = source.clone();
        document["patch_size"] = json!([2, 2, 2]);
        refuses::<Transformer>(&document, io::ErrorKind::Unsupported, "patch_size");
        document = source.clone();
        document["hidden_size"] = json!("5376");
        refuses::<Transformer>(&document, io::ErrorKind::InvalidData, "hidden_size");
        for value in [
            json!(0),
            json!(-1),
            json!(1e-300),
            serde_json::from_str("1e9999").unwrap(),
        ] {
            let mut document = source.clone();
            document["rope_theta"] = value;
            refuses::<Transformer>(&document, io::ErrorKind::InvalidData, "rope_theta");
        }
        let mut document = source.clone();
        document["rope_theta"] = json!(100.);
        assert_eq!(Transformer::parse(&document).unwrap().rope_theta(), 100.);
        document["quantization_config"] = json!({"quant_method": "other"});
        refuses::<Transformer>(&document, io::ErrorKind::Unsupported, "quantization_config");
    }

    #[test]
    fn checks_text_geometry_depth_and_interleaved_default_rotation() {
        let (merged, _, _) = documents();
        let source = &merged["text_encoder"]["text_config"];
        let checked = TextEncoder::parse(&merged["text_encoder"]).unwrap();
        assert_eq!(checked.checkpoint_layers(), 64);
        assert_eq!(checked.positions().unwrap().get(), 4096);
        for key in [
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "vocab_size",
        ] {
            let mut document = source.clone();
            document[key] = json!(1);
            refuses::<TextEncoder>(&document, io::ErrorKind::Unsupported, key);
        }
        for (path, value, kind, field) in [
            (
                "/num_hidden_layers",
                json!(49),
                io::ErrorKind::Unsupported,
                "num_hidden_layers: H3 reads the first 50 layers, found 49",
            ),
            (
                "/num_hidden_layers",
                json!(0),
                io::ErrorKind::InvalidData,
                "num_hidden_layers",
            ),
            (
                "/rope_theta",
                json!(100.),
                io::ErrorKind::Unsupported,
                "rope_theta",
            ),
            (
                "/rms_norm_eps",
                json!(1e-5),
                io::ErrorKind::Unsupported,
                "rms_norm_eps",
            ),
            (
                "/rope_scaling/mrope_interleaved",
                json!(false),
                io::ErrorKind::Unsupported,
                "mrope_interleaved",
            ),
            (
                "/rope_scaling/rope_type",
                json!("linear"),
                io::ErrorKind::Unsupported,
                "rope_type",
            ),
            (
                "/max_position_embeddings",
                json!(0),
                io::ErrorKind::InvalidData,
                "max_position_embeddings",
            ),
        ] {
            let mut document = source.clone();
            *document.pointer_mut(path).unwrap() = value;
            refuses::<TextEncoder>(&document, kind, field);
        }
        let mut document = source.clone();
        document["num_hidden_layers"] = json!(50);
        document.as_object_mut().unwrap().remove("rope_scaling");
        TextEncoder::parse(&document).unwrap();
        for (field, value) in [
            ("hidden_act", json!("gelu")),
            ("attention_bias", json!(true)),
        ] {
            let mut document = source.clone();
            document[field] = value;
            refuses::<TextEncoder>(&document, io::ErrorKind::Unsupported, field);
        }
        for mut document in [source.clone(), merged["text_encoder"].clone()] {
            document["quantization_config"] = json!({"quant_method": "other"});
            refuses::<TextEncoder>(&document, io::ErrorKind::Unsupported, "quantization_config");
        }
    }

    #[test]
    fn checks_video_wrapper_and_source_geometry_independently() {
        let (merged, _, _) = documents();
        let wrapper = &merged["video_vae"];
        Video::parse(wrapper).unwrap();
        for key in [
            "latent_channels",
            "vae_tile_size",
            "vae_tile_overlap_min",
            "vae_clip_length",
        ] {
            let mut document = wrapper.clone();
            document[key] = json!(1);
            refuses::<Video>(&document, io::ErrorKind::Unsupported, key);
        }
        let source = &wrapper["source"];
        check_video_source(source).unwrap();
        for (path, value) in [
            ("/use_vit_decoder", json!(false)),
            ("/embed_dim", json!(1)),
            ("/vae_ratio", json!(1)),
            ("/vae_ratio_t", json!(1)),
            ("/pixel_norm_type", json!("other")),
            ("/vit_decoder_kwargs/dim_head", json!(1)),
            ("/vit_decoder_kwargs/heads", json!(1)),
            ("/vit_decoder_kwargs/num_layers", json!(1)),
            ("/vit_decoder_kwargs/rope_theta", json!(1.)),
            ("/vit_decoder_kwargs/rope_dim_ratio", json!(1.)),
            ("/vit_decoder_kwargs/norm_type", json!("other")),
            ("/vit_decoder_kwargs/qk_norm_type", json!("other")),
            ("/vit_decoder_kwargs/qk_norm_affine", json!(true)),
            ("/vit_decoder_kwargs/norm_affine", json!(false)),
            ("/vit_decoder_kwargs/ffn_use_gated", json!(false)),
            ("/vit_decoder_kwargs/ffn_activation_fn", json!("other")),
        ] {
            let mut document = source.clone();
            *document.pointer_mut(path).unwrap() = value;
            assert_refusal(
                check_video_source(&document),
                io::ErrorKind::Unsupported,
                path.rsplit('/').next().unwrap(),
            );
        }
    }

    #[test]
    fn checks_audio_wrapper_and_separate_decoder_metadata() {
        let (merged, _, metadata) = documents();
        Audio::parse(&merged["audio_vae"]).unwrap();
        check_audio_metadata(&metadata).unwrap();
        for key in ["latent_channels", "sample_rate", "output_channel"] {
            let mut document = merged["audio_vae"].clone();
            document[key] = json!(1);
            refuses::<Audio>(&document, io::ErrorKind::Unsupported, key);
        }
        for (key, value) in [
            ("decoder_type", json!("other")),
            ("decoder_dim", json!(1)),
            ("vae_latent_channels", json!(1)),
            ("latent_dim", json!(1)),
            ("decoder_rates", json!([5, 5, 2])),
        ] {
            let mut document = metadata.clone();
            document["metadata"]["kwargs"][key] = value;
            assert_refusal(
                check_audio_metadata(&document),
                io::ErrorKind::Unsupported,
                key,
            );
        }
    }

    #[test]
    fn latent_statistics_have_fixed_extents_and_checked_numeric_values() {
        let (merged, _, _) = documents();
        let source = &merged["video_vae"];
        let checked = Video::parse(source).unwrap();
        assert_eq!(checked.statistics().mean(), &[0.; 24]);
        assert_eq!(checked.statistics().std(), &[1.; 24]);
        for (key, values) in [
            ("latents_mean", json!(vec![0.; 23])),
            ("latents_std", json!(vec![1.; 25])),
        ] {
            let mut document = source.clone();
            document[key] = values;
            refuses::<Video>(&document, io::ErrorKind::InvalidData, key);
        }
        for (key, value) in [
            ("latents_mean", serde_json::from_str("1e9999").unwrap()),
            ("latents_std", json!(0.)),
            ("latents_std", json!(-1.)),
            ("latents_std", serde_json::from_str("1e9999").unwrap()),
        ] {
            let mut document = source.clone();
            document[key][2] = value;
            refuses::<Video>(&document, io::ErrorKind::InvalidData, key);
        }
        let mut document = merged["audio_vae"].clone();
        document["latents_std"] = json!(vec![1.; 31]);
        refuses::<Audio>(&document, io::ErrorKind::InvalidData, "latents_std");
        document = source.clone();
        document["latents_mean"][0] = serde_json::from_str("0.1234567890123456789").unwrap();
        assert_eq!(
            Video::parse(&document).unwrap().statistics().mean()[0],
            0.12345678901234568
        );
    }

    #[test]
    fn owns_checked_values_and_preserves_physical_prefixes() {
        let (mut merged, index, metadata) = documents();
        let inputs = Inputs::from_documents(&merged, &index, &metadata).unwrap();
        let layout = inputs.layout();
        assert_eq!(layout.transformer().tensor_prefix(), "transformer");
        assert_eq!(layout.text_encoder().tensor_prefix(), "text_encoder");
        assert_eq!(layout.video_vae().directory(), Path::new("video_vae"));
        assert_eq!(
            layout.video_vae().weights_directory(),
            Path::new("video_vae/source")
        );
        assert_eq!(layout.video_vae().tensor_prefix(), "video_vae.source");
        assert_eq!(layout.audio_vae().tensor_prefix(), "audio_vae");
        merged["video_vae"]["latents_mean"][0] = json!(123.);
        drop((merged, index, metadata));
        assert_eq!(inputs.video().statistics().mean()[0], 0.);
        assert_eq!(inputs.audio().statistics().std(), &[1.; 32]);
        assert_eq!(inputs.text_encoder().checkpoint_layers(), 64);
        assert_eq!(inputs.config().shifts().video(), 2.);
    }

    #[test]
    fn requires_the_full_pipeline_text_declaration() {
        let (merged, index, metadata) = documents();
        for value in [None, Some(Value::Null), Some(json!([null, null]))] {
            let mut document = index.clone();
            match value {
                None => {
                    document.as_object_mut().unwrap().remove("text_encoder");
                }
                Some(value) => document["text_encoder"] = value,
            }
            let error = Inputs::from_documents(&merged, &document, &metadata).unwrap_err();
            assert!(matches!(error, Error::Missing(_)));
            assert_eq!(error_name(error), "model_index.json:text_encoder");
        }
        let mut document = merged;
        document.as_object_mut().unwrap().remove("text_encoder");
        assert_eq!(
            error_name(Inputs::from_documents(&document, &index, &metadata).unwrap_err()),
            "config.json:text_encoder"
        );
    }

    #[test]
    fn validates_classes_in_the_original_index_and_locates_errors() {
        let (merged, index, metadata) = documents();
        for component in ["transformer", "text_encoder", "video_vae", "audio_vae"] {
            let mut document = index.clone();
            document[component][1] = json!("OtherClass");
            let error = Inputs::from_documents(&merged, &document, &metadata).unwrap_err();
            assert!(matches!(error, Error::InvalidData { .. }));
            assert_eq!(error_name(error), format!("model_index.json:{component}"));
        }
        let mut document = merged.clone();
        document["transformer"]["num_layers"] = json!(1);
        let error = Inputs::from_documents(&document, &index, &metadata).unwrap_err();
        assert!(matches!(error, Error::Unsupported { .. }));
        assert_eq!(error_name(error), "config.json:transformer");
        let mut document = merged.clone();
        document["text_encoder"]["text_config"]["num_hidden_layers"] = json!(49);
        let error = Inputs::from_documents(&document, &index, &metadata).unwrap_err();
        assert!(matches!(&error, Error::Unsupported { reason, .. }
            if reason.contains("num_hidden_layers") && reason.contains("found 49")));
        assert_eq!(error_name(error), "config.json:text_encoder");
        let mut document = merged.clone();
        document["video_vae"]["source"]["vit_decoder_kwargs"]["heads"] = json!(1);
        let error = Inputs::from_documents(&document, &index, &metadata).unwrap_err();
        assert!(matches!(&error, Error::Unsupported { reason, .. } if reason.contains("heads")));
        assert_eq!(error_name(error), "config.json:video_vae.source");
        let mut document = metadata.clone();
        document["metadata"]["kwargs"]["decoder_dim"] = json!(1);
        let error = Inputs::from_documents(&merged, &index, &document).unwrap_err();
        assert!(matches!(&error, Error::Unsupported { reason, .. }
            if reason.contains("decoder_dim")));
        assert_eq!(error_name(error), "audio_vae/metadata.json");
        let mut document = merged;
        document["video_vae"]
            .as_object_mut()
            .unwrap()
            .remove("source");
        let error = Inputs::from_documents(&document, &index, &metadata).unwrap_err();
        assert!(matches!(error, Error::Missing(_)));
        assert_eq!(error_name(error), "config.json:video_vae.source");
    }

    #[test]
    fn resolves_modular_folders_and_sources_without_renaming_tensors() {
        let (mut merged, mut index, metadata) = documents();
        index["video_vae"] = json!(["diffusers", "MiniMaxH3VideoVAE", {"subfolder": "video"}]);
        let mut video = merged.as_object_mut().unwrap().remove("video_vae").unwrap();
        let source = video.as_object_mut().unwrap().remove("source").unwrap();
        video["source_path"] = json!("weights");
        video["weights"] = source;
        merged["video"] = video;
        merged["audio_vae"]["source_path"] = json!("weights");
        let inputs = Inputs::from_documents(&merged, &index, &metadata).unwrap();
        assert_eq!(
            inputs.layout().video_vae().weights_directory(),
            Path::new("video/weights")
        );
        assert_eq!(inputs.layout().video_vae().tensor_prefix(), "video.weights");
        assert_eq!(
            inputs.layout().audio_vae().tensor_prefix(),
            "audio_vae.weights"
        );
        // A synthetic key in merged config cannot replace the separately supplied metadata.
        merged["audio_vae"]["metadata"] = metadata;
        let error = Inputs::from_documents(&merged, &index, &json!({})).unwrap_err();
        assert_eq!(error_name(error), "audio_vae/weights/metadata.json");
    }

    #[test]
    fn refuses_expanded_paths_and_malformed_component_declarations() {
        let (merged, index, metadata) = documents();
        for path in [
            "",
            ".",
            "..",
            "../up",
            "a/b",
            "/absolute",
            "a/",
            "a/.",
            "./a",
        ] {
            for component in ["video_vae", "audio_vae"] {
                let mut document = merged.clone();
                document[component]["source_path"] = json!(path);
                let error = Inputs::from_documents(&document, &index, &metadata).unwrap_err();
                assert!(
                    matches!(error, Error::InvalidData { .. }),
                    "{path}: {error}"
                );
                assert_eq!(
                    error_name(error),
                    format!("config.json:{component}.source_path")
                );
            }
            let mut document = index.clone();
            document["video_vae"] = json!(["lib", "MiniMaxH3VideoVAE", {"subfolder": path}]);
            assert_eq!(
                error_name(Inputs::from_documents(&merged, &document, &metadata).unwrap_err()),
                "model_index.json:video_vae"
            );
        }
        for declaration in [
            json!({}),
            json!(["lib"]),
            json!([1, "MiniMaxH3VideoVAE"]),
            json!(["lib", "MiniMaxH3VideoVAE", {}]),
            json!(["lib", "MiniMaxH3VideoVAE", {"subfolder": "video_vae"}, "extra"]),
        ] {
            let mut document = index.clone();
            document["video_vae"] = declaration;
            assert_eq!(
                error_name(Inputs::from_documents(&merged, &document, &metadata).unwrap_err()),
                "model_index.json:video_vae"
            );
        }
        for value in [Value::Null, json!(1)] {
            let mut document = merged.clone();
            document["audio_vae"]["source_path"] = value;
            assert_eq!(
                error_name(Inputs::from_documents(&document, &index, &metadata).unwrap_err()),
                "config.json:audio_vae.source_path"
            );
        }
    }

    #[test]
    fn reads_original_index_and_metadata_beside_weights_through_checkpoint() {
        fn write(root: &Path, name: &str, value: &Value) {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
        }
        let root = tempfile::tempdir().unwrap();
        let (mut merged, index, metadata) = documents();
        merged["audio_vae"]["source_path"] = json!("weights");
        write(root.path(), "model_index.json", &index);
        for component in ["transformer", "text_encoder", "audio_vae"] {
            write(
                root.path(),
                &format!("{component}/config.json"),
                &merged[component],
            );
        }
        let mut video = merged["video_vae"].clone();
        let source = video.as_object_mut().unwrap().remove("source").unwrap();
        write(root.path(), "video_vae/config.json", &video);
        write(root.path(), "video_vae/source/config.json", &source);
        write(
            root.path(),
            "audio_vae/metadata.json",
            &json!({"deliberately": "wrong location"}),
        );
        write(root.path(), "audio_vae/weights/metadata.json", &metadata);
        let mut checkpoint = Checkpoint::from_dir(root.path()).unwrap();
        let expected = Inputs::from_documents(&checkpoint.config, &index, &metadata).unwrap();
        let inputs = Inputs::read(checkpoint.view()).unwrap();
        assert_eq!(inputs, expected);
        assert_eq!(inputs.audio().statistics().std(), &[1.; 32]);
        let mut lacking = checkpoint.clone();
        let weights = lacking.config["audio_vae"]["weights"].as_object_mut();
        assert!(weights.unwrap().remove("_metadata").is_some());
        let error = Inputs::read(lacking.view()).unwrap_err();
        assert!(matches!(error, Error::Missing(_)));
        assert_eq!(error_name(error), "audio_vae/weights/metadata.json");
        // An edit of the config's settings leaves the declarations of disk's index.
        checkpoint.config["_minimax_h3"]["sigma_shift_scales"]["audio"] = json!(3.);
        let inputs = Inputs::read(checkpoint.view()).unwrap();
        assert_eq!(inputs.config().shifts().audio(), 3.);
    }
}
