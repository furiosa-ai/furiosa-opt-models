//! What the documents of a MiniMax H3 pipeline must declare, and where its components lie.

use super::{Refusal, fixed, parse, positive};
use crate::Error;
use crate::checkpoint::View;
use crate::models::diffusion::minimax_h3::video::tiling;
use furiosa_opt_kernels::functional::attention::flash;
use furiosa_opt_kernels::functional::convolution::frames::Stereo;
use furiosa_opt_kernels::functional::linear::modulation;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio, denoiser, embeddings, split, text, transformer, video,
};
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;
use serde_json::Value;
use std::num::NonZeroUsize;
use std::path::{Component as PathComponent, Path};

/// The pipeline's own document, which declares its components.
const INDEX: &str = "model_index.json";

/// The shifts of the noise schedules, which the pipeline declares instead of a scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub(crate) struct Shifts {
    pub(crate) video: f64,
    pub(crate) audio: f64,
}

/// Finite latent means and positive finite deviations, at their checkpoint precision.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Statistics<const CHANNELS: usize> {
    pub(crate) mean: [f64; CHANNELS],
    pub(crate) std: [f64; CHANNELS],
}

impl<const CHANNELS: usize> Statistics<CHANNELS> {
    fn read(document: &Value) -> Result<Self, Refusal> {
        #[derive(Deserialize)]
        struct Declared {
            latents_mean: Vec<f64>,
            latents_std: Vec<f64>,
        }
        let read: Declared = parse(document)?;
        for (channel, value) in read.latents_mean.iter().enumerate() {
            if !value.is_finite() {
                return Err(Refusal::Invalid(format!(
                    "latents_mean[{channel}]: found {value}, expected a finite value"
                )));
            }
        }
        for (channel, &value) in read.latents_std.iter().enumerate() {
            positive(&format!("latents_std[{channel}]"), value)?;
        }
        let array = |field: &str, values: Vec<f64>| {
            values.try_into().map_err(|values: Vec<f64>| {
                Refusal::Invalid(format!(
                    "{field}: found {} channels, expected {CHANNELS}",
                    values.len()
                ))
            })
        };
        Ok(Self {
            mean: array("latents_mean", read.latents_mean)?,
            std: array("latents_std", read.latents_std)?,
        })
    }
}

/// Reads the shifts of the pipeline index.
fn shifts(index: &Value) -> Result<Shifts, Refusal> {
    #[derive(Deserialize)]
    struct Pipeline {
        #[serde(rename = "_minimax_h3")]
        h3: Section,
        scheduler: Option<Value>,
    }
    #[derive(Deserialize)]
    struct Section {
        schema_version: Option<usize>,
        partition: String,
        sigma_shift_scales: Shifts,
    }
    let Pipeline { h3, scheduler } = parse(index)?;
    fixed(
        "_minimax_h3.schema_version",
        h3.schema_version.unwrap_or(1),
        1,
    )?;
    fixed("_minimax_h3.partition", h3.partition.as_str(), "fl2va")?;
    fixed("scheduler", scheduler, None)?;
    let shifts = h3.sigma_shift_scales;
    positive("_minimax_h3.sigma_shift_scales.video", shifts.video)?;
    positive("_minimax_h3.sigma_shift_scales.audio", shifts.audio)?;
    Ok(shifts)
}

/// Checks the joint transformer's config and reads its rotary base.
fn transformer(config: &Value) -> Result<f32, Refusal> {
    #[derive(Deserialize)]
    struct Transformer {
        hidden_size: usize,
        num_layers: usize,
        token_refiner_num_layers: usize,
        num_attention_heads: usize,
        attention_head_dim: usize,
        ffn_hidden_size: usize,
        latents_dim: usize,
        audio_latents_dim: usize,
        patch_size: [usize; 3],
        text_dim: usize,
        timestep_input_dim: usize,
        time_embed_hidden_size: usize,
        time_embed_dim: usize,
        adaln_out_features: usize,
        final_adaln_out_features: usize,
        rope_inv_freq_len: usize,
        norm_eps: f64,
        qk_norm_eps: f64,
        final_norm_eps: f64,
        rope_theta: Option<f64>,
        quantization_config: Option<Value>,
    }
    let read: Transformer = parse(config)?;
    for (field, found, compiled) in [
        ("hidden_size", read.hidden_size, embeddings::Width::SIZE),
        ("num_layers", read.num_layers, denoiser::DEPTH),
        ("token_refiner_num_layers", read.token_refiner_num_layers, 2),
        (
            "num_attention_heads",
            read.num_attention_heads,
            <transformer::Heads<transformer::Attended>>::SIZE,
        ),
        (
            "attention_head_dim",
            read.attention_head_dim,
            flash::Head::SIZE,
        ),
        (
            "ffn_hidden_size",
            read.ffn_hidden_size,
            transformer::Expanded::SIZE,
        ),
        ("latents_dim", read.latents_dim, tiling::LATENT_SHAPE[1]),
        (
            "audio_latents_dim",
            read.audio_latents_dim,
            embeddings::Latent::SIZE,
        ),
        ("text_dim", read.text_dim, embeddings::Condition::SIZE),
        (
            "timestep_input_dim",
            read.timestep_input_dim,
            split::Sinusoid::SIZE,
        ),
        (
            "time_embed_hidden_size",
            read.time_embed_hidden_size,
            embeddings::Width::SIZE,
        ),
        (
            "time_embed_dim",
            read.time_embed_dim,
            embeddings::Time::SIZE,
        ),
        (
            "adaln_out_features",
            read.adaln_out_features,
            <modulation::Modulations<embeddings::Width>>::SIZE,
        ),
        (
            "final_adaln_out_features",
            read.final_adaln_out_features,
            <modulation::ShiftScale<embeddings::Width>>::SIZE,
        ),
        ("rope_inv_freq_len", read.rope_inv_freq_len, 16),
    ] {
        fixed(field, found, compiled)?;
    }
    fixed("patch_size", read.patch_size, [1, 2, 2])?;
    fixed("norm_eps", read.norm_eps, 1e-5)?;
    fixed("qk_norm_eps", read.qk_norm_eps, 1e-5)?;
    fixed("final_norm_eps", read.final_norm_eps, 1e-5)?;
    fixed("quantization_config", read.quantization_config, None)?;
    let theta = read.rope_theta.unwrap_or(10_000.0) as f32;
    positive("rope_theta", theta.into()).map(|_| theta)
}

/// The Qwen3-VL language model whose first 50 layers, before the final norm, encode the text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TextEncoder {
    /// The layers the checkpoint stores.
    pub(crate) layers: usize,
    /// The longest text the checkpoint declares.
    pub(crate) positions: Option<NonZeroUsize>,
}

impl TextEncoder {
    pub(crate) const READ_LAYERS: usize = 50;
    pub(crate) const ROPE_THETA: f32 = 5e6;

    /// Checks the config, whose language model lies in `text_config` or at the root.
    fn read(config: &Value) -> Result<Self, Refusal> {
        #[derive(Deserialize)]
        struct Language {
            hidden_size: usize,
            num_attention_heads: usize,
            num_key_value_heads: usize,
            head_dim: usize,
            intermediate_size: usize,
            num_hidden_layers: NonZeroUsize,
            rope_theta: f64,
            rms_norm_eps: f64,
            hidden_act: Option<String>,
            attention_bias: Option<bool>,
            vocab_size: Option<usize>,
            max_position_embeddings: Option<NonZeroUsize>,
            rope_scaling: Option<Rotation>,
            quantization_config: Option<Value>,
        }
        #[derive(Deserialize)]
        struct Rotation {
            mrope_interleaved: bool,
            rope_type: String,
        }
        let outer = config["quantization_config"].clone();
        fixed("quantization_config", outer, Value::Null)?;
        let nested = Some(&config["text_config"]).filter(|nested| !nested.is_null());
        let read: Language = parse(nested.unwrap_or(config))?;
        for (field, found, compiled) in [
            ("hidden_size", read.hidden_size, text::Hidden::SIZE),
            (
                "num_attention_heads",
                read.num_attention_heads,
                text::Queries::SIZE,
            ),
            (
                "num_key_value_heads",
                read.num_key_value_heads,
                text::KvHeads::SIZE,
            ),
            ("head_dim", read.head_dim, text::Head::SIZE),
            (
                "intermediate_size",
                read.intermediate_size,
                text::Intermediate::SIZE,
            ),
        ] {
            fixed(field, found, compiled)?;
        }
        let rows = text::Vocabulary::SIZE;
        fixed("vocab_size", read.vocab_size.unwrap_or(rows), rows)?;
        let layers = read.num_hidden_layers.get();
        if layers < Self::READ_LAYERS {
            return Err(Refusal::Unsupported(format!(
                "num_hidden_layers: found {layers}, H3 reads the first {}",
                Self::READ_LAYERS
            )));
        }
        fixed("rope_theta", read.rope_theta, Self::ROPE_THETA.into())?;
        fixed("rms_norm_eps", read.rms_norm_eps, 1e-6)?;
        fixed(
            "hidden_act",
            read.hidden_act.as_deref().unwrap_or("silu"),
            "silu",
        )?;
        fixed(
            "attention_bias",
            read.attention_bias.unwrap_or(false),
            false,
        )?;
        if let Some(rotation) = read.rope_scaling {
            fixed(
                "rope_scaling.mrope_interleaved",
                rotation.mrope_interleaved,
                true,
            )?;
            fixed(
                "rope_scaling.rope_type",
                rotation.rope_type.as_str(),
                "default",
            )?;
        }
        fixed("quantization_config", read.quantization_config, None)?;
        Ok(Self {
            layers,
            positions: read.max_position_embeddings,
        })
    }
}

/// Checks the video wrapper's config and reads its latent statistics.
fn video(config: &Value) -> Result<Statistics<24>, Refusal> {
    #[derive(Deserialize)]
    struct Wrapper {
        latent_channels: usize,
        vae_tile_size: usize,
        vae_tile_overlap_min: usize,
        vae_clip_length: usize,
    }
    let read: Wrapper = parse(config)?;
    fixed("latent_channels", read.latent_channels, 24)?;
    fixed("vae_tile_size", read.vae_tile_size, tiling::TILE_SIZE)?;
    fixed(
        "vae_tile_overlap_min",
        read.vae_tile_overlap_min,
        tiling::MIN_OVERLAP,
    )?;
    fixed("vae_clip_length", read.vae_clip_length, tiling::CLIP_FRAMES)?;
    Statistics::read(config)
}

/// Checks the config beside the video decoder's weights.
fn video_source(config: &Value) -> Result<(), Refusal> {
    #[derive(Deserialize)]
    struct Source {
        use_vit_decoder: bool,
        embed_dim: usize,
        vae_ratio: usize,
        vae_ratio_t: usize,
        pixel_norm_type: String,
        vit_decoder_kwargs: Decoder,
        quantization_config: Option<Value>,
    }
    #[derive(Deserialize)]
    struct Decoder {
        dim_head: usize,
        heads: usize,
        num_layers: usize,
        rope_theta: f64,
        rope_dim_ratio: f64,
        norm_type: String,
        qk_norm_type: String,
        qk_norm_affine: bool,
        norm_affine: bool,
        ffn_use_gated: bool,
        ffn_activation_fn: String,
    }
    let read: Source = parse(config)?;
    fixed("use_vit_decoder", read.use_vit_decoder, true)?;
    fixed("embed_dim", read.embed_dim, tiling::LATENT_SHAPE[1])?;
    fixed("vae_ratio", read.vae_ratio, tiling::SPATIAL_RATIO)?;
    fixed("vae_ratio_t", read.vae_ratio_t, tiling::TEMPORAL_RATIO)?;
    fixed("pixel_norm_type", read.pixel_norm_type.as_str(), "imagenet")?;
    fixed("quantization_config", read.quantization_config, None)?;
    let decoder = read.vit_decoder_kwargs;
    let checked = || {
        fixed("dim_head", decoder.dim_head, video::HeadWidth::SIZE)?;
        fixed("heads", decoder.heads, video::Heads::SIZE)?;
        fixed("num_layers", decoder.num_layers, video::DEPTH)?;
        fixed("rope_theta", decoder.rope_theta, 100.0)?;
        fixed("rope_dim_ratio", decoder.rope_dim_ratio, 0.75)?;
        fixed("norm_type", decoder.norm_type.as_str(), "rms_norm")?;
        fixed("qk_norm_type", decoder.qk_norm_type.as_str(), "rms_norm")?;
        fixed("qk_norm_affine", decoder.qk_norm_affine, false)?;
        fixed("norm_affine", decoder.norm_affine, true)?;
        fixed("ffn_use_gated", decoder.ffn_use_gated, true)?;
        fixed(
            "ffn_activation_fn",
            decoder.ffn_activation_fn.as_str(),
            "silu",
        )
    };
    checked().map_err(|refusal: Refusal| refusal.under("vit_decoder_kwargs"))
}

/// Checks the stereo 32 kHz audio wrapper's config and reads its latent statistics.
fn audio(config: &Value) -> Result<Statistics<32>, Refusal> {
    #[derive(Deserialize)]
    struct Wrapper {
        latent_channels: usize,
        sample_rate: usize,
        output_channel: usize,
    }
    let read: Wrapper = parse(config)?;
    fixed(
        "latent_channels",
        read.latent_channels,
        embeddings::Latent::SIZE,
    )?;
    fixed("sample_rate", read.sample_rate, 32_000)?;
    fixed("output_channel", read.output_channel, Stereo::SIZE)?;
    Statistics::read(config)
}

/// Checks the metadata beside the audio decoder's weights.
fn audio_source(document: &Value) -> Result<(), Refusal> {
    #[derive(Deserialize)]
    struct Document {
        metadata: Metadata,
    }
    #[derive(Deserialize)]
    struct Metadata {
        kwargs: Decoder,
    }
    #[derive(Deserialize)]
    struct Decoder {
        decoder_type: String,
        decoder_dim: usize,
        decoder_rates: Vec<usize>,
        vae_latent_channels: usize,
        latent_dim: usize,
    }
    let decoder = parse::<Document>(document)?.metadata.kwargs;
    let rates = decoder.decoder_rates.as_slice();
    let checked = || {
        fixed("decoder_type", decoder.decoder_type.as_str(), "bigvgan")?;
        fixed("decoder_dim", decoder.decoder_dim, audio::C1024::SIZE)?;
        fixed("decoder_rates", rates, &[5, 5, 2, 2, 2, 2, 2][..])?;
        fixed(
            "vae_latent_channels",
            decoder.vae_latent_channels,
            embeddings::Latent::SIZE,
        )?;
        fixed("latent_dim", decoder.latent_dim, 2048)
    };
    checked().map_err(|refusal: Refusal| refusal.under("metadata.kwargs"))
}

/// A component's folder and weight prefix in the checkpoint, both from the checkpoint root and with
/// the wrapper's `source_path`, if any, under the folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Component {
    /// The folder of the wrapper's documents.
    folder: String,
    /// The folder of the weights and the documents beside them.
    weights: String,
    /// The prefix of the weights' tensor names.
    pub(crate) prefix: String,
}

impl Component {
    /// The document that configures the wrapper.
    pub(crate) fn config_name(&self) -> String {
        format!("{}/config.json", self.folder)
    }
}

/// The components, resolved from the index declarations and the wrapper configs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) transformer: Component,
    pub(crate) text_encoder: Component,
    pub(crate) video_vae: Component,
    pub(crate) audio_vae: Component,
}

/// What a whole pipeline's documents declare that its load and its calls read.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Inputs {
    pub(crate) shifts: Shifts,
    /// The transformer's rotary base.
    pub(crate) rope_theta: f32,
    pub(crate) text_encoder: TextEncoder,
    pub(crate) video: Statistics<24>,
    pub(crate) audio: Statistics<32>,
    pub(crate) layout: Layout,
}

impl Inputs {
    /// Checks the pipeline index, each component's `config.json`, and the documents beside the
    /// video and audio weights.
    pub(crate) fn read(source: View<'_>) -> Result<Self, Error> {
        let layout = Layout {
            transformer: component(source, "transformer", "MiniMaxH3DiTModel")?,
            text_encoder: component(source, "text_encoder", "MiniMaxH3Qwen3VLHFEncoder")?,
            video_vae: component(source, "video_vae", "MiniMaxH3VideoVAE")?,
            audio_vae: component(source, "audio_vae", "MiniMaxH3AudioVAE")?,
        };
        let inputs = Self {
            shifts: checked(source, INDEX, shifts)?,
            rope_theta: checked(source, &layout.transformer.config_name(), transformer)?,
            text_encoder: checked(
                source,
                &layout.text_encoder.config_name(),
                TextEncoder::read,
            )?,
            video: checked(source, &layout.video_vae.config_name(), video)?,
            audio: checked(source, &layout.audio_vae.config_name(), audio)?,
            layout,
        };
        let weights = |component: &Component, name: &str| format!("{}/{name}", component.weights);
        let layout = &inputs.layout;
        checked(
            source,
            &weights(&layout.video_vae, "config.json"),
            video_source,
        )?;
        checked(
            source,
            &weights(&layout.audio_vae, "metadata.json"),
            audio_source,
        )?;
        Ok(inputs)
    }
}

/// What `read` takes from the document `name`.
fn checked<T>(
    source: View<'_>,
    name: &str,
    read: fn(&Value) -> Result<T, Refusal>,
) -> Result<T, Error> {
    read(object(source, name)?).map_err(|refusal| refusal.at(name))
}

fn component(source: View<'_>, name: &str, class: &str) -> Result<Component, Error> {
    let key = format!("{INDEX}:{name}");
    let value = object(source, INDEX)?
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
    let config_name = format!("{folder}/config.json");
    let subfolder = object(source, &config_name)?
        .get("source_path")
        .map(|value| {
            let name = format!("{config_name}:source_path");
            let entry = value
                .as_str()
                .ok_or_else(|| invalid_load(&name, "expected one filename"))?;
            single_entry(entry, &name)?;
            Ok::<_, Error>(entry)
        })
        .transpose()?;
    let nested = |separator: &str| {
        subfolder.map_or_else(
            || folder.to_owned(),
            |subfolder| format!("{folder}{separator}{subfolder}"),
        )
    };
    Ok(Component {
        folder: folder.to_owned(),
        weights: nested("/"),
        prefix: nested("."),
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

/// The document `name` of `source`, refused unless it is an object.
fn object<'a>(source: View<'a>, name: &str) -> Result<&'a Value, Error> {
    let document = source
        .document(name)
        .ok_or_else(|| Error::Missing(vec![name.to_owned()]))?;
    if !document.is_object() {
        return Err(invalid_load(name, "expected a configuration object"));
    }
    Ok(document)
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
    use std::fmt::Debug;

    /// Synthetic configuration values only: no weights, outputs or captured latent statistics.
    fn documents() -> Checkpoint {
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
        let transformer = json!({
            "hidden_size": 5376, "num_layers": 50, "token_refiner_num_layers": 2,
            "num_attention_heads": 56, "attention_head_dim": 128, "ffn_hidden_size": 14336,
            "latents_dim": 24, "audio_latents_dim": 32, "patch_size": [1, 2, 2], "text_dim": 5120,
            "timestep_input_dim": 256, "time_embed_hidden_size": 5376, "time_embed_dim": 2688,
            "adaln_out_features": 96768, "final_adaln_out_features": 10752, "rope_inv_freq_len": 16,
            "norm_eps": 1e-5, "qk_norm_eps": 1e-5, "final_norm_eps": 1e-5,
        });
        let text_encoder = json!({"text_config": {
            "hidden_size": 5120, "num_attention_heads": 64, "num_key_value_heads": 8,
            "head_dim": 128, "intermediate_size": 25600, "num_hidden_layers": 64,
            "rope_theta": 5e6, "rms_norm_eps": 1e-6, "vocab_size": 151936,
            "max_position_embeddings": 4096,
            "rope_scaling": {"mrope_interleaved": true, "rope_type": "default", "mrope_section": [24, 20, 20]},
        }});
        let video_vae = json!({
            "source_path": "source", "latent_channels": 24, "vae_tile_size": 256,
            "vae_tile_overlap_min": 64, "vae_clip_length": 17,
            "latents_mean": vec![0.; 24], "latents_std": vec![1.; 24],
        });
        let video_source = json!({
            "use_vit_decoder": true, "embed_dim": 24, "vae_ratio": 16, "vae_ratio_t": 4,
            "pixel_norm_type": "imagenet", "vit_decoder_kwargs": {
                "dim_head": 64, "heads": 32, "num_layers": 36, "rope_theta": 100., "rope_dim_ratio": 0.75,
                "norm_type": "rms_norm", "qk_norm_type": "rms_norm", "qk_norm_affine": false,
                "norm_affine": true, "ffn_use_gated": true, "ffn_activation_fn": "silu"},
        });
        let audio_vae = json!({"latent_channels": 32, "sample_rate": 32000, "output_channel": 2,
            "latents_mean": vec![0.; 32], "latents_std": vec![1.; 32]});
        let metadata = json!({"metadata": {"kwargs": {"decoder_type": "bigvgan", "decoder_dim": 1024,
            "decoder_rates": [5, 5, 2, 2, 2, 2, 2], "vae_latent_channels": 32, "latent_dim": 2048}}});
        let configs = [
            ("model_index.json", index),
            ("transformer/config.json", transformer),
            ("text_encoder/config.json", text_encoder),
            ("video_vae/config.json", video_vae),
            ("video_vae/source/config.json", video_source),
            ("audio_vae/config.json", audio_vae),
            ("audio_vae/metadata.json", metadata),
        ];
        Checkpoint {
            configs: configs
                .map(|(name, document)| (name.to_owned(), document))
                .into(),
            ..Default::default()
        }
    }

    /// The inputs of `documents` after `edit` changed its document `name`.
    fn edited(name: &str, edit: impl FnOnce(&mut Value)) -> Result<Inputs, Error> {
        let mut checkpoint = documents();
        edit(checkpoint.configs.get_mut(name).unwrap());
        Inputs::read(checkpoint.view())
    }

    /// Moves the document `from` of `checkpoint` to `to`.
    fn rename(checkpoint: &mut Checkpoint, from: &str, to: &str) {
        let document = checkpoint.configs.remove(from).unwrap();
        checkpoint.configs.insert(to.into(), document);
    }

    /// Asserts that a well-formed value is refused by `field`.
    fn unsupported<T: Debug>(read: Result<T, Refusal>, field: &str) {
        assert!(
            matches!(&read, Err(Refusal::Unsupported(reason)) if reason.contains(field)),
            "{field}: {read:?}"
        );
    }

    /// Asserts that a malformed value is refused by `field`.
    fn invalid<T: Debug>(read: Result<T, Refusal>, field: &str) {
        assert!(
            matches!(&read, Err(Refusal::Invalid(reason)) if reason.contains(field)),
            "{field}: {read:?}"
        );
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

    /// The refusals of the pipeline index: another partition, schema or scheduler is unsupported
    /// and a shift that is not positive and finite invalid.
    #[test]
    fn checks_the_pipeline_index() {
        let index = &documents().configs[INDEX];
        let changed = |path: &str, value: Value| {
            let mut document = index.clone();
            *document.pointer_mut(path).unwrap() = value;
            shifts(&document)
        };
        assert_eq!(
            shifts(index),
            Ok(Shifts {
                video: 2.0,
                audio: 1.0
            })
        );
        unsupported(
            changed("/_minimax_h3/partition", json!("other")),
            "partition",
        );
        unsupported(
            changed("/_minimax_h3/schema_version", json!(2)),
            "schema_version",
        );
        unsupported(
            changed("/scheduler", json!(["lib", "Scheduler"])),
            "scheduler",
        );
        invalid(
            changed("/_minimax_h3/sigma_shift_scales/video", json!(0)),
            "video",
        );
        invalid(
            changed("/_minimax_h3/sigma_shift_scales/audio", json!(-1)),
            "audio",
        );
    }

    /// Every value of `document` at `paths`, changed alone, is unsupported by its own name.
    fn refuses_each<T: Debug>(
        read: fn(&Value) -> Result<T, Refusal>,
        document: &Value,
        values: Value,
    ) {
        read(document).unwrap();
        for (path, value) in values.as_object().unwrap() {
            let mut changed = document.clone();
            *changed.pointer_mut(path).unwrap() = value.clone();
            unsupported(read(&changed), path.rsplit('/').next().unwrap());
        }
    }

    /// A component's config with another value than the compiled one is unsupported by that field.
    #[test]
    fn checks_every_value_a_component_compiles() {
        let documents = documents().configs;
        refuses_each(
            transformer,
            &documents["transformer/config.json"],
            json!({
                "/hidden_size": 1, "/num_layers": 1, "/token_refiner_num_layers": 1,
                "/num_attention_heads": 1, "/attention_head_dim": 1, "/ffn_hidden_size": 1,
                "/latents_dim": 1, "/audio_latents_dim": 1, "/patch_size": [2, 2, 2],
                "/text_dim": 1, "/timestep_input_dim": 1, "/time_embed_hidden_size": 1,
                "/time_embed_dim": 1, "/adaln_out_features": 1, "/final_adaln_out_features": 1,
                "/rope_inv_freq_len": 1, "/norm_eps": 1e-6, "/qk_norm_eps": 1e-6,
                "/final_norm_eps": 1e-6,
            }),
        );
        refuses_each(
            TextEncoder::read,
            &documents["text_encoder/config.json"]["text_config"],
            json!({
                "/hidden_size": 1, "/num_attention_heads": 1, "/num_key_value_heads": 1,
                "/head_dim": 1, "/intermediate_size": 1, "/vocab_size": 1,
                "/num_hidden_layers": 49, "/rope_theta": 100.0, "/rms_norm_eps": 1e-5,
                "/rope_scaling/mrope_interleaved": false, "/rope_scaling/rope_type": "linear",
            }),
        );
        refuses_each(
            video,
            &documents["video_vae/config.json"],
            json!({
                "/latent_channels": 1, "/vae_tile_size": 1, "/vae_tile_overlap_min": 1,
                "/vae_clip_length": 1,
            }),
        );
        refuses_each(
            video_source,
            &documents["video_vae/source/config.json"],
            json!({
                "/use_vit_decoder": false, "/embed_dim": 1, "/vae_ratio": 1, "/vae_ratio_t": 1,
                "/pixel_norm_type": "other", "/vit_decoder_kwargs/dim_head": 1,
                "/vit_decoder_kwargs/heads": 1, "/vit_decoder_kwargs/num_layers": 1,
                "/vit_decoder_kwargs/rope_theta": 1.0, "/vit_decoder_kwargs/rope_dim_ratio": 1.0,
                "/vit_decoder_kwargs/norm_type": "other",
                "/vit_decoder_kwargs/qk_norm_type": "other",
                "/vit_decoder_kwargs/qk_norm_affine": true,
                "/vit_decoder_kwargs/norm_affine": false,
                "/vit_decoder_kwargs/ffn_use_gated": false,
                "/vit_decoder_kwargs/ffn_activation_fn": "other",
            }),
        );
        refuses_each(
            audio,
            &documents["audio_vae/config.json"],
            json!({"/latent_channels": 1, "/sample_rate": 1, "/output_channel": 1}),
        );
        refuses_each(
            audio_source,
            &documents["audio_vae/metadata.json"],
            json!({
                "/metadata/kwargs/decoder_type": "other", "/metadata/kwargs/decoder_dim": 1,
                "/metadata/kwargs/decoder_rates": [5, 5, 2],
                "/metadata/kwargs/vae_latent_channels": 1, "/metadata/kwargs/latent_dim": 1,
            }),
        );
    }

    /// The transformer's rotary base defaults as Diffusers' does, and one FP32 does not hold as a
    /// positive finite value is invalid.
    #[test]
    fn reads_the_rotary_base() {
        let mut document = documents().configs["transformer/config.json"].clone();
        assert_eq!(transformer(&document), Ok(10_000.0));
        document["rope_theta"] = json!(100.0);
        assert_eq!(transformer(&document), Ok(100.0));
        for value in [json!(0), json!(-1), json!(1e-300), json!(1e300)] {
            document["rope_theta"] = value;
            invalid(transformer(&document), "rope_theta");
        }
    }

    /// The text config reads nested or flat, and refuses a declared quantization at either level.
    #[test]
    fn reads_the_text_config_nested_or_flat() {
        let nested = &documents().configs["text_encoder/config.json"];
        let expected = TextEncoder {
            layers: 64,
            positions: NonZeroUsize::new(4096),
        };
        let flat = &nested["text_config"];
        for document in [nested, flat] {
            assert_eq!(TextEncoder::read(document), Ok(expected));
            let mut quantized = document.clone();
            quantized["quantization_config"] = json!({"quant_method": "other"});
            unsupported(TextEncoder::read(&quantized), "quantization_config");
        }
        for (field, value) in [
            ("hidden_act", json!("gelu")),
            ("attention_bias", json!(true)),
        ] {
            let mut document = flat.clone();
            document[field] = value;
            unsupported(TextEncoder::read(&document), field);
        }
    }

    /// Latent statistics of another length or a deviation that is not positive are invalid.
    #[test]
    fn latent_statistics_are_whole_and_finite() {
        let source = documents().configs["video_vae/config.json"].clone();
        let changed = |field: &str, value: Value| {
            let mut document = source.clone();
            document[field] = value;
            video(&document)
        };
        invalid(
            changed("latents_mean", json!(vec![0.0; 23])),
            "latents_mean",
        );
        invalid(changed("latents_std", json!(vec![1.0; 25])), "latents_std");
        for deviation in [0.0, -1.0] {
            invalid(
                changed("latents_std", json!(vec![deviation; 24])),
                "latents_std",
            );
        }
        let mut document = source.clone();
        document["latents_mean"][0] = serde_json::from_str("0.1234567890123456789").unwrap();
        assert_eq!(video(&document).unwrap().mean[0], 0.12345678901234568);
    }

    /// The published pipeline gives each component's weights under the folder that stores them.
    #[test]
    fn reads_the_weights_at_their_stored_prefixes() {
        let inputs = Inputs::read(documents().view()).unwrap();
        let layout = &inputs.layout;
        assert_eq!(layout.transformer.prefix, "transformer");
        assert_eq!(layout.text_encoder.prefix, "text_encoder");
        assert_eq!(layout.video_vae.config_name(), "video_vae/config.json");
        assert_eq!(layout.video_vae.prefix, "video_vae.source");
        assert_eq!(layout.audio_vae.prefix, "audio_vae");
        assert_eq!(inputs.audio.std, [1.0; 32]);
    }

    /// An absent component declaration or document is `Missing` by its name.
    #[test]
    fn requires_every_declaration_and_document() {
        for value in [None, Some(Value::Null), Some(json!([null, null]))] {
            let error = edited(INDEX, |index| match value {
                None => {
                    index.as_object_mut().unwrap().remove("text_encoder");
                }
                Some(value) => index["text_encoder"] = value,
            })
            .unwrap_err();
            assert!(matches!(error, Error::Missing(_)));
            assert_eq!(error_name(error), "model_index.json:text_encoder");
        }
        for name in documents().configs.keys() {
            let mut checkpoint = documents();
            checkpoint.configs.remove(name);
            let error = Inputs::read(checkpoint.view()).unwrap_err();
            assert!(matches!(error, Error::Missing(_)));
            assert_eq!(&error_name(error), name);
        }
    }

    /// Another component class is invalid by its declaration, and a refused value by its document.
    #[test]
    fn validates_component_classes_and_locates_errors() {
        for component in ["transformer", "text_encoder", "video_vae", "audio_vae"] {
            let error = edited(INDEX, |index| index[component][1] = json!("OtherClass"));
            let error = error.unwrap_err();
            assert!(matches!(error, Error::InvalidData { .. }));
            assert_eq!(error_name(error), format!("model_index.json:{component}"));
        }
        for (name, path, value, field) in [
            ("transformer/config.json", "/num_layers", 1, "num_layers"),
            (
                "text_encoder/config.json",
                "/text_config/num_hidden_layers",
                49,
                "num_hidden_layers",
            ),
            (
                "video_vae/source/config.json",
                "/vit_decoder_kwargs/heads",
                1,
                "heads",
            ),
            (
                "audio_vae/metadata.json",
                "/metadata/kwargs/decoder_dim",
                1,
                "decoder_dim",
            ),
        ] {
            let error = edited(name, |document| {
                *document.pointer_mut(path).unwrap() = json!(value);
            })
            .unwrap_err();
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason.contains(field)),
                "{error}"
            );
            assert_eq!(error_name(error), name);
        }
    }

    /// `subfolder` and `source_path` move where a component's documents and weights are read.
    #[test]
    fn resolves_modular_folders_and_sources_without_renaming_tensors() {
        let mut checkpoint = documents();
        for (from, to) in [
            ("video_vae/config.json", "video/config.json"),
            ("video_vae/source/config.json", "video/weights/config.json"),
            ("audio_vae/metadata.json", "audio_vae/weights/metadata.json"),
        ] {
            rename(&mut checkpoint, from, to);
        }
        for (name, key, value) in [
            (
                INDEX,
                "video_vae",
                json!(["diffusers", "MiniMaxH3VideoVAE", {"subfolder": "video"}]),
            ),
            ("video/config.json", "source_path", json!("weights")),
            ("audio_vae/config.json", "source_path", json!("weights")),
        ] {
            checkpoint.configs.get_mut(name).unwrap()[key] = value;
        }
        let inputs = Inputs::read(checkpoint.view()).unwrap();
        assert_eq!(inputs.layout.video_vae.prefix, "video.weights");
        assert_eq!(inputs.layout.audio_vae.prefix, "audio_vae.weights");
        // Metadata beside the wrapper does not stand in for the one beside the weights.
        rename(
            &mut checkpoint,
            "audio_vae/weights/metadata.json",
            "audio_vae/metadata.json",
        );
        let error = Inputs::read(checkpoint.view()).unwrap_err();
        assert!(matches!(error, Error::Missing(_)));
        assert_eq!(error_name(error), "audio_vae/weights/metadata.json");
    }

    /// A path that is not one plain folder name and a malformed declaration are refused by name.
    #[test]
    fn refuses_expanded_paths_and_malformed_component_declarations() {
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
                let name = format!("{component}/config.json");
                let error = edited(&name, |config| config["source_path"] = json!(path));
                let error = error.unwrap_err();
                assert!(
                    matches!(error, Error::InvalidData { .. }),
                    "{path}: {error}"
                );
                assert_eq!(error_name(error), format!("{name}:source_path"));
            }
            let error = edited(INDEX, |index| {
                index["video_vae"] = json!(["lib", "MiniMaxH3VideoVAE", {"subfolder": path}]);
            });
            assert_eq!(error_name(error.unwrap_err()), "model_index.json:video_vae");
        }
        for declaration in [
            json!({}),
            json!(["lib"]),
            json!([1, "MiniMaxH3VideoVAE"]),
            json!(["lib", "MiniMaxH3VideoVAE", {}]),
            json!(["lib", "MiniMaxH3VideoVAE", {"subfolder": "video_vae"}, "extra"]),
        ] {
            let error = edited(INDEX, |index| index["video_vae"] = declaration);
            assert_eq!(error_name(error.unwrap_err()), "model_index.json:video_vae");
        }
        for value in [Value::Null, json!(1)] {
            let name = "audio_vae/config.json";
            let error = edited(name, |config| config["source_path"] = value);
            assert_eq!(
                error_name(error.unwrap_err()),
                "audio_vae/config.json:source_path"
            );
        }
    }
}
