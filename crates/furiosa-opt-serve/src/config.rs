use std::{collections::HashSet, net::SocketAddr, path::Path};

use serde::{Deserialize, Serialize};

pub use crate::profiles::ChatToolParser;
use crate::topology::ModelTopology;
use crate::{error::ServeError, origins::validate_origins, placement::ModelPlacement};

use crate::profiles::ScoringTaskProfile;

/// DP replica scoring profile used for new request placement.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DpRoutingProfile {
    /// Balance prefix reuse and live route-lease token pressure.
    #[default]
    Balanced,
    /// Prefer replicas holding the longest reusable prefix.
    Locality,
    /// Prefer replicas with lower live route-lease token pressure.
    Load,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServeConfig {
    #[serde(default = "default_bind")]
    pub bind: SocketAddr,
    /// Environment variable holding optional HTTP Bearer key; never store key material in TOML.
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub models: Vec<ModelConfig>,
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default)]
    pub dp_routing_profile: DpRoutingProfile,
    #[serde(default)]
    pub limits: RequestLimits,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            api_key_env: None,
            models: Vec::new(),
            scheduler: SchedulerConfig::default(),
            dp_routing_profile: DpRoutingProfile::default(),
            limits: RequestLimits::default(),
        }
    }
}

impl ServeConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ServeError> {
        let text = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&text)?;
        config.validate()?;
        Ok(config)
    }

    /// Validate listener authentication before starting the HTTP frontend.
    pub fn validate_http(&self) -> Result<(), ServeError> {
        validate_http_auth(self.bind, self.api_key_env.as_deref())
    }

    pub fn validate(&self) -> Result<(), ServeError> {
        self.scheduler.validate()?;
        self.limits.validate()?;
        let mut aliases = HashSet::with_capacity(self.models.len());
        for model in &self.models {
            model.validate()?;
            if !aliases.insert(model.alias.as_str()) {
                return Err(ServeError::Config(format!(
                    "duplicate model alias {:?}",
                    model.alias
                )));
            }
        }
        Ok(())
    }
}

fn validate_http_auth(bind: SocketAddr, api_key_env: Option<&str>) -> Result<(), ServeError> {
    let Some(name) = api_key_env else {
        if !bind.ip().is_loopback() {
            return Err(ServeError::Config(
                "non-loopback bind requires api_key_env".into(),
            ));
        }
        return Ok(());
    };
    read_api_key(name).map(|_| ())
}

pub(crate) fn read_api_key(name: &str) -> Result<String, ServeError> {
    if name.is_empty() || name.contains('=') {
        return Err(ServeError::Config(
            "api_key_env must name a valid environment variable".into(),
        ));
    }
    let key = std::env::var(name).map_err(|_| {
        ServeError::Config(format!("API-key environment variable {name:?} is not set"))
    })?;
    if key.is_empty() || key.bytes().any(|byte| !(0x21..=0x7e).contains(&byte)) {
        return Err(ServeError::Config(
            "API key must contain visible ASCII characters only".into(),
        ));
    }
    Ok(key)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub alias: String,
    /// Local checkpoint directory or `owner/name` Hub model resolved at startup.
    pub checkpoint: String,
    /// Select a decoder, standalone media encoder, or registered pipeline when checkpoint supports multiple tasks.
    #[serde(default)]
    pub execution: ModelExecution,
    /// Select the opt-models decoder output; `auto` uses the model registry default.
    #[serde(default)]
    pub decoder_output: DecoderOutputMode,
    /// Explicit parser for model generated tool-call JSON. No format is inferred from architecture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_parser: Option<ChatToolParser>,
    #[serde(default)]
    pub reasoning_parser: Option<crate::profiles::ReasoningParser>,
    /// Explicit score-task profile for a decoder whose registered output is `scores`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_profile: Option<ScoringTaskProfile>,
    /// Explicit native architecture, for example Qwen3Model when pooling a causal checkpoint.
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub quantization: Option<crate::profiles::LoadQuantization>,
    #[serde(default)]
    pub batch_invariant: bool,
    #[serde(default)]
    pub tea_cache: Option<crate::profiles::TeaCacheConfig>,
    #[serde(default)]
    pub hf_overrides: std::collections::BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub enable_sleep_mode: bool,
    /// Host memory available for evicted completed KV prefixes; zero keeps only device prefixes.
    #[serde(default)]
    pub host_kv_cache_bytes: usize,
    #[serde(default)]
    pub enable_lora: bool,
    #[serde(default = "default_adapter_capacity")]
    pub adapter_capacity: usize,
    #[serde(default)]
    pub adapters: Vec<crate::profiles::AdapterConfig>,
    #[serde(default)]
    pub speculation: Option<crate::profiles::SpeculationConfig>,
    /// Exact HTTP(S) origins allowed for this model's `image_url`, `audio_url`, and `video_url` parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_url_origins: Vec<String>,
    /// Full 40-character Hub commit SHA; local directories must omit this field.
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default = "one")]
    pub data_parallel: usize,
    #[serde(default = "one")]
    pub tensor_parallel: usize,
    #[serde(default = "one")]
    pub pipeline_parallel: usize,
    /// Physical HBM pages allocated in every engine cache pool per DP group.
    #[serde(default = "default_kv_cache_blocks")]
    pub kv_cache_blocks: usize,
    /// Startup guard for the total HBM backing allocated to KV pages in each DP group.
    #[serde(default = "default_kv_cache_bytes")]
    pub max_kv_cache_bytes_per_group: usize,
    /// Decoder/encoder IDs use (DP, PP, TP) order; pipeline IDs form one engine-declared group.
    #[serde(default)]
    pub chips: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelExecution {
    /// Prefer the decoder, then accept an encoder-only checkpoint as a fallback.
    #[default]
    Auto,
    Decoder,
    MediaEncoder,
    /// Load a registered iterative model pipeline.
    Pipeline,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderOutputMode {
    /// Use the decoder output selected by the engine registry.
    #[default]
    Auto,
    Tokens,
    Hidden,
    Scores,
}

impl ModelConfig {
    pub(crate) fn decoder_options(&self, chips: usize) -> furiosa_opt_models::decoder::Options {
        let mut options = furiosa_opt_models::decoder::Options::default().chips(chips);
        if let Some(architecture) = &self.architecture {
            options = options.architecture(architecture);
        }
        if self.batch_invariant || self.speculation.is_some() {
            options = options.batch_invariant();
        }
        if self.enable_lora {
            options = options.adapters();
        }
        if let Some(quantization) = self.quantization {
            options = options.quantization(quantization.engine());
        }
        options
    }

    pub fn validate(&self) -> Result<(), ServeError> {
        if let Some(config) = &self.tea_cache {
            config.validate()?;
        }

        self.resolve_placement().map(|_| ())
    }

    /// Resolve untrusted configuration into validated one-host execution groups.
    pub(crate) fn resolve_placement(&self) -> Result<ModelPlacement, ServeError> {
        if self.alias.trim().is_empty() {
            return Err(ServeError::Config("model alias must not be empty".into()));
        }
        if self.checkpoint.trim().is_empty() {
            return Err(ServeError::Config(format!(
                "model {:?} has an empty checkpoint",
                self.alias
            )));
        }
        validate_origins(&self.media_url_origins)?;
        if self.execution == ModelExecution::MediaEncoder
            && self.decoder_output != DecoderOutputMode::Auto
        {
            return Err(ServeError::Config(format!(
                "model {:?} selects a decoder output for media-encoder execution",
                self.alias
            )));
        }
        if self.execution == ModelExecution::MediaEncoder && self.tool_parser.is_some() {
            return Err(ServeError::Config(format!(
                "model {:?} selects a chat tool parser for media-encoder execution",
                self.alias
            )));
        }
        if self.execution == ModelExecution::Pipeline
            && (self.decoder_output != DecoderOutputMode::Auto
                || self.task_profile.is_some()
                || self.tool_parser.is_some())
        {
            return Err(ServeError::Config(format!(
                "model {:?} selects decoder-only options for pipeline execution",
                self.alias
            )));
        }
        if let Some(profile) = &self.task_profile {
            profile.validate()?;
            if self.execution == ModelExecution::MediaEncoder
                || !matches!(
                    self.decoder_output,
                    DecoderOutputMode::Auto | DecoderOutputMode::Scores
                )
            {
                return Err(ServeError::Config(format!(
                    "model {:?} task_profile requires a score-output decoder",
                    self.alias
                )));
            }
        }
        if self.decoder_output == DecoderOutputMode::Scores && self.task_profile.is_none() {
            return Err(ServeError::Config(format!(
                "model {:?} selects score output without a task_profile",
                self.alias
            )));
        }
        if self.data_parallel == 0 {
            return Err(ServeError::Config(format!(
                "model {:?} data-parallel size must be positive",
                self.alias
            )));
        }
        if self.pipeline_parallel != 1 {
            return Err(ServeError::Unsupported(
                "decoder pipeline parallelism is unsupported by the native model API".into(),
            ));
        }
        if self.enable_sleep_mode && self.host_kv_cache_bytes > 0 {
            return Err(ServeError::Config(
                "sleep mode and host KV offloading cannot share the cache being released".into(),
            ));
        }
        if let Some(speculation) = &self.speculation {
            speculation.validate()?;
        }
        if self.enable_lora && self.adapter_capacity == 0 {
            return Err(ServeError::Config(
                "adapter_capacity must be positive when LoRA is enabled".into(),
            ));
        }
        let mut names = std::collections::HashSet::new();
        for adapter in &self.adapters {
            if !self.enable_lora
                || adapter.name.trim().is_empty()
                || !names.insert(&adapter.name)
                || adapter.checkpoint.trim().is_empty()
            {
                return Err(ServeError::Config(
                    "adapters need enabled LoRA, unique nonempty names and checkpoints".into(),
                ));
            }
        }
        if self.adapters.len() > self.adapter_capacity {
            return Err(ServeError::Config(
                "initial adapters exceed adapter_capacity".into(),
            ));
        }

        let configured_topology = ModelTopology::new(self.tensor_parallel, self.pipeline_parallel)
            .map_err(|error| {
                ServeError::Config(format!(
                    "model {:?} has invalid TP/PP topology: {error}",
                    self.alias
                ))
            })?;
        if self.execution != ModelExecution::Pipeline
            && (self.kv_cache_blocks == 0 || self.max_kv_cache_bytes_per_group == 0)
        {
            return Err(ServeError::Config(format!(
                "model {:?} KV cache blocks and byte limit must be positive",
                self.alias
            )));
        }
        if self.execution == ModelExecution::Pipeline {
            if configured_topology != ModelTopology::SINGLE {
                return Err(ServeError::Config(format!(
                    "model {:?} pipeline execution uses engine-declared placement; TP and PP config must remain 1",
                    self.alias
                )));
            }
            if self.data_parallel != 1 {
                return Err(ServeError::Config(format!(
                    "model {:?} pipeline execution currently requires one DP group; the engine declares its chip width",
                    self.alias
                )));
            }
            if self.chips.is_empty() {
                return Err(ServeError::Config(format!(
                    "model {:?} pipeline execution needs at least one chip ID",
                    self.alias
                )));
            }
        }
        let chips = self
            .chips
            .iter()
            .map(|&chip| {
                u8::try_from(chip).map_err(|_| {
                    ServeError::Config(format!(
                        "model {:?} chip ID {chip} exceeds the runtime u8 range",
                        self.alias
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if self.execution == ModelExecution::Pipeline {
            return ModelPlacement::engine_declared(chips, &self.alias);
        }

        let required = self
            .data_parallel
            .checked_mul(configured_topology.chips())
            .ok_or_else(|| {
                ServeError::Config(format!("model {:?} topology size overflows", self.alias))
            })?;
        if chips.len() != required {
            return Err(ServeError::Config(format!(
                "model {:?} topology needs {required} chip IDs (dp*pp*tp), got {}",
                self.alias,
                chips.len()
            )));
        }
        let groups = chips
            .chunks(configured_topology.chips())
            .map(<[u8]>::to_vec)
            .collect();
        ModelPlacement::decoder(configured_topology, groups, &self.alias)
    }
}

/// Bounds for typed task inputs before `furiosa-opt-serve` admits them to preprocessing or scheduling.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct InputLimits {
    /// Maximum UTF-8 bytes across text fields in one task request.
    #[serde(default = "default_max_text_bytes")]
    pub max_text_bytes: usize,
    pub max_prompt_tokens: usize,
    pub max_output_tokens: usize,
    pub max_media_bytes: usize,
    pub max_media_pixels: usize,
    pub max_video_frames: usize,
    #[serde(default = "default_max_video_seconds")]
    pub max_video_seconds: u32,
    pub max_audio_seconds: u32,
}

impl Default for InputLimits {
    fn default() -> Self {
        Self {
            max_text_bytes: default_max_text_bytes(),
            max_prompt_tokens: 32_768,
            max_output_tokens: 8_192,
            max_media_bytes: 32 * 1024 * 1024,
            max_media_pixels: 40_000_000,
            max_video_frames: 128,
            max_video_seconds: default_max_video_seconds(),
            max_audio_seconds: 600,
        }
    }
}

impl InputLimits {
    pub fn validate(&self) -> Result<(), ServeError> {
        let values = [
            self.max_text_bytes,
            self.max_prompt_tokens,
            self.max_output_tokens,
            self.max_media_bytes,
            self.max_media_pixels,
            self.max_video_frames,
            self.max_video_seconds as usize,
            self.max_audio_seconds as usize,
        ];
        if values.contains(&0) {
            return Err(ServeError::Config(
                "token and media limits must be positive".into(),
            ));
        }
        Ok(())
    }
}

const fn default_max_text_bytes() -> usize {
    16 * 1024 * 1024
}

const fn default_max_video_seconds() -> u32 {
    120
}

/// `furiosa-opt-serve` request limits, including one typed task-input limit set.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RequestLimits {
    /// Maximum serialized HTTP request body size.
    #[serde(default = "default_max_request_bytes")]
    pub max_request_bytes: usize,
    /// Token, text, and media limits applied during `furiosa-opt-serve` admission and preprocessing.
    #[serde(default)]
    pub input: InputLimits,
    /// Maximum item count in one task batch, not the server's waiting request queue.
    #[serde(alias = "max_queued_requests")]
    pub max_batch_items: usize,
    /// Maximum independent completions requested by one generation request.
    #[serde(default = "default_max_choices")]
    pub max_choices: usize,
    pub media_workers: usize,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            max_request_bytes: default_max_request_bytes(),
            input: InputLimits::default(),
            max_batch_items: 1_024,
            max_choices: default_max_choices(),
            media_workers: 4,
        }
    }
}

impl RequestLimits {
    fn validate(&self) -> Result<(), ServeError> {
        self.input.validate()?;
        let values = [
            self.max_request_bytes,
            self.max_batch_items,
            self.max_choices,
            self.media_workers,
        ];
        if values.contains(&0) {
            return Err(ServeError::Config(
                "request and media limits must be positive".into(),
            ));
        }
        if self.media_workers > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(ServeError::Config(format!(
                "media_workers exceeds Tokio's maximum of {}",
                tokio::sync::Semaphore::MAX_PERMITS
            )));
        }
        Ok(())
    }
}

const fn default_max_choices() -> usize {
    16
}

const fn default_max_request_bytes() -> usize {
    16 * 1024 * 1024
}

fn default_bind() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 8000))
}

const fn one() -> usize {
    1
}

const fn default_kv_cache_blocks() -> usize {
    256
}

const fn default_kv_cache_bytes() -> usize {
    8 * 1024 * 1024 * 1024
}

const DEFAULT_MAX_QUEUED_PROMPT_TOKENS: usize = 1_048_576;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeProfile {
    Balanced,
    Ttft,
    Tpot,
    Throughput,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerConfig {
    pub profile: DecodeProfile,
    pub max_live_sequences: usize,
    /// Waiting generation sequence count allowed in each model group.
    pub max_queued_requests: usize,
    /// Prompt-token IDs retained by waiting sequences in each model group.
    #[serde(default = "default_max_queued_prompt_tokens")]
    pub max_queued_prompt_tokens: usize,
    pub step_token_budget: usize,
    pub prefill_chunk_tokens: usize,
}

const fn default_max_queued_prompt_tokens() -> usize {
    DEFAULT_MAX_QUEUED_PROMPT_TOKENS
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            profile: DecodeProfile::Balanced,
            max_live_sequences: 128,
            max_queued_requests: 1024,
            max_queued_prompt_tokens: DEFAULT_MAX_QUEUED_PROMPT_TOKENS,
            step_token_budget: 2048,
            prefill_chunk_tokens: 512,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<(), ServeError> {
        if self.max_live_sequences == 0
            || self.max_queued_requests == 0
            || self.max_queued_prompt_tokens == 0
            || self.step_token_budget == 0
            || self.prefill_chunk_tokens == 0
        {
            return Err(ServeError::Config(
                "scheduler limits must be positive".into(),
            ));
        }
        if self.prefill_chunk_tokens > self.step_token_budget {
            return Err(ServeError::Config(
                "prefill_chunk_tokens cannot exceed step_token_budget".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod request_limits_tests {
    use super::{InputLimits, RequestLimits, ServeError};

    fn deserialize_limits(text_limit: Option<usize>) -> RequestLimits {
        let text_limit = text_limit
            .map(|limit| format!("max_text_bytes = {limit}\n"))
            .unwrap_or_default();
        toml::from_str(&format!(
            "max_request_bytes = 1024\nmax_batch_items = 8\nmedia_workers = 1\n[input]\n{text_limit}max_prompt_tokens = 128\nmax_output_tokens = 64\nmax_media_bytes = 4096\nmax_media_pixels = 100\nmax_video_frames = 2\nmax_audio_seconds = 30\n"
        ))
        .unwrap()
    }

    #[test]
    fn omitted_text_limit_uses_engine_default_independent_of_http_body_limit() {
        let limits = deserialize_limits(None);

        assert_eq!(limits.max_request_bytes, 1024);
        assert_eq!(
            limits.input.max_text_bytes,
            InputLimits::default().max_text_bytes
        );
    }

    #[test]
    fn explicit_text_limit_is_independent_of_http_body_limit() {
        let limits = deserialize_limits(Some(4096));

        assert_eq!(limits.max_request_bytes, 1024);
        assert_eq!(limits.input.max_text_bytes, 4096);
    }

    #[test]
    fn zero_text_limit_is_rejected() {
        let limits = deserialize_limits(Some(0));

        assert!(matches!(limits.validate(), Err(ServeError::Config(_))));
    }
}

fn default_adapter_capacity() -> usize {
    16
}
