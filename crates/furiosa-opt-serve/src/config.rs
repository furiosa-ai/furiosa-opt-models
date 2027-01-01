use std::{collections::HashSet, path::Path};

use serde::{Deserialize, Serialize, de};

pub use crate::profiles::ChatToolParser;
use crate::topology::ModelTopology;
use crate::{error::ServeError, placement::ModelPlacement};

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

/// Models, admission limits, and scheduling policy owned by the serving engine.
#[derive(Clone, Debug, Serialize)]
pub struct ServingEngineConfig {
    models: Vec<ModelConfig>,
    scheduler: SchedulerConfig,
    dp_routing_profile: DpRoutingProfile,
    limits: RequestLimits,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ServingEngineConfigData {
    #[serde(default)]
    models: Vec<ModelConfig>,
    #[serde(default)]
    scheduler: SchedulerConfig,
    #[serde(default)]
    dp_routing_profile: DpRoutingProfile,
    #[serde(default)]
    limits: RequestLimits,
}

impl<'de> Deserialize<'de> for ServingEngineConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let data = ServingEngineConfigData::deserialize(deserializer)?;
        Self::from_parts(
            data.models,
            data.scheduler,
            data.dp_routing_profile,
            data.limits,
        )
        .map_err(de::Error::custom)
    }
}

impl Default for ServingEngineConfig {
    fn default() -> Self {
        Self::from_parts(
            Vec::new(),
            SchedulerConfig::default(),
            DpRoutingProfile::default(),
            RequestLimits::default(),
        )
        .expect("default serving-engine settings are valid")
    }
}

impl ServingEngineConfig {
    /// Construct a configuration with the default scheduler, routing profile, and limits.
    pub fn new(models: Vec<ModelConfig>) -> Result<Self, ServeError> {
        Self::from_parts(
            models,
            SchedulerConfig::default(),
            DpRoutingProfile::default(),
            RequestLimits::default(),
        )
    }

    fn from_parts(
        models: Vec<ModelConfig>,
        scheduler: SchedulerConfig,
        dp_routing_profile: DpRoutingProfile,
        limits: RequestLimits,
    ) -> Result<Self, ServeError> {
        let config = Self {
            models,
            scheduler,
            dp_routing_profile,
            limits,
        };
        config.validate()?;
        Ok(config)
    }

    /// Return the configured model entries.
    pub fn models(&self) -> &[ModelConfig] {
        &self.models
    }

    /// Apply model edits and retain them only when the complete configuration remains valid.
    pub fn update_models(
        &mut self,
        update: impl FnOnce(&mut [ModelConfig]),
    ) -> Result<(), ServeError> {
        let mut models = self.models.clone();
        update(&mut models);
        let validated = Self::from_parts(
            models,
            self.scheduler.clone(),
            self.dp_routing_profile,
            self.limits.clone(),
        )?;
        self.models = validated.models;
        Ok(())
    }

    pub fn scheduler(&self) -> &SchedulerConfig {
        &self.scheduler
    }

    pub fn dp_routing_profile(&self) -> DpRoutingProfile {
        self.dp_routing_profile
    }

    pub fn limits(&self) -> &RequestLimits {
        &self.limits
    }

    /// Add a model and recheck the resulting configuration.
    pub fn with_model(mut self, model: ModelConfig) -> Result<Self, ServeError> {
        self.models.push(model);
        self.validate()?;
        Ok(self)
    }

    /// Replace scheduler settings and recheck the resulting configuration.
    pub fn with_scheduler(mut self, scheduler: SchedulerConfig) -> Result<Self, ServeError> {
        self.scheduler = scheduler;
        self.validate()?;
        Ok(self)
    }

    /// Replace DP routing policy. This field has no invalid values.
    pub fn with_dp_routing_profile(mut self, profile: DpRoutingProfile) -> Self {
        self.dp_routing_profile = profile;
        self
    }

    /// Replace request limits and recheck the resulting configuration.
    pub fn with_limits(mut self, limits: RequestLimits) -> Result<Self, ServeError> {
        self.limits = limits;
        self.validate()?;
        Ok(self)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, ServeError> {
        let text = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&text)?)
    }

    fn validate(&self) -> Result<(), ServeError> {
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

#[cfg(test)]
mod serving_engine_config_tests {
    use super::*;

    #[test]
    fn construction_and_deserialization_only_produce_valid_engine_configs() {
        let model: ModelConfig = serde_json::from_value(serde_json::json!({
            "alias": "model",
            "checkpoint": "model",
            "chips": [0]
        }))
        .unwrap();
        assert!(ServingEngineConfig::new(vec![model.clone()]).is_ok());
        assert!(ServingEngineConfig::new(vec![model.clone(), model]).is_err());

        let mut config = ServingEngineConfig::default()
            .with_model(
                serde_json::from_value(serde_json::json!({
                    "alias": "model",
                    "checkpoint": "model",
                    "chips": [0]
                }))
                .unwrap(),
            )
            .unwrap();
        assert!(
            config
                .update_models(|models| models[0].alias.clear())
                .is_err()
        );
        assert_eq!(config.models()[0].alias, "model");

        let mut raw = serde_json::to_value(ServingEngineConfig::default()).unwrap();
        raw["limits"]["input"]["max_output_tokens"] = serde_json::json!(0);
        assert!(serde_json::from_value::<ServingEngineConfig>(raw).is_err());
    }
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
    /// Full 40-character Hub commit SHA; local directories must omit this field.
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default = "one")]
    pub data_parallel: usize,
    #[serde(default = "one")]
    pub tensor_parallel: usize,
    #[serde(default = "one")]
    pub pipeline_parallel: usize,
    /// Physical HBM pages allocated in every native cache pool per DP group.
    #[serde(default = "default_kv_cache_blocks")]
    pub kv_cache_blocks: usize,
    /// Startup guard for the total HBM backing allocated to KV pages in each DP group.
    #[serde(default = "default_kv_cache_bytes")]
    pub max_kv_cache_bytes_per_group: usize,
    /// Decoder/encoder IDs use (DP, PP, TP) order; pipeline IDs form one pipeline-declared group.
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
    /// Use the decoder output selected by the native model registry.
    #[default]
    Auto,
    Tokens,
    Hidden,
    Scores,
}

impl ModelConfig {
    pub(crate) fn validate_task(&self, task: crate::tasks::TaskKind) -> Result<(), ServeError> {
        use crate::tasks::TaskKind;

        if self.speculation.is_some() && task != TaskKind::Generate {
            return Err(ServeError::Config(format!(
                "model {:?} configures speculation for non-generation task {task:?}",
                self.alias
            )));
        }
        if self.tea_cache.is_some() && task != TaskKind::GenerateVideo {
            return Err(ServeError::Config(format!(
                "model {:?} configures TeaCache for non-video task {task:?}",
                self.alias
            )));
        }
        if (self.tool_parser.is_some() || self.reasoning_parser.is_some())
            && task != TaskKind::Generate
        {
            return Err(ServeError::Config(format!(
                "model {:?} configures chat parsing for non-generation task {task:?}",
                self.alias
            )));
        }
        if self
            .task_profile
            .as_ref()
            .is_some_and(|profile| profile.task() != task)
        {
            return Err(ServeError::Config(format!(
                "model {:?} scoring profile does not match task {task:?}",
                self.alias
            )));
        }
        let decoder_task = matches!(
            task,
            TaskKind::Generate | TaskKind::Embed | TaskKind::Rerank | TaskKind::Classify
        );
        if !decoder_task
            && (self.decoder_output != DecoderOutputMode::Auto
                || self.quantization.is_some()
                || self.architecture.is_some()
                || self.batch_invariant
                || self.enable_sleep_mode
                || self.host_kv_cache_bytes > 0
                || self.enable_lora
                || !self.adapters.is_empty()
                || self.adapter_capacity != default_adapter_capacity()
                || self.kv_cache_blocks != default_kv_cache_blocks()
                || self.max_kv_cache_bytes_per_group != default_kv_cache_bytes())
        {
            return Err(ServeError::Config(format!(
                "model {:?} configures decoder options for non-decoder task {task:?}",
                self.alias
            )));
        }
        Ok(())
    }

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
            options = options.quantization(quantization.model_quantization());
        }
        options
    }

    pub fn validate(&self) -> Result<(), ServeError> {
        if let Some(config) = &self.tea_cache {
            config.validate()?;
        }
        self.revision
            .as_deref()
            .map(crate::checkpoint::CheckpointRevision::parse)
            .transpose()?;
        for adapter in &self.adapters {
            adapter
                .revision
                .as_deref()
                .map(crate::checkpoint::CheckpointRevision::parse)
                .transpose()?;
        }
        if let Some(crate::profiles::SpeculationConfig::DraftModel { revision, .. }) =
            &self.speculation
        {
            revision
                .as_deref()
                .map(crate::checkpoint::CheckpointRevision::parse)
                .transpose()?;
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
        if !self.enable_lora && self.adapter_capacity != default_adapter_capacity() {
            return Err(ServeError::Config(
                "adapter_capacity requires enable_lora".into(),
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
                    "model {:?} pipeline execution uses pipeline-declared placement; TP and PP config must remain 1",
                    self.alias
                )));
            }
            if self.data_parallel != 1 {
                return Err(ServeError::Config(format!(
                    "model {:?} pipeline execution currently requires one DP group; the pipeline declares its chip width",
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
            return ModelPlacement::pipeline_declared(chips, &self.alias);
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
    /// Token, text, and media limits applied during `furiosa-opt-serve` admission and preprocessing.
    #[serde(default)]
    pub input: InputLimits,
    /// Maximum item count in one task batch, not the server's waiting request queue.
    pub max_batch_items: usize,
    /// Maximum independent completions requested by one generation request.
    #[serde(default = "default_max_choices")]
    pub max_choices: usize,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            input: InputLimits::default(),
            max_batch_items: 1_024,
            max_choices: default_max_choices(),
        }
    }
}

impl RequestLimits {
    fn validate(&self) -> Result<(), ServeError> {
        self.input.validate()?;
        let values = [self.max_batch_items, self.max_choices];
        if values.contains(&0) {
            return Err(ServeError::Config(
                "request and media limits must be positive".into(),
            ));
        }
        Ok(())
    }
}

const fn default_max_choices() -> usize {
    16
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
    /// Maximum running generation sequences in each data-parallel model group.
    pub max_live_sequences: usize,
    /// Optional waiting generation sequence count limit enforced independently in each model
    /// group's scheduler. `None` disables this count limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_queued_requests: Option<usize>,
    /// Optional queued prompt-token budget enforced independently in each model group's scheduler.
    /// `None` disables this token limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_queued_prompt_tokens: Option<usize>,
    pub step_token_budget: usize,
    pub prefill_chunk_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            profile: DecodeProfile::Balanced,
            max_live_sequences: 128,
            max_queued_requests: None,
            max_queued_prompt_tokens: None,
            step_token_budget: 2048,
            prefill_chunk_tokens: 512,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<(), ServeError> {
        if self.max_live_sequences == 0
            || self.max_queued_requests == Some(0)
            || self.max_queued_prompt_tokens == Some(0)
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
            "max_batch_items = 8\n[input]\n{text_limit}max_prompt_tokens = 128\nmax_output_tokens = 64\nmax_media_bytes = 4096\nmax_media_pixels = 100\nmax_video_frames = 2\nmax_audio_seconds = 30\n"
        ))
        .unwrap()
    }

    #[test]
    fn omitted_text_limit_uses_engine_default() {
        let limits = deserialize_limits(None);

        assert_eq!(
            limits.input.max_text_bytes,
            InputLimits::default().max_text_bytes
        );
    }

    #[test]
    fn explicit_text_limit_is_preserved() {
        let limits = deserialize_limits(Some(4096));

        assert_eq!(limits.input.max_text_bytes, 4096);
    }

    #[test]
    fn zero_text_limit_is_rejected() {
        let limits = deserialize_limits(Some(0));

        assert!(matches!(limits.validate(), Err(ServeError::Config(_))));
    }
}

#[cfg(test)]
mod task_option_tests {
    use super::*;

    fn model() -> ModelConfig {
        serde_json::from_value(serde_json::json!({"alias":"m", "checkpoint":"model", "chips":[0]}))
            .unwrap()
    }

    #[test]
    fn speculation_is_rejected_for_non_generation_tasks() {
        let mut model = model();
        model.speculation = Some(crate::profiles::SpeculationConfig::Ngram {
            max_tokens: 2,
            min_ngram: 1,
            max_ngram: 8,
        });
        assert!(
            model
                .validate_task(crate::tasks::TaskKind::Generate)
                .is_ok()
        );
        assert!(matches!(
            model.validate_task(crate::tasks::TaskKind::Classify),
            Err(ServeError::Config(_))
        ));
        assert!(matches!(
            model.validate_task(crate::tasks::TaskKind::Encode),
            Err(ServeError::Config(_))
        ));
    }

    #[test]
    fn tea_cache_is_rejected_outside_video_generation() {
        let mut model = model();
        model.tea_cache = Some(crate::profiles::TeaCacheConfig::default());
        assert!(
            model
                .validate_task(crate::tasks::TaskKind::GenerateVideo)
                .is_ok()
        );
        assert!(matches!(
            model.validate_task(crate::tasks::TaskKind::Generate),
            Err(ServeError::Config(_))
        ));
    }

    #[test]
    fn decoder_architecture_override_is_rejected_for_non_decoder_task() {
        let mut model = model();
        model.architecture = Some("Qwen3ForCausalLM".into());
        assert!(matches!(
            model.validate_task(crate::tasks::TaskKind::GenerateVideo),
            Err(ServeError::Config(_))
        ));
    }

    #[test]
    fn decoder_cache_and_adapter_capacity_are_rejected_for_non_decoder_tasks() {
        let mut config = model();
        config.kv_cache_blocks += 1;
        assert!(matches!(
            config.validate_task(crate::tasks::TaskKind::GenerateVideo),
            Err(ServeError::Config(_))
        ));

        let mut config = model();
        config.adapter_capacity += 1;
        assert!(matches!(
            config.validate_task(crate::tasks::TaskKind::Encode),
            Err(ServeError::Config(_))
        ));
    }

    #[test]
    fn adapter_capacity_override_requires_lora() {
        let mut model = model();
        model.adapter_capacity = 8;
        assert!(matches!(
            model.validate(),
            Err(ServeError::Config(message)) if message == "adapter_capacity requires enable_lora"
        ));
    }

    #[test]
    fn model_adapter_and_draft_revisions_are_validated_with_config() {
        let mut config = model();
        config.revision = Some("main".into());
        assert!(matches!(config.validate(), Err(ServeError::Config(_))));

        let mut config = model();
        config.enable_lora = true;
        config.adapters = vec![crate::profiles::AdapterConfig {
            name: "adapter".into(),
            checkpoint: "adapter".into(),
            revision: Some("short".into()),
            pinned: false,
        }];
        assert!(matches!(config.validate(), Err(ServeError::Config(_))));

        let mut config = model();
        config.speculation = Some(crate::profiles::SpeculationConfig::DraftModel {
            checkpoint: "draft".into(),
            revision: Some("not-a-commit".into()),
            chips: vec![],
            max_tokens: 4,
            mask_token_id: None,
            parallel_drafting: false,
        });
        assert!(matches!(config.validate(), Err(ServeError::Config(_))));
    }
}

fn default_adapter_capacity() -> usize {
    16
}
