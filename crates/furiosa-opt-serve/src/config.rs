//! Server, model, and HTTP trust-boundary configuration.

use std::{collections::HashSet, path::Path};

use serde::{Deserialize, Serialize};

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
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServingEngineConfig {
    #[serde(default)]
    pub models: Vec<ModelConfig>,
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default)]
    pub dp_routing_profile: DpRoutingProfile,
    #[serde(default)]
    pub limits: RequestLimits,
}

impl Default for ServingEngineConfig {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            scheduler: SchedulerConfig::default(),
            dp_routing_profile: DpRoutingProfile::default(),
            limits: RequestLimits::default(),
        }
    }
}

impl ServingEngineConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ServeError> {
        let text = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&text)?;
        config.validate()?;
        Ok(config)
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
    /// Publish exact decoder prefix-cache events for external replica routers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_event_publisher: Option<KvEventPublisherConfig>,
}

/// vLLM-compatible KV-event endpoints consumed by llm-d's event source.
///
/// The port at `data_parallel_rank == 0` is the base; each additional local
/// DP group uses the next port. Configure distinct bases for every model in a
/// process because the upstream topic and snapshot identity are model-scoped.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KvEventPublisherConfig {
    pub pod_id: String,
    /// llm-d v1.1's vLLM-compatible event stream. Cache salts are raw vLLM `extra_keys`.
    pub pub_bind_address: String,
    pub snapshot_bind_address: String,
    /// Optional Ray SelectionService stream using Dynamo's tagged `extra_keys` profile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamo_pub_bind_address: Option<String>,
    /// Optional Dynamo ROUTER replay endpoint. Required with `dynamo_pub_bind_address`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_bind_address: Option<String>,
}

impl KvEventPublisherConfig {
    pub(crate) fn validate(
        &self,
        model_alias: &str,
        data_parallel: usize,
    ) -> Result<(), ServeError> {
        if self.pod_id.trim().is_empty() || self.pod_id.contains('@') || model_alias.contains('@') {
            return Err(ServeError::Config(
                "KV event pod ID and model alias must be nonempty topic components without '@'"
                    .into(),
            ));
        }
        let last_rank = u32::try_from(data_parallel.saturating_sub(1))
            .map_err(|_| ServeError::Config("KV event data-parallel rank exceeds u32".into()))?;
        endpoint_with_rank(&self.pub_bind_address, last_rank)?;
        endpoint_with_rank(&self.snapshot_bind_address, last_rank)?;
        match (
            self.dynamo_pub_bind_address.as_deref(),
            self.replay_bind_address.as_deref(),
        ) {
            (None, None) => {}
            (Some(dynamo_pub), Some(replay)) if data_parallel == 1 => {
                endpoint_with_rank(dynamo_pub, 0)?;
                endpoint_with_rank(replay, 0)?;
            }
            (Some(_), Some(_)) => {
                return Err(ServeError::Unsupported(
                    "Ray KV event replay currently supports data_parallel=1".into(),
                ));
            }
            _ => {
                return Err(ServeError::Config(
                    "dynamo_pub_bind_address and replay_bind_address must be configured together"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn endpoints_for_rank(
        &self,
        rank: u32,
    ) -> Result<(String, String, Option<String>, Option<String>), ServeError> {
        let dynamo_pub = self
            .dynamo_pub_bind_address
            .as_deref()
            .map(|endpoint| endpoint_with_rank(endpoint, rank))
            .transpose()?;
        let replay = self
            .replay_bind_address
            .as_deref()
            .map(|endpoint| endpoint_with_rank(endpoint, rank))
            .transpose()?;
        Ok((
            endpoint_with_rank(&self.pub_bind_address, rank)?,
            endpoint_with_rank(&self.snapshot_bind_address, rank)?,
            dynamo_pub,
            replay,
        ))
    }
}

fn endpoint_with_rank(endpoint: &str, rank: u32) -> Result<String, ServeError> {
    let Some((transport, address)) = endpoint.split_once("://") else {
        return Err(ServeError::Config(format!(
            "KV event endpoint {endpoint:?} must use tcp://"
        )));
    };
    if transport != "tcp" {
        return Err(ServeError::Config(format!(
            "KV event endpoint {endpoint:?} must use tcp://"
        )));
    }
    let Some((host, base_port)) = address.rsplit_once(':') else {
        return Err(ServeError::Config(format!(
            "KV event endpoint {endpoint:?} must include a TCP port"
        )));
    };
    let base_port = base_port.parse::<u16>().map_err(|error| {
        ServeError::Config(format!(
            "invalid port in KV event endpoint {endpoint:?}: {error}"
        ))
    })?;
    if base_port == 0 || host.is_empty() {
        return Err(ServeError::Config(format!(
            "KV event endpoint {endpoint:?} needs a host and nonzero base port"
        )));
    }
    let port = u32::from(base_port)
        .checked_add(rank)
        .filter(|port| *port <= u32::from(u16::MAX))
        .ok_or_else(|| {
            ServeError::Config(format!(
                "KV event endpoint {endpoint:?} has no port for DP rank {rank}"
            ))
        })?;
    Ok(format!("tcp://{host}:{port}"))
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
                || self.batch_invariant
                || self.enable_sleep_mode
                || self.host_kv_cache_bytes > 0
                || self.enable_lora
                || !self.adapters.is_empty())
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
        if let Some(config) = &self.kv_event_publisher {
            config.validate(&self.alias, self.data_parallel)?;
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
    /// Maximum concurrent CPU tasks shared by all models in this engine.
    /// Defaults to the number of CPUs visible to the process; this is not a memory bound.
    #[serde(default = "default_cpu_workers")]
    pub cpu_workers: usize,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            input: InputLimits::default(),
            max_batch_items: 1_024,
            max_choices: default_max_choices(),
            cpu_workers: default_cpu_workers(),
        }
    }
}

impl RequestLimits {
    fn validate(&self) -> Result<(), ServeError> {
        self.input.validate()?;
        let values = [self.max_batch_items, self.max_choices, self.cpu_workers];
        if values.contains(&0) {
            return Err(ServeError::Config(
                "request and media limits must be positive".into(),
            ));
        }
        if self.cpu_workers > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(ServeError::Config(format!(
                "cpu_workers exceeds Tokio's maximum of {}",
                tokio::sync::Semaphore::MAX_PERMITS
            )));
        }
        Ok(())
    }
}

const fn default_max_choices() -> usize {
    16
}

fn default_cpu_workers() -> usize {
    std::thread::available_parallelism()
        .map(|parallelism| parallelism.get())
        .unwrap_or(1)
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
    use super::{
        InputLimits, KvEventPublisherConfig, RequestLimits, ServeError, default_cpu_workers,
    };

    fn deserialize_limits(text_limit: Option<usize>) -> RequestLimits {
        let text_limit = text_limit
            .map(|limit| format!("max_text_bytes = {limit}\n"))
            .unwrap_or_default();
        toml::from_str(&format!(
            "max_batch_items = 8\ncpu_workers = 1\n[input]\n{text_limit}max_prompt_tokens = 128\nmax_output_tokens = 64\nmax_media_bytes = 4096\nmax_media_pixels = 100\nmax_video_frames = 2\nmax_audio_seconds = 30\n"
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

    #[test]
    fn omitted_cpu_workers_uses_available_parallelism() {
        let limits: RequestLimits = toml::from_str("max_batch_items = 8").unwrap();

        assert_eq!(limits.cpu_workers, default_cpu_workers());
    }

    #[test]
    fn original_llm_d_only_event_config_remains_valid() {
        let config: KvEventPublisherConfig = toml::from_str(
            r#"
                pod_id = "opt-serve-0"
                pub_bind_address = "tcp://0.0.0.0:5557"
                snapshot_bind_address = "tcp://0.0.0.0:5558"
            "#,
        )
        .unwrap();

        config.validate("model", 1).unwrap();
        assert_eq!(
            config.endpoints_for_rank(0).unwrap(),
            (
                "tcp://0.0.0.0:5557".into(),
                "tcp://0.0.0.0:5558".into(),
                None,
                None,
            )
        );
    }

    #[test]
    fn ray_event_endpoints_are_optional_but_must_be_configured_as_a_pair() {
        let config: KvEventPublisherConfig = toml::from_str(
            r#"
                pod_id = "opt-serve-0"
                pub_bind_address = "tcp://0.0.0.0:5557"
                snapshot_bind_address = "tcp://0.0.0.0:5558"
                dynamo_pub_bind_address = "tcp://0.0.0.0:5560"
                replay_bind_address = "tcp://0.0.0.0:5561"
            "#,
        )
        .unwrap();

        config.validate("model", 1).unwrap();
        assert_eq!(
            config.endpoints_for_rank(0).unwrap(),
            (
                "tcp://0.0.0.0:5557".into(),
                "tcp://0.0.0.0:5558".into(),
                Some("tcp://0.0.0.0:5560".into()),
                Some("tcp://0.0.0.0:5561".into()),
            )
        );

        let partial: KvEventPublisherConfig = toml::from_str(
            r#"
                pod_id = "opt-serve-0"
                pub_bind_address = "tcp://0.0.0.0:5557"
                snapshot_bind_address = "tcp://0.0.0.0:5558"
                dynamo_pub_bind_address = "tcp://0.0.0.0:5560"
            "#,
        )
        .unwrap();
        assert!(matches!(
            partial.validate("model", 1),
            Err(ServeError::Config(_))
        ));
    }
}

#[cfg(test)]
mod task_option_tests {
    use super::*;

    fn model() -> ModelConfig {
        serde_json::from_value(serde_json::json!({"alias":"m", "checkpoint":"model"})).unwrap()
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
}

fn default_adapter_capacity() -> usize {
    16
}
