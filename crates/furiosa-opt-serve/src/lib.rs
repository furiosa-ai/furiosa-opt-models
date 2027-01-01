//! Rust serving engine over opt-models APIs for Furiosa NPUs.
//!
//! [`ServingEngine`] owns typed serving tasks, admission, scheduling, routing, and lifecycle.
//! [`serve`] runs the bundled HTTP routes and listener; applications can also call the
//! engine's typed methods directly or write HTTP/gRPC handlers that call them.
// hf-hub 1.0.0's snapshot future exceeds rustc's default Send solver depth.
#![recursion_limit = "256"]

mod api;
mod checkpoint;
mod config;
mod devices;
mod engine;
mod error;
mod execution;
mod lifecycle;
mod media;
mod metrics;
mod placement;
mod ports;
mod preprocessing;
mod profiles;
mod request;
mod scheduling;
mod tasks;
mod topology;

pub use api::http::{HttpServerConfig, serve};
pub use config::{
    ChatToolParser, DecoderOutputMode, DpRoutingProfile, InputLimits, ModelConfig, ModelExecution,
    RequestLimits, ServingEngineConfig,
};
pub use engine::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    GenerationStream, InspectionModel, InspectionReport, LatencySummary, ServingEngine,
    TopologyInfo,
};
pub use error::{Result, ServeError};
pub use execution::ModelInfo;
pub use profiles::{
    AdapterConfig, EmbeddingPooling, LoadQuantization, ReasoningParser, SpeculationConfig,
    TeaCacheConfig,
};
pub use request::RequestId;
pub use request::{
    AdapterInfo, AudioInputTask, ChatConversationMessage, ChatFunctionCall, ChatFunctionDefinition,
    ChatMessage, ChatToolCall, ChatToolDefinition, ClassificationActivation, ClassificationInput,
    ClassificationResponse, ClassificationResult, ContentPart, EmbeddingInput, EmbeddingResponse,
    EncodeInput, EncodeItem, EncodeResponse, EncodedMedia, FinishReason, GenerateInput,
    GenerationEvent, LabelScore, MediaInput, Modality, ModelAlias, ModelControl,
    ModelControlResponse, ModelGroupStatus, Prompt, RequestContext, RequestMetadata, RerankInput,
    RerankPairTemplate, RerankResponse, RerankResult, ResidencyTag, SamplingConfig,
    SamplingOptions, ScoringTaskProfile, ServiceRequest, ServiceResponse, SigmaShifts, SleepLevel,
    VideoFrame, VideoGenerationInput, VideoGenerationResponse,
};
pub use scheduling::{DecodeProfile, SchedulerConfig};
pub use tasks::TaskKind;
pub use topology::{ModelTopology, TopologyError};
