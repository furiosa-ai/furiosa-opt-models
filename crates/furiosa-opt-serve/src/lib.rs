//! Rust serving frontend over opt-engine APIs for Furiosa NPUs.
//!
//! The crate uses opt-engine model execution and device primitives. API handlers submit typed jobs
//! to a single service core; scheduler, cache and routing state stay behind that core.

#[cfg(test)]
extern crate self as furiosa_opt_serve;

mod api;
mod catalog;
mod config;
mod error;
mod engine_adapter;
mod execution;
mod lifecycle;
mod media;
mod placement;
mod sampling;
mod scheduling;
mod service;
mod topology;
mod types;
mod video;

pub use catalog::{
    CapabilityError, EngineImplementationInfo, EngineRegistryInfo, ModelManifest, SamplerFeature,
    TaskCapabilities, TaskCapabilitySpec, TaskKind,
};
pub use config::{
    ChatToolParser, DecoderOutputMode, DpRoutingProfile, InputLimits, ModelConfig, ModelExecution,
    RequestLimits, ServeConfig,
};
pub use error::{Result, ServeError};
pub use execution::EngineModelInfo;
pub use sampling::RequestId;
pub use scheduling::scheduler::{DecodeProfile, SchedulerConfig};
pub use service::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor,
    GenerationStream, InspectionModel, InspectionReport, LatencySummary, RerankExecutor,
    ServeEngine, ServeEngineBuilder, TopologyInfo, VideoGenerationExecutor,
};
pub use topology::ModelTopology;
pub use types::{
    AudioInputTask, ChatConversationMessage, ChatFunctionCall, ChatFunctionDefinition, ChatMessage,
    ChatToolCall, ChatToolDefinition, ClassificationActivation, ClassificationInput,
    ClassificationResponse, ClassificationResult, ContentPart, DecodedSample, EmbeddingInput,
    EmbeddingResponse, EncodeInput, EncodeItem, EncodeResponse, EncodedMedia, FinishReason,
    GenerateInput, GenerationEvent, LabelScore, LogitsSamplerConfig, MediaInput, Modality,
    ModelAlias, Prompt, RequestContext, RequestMetadata, RerankInput, RerankPairTemplate,
    RerankResponse, RerankResult, SamplingConfig, ScoringTaskProfile, ServiceRequest,
    ServiceResponse, VideoFrame, VideoGenerationInput, VideoGenerationResponse,
};
