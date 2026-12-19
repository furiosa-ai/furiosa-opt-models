//! Rust serving frontend over opt-engine APIs for Furiosa NPUs.
//!
//! The crate uses opt-engine model execution and device primitives. API handlers submit typed jobs
//! to a single service core; scheduler, cache and routing state stay behind that core.

#[cfg(test)]
extern crate self as furiosa_opt_serve;

mod api;
mod catalog;
mod checkpoint;
mod config;
mod devices;
mod error;
mod execution;
mod lifecycle;
mod media;
mod metrics;
mod origins;
mod placement;
mod ports;
mod preprocessing;
mod profiles;
mod request;
mod scheduling;
mod service;
mod topology;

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
pub use request::RequestId;
pub use request::{
    AudioInputTask, ChatConversationMessage, ChatFunctionCall, ChatFunctionDefinition, ChatMessage,
    ChatToolCall, ChatToolDefinition, ClassificationActivation, ClassificationInput,
    ClassificationResponse, ClassificationResult, ContentPart, EmbeddingInput, EmbeddingResponse,
    EncodeInput, EncodeItem, EncodeResponse, EncodedMedia, FinishReason, GenerateInput,
    GenerationEvent, LabelScore, MediaInput, Modality, ModelAlias, Prompt, RequestContext,
    RequestMetadata, RerankInput, RerankPairTemplate, RerankResponse, RerankResult, SamplingConfig,
    SamplingOptions, ScoringTaskProfile, ServiceRequest, ServiceResponse, VideoFrame,
    VideoGenerationInput, VideoGenerationResponse,
};
pub use scheduling::scheduler::{DecodeProfile, SchedulerConfig};
pub use service::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    GenerationStream, InspectionModel, InspectionReport, LatencySummary, ServeEngine,
    ServeEngineBuilder, TopologyInfo,
};
pub use topology::ModelTopology;
