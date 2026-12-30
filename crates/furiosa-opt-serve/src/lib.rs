//! Rust serving frontend over opt-models APIs for Furiosa NPUs.
//!
//! The crate uses opt-models model execution and device primitives. API handlers submit typed jobs
//! to a single service core; scheduler, cache and routing state stay behind that core.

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
    SamplingOptions, ScoringTaskProfile, ServiceRequest, ServiceResponse, VideoFrame,
    VideoGenerationInput, VideoGenerationResponse,
};
pub use scheduling::{DecodeProfile, SchedulerConfig};
pub use service::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    GenerationStream, InspectionModel, InspectionReport, LatencySummary, ServeEngine,
    ServeEngineBuilder, TopologyInfo,
};
pub use topology::ModelTopology;
