//! HTTP and protocol adapters for the typed, transport- and codec-independent `furiosa-opt-engine` API.

pub(crate) use furiosa_opt_engine::{
    Engine, EngineConfig, EngineError, FinishReason, GenerationStream, InspectionModel,
    ModelConfig, ModelControl, ModelControlResponse, RequestContext, RequestId, RequestLimits,
    RequestMetadata, ServiceRequest, ServiceResponse, TopologyInfo, checkpoint, config, engine,
    lifecycle, ports, profiles, request, tasks,
};

pub mod codec;
pub mod http;
pub mod processing_config;
pub mod processor;
pub mod protocol;
pub mod text;

pub use codec::{EncodeItem, MediaInput, VideoFrame};
pub use http::{HttpConfig, HttpError, serve};
pub use processing_config::{ModelProcessingConfig, ProcessingConfig, ProcessingInputLimits};
pub use text::TextProcessors;
