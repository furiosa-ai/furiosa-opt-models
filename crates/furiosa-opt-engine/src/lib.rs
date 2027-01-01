//! Protocol-independent typed task API and execution policies for Furiosa models.
//!
//! [`ServingEngine`] owns typed task dispatch, request admission, scheduling, logical KV management,
//! cancellation, and model execution through `furiosa-opt-models`.
#![recursion_limit = "256"]

pub mod checkpoint;
pub mod config;
pub mod devices;
pub mod engine;
mod error;
pub mod execution;
pub mod lifecycle;
pub mod metrics;
pub mod placement;
pub mod ports;
pub mod profiles;
pub mod request;
pub mod scheduling;
pub mod tasks;
pub mod topology;

pub use checkpoint::{CheckpointRevision, CheckpointSnapshot};
pub use config::{
    DecodeProfile, DpRoutingProfile, EngineConfig, InputLimits, ModelConfig, ModelExecution,
    RequestLimits,
};
pub use devices::Devices;
pub use engine::{
    GenerationStream, InspectionModel, InspectionReport, ServingEngine, TopologyInfo,
};
pub use error::{EngineError, Result};
pub use execution::ModelInfo;
pub use placement::ModelPlacement;
pub use ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, Executor, GenerationExecutor,
    ModelController, RerankExecutor, VideoGenerationExecutor,
};
pub use profiles::{
    AdapterConfig, ClassificationActivation, EmbeddingPooling, LoadQuantization,
    ScoringTaskProfile, SpeculationConfig, TeaCacheConfig,
};
pub use request::*;
pub use scheduling::{SchedulerConfig, SequenceId};
pub use tasks::TaskKind;
pub use topology::{ModelTopology, TopologyError};
