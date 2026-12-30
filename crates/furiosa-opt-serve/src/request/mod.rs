//! Serving requests, task payloads, and routing metadata form the public service contract.

use serde::Serialize;
use std::time::Instant;

use crate::ServeError;

mod control;
mod id;
mod options;
mod task;

pub use crate::profiles::{ClassificationActivation, RerankPairTemplate, ScoringTaskProfile};
pub use control::{
    AdapterInfo, ModelControl, ModelControlResponse, ModelGroupStatus, ResidencyTag,
};
pub use id::RequestId;
pub use options::SamplingOptions;
pub use task::*;

/// A nonempty model alias that ServingEngine resolves against its validated configuration.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct ModelAlias(String);

impl ModelAlias {
    pub(crate) fn new(value: impl Into<String>) -> Result<Self, ServeError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "model alias must not be empty".into(),
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Serving-request policy retained by the serving engine; native calls have their own inputs and metadata.
#[derive(Clone, Debug, Default)]
pub struct RequestMetadata {
    id: Option<RequestId>,
    tenant: Option<String>,
    adapter: Option<String>,
    llmd_cache_salt: Option<String>,
    deadline: Option<Instant>,
    choice_index: usize,
}

impl RequestMetadata {
    pub fn with_id(mut self, id: RequestId) -> Self {
        self.id = Some(id);
        self
    }

    pub fn with_tenant(mut self, tenant: Option<String>) -> Self {
        self.tenant = tenant;
        self
    }

    pub fn with_adapter(mut self, adapter: Option<String>) -> Self {
        self.adapter = adapter;
        self
    }

    pub(crate) fn with_llmd_cache_salt(mut self, cache_salt: String) -> Self {
        self.llmd_cache_salt = Some(cache_salt);
        self
    }

    pub fn with_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.deadline = deadline;
        self
    }

    pub(crate) fn with_choice_index(mut self, choice_index: usize) -> Self {
        self.choice_index = choice_index;
        self
    }

    pub(crate) fn ensure_id(&mut self) -> &RequestId {
        self.id.get_or_insert_with(RequestId::new)
    }

    pub(crate) fn into_context(self) -> RequestContext {
        RequestContext {
            id: self.id.unwrap_or_default(),
            tenant: self.tenant,
            adapter: self.adapter,
            llmd_cache_salt: self.llmd_cache_salt,
            deadline: self.deadline,
            choice_index: self.choice_index,
        }
    }
}

/// Execution metadata retained by a `furiosa-opt-serve` executor after alias dispatch.
#[derive(Clone, Debug)]
pub struct RequestContext {
    id: RequestId,
    tenant: Option<String>,
    adapter: Option<String>,
    llmd_cache_salt: Option<String>,
    deadline: Option<Instant>,
    choice_index: usize,
}

impl RequestContext {
    pub fn id(&self) -> &RequestId {
        &self.id
    }

    pub fn tenant(&self) -> Option<&str> {
        self.tenant.as_deref()
    }

    pub fn adapter(&self) -> Option<&str> {
        self.adapter.as_deref()
    }

    pub(crate) fn llmd_cache_salt(&self) -> Option<&str> {
        self.llmd_cache_salt.as_deref()
    }

    pub const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// Return the zero-based choice index assigned by `furiosa-opt-serve` for this executor call.
    pub const fn choice_index(&self) -> usize {
        self.choice_index
    }
}

/// A configured model alias and one task input, before service policy is applied.
#[derive(Debug)]
pub struct ServiceRequest<T> {
    model: ModelAlias,
    metadata: RequestMetadata,
    input: T,
}

/// A model alias attached to one completed serving task result.
#[derive(Debug, Serialize)]
pub struct ServiceResponse<T> {
    model: ModelAlias,
    #[serde(flatten)]
    output: T,
}

impl<T> ServiceResponse<T> {
    pub(crate) fn new(model: ModelAlias, output: T) -> Self {
        Self { model, output }
    }

    pub fn model(&self) -> &ModelAlias {
        &self.model
    }

    pub fn output(&self) -> &T {
        &self.output
    }

    pub fn into_parts(self) -> (ModelAlias, T) {
        (self.model, self.output)
    }
}

impl<T> ServiceRequest<T> {
    pub fn new(model: impl Into<String>, input: T) -> Result<Self, ServeError> {
        Ok(Self {
            model: ModelAlias::new(model)?,
            metadata: RequestMetadata::default(),
            input,
        })
    }

    pub fn with_metadata(mut self, metadata: RequestMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    pub(crate) fn into_parts(self) -> (ModelAlias, RequestMetadata, T) {
        (self.model, self.metadata, self.input)
    }
}
