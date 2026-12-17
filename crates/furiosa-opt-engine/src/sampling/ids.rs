use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};

use super::error::SamplingError;

/// Opaque request key shared with frontend sampling adapters.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct RequestId(String);

impl RequestId {
    #[must_use]
    pub fn new() -> Self {
        Self(uuid::Uuid::new_v4().to_string())
    }

    /// Parse a caller-provided request key.
    pub fn parse(value: impl Into<String>) -> Result<Self, SamplingError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(SamplingError::InvalidRequest(
                "request ID must not be empty".into(),
            ));
        }
        Ok(Self(value))
    }

    /// Return the opaque request key without exposing its storage.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for RequestId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(value).map_err(serde::de::Error::custom)
    }
}

impl Default for RequestId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
