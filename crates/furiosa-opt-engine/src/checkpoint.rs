//! Resolved checkpoint sources used by the serving engine's model loading and execution.

use std::{
    fs,
    path::{Path, PathBuf},
};

use hf_hub::HFClient;

use crate::EngineError;
use furiosa_opt_models::Checkpoint;

/// A Hugging Face commit SHA accepted as an immutable model revision.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CheckpointRevision(String);

impl CheckpointRevision {
    /// Parse one full 40-character hexadecimal commit SHA.
    pub fn parse(value: impl AsRef<str>) -> Result<Self, EngineError> {
        let value = value.as_ref();
        if value.len() != 40 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(EngineError::Config(
                "Hub checkpoint revision must be a full 40-character commit SHA".into(),
            ));
        }
        Ok(Self(value.to_ascii_lowercase()))
    }

    /// Return the normalized lowercase commit SHA.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One resolved local directory or immutable Hub snapshot used by every replica.
#[derive(Clone)]
pub struct CheckpointSnapshot {
    path: PathBuf,
    identity: String,
    overrides: std::collections::BTreeMap<String, serde_json::Value>,
}

impl CheckpointSnapshot {
    /// Read checkpoint metadata with the same root-config overrides used by model loading.
    pub fn config(&self, name: &str) -> Result<serde_json::Value, EngineError> {
        let mut value = match fs::read(self.path.join(name)) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => serde_json::Value::Null,
            Err(error) => return Err(error.into()),
        };
        if name == "config.json" {
            apply_config_overrides(&mut value, &self.overrides)?;
        }
        Ok(value)
    }
    /// Resolve a local directory or pinned Hub snapshot on the caller's async runtime.
    pub async fn resolve(
        location: impl AsRef<Path>,
        revision: Option<CheckpointRevision>,
    ) -> Result<Self, EngineError> {
        let local_path = location.as_ref().to_path_buf();
        let location_label = local_path.to_string_lossy().into_owned();
        let has_revision = revision.is_some();
        let local = tokio::task::spawn_blocking(move || match fs::metadata(&local_path) {
            Ok(metadata) => {
                if !metadata.is_dir() {
                    return Err(EngineError::Config(format!(
                        "checkpoint path {:?} is not a directory",
                        local_path.to_string_lossy()
                    )));
                }
                if has_revision {
                    return Err(EngineError::Config(
                        "revision is valid only for a Hugging Face Hub checkpoint".into(),
                    ));
                }
                let path = fs::canonicalize(&local_path)?;
                let identity = format!("file://{}", path.display());
                Ok(Some(Self {
                    path,
                    identity,
                    overrides: Default::default(),
                }))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        })
        .await
        .map_err(|error| EngineError::Internal(format!("checkpoint resolution task: {error}")))??;
        match local {
            Some(snapshot) => Ok(snapshot),
            None => Self::resolve_hub(&location_label, revision).await,
        }
    }

    /// Open the resolved files as an opt-models checkpoint.
    pub fn open(&self) -> Result<Checkpoint, EngineError> {
        let mut checkpoint = Checkpoint::open(&self.path)?;
        if !self.overrides.is_empty() {
            let config = checkpoint.configs.get_mut("config.json").ok_or_else(|| {
                EngineError::Config("HF overrides require an object config.json".into())
            })?;
            apply_config_overrides(config, &self.overrides)?;
        }
        Ok(checkpoint)
    }

    pub fn with_overrides(
        mut self,
        overrides: &std::collections::BTreeMap<String, serde_json::Value>,
    ) -> Self {
        self.overrides = overrides.clone();
        self
    }

    /// Return the canonical identity used to isolate model-specific caches.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Return the resolved local checkpoint directory for loading server-owned artifacts.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    async fn resolve_hub(
        location: &str,
        revision: Option<CheckpointRevision>,
    ) -> Result<Self, EngineError> {
        let mut parts = location.split('/');
        let owner = parts.next().unwrap_or_default();
        let name = parts.next().unwrap_or_default();
        if owner.is_empty() || name.is_empty() || parts.next().is_some() {
            return Err(EngineError::Config(format!(
                "checkpoint {location:?} is not a local directory or owner/name Hub ID"
            )));
        }
        let revision = revision.ok_or_else(|| {
            EngineError::Config(format!(
                "Hub checkpoint {location:?} requires a pinned 40-character commit SHA"
            ))
        })?;
        let client = HFClient::new().map_err(|error| {
            EngineError::ModelUnavailable(format!("create Hugging Face Hub client: {error}"))
        })?;
        let path = client
            .model(owner, name)
            .snapshot_download()
            .revision(revision.as_str().to_owned())
            .send()
            .await
            .map_err(|error| {
                EngineError::ModelUnavailable(format!(
                    "resolve Hub checkpoint {location:?} at {}: {error}",
                    revision.as_str()
                ))
            })?;
        let identity = format!("hf://{location}@{}", revision.as_str());
        Ok(Self {
            path,
            identity,
            overrides: Default::default(),
        })
    }
}

fn apply_config_overrides(
    config: &mut serde_json::Value,
    overrides: &std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<(), EngineError> {
    if overrides.is_empty() {
        return Ok(());
    }
    let object = config
        .as_object_mut()
        .ok_or_else(|| EngineError::Config("HF overrides require an object config.json".into()))?;
    object.extend(
        overrides
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn local_resolution_and_invalid_hub_sources_use_the_current_runtime() {
        let directory = tempfile::tempdir().unwrap();
        let snapshot = CheckpointSnapshot::resolve(directory.path(), None)
            .await
            .unwrap();
        assert_eq!(snapshot.path(), fs::canonicalize(directory.path()).unwrap());
        assert!(snapshot.identity().starts_with("file://"));
        assert!(matches!(
            CheckpointSnapshot::resolve(
                directory.path(),
                Some(
                    CheckpointRevision::parse("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap()
                )
            )
            .await,
            Err(EngineError::Config(_))
        ));
        assert!(
            matches!(CheckpointSnapshot::resolve("owner/model", None).await, Err(EngineError::Config(message)) if message.contains("pinned"))
        );
        assert!(matches!(
            CheckpointSnapshot::resolve("invalid/hub/identifier", None).await,
            Err(EngineError::Config(_))
        ));
    }
}
