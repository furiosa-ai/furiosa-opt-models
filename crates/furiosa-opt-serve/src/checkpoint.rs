//! Resolved checkpoint sources used by the frontend's model and tokenizer adapters.

use std::{
    fs,
    path::{Path, PathBuf},
};

use hf_hub::HFClient;

use crate::ServeError;
use furiosa_opt_engine::Checkpoint;

/// A Hugging Face commit SHA accepted as an immutable model revision.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CheckpointRevision(String);

impl CheckpointRevision {
    /// Parse one full 40-character hexadecimal commit SHA.
    pub fn parse(value: impl AsRef<str>) -> Result<Self, ServeError> {
        let value = value.as_ref();
        if value.len() != 40 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(ServeError::Config(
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
}

impl CheckpointSnapshot {
    /// Resolve one local directory or `owner/name` Hub model at a pinned commit.
    pub fn resolve(
        location: impl AsRef<Path>,
        revision: Option<CheckpointRevision>,
    ) -> Result<Self, ServeError> {
        let local_path = location.as_ref();
        let location_label = local_path.to_string_lossy();
        match fs::metadata(&local_path) {
            Ok(metadata) => {
                if !metadata.is_dir() {
                    return Err(ServeError::Config(format!(
                        "checkpoint path {location_label:?} is not a directory"
                    )));
                }
                if revision.is_some() {
                    return Err(ServeError::Config(
                        "revision is valid only for a Hugging Face Hub checkpoint".into(),
                    ));
                }
                let path = fs::canonicalize(&local_path)?;
                let identity = format!("file://{}", path.display());
                Ok(Self { path, identity })
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Self::resolve_hub(&location_label, revision)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Open the resolved files as an opt-models checkpoint.
    pub fn open(&self) -> Result<Checkpoint, ServeError> {
        Checkpoint::new(&self.path, None).map_err(ServeError::Io)
    }

    /// Return the canonical identity used to isolate model-specific caches.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub(crate) fn path(&self) -> &std::path::Path {
        &self.path
    }

    fn resolve_hub(
        location: &str,
        revision: Option<CheckpointRevision>,
    ) -> Result<Self, ServeError> {
        let mut parts = location.split('/');
        let owner = parts.next().unwrap_or_default();
        let name = parts.next().unwrap_or_default();
        if owner.is_empty() || name.is_empty() || parts.next().is_some() {
            return Err(ServeError::Config(format!(
                "checkpoint {location:?} is not a local directory or owner/name Hub ID"
            )));
        }
        let revision = revision.ok_or_else(|| {
            ServeError::Config(format!(
                "Hub checkpoint {location:?} requires a pinned 40-character commit SHA"
            ))
        })?;
        let client = HFClient::new().map_err(|error| {
            ServeError::ModelUnavailable(format!("create Hugging Face Hub client: {error}"))
        })?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|error| {
                ServeError::ModelUnavailable(format!(
                    "create Hugging Face Hub download runtime: {error}"
                ))
            })?;
        let path = runtime
            .block_on(async {
                client
                    .model(owner, name)
                    .snapshot_download()
                    .revision(revision.as_str().to_owned())
                    .send()
                    .await
            })
            .map_err(|error| {
                ServeError::ModelUnavailable(format!(
                    "resolve Hub checkpoint {location:?} at {}: {error}",
                    revision.as_str()
                ))
            })?;
        let identity = format!("hf://{location}@{}", revision.as_str());
        Ok(Self { path, identity })
    }
}
