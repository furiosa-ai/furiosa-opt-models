//! Errors reported when parsing a checkpoint or transferring leaves between memory spaces.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

/// Why a tree does not load. Checkpoint variants name checkpoint entries (`config.json:key` for a
/// config value); the device variant names the tree path of the leaf that failed.
#[derive(Debug)]
pub enum LoadError {
    /// Every name the tree reads that the checkpoint lacks.
    Missing(Vec<String>),
    /// Every name the checkpoint holds that no rule read and no `ignore` prefix covers.
    Unexpected(Vec<String>),
    InvalidData {
        name: String,
        reason: String,
    },
    Unsupported {
        name: String,
        reason: String,
    },
    /// The device refused or failed the transfer of the leaf at `path`.
    Device {
        path: String,
        source: furiosa_opt_std::Error,
    },
}

impl LoadError {
    /// `Missing` of `names`, each once, in the order they were first missed.
    pub fn missing(names: impl IntoIterator<Item = String>) -> Self {
        let mut seen = BTreeSet::new();
        Self::Missing(
            names
                .into_iter()
                .filter(|name| seen.insert(name.clone()))
                .collect(),
        )
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(names) => write!(
                formatter,
                "missing from the checkpoint: {}",
                names.join(", ")
            ),
            Self::Unexpected(names) => write!(formatter, "read by no rule: {}", names.join(", ")),
            Self::InvalidData { name, reason } => write!(formatter, "{name}: {reason}"),
            Self::Unsupported { name, reason } => {
                write!(formatter, "{name}: unsupported, {reason}")
            }
            Self::Device { path, source } => write!(formatter, "{path}: {source}"),
        }
    }
}

impl Error for LoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Device { source, .. } => Some(source),
            Self::Missing(_)
            | Self::Unexpected(_)
            | Self::InvalidData { .. }
            | Self::Unsupported { .. } => None,
        }
    }
}
