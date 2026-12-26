//! The one error of the crate: a checkpoint that does not parse, a leaf that does not transfer,
//! or a file or call that fails.

use std::collections::BTreeSet;
use std::fmt;
use std::io;

/// Why a load, a transfer or a call fails. Checkpoint variants name checkpoint entries
/// (`config.json:key` for a config value); the device variant names the leaf's tree path.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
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
    /// A file, a transfer or a call failed; the kind tells invalid input from unserved requests.
    Io(io::Error),
}

impl From<io::Error> for Error {
    fn from(source: io::Error) -> Self {
        Self::Io(source)
    }
}

/// Keeps each cause's class: invalid input, an unserved request, or a device failure.
impl From<furiosa_opt_kernels::Error> for Error {
    fn from(error: furiosa_opt_kernels::Error) -> Self {
        match error {
            furiosa_opt_kernels::Error::Invalid(reason) => {
                Self::Io(io::Error::new(io::ErrorKind::InvalidInput, reason))
            }
            furiosa_opt_kernels::Error::Unsupported(reason) => {
                Self::Io(io::Error::new(io::ErrorKind::Unsupported, reason))
            }
            furiosa_opt_kernels::Error::Device(source) => Self::Device {
                path: "kernel".into(),
                source,
            },
            error => Self::Io(io::Error::other(error)),
        }
    }
}

impl Error {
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

impl fmt::Display for Error {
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
            Self::Io(source) => fmt::Display::fmt(source, formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Device { source, .. } => Some(source),
            Self::Io(source) => Some(source),
            Self::Missing(_)
            | Self::Unexpected(_)
            | Self::InvalidData { .. }
            | Self::Unsupported { .. } => None,
        }
    }
}
