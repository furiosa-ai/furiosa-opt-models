//! The one error of the crate: a bad checkpoint or input, an unserved request, a device failure,
//! exhausted memory, a broken engine invariant, or a failed operating system call.

use std::collections::BTreeSet;
use std::fmt;
use std::io;

/// Why a load, a transfer or a call fails. Checkpoint variants name checkpoint entries
/// (`config.json:key` for a config value); the device variant names a leaf's tree path, or the
/// part of the engine whose device work failed.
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
    /// The device refused or failed an allocation, a transfer or a launch of `path`.
    Device {
        path: String,
        source: furiosa_opt_std::Error,
    },
    /// The caller passed an invalid shape, index, range, or option.
    InvalidInput(String),
    /// Host memory ran out, or a request exceeds its allocation budget.
    OutOfMemory(String),
    /// The engine broke an invariant of its own, such as an output count or its accounting.
    Internal(String),
    /// The operating system failed a file or another call.
    Io(io::Error),
}

/// Unwraps a device failure that an `io::Error` carries, and keeps as `Io` only what the operating
/// system reports: exhausted memory is `OutOfMemory`, and the kind `Other` is `Internal`.
impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        match error.downcast() {
            Ok(source) => Self::Device {
                path: "kernel".into(),
                source,
            },
            Err(error) => match error.kind() {
                io::ErrorKind::OutOfMemory => Self::OutOfMemory(error.to_string()),
                io::ErrorKind::Other => Self::Internal(error.to_string()),
                _ => Self::Io(error),
            },
        }
    }
}

/// A failed transfer or launch awaited outside any named part of the engine.
impl From<furiosa_opt_std::Error> for Error {
    fn from(source: furiosa_opt_std::Error) -> Self {
        Self::Device {
            path: "device".into(),
            source,
        }
    }
}

/// Keeps each cause's class: invalid input, an unserved request, exhausted memory, or a device
/// failure.
impl From<furiosa_opt_kernels::Error> for Error {
    fn from(error: furiosa_opt_kernels::Error) -> Self {
        match error {
            furiosa_opt_kernels::Error::Invalid(reason) => Self::InvalidInput(reason.to_string()),
            furiosa_opt_kernels::Error::Unsupported(reason) => Self::Unsupported {
                name: "kernel".into(),
                reason,
            },
            furiosa_opt_kernels::Error::Device(source) => Self::Device {
                path: "kernel".into(),
                source,
            },
            furiosa_opt_kernels::Error::OutOfMemory(source) => {
                Self::OutOfMemory(source.to_string())
            }
            error => Self::Internal(error.to_string()),
        }
    }
}

impl Error {
    /// Names `path` as the part whose device work failed, for `map_err`.
    pub(crate) fn device(path: &'static str) -> impl FnOnce(furiosa_opt_std::Error) -> Self {
        move |source| Self::Device {
            path: path.into(),
            source,
        }
    }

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
            Self::InvalidInput(reason) | Self::OutOfMemory(reason) | Self::Internal(reason) => {
                formatter.write_str(reason)
            }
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
            | Self::Unsupported { .. }
            | Self::InvalidInput(_)
            | Self::OutOfMemory(_)
            | Self::Internal(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Error;
    use std::io;

    /// `?` on an `io::Error` reports a carried device failure, exhausted memory and an engine
    /// inconsistency as their own variants, and keeps an operating system failure.
    #[test]
    fn classifies_io_errors_by_cause() {
        let carried = io::Error::other(furiosa_opt_std::Error::Poisoned);
        assert!(matches!(
            Error::from(carried),
            Error::Device {
                source: furiosa_opt_std::Error::Poisoned,
                ..
            }
        ));
        let exhausted = Error::from(io::Error::from(io::ErrorKind::OutOfMemory));
        assert!(matches!(exhausted, Error::OutOfMemory(_)));
        let broken = Error::from(io::Error::other("count"));
        assert!(matches!(broken, Error::Internal(reason) if reason == "count"));
        let missing = Error::from(io::Error::from(io::ErrorKind::NotFound));
        assert!(matches!(missing, Error::Io(error) if error.kind() == io::ErrorKind::NotFound));
    }
}
