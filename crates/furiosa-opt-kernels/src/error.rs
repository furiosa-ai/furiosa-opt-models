//! Why a kernel's host-side preparation refused its input or failed on the device.

use std::{fmt, io};

/// Why a layout, a launch plan or an upload was refused or failed.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// The caller asked for a size, range or layout the kernel cannot take.
    Invalid(&'static str),
    /// The request is well formed, but no kernel implements it.
    Unsupported(String),
    /// The device or its runtime failed.
    Device(furiosa_opt_std::Error),
}

impl Error {
    /// The same failure as an [`io::Error`] of the matching kind, its device source unwrapped.
    pub(crate) fn into_io(self) -> io::Error {
        match self {
            Self::Invalid(reason) => io::Error::new(io::ErrorKind::InvalidInput, reason),
            Self::Unsupported(reason) => io::Error::new(io::ErrorKind::Unsupported, reason),
            Self::Device(source) => io::Error::other(source),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(formatter, "invalid request: {reason}"),
            Self::Unsupported(reason) => write!(formatter, "unsupported: {reason}"),
            Self::Device(source) => write!(formatter, "device: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Device(source) => Some(source),
            Self::Invalid(_) | Self::Unsupported(_) => None,
        }
    }
}

impl From<furiosa_opt_std::Error> for Error {
    fn from(source: furiosa_opt_std::Error) -> Self {
        Self::Device(source)
    }
}
