//! Why a kernel's host-side preparation refused its input or failed on the device.

use std::{borrow::Cow, collections::TryReserveError, fmt, io};

/// Why a layout, a launch plan or an upload was refused or failed.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// The caller asked for a size, range or layout the kernel cannot take.
    Invalid(Cow<'static, str>),
    /// The request is well formed, but no kernel implements it.
    Unsupported(String),
    /// The host could not reserve the memory for a request.
    OutOfMemory(TryReserveError),
    /// The device or its runtime failed.
    Device(furiosa_opt_std::Error),
}

impl Error {
    pub(crate) fn invalid(reason: impl Into<Cow<'static, str>>) -> Self {
        Self::Invalid(reason.into())
    }

    /// The same failure as an [`io::Error`] of the matching kind, its device source unwrapped.
    pub(crate) fn into_io(self) -> io::Error {
        match self {
            Self::Invalid(reason) => io::Error::new(io::ErrorKind::InvalidInput, reason),
            Self::Unsupported(reason) => io::Error::new(io::ErrorKind::Unsupported, reason),
            Self::OutOfMemory(source) => io::Error::new(io::ErrorKind::OutOfMemory, source),
            Self::Device(source) => io::Error::other(source),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(formatter, "invalid request: {reason}"),
            Self::Unsupported(reason) => write!(formatter, "unsupported: {reason}"),
            Self::OutOfMemory(source) => write!(formatter, "out of memory: {source}"),
            Self::Device(source) => write!(formatter, "device: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OutOfMemory(source) => Some(source),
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
