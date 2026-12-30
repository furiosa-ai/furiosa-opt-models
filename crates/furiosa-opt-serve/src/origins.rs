//! Configured remote-media origin policy shared by validation and fetching.

use crate::ServeError;
use reqwest::Url;
use std::collections::HashSet;

pub(crate) fn validate_origins(origins: &[String]) -> Result<(), ServeError> {
    normalize_origins(origins).map(|_| ())
}

pub(crate) fn normalize_origins(origins: &[String]) -> Result<HashSet<String>, ServeError> {
    let mut normalized = HashSet::with_capacity(origins.len());
    for value in origins {
        let url = Url::parse(value)
            .map_err(|_| ServeError::Config(format!("invalid media URL origin {value:?}")))?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.path() != "/"
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(ServeError::Config(format!(
                "media URL origin {value:?} must contain only an HTTP(S) scheme, host, and optional port"
            )));
        }
        let origin = origin(&url)
            .ok_or_else(|| ServeError::Config(format!("invalid media URL origin {value:?}")))?;
        if !normalized.insert(origin) {
            return Err(ServeError::Config(format!(
                "duplicate media URL origin {value:?}"
            )));
        }
    }
    Ok(normalized)
}

pub(crate) fn origin(url: &Url) -> Option<String> {
    matches!(url.scheme(), "http" | "https")
        .then(|| url.origin().ascii_serialization())
        .filter(|value| value != "null")
}
