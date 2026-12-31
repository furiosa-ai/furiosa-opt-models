use std::net::SocketAddr;

use serde::{Deserialize, Serialize};

use crate::ServeError;

/// Listener, authentication, and body limits owned by [`crate::HttpServer`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct HttpServerConfig {
    pub bind: SocketAddr,
    /// Environment variable holding an HTTP Bearer key; never store key material in TOML.
    pub api_key_env: Option<String>,
    /// Separate key required for the trusted Ray routing envelope on Chat Completions.
    pub ray_routing_api_key_env: Option<String>,
    /// Maximum serialized HTTP request body size, independent of typed task-input limits.
    pub max_request_bytes: usize,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], 8000)),
            api_key_env: None,
            ray_routing_api_key_env: None,
            max_request_bytes: 16 * 1024 * 1024,
        }
    }
}

impl HttpServerConfig {
    /// Validate HTTP configuration before loading models or binding a listener.
    pub fn validate(&self) -> Result<(), ServeError> {
        self.validate_and_read_api_key().map(|_| ())
    }

    /// Validate HTTP settings and read the configured authentication key.
    pub(super) fn validate_and_read_api_key(&self) -> Result<Option<String>, ServeError> {
        if self.max_request_bytes == 0 {
            return Err(ServeError::Config(
                "max_request_bytes must be positive".into(),
            ));
        }
        let Some(name) = self.api_key_env.as_deref() else {
            if !self.bind.ip().is_loopback() {
                return Err(ServeError::Config(
                    "non-loopback bind requires api_key_env".into(),
                ));
            }
            return Ok(None);
        };
        if name.is_empty() || name.contains('=') {
            return Err(ServeError::Config(
                "api_key_env must name a valid environment variable".into(),
            ));
        }
        read_api_key(name).map(Some)
    }
}

pub(super) fn read_api_key(name: &str) -> Result<String, ServeError> {
    if name.is_empty() || name.contains('=') {
        return Err(ServeError::Config(
            "api_key_env must name a valid environment variable".into(),
        ));
    }
    let key = std::env::var(name).map_err(|_| {
        ServeError::Config(format!("API-key environment variable {name:?} is not set"))
    })?;
    if key.is_empty() || key.bytes().any(|byte| !(0x21..=0x7e).contains(&byte)) {
        return Err(ServeError::Config(
            "API key must contain visible ASCII characters only".into(),
        ));
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_body_limit_must_be_positive() {
        let config = HttpServerConfig::default();
        config.validate().unwrap();
        assert!(matches!(
            HttpServerConfig {
                max_request_bytes: 0,
                ..config
            }
            .validate(),
            Err(ServeError::Config(_))
        ));
    }

    #[test]
    fn ray_routing_key_is_optional_and_configured_by_environment_name() {
        assert!(HttpServerConfig::default()
            .ray_routing_api_key_env
            .is_none());

        let configured: HttpServerConfig =
            toml::from_str("ray_routing_api_key_env = 'RAY_ROUTING_SECRET'").unwrap();
        assert_eq!(
            configured.ray_routing_api_key_env.as_deref(),
            Some("RAY_ROUTING_SECRET")
        );
    }
}
