use std::net::SocketAddr;

use serde::{Deserialize, Serialize, de};

use EngineError;

/// HTTP listener and inbound request settings used by [`crate::serve`].
#[derive(Clone, Debug, Serialize)]
pub struct HttpServerConfig {
    bind: SocketAddr,
    /// Environment variable holding an HTTP Bearer key; never store key material in TOML.
    api_key_env: Option<String>,
    /// Maximum serialized HTTP request body size, independent of typed task-input limits.
    max_request_bytes: usize,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct HttpServerConfigData {
    bind: SocketAddr,
    api_key_env: Option<String>,
    max_request_bytes: usize,
}

impl Default for HttpServerConfigData {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], 8000)),
            api_key_env: None,
            max_request_bytes: 16 * 1024 * 1024,
        }
    }
}

impl<'de> Deserialize<'de> for HttpServerConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let data = HttpServerConfigData::deserialize(deserializer)?;
        Self::new(data.bind, data.api_key_env, data.max_request_bytes).map_err(de::Error::custom)
    }
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self::new(
            SocketAddr::from(([127, 0, 0, 1], 8000)),
            None,
            16 * 1024 * 1024,
        )
        .expect("default HTTP settings are valid")
    }
}

impl HttpServerConfig {
    /// Construct validated listener settings without reading environment variables.
    pub fn new(
        bind: SocketAddr,
        api_key_env: Option<String>,
        max_request_bytes: usize,
    ) -> Result<Self, EngineError> {
        let config = Self {
            bind,
            api_key_env,
            max_request_bytes,
        };
        config.validate_fields()?;
        Ok(config)
    }

    pub fn bind(&self) -> SocketAddr {
        self.bind
    }

    pub fn api_key_env(&self) -> Option<&str> {
        self.api_key_env.as_deref()
    }

    pub fn max_request_bytes(&self) -> usize {
        self.max_request_bytes
    }

    fn validate_fields(&self) -> Result<(), EngineError> {
        if self.max_request_bytes == 0 {
            return Err(EngineError::Config(
                "max_request_bytes must be positive".into(),
            ));
        }
        if let Some(name) = self.api_key_env.as_deref() {
            if name.is_empty() || name.contains('=') || name.contains('\0') {
                return Err(EngineError::Config(
                    "api_key_env must name a valid environment variable".into(),
                ));
            }
        } else if !self.bind.ip().is_loopback() {
            return Err(EngineError::Config(
                "non-loopback bind requires api_key_env".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_settings_validate_without_reading_the_api_key() {
        HttpServerConfig::new(
            HttpServerConfig::default().bind(),
            Some("UNSET_HTTP_API_KEY".into()),
            HttpServerConfig::default().max_request_bytes(),
        )
        .unwrap();
    }

    #[test]
    fn http_body_limit_must_be_positive() {
        assert!(matches!(
            HttpServerConfig::new(HttpServerConfig::default().bind(), None, 0,),
            Err(EngineError::Config(_))
        ));
    }

    #[test]
    fn network_bind_requires_a_valid_api_key_variable_name() {
        let network = "0.0.0.0:8000".parse().unwrap();
        let max_request_bytes = HttpServerConfig::default().max_request_bytes();
        assert!(matches!(
            HttpServerConfig::new(network, None, max_request_bytes),
            Err(EngineError::Config(_))
        ));
        assert!(matches!(
            HttpServerConfig::new(network, Some("BAD=NAME".into()), max_request_bytes),
            Err(EngineError::Config(_))
        ));
        assert!(matches!(
            HttpServerConfig::new(network, Some("BAD\0NAME".into()), max_request_bytes),
            Err(EngineError::Config(_))
        ));
    }

    #[test]
    fn deserialization_cannot_construct_invalid_listener_settings() {
        assert!(
            serde_json::from_value::<HttpServerConfig>(serde_json::json!({
                "bind": "0.0.0.0:8000"
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<HttpServerConfig>(serde_json::json!({
                "max_request_bytes": 0
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<HttpServerConfig>(serde_json::json!({
                "api_key_env": "BAD=NAME"
            }))
            .is_err()
        );
    }
}
