use std::{collections::HashSet, sync::Arc, time::Duration};

use futures_util::StreamExt;
use reqwest::{Client, StatusCode, Url, header};
use tokio::sync::Semaphore;

use crate::{error::ServeError, request::MediaInput};

const MAX_REDIRECTS: usize = 3;
const MEDIA_FETCH_TIMEOUT: Duration = Duration::from_secs(15);

/// Fetches remote chat media only from the origins configured for one model alias.
#[derive(Clone)]
pub(crate) struct MediaUrlFetcher {
    client: Client,
    allowed_origins: Arc<HashSet<String>>,
    slots: Arc<Semaphore>,
}

impl MediaUrlFetcher {
    pub(crate) fn new(origins: &[String], slots: Arc<Semaphore>) -> Result<Self, ServeError> {
        let allowed_origins = normalize_origins(origins)?;
        let redirect_origins = allowed_origins.clone();
        let client = Client::builder()
            .timeout(MEDIA_FETCH_TIMEOUT)
            .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                if attempt.previous().len() < MAX_REDIRECTS
                    && is_allowed_url(attempt.url(), &redirect_origins)
                {
                    attempt.follow()
                } else {
                    attempt.stop()
                }
            }))
            .build()
            .map_err(|_| ServeError::Config("failed to construct the media URL client".into()))?;

        Ok(Self {
            client,
            allowed_origins: Arc::new(allowed_origins),
            slots,
        })
    }

    pub(crate) async fn fetch(
        &self,
        raw_url: &str,
        expected_mime_prefix: &str,
        max_bytes: usize,
    ) -> Result<MediaInput, ServeError> {
        let url = Url::parse(raw_url)
            .map_err(|_| ServeError::InvalidRequest("remote media URL is malformed".into()))?;
        if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
            return Err(ServeError::InvalidRequest(
                "remote media URL must not contain credentials or a fragment".into(),
            ));
        }
        let request_origin = origin(&url).ok_or_else(|| {
            ServeError::Unsupported("remote media URL must use HTTP or HTTPS".into())
        })?;
        if !self.allowed_origins.contains(&request_origin) {
            return Err(ServeError::Unsupported(
                "remote media URL origin is not allowed for the configured model".into(),
            ));
        }

        let _permit =
            self.slots.clone().acquire_owned().await.map_err(|_| {
                ServeError::ModelUnavailable("media fetcher is shutting down".into())
            })?;
        let response = self
            .client
            .get(url)
            .header(header::ACCEPT_ENCODING, "identity")
            .send()
            .await
            .map_err(|error| {
                if error.is_timeout() {
                    ServeError::Timeout
                } else {
                    ServeError::MediaSource("remote media request failed".into())
                }
            })?;
        if response.status() != StatusCode::OK {
            return Err(ServeError::MediaSource(format!(
                "remote media server returned HTTP {}",
                response.status().as_u16()
            )));
        }
        if response
            .headers()
            .get(header::CONTENT_ENCODING)
            .is_some_and(|value| {
                !value
                    .to_str()
                    .is_ok_and(|encoding| encoding.eq_ignore_ascii_case("identity"))
            })
        {
            return Err(ServeError::Unsupported(
                "compressed HTTP media responses are unsupported".into(),
            ));
        }
        let mime_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .filter(|value| {
                value.split_once('/').is_some_and(|(modality, subtype)| {
                    modality == expected_mime_prefix && !subtype.is_empty()
                })
            })
            .ok_or_else(|| {
                ServeError::Unsupported(format!(
                    "remote media response must have a {expected_mime_prefix} MIME type"
                ))
            })?;
        if response
            .content_length()
            .is_some_and(|length| length > max_bytes as u64)
        {
            return Err(ServeError::RequestTooLarge(format!(
                "remote media response exceeds configured max_media_bytes {max_bytes}"
            )));
        }

        let mut bytes = Vec::new();
        let mut body = response.bytes_stream();
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|error| {
                if error.is_timeout() {
                    ServeError::Timeout
                } else {
                    ServeError::MediaSource("remote media response body could not be read".into())
                }
            })?;
            let new_len = bytes.len().checked_add(chunk.len()).ok_or_else(|| {
                ServeError::RequestTooLarge("remote media response size overflowed".into())
            })?;
            if new_len > max_bytes {
                return Err(ServeError::RequestTooLarge(format!(
                    "remote media response exceeds configured max_media_bytes {max_bytes}"
                )));
            }
            bytes.extend_from_slice(&chunk);
        }
        if bytes.is_empty() {
            return Err(ServeError::MediaSource(
                "remote media response body is empty".into(),
            ));
        }
        Ok(MediaInput { bytes, mime_type })
    }
}

pub(crate) fn validate_origins(origins: &[String]) -> Result<(), ServeError> {
    normalize_origins(origins).map(|_| ())
}

fn normalize_origins(origins: &[String]) -> Result<HashSet<String>, ServeError> {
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

fn origin(url: &Url) -> Option<String> {
    matches!(url.scheme(), "http" | "https")
        .then(|| url.origin().ascii_serialization())
        .filter(|value| value != "null")
}

fn is_allowed_url(url: &Url, allowed_origins: &HashSet<String>) -> bool {
    url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
        && origin(url).is_some_and(|value| allowed_origins.contains(&value))
}

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, sync::Arc};

    use axum::{
        Router,
        body::Body,
        http::{Response, header},
        routing::get,
    };
    use bytes::Bytes;
    use futures_util::stream;
    use tokio::{net::TcpListener, sync::Semaphore, task::JoinHandle};

    use super::*;

    #[test]
    fn origins_are_normalized_and_restricted_to_origins() {
        let origins = vec!["https://MEDIA.example.com:443/".to_owned()];
        let normalized = normalize_origins(&origins).unwrap();
        assert!(normalized.contains("https://media.example.com"));

        for invalid in [
            "ftp://media.example.com",
            "https://user@media.example.com",
            "https://media.example.com/path",
            "https://media.example.com?token=secret",
        ] {
            assert!(
                normalize_origins(&[invalid.to_owned()]).is_err(),
                "{invalid}"
            );
        }
    }

    #[tokio::test]
    async fn fetch_rejects_origins_outside_model_allowlist_before_network_io() {
        let fetcher = MediaUrlFetcher::new(
            &["https://media.example.com".to_owned()],
            Arc::new(Semaphore::new(1)),
        )
        .unwrap();
        let result = fetcher
            .fetch("https://other.example.com/image.png", "image", 16)
            .await;
        assert!(matches!(result, Err(ServeError::Unsupported(_))));
    }

    async fn serve_chunked_image(bytes: &'static [u8]) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/image.png",
            get(move || async move {
                Response::builder()
                    .header(header::CONTENT_TYPE, "image/png")
                    .body(Body::from_stream(stream::iter([Ok::<_, Infallible>(
                        Bytes::from_static(bytes),
                    )])))
                    .unwrap()
            }),
        );
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{address}"), task)
    }

    #[tokio::test]
    async fn fetch_reads_allowlisted_bytes_and_caps_chunked_responses() {
        let (origin, server) = serve_chunked_image(&[1, 2, 3, 4]).await;
        let fetcher =
            MediaUrlFetcher::new(std::slice::from_ref(&origin), Arc::new(Semaphore::new(1)))
                .unwrap();

        let media = fetcher
            .fetch(&format!("{origin}/image.png"), "image", 4)
            .await
            .unwrap();
        assert_eq!(media.bytes, [1, 2, 3, 4]);
        assert_eq!(media.mime_type, "image/png");
        server.abort();

        let (origin, server) = serve_chunked_image(&[1, 2, 3, 4]).await;
        let fetcher =
            MediaUrlFetcher::new(std::slice::from_ref(&origin), Arc::new(Semaphore::new(1)))
                .unwrap();
        let result = fetcher
            .fetch(&format!("{origin}/image.png"), "image", 3)
            .await;
        assert!(matches!(result, Err(ServeError::RequestTooLarge(_))));
        server.abort();
    }
}
