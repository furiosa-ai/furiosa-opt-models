//! Route and server facade for the service's HTTP protocols.

mod routes;
mod server;

pub(crate) use routes::{
    default_max_tokens, no_cache_response, parse_json, relay_generation_stream,
};
use routes::{encode_media, health, native_generate, ready};
pub(crate) use server::{HttpServerConfig, serve, try_prometheus_snapshot};
