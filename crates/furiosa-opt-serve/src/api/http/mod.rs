//! Route and server facade for the service's HTTP protocols.

mod routes;
mod server;

use routes::{
    classify, embeddings, encode_media, generate_video, health, models, native_generate, ready,
    rerank,
};
pub(crate) use routes::{
    default_max_tokens, no_cache_response, parse_json, relay_generation_stream,
};
pub(crate) use server::{HttpServerConfig, serve, try_prometheus_snapshot};
