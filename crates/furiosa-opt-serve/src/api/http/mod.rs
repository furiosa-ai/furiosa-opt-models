//! HTTP listener and routes over the typed serving engine.

mod config;
mod routes;
mod server;

pub use config::HttpServerConfig;
pub use server::HttpServer;

pub(crate) use routes::{
    default_max_tokens, no_cache_response, parse_json, relay_generation_stream,
};
use routes::{encode, health, model_control, native_generate, ready};
pub(crate) use server::{RayRoutingAuth, authorize_ray_routing};
