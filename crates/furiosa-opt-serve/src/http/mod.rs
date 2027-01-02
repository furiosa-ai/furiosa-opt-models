//! HTTP listener and routes over the typed serving engine.

mod config;
mod routes;
mod server;

pub use config::HttpConfig;
pub use routes::HttpError;
pub use server::serve;

use routes::{encode, model_control, native_generate, ready};
pub(crate) use routes::{no_cache_response, parse_json, relay_generation_stream};
