//! Backend-neutral contracts for inference-serving load telemetry.
//!
//! This module owns the shared meaning of queue, running-request, reserved-token, and KV-cache
//! utilization telemetry. The `OPT_SERVE_*` names describe the series emitted by `opt-serve`;
//! other frontends keep their own metric names and map them to these shared meanings. This module
//! does not choose replicas, assign NPU resources, define a transport, or publish prefix/block
//! locality events.

pub mod replica_load;
