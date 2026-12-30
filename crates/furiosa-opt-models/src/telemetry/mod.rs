//! Backend-neutral contracts for inference-serving load telemetry.
//!
//! This module owns the shared meaning of queue, running-request, reserved-token, and KV-cache
//! utilization telemetry and names its canonical exported series. Other frontends may keep their
//! native metrics and map them to these shared meanings. This module does not choose replicas,
//! assign NPU resources, define a transport, or publish prefix/block locality events.

pub mod replica_load;
