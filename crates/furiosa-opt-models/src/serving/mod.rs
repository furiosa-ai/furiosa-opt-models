//! Contracts that let different inference frontends expose consistent serving signals.
//!
//! This module owns the shared meaning of queue, running-request, reserved-token, and KV-cache
//! utilization telemetry. It does not choose replicas, assign NPU resources, define a transport,
//! or publish prefix/block locality events. Serving backends and framework adapters provide those
//! signals to their own metrics and routing integrations.

pub mod replica_load;
