//! Stable per-replica load and KV-cache telemetry for external routers.
//!
//! Queue and request gauges describe the serving frontend's continuous-batching scheduler. The
//! reserved-token gauge is the live token pressure held by its routing leases. KV-cache usage is a
//! capacity ratio; prefix-hit counters are a separate signal and do not describe cache contents.

/// Prometheus gauge names consumed by external replica routers.
pub const QUEUED_REQUESTS_METRIC: &str = "opt_serve_routing_queued_requests";
pub const RUNNING_REQUESTS_METRIC: &str = "opt_serve_routing_running_requests";
pub const RESERVED_TOKENS_METRIC: &str = "opt_serve_routing_reserved_tokens";
pub const KV_CACHE_USAGE_RATIO_METRIC: &str = "opt_serve_kv_cache_usage_ratio";

/// Prometheus HELP text for [`QUEUED_REQUESTS_METRIC`].
pub const QUEUED_REQUESTS_HELP: &str =
    "Generation requests waiting for admission to the continuous-batching scheduler.";
/// Prometheus HELP text for [`RUNNING_REQUESTS_METRIC`].
pub const RUNNING_REQUESTS_HELP: &str =
    "Generation requests admitted to the continuous-batching scheduler.";
/// Prometheus HELP text for [`RESERVED_TOKENS_METRIC`].
pub const RESERVED_TOKENS_HELP: &str =
    "Prompt and generated tokens currently held by live replica-routing leases.";
/// Prometheus HELP text for [`KV_CACHE_USAGE_RATIO_METRIC`].
pub const KV_CACHE_USAGE_RATIO_HELP: &str =
    "Resident KV-cache blocks divided by total KV-cache block capacity, in the range 0 to 1.";

/// One replica's current scheduler and routing load.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RoutingLoad {
    /// Generation requests waiting for continuous-batching admission.
    pub queued_requests: u64,
    /// Generation requests admitted to the continuous-batching scheduler.
    pub running_requests: u64,
    /// Prompt and generated tokens held by live routing leases.
    pub reserved_tokens: u64,
}

impl RoutingLoad {
    /// Build a snapshot using the units documented by the corresponding metric names.
    pub const fn new(queued_requests: u64, running_requests: u64, reserved_tokens: u64) -> Self {
        Self {
            queued_requests,
            running_requests,
            reserved_tokens,
        }
    }
}

/// Return resident KV blocks as a fraction of configured capacity.
///
/// A zero-capacity cache has no meaningful utilization and returns `None`.
pub fn kv_cache_usage_ratio(resident_blocks: u64, capacity_blocks: u64) -> Option<f64> {
    (capacity_blocks > 0).then(|| resident_blocks as f64 / capacity_blocks as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_usage_is_a_capacity_ratio_and_undefined_without_capacity() {
        assert_eq!(kv_cache_usage_ratio(3, 8), Some(0.375));
        assert_eq!(kv_cache_usage_ratio(0, 8), Some(0.0));
        assert_eq!(kv_cache_usage_ratio(0, 0), None);
    }

    #[test]
    fn routing_load_keeps_request_counts_and_token_pressure_distinct() {
        assert_eq!(
            RoutingLoad::new(2, 3, 2048),
            RoutingLoad {
                queued_requests: 2,
                running_requests: 3,
                reserved_tokens: 2048,
            }
        );
    }
}
