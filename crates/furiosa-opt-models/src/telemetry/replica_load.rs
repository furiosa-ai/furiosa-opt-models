//! Shared queue, token, and KV-capacity semantics with canonical opt-serve metric names.

/// `opt-serve` Prometheus metric names owned by the shared serving contract.
pub const OPT_SERVE_REPLICA_QUEUED_REQUESTS_METRIC: &str = "opt_serve_replica_queued_requests";
pub const OPT_SERVE_REPLICA_RUNNING_REQUESTS_METRIC: &str = "opt_serve_replica_running_requests";
pub const OPT_SERVE_REPLICA_RESERVED_TOKENS_METRIC: &str = "opt_serve_replica_reserved_tokens";
pub const OPT_SERVE_KV_CACHE_BLOCKS_CAPACITY_METRIC: &str = "opt_serve_kv_cache_blocks_capacity";
pub const OPT_SERVE_KV_CACHE_BLOCKS_RESIDENT_METRIC: &str = "opt_serve_kv_cache_blocks_resident";
pub const OPT_SERVE_KV_CACHE_USAGE_RATIO_METRIC: &str = "opt_serve_kv_cache_usage_ratio";

/// Prometheus HELP text for [`OPT_SERVE_REPLICA_QUEUED_REQUESTS_METRIC`].
pub const OPT_SERVE_REPLICA_QUEUED_REQUESTS_HELP: &str =
    "Generation requests waiting for admission to the continuous-batching scheduler.";
/// Prometheus HELP text for [`OPT_SERVE_REPLICA_RUNNING_REQUESTS_METRIC`].
pub const OPT_SERVE_REPLICA_RUNNING_REQUESTS_HELP: &str =
    "Generation requests admitted to the continuous-batching scheduler.";
/// Prometheus HELP text for [`OPT_SERVE_REPLICA_RESERVED_TOKENS_METRIC`].
pub const OPT_SERVE_REPLICA_RESERVED_TOKENS_HELP: &str =
    "Prompt and generated tokens currently held by live replica load leases.";
/// Prometheus HELP text for [`OPT_SERVE_KV_CACHE_BLOCKS_CAPACITY_METRIC`].
pub const OPT_SERVE_KV_CACHE_BLOCKS_CAPACITY_HELP: &str = "Total KV-cache block capacity.";
/// Prometheus HELP text for [`OPT_SERVE_KV_CACHE_BLOCKS_RESIDENT_METRIC`].
pub const OPT_SERVE_KV_CACHE_BLOCKS_RESIDENT_HELP: &str = "Resident KV-cache blocks.";
/// Prometheus HELP text for [`OPT_SERVE_KV_CACHE_USAGE_RATIO_METRIC`].
pub const OPT_SERVE_KV_CACHE_USAGE_RATIO_HELP: &str =
    "Resident KV-cache blocks divided by total block capacity, in the range 0 to 1.";

/// Queue and token pressure for one model and data-parallel group.
///
/// `reserved_tokens` is absent when a frontend does not export a token-reservation signal.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReplicaLoad {
    /// Generation requests waiting for continuous-batching admission.
    pub queued_requests: u64,
    /// Generation requests admitted to the continuous-batching scheduler.
    pub running_requests: u64,
    /// Prompt and generated tokens held by active requests.
    pub reserved_tokens: Option<u64>,
}

impl ReplicaLoad {
    /// Build a load snapshot with values in the documented metric units.
    pub const fn new(
        queued_requests: u64,
        running_requests: u64,
        reserved_tokens: Option<u64>,
    ) -> Self {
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
    fn load_keeps_request_counts_and_token_pressure_distinct() {
        assert_eq!(
            ReplicaLoad::new(2, 3, Some(2048)),
            ReplicaLoad {
                queued_requests: 2,
                running_requests: 3,
                reserved_tokens: Some(2048),
            }
        );
    }
}
