//! Queue, token, and KV-cache load semantics exported by furiosa-opt-serve.

pub(crate) const REPLICA_QUEUED_REQUESTS_METRIC: &str = "furiosa_opt_serve_num_requests_waiting";
pub(crate) const REPLICA_RUNNING_REQUESTS_METRIC: &str = "furiosa_opt_serve_num_requests_running";
pub(crate) const REPLICA_RESERVED_TOKENS_METRIC: &str = "furiosa_opt_serve_num_tokens_reserved";
pub(crate) const KV_CACHE_BLOCKS_CAPACITY_METRIC: &str =
    "furiosa_opt_serve_kv_cache_blocks_capacity";
pub(crate) const KV_CACHE_BLOCKS_RESIDENT_METRIC: &str =
    "furiosa_opt_serve_kv_cache_blocks_resident";
pub(crate) const KV_CACHE_USAGE_RATIO_METRIC: &str = "furiosa_opt_serve_kv_cache_usage_ratio";
pub(crate) const KV_CACHE_BLOCK_SIZE_TOKENS_METRIC: &str =
    "furiosa_opt_serve_kv_cache_block_size_tokens";

/// Prometheus HELP text for [`REPLICA_QUEUED_REQUESTS_METRIC`].
pub(crate) const REPLICA_QUEUED_REQUESTS_HELP: &str =
    "Generation requests waiting for admission to the continuous-batching scheduler.";
/// Prometheus HELP text for [`REPLICA_RUNNING_REQUESTS_METRIC`].
pub(crate) const REPLICA_RUNNING_REQUESTS_HELP: &str =
    "Generation requests admitted to the continuous-batching scheduler.";
/// Prometheus HELP text for [`REPLICA_RESERVED_TOKENS_METRIC`].
pub(crate) const REPLICA_RESERVED_TOKENS_HELP: &str =
    "Prompt and generated tokens currently held by live replica load leases.";
/// Prometheus HELP text for [`KV_CACHE_BLOCKS_CAPACITY_METRIC`].
pub(crate) const KV_CACHE_BLOCKS_CAPACITY_HELP: &str = "Total KV-cache block capacity.";
/// Prometheus HELP text for [`KV_CACHE_BLOCKS_RESIDENT_METRIC`].
pub(crate) const KV_CACHE_BLOCKS_RESIDENT_HELP: &str = "Resident KV-cache blocks.";
/// Prometheus HELP text for [`KV_CACHE_USAGE_RATIO_METRIC`].
pub(crate) const KV_CACHE_USAGE_RATIO_HELP: &str =
    "Resident KV-cache blocks divided by total block capacity, in the range 0 to 1.";
/// Prometheus HELP text for [`KV_CACHE_BLOCK_SIZE_TOKENS_METRIC`].
pub(crate) const KV_CACHE_BLOCK_SIZE_TOKENS_HELP: &str =
    "Native prefix cache token quantum used by the llm-d event publisher.";

/// Queue and token pressure for one model and data-parallel group.
///
/// `reserved_tokens` remains unset until the scheduler reports a live reservation; the exporter
/// represents an unset value as zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ReplicaLoad {
    /// Generation requests waiting for continuous-batching admission.
    pub(crate) queued_requests: u64,
    /// Generation requests admitted to the continuous-batching scheduler.
    pub(crate) running_requests: u64,
    /// Prompt and generated tokens held by active requests.
    pub(crate) reserved_tokens: Option<u64>,
}

impl ReplicaLoad {
    /// Build a load snapshot with values in the documented metric units.
    pub(crate) const fn new(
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
pub(crate) fn kv_cache_usage_ratio(resident_blocks: u64, capacity_blocks: u64) -> Option<f64> {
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
