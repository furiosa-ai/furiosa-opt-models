"""Optional Ray Serve replica-load routing for Furiosa model servers."""

from .metrics import (
    OPT_SERVE_PROFILE,
    SGLANG_LOADS_PROFILE,
    VLLM_PROFILE,
    MetricProfile,
    ReplicaMetrics,
    parse_replica_metrics,
)
from .request_router import ReplicaMetricsRequestRouter, StaticMetricsEndpointResolver

__all__ = [
    "OPT_SERVE_PROFILE",
    "SGLANG_LOADS_PROFILE",
    "VLLM_PROFILE",
    "MetricProfile",
    "ReplicaMetrics",
    "ReplicaMetricsRequestRouter",
    "StaticMetricsEndpointResolver",
    "parse_replica_metrics",
]
