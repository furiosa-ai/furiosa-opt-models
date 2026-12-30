"""Optional Ray Serve routing from opt-serve backend telemetry."""

from .metrics import (
    ReplicaMetrics,
    parse_replica_metrics,
    replica_load_score,
)
from .registry import (
    register_replica_metrics_endpoint,
    remove_replica_metrics_endpoint,
    start_ray_metrics_endpoint_registry,
    stop_ray_metrics_endpoint_registry,
)
from .request_router import (
    OptServeMetricsRequestRouter,
    RayMetricsEndpointResolver,
    StaticMetricsEndpointResolver,
)

__all__ = [
    "ReplicaMetrics",
    "OptServeMetricsRequestRouter",
    "RayMetricsEndpointResolver",
    "StaticMetricsEndpointResolver",
    "parse_replica_metrics",
    "replica_load_score",
    "start_ray_metrics_endpoint_registry",
    "register_replica_metrics_endpoint",
    "remove_replica_metrics_endpoint",
    "stop_ray_metrics_endpoint_registry",
]
