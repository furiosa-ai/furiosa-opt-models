"""Ray Serve routing adapter for furiosa-opt-serve's native KV prefix state."""

from .lifecycle import mark_prefill_completed_on_first_output
from .registry import (
    register_replica_kv_event_source,
    remove_replica_kv_event_source,
    resolve_replica_kv_event_source,
    start_ray_kv_event_registry,
    stop_ray_kv_event_registry,
)
from .request_router import FuriosaOptServeKVRequestRouter, selection_worker_id
from .selection_service import SelectionServiceClient

__all__ = [
    "FuriosaOptServeKVRequestRouter",
    "SelectionServiceClient",
    "mark_prefill_completed_on_first_output",
    "register_replica_kv_event_source",
    "remove_replica_kv_event_source",
    "resolve_replica_kv_event_source",
    "selection_worker_id",
    "start_ray_kv_event_registry",
    "stop_ray_kv_event_registry",
]
