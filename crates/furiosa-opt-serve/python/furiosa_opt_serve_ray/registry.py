"""Ray actor registry helpers for lifecycle-aware opt-serve metrics URLs."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit


class _MetricsEndpointRegistry:
    """Named Ray actor state shared by model replicas and the request router."""

    def __init__(self) -> None:
        self._endpoints: dict[str, str] = {}

    def register(self, replica_id: str, metrics_url: str) -> None:
        parsed = urlsplit(metrics_url)
        if not replica_id or parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("replica_id and an absolute HTTP metrics URL are required")
        self._endpoints[replica_id] = metrics_url

    def remove(self, replica_id: str) -> None:
        self._endpoints.pop(replica_id, None)

    def resolve(self, replica_id: str) -> str | None:
        return self._endpoints.get(replica_id)


def _replica_id_key(replica_id: Any) -> str:
    return str(getattr(replica_id, "unique_id", replica_id))


def start_ray_metrics_endpoint_registry(name: str, *, namespace: str) -> Any:
    """Create or retrieve the named registry actor in the Ray cluster."""

    import ray

    if not ray.is_initialized():
        raise RuntimeError("initialize Ray before starting the metrics endpoint registry")
    try:
        return ray.get_actor(name, namespace=namespace)
    except ValueError:
        actor_class = ray.remote(num_cpus=0)(_MetricsEndpointRegistry)
        return actor_class.options(
            name=name,
            namespace=namespace,
            lifetime="detached",
        ).remote()


async def register_replica_metrics_endpoint(
    registry_name: str,
    replica_id: Any,
    metrics_url: str,
    *,
    namespace: str,
) -> None:
    """Register a live Ray replica's opt-serve `/metrics` URL."""

    import ray

    registry = ray.get_actor(registry_name, namespace=namespace)
    await registry.register.remote(_replica_id_key(replica_id), metrics_url)


async def remove_replica_metrics_endpoint(
    registry_name: str,
    replica_id: Any,
    *,
    namespace: str,
) -> None:
    """Remove a replica's endpoint during its lifecycle shutdown hook."""

    import ray

    registry = ray.get_actor(registry_name, namespace=namespace)
    await registry.remove.remote(_replica_id_key(replica_id))


def stop_ray_metrics_endpoint_registry(name: str, *, namespace: str) -> None:
    """Stop a registry actor when the Ray deployment no longer needs it."""

    import ray

    ray.kill(ray.get_actor(name, namespace=namespace), no_restart=True)
