"""Ray actor registry for furiosa-opt-serve KV event and renderer endpoints."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit


class _KVEventSourceRegistry:
    """Named actor state shared by a request router and live Serve replicas."""

    def __init__(self) -> None:
        self._workers: dict[str, dict[str, Any]] = {}

    def register(self, replica_id: str, metadata: dict[str, Any]) -> None:
        required = (
            "api_base_url",
            "event_endpoint",
            "replay_endpoint",
            "worker_sequence_endpoint",
            "model_name",
            "checkpoint_identity",
            "block_size",
            "max_num_batched_tokens",
            "dp_rank",
        )
        if not replica_id or any(key not in metadata for key in required):
            raise ValueError(
                "replica ID and complete furiosa-opt-serve KV event metadata are required"
            )
        if not all(
            isinstance(metadata[name], str) and metadata[name]
            for name in ("api_base_url", "model_name", "checkpoint_identity")
        ):
            raise ValueError("API base URL and model name must be nonempty strings")
        parsed = urlsplit(metadata["api_base_url"])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("furiosa-opt-serve API base URL must be absolute HTTP(S)")
        for name in ("event_endpoint", "replay_endpoint", "worker_sequence_endpoint"):
            endpoint = urlsplit(metadata[name])
            if endpoint.scheme != "tcp" or not endpoint.netloc:
                raise ValueError(f"{name} must be a tcp:// endpoint")
        if int(metadata["block_size"]) <= 0 or int(metadata["max_num_batched_tokens"]) <= 0:
            raise ValueError("KV block size and token limit must be positive")
        if int(metadata["dp_rank"]) != 0:
            raise ValueError("Ray KV routing currently supports data_parallel_size=1")
        self._workers[replica_id] = dict(metadata)

    def resolve(self, replica_id: str) -> dict[str, Any] | None:
        metadata = self._workers.get(replica_id)
        return dict(metadata) if metadata is not None else None

    def remove(self, replica_id: str) -> None:
        self._workers.pop(replica_id, None)

    def prune(self, live_replica_ids: list[str]) -> None:
        live = set(live_replica_ids)
        self._workers = {
            replica_id: metadata
            for replica_id, metadata in self._workers.items()
            if replica_id in live
        }


def _replica_id_key(replica_id: Any) -> str:
    return str(getattr(replica_id, "unique_id", replica_id))


def start_ray_kv_event_registry(name: str, *, namespace: str) -> Any:
    """Create or retrieve the named endpoint registry actor in the Ray cluster."""

    import ray

    if not ray.is_initialized():
        raise RuntimeError("initialize Ray before starting the KV event registry")
    try:
        return ray.get_actor(name, namespace=namespace)
    except ValueError:
        actor_class = ray.remote(num_cpus=0)(_KVEventSourceRegistry)
        return actor_class.options(
            name=name,
            namespace=namespace,
            lifetime="detached",
        ).remote()


async def register_replica_kv_event_source(
    registry_name: str,
    replica_id: Any,
    *,
    api_base_url: str,
    event_endpoint: str,
    replay_endpoint: str,
    worker_sequence_endpoint: str,
    model_name: str,
    checkpoint_identity: str,
    block_size: int,
    max_num_batched_tokens: int,
    dp_rank: int = 0,
    namespace: str,
) -> None:
    """Register the endpoint metadata for one live furiosa-opt-serve replica."""

    import ray

    registry = ray.get_actor(registry_name, namespace=namespace)
    await registry.register.remote(
        _replica_id_key(replica_id),
        {
            "api_base_url": api_base_url.rstrip("/"),
            "event_endpoint": event_endpoint,
            "replay_endpoint": replay_endpoint,
            "worker_sequence_endpoint": worker_sequence_endpoint,
            "model_name": model_name,
            "checkpoint_identity": checkpoint_identity,
            "block_size": block_size,
            "max_num_batched_tokens": max_num_batched_tokens,
            "dp_rank": dp_rank,
        },
    )


async def resolve_replica_kv_event_source(
    registry_name: str,
    replica_id: Any,
    *,
    namespace: str,
) -> dict[str, Any] | None:
    """Read event and tokenizer endpoints for a currently registered replica."""

    import ray

    registry = ray.get_actor(registry_name, namespace=namespace)
    return await registry.resolve.remote(_replica_id_key(replica_id))


async def remove_replica_kv_event_source(
    registry_name: str,
    replica_id: Any,
    *,
    namespace: str,
) -> None:
    """Remove one replica after an orderly Serve deployment shutdown."""

    import ray

    registry = ray.get_actor(registry_name, namespace=namespace)
    await registry.remove.remote(_replica_id_key(replica_id))


def create_worker_sequence_event_publisher(
    replica_id: Any,
    *,
    model_name: str,
    routing_group: str = "default",
    dp_rank: int = 0,
    bind_endpoint: str = "tcp://*:*",
) -> Any:
    """Create AI-Dynamo's native worker lifecycle publisher for this replica."""

    try:
        from dynamo.llm import WorkerSequenceEventPublisher
    except ImportError as error:
        raise RuntimeError("install furiosa-opt-serve-ray with ai-dynamo==1.8.0") from error
    from .request_router import selection_worker_id

    return WorkerSequenceEventPublisher(
        model_name=model_name,
        routing_group=routing_group,
        worker_id=selection_worker_id(_replica_id_key(replica_id)),
        dp_rank=dp_rank,
        bind_endpoint=bind_endpoint,
    )


def stop_ray_kv_event_registry(name: str, *, namespace: str) -> None:
    """Stop a detached endpoint registry after its Serve application is gone."""

    import ray

    ray.kill(ray.get_actor(name, namespace=namespace), no_restart=True)
