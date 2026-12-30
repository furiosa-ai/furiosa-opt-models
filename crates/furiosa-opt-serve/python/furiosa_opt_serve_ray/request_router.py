"""An optional Ray Serve RequestRouter for opt-serve replica telemetry."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
import time
from collections.abc import Awaitable, Mapping
from typing import Any, Protocol
from urllib.request import urlopen

from .metrics import (
    ReplicaMetrics,
    parse_replica_metrics,
    replica_load_score,
)

try:
    from ray.serve.request_router import RequestRouter
except ImportError:  # The metrics parser can be used without installing Ray.

    class RequestRouter:
        """Import-time stub; deploys require the package's optional Ray dependency."""


logger = logging.getLogger(__name__)


class MetricsEndpointResolver(Protocol):
    """Resolve a Ray candidate replica to its opt-serve Prometheus URL."""

    def resolve(self, replica: Any) -> str | None | Awaitable[str | None]:
        """Return a complete metrics URL or `None` when the replica is unknown."""


def replica_key(replica: Any) -> str:
    """Return the stable unique ID from Ray's candidate replica wrapper."""

    identifier = getattr(replica, "replica_id", None)
    return str(getattr(identifier, "unique_id", identifier))


class StaticMetricsEndpointResolver:
    """Resolve opt-serve replicas from an explicit ID-to-URL mapping.

    Autoscaled deployments can use :class:`RayMetricsEndpointResolver` with
    the lifecycle registry helpers, or provide another lifecycle-aware resolver.
    """

    def __init__(self, endpoints: Mapping[str, str]):
        self._endpoints = dict(endpoints)

    def resolve(self, replica: Any) -> str | None:
        return self._endpoints.get(replica_key(replica))


class RayMetricsEndpointResolver:
    """Resolve URLs from the lifecycle registry shared by Ray replicas and router."""

    def __init__(self, registry_name: str, namespace: str):
        self._registry_name = registry_name
        self._namespace = namespace
        self._registry: Any | None = None

    async def resolve(self, replica: Any) -> str | None:
        import ray

        if self._registry is None:
            self._registry = ray.get_actor(self._registry_name, namespace=self._namespace)
        try:
            return await self._registry.resolve.remote(replica_key(replica))
        except Exception:
            self._registry = None
            raise


def _load_resolver(class_path: str, kwargs: Mapping[str, Any]) -> MetricsEndpointResolver:
    module_name, separator, symbol_name = class_path.partition(":")
    if not separator:
        module_name, separator, symbol_name = class_path.rpartition(".")
    if not module_name or not symbol_name:
        raise ValueError("endpoint_resolver_class_path must identify a Python class")
    resolver_class = getattr(importlib.import_module(module_name), symbol_name)
    return resolver_class(**kwargs)


def _fetch_metrics(url: str, timeout_s: float) -> str:
    with urlopen(url, timeout=timeout_s) as response:
        return response.read().decode("utf-8")


class OptServeMetricsRequestRouter(RequestRouter):
    """Rank replicas using opt-serve's backend-owned load metrics.

    The endpoint resolver maps Ray replica IDs to metrics URLs. For autoscaled
    deployments, use the lifecycle registry helpers or another resolver that
    tracks replica startup and shutdown.
    The router scores outside the model server, so routing policy never changes
    backend execution or NPU placement.
    """

    def initialize_state(
        self,
        *,
        endpoint_resolver_class_path: str,
        endpoint_resolver_kwargs: Mapping[str, Any] | None = None,
        model: str | None = None,
        scrape_ttl_s: float = 0.1,
        scrape_timeout_s: float = 0.25,
        stale_metrics_ttl_s: float = 1.0,
        queued_request_weight: float = 1.0,
        running_request_weight: float = 1.0,
        reserved_token_weight: float = 1.0,
        kv_cache_weight: float = 1.0,
        reserved_token_unit: float = 1024.0,
    ) -> None:
        """Initialize the metrics source and score weights from Serve config."""

        if scrape_ttl_s < 0 or scrape_timeout_s <= 0 or stale_metrics_ttl_s < 0:
            raise ValueError("scrape TTLs must be non-negative and timeout must be positive")
        self._resolver = _load_resolver(
            endpoint_resolver_class_path,
            endpoint_resolver_kwargs or {},
        )
        self._model = model
        self._scrape_ttl_s = scrape_ttl_s
        self._scrape_timeout_s = scrape_timeout_s
        self._stale_metrics_ttl_s = stale_metrics_ttl_s
        self._score_weights = {
            "queued_request_weight": queued_request_weight,
            "running_request_weight": running_request_weight,
            "reserved_token_weight": reserved_token_weight,
            "kv_cache_weight": kv_cache_weight,
            "reserved_token_unit": reserved_token_unit,
        }
        self._metrics_cache: dict[str, tuple[float, str, ReplicaMetrics]] = {}
        self._metrics_locks: dict[str, asyncio.Lock] = {}

    async def _replica_metrics(self, replica: Any) -> ReplicaMetrics | None:
        key = replica_key(replica)
        lock = self._metrics_locks.setdefault(key, asyncio.Lock())
        async with lock:
            try:
                url = self._resolver.resolve(replica)
                if inspect.isawaitable(url):
                    url = await url
            except Exception:
                self._metrics_cache.pop(key, None)
                logger.warning("failed to resolve metrics URL for %s", key, exc_info=True)
                return None
            if not url:
                self._metrics_cache.pop(key, None)
                return None

            now = time.monotonic()
            cached = self._metrics_cache.get(key)
            if cached is not None and cached[1] == url and now - cached[0] <= self._scrape_ttl_s:
                return cached[2]
            try:
                exposition = await asyncio.to_thread(
                    _fetch_metrics,
                    url,
                    self._scrape_timeout_s,
                )
                parsed = parse_replica_metrics(exposition, model=self._model)
                if parsed is None:
                    return None
                self._metrics_cache[key] = (time.monotonic(), url, parsed)
                return parsed
            except Exception:
                logger.warning("failed to read replica metrics for %s", key, exc_info=True)
                if (
                    cached is not None
                    and cached[1] == url
                    and time.monotonic() - cached[0] <= self._stale_metrics_ttl_s
                ):
                    return cached[2]
                return None

    async def choose_replicas(
        self,
        candidate_replicas: list[Any],
        pending_request: Any | None = None,
    ) -> list[list[Any]]:
        """Return preferred singleton ranks followed by unmeasured fallbacks."""

        if not candidate_replicas:
            return []
        if pending_request is not None:
            pending_request.routing_context.should_backoff = True

        snapshots = await asyncio.gather(
            *(self._replica_metrics(replica) for replica in candidate_replicas)
        )
        measured = []
        unmeasured = []
        measured_keys: set[str] = set()
        for replica, snapshot in zip(candidate_replicas, snapshots, strict=True):
            if snapshot is None:
                unmeasured.append(replica)
                continue
            measured_keys.add(replica_key(replica))
            measured.append(
                (
                    replica_load_score(snapshot, **self._score_weights),
                    replica_key(replica),
                    replica,
                )
            )
        candidate_keys = {replica_key(replica) for replica in candidate_replicas}
        for key, lock in tuple(self._metrics_locks.items()):
            if (key not in candidate_keys or key not in measured_keys) and not lock.locked():
                self._metrics_cache.pop(key, None)
                self._metrics_locks.pop(key, None)
        measured.sort(key=lambda item: (item[0], item[1]))
        ranked = [replica for _, _, replica in measured] + unmeasured
        return [[replica] for replica in ranked]
