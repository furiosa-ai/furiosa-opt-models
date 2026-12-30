"""An optional metrics-based Ray Serve RequestRouter for advanced replica selection."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
import time
from collections.abc import Mapping
from typing import Any, Protocol
from urllib.request import urlopen

from .metrics import (
    METRIC_PROFILES,
    MetricProfile,
    ReplicaMetrics,
    parse_replica_metrics,
    replica_load_score,
)

try:
    from ray.serve.request_router import RequestRouter
except ImportError:  # The parser and profile package can be used without installing Ray.

    class RequestRouter:
        """Import-time stub; deploys require the package's optional Ray dependency."""


logger = logging.getLogger(__name__)


class MetricsEndpointResolver(Protocol):
    """Resolve a Ray candidate replica to its frontend's Prometheus URL."""

    def resolve(self, replica: Any) -> str | None:
        """Return a complete metrics URL or `None` when the replica is unknown."""


def replica_key(replica: Any) -> str:
    """Return the stable unique ID from Ray's candidate replica wrapper."""

    identifier = getattr(replica, "replica_id", None)
    return str(getattr(identifier, "unique_id", identifier))


class StaticMetricsEndpointResolver:
    """Resolve replicas from an explicit ID-to-URL mapping.

    Autoscaled deployments should provide their own resolver that discovers
    metrics endpoints as Ray replicas join and leave the deployment.
    """

    def __init__(self, endpoints: Mapping[str, str]):
        self._endpoints = dict(endpoints)

    def resolve(self, replica: Any) -> str | None:
        return self._endpoints.get(replica_key(replica))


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


class ReplicaMetricsRequestRouter(RequestRouter):
    """Rank Ray Serve replicas by queue, running, and cache-utilization metrics.

    Reserved-token load contributes only when the selected frontend exports it.

    The endpoint resolver owns the mapping from Ray replica IDs to frontend
    metrics URLs and must follow replica lifecycle when the deployment scales.
    The router scores outside the model server, so routing policy never changes
    backend execution or NPU placement.
    """

    def initialize_state(
        self,
        *,
        endpoint_resolver_class_path: str,
        endpoint_resolver_kwargs: Mapping[str, Any] | None = None,
        metrics_profile: str | Mapping[str, str | None] = "opt-serve",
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
        if isinstance(metrics_profile, str):
            try:
                self._profile = METRIC_PROFILES[metrics_profile]
            except KeyError as error:
                raise ValueError(f"unknown metrics profile {metrics_profile!r}") from error
        else:
            self._profile = MetricProfile(**metrics_profile)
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
        self._metrics_cache: dict[str, tuple[float, ReplicaMetrics]] = {}
        self._metrics_locks: dict[str, asyncio.Lock] = {}

    async def _replica_metrics(self, replica: Any) -> ReplicaMetrics | None:
        key = replica_key(replica)
        now = time.monotonic()
        cached = self._metrics_cache.get(key)
        if cached is not None and now - cached[0] <= self._scrape_ttl_s:
            return cached[1]

        lock = self._metrics_locks.setdefault(key, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            cached = self._metrics_cache.get(key)
            if cached is not None and now - cached[0] <= self._scrape_ttl_s:
                return cached[1]
            try:
                url = self._resolver.resolve(replica)
                if inspect.isawaitable(url):
                    url = await url
                if not url:
                    return None
                exposition = await asyncio.to_thread(
                    _fetch_metrics,
                    url,
                    self._scrape_timeout_s,
                )
                parsed = parse_replica_metrics(exposition, self._profile, model=self._model)
                if parsed is None:
                    return None
                self._metrics_cache[key] = (time.monotonic(), parsed)
                return parsed
            except Exception:
                logger.warning("failed to read replica metrics for %s", key, exc_info=True)
                if cached is not None and time.monotonic() - cached[0] <= self._stale_metrics_ttl_s:
                    return cached[1]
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
        for replica, snapshot in zip(candidate_replicas, snapshots, strict=True):
            if snapshot is None:
                unmeasured.append(replica)
                continue
            measured.append(
                (
                    replica_load_score(snapshot, **self._score_weights),
                    replica_key(replica),
                    replica,
                )
            )
        measured.sort(key=lambda item: (item[0], item[1]))
        ranked = [replica for _, _, replica in measured] + unmeasured
        return [[replica] for replica in ranked]
