"""Parse opt-serve's shared replica-load metrics for the Ray adapter."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.resources import files

from prometheus_client.parser import text_string_to_metric_families


_METRIC_NAMES = tomllib.loads(
    files("furiosa_opt_serve_ray").joinpath("replica_load_metrics.toml").read_text()
)


def _metric_name(name: str) -> str:
    value = _METRIC_NAMES.get(name)
    if not isinstance(value, str):
        raise RuntimeError(f"missing string metric name {name!r}")
    return value


REPLICA_QUEUED_REQUESTS_METRIC = _metric_name("REPLICA_QUEUED_REQUESTS_METRIC")
REPLICA_RUNNING_REQUESTS_METRIC = _metric_name("REPLICA_RUNNING_REQUESTS_METRIC")
REPLICA_RESERVED_TOKENS_METRIC = _metric_name("REPLICA_RESERVED_TOKENS_METRIC")
KV_CACHE_USAGE_RATIO_METRIC = _metric_name("KV_CACHE_USAGE_RATIO_METRIC")


@dataclass(frozen=True)
class ReplicaMetrics:
    """Ray-local opt-serve snapshot using shared replica-load signal meanings."""

    queued_requests: int
    running_requests: int
    reserved_tokens: int | None
    kv_cache_usage_ratio: float


def _metric_values(exposition: str, *, model: str | None) -> dict[str, list[float]]:
    labels = {
        REPLICA_QUEUED_REQUESTS_METRIC: "model",
        REPLICA_RUNNING_REQUESTS_METRIC: "model",
        REPLICA_RESERVED_TOKENS_METRIC: "model",
        KV_CACHE_USAGE_RATIO_METRIC: None,
    }
    values = {name: [] for name in labels}
    for family in text_string_to_metric_families(exposition):
        for sample in family.samples:
            model_label = labels.get(sample.name)
            if sample.name not in values:
                continue
            if model is not None and model_label is not None:
                if sample.labels.get(model_label) != model:
                    continue
            value = float(sample.value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"metric {sample.name!r} has invalid value {value!r}")
            values[sample.name].append(value)
    return values


def _sum(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) if values else None


def _request_count(value: float, metric_name: str) -> int:
    if not value.is_integer() or value > 2**64 - 1:
        raise ValueError(f"metric {metric_name!r} must contain an unsigned integer")
    return int(value)


def parse_replica_metrics(exposition: str, *, model: str | None = None) -> ReplicaMetrics | None:
    """Parse one opt-serve Prometheus exposition into the shared load signals.

    Queue, running, and reserved-token series are summed across data-parallel
    groups. Cache usage is a process-wide gauge. This parser does not consume KV
    events or expose profiles for engines covered by Ray's native routers.
    """

    values = _metric_values(exposition, model=model)
    queued = _sum(values[REPLICA_QUEUED_REQUESTS_METRIC])
    running = _sum(values[REPLICA_RUNNING_REQUESTS_METRIC])
    token_values = values[REPLICA_RESERVED_TOKENS_METRIC]
    cache_values = values[KV_CACHE_USAGE_RATIO_METRIC]

    if queued is None or running is None or not cache_values:
        return None
    cache_usage = max(cache_values)
    if cache_usage > 1:
        raise ValueError(f"metric {KV_CACHE_USAGE_RATIO_METRIC!r} must be a fraction in [0, 1]")
    token_load = _sum(token_values)
    return ReplicaMetrics(
        queued_requests=_request_count(queued, REPLICA_QUEUED_REQUESTS_METRIC),
        running_requests=_request_count(running, REPLICA_RUNNING_REQUESTS_METRIC),
        reserved_tokens=(
            _request_count(token_load, REPLICA_RESERVED_TOKENS_METRIC)
            if token_load is not None
            else None
        ),
        kv_cache_usage_ratio=cache_usage,
    )


def replica_load_score(
    metrics: ReplicaMetrics,
    *,
    queued_request_weight: float = 1.0,
    running_request_weight: float = 1.0,
    reserved_token_weight: float = 1.0,
    kv_cache_weight: float = 1.0,
    reserved_token_unit: float = 1024.0,
) -> float:
    """Return the configurable lower-is-better metrics score used by Ray Serve.

    The score combines request counts, exported reserved-token pressure, and
    cache utilization. It does not account for prefix locality or KV events.
    """

    if not math.isfinite(reserved_token_unit) or reserved_token_unit <= 0:
        raise ValueError("reserved_token_unit must be finite and positive")
    weights = (
        queued_request_weight,
        running_request_weight,
        reserved_token_weight,
        kv_cache_weight,
    )
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("load weights must be finite and non-negative")
    token_load = metrics.reserved_tokens or 0
    return (
        queued_request_weight * metrics.queued_requests
        + running_request_weight * metrics.running_requests
        + reserved_token_weight * token_load / reserved_token_unit
        + kv_cache_weight * metrics.kv_cache_usage_ratio
    )
