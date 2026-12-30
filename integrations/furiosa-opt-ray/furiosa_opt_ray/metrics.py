"""Prometheus profiles for the opt-serve, vLLM, and SGLang frontends."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from prometheus_client.parser import text_string_to_metric_families

from furiosa_opt_models.telemetry import opt_serve_replica_load_metric_names


@dataclass(frozen=True)
class MetricProfile:
    """Frontend-specific metric names mapped to one replica-load contract."""

    queued_requests: str
    running_requests: str
    kv_cache_usage_ratio: str
    reserved_tokens: str | None = None
    model_label: str | None = None
    cache_model_label: str | None = None


@dataclass(frozen=True)
class ReplicaMetrics:
    """Ray-local snapshot using the shared replica-load signal meanings.

    `reserved_tokens` is `None` when the selected frontend does not export it.
    """

    queued_requests: int
    running_requests: int
    reserved_tokens: int | None
    kv_cache_usage_ratio: float


(
    _OPT_SERVE_QUEUED_REQUESTS_METRIC,
    _OPT_SERVE_RUNNING_REQUESTS_METRIC,
    _OPT_SERVE_RESERVED_TOKENS_METRIC,
    _OPT_SERVE_KV_CACHE_USAGE_RATIO_METRIC,
) = opt_serve_replica_load_metric_names()


OPT_SERVE_PROFILE = MetricProfile(
    queued_requests=_OPT_SERVE_QUEUED_REQUESTS_METRIC,
    running_requests=_OPT_SERVE_RUNNING_REQUESTS_METRIC,
    reserved_tokens=_OPT_SERVE_RESERVED_TOKENS_METRIC,
    kv_cache_usage_ratio=_OPT_SERVE_KV_CACHE_USAGE_RATIO_METRIC,
    model_label="model",
)

VLLM_PROFILE = MetricProfile(
    queued_requests="vllm:num_requests_waiting",
    running_requests="vllm:num_requests_running",
    kv_cache_usage_ratio="vllm:kv_cache_usage_perc",
    model_label="model_name",
    cache_model_label="model_name",
)

SGLANG_LOADS_PROFILE = MetricProfile(
    queued_requests="sglang_num_waiting_reqs",
    running_requests="sglang_num_running_reqs",
    kv_cache_usage_ratio="sglang_token_usage",
)

METRIC_PROFILES = {
    "optserve": OPT_SERVE_PROFILE,
    "vllm": VLLM_PROFILE,
    "sglang-loads": SGLANG_LOADS_PROFILE,
}


def _profile_values(
    exposition: str,
    profile: MetricProfile,
    *,
    model: str | None,
) -> dict[str, list[float]]:
    labels = {
        profile.queued_requests: profile.model_label,
        profile.running_requests: profile.model_label,
        profile.kv_cache_usage_ratio: profile.cache_model_label,
    }
    if profile.reserved_tokens is not None:
        labels[profile.reserved_tokens] = profile.model_label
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


def parse_replica_metrics(
    exposition: str,
    profile: MetricProfile,
    *,
    model: str | None = None,
) -> ReplicaMetrics | None:
    """Map one frontend's Prometheus exposition into common load signals.

    Queue, running, and token series are summed across ranks/groups. Cache usage
    uses the most occupied series, which describes the process closest to its
    capacity. Reserved-token telemetry is optional; this repository's
    opt-serve profile exports it, while the vLLM and SGLang profiles do not.
    This parser does not consume KV events.
    """

    values = _profile_values(exposition, profile, model=model)
    queued = _sum(values[profile.queued_requests])
    running = _sum(values[profile.running_requests])
    token_values = values.get(profile.reserved_tokens, [])
    cache_values = values[profile.kv_cache_usage_ratio]

    if queued is None or running is None or not cache_values:
        return None
    cache_usage = max(cache_values)
    if cache_usage > 1:
        raise ValueError(f"metric {profile.kv_cache_usage_ratio!r} must be a fraction in [0, 1]")
    token_load = _sum(token_values)
    return ReplicaMetrics(
        queued_requests=_request_count(queued, profile.queued_requests),
        running_requests=_request_count(running, profile.running_requests),
        reserved_tokens=(
            _request_count(token_load, profile.reserved_tokens)
            if token_load is not None and profile.reserved_tokens is not None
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
