import asyncio
from dataclasses import dataclass, field

import pytest

from furiosa_opt_models import telemetry
from furiosa_opt_ray import request_router
from furiosa_opt_ray.metrics import (
    OPT_SERVE_PROFILE,
    SGLANG_LOADS_PROFILE,
    VLLM_PROFILE,
    parse_replica_metrics,
)
from furiosa_opt_ray.request_router import ReplicaMetricsRequestRouter

OPT_SERVE_METRICS = """# TYPE furiosa_opt_models_replica_queued_requests gauge
furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 2
furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 1
furiosa_opt_models_replica_queued_requests{model="other",dp_group="0"} 8
# TYPE furiosa_opt_models_replica_running_requests gauge
furiosa_opt_models_replica_running_requests{model="Qwen/Qwen3-8B",dp_group="0"} 3
furiosa_opt_models_replica_running_requests{model="Qwen/Qwen3-8B",dp_group="1"} 4
furiosa_opt_models_replica_running_requests{model="other",dp_group="0"} 9
# TYPE furiosa_opt_models_replica_reserved_tokens gauge
furiosa_opt_models_replica_reserved_tokens{model="Qwen/Qwen3-8B",dp_group="0"} 1024
furiosa_opt_models_replica_reserved_tokens{model="Qwen/Qwen3-8B",dp_group="1"} 2048
furiosa_opt_models_replica_reserved_tokens{model="other",dp_group="0"} 4096
# TYPE furiosa_opt_models_kv_cache_usage_ratio gauge
furiosa_opt_models_kv_cache_usage_ratio 0.75
"""

VLLM_METRICS = """# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="Qwen/Qwen3-8B",engine="0"} 2
vllm:num_requests_waiting{model_name="Qwen/Qwen3-8B",engine="1"} 1
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="Qwen/Qwen3-8B",engine="0"} 3
vllm:num_requests_running{model_name="Qwen/Qwen3-8B",engine="1"} 4
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-8B",engine="0"} 0.65
vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-8B",engine="1"} 0.8
vllm:kv_cache_usage_perc{model_name="other",engine="0"} 0.99
"""

SGLANG_LOADS_METRICS = """# TYPE sglang_num_waiting_reqs gauge
sglang_num_waiting_reqs{dp_rank="0"} 1
sglang_num_waiting_reqs{dp_rank="1"} 3
# TYPE sglang_num_running_reqs gauge
sglang_num_running_reqs{dp_rank="0"} 2
sglang_num_running_reqs{dp_rank="1"} 4
# TYPE sglang_token_usage gauge
sglang_token_usage{dp_rank="0"} 0.2
sglang_token_usage{dp_rank="1"} 0.85
"""


def test_opt_serve_profile_aggregates_groups_and_filters_model() -> None:
    got = parse_replica_metrics(OPT_SERVE_METRICS, OPT_SERVE_PROFILE, model="Qwen/Qwen3-8B")

    assert got is not None
    assert OPT_SERVE_PROFILE.queued_requests == telemetry.replica_load_metric_names()[0]
    assert got.queued_requests == 3
    assert got.running_requests == 7
    assert got.reserved_tokens == 3072
    assert got.kv_cache_usage_ratio == 0.75


def test_vllm_profile_maps_native_metrics_and_max_cache_pressure() -> None:
    got = parse_replica_metrics(VLLM_METRICS, VLLM_PROFILE, model="Qwen/Qwen3-8B")

    assert got is not None
    assert got.queued_requests == 3
    assert got.running_requests == 7
    assert got.reserved_tokens is None
    assert got.kv_cache_usage_ratio == 0.8


def test_sglang_loads_profile_maps_rank_metrics() -> None:
    got = parse_replica_metrics(SGLANG_LOADS_METRICS, SGLANG_LOADS_PROFILE)

    assert got is not None
    assert got.queued_requests == 4
    assert got.running_requests == 6
    assert got.reserved_tokens is None
    assert got.kv_cache_usage_ratio == 0.85


@dataclass
class FakeReplicaId:
    unique_id: str


@dataclass
class FakeReplica:
    replica_id: FakeReplicaId


@dataclass
class RoutingContext:
    should_backoff: bool = False


@dataclass
class FakePendingRequest:
    routing_context: RoutingContext = field(default_factory=RoutingContext)


def test_ray_router_ranks_all_frontend_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    exposition_by_url = {
        "http://replica-a/metrics": OPT_SERVE_METRICS,
        "http://replica-b/metrics": OPT_SERVE_METRICS.replace(
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 2',
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 0',
        ).replace(
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 1',
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 0',
        ),
        "http://replica-c/metrics": VLLM_METRICS,
        "http://replica-d/loads": SGLANG_LOADS_METRICS,
    }
    monkeypatch.setattr(
        request_router,
        "_fetch_metrics",
        lambda url, timeout_s: exposition_by_url[url],
    )

    def make_router(profile: str) -> ReplicaMetricsRequestRouter:
        router = ReplicaMetricsRequestRouter()
        router.initialize_state(
            endpoint_resolver_class_path=(
                "furiosa_opt_ray.request_router:StaticMetricsEndpointResolver"
            ),
            endpoint_resolver_kwargs={
                "endpoints": {
                    "a": "http://replica-a/metrics",
                    "b": "http://replica-b/metrics",
                    "c": "http://replica-c/metrics",
                    "d": "http://replica-d/loads",
                }
            },
            metrics_profile=profile,
            model="Qwen/Qwen3-8B" if profile != "sglang-loads" else None,
            scrape_ttl_s=0,
        )
        return router

    replicas = [FakeReplica(FakeReplicaId(key)) for key in "abcd"]
    for profile, expected_first in (
        ("opt-serve", "b"),
        ("vllm", "c"),
        ("sglang-loads", "d"),
    ):
        pending = FakePendingRequest()
        ranked = asyncio.run(make_router(profile).choose_replicas(replicas, pending))
        assert ranked[0][0].replica_id.unique_id == expected_first
        assert pending.routing_context.should_backoff is True
