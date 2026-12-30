import asyncio
from dataclasses import dataclass, field

import pytest

from furiosa_opt_models import telemetry
from furiosa_opt_serve_ray import request_router
from furiosa_opt_serve_ray.metrics import parse_replica_metrics
from furiosa_opt_serve_ray.request_router import OptServeMetricsRequestRouter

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


def test_opt_serve_metrics_aggregate_groups_and_filter_model() -> None:
    got = parse_replica_metrics(OPT_SERVE_METRICS, model="Qwen/Qwen3-8B")

    assert got is not None
    assert telemetry.replica_load_metric_names()[0] == "furiosa_opt_models_replica_queued_requests"
    assert got.queued_requests == 3
    assert got.running_requests == 7
    assert got.reserved_tokens == 3072
    assert got.kv_cache_usage_ratio == 0.75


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


def test_ray_router_ranks_opt_serve_replicas_by_backend_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exposition_by_url = {
        "http://replica-a/metrics": OPT_SERVE_METRICS,
        "http://replica-b/metrics": OPT_SERVE_METRICS.replace(
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 2',
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 0',
        ).replace(
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 1',
            'furiosa_opt_models_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 0',
        ),
    }
    monkeypatch.setattr(
        request_router,
        "_fetch_metrics",
        lambda url, timeout_s: exposition_by_url[url],
    )

    router = OptServeMetricsRequestRouter()
    router.initialize_state(
        endpoint_resolver_class_path=(
            "furiosa_opt_serve_ray.request_router:StaticMetricsEndpointResolver"
        ),
        endpoint_resolver_kwargs={
            "endpoints": {
                "a": "http://replica-a/metrics",
                "b": "http://replica-b/metrics",
            }
        },
        model="Qwen/Qwen3-8B",
        scrape_ttl_s=0,
    )

    replicas = [FakeReplica(FakeReplicaId(key)) for key in "ab"]
    pending = FakePendingRequest()
    ranked = asyncio.run(router.choose_replicas(replicas, pending))
    assert ranked[0][0].replica_id.unique_id == "b"
    assert pending.routing_context.should_backoff is True
