import asyncio
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from uuid import uuid4

with warnings.catch_warnings():
    # Ray's current Serve import emits this upstream Pydantic deprecation.
    warnings.filterwarnings(
        "ignore",
        message=r"Using extra keyword arguments on `Field` is deprecated",
    )
    from ray.serve.request_router import RequestRouter

from furiosa_opt_serve_ray.metrics import REPLICA_QUEUED_REQUESTS_METRIC, parse_replica_metrics
from furiosa_opt_serve_ray.registry import (
    register_replica_metrics_endpoint,
    remove_replica_metrics_endpoint,
    start_ray_metrics_endpoint_registry,
    stop_ray_metrics_endpoint_registry,
)
from furiosa_opt_serve_ray.request_router import (
    OptServeMetricsRequestRouter,
    RayMetricsEndpointResolver,
)

OPT_SERVE_METRICS = """# TYPE furiosa_opt_serve_replica_queued_requests gauge
furiosa_opt_serve_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 2
furiosa_opt_serve_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 1
furiosa_opt_serve_replica_queued_requests{model="other",dp_group="0"} 8
# TYPE furiosa_opt_serve_replica_running_requests gauge
furiosa_opt_serve_replica_running_requests{model="Qwen/Qwen3-8B",dp_group="0"} 3
furiosa_opt_serve_replica_running_requests{model="Qwen/Qwen3-8B",dp_group="1"} 4
furiosa_opt_serve_replica_running_requests{model="other",dp_group="0"} 9
# TYPE furiosa_opt_serve_replica_reserved_tokens gauge
furiosa_opt_serve_replica_reserved_tokens{model="Qwen/Qwen3-8B",dp_group="0"} 1024
furiosa_opt_serve_replica_reserved_tokens{model="Qwen/Qwen3-8B",dp_group="1"} 2048
furiosa_opt_serve_replica_reserved_tokens{model="other",dp_group="0"} 4096
# TYPE furiosa_opt_serve_kv_cache_usage_ratio gauge
furiosa_opt_serve_kv_cache_usage_ratio 0.75
"""


@contextmanager
def local_metrics_endpoint(
    metrics_by_path: Mapping[str, str],
) -> Iterator[tuple[str, Counter[str]]]:
    """Serve Prometheus expositions over HTTP for the real Ray router path."""
    hits: Counter[str] = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits[self.path] += 1
            exposition = metrics_by_path.get(self.path)
            if exposition is None:
                self.send_error(404)
                return
            body = exposition.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", hits
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_opt_serve_metrics_aggregate_groups_and_filter_model() -> None:
    got = parse_replica_metrics(OPT_SERVE_METRICS, model="Qwen/Qwen3-8B")

    assert got is not None
    assert REPLICA_QUEUED_REQUESTS_METRIC == "furiosa_opt_serve_replica_queued_requests"
    assert got.queued_requests == 3
    assert got.running_requests == 7
    assert got.reserved_tokens == 3072
    assert got.kv_cache_usage_ratio == 0.75


@dataclass
class FakeReplicaId:
    unique_id: str


@dataclass
class FakeDeploymentId:
    app_name: str = "test-app"
    name: str = "test-deployment"


@dataclass
class FakeReplica:
    replica_id: FakeReplicaId


@dataclass
class RoutingContext:
    should_backoff: bool = False


@dataclass
class FakePendingRequest:
    routing_context: RoutingContext = field(default_factory=RoutingContext)


def test_ray_router_ranks_opt_serve_replicas_by_backend_metrics() -> None:
    replica_b_metrics = OPT_SERVE_METRICS.replace(
        'furiosa_opt_serve_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 2',
        'furiosa_opt_serve_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="0"} 0',
    ).replace(
        'furiosa_opt_serve_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 1',
        'furiosa_opt_serve_replica_queued_requests{model="Qwen/Qwen3-8B",dp_group="1"} 0',
    )

    assert issubclass(OptServeMetricsRequestRouter, RequestRouter)
    import ray

    ray_started = not ray.is_initialized()
    if ray_started:
        ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    registry_name = f"opt-serve-metrics-test-{uuid4().hex}"
    namespace = "opt-serve-routing-test"
    registry_started = False
    try:
        start_ray_metrics_endpoint_registry(registry_name, namespace=namespace)
        registry_started = True
        with local_metrics_endpoint(
            {"/replica-a/metrics": OPT_SERVE_METRICS, "/replica-b/metrics": replica_b_metrics}
        ) as (metrics_url, hits):
            replica_a = FakeReplica(FakeReplicaId("a"))
            replica_b = FakeReplica(FakeReplicaId("b"))
            router = OptServeMetricsRequestRouter(
                deployment_id=FakeDeploymentId(),
                handle_source=None,
            )
            router.initialize_state(
                endpoint_resolver_class_path=(
                    "furiosa_opt_serve_ray.request_router:RayMetricsEndpointResolver"
                ),
                endpoint_resolver_kwargs={"registry_name": registry_name, "namespace": namespace},
                model="Qwen/Qwen3-8B",
                scrape_ttl_s=10,
            )

            async def exercise_lifecycle() -> None:
                await asyncio.gather(
                    register_replica_metrics_endpoint(
                        registry_name,
                        replica_a.replica_id,
                        f"{metrics_url}/replica-a/metrics",
                        namespace=namespace,
                    ),
                    register_replica_metrics_endpoint(
                        registry_name,
                        replica_b.replica_id,
                        f"{metrics_url}/replica-b/metrics",
                        namespace=namespace,
                    ),
                )

                pending = FakePendingRequest()
                ranked = await router.choose_replicas([replica_a, replica_b], pending)
                assert ranked[0][0].replica_id.unique_id == "b"
                assert pending.routing_context.should_backoff is True
                assert hits["/replica-a/metrics"] == 1
                assert hits["/replica-b/metrics"] == 1

                await remove_replica_metrics_endpoint(
                    registry_name, replica_b.replica_id, namespace=namespace
                )
                assert (
                    await RayMetricsEndpointResolver(registry_name, namespace).resolve(replica_b)
                    is None
                )
                after_removal = await router.choose_replicas([replica_b, replica_a])
                assert after_removal[0][0].replica_id.unique_id == "a"
                assert hits["/replica-b/metrics"] == 1
                assert "b" not in router._metrics_cache
                assert "b" not in router._metrics_locks

            asyncio.run(exercise_lifecycle())
    finally:
        if registry_started:
            stop_ray_metrics_endpoint_registry(registry_name, namespace=namespace)
        if ray_started:
            ray.shutdown()
