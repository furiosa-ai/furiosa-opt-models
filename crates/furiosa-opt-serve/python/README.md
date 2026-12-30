# furiosa-opt-serve-ray

`furiosa-opt-serve-ray` is an optional Ray Serve `RequestRouter` that routes opt-serve replicas from backend Prometheus telemetry. Its name identifies both the backend and integration point. It supplies one profile, `opt-serve`; it does not provide vLLM or SGLang metric profiles.

Ray's existing routing is the preferred path for vLLM and SGLang:

- Ray Serve balances replicas using its own queue state.
- Ray Serve LLM's `PrefixCacheAffinityRouter` adds prompt-text prefix affinity and is independent of the engine backend.
- Current Ray upstream also provides vLLM event-based `KVAwareRouter` for block-aware routing.
- Ray Serve LLM supports SGLang through `SGLangServer`; current upstream describes community SGLang support as early development.

These built-in routers use Ray's routing state or engine-specific KV events. They do not scrape opt-serve's backend Prometheus metrics. `furiosa-opt-serve-ray` fills that gap by scoring opt-serve queued requests, running requests, reserved tokens, and KV-cache utilization. It is not needed for basic Ray deployment or autoscaling, does not wrap a model server, does not consume KV events, and does not assign NPUs. See [replica selection telemetry](../../../docs/serving/replica-selection.md) for the integration boundaries.

The Rust `ReplicaLoad` model, cache-ratio calculation, and metric exporter belong to `furiosa-opt-serve`. The Prometheus series names have one source in `furiosa_opt_serve_ray/replica_load_metrics.toml`: Cargo's build script generates the Rust constants from this manifest, and the Python parser reads the same packaged file. The Ray resolver, scrape cache, parser, and ranking are in the separate optional Python wheel under this crate's `python/` subtree; they are not part of the Rust binary's runtime dependencies.

Ray Serve is optional because the package can be installed and imported for its metric parser without Ray. Install `furiosa-opt-serve-ray[serve]` in the Ray Serve environment when opt-serve telemetry routing is needed. Ray's public `RunningReplica` API exposes replica IDs but no backend metrics URL. The package provides two resolvers:

- The included static resolver supports fixed replica sets.
- The included registry resolver supports autoscaled sets when deployment lifecycle hooks register each live replica's URL and remove it during shutdown.

Start the named registry once from the Ray driver. In the deployment's asynchronous startup and shutdown hooks, use the public Serve replica context to register and remove the URL; the deployment still supplies the URL because Ray does not publish it:

This example shows lifecycle wiring; the backend start and metrics URL discovery are deployment-specific.

```python
from ray import serve

from furiosa_opt_serve_ray import (
    register_replica_metrics_endpoint,
    remove_replica_metrics_endpoint,
    start_ray_metrics_endpoint_registry,
)
REGISTRY_NAME = "opt-serve-metrics"
REGISTRY_NAMESPACE = "serve"

# Run once on the driver before starting the Serve application.
start_ray_metrics_endpoint_registry(REGISTRY_NAME, namespace=REGISTRY_NAMESPACE)


@serve.deployment(
    request_router_config={
        "request_router_class": (
            "furiosa_opt_serve_ray.request_router.OptServeMetricsRequestRouter"
        ),
        "request_router_kwargs": {
            "endpoint_resolver_class_path": (
                "furiosa_opt_serve_ray.request_router:RayMetricsEndpointResolver"
            ),
            "endpoint_resolver_kwargs": {
                "registry_name": REGISTRY_NAME,
                "namespace": REGISTRY_NAMESPACE,
            },
            "model": "Qwen/Qwen3-8B",
        },
    }
)
class OptServeReplica:
    async def __init__(self):
        self._replica_id = serve.get_replica_context().replica_id
        # Start or discover this replica's opt-serve backend before registering it.
        self._metrics_url = await start_or_discover_opt_serve_backend()
        await register_replica_metrics_endpoint(
            REGISTRY_NAME,
            self._replica_id,
            self._metrics_url,
            namespace=REGISTRY_NAMESPACE,
        )

    async def __del__(self):
        replica_id = getattr(self, "_replica_id", None)
        if replica_id is not None:
            await remove_replica_metrics_endpoint(
                REGISTRY_NAME,
                replica_id,
                namespace=REGISTRY_NAMESPACE,
            )
```

The async registration calls avoid blocking the Serve event loop. If a replica exits without its shutdown hook, Ray stops presenting its ID as a candidate; the router falls back to Ray's candidate order when metrics cannot be resolved. For a fixed replica set, use `StaticMetricsEndpointResolver` and pass an `endpoints` map from replica ID to metrics URL. Use a custom resolver if endpoint discovery belongs to another service.

The lower-is-better score is a configurable weighted sum of queued requests, running requests, reserved tokens divided by a token unit, and KV-cache utilization. Weights default to 1 and the token unit defaults to 1024. The adapter sums request and token counts across data-parallel groups and uses the process-wide cache-utilization ratio. It does not provide exact prefix locality. For vLLM and SGLang routing, use Ray's built-in routers described above.
