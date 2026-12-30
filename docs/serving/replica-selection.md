# Replica selection telemetry

`opt-serve`, vLLM, and SGLang expose queue and KV-cache load signals that upstream routers can use to select a server replica. This page defines the shared signal meanings and the llm-d and Ray Serve integration paths.

## Shared signals

`furiosa_opt_serve::telemetry::replica_load` owns opt-serve's load meanings and canonical metric names. vLLM and SGLang retain their native metric names, which llm-d adapters map to the same load concepts.

The canonical series follow Prometheus naming guidance ([metric names and labels](https://prometheus.io/docs/concepts/data_model/#metric-names-and-labels), [naming practices](https://prometheus.io/docs/practices/naming/)):

- The opt-serve names use the `furiosa_opt_serve` prefix and underscore-separated components.
- Colons are reserved for recording rules, so vLLM's native colon names stay at the adapter boundary instead of becoming names for this contract.

| Signal | `opt-serve` | vLLM | SGLang |
| --- | --- | --- | --- |
| Queued requests | `furiosa_opt_serve_replica_queued_requests` | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` on `/metrics`; `sglang_num_waiting_reqs` on `/v1/loads` |
| Running requests | `furiosa_opt_serve_replica_running_requests` | `vllm:num_requests_running` | `sglang:num_running_reqs` on `/metrics`; `sglang_num_running_reqs` on `/v1/loads` |
| Reserved tokens | `furiosa_opt_serve_replica_reserved_tokens` | No gauge; KV events are a separate signal | No native reserved-token gauge |
| KV-cache utilization | `furiosa_opt_serve_kv_cache_usage_ratio` | `vllm:kv_cache_usage_perc` | `sglang:token_usage` on `/metrics`; `sglang_token_usage` on `/v1/loads` |

The `opt-serve` gauges aggregate as follows:

- Queued requests, running requests, and reserved tokens have `model` and `dp_group` labels. Sum matching series across data-parallel groups for one endpoint.
- KV-cache capacity, resident blocks, and utilization ratio are process-wide gauges.

The upstream vLLM and SGLang metrics keep their native labels and rank aggregation rules. llm-d's built-in extractor handles those rules for `/metrics`.

These signals describe capacity pressure and local reuse separately:

- Cache utilization reports the occupied fraction of cache capacity.
- Prefix-cache hit counters report local reuse totals.
- Neither signal identifies remote KV blocks or provides precise prefix locality. `opt-serve` exports no external KV-block event stream.

The routing signals do not change `/health` or `/ready`. Kubernetes, Ray, or another deployment scheduler still assigns NPU devices.

## Replica routing and model sharding

llm-d and Ray select among already-running serving replicas; they do not shard model weights across replicas or hosts. Within one opt-serve instance, decoder tensor parallelism can span chips. Decoder pipeline parallelism is refused by the native API. Data-parallel mode creates independent local groups, which the frontend can route between; it does not combine those groups into one distributed model.

## llm-d Endpoint Picker

llm-d EPP can scrape all three frontends' `/metrics` endpoints. Its built-in engine configurations already map the native vLLM and SGLang queue, running-request, and cache-utilization metrics. Add one custom engine configuration for `opt-serve` and label its endpoints with `llm-d.ai/engine-type: furiosa-opt-serve`:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: metrics-data-source
    name: metrics
    parameters:
      scheme: http
      path: /metrics
  - type: core-metrics-extractor
    name: metrics-extractor
    parameters:
      engineConfigs:
        - name: furiosa-opt-serve
          queuedRequestsSpec: furiosa_opt_serve_replica_queued_requests
          runningRequestsSpec: furiosa_opt_serve_replica_running_requests
          kvUsageSpec: furiosa_opt_serve_kv_cache_usage_ratio
          customMetrics:
            - attributeKey: opt_serve.reserved_tokens
              metricSpec: furiosa_opt_serve_replica_reserved_tokens
              aggregation: sum
  - type: inflight-load-producer
    name: backend-token-load
    parameters:
      engineLoadAttributeKey: opt_serve.reserved_tokens
  - type: kv-cache-utilization-scorer
    name: kv-cache-util
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: kv-cache-util
        weight: 1
```

The reserved-token custom metric anchors llm-d's in-flight token load for `opt-serve`. The built-in vLLM and SGLang KV-event adapters can also feed `token-producer`, `precise-prefix-cache-producer`, and `inflight-load-producer` from each engine's native event source. Set `engineType: vllm` or `engineType: sglang` on the corresponding `kv-events-source`; the two wire formats are different. An EPP can run separate event sources for separate engine types.

llm-d EPP integrates with Envoy using ext-proc and owns endpoint scoring. Use its cache-utilization scorer for the metrics above. Use `prefix-cache-scorer` only when the matching backend's KV-event source is configured. There is no opt-serve event adapter in this repository.

## Ray Serve

Ray Serve already balances requests using Ray's per-replica queue state. Ray Serve LLM also exposes the public `PrefixCacheAffinityRouter` (alpha in Ray 2.49), which combines queue length with prompt-text prefix history and works independently of whether the LLM engine is vLLM or SGLang. It does not scrape backend Prometheus metrics or KV events. Ray Serve LLM has a separate SGLang engine integration through `SGLangServer`; current Ray docs mark community SGLang support as early development. Current Ray upstream source also contains `KVAwareRouter`, which consumes vLLM KV events for block-aware routing.

Ray's built-in queue and prefix routers cover common vLLM and SGLang deployments. The optional `furiosa-opt-serve-ray` adapter is limited to `opt-serve`, whose backend-owned Prometheus metrics are not inputs to those Ray routers. It applies a configurable weighted score to opt-serve queued requests, running requests, reserved tokens, and cache utilization. It does not wrap a model server, consume KV events, or assign NPUs.

The adapter includes a static resolver for fixed replica sets and a named registry resolver for autoscaled sets. Ray's public `RunningReplica` exposes its replica ID and node ID, but no backend metrics URL ([Ray 2.49 API source](https://github.com/ray-project/ray/blob/ray-2.49.0/python/ray/serve/_private/request_router/replica_wrapper.py)). The internal `RunningReplicaInfo` carries a private actor port, which Ray populates from its actor runtime rather than a documented model-server metrics address ([Ray 2.49 type](https://github.com/ray-project/ray/blob/ray-2.49.0/python/ray/serve/_private/common.py#L543-L554), [Ray's actor-port assignment](https://github.com/ray-project/ray/blob/ray-2.49.0/python/ray/serve/_private/deployment_state.py#L1028-L1042)). The deployment provides each URL to the registry from asynchronous startup and shutdown hooks, using public `serve.get_replica_context().replica_id`:

This example shows the lifecycle wiring; backend startup and metrics URL discovery depend on the deployment.

```python
from ray import serve

from furiosa_opt_serve_ray import (
    register_replica_metrics_endpoint,
    remove_replica_metrics_endpoint,
    start_ray_metrics_endpoint_registry,
)

REGISTRY_NAME = "opt-serve-metrics"
REGISTRY_NAMESPACE = "serve"

# Start once on the Ray driver before the Serve application.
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
        # Start or discover this replica's opt-serve backend first.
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

The async registry calls do not block the Serve event loop. A graceful removal deletes the registry entry and clears cached metrics for that ID. If a replica exits before its shutdown hook runs, an unreachable endpoint can use cached metrics for at most `stale_metrics_ttl_s` (one second by default); after that, Ray's candidate order is used. For fixed replica sets, use `StaticMetricsEndpointResolver` with an `endpoints` map from replica ID to metrics URL. Deployments that already manage endpoint discovery elsewhere can pass a custom resolver.

Configure `RayMetricsEndpointResolver` with the registry name and namespace used by the lifecycle hooks above. It checks current registrations before using cached metrics, and the request router clears per-replica scrape state when an ID disappears or has no metrics endpoint.

Use the Ray routing path that matches each frontend:

- `opt-serve` can use `furiosa-opt-serve-ray` to route from its `furiosa_opt_serve_*` metrics, including reserved-token load.
- vLLM can use Ray's built-in queue and prompt-prefix routing. Current Ray upstream also has the vLLM event-based `KVAwareRouter` for block-aware routing.
- SGLang can use Ray's built-in queue and prompt-prefix routing with its `SGLangServer` engine integration; Ray documents community SGLang support as early development.

The opt-serve adapter aggregates and scores metrics as follows:

- It sums request counts and reserved tokens across data-parallel groups.
- It reads process-wide KV-cache utilization.
- Its lower-is-better score is a configurable weighted sum of queued requests, running requests, reserved tokens divided by a token unit, and cache utilization. Weights default to 1 and the token unit defaults to 1024.
- This adapter does not consume KV events or provide exact prefix locality.

Ray LLM's built-in `KVAwareRouter` is a separate, vLLM-specific event path:

- Requests need token IDs so `KVTokenTracker` can track request and replica state through the request lifecycle.
- The vLLM deployment must publish ZeroMQ KV events and provide a replay endpoint.
- Ray's SGLang engine integration does not supply this vLLM event protocol, and there is no opt-serve event adapter. `furiosa-opt-serve-ray` does not implement KV-event routing.

References:

- [Ray Serve custom request routers](https://docs.ray.io/en/latest/serve/advanced-guides/custom-request-router.html)
- [Ray Serve LLM's `PrefixCacheAffinityRouter`](https://docs.ray.io/en/latest/serve/api/doc/ray.serve.llm.request_router.PrefixCacheAffinityRouter.html)
- [Ray Serve LLM's SGLang integration](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html)
- [Ray's `KVAwareRouter`](https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/routing_policies/kv_aware/kv_aware_router.py)
- [Ray's vLLM KV-event adapter](https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/routing_policies/kv_aware/vllm/kv_events.py)
- [llm-d metrics extractor](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md)
- [llm-d KV-event adapters](https://github.com/llm-d/llm-d-router/blob/main/pkg/kvevents/engineadapter/README.md)
