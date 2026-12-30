# Replica selection telemetry

`opt-serve`, vLLM, and SGLang expose queue and KV-cache load signals that upstream routers can use to select a server replica. This page defines the shared signal meanings and the llm-d and Ray Serve integration paths.

## Shared signals

`furiosa_opt_models::telemetry::replica_load` owns the shared load meanings and the `opt-serve` metric-name constants. Those constants describe series emitted under `opt_serve_*`; vLLM and SGLang keep their own framework metric names. Prometheus naming guidance uses the producing application's prefix and underscore-separated components, so exported `opt-serve` metrics are not named after the Rust contract crate. Router adapters map each frontend's series to the shared load concepts ([Prometheus naming guidance](https://prometheus.io/docs/practices/naming/)).

| Signal | `opt-serve` | vLLM | SGLang |
| --- | --- | --- | --- |
| Queued requests | `opt_serve_replica_queued_requests` | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` on `/metrics`; `sglang_num_waiting_reqs` on `/v1/loads` |
| Running requests | `opt_serve_replica_running_requests` | `vllm:num_requests_running` | `sglang:num_running_reqs` on `/metrics`; `sglang_num_running_reqs` on `/v1/loads` |
| Reserved tokens | `opt_serve_replica_reserved_tokens` | No gauge; KV events are a separate signal | No native reserved-token gauge |
| KV-cache utilization | `opt_serve_kv_cache_usage_ratio` | `vllm:kv_cache_usage_perc` | `sglang:token_usage` on `/metrics`; `sglang_token_usage` on `/v1/loads` |

The `opt-serve` gauges aggregate as follows:

- Queued requests, running requests, and reserved tokens have `model` and `dp_group` labels. Sum matching series across data-parallel groups for one endpoint.
- KV-cache capacity, resident blocks, and utilization ratio are process-wide gauges.

The upstream vLLM and SGLang metrics keep their native labels and rank aggregation rules. llm-d's built-in extractor handles those rules for `/metrics`.

These signals describe capacity pressure and local reuse separately:

- Cache utilization reports the occupied fraction of cache capacity.
- Prefix-cache hit counters report local reuse totals.
- Neither signal identifies remote KV blocks or provides precise prefix locality. `opt-serve` exports no external KV-block event stream.

The routing signals do not change `/health` or `/ready`. Kubernetes, Ray, or another deployment scheduler still assigns NPU devices.

## llm-d Endpoint Picker

llm-d EPP can scrape all three frontends' `/metrics` endpoints. Its built-in engine configurations already map the native vLLM and SGLang queue, running-request, and cache-utilization metrics. Add one custom engine configuration for `opt-serve` and label its endpoints with `llm-d.ai/engine-type: furiosa-opt-serve`:

```yaml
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
          queuedRequestsSpec: opt_serve_replica_queued_requests
          runningRequestsSpec: opt_serve_replica_running_requests
          kvUsageSpec: opt_serve_kv_cache_usage_ratio
          customMetrics:
            - attributeKey: optserve.reserved_tokens
              metricSpec: opt_serve_replica_reserved_tokens
              aggregation: sum
  - type: inflight-load-producer
    name: backend-token-load
    parameters:
      engineLoadAttributeKey: optserve.reserved_tokens
```

The reserved-token custom metric anchors llm-d's in-flight token load for `opt-serve`. The built-in vLLM and SGLang KV-event adapters can also feed `token-producer`, `precise-prefix-cache-producer`, and `inflight-load-producer` from each engine's native event source. Set `engineType: vllm` or `engineType: sglang` on the corresponding `kv-events-source`; the two wire formats are different. An EPP can run separate event sources for separate engine types.

llm-d EPP integrates with Envoy using ext-proc and owns endpoint scoring. Use its cache-utilization scorer for the metrics above. Use `prefix-cache-scorer` only when the matching backend's KV-event source is configured. There is no opt-serve event adapter in this repository.

## Ray Serve

Ray Serve already balances requests using Ray's per-replica queue state. Ray Serve LLM also exposes the public `PrefixCacheAffinityRouter` (alpha in Ray 2.49), which combines queue length with prompt-text prefix history and works independently of whether the LLM engine is vLLM or SGLang. It does not scrape backend Prometheus metrics or KV events. Current Ray upstream source also contains `KVAwareRouter`, which consumes vLLM KV events for block-aware routing.

`furiosa-opt-ray` is optional when a deployment wants an explicit weighted policy over backend metrics, especially for `opt-serve` signals that Ray does not collect itself. Its public `RequestRouter` ranks by queued requests, running requests, reserved tokens when exported, and KV-cache utilization. It can apply the same metrics score to opt-serve, vLLM, and SGLang, but is not required for basic Ray balancing or the built-in LLM prefix/KV-aware policies. It does not wrap a model server, consume KV events, or assign NPUs. Ray's router API does not define how to find a replica's metrics URL, so the deployment must provide an endpoint resolver:

```python
from ray import serve


@serve.deployment(
    request_router_config={
        "request_router_class": ("furiosa_opt_ray.request_router.ReplicaMetricsRequestRouter"),
        "request_router_kwargs": {
            "endpoint_resolver_class_path": (
                "furiosa_opt_ray.request_router:StaticMetricsEndpointResolver"
            ),
            "endpoint_resolver_kwargs": {
                "endpoints": {
                    "replica-1": "http://10.0.0.11:8080/metrics",
                    "replica-2": "http://10.0.0.12:8080/metrics",
                }
            },
            "metrics_profile": "optserve",
            "model": "Qwen/Qwen3-8B",
        },
    }
)
class ModelServer: ...
```

The included static resolver is suitable for fixed replica sets. Autoscaled deployments must provide a resolver that follows Ray replica creation and removal and returns each live replica's metrics URL. Use `/metrics` for `optserve` and `vllm`; `sglang-loads` must use `/v1/loads?format=prometheus&include=core`.

Choose the profile that matches each frontend:

- `optserve` reads the shared `opt_serve_*` metrics, including the reserved-token gauge.
- `vllm` reads vLLM's native `/metrics` queue, running-request, and cache-utilization metrics. This profile has no reserved-token gauge.
- `sglang-loads` reads queue and cache-utilization values per data-parallel rank. This profile has no reserved-token gauge.

The adapter aggregates and scores metrics as follows:

- It sums request counts and exported reserved tokens across data-parallel groups or ranks.
- It uses the highest reported cache-utilization value for the replica.
- Its lower-is-better score is a configurable weighted sum of queued requests, running requests, reserved tokens divided by a token unit, and cache utilization. Weights default to 1 and the token unit defaults to 1024.
- A frontend without a reserved-token gauge contributes no reserved-token load. The vLLM and SGLang profiles do not read KV events, so they do not provide exact prefix locality.

Ray LLM's built-in `KVAwareRouter` is a separate, vLLM-specific path. It requires request token IDs, `KVTokenTracker`'s replica and request-lifecycle state, and vLLM's ZeroMQ KV-event publisher with a replay endpoint. It has no SGLang or opt-serve event adapter; `furiosa-opt-ray` does not implement that protocol.

References: [Ray Serve custom request routers](https://docs.ray.io/en/latest/serve/advanced-guides/custom-request-router.html), [Ray Serve LLM's `PrefixCacheAffinityRouter`](https://docs.ray.io/en/latest/serve/api/doc/ray.serve.llm.request_router.PrefixCacheAffinityRouter.html), [Ray's `KVAwareRouter`](https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/routing_policies/kv_aware/kv_aware_router.py), [Ray's vLLM KV-event adapter](https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/routing_policies/kv_aware/vllm/kv_events.py), [llm-d metrics extractor](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md), and [llm-d KV-event adapters](https://github.com/llm-d/llm-d-router/blob/main/pkg/kvevents/engineadapter/README.md).
