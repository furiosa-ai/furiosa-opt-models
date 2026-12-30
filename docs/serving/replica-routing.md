# Replica routing telemetry

`furiosa-opt-serve` exports Prometheus metrics for an upstream router to compare server replicas.
The same metric names and units are defined in `furiosa_opt_models::serving::routing` so other
Rust frontends can expose the same contract.

| Metric | Type | Meaning |
| --- | --- | --- |
| `opt_serve_routing_queued_requests` | Gauge | Generation requests waiting for admission to the continuous-batching scheduler. It excludes HTTP requests still in preprocessing. |
| `opt_serve_routing_running_requests` | Gauge | Generation requests admitted to the continuous-batching scheduler. |
| `opt_serve_routing_reserved_tokens` | Gauge | Prompt and generated tokens held by live routing leases. |
| `opt_serve_kv_cache_usage_ratio` | Gauge | Resident KV-cache blocks divided by total block capacity, from 0 to 1. |
| `opt_engine_kv_cache_blocks_resident` | Gauge | Resident KV-cache blocks. |
| `opt_engine_kv_cache_blocks_capacity` | Gauge | Total KV-cache block capacity. |

The routing gauges have `model` and `dp_group` labels. An upstream router should sum queued,
running, and reserved-token samples across the groups for one server endpoint. Cache occupancy is
process-wide. Prefix-cache hit-token counters remain separate: they report local reuse totals and
do not reveal token-block identities or provide a remote prefix index.

`/metrics` is the Prometheus text endpoint. `/health` and `/ready` retain their health semantics;
the routing metrics do not affect readiness. The scheduler which assigns NPU devices remains the
responsibility of Kubernetes, Ray, or another deployment scheduler.

## llm-d Router

The llm-d Endpoint Picker can scrape `/metrics` using its configurable Prometheus metrics source.
Add a custom engine mapping for opt-serve and use queue and cache-utilization signals for
distribution. Replace `my-opt-serve` with the engine-type label on the model-server endpoints:

```yaml
plugins:
  - type: endpoint-health-filter
  - name: queue-scorer
    type: endpoint-attribute-scorer
    parameters:
      attributeKey: WaitingQueueSize
      algorithm:
        type: linear_lower_is_better
        normalization:
          adaptiveRange: {}
  - name: cache-pressure-scorer
    type: endpoint-attribute-scorer
    parameters:
      attributeKey: KVCacheUsagePercent
      algorithm:
        type: linear_lower_is_better
        normalization:
          fixedRange:
            min: 0
            max: 1
  - name: backend-token-load
    type: inflight-load-producer
    parameters:
      engineLoadAttributeKey: optserve.reserved_tokens
  - name: token-load-scorer
    type: token-load-scorer
    parameters:
      inFlightLoadProducerName: backend-token-load
      queueThresholdTokens: 262144
  - type: metrics-data-source
    parameters:
      scheme: http
      path: /metrics
  - type: core-metrics-extractor
    parameters:
      engineConfigs:
        - name: my-opt-serve
          queuedRequestsSpec: opt_serve_routing_queued_requests
          runningRequestsSpec: opt_serve_routing_running_requests
          kvUsageSpec: opt_serve_kv_cache_usage_ratio
          customMetrics:
            - attributeKey: optserve.reserved_tokens
              metricSpec: opt_serve_routing_reserved_tokens
              aggregation: sum
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
        weight: 2
      - pluginRef: cache-pressure-scorer
        weight: 1
      - pluginRef: token-load-scorer
        weight: 2
```

The custom metric anchors llm-d's in-flight token load to the live reservations reported by
opt-serve; the token-load scorer also includes the incoming request's token estimate. Configure
llm-d's tokenizer to match the served model. This enables token, queue, and cache-utilization
routing. Do not add llm-d's `prefix-cache-scorer` for opt-serve on the basis of these metrics:
precise prefix routing needs cache-block events, and opt-serve does not currently publish an llm-d
vLLM or SGLang KV-event stream. llm-d EPP itself integrates with Envoy through ext-proc; it owns
request scoring and the Envoy configuration.

## Ray Serve

Ray Serve's Python `RequestRouter` extension point lets an application implement replica choice in
`choose_replicas(candidate_replicas, pending_request)`. Ray LLM's built-in `KVAwareRouter` also
reads request token IDs through `KVTokenTracker`, but that tracker indexes engine KV events from
its current vLLM ZeroMQ publisher/replay adapter. opt-serve exposes Prometheus load metrics and
does not implement Ray's worker lifecycle, event-index, or vLLM ZeroMQ contracts. Therefore the
built-in Ray LLM `KVAwareRouter` cannot use opt-serve's prefix cache directly. A Ray deployment
can use its own `RequestRouter` for load routing when it has a deployment-specific way to associate
each Ray replica with its opt-serve metrics endpoint; this repository does not define such a
replica-discovery protocol.

References: [Ray Serve custom request routers](https://docs.ray.io/en/latest/serve/advanced-guides/custom-request-router.html),
[Ray's KVAwareRouter](https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/routing_policies/kv_aware/kv_aware_router.py),
[Ray's vLLM KV event adapter](https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/routing_policies/kv_aware/vllm/kv_events.py),
[llm-d metrics source](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/datalayer/source/metrics/README.md),
and [llm-d EPP architecture](https://github.com/llm-d/llm-d-router/blob/main/README.md).
