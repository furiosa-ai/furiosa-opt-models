# Replica selection

Replica routers choose among servers that are already running. They do not place NPUs or shard model weights. Opt-serve can use decoder tensor parallelism across chips inside one instance. Its native API refuses decoder pipeline parallelism. Data-parallel groups are independent local execution groups.

## Load telemetry

`furiosa-opt-serve` owns the opt-serve load metrics. The metric names live in [`telemetry/replica_load_metrics.toml`](../../crates/furiosa-opt-serve/telemetry/replica_load_metrics.toml), and its Rust build generates the exporter constants from that manifest.

| Signal | opt-serve series | Labels and meaning |
| --- | --- | --- |
| Queued requests | `furiosa_opt_serve_replica_queued_requests` | `model`, `dp_group`; sum groups for one endpoint |
| Running requests | `furiosa_opt_serve_replica_running_requests` | `model`, `dp_group`; sum groups for one endpoint |
| Reserved tokens | `furiosa_opt_serve_replica_reserved_tokens` | `model`, `dp_group`; sum groups for one endpoint |
| KV-cache capacity | `furiosa_opt_serve_kv_cache_blocks_capacity` | Process-wide block count |
| KV-cache resident blocks | `furiosa_opt_serve_kv_cache_blocks_resident` | Process-wide block count |
| KV-cache utilization | `furiosa_opt_serve_kv_cache_usage_ratio` | Process-wide resident-to-capacity fraction |

The names follow Prometheus metric naming guidance. They use an application prefix and underscores; colons are reserved for recording rules. The vLLM and SGLang adapters keep their upstream names at the integration boundary.

Cache utilization measures capacity pressure. It does not say whether a particular prompt is cached. Opt-serve's prefix-hit counters report local reuse totals, not per-replica cache contents.

## llm-d Endpoint Picker

llm-d EPP is an Envoy external processing service. Its metrics data source can scrape opt-serve `/metrics` and its built-in `core-metrics-extractor` can map opt-serve queue and cache-utilization signals to the standard EPP attributes:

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

llm-d v1.1 can index opt-serve's live prefix residency through its existing vLLM event adapter and snapshot recovery protocol. The publisher emits vLLM MessagePack `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` batches, a per-publisher sequence, and authoritative snapshots. Its shared fixture is decoded by llm-d v1.1's public `VLLMAdapter`, then checked against llm-d's request-side token block hashing.

```toml
[[models]]
alias = "public-model"
checkpoint = "./checkpoint"
data_parallel = 1

[models.kv_event_publisher]
pod_id = "opt-serve-0"
pub_bind_address = "tcp://0.0.0.0:5557"
snapshot_bind_address = "tcp://0.0.0.0:5558"
```

For data-parallel rank `r`, opt-serve binds the live and snapshot sockets at the configured base port plus `r`. The llm-d `kv-events-source` discovers those per-pod sockets, decodes the standard event batches, and loads a full snapshot on attachment or recovery. It does not need a replay socket when snapshot recovery is enabled. The following fragment uses llm-d v1.1's plugin structure:

```yaml
plugins:
  - type: kv-events-source
    name: opt-serve-events
    parameters:
      podDiscoveryConfig:
        podLabelSelector: app=opt-serve
        socketPort: 5557
        snapshotSocketPort: 5558
  - type: token-producer
    name: opt-serve-tokenizer
    parameters:
      backend: vllm
      modelName: public-model
      vllm:
        url: http://token-renderer:8000
  - type: forward-prompt-token-ids
    name: opt-serve-token-forwarder
    parameters:
      minTokens: 0
  - type: precise-prefix-cache-producer
    name: opt-serve-prefix
    parameters:
      kvEventsSourceRef: opt-serve-events
      tokenProcessorConfig:
        blockSizeTokens: 16
  - type: prefix-cache-scorer
    name: opt-serve-prefix-score
    parameters:
      prefixMatchInfoProducerName: opt-serve-prefix
  - type: decode-filter
  - type: max-score-picker
  - type: single-profile-handler
requestHandler:
  bodyFieldsSanitizationPolicy: strip
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: decode-filter
      - pluginRef: max-score-picker
      - pluginRef: opt-serve-prefix-score
        weight: 10
```

The request side must use the exact token IDs opt-serve caches. The llm-d v1.1 `token-producer` uses the configured vLLM `/render` endpoint, and `forward-prompt-token-ids` puts those rendered IDs into `kv_transfer_params.prompt_token_ids` before the request reaches opt-serve. The renderer must use the same checkpoint revision, tokenizer, and chat template; its model name and the request's resolved `TargetModel` must match the public model alias in the event topic. This forwarder is an experimental llm-d plugin and requires starting EPP with `--allow-experimental-plugins`.

This profile serves one aggregated opt-serve endpoint and does not configure a P/D sidecar or KV-transfer connector. With llm-d v1.1's `bodyFieldsSanitizationPolicy: strip`, caller-supplied `kv_transfer_params` are removed before plugins run; the token forwarder then creates the object with only `prompt_token_ids`. llm-d's forwarder preserves other transfer fields when they are present, so opt-serve rejects such fields instead of silently accepting an unsupported P/D request.

Opt-serve's native cache identity is `(model alias, CheckpointSnapshot.identity(), RequestContext::tenant(), adapter)`. llm-d separates the model alias as its `TargetModel` and reads `cache_salt` from the request body. The event publisher emits the compact JSON string `[checkpoint identity, tenant]` as the first block's `extra_keys` value. The stock EPP config does not derive this salt; place the stdlib-only [`furiosa-opt-serve-cache-salt` proxy](../../integrations/furiosa-opt-serve-cache-salt/README.md) after authentication and before Envoy/EPP. It pins one model alias and revision, then derives the salt from the authenticated request's `user` field. Use `CheckpointSnapshot.identity()` exactly: a local checkpoint resolves to its canonical `file://` path, and a Hub checkpoint resolves to `hf://<owner>/<model>@<pinned commit SHA>`. For requests without an explicit tenant, opt-serve uses `default`; llm-d must therefore receive the salt `[checkpoint identity, "default"]`. A salt mismatch is rejected by the private opt-serve route before cache lookup.

Configure Envoy to forward the EPP-selected request to opt-serve's private `/internal/llm-d/v1/chat/completions` route. It removes `cache_salt` and `kv_transfer_params` before decoding the strict Chat Completions body, uses the forwarded token IDs as the engine prompt, and rejects a salt that does not match the resolved checkpoint identity and `user` tenant (`default` when absent). The ordinary `/v1/chat/completions` route continues to reject these integration fields. Protect the internal route with the existing API key or network policy and allow only the trusted EPP path to call it. The exact profile is text-only with no adapter; multimodal feature and LoRA request parity are not part of this contract.

The event adapter preserves opt-serve's native prefix blocks and lets llm-d v1.1 own external replica indexing and scoring. Opt-serve's native `PagedCache::probe_prefix` and `DpRouter` remain responsible for local data-parallel group selection. The metrics-only path is usable independently when the trusted token and cache-salt fields are unavailable.

## Ray Serve

Ray's public `PrefixCacheAffinityRouter` is available for plain Ray Serve deployments. It considers Ray's queue state and a router-maintained prompt-text prefix tree. Configure the built-in router directly:

```python
from ray import serve
from ray.serve.config import RequestRouterConfig
from ray.serve.llm.request_router import PrefixCacheAffinityRouter


@serve.deployment(
    request_router_config=RequestRouterConfig(
        request_router_class=PrefixCacheAffinityRouter,
    ),
)
class OptServeDeployment:
    async def __call__(self, request):
        return await forward_to_opt_serve(request)
```

This is prompt-history affinity, not an exact read of opt-serve's KV cache. The router inserts request text after dispatch and cannot see opt-serve cache eviction or cache namespace state. Replica removal updates Ray's candidate set, while text history can still produce false cache-affinity predictions. Use this policy when prompt text commonly repeats and treat it as an affinity hint.

Ray's public `KVAwareRouter` uses an established exact-overlap plus active token-load score for Ray Serve LLM deployments. Ray LLM tokenizes at ingress, consumes each engine's KV events, and stages tokens for the selected engine. Its current event path is vLLM-specific. A standalone opt-serve process cannot advertise Ray LLM's KV-event routing metadata or receive its staged token channel through the public plain Serve `RequestRouter` interface. Connecting `KVAwareRouter` to opt-serve would require a separate Ray LLM server/engine integration.

Ray Serve LLM also has a separate SGLang engine integration; that identifies an engine backend and does not add SGLang support to Ray's vLLM-specific `KVAwareRouter`. Ray's prompt-text affinity router can run without either engine-specific event path.

## Upstream references

- [Ray Serve custom request routers](https://docs.ray.io/en/latest/serve/advanced-guides/custom-request-router.html)
- [Ray Serve LLM `PrefixCacheAffinityRouter`](https://docs.ray.io/en/latest/serve/api/doc/ray.serve.llm.request_router.PrefixCacheAffinityRouter.html)
- [Ray Serve LLM `KVAwareRouter`](https://docs.ray.io/en/latest/serve/llm/user-guides/kv-aware-routing.html)
- [Ray Serve LLM SGLang integration](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html)
- [llm-d EPP metrics extractor](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md)
- [llm-d KV-event adapters](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/kvevents/engineadapter/README.md)
- [llm-d KV-event source recovery](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/source/kvevents/README.md)
- [Prometheus metric names](https://prometheus.io/docs/concepts/data_model/#metric-names-and-labels)
- [Prometheus naming practices](https://prometheus.io/docs/practices/naming/)
