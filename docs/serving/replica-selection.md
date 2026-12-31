# Replica selection

Replica routers choose among servers that are already running. They do not place NPUs or shard model weights. furiosa-opt-serve can use decoder tensor parallelism across chips inside one instance. Its native API refuses decoder pipeline parallelism. Data-parallel groups are independent local execution groups.

## Load telemetry

furiosa-opt-serve owns the replica-load metrics. Their names live in `crates/furiosa-opt-serve/telemetry/replica_load_metrics.toml`, and the Rust build generates exporter constants from that manifest.

| Signal | furiosa-opt-serve series | Labels and meaning |
| --- | --- | --- |
| Queued requests | `furiosa_opt_serve_num_requests_waiting` | `model`, `dp_group`; sum groups for one endpoint |
| Running requests | `furiosa_opt_serve_num_requests_running` | `model`, `dp_group`; sum groups for one endpoint |
| Reserved tokens | `furiosa_opt_serve_num_tokens_reserved` | `model`, `dp_group`; sum groups for one endpoint |
| KV-cache capacity | `furiosa_opt_serve_kv_cache_blocks_capacity` | Process-wide block count |
| KV-cache resident blocks | `furiosa_opt_serve_kv_cache_blocks_resident` | Process-wide block count |
| KV-cache utilization | `furiosa_opt_serve_kv_cache_usage_ratio` | Process-wide resident-to-capacity fraction |

The queue and running names describe the same request states as vLLM 0.31's `vllm:num_requests_waiting` and `vllm:num_requests_running`, and SGLang 0.5.22's `sglang:num_queue_reqs` and `sglang:num_running_reqs`. furiosa-opt-serve keeps its own `furiosa_opt_serve` exporter namespace and Prometheus underscore spelling rather than exporting vendor-prefixed series. Its reserved-token signal is server-specific; vLLM and SGLang expose other token/cache signals. The vLLM `vllm:kv_cache_usage_perc` and SGLang `sglang:token_usage` values are ratios in the range 0 to 1, as is furiosa-opt-serve's `kv_cache_usage_ratio`.

Cache utilization measures capacity pressure. It does not say whether a particular prompt is cached. furiosa-opt-serve's prefix-hit counters report local reuse totals, not per-replica cache contents.

## llm-d Endpoint Picker

llm-d EPP is an Envoy external processing service. Its metrics data source can scrape furiosa-opt-serve `/metrics` and its built-in `core-metrics-extractor` can map furiosa-opt-serve queue and cache-utilization signals to the standard EPP attributes:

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
          queuedRequestsSpec: furiosa_opt_serve_num_requests_waiting
          runningRequestsSpec: furiosa_opt_serve_num_requests_running
          kvUsageSpec: furiosa_opt_serve_kv_cache_usage_ratio
          customMetrics:
            - attributeKey: opt_serve.reserved_tokens
              metricSpec: furiosa_opt_serve_num_tokens_reserved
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

llm-d v1.1 can index furiosa-opt-serve's live prefix residency through its existing vLLM event adapter and snapshot recovery protocol. The publisher emits vLLM MessagePack `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` batches, a per-publisher sequence, and authoritative snapshots. Its shared fixture is decoded by llm-d v1.1's public `VLLMAdapter`, then checked against llm-d's request-side token block hashing.

```toml
[[models]]
alias = "chat-model"
checkpoint = "./checkpoint"
data_parallel = 1

[models.kv_event_publisher]
pod_id = "furiosa-opt-serve-0"
pub_bind_address = "tcp://0.0.0.0:5557"
snapshot_bind_address = "tcp://0.0.0.0:5558"
```

For data-parallel rank `r`, furiosa-opt-serve binds each event socket at its configured base port plus `r`. The llm-d `kv-events-source` discovers the llm-d live and snapshot sockets, decodes standard event batches, and loads a full snapshot on attachment or recovery. It does not use the AI-Dynamo sockets. The Ray adapter consumes the separate AI-Dynamo PUB stream and ROUTER replay socket. Its current supported profile requires data parallel size one. The following fragment uses llm-d v1.1's plugin structure:

```yaml
plugins:
  - type: kv-events-source
    name: furiosa-opt-serve-events
    parameters:
      podDiscoveryConfig:
        podLabelSelector: app=furiosa-opt-serve
        socketPort: 5557
        snapshotSocketPort: 5558
  - type: token-producer
    name: furiosa-opt-serve-tokenizer
    parameters:
      backend: vllm
      modelName: chat-model
      vllm:
        url: http://token-renderer:8000
  - type: forward-prompt-token-ids
    name: furiosa-opt-serve-token-forwarder
    parameters:
      minTokens: 0
  - type: precise-prefix-cache-producer
    name: furiosa-opt-serve-prefix
    parameters:
      kvEventsSourceRef: furiosa-opt-serve-events
      tokenProcessorConfig:
        blockSizeTokens: 16
  - type: prefix-cache-scorer
    name: furiosa-opt-serve-prefix-score
    parameters:
      prefixMatchInfoProducerName: furiosa-opt-serve-prefix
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
      - pluginRef: furiosa-opt-serve-prefix-score
        weight: 10
```

The request side must use the exact token IDs furiosa-opt-serve caches. The llm-d v1.1 `token-producer` uses the configured vLLM `/render` endpoint, and `forward-prompt-token-ids` puts those rendered IDs into `kv_transfer_params.prompt_token_ids` before the request reaches furiosa-opt-serve. The renderer must use the same checkpoint revision, tokenizer, and chat template; its model name and the request's resolved `TargetModel` must match the public model alias in the event topic. This forwarder is an experimental llm-d plugin and requires starting EPP with `--allow-experimental-plugins`.

This profile serves one aggregated furiosa-opt-serve endpoint and does not configure a P/D sidecar or KV-transfer connector. With llm-d v1.1's `bodyFieldsSanitizationPolicy: strip`, caller-supplied `kv_transfer_params` are removed before plugins run; the token forwarder then creates the object with only `prompt_token_ids`. llm-d's forwarder preserves other transfer fields when they are present, so furiosa-opt-serve rejects such fields instead of silently accepting an unsupported P/D request.

furiosa-opt-serve's native cache identity is `(model alias, CheckpointSnapshot.identity(), RequestContext::tenant(), adapter)`. llm-d separates the model alias as its `TargetModel` and reads `cache_salt` from the request body. The event publisher emits the compact JSON string `[checkpoint identity, tenant]` as the first block's `extra_keys` value. The stock EPP config does not derive this salt; place the stdlib-only proxy documented in `integrations/furiosa-opt-serve-cache-salt/README.md` after authentication and before Envoy/EPP. It pins one model alias and revision, then derives the salt from the authenticated request's `user` field. Use `CheckpointSnapshot.identity()` exactly: a local checkpoint resolves to its canonical `file://` path, and a Hub checkpoint resolves to `hf://<owner>/<model>@<pinned commit SHA>`. For requests without an explicit tenant, furiosa-opt-serve uses `default`; llm-d must therefore receive the salt `[checkpoint identity, "default"]`. A salt mismatch is rejected by the private furiosa-opt-serve route before cache lookup.

Configure Envoy to forward the EPP-selected request to furiosa-opt-serve's private `/internal/llm-d/v1/chat/completions` route. It removes `cache_salt` and `kv_transfer_params` before decoding the strict Chat Completions body, uses the forwarded token IDs as the engine prompt, and rejects a salt that does not match the resolved checkpoint identity and `user` tenant (`default` when absent). The ordinary `/v1/chat/completions` route continues to reject these integration fields. Protect the internal route with the existing API key or network policy and allow only the trusted EPP path to call it. The exact profile is text-only with no adapter; multimodal feature and LoRA request parity are not part of this contract.

The event adapter preserves furiosa-opt-serve's native prefix blocks and lets llm-d v1.1 own external replica indexing and scoring. furiosa-opt-serve's native `PagedCache::probe_prefix` and `DpRouter` remain responsible for local data-parallel group selection. The metrics path remains usable independently when the trusted token and cache-salt fields are unavailable.

## Ray Serve

The repository-built `furiosa-opt-serve-ray` wheel connects Ray Serve without Ray Serve LLM to furiosa-opt-serve's real cache events through AI-Dynamo's upstream `SelectionService` 1.8.0. The adapter delegates block hashing, prefix-overlap plus active-token-load scoring, reservation, worker registration, and lifecycle updates to that upstream service. It does not add another score or prefix index.

This adapter is a custom `RequestRouter` for Ray Serve without Ray Serve LLM, not Ray's stock `KVAwareRouter`. Stock `KVAwareRouter` is a Ray Serve LLM integration that receives token IDs through Ray's token channel and subscribes to engine worker events through `KVTokenTracker`. Ray Serve without Ray Serve LLM does not expose that LLMServer protocol for an external furiosa-opt-serve process. The adapter instead calls furiosa-opt-serve's private tokenizer route and forwards its exact IDs to the selected replica. It reuses the same pinned AI-Dynamo `SelectionService` scoring and reservation core used by Ray's `KVTokenTracker`.

Ray's stock `PrefixCacheAffinityRouter` remains available for Ray Serve without Ray Serve LLM, but it is a separate approximate policy: it keeps prompt-text history after dispatch and cannot observe engine eviction, the cache namespace, or whether the KV blocks still exist. It is not part of this exact event-backed adapter.

Build the adapter wheel from the repository and install the generated wheel in the Ray ingress and proxy environments. It is not currently published on PyPI:

```sh
uv build --directory crates/furiosa-opt-serve/python
python -m pip install crates/furiosa-opt-serve/python/dist/furiosa_opt_serve_ray-0.1.0-py3-none-any.whl
```

### Request and cache identity

Before selecting a replica, the router calls `/internal/ray/v1/tokenize` on an available candidate using the dedicated Ray routing key. The furiosa-opt-serve tokenizer and chat template produce the exact prompt token IDs and canonical cache salt. On the selected replica, the proxy posts to the standard `/v1/chat/completions` path with the ordinary Chat Completions fields and a `_furiosa_opt_serve.ray` transport envelope containing those IDs, salt, and SelectionService request ID. furiosa-opt-serve accepts that envelope only when `ray_routing_api_key_env` is configured and the matching `x-furiosa-opt-serve-routing-key` is supplied; it strips the envelope before strict OpenAI request decoding. Ordinary clients keep the standard URL and body. The routing key must be separate from the regular API key.

Configure `ray_routing_api_key_env` at the top level of furiosa-opt-serve's TOML file with the environment variable name for a dedicated secret:

```toml
api_key_env = "FURIOSA_OPT_SERVE_API_KEY"
ray_routing_api_key_env = "FURIOSA_OPT_SERVE_RAY_ROUTING_KEY"
```

The Ray routing secret is mandatory for the adapter's tokenizer request and final routing envelope. Set `routing_api_key_env` in the Ray router configuration if the variable name differs from the default. The secret does not enable KV events by itself; configure the Ray PUB/replay endpoints separately under the model's `kv_event_publisher` section.

The cache salt is furiosa-opt-serve's canonical `[checkpoint identity, tenant]` namespace. The default tenant is `default`; deployments should use the authenticated standard Chat Completions `user` field for tenant isolation. The Ray event serializer tags this value as `dynamo-cache-salt:<salt>` in `extra_keys` and also emits AI-Dynamo's top-level `cache_salt`. The llm-d serializer remains its own profile: it sends the raw salt in vLLM `extra_keys` and serves its snapshot protocol. Both profiles project the same native PrefixIndex journal without maintaining a second index.

### Request lifecycle and supported profile

Each live Serve replica registers its API URL, AI-Dynamo KV PUB and replay endpoints, and an AI-Dynamo `WorkerSequenceEventPublisher`. `FuriosaOptServeKVRequestRouter` uses Ray's public candidate replica IDs to update the SelectionService worker set; removed replicas are deregistered and their indexed KV state is removed by the upstream service. The event PUB carries native block stores/removals, reset events, and the tagged cache namespace. The replay ROUTER provides ordered recovery after a sequence gap.

Set the two optional Ray publisher fields only when enabling the Ray adapter:

```toml
[models.kv_event_publisher]
pod_id = "furiosa-opt-serve-replica-a"
pub_bind_address = "tcp://0.0.0.0:5557"
snapshot_bind_address = "tcp://0.0.0.0:5558"
dynamo_pub_bind_address = "tcp://0.0.0.0:5560"
replay_bind_address = "tcp://0.0.0.0:5561"
```

The AI-Dynamo event pair is optional and must appear together. Keep the existing two-field llm-d config when only llm-d consumes events. Ray endpoints need to be reachable from the router and unique per replica.

The proxy streams the standard Chat Completions response. `mark_prefill_completed_on_first_output` watches the first generated SSE delta and publishes AI-Dynamo's worker prefill-complete lifecycle event. Ray Serve's public `RequestRouter.on_request_completed` callback frees the reservation. Requests must use streaming so SelectionService sees the same prefill-to-decode reservation transition as Ray's upstream `KVTokenTracker`. If a replica proxy skips the lifecycle helper, its reservation is held conservatively until completion and the request is outside this parity profile.

The verified profile is Ray Serve 2.61.0, AI-Dynamo 1.8.0, one model revision and routing group, text Chat Completions, default tenant or authenticated `user`, no LoRA/adapters or tools, and data parallel size one. Multi-tenant namespaces are supported through the canonical salt. Tensor parallelism inside one furiosa-opt-serve process remains supported. Multimodal, LoRA, session affinity, and furiosa-opt-serve DP rank aggregation have not been validated for this adapter. AI-Dynamo brings a substantial base runtime, including `aiohttp`, `aisim`, Kubernetes clients, `msgspec`, `pyzmq`, Redis, Transformers, and `zstandard`; the separate adapter wheel does not install `ray[llm]`, vLLM, or SGLang.

Ray Serve LLM's SGLang engine support is a separate engine integration and does not make stock Ray `KVAwareRouter` accept SGLang or external furiosa-opt-serve events. This PR's Ray adapter targets generic Ray Serve (`ray[serve]`), not `ray.serve.llm`, with furiosa-opt-serve replicas only. Under the pinned Ray 2.61.0 profile, importing `ray.serve.llm` loads OpenAI protocol DTOs from vLLM and falls back to SGLang; import fails when neither engine is installed. The adapter intentionally depends on neither engine, so `LLMConfig.server_cls` cannot be used with this dependency profile. Ray needs to decouple these DTOs from its inference engines before the opt-serve adapter can support that path without adding an engine dependency.

## Upstream references

- [Ray Serve 2.61.0 custom request routers](https://docs.ray.io/en/releases-2.61.0/serve/advanced-guides/custom-request-router.html)
- [Ray Serve LLM `PrefixCacheAffinityRouter`](https://docs.ray.io/en/releases-2.61.0/serve/api/doc/ray.serve.llm.request_router.PrefixCacheAffinityRouter.html)
- [Ray Serve LLM `KVAwareRouter`](https://docs.ray.io/en/releases-2.61.0/serve/llm/user-guides/kv-aware-routing.html)
- [Ray Serve LLM SGLang integration](https://docs.ray.io/en/releases-2.61.0/serve/llm/user-guides/sglang.html)
- [AI-Dynamo 1.8.0 SelectionService](https://github.com/ai-dynamo/dynamo/tree/v1.8.0/lib/router/kv-router)
- [Ray 2.61.0 KV token tracker](https://github.com/ray-project/ray/blob/ray-2.61.0/python/ray/llm/_internal/serve/routing_policies/kv_aware/kv_token_tracker.py)
- [llm-d EPP metrics extractor](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md)
- [llm-d KV-event adapters](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/kvevents/engineadapter/README.md)
- [llm-d KV-event source recovery](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/source/kvevents/README.md)
- [Prometheus metric names](https://prometheus.io/docs/concepts/data_model/#metric-names-and-labels)
- [Prometheus naming practices](https://prometheus.io/docs/practices/naming/)
