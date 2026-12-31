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
| Native cache token quantum | `furiosa_opt_serve_kv_cache_block_size_tokens` | `model`, `dp_group`; emitted only when KV events are enabled |

The queue and running names describe the same request states as vLLM 0.31's `vllm:num_requests_waiting` and `vllm:num_requests_running`, and SGLang 0.5.22's `sglang:num_queue_reqs` and `sglang:num_running_reqs`. furiosa-opt-serve keeps its own `furiosa_opt_serve` exporter namespace and Prometheus underscore spelling rather than exporting vendor-prefixed series. Its reserved-token signal is server-specific; vLLM and SGLang expose other token/cache signals. The vLLM `vllm:kv_cache_usage_perc` and SGLang `sglang:token_usage` values are ratios in the range 0 to 1, as is furiosa-opt-serve's `kv_cache_usage_ratio`.

When the KV-event publisher is configured, `kv_cache_block_size_tokens` reports the native prefix-cache quantum for each DP group. It is the least common multiple of the decoder's paged-cache pool block sizes and matches the `block_size` in published events. All DP groups for an event-enabled model must report the same quantum; startup rejects a model whose groups differ.

Cache utilization measures capacity pressure. It does not say whether a particular prompt is cached. furiosa-opt-serve's prefix-hit counters report local reuse totals, not per-replica cache contents.

## llm-d Endpoint Picker

llm-d EPP is an Envoy external processing service. Its metrics data source can scrape furiosa-opt-serve `/metrics` and its built-in `core-metrics-extractor` can map furiosa-opt-serve queue and cache-utilization signals to the standard EPP attributes:

Label each furiosa-opt-serve pod with the extractor's engine type. Without this label, llm-d uses its default vLLM metric mapping:

```yaml
metadata:
  labels:
    app: furiosa-opt-serve
    llm-d.ai/engine-type: furiosa-opt-serve
```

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

llm-d v1.1 can index furiosa-opt-serve's live prefix residency through its existing vLLM event adapter and snapshot recovery protocol. The publisher emits vLLM MessagePack `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` batches, a per-publisher sequence, and authoritative snapshots. Its shared fixture is decoded by llm-d v1.1's public `VLLMAdapter`.

Use an immutable target model alias for each pinned checkpoint revision. In this example, `qwen3-8b-r1` means one exact Qwen 3 8B checkpoint revision; configure the same alias in furiosa-opt-serve, llm-d's `TargetModel`, and the tokenizer plugin. Give a new checkpoint revision a new alias. llm-d v1.1 includes `TargetModel` and request `cache_salt` in the first block hash, so the immutable alias isolates revisions while tenant `cache_salt` isolates users.

```toml
[[models]]
alias = "qwen3-8b-r1"
checkpoint = "./checkpoint"
revision = "<40-character Hub commit SHA>"
data_parallel = 1

[models.kv_event_publisher]
pod_id = "furiosa-opt-serve-0"
pub_bind_address = "tcp://0.0.0.0:5557"
snapshot_bind_address = "tcp://0.0.0.0:5558"
```

For data-parallel rank `r`, furiosa-opt-serve binds each event socket at its configured base port plus `r`. llm-d v1.1 offsets the event ports using the endpoint's rank index, so a multi-rank deployment must expose one discovered endpoint per rank with matching rank metadata. The runnable EPP profile below uses `data_parallel = 1` and one event source per FOS pod; it does not configure a multi-rank endpoint pool. The llm-d `kv-events-source` discovers the live and snapshot sockets, decodes the standard vLLM-compatible event batches, and loads a full snapshot on attachment or recovery.

The following fragment uses llm-d v1.1's plugin structure:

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
      modelName: qwen3-8b-r1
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
        # Set this to the value reported for model=qwen3-8b-r1, dp_group=0 below.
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

The `16` above is an example value only. Before applying the profile, scrape `/metrics` and copy the `furiosa_opt_serve_kv_cache_block_size_tokens{model="qwen3-8b-r1",dp_group="0"}` value into `blockSizeTokens`. It must equal the native quantum reported by every DP group and the event `block_size`. The event publisher cannot serve prompt-prefix matches when llm-d hashes a different token block size.

This profile serves one aggregated furiosa-opt-serve endpoint and does not configure a P/D sidecar or KV-transfer connector. With llm-d v1.1's `bodyFieldsSanitizationPolicy: strip`, caller-supplied `kv_transfer_params` are removed before plugins run; the token forwarder then creates the object with only `prompt_token_ids`. The policy preserves `cache_salt`, which is a request namespace field rather than a KV-transfer field. llm-d's forwarder preserves other transfer fields when they are present, so furiosa-opt-serve rejects such fields instead of silently accepting an unsupported P/D request.

furiosa-opt-serve's native cache identity remains `(model alias, CheckpointSnapshot.identity(), RequestContext::tenant(), adapter)`. llm-d v1.1 hashes its resolved `TargetModel` together with the request `cache_salt`. The immutable alias carries the checkpoint revision; `cache_salt` is the authenticated request's `user` tenant (or `default` when absent). The event publisher emits that tenant string in the first block's `extra_keys`, matching llm-d's request-side hash. The standard Chat Completions request must carry both `user` and the same nonempty `cache_salt`. The authenticated ingress must set `user` from the authenticated tenant and set `cache_salt` to that same value before llm-d computes prefix scores, then preserve both fields to furiosa-opt-serve. The server validates the supplied salt against `user` (or `default`) before probing its native cache. Keep the full checkpoint-and-tenant identity internally; the tenant-only external salt is safe because each target model alias is pinned to exactly one checkpoint revision.

For tenant `tenant-a`, the request that reaches furiosa-opt-serve after token forwarding has this shape:

```json
{
  "model": "qwen3-8b-r1",
  "user": "tenant-a",
  "cache_salt": "tenant-a",
  "messages": [{"role": "user", "content": "Hello"}],
  "kv_transfer_params": {"prompt_token_ids": [11, 12, 13]}
}
```

When `user` is absent, set `cache_salt` to `default`.

Forward the EPP-selected request to the standard `/v1/chat/completions` route. The `cache_salt` and `kv_transfer_params.prompt_token_ids` fields provide llm-d context and are removed before strict Chat Completions decoding; furiosa-opt-serve uses the forwarded token IDs as the engine prompt. The existing `api_key_env` bearer authentication protects the route when enabled. The exact profile is text-only with no adapter; multimodal feature and LoRA request parity are not part of this contract.

The event publisher projects resident native token blocks into the exact xxhash chain used by llm-d v1.1 `prefixhash`: the initial hash includes length-prefixed target model and cache salt, and each block hash chains its token IDs with the preceding hash. This lets llm-d match event blocks against the same request-side prompt hashes. furiosa-opt-serve's native `PagedCache::probe_prefix` and `DpRouter` remain responsible for local data-parallel group selection. The metrics path remains usable independently of token and cache-salt request fields.

## Ray Serve

furiosa-opt-serve exposes a standard OpenAI-compatible HTTP API that can sit behind generic Ray Serve. The runnable wrapper in `examples/ray/serve_opt_serve.py` runs one `furiosa-opt-serve` child process inside each Serve replica and forwards the incoming HTTP request and streamed response. Ray's built-in router distributes requests among those deployment replicas; the example does not define a request router or scoring policy.

Install `ray[serve]` and `httpx` in the Ray environment. Install `furiosa-opt-serve` and stage the same model and TOML config path on each Ray node with the NPU resource. Configure the child server to bind a loopback address. Advertise one custom Ray resource per eligible NPU node and start the example with that resource name:

```toml
bind = "127.0.0.1:8000"

[[models]]
alias = "qwen3-8b-r1"
checkpoint = "/models/qwen3-8b-r1"
chips = [0]
```

```sh
python examples/ray/serve_opt_serve.py \\
  --config /etc/furiosa-opt-serve.toml \\
  --replicas 4 \\
  --npu-resource furiosa_opt_serve
```

The example sets `max_replicas_per_node=1`, so each FOS process gets the same local chip IDs on a different eligible host and can bind the same loopback port. Every selected host must have the binary, model path, config path, and the named Ray resource. The wrapper waits for `/ready` before accepting requests and terminates the child when its Ray Serve replica shuts down. Its mocked contract tests live beside the llm-d integration tests under `integrations/tests/ray` and verify request streaming and child lifecycle.

This is ordinary request/load routing. Generic Ray Serve does not subscribe to furiosa-opt-serve KV events or automatically use `/metrics` to score replicas. The event publisher remains a vLLM-compatible provider for event consumers such as llm-d. The `/health` and `/ready` routes support health checks, `/metrics` exposes process load for scraping, and `/tokenize` renders chat with the configured model tokenizer and template before an external selector chooses a replica. `/tokenize` returns only `prompt_token_ids`; the caller supplies the authenticated tenant as `user` and the matching tenant-only `cache_salt` on the standard generation request. When `user` is absent, that salt is `default`.

Ray's stock KV-aware routing is part of Ray Serve LLM and requires its LLM server/tokenization and KV-token-tracker interfaces. That path does not currently accept an external furiosa-opt-serve process as a generic backend. Generic Ray Serve routes among replicas of one deployment; it has no public common worker pool that combines arbitrary furiosa-opt-serve and vLLM deployments for cache-aware selection. This configuration therefore does not provide cache-aware replica selection or mixed furiosa-opt-serve/vLLM pools. Use a standard Chat Completions request and the default router when ordinary load distribution is sufficient; use llm-d's event integration when KV-aware endpoint selection is required.

Configure the standard API key for non-loopback service endpoints in furiosa-opt-serve:

```toml
api_key_env = "FURIOSA_OPT_SERVE_API_KEY"
```

When the key is enabled, Ray ingress requests must send the same Bearer credential to `/v1/chat/completions`; `/tokenize` is also protected. The key is read from the named environment variable and is never stored in the TOML file.

The event publisher exposes only the vLLM-compatible PUB stream and snapshot REP socket:

```toml
[[models]]
alias = "qwen3-8b-r1"
checkpoint = "./checkpoint"
revision = "<40-character Hub commit SHA>"

[models.kv_event_publisher]
pod_id = "furiosa-opt-serve-0"
pub_bind_address = "tcp://0.0.0.0:5557"
snapshot_bind_address = "tcp://0.0.0.0:5558"
```

Use a revision-pinned model alias and create a new alias for a new checkpoint revision. This keeps llm-d's model identity stable while the tenant-only request `cache_salt` isolates tenants. An authenticated ingress should set `user` from its authenticated tenant and set `cache_salt` to the same value (or `default` when `user` is absent). furiosa-opt-serve validates that equality on the standard `/v1/chat/completions` route before using forwarded `kv_transfer_params.prompt_token_ids`. Keep the full model revision and tenant in furiosa-opt-serve's native cache identity.

## Upstream references

- [Ray Serve 2.61.0 deployments](https://docs.ray.io/en/releases-2.61.0/serve/index.html)
- [Ray Serve 2.61.0 deployment options](https://docs.ray.io/en/releases-2.61.0/serve/api/doc/ray.serve.deployment.Deployment.options.html)
- [Ray Serve 2.61.0 custom request routers](https://docs.ray.io/en/releases-2.61.0/serve/advanced-guides/custom-request-router.html)
- [Ray Serve LLM KV-aware routing](https://docs.ray.io/en/releases-2.61.0/serve/llm/user-guides/kv-aware-routing.html)
- [Ray 2.61.0 KV token tracker](https://github.com/ray-project/ray/blob/ray-2.61.0/python/ray/llm/_internal/serve/routing_policies/kv_aware/kv_token_tracker.py)
- [llm-d EPP metrics extractor](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md)
- [llm-d v1.1 request prefix hashing](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash/hashing.go)
- [llm-d KV-event adapters](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/kvevents/engineadapter/README.md)
- [llm-d KV-event source recovery](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/source/kvevents/README.md)
- [Prometheus metric names](https://prometheus.io/docs/concepts/data_model/#metric-names-and-labels)
- [Prometheus naming practices](https://prometheus.io/docs/practices/naming/)
