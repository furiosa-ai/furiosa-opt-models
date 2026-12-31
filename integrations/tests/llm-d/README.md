# llm-d integration contract

These CPU-only tests exercise llm-d v1.1's public Go integration APIs. They pass the Rust-produced vLLM event fixture through `VLLMAdapter` and compare its hashes with `prefixhash.GetBlockHashes`. They also instantiate llm-d's metrics data source, core metrics extractor, and KV-utilization scorer against local furiosa-opt-serve Prometheus endpoints.

The tests stay in Go because the EPP plugin factories, event adapter, and request prefix hash implementation are Go APIs. A Python test could check YAML syntax, but it cannot call these APIs without adding a Go bridge and Go subprocess, which would keep the Go dependency and add another layer.

## Metrics and endpoint profile

Label each furiosa-opt-serve pod with both the EPP engine type and the selector used to discover KV event sockets:

```yaml
metadata:
  labels:
    app: furiosa-opt-serve
    llm-d.ai/engine-type: furiosa-opt-serve
```

The metrics profile is consumed by the test below and uses llm-d's built-in metrics plugins:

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

llm-d uses `llm-d.ai/engine-type` to select metric mappings in `core-metrics-extractor`; `app` selects event publisher pods below. The Go test reads this fenced configuration, creates the public plugin factories, scrapes local metrics endpoints, and checks that the less-utilized endpoint ranks first.

## KV-event profile

Use one immutable model alias for one pinned checkpoint revision. Give a new checkpoint revision a new alias, and use the same alias in furiosa-opt-serve, llm-d's `TargetModel`, and the token producer. The event publisher exposes the vLLM-compatible PUB and snapshot REP sockets:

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

The runnable profile this contract covers uses data parallel size one and one event source per pod. For each group, set llm-d `blockSizeTokens` to the value of `furiosa_opt_serve_kv_cache_block_size_tokens{model="qwen3-8b-r1",dp_group="0"}` from `/metrics`. The value is the native cache quantum and matches the `block_size` in the published events. All groups of an event-enabled model must report the same quantum.

The token producer must use the exact tokenizer, chat template, checkpoint revision, and model alias used by furiosa-opt-serve. The forwarded `prompt_token_ids` must match the IDs cached by the server. An authenticated ingress sets `user` from the authenticated tenant and sets `cache_salt` to that tenant (or `default` when `user` is absent); furiosa-opt-serve rejects mismatches before probing its native cache. The immutable target model alias carries checkpoint revision identity while `cache_salt` isolates tenants.

The KV-aware plugin fragment uses llm-d's vLLM event adapter and token producer:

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
        # Replace with the native cache quantum reported by /metrics above.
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

llm-d v1.1 hashes `TargetModel`, tenant `cache_salt`, and token blocks using its request-side `prefixhash`; the event test compares the parsed event hashes and parent links to `prefixhash.GetBlockHashes`. Its token forwarder adds `kv_transfer_params.prompt_token_ids` before Chat Completions reaches furiosa-opt-serve. The event publisher owns native cache residency and emits `BlockStored`, `BlockRemoved`, `AllBlocksCleared`, and authoritative snapshots in the vLLM-compatible format. furiosa-opt-serve validates that `cache_salt` equals the authenticated `user` value (or `default`) on the standard Chat Completions route.

For data-parallel rank `r`, the event socket binds to the configured base port plus `r`. llm-d v1.1 offsets the event ports using endpoint rank metadata; multi-rank pools must discover one matching endpoint per rank. This test profile supports one rank per endpoint only. The profile is text-only and does not configure P/D transfer or LoRA.

## Run

This directory is a test-only Go module pinned to `github.com/llm-d/llm-d-router` v1.1.0 and `sigs.k8s.io/yaml` v1.6.0. It copies no llm-d source and adds no runtime dependencies to furiosa-opt-serve. CI runs it on a CPU-only GitHub runner with Go 1.27.4.

Run `go test -mod=readonly ./...` from this directory.
