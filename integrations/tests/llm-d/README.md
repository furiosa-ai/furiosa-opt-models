# llm-d integration contract

The CPU-only Go tests exercise llm-d v1.1's public metrics plugins, `VLLMAdapter`, and `prefixhash` APIs using local Prometheus endpoints and a Rust-produced event fixture. They stay in Go because Python would need a Go bridge and subprocess to test these APIs.

## Metrics EPP profile

Label each furiosa-opt-serve pod with both the EPP engine type and the selector used to discover KV event sockets:

```yaml
metadata:
  labels:
    app: furiosa-opt-serve
    llm-d.ai/engine-type: furiosa-opt-serve
```

The metrics test reads this complete EPP configuration, instantiates llm-d's plugins, scrapes two local endpoints, and checks that the less-utilized endpoint ranks first:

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

`llm-d.ai/engine-type` selects metric mappings; `app` selects event publisher pods.

## KV-event configuration

Pin each model alias to one checkpoint revision and use that alias in furiosa-opt-serve, llm-d's `TargetModel`, and the token producer. The publisher exposes vLLM-compatible PUB and snapshot REP sockets:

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

Use one data-parallel rank per endpoint. Set llm-d `blockSizeTokens` to the integer reported by `furiosa_opt_serve_kv_cache_block_size_tokens{model="qwen3-8b-r1",dp_group="0"}` at `/metrics`. It must match event `block_size`; startup rejects event-enabled groups with different quanta.

Use the same tokenizer and chat template as furiosa-opt-serve so forwarded `prompt_token_ids` match its cache. The authenticated ingress sets `user` from the tenant and `cache_salt` to the same value, or `default` when `user` is absent.

Add these llm-d vLLM event and token plugins to the EPP profile that enables prefix-cache scoring. Replace the quantum placeholder with the metric value above:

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
        blockSizeTokens: <native-cache-quantum>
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

The forwarder adds `kv_transfer_params.prompt_token_ids` before Chat Completions reaches furiosa-opt-serve. llm-d hashes `TargetModel`, `cache_salt`, and token blocks; the Go test compares event block hashes and parent links with llm-d's request hash API. The publisher emits vLLM-compatible store, remove, and clear events plus authoritative snapshots. The standard Chat Completions route validates `cache_salt` against `user` (or `default`).

For rank `r`, event sockets bind to the configured base ports plus `r`; llm-d v1.1 derives these offsets from endpoint rank metadata. Multi-rank pools must discover one matching endpoint per rank. This profile is text-only and does not configure P/D transfer or LoRA.

## Run

This test-only Go module pins llm-d v1.1.0 and `sigs.k8s.io/yaml` v1.6.0. It copies no llm-d source and adds no runtime dependency to furiosa-opt-serve. CI runs it on a CPU-only runner with Go 1.27.4.

Run `go test -mod=readonly ./...` from this directory.
