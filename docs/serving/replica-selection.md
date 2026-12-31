# Replica selection

Replica routers choose among servers that are already running. They do not place NPUs or shard model weights. furiosa-opt-serve can use decoder tensor parallelism across chips inside one instance. Its native API refuses decoder pipeline parallelism. Data-parallel groups are independent local execution groups.

## Load telemetry

furiosa-opt-serve owns its replica-load metric names in `crates/furiosa-opt-serve/src/telemetry/replica_load.rs`.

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

llm-d EPP uses furiosa-opt-serve's metrics and its vLLM-compatible KV-event publisher. The tested endpoint labels and llm-d v1.1 configuration live in `integrations/tests/llm-d/README.md`; the Go integration test parses that configuration and calls llm-d's public plugin factories, event adapter, and request hash implementation.

The supported cache-aware profile uses one event source per furiosa-opt-serve pod and data parallel size one. Model aliases must be pinned to one checkpoint revision. The request's `cache_salt` must equal its authenticated `user` tenant (or `default` when absent); furiosa-opt-serve validates that equality before using the forwarded token IDs. The integration README documents the event block-size and tokenizer requirements.

The publisher emits the vLLM-compatible `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` events and authoritative snapshots. Its prefix hashes follow llm-d v1.1's request-side `prefixhash`; furiosa-opt-serve retains native cache residency and data-parallel selection as its own responsibility.

## Ray Serve

An operator can configure a generic Ray Serve deployment to forward standard Chat Completions HTTP requests to a furiosa-opt-serve endpoint. This repository ships no Ray runtime adapter, deployment wrapper, or cache-aware router. The shared HTTP contract is covered by the Chat Completions tests in `crates/furiosa-opt-serve/src/api/http/server.rs`; because this PR adds no Ray-specific runtime code, it has no Ray adapter test. Generic Ray Serve does not consume furiosa-opt-serve KV events or metrics, and it does not combine arbitrary furiosa-opt-serve and vLLM deployments into one cache-aware worker pool. Use llm-d EPP when KV-aware endpoint selection is required.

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
