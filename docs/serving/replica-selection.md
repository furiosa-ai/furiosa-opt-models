# Replica selection

Replica selection chooses among running servers; it does not place NPUs or shard model weights. furiosa-opt-serve uses tensor parallelism within one instance, treats data-parallel groups as independent local workers, and does not support pipeline parallelism.

## Load telemetry

furiosa-opt-serve exposes these load metrics at `/metrics`:

| Signal | Metric | Labels and meaning |
| --- | --- | --- |
| Queued requests | `furiosa_opt_serve_num_requests_waiting` | `model`, `dp_group`; sum groups for one endpoint |
| Running requests | `furiosa_opt_serve_num_requests_running` | `model`, `dp_group`; sum groups for one endpoint |
| Reserved tokens | `furiosa_opt_serve_num_tokens_reserved` | `model`, `dp_group`; sum groups for one endpoint |
| KV-cache capacity | `furiosa_opt_serve_kv_cache_blocks_capacity` | Process-wide block count |
| KV-cache resident blocks | `furiosa_opt_serve_kv_cache_blocks_resident` | Process-wide block count |
| KV-cache utilization | `furiosa_opt_serve_kv_cache_usage_ratio` | Process-wide resident-to-capacity fraction |
| Native cache token quantum | `furiosa_opt_serve_kv_cache_block_size_tokens` | `model`, `dp_group` |

The queue and running states match vLLM 0.31 (`num_requests_waiting`, `num_requests_running`) and SGLang 0.5.22 (`num_queue_reqs`, `num_running_reqs`). Reserved-token load is server-specific. Cache utilization is a 0–1 capacity ratio, not prompt locality.

When KV events are enabled, the token-quantum metric reports the least common multiple of decoder cache pool block sizes. It matches event `block_size`; startup rejects data-parallel groups with different quanta.

## llm-d Endpoint Picker

llm-d EPP can use furiosa-opt-serve metrics and its vLLM-compatible KV-event publisher. The profiles and request identity contract are documented in `integrations/tests/llm-d/README.md`; Go tests cover llm-d's public metrics and event APIs. furiosa-opt-serve retains native cache residency and local data-parallel selection.

## Ray Serve

An operator can configure generic Ray Serve to forward standard Chat Completions HTTP requests to furiosa-opt-serve. This repository adds no Ray adapter. Generic Ray Serve does not use furiosa-opt-serve metrics or KV events and does not combine arbitrary furiosa-opt-serve and vLLM deployments into one cache-aware pool. Use llm-d EPP for KV-aware endpoint selection.

## Upstream references

- [Ray Serve deployments](https://docs.ray.io/en/releases-2.61.0/serve/index.html)
- [llm-d EPP metrics extractor](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md)
- [llm-d v1.1 request prefix hashing](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash/hashing.go)
- [llm-d KV-event adapters](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/kvevents/engineadapter/README.md)
- [llm-d KV-event source recovery](https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/datalayer/source/kvevents/README.md)
- [Prometheus naming practices](https://prometheus.io/docs/practices/naming/)
