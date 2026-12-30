# furiosa-opt-ray

`furiosa-opt-ray` is an optional, metrics-based `RequestRouter` for advanced Ray Serve replica selection. It adds a configurable weighted score over backend queue, running-request, reserved-token, and KV-cache-utilization metrics; it is not needed for basic Ray balancing or autoscaling, does not wrap a model server, and does not assign NPUs.

The adapter supports three metrics profiles:

- `opt-serve` reads the shared `furiosa_opt_models_*` metrics, including reserved-token load.
- `vllm` reads vLLM's native queue, running-request, and cache-utilization metrics.
- `sglang-loads` reads SGLang queue and cache-utilization metrics from `/v1/loads?format=prometheus&include=core`.

Ray Serve's built-in queue router or Ray Serve LLM's public `PrefixCacheAffinityRouter` may be enough when Ray queue state and prompt-text prefix history meet the deployment's needs. `PrefixCacheAffinityRouter` is independent of the engine backend. Ray Serve LLM also has an SGLang engine integration through `SGLangServer`; current Ray upstream describes community SGLang support as early development. Engine support is separate from router support: the built-in `PrefixCacheAffinityRouter` can route requests to Ray replicas, while Ray LLM's event-based `KVAwareRouter` is a separate vLLM-only path. This package is useful when a deployment needs a weighted score from backend Prometheus metrics, especially opt-serve metrics that Ray does not collect by default.

The adapter reads canonical metric names from the frontend-neutral `furiosa-opt-models` Python telemetry API and maps frontend-specific Prometheus profiles to the Rust-owned load semantics. Per-replica snapshots and Ray-specific ranking stay in Python; metric values do not cross the Rust binding. The dependency direction is `furiosa-opt-ray` → the `furiosa-opt-models` Python wheel. `furiosa-opt-serve` remains Rust-only, and neither the vLLM nor SGLang plugin depends on this package.

Ray Serve is optional because the package can be installed and imported for its metric parser without Ray. Install `furiosa-opt-ray[serve]` in the Ray Serve environment when metrics-based routing is needed. The deployment must supply an endpoint resolver that maps candidate replica IDs to the correct metrics URL:

- The included static resolver supports fixed replica sets.
- Autoscaled deployments must provide a resolver that follows replica creation and removal and returns each live replica's metrics URL.
- The `sglang-loads` profile uses `/v1/loads?format=prometheus&include=core`; the other profiles use `/metrics`.

The score is a configurable weighted sum of queued requests, running requests, reserved tokens divided by a token unit, and KV-cache utilization. Weights default to 1 and the token unit defaults to 1024. Profiles without a reserved-token gauge contribute no token load. The adapter does not consume vLLM or SGLang KV events and does not provide exact prefix locality. See [replica selection telemetry](../../docs/serving/replica-selection.md) for signal meanings, metric names, and integration limits.
