# furiosa-opt-serve-ray

`furiosa-opt-serve-ray` is an optional Ray Serve `RequestRouter` that routes opt-serve replicas from backend Prometheus telemetry. Its name identifies both the backend and integration point. It supplies one profile, `opt-serve`; it does not provide vLLM or SGLang metric profiles.

Ray's existing routing is the preferred path for vLLM and SGLang:

- Ray Serve balances replicas using its own queue state.
- Ray Serve LLM's `PrefixCacheAffinityRouter` adds prompt-text prefix affinity and is independent of the engine backend.
- Current Ray upstream also provides vLLM event-based `KVAwareRouter` for block-aware routing.
- Ray Serve LLM supports SGLang through `SGLangServer`; current upstream describes community SGLang support as early development.

These built-in routers use Ray's routing state or engine-specific KV events. They do not scrape opt-serve's backend Prometheus metrics. `furiosa-opt-serve-ray` fills that gap by scoring opt-serve queued requests, running requests, reserved tokens, and KV-cache utilization. It is not needed for basic Ray deployment or autoscaling, does not wrap a model server, does not consume KV events, and does not assign NPUs. See [replica selection telemetry](../../docs/serving/replica-selection.md) for the integration boundaries.

The shared `ReplicaLoad` model, cache-ratio calculation, and canonical metric names stay in `furiosa-opt-models` because the Rust `furiosa-opt-serve` exporter consumes the same contract. Its Python telemetry binding exposes only the frontend-neutral metric-name API. The Ray-specific resolver, scrape cache, parser, and ranking live in this opt-serve integration package; no Python dependency is added to the Rust `furiosa-opt-serve` crate. The dependency direction is `furiosa-opt-serve-ray` → the `furiosa-opt-models` Python wheel.

Ray Serve is optional because the package can be installed and imported for its metric parser without Ray. Install `furiosa-opt-serve-ray[serve]` in the Ray Serve environment when opt-serve telemetry routing is needed. The deployment must supply an endpoint resolver that maps candidate replica IDs to opt-serve `/metrics` URLs:

- The included static resolver supports fixed replica sets.
- Autoscaled deployments must provide a resolver that follows Ray replica creation and removal and returns each live replica's metrics URL.

The lower-is-better score is a configurable weighted sum of queued requests, running requests, reserved tokens divided by a token unit, and KV-cache utilization. Weights default to 1 and the token unit defaults to 1024. The adapter sums request and token counts across data-parallel groups and uses the process-wide cache-utilization ratio. It does not provide exact prefix locality. For vLLM and SGLang routing, use Ray's built-in routers described above.
