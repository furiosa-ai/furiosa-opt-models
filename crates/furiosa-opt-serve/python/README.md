# furiosa-opt-serve-ray

`furiosa-opt-serve-ray` is an optional Ray Serve `RequestRouter` that routes opt-serve replicas from backend Prometheus telemetry. Its name identifies both the backend and integration point. It supplies one profile, `opt-serve`; it does not provide vLLM or SGLang metric profiles.

Ray's existing routing is the preferred path for vLLM and SGLang:

- Ray Serve balances replicas using its own queue state.
- Ray Serve LLM's `PrefixCacheAffinityRouter` adds prompt-text prefix affinity and is independent of the engine backend.
- Current Ray upstream also provides vLLM event-based `KVAwareRouter` for block-aware routing.
- Ray Serve LLM supports SGLang through `SGLangServer`; current upstream describes community SGLang support as early development.

These built-in routers use Ray's routing state or engine-specific KV events. They do not scrape opt-serve's backend Prometheus metrics. `furiosa-opt-serve-ray` fills that gap by scoring opt-serve queued requests, running requests, reserved tokens, and KV-cache utilization. It is not needed for basic Ray deployment or autoscaling, does not wrap a model server, does not consume KV events, and does not assign NPUs. See [replica selection telemetry](../../../docs/serving/replica-selection.md) for the integration boundaries.

The Rust `ReplicaLoad` model, cache-ratio calculation, and metric exporter belong to `furiosa-opt-serve`. The Prometheus series names have one source in `furiosa_opt_serve_ray/replica_load_metrics.toml`: Cargo's build script generates the Rust constants from this manifest, and the Python parser reads the same packaged file. The Ray resolver, scrape cache, parser, and ranking are in the separate optional Python wheel under this crate's `python/` subtree; they are not part of the Rust binary's runtime dependencies.

Ray Serve is optional because the package can be installed and imported for its metric parser without Ray. Install `furiosa-opt-serve-ray[serve]` in the Ray Serve environment when opt-serve telemetry routing is needed. The deployment must supply an endpoint resolver that maps candidate replica IDs to opt-serve `/metrics` URLs:

- The included static resolver supports fixed replica sets.
- Autoscaled deployments must provide a resolver that follows Ray replica creation and removal and returns each live replica's metrics URL.

The lower-is-better score is a configurable weighted sum of queued requests, running requests, reserved tokens divided by a token unit, and KV-cache utilization. Weights default to 1 and the token unit defaults to 1024. The adapter sums request and token counts across data-parallel groups and uses the process-wide cache-utilization ratio. It does not provide exact prefix locality. For vLLM and SGLang routing, use Ray's built-in routers described above.
