# furiosa-opt-serve-ray

`furiosa-opt-serve-ray` is a separately installable adapter wheel for Ray Serve without Ray Serve LLM. It sends canonical prompt token IDs and cache identity to AI-Dynamo 1.8.0's standalone Selection Service over HTTP. The service owns KV-prefix hashing and scoring, active token-load scoring, worker reservations, and worker lifecycle state.

This adapter is custom glue for Ray Serve without Ray Serve LLM. It is not Ray's stock `KVAwareRouter`, which is part of Ray Serve LLM and expects Ray's LLMServer token channel and vLLM worker-event integration. It also does not use Ray's `PrefixCacheAffinityRouter`, whose prefix tree tracks prompt text history rather than engine cache state.

This package does not support `ray.serve.llm`'s `LLMConfig.server_cls` path. In Ray 2.61.0, importing `ray.serve.llm` eagerly loads OpenAI protocol DTOs from vLLM and falls back to SGLang; it raises `ImportError` when both engines are absent. This adapter intentionally installs neither engine. Supporting a custom server class without either engine requires Ray to make those DTOs engine-neutral.

## Install and support

The wheel is built from this repository and is not published to PyPI. From the repository root, install the package source directly:

```sh
python -m pip install ./crates/furiosa-opt-serve/python
```

To distribute a wheel internally, build it with `uv build --directory crates/furiosa-opt-serve/python` and install the generated wheel file in both the Ray ingress and its replica proxy environment.

The adapter wheel pins `ray[serve]==2.61.0` and does not install AI-Dynamo, `ray[llm]`, vLLM, or SGLang. Run AI-Dynamo 1.8.0's standalone Selection Service separately; its Python/native runtime and dependencies stay in that service environment. The adapter calls its documented `/workers`, `/select_and_reserve`, and reservation lifecycle HTTP endpoints rather than embedding the service in each Ray router.

The adapter currently supports one text Chat Completions profile per routing group: one checkpoint revision, default tenant or authenticated `user`, no LoRA/adapters, no tools, no multimodal messages, and furiosa-opt-serve data parallel size one. Stream responses so the first output token can mark the upstream reservation's prefill-to-decode transition. Tensor parallelism inside one furiosa-opt-serve process is compatible. Device placement stays with Ray/Kubernetes scheduling.

Run one upstream selector process for this adapter profile with KV event indexing enabled. The standalone API does not provide authentication, so expose it only on a trusted internal network with a network policy. Keep selection and reservation lifecycle calls on that process; the selection and reservation state is local. A multi-process selector deployment also needs worker catalog updates on every process and sticky routing for each reservation, which this adapter does not configure.

## Replica lifecycle

Start a named endpoint registry once from the Ray driver. Each replica registers the API URL and its furiosa-opt-serve KV-event and replay endpoints. The worker ID is derived from Ray's unique replica ID. AI-Dynamo consumes furiosa-opt-serve's native block events; the router updates the standalone service's worker catalog as Ray candidates appear and disappear.

The replica proxy must forward the router's trusted routing context to the standard Chat Completions path and mark prefill complete on the first generated SSE delta. Ray Serve's public completion callback frees the reservation after the response finishes.

```python
import os

from ray import serve
from ray.serve.config import RequestRouterConfig

from furiosa_opt_serve_ray import (
    FuriosaOptServeKVRequestRouter,
    mark_prefill_completed_on_first_output,
    register_replica_kv_event_source,
    SelectionServiceClient,
    start_ray_kv_event_registry,
)

REGISTRY = "furiosa-opt-serve-kv-events"
NAMESPACE = "serve"
# Use the exact same alias configured by furiosa-opt-serve and the replica events.
MODEL = "qwen3-8b-r1"
SELECTION_SERVICE = "http://dynamo-selection:8092"

start_ray_kv_event_registry(REGISTRY, namespace=NAMESPACE)


@serve.deployment(
    request_router_config=RequestRouterConfig(
        request_router_class=FuriosaOptServeKVRequestRouter,
        request_router_kwargs={
            "registry_name": REGISTRY,
            "registry_namespace": NAMESPACE,
            "model_name": MODEL,
            "selection_service_url": SELECTION_SERVICE,
            "api_key": os.environ.get("FURIOSA_OPT_SERVE_API_KEY"),
        },
    )
)
class FuriosaOptServeReplica:
    async def __init__(self):
        self.replica_id = serve.get_replica_context().replica_id
        self.selection_service = SelectionServiceClient(SELECTION_SERVICE)
        await register_replica_kv_event_source(
            REGISTRY,
            self.replica_id,
            namespace=NAMESPACE,
            api_base_url="http://127.0.0.1:8000",
            event_endpoint="tcp://<reachable-replica-address>:<dynamo-port>",
            replay_endpoint="tcp://<reachable-replica-address>:<replay-port>",
            model_name=MODEL,
            checkpoint_identity="hf://owner/model@<pinned-commit-sha>",
            block_size=16,
            max_num_batched_tokens=8192,
        )

    async def __call__(
        self,
        request,
        request_token_ids,
        cache_salt,
        opt_serve_selection_id,
    ):
        payload = {
            **request,
            "stream": True,
            "_furiosa_opt_serve": {
                "ray": {
                    "prompt_token_ids": request_token_ids,
                    "cache_salt": cache_salt,
                    "selection_id": opt_serve_selection_id,
                }
            },
        }
        headers = {}
        if api_key := os.environ.get("FURIOSA_OPT_SERVE_API_KEY"):
            headers["authorization"] = f"Bearer {api_key}"
        async with self.http_client.stream(
            "POST",
            "http://127.0.0.1:8000/v1/chat/completions",
            json=payload,
            headers=headers,
        ) as response:
            response.raise_for_status()
            async for chunk in mark_prefill_completed_on_first_output(
                response.aiter_bytes(),
                self.selection_service,
                opt_serve_selection_id,
            ):
                yield chunk
```

The proxy's HTTP client setup, SSE response headers, and reachable socket addresses are deployment-specific. Configure `api_key_env` in furiosa-opt-serve and pass that same key to the router and replica proxy when HTTP authentication is enabled. Both `/tokenize` and `/v1/chat/completions` use the standard Bearer authentication middleware. The `_furiosa_opt_serve.ray` envelope is an optional context on the standard Chat Completions request and is stripped before OpenAI request decoding.

furiosa-opt-serve's KV publisher config provides four distinct endpoints: the llm-d vLLM-compatible PUB stream and snapshot REP, plus AI-Dynamo's tagged PUB stream and ROUTER replay endpoint. Use a separate endpoint set per replica. The SSE helper posts prefill completion to the standalone service; Ray Serve's `RequestRouter.on_request_completed` callback deletes the reservation. Stale KV state is bounded by the native cache event removal/replay protocol and the service removes workers when Ray's candidate set changes.

The adapter uses the standalone service's documented HTTP API and native event index. It forwards furiosa-opt-serve's exact token IDs and canonical cache salt, then passes the selected replica through without a second score. The Ray cache salt remains `[checkpoint identity, tenant]`; default tenant is `default`. Any deployment that bypasses the SSE phase helper retains prefill load until completion and does not meet the supported load-lifecycle profile.

See [replica selection](../../../docs/serving/replica-selection.md) for llm-d and Ray protocol details and the exact boundaries from model sharding.
