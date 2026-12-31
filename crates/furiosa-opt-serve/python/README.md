# furiosa-opt-serve-ray

`furiosa-opt-serve-ray` is a separately installable adapter wheel for Ray Serve without Ray Serve LLM. It sends canonical prompt token IDs and cache identity to AI-Dynamo's upstream `SelectionService` 1.8.0, which owns KV-prefix overlap scoring, active token-load scoring, worker reservations, and worker lifecycle events.

This adapter is custom glue for Ray Serve without Ray Serve LLM. It is not Ray's stock `KVAwareRouter`, which is part of Ray Serve LLM and expects Ray's LLMServer token channel and vLLM worker-event integration. It also does not use Ray's `PrefixCacheAffinityRouter`, whose prefix tree tracks prompt text history rather than engine cache state.

This package does not support `ray.serve.llm`'s `LLMConfig.server_cls` path. In Ray 2.61.0, importing `ray.serve.llm` eagerly loads OpenAI protocol DTOs from vLLM and falls back to SGLang; it raises `ImportError` when both engines are absent. This adapter intentionally installs neither engine. Supporting a custom server class without either engine requires Ray to make those DTOs engine-neutral.

## Install and support

The wheel is built from this repository and is not published to PyPI. From the repository root, install the package source directly:

```sh
python -m pip install ./crates/furiosa-opt-serve/python
```

To distribute a wheel internally, build it with `uv build --directory crates/furiosa-opt-serve/python` and install the generated wheel file in both the Ray ingress and its replica proxy environment.

The supported profile pins `ray[serve]==2.61.0` and `ai-dynamo==1.8.0`. The adapter wheel declares these runtime dependencies because its router requires both packages. AI-Dynamo's `SelectionService` supplies the upstream KV-aware scoring, reservation, and lifecycle APIs reused by the adapter; the adapter does not implement a competing scorer. The runtime adds a substantial dependency set including `aiohttp`, `aisim`, Kubernetes clients, `msgspec`, `pyzmq`, Redis, Transformers, and `zstandard`. It does not install `ray[llm]`, vLLM, SGLang, or Ray's vLLM 0.34 stack.

The adapter currently supports one text Chat Completions profile per routing group: one checkpoint revision, default tenant or authenticated `user`, no LoRA/adapters, no tools, no multimodal messages, and furiosa-opt-serve data parallel size one. Stream responses so the first output token can mark the upstream reservation's prefill-to-decode transition. Tensor parallelism inside one furiosa-opt-serve process is compatible. Device placement stays with Ray/Kubernetes scheduling.

AI-Dynamo's worker-sequence subscriber requires its local replica-sync service. The router chooses an ephemeral TCP port when `replica_sync_port` is omitted; set a port explicitly when the deployment requires controlled port allocation. No replica-sync peers are required for one router service.

## Replica lifecycle

Start a named endpoint registry once from the Ray driver. Each replica registers the API URL, its AI-Dynamo KV-event publisher, the replay endpoint, and a `WorkerSequenceEventPublisher` endpoint. The worker ID is derived from Ray's unique replica ID. The SelectionService consumes furiosa-opt-serve's native block events and the worker sequence events; missing or stale candidate IDs are pruned when Ray asks the router to choose replicas.

The replica proxy must forward the router's trusted routing context to the standard Chat Completions path and mark prefill complete on the first generated SSE delta. Ray Serve's public completion callback frees the reservation after the response finishes.

```python
import os

from ray import serve
from ray.serve.config import RequestRouterConfig

from furiosa_opt_serve_ray import (
    FuriosaOptServeKVRequestRouter,
    create_worker_sequence_event_publisher,
    mark_prefill_completed_on_first_output,
    register_replica_kv_event_source,
    start_ray_kv_event_registry,
)

REGISTRY = "furiosa-opt-serve-kv-events"
NAMESPACE = "serve"
MODEL = "chat-model"

start_ray_kv_event_registry(REGISTRY, namespace=NAMESPACE)


@serve.deployment(
    request_router_config=RequestRouterConfig(
        request_router_class=FuriosaOptServeKVRequestRouter,
        request_router_kwargs={
            "registry_name": REGISTRY,
            "registry_namespace": NAMESPACE,
            "model_name": MODEL,
            "api_key": os.environ.get("FURIOSA_OPT_SERVE_API_KEY"),
            "routing_api_key_env": "FURIOSA_OPT_SERVE_RAY_ROUTING_KEY",
        },
    )
)
class FuriosaOptServeReplica:
    async def __init__(self):
        self.replica_id = serve.get_replica_context().replica_id
        self.worker_events = create_worker_sequence_event_publisher(
            self.replica_id,
            model_name=MODEL,
            bind_endpoint="tcp://<reachable-replica-address>:<port>",
        )
        await register_replica_kv_event_source(
            REGISTRY,
            self.replica_id,
            namespace=NAMESPACE,
            api_base_url="http://127.0.0.1:8000",
            event_endpoint="tcp://<reachable-replica-address>:<dynamo-port>",
            replay_endpoint="tcp://<reachable-replica-address>:<replay-port>",
            worker_sequence_endpoint=self.worker_events.endpoint,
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
        headers = {
            "x-furiosa-opt-serve-routing-key": os.environ["FURIOSA_OPT_SERVE_RAY_ROUTING_KEY"],
        }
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
                self.worker_events,
                opt_serve_selection_id,
            ):
                yield chunk
```

The proxy's HTTP client setup, SSE response headers, and reachable socket addresses are deployment-specific. Set `ray_routing_api_key_env` in furiosa-opt-serve to the environment variable holding a dedicated Ray routing secret, then make that environment variable available to the Ray ingress and replica proxy. The router reads it using `routing_api_key_env`, which defaults to `FURIOSA_OPT_SERVE_RAY_ROUTING_KEY`. This secret must differ from the ordinary `api_key_env` value. If standard API authentication is enabled, the proxy also sends `FURIOSA_OPT_SERVE_API_KEY`. The namespaced envelope is accepted only with the routing secret; ordinary OpenAI clients continue to send the standard Chat Completions body.

furiosa-opt-serve's KV publisher config provides four distinct endpoints: the llm-d vLLM-compatible PUB stream and snapshot REP, plus AI-Dynamo's tagged PUB stream and ROUTER replay endpoint. Use a separate endpoint set per replica. AI-Dynamo's separate worker sequence PUB carries prefill completion; request completion is freed through Ray's `RequestRouter.on_request_completed` callback. Stale KV state is bounded by the native cache event removal/replay protocol and AI-Dynamo's worker removal when Ray's candidate set changes.

The adapter uses the same SelectionService calls and event index as Ray's upstream KVAware tracker. It forwards the furiosa-opt-serve renderer's exact token IDs and canonical cache salt, then passes the resulting replica selection through without a second score. The cache salt is `[checkpoint identity, tenant]`; default tenant is `default`. Any deployment that bypasses the SSE phase helper retains a reservation until completion and does not meet the supported load-lifecycle profile.

See [replica selection](../../../docs/serving/replica-selection.md) for llm-d and Ray protocol details and the exact boundaries from model sharding.
