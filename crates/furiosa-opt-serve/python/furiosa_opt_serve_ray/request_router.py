"""Ray Serve adapter for furiosa-opt-serve's exact native KV prefix events."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import socket
import urllib.request
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Using extra keyword arguments on `Field` is deprecated",
        )
        from ray.serve.request_router import RequestRouter
except ImportError:  # Keep package metadata and parser imports usable without Ray.

    class RequestRouter:
        """Import-time stub; deployments require the declared Ray runtime dependency."""


logger = logging.getLogger(__name__)


def replica_key(replica: Any) -> str:
    """Return Ray's stable candidate replica identifier."""

    identifier = getattr(replica, "replica_id", None)
    return str(getattr(identifier, "unique_id", identifier))


def selection_worker_id(replica_id: str) -> int:
    """Map an incarnation ID to a stable AI-Dynamo worker ID."""

    digest = hashlib.blake2b(replica_id.encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("0.0.0.0", 0))
        return int(listener.getsockname()[1])


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    timeout_s: float,
    api_key: str | None,
    routing_api_key: str,
) -> dict[str, Any]:
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    headers["x-furiosa-opt-serve-routing-key"] = routing_api_key
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        value = json.loads(response.read())
    if not isinstance(value, dict):
        raise ValueError("furiosa-opt-serve tokenization response must be an object")
    return value


def _cache_salt_identity(cache_salt: str) -> tuple[str, str]:
    try:
        value = json.loads(cache_salt)
    except json.JSONDecodeError as error:
        raise ValueError("furiosa-opt-serve returned an invalid canonical cache salt") from error
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(part, str) for part in value)
    ):
        raise ValueError("furiosa-opt-serve cache salt must encode checkpoint identity and tenant")
    return value[0], value[1]


class FuriosaOptServeKVRequestRouter(RequestRouter):
    """Route to furiosa-opt-serve replicas through AI-Dynamo's SelectionService.

    This adapter supplies canonical token IDs and source lifecycle metadata;
    AI-Dynamo owns prefix hashing, overlap scoring, load scoring, and reservation.
    The deployment passes one standard Chat Completions object as ``request``.
    """

    def initialize_state(
        self,
        *,
        registry_name: str,
        registry_namespace: str,
        model_name: str,
        routing_group: str = "default",
        indexer_threads: int = 4,
        tokenization_timeout_s: float = 2.0,
        api_key: str | None = None,
        routing_api_key_env: str = "FURIOSA_OPT_SERVE_RAY_ROUTING_KEY",
        replica_sync_port: int | None = None,
    ) -> None:
        if indexer_threads <= 0 or tokenization_timeout_s <= 0:
            raise ValueError("indexer thread count and timeout must be positive")
        routing_api_key = os.environ.get(routing_api_key_env)
        if not routing_api_key:
            raise ValueError(
                f"environment variable {routing_api_key_env!r} is required for trusted routing"
            )
        if replica_sync_port is None:
            replica_sync_port = _free_tcp_port()
        elif not 1 <= replica_sync_port <= 65535:
            raise ValueError("replica sync port must be between 1 and 65535")
        try:
            from dynamo.llm import SelectionService
        except ImportError as error:
            raise RuntimeError("install furiosa-opt-serve-ray with ai-dynamo==1.8.0") from error
        import ray

        self._service = SelectionService(
            indexer_threads=indexer_threads,
            replica_sync_port=replica_sync_port,
        )
        self._registry = ray.get_actor(registry_name, namespace=registry_namespace)
        self._model_name = model_name
        self._routing_group = routing_group
        self._tokenization_timeout_s = tokenization_timeout_s
        self._api_key = api_key
        self._routing_api_key = routing_api_key
        self._worker_ids: dict[str, int] = {}
        self._worker_metadata: dict[str, dict[str, Any]] = {}
        self._request_worker: dict[str, int] = {}
        self._prepared: OrderedDict[str, tuple[tuple[int, ...], str, Mapping[str, Any]]] = (
            OrderedDict()
        )
        self._membership_lock = asyncio.Lock()

    async def _resolve_worker(self, replica: Any) -> dict[str, Any] | None:
        return await self._registry.resolve.remote(replica_key(replica))

    async def _sync_workers(self, candidates: list[Any]) -> dict[str, tuple[Any, dict[str, Any]]]:
        resolved = await asyncio.gather(*(self._resolve_worker(replica) for replica in candidates))
        current = {
            replica_key(replica): (replica, metadata)
            for replica, metadata in zip(candidates, resolved, strict=True)
            if metadata is not None
        }
        await self._registry.prune.remote(list(current))
        if not current:
            raise RuntimeError(
                "no candidate furiosa-opt-serve replicas have registered KV event sources"
            )
        for _, (_, metadata) in current.items():
            if metadata["model_name"] != self._model_name:
                raise RuntimeError(
                    "Ray candidates disagree with the configured furiosa-opt-serve model"
                )
            if int(metadata["dp_rank"]) != 0:
                raise RuntimeError(
                    "Ray KV-aware routing supports furiosa-opt-serve data_parallel_size=1"
                )
        if len({metadata["checkpoint_identity"] for _, metadata in current.values()}) != 1:
            raise RuntimeError("Ray candidates must serve the same pinned checkpoint identity")

        async with self._membership_lock:
            stale = set(self._worker_ids) - set(current)
            for replica_id in stale:
                worker_id = self._worker_ids.pop(replica_id)
                metadata = self._worker_metadata.pop(replica_id, None)
                if metadata is not None:
                    await self._service.deregister_worker_publisher(
                        metadata["worker_sequence_endpoint"]
                    )
                await self._service.delete_worker(worker_id)

            ids: set[int] = set()
            for replica_id, (_, metadata) in current.items():
                worker_id = self._worker_ids.get(replica_id)
                if worker_id is None:
                    worker_id = selection_worker_id(replica_id)
                    if worker_id in ids or worker_id in self._worker_ids.values():
                        raise RuntimeError(
                            "Ray replica IDs produced an AI-Dynamo worker ID collision"
                        )
                    self._worker_ids[replica_id] = worker_id
                ids.add(worker_id)
                if self._worker_metadata.get(replica_id) == metadata:
                    continue
                if replica_id in self._worker_metadata:
                    old_metadata = self._worker_metadata[replica_id]
                    await self._service.deregister_worker_publisher(
                        old_metadata["worker_sequence_endpoint"]
                    )
                    await self._service.delete_worker(worker_id)
                await self._service.upsert_worker(
                    {
                        "worker_id": worker_id,
                        "model_name": self._model_name,
                        "routing_group": self._routing_group,
                        "endpoint": f"ray://{replica_id}",
                        "block_size": int(metadata["block_size"]),
                        "max_num_batched_tokens": int(metadata["max_num_batched_tokens"]),
                        "data_parallel_start_rank": 0,
                        "data_parallel_size": 1,
                        "kv_events_endpoints": {0: metadata["event_endpoint"]},
                        "replay_endpoint": metadata["replay_endpoint"],
                    }
                )
                await self._service.register_worker_publisher(metadata["worker_sequence_endpoint"])
                self._worker_metadata[replica_id] = dict(metadata)
        return current

    async def _prepared_prompt(
        self,
        request_id: str,
        current: Mapping[str, tuple[Any, dict[str, Any]]],
        pending_request: Any,
    ) -> tuple[list[int], str, Mapping[str, Any]]:
        cached = self._prepared.get(request_id)
        if cached is not None:
            self._prepared.move_to_end(request_id)
            tokens, salt, body = cached
            return list(tokens), salt, body

        body = pending_request.kwargs.get("request")
        if body is None and pending_request.args:
            body = pending_request.args[0]
        if not isinstance(body, Mapping):
            raise ValueError(
                "Ray furiosa-opt-serve routing requires a Chat Completions mapping in `request`"
            )
        if body.get("stream") is not True:
            raise ValueError(
                "Ray furiosa-opt-serve KV routing requires streaming responses for "
                "token-load lifecycle tracking"
            )

        last_error: Exception | None = None
        for replica_id, (_, metadata) in current.items():
            url = f"{metadata['api_base_url'].rstrip('/')}/internal/ray/v1/tokenize"
            try:
                result = await asyncio.to_thread(
                    _post_json,
                    url,
                    body,
                    self._tokenization_timeout_s,
                    self._api_key,
                    self._routing_api_key,
                )
                tokens = result.get("prompt_token_ids")
                salt = result.get("cache_salt")
                if (
                    not isinstance(tokens, list)
                    or not tokens
                    or any(not isinstance(token, int) or token < 0 for token in tokens)
                ):
                    raise ValueError("furiosa-opt-serve returned invalid prompt token IDs")
                if not isinstance(salt, str) or not salt:
                    raise ValueError("furiosa-opt-serve returned an empty cache salt")
                checkpoint_identity, tenant = _cache_salt_identity(salt)
                if checkpoint_identity != metadata["checkpoint_identity"]:
                    raise ValueError(
                        "furiosa-opt-serve cache salt disagrees with registered checkpoint identity"
                    )
                if any(
                    worker["checkpoint_identity"] != checkpoint_identity
                    for _, worker in current.values()
                ):
                    raise ValueError("Ray candidates do not share the rendered checkpoint identity")
                request_tenant = body.get("user")
                if request_tenant is None:
                    request_tenant = "default"
                if not isinstance(request_tenant, str) or tenant != request_tenant:
                    raise ValueError(
                        "furiosa-opt-serve cache salt disagrees with the request tenant"
                    )
                self._prepared[request_id] = (tuple(tokens), salt, dict(body))
                while len(self._prepared) > 4096:
                    self._prepared.popitem(last=False)
                return tokens, salt, dict(body)
            except Exception as error:
                last_error = error
                logger.warning(
                    "furiosa-opt-serve prompt renderer %s failed", replica_id, exc_info=True
                )
        raise RuntimeError(
            "no live furiosa-opt-serve replica could render the request"
        ) from last_error

    async def choose_replicas(
        self,
        candidate_replicas: list[Any],
        pending_request: Any | None = None,
    ) -> list[list[Any]]:
        if not candidate_replicas:
            return []
        if pending_request is None:
            raise ValueError("KV-aware furiosa-opt-serve routing requires a pending request")

        current = await self._sync_workers(candidate_replicas)
        internal_id = str(pending_request.metadata.internal_request_id)
        previous_worker = self._request_worker.get(internal_id)
        if previous_worker is not None:
            selected_replica_id = next(
                (
                    replica_id
                    for replica_id, worker_id in self._worker_ids.items()
                    if worker_id == previous_worker and replica_id in current
                ),
                None,
            )
            if selected_replica_id is not None:
                token_ids, cache_salt, body = await self._prepared_prompt(
                    internal_id,
                    current,
                    pending_request,
                )
                pending_request.kwargs["request_token_ids"] = token_ids
                pending_request.kwargs["cache_salt"] = cache_salt
                pending_request.kwargs["opt_serve_selection_id"] = internal_id
                pending_request.kwargs["request"] = body
                return [[current[selected_replica_id][0]]]
            self._request_worker.pop(internal_id, None)
            await self._service.free_reservation(internal_id)
        token_ids, cache_salt, body = await self._prepared_prompt(
            internal_id,
            current,
            pending_request,
        )
        eligible_ids = [
            self._worker_ids[replica_id] for replica_id in current if replica_id in self._worker_ids
        ]
        expected_output_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
        selection_request = {
            "model_name": self._model_name,
            "routing_group": self._routing_group,
            "selection_id": internal_id,
            "token_ids": token_ids,
            "cache_salt": cache_salt,
            "allowed_worker_ids": eligible_ids,
            "expected_output_tokens": expected_output_tokens,
        }
        reserve = asyncio.create_task(self._service.select_and_reserve(selection_request))
        try:
            selection = await asyncio.shield(reserve)
        except asyncio.CancelledError:
            asyncio.create_task(self._free_cancelled_reservation(internal_id, reserve))
            raise
        chosen_worker = int(selection["worker_id"])
        self._request_worker[internal_id] = chosen_worker
        chosen_replica_id = next(
            replica_id
            for replica_id, worker_id in self._worker_ids.items()
            if worker_id == chosen_worker and replica_id in current
        )
        chosen_replica = current[chosen_replica_id][0]
        # Ray passes RequestRouter kwargs to the selected Serve deployment. The
        # backend wrapper consumes these only for the private furiosa-opt-serve route.
        pending_request.kwargs["request_token_ids"] = token_ids
        pending_request.kwargs["cache_salt"] = cache_salt
        pending_request.kwargs["opt_serve_selection_id"] = internal_id
        pending_request.kwargs["request"] = body
        return [[chosen_replica]]

    async def _free_cancelled_reservation(
        self,
        request_id: str,
        reserve: asyncio.Task[Any],
    ) -> None:
        try:
            await reserve
        except BaseException:
            return
        try:
            await self._service.free_reservation(request_id)
        except Exception:
            logger.exception("could not free abandoned AI-Dynamo reservation %s", request_id)

    def on_request_completed(self, replica_id: Any, internal_request_id: str) -> None:
        request_id = str(internal_request_id)
        if self._request_worker.pop(request_id, None) is None:
            return
        self._prepared.pop(request_id, None)
        try:
            # PyO3 async methods may return an asyncio Future rather than a
            # native coroutine; ensure_future accepts both forms.
            task = asyncio.ensure_future(self._service.free_reservation(request_id))
            task.add_done_callback(_log_task_error)
        except RuntimeError:
            logger.exception("could not schedule AI-Dynamo reservation cleanup")


def _log_task_error(task: asyncio.Task[Any]) -> None:
    try:
        task.result()
    except Exception:
        logger.exception("AI-Dynamo request reservation cleanup failed")
