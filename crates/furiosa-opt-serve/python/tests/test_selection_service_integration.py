import asyncio
import json
import socket
import threading
import time
import warnings
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import msgspec
import zmq
from dynamo.llm import SelectionService

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using extra keyword arguments on `Field` is deprecated",
    )
    from ray.serve.request_router import RequestRouter

from furiosa_opt_serve_ray.lifecycle import mark_prefill_completed_on_first_output
from furiosa_opt_serve_ray.registry import create_worker_sequence_event_publisher
from furiosa_opt_serve_ray.request_router import (
    FuriosaOptServeKVRequestRouter,
    selection_worker_id,
)


class _RemoteMethod:
    def __init__(self, function):
        self._function = function

    def remote(self, *args):
        return self._function(*args)


class _Registry:
    def __init__(self, workers):
        self.workers = workers
        self.resolve = _RemoteMethod(self._resolve)
        self.prune = _RemoteMethod(self._prune)

    async def _resolve(self, replica_id):
        return self.workers.get(replica_id)

    async def _prune(self, live_replica_ids):
        live = set(live_replica_ids)
        self.workers = {
            replica_id: metadata
            for replica_id, metadata in self.workers.items()
            if replica_id in live
        }


class _RecordingSelectionService:
    def __init__(self, service):
        self._service = service
        self.last_selection = None

    def __getattr__(self, name):
        return getattr(self._service, name)

    async def select_and_reserve(self, request):
        self.last_selection = await self._service.select_and_reserve(request)
        return self.last_selection


@dataclass
class _Replica:
    replica_id: SimpleNamespace


@dataclass
class _PendingRequest:
    kwargs: dict
    metadata: SimpleNamespace
    args: tuple = ()


def _send_native_block_event(publisher):
    cache_salt = '["rev-a","tenant-a"]'
    topic = b"kv@ray-optserve@model-revision-a"
    event = {
        "type": "BlockStored",
        "block_hashes": [1234],
        "parent_block_hash": None,
        "token_ids": [11, 12, 13, 14],
        "block_size": 4,
        "lora_id": None,
        "medium": "GPU",
        "lora_name": None,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
        "extra_keys": [[f"dynamo-cache-salt:{cache_salt}"]],
        "cache_salt": cache_salt,
    }
    payload = msgspec.msgpack.encode((time.time(), [event], 0))
    publisher.send_multipart([topic, (0).to_bytes(8, "big"), payload])


def _service_load(service):
    models = service.loads(model_name="model-revision-a")
    if not models:
        return {"active_requests": 0, "potential_prefill_tokens": 0}
    model = models[0]
    return {
        name: sum(row[name] for row in model["loads"])
        for name in ("active_requests", "potential_prefill_tokens")
    }


def _free_tcp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("0.0.0.0", 0))
        return int(listener.getsockname()[1])


def test_opt_serve_adapter_uses_upstream_prefix_score_and_reservation_lifecycle(monkeypatch):
    monkeypatch.setenv("DYN_ROUTER_USE_KV_EVENTS", "true")
    service = SelectionService(indexer_threads=1, replica_sync_port=_free_tcp_port())
    publishers = {}
    sockets = []
    event_sockets = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["content-length"])
            json.loads(self.rfile.read(length))
            payload = json.dumps(
                {
                    "prompt_token_ids": [11, 12, 13, 14, 15, 16, 17, 18],
                    "cache_salt": '["rev-a","tenant-a"]',
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_thread = threading.Thread(target=http.serve_forever, daemon=True)
    http_thread.start()
    try:
        context = zmq.Context()
        endpoints = {}
        for replica_id in ("replica-a", "replica-b"):
            event_socket = context.socket(zmq.PUB)
            event_socket.bind("tcp://127.0.0.1:*")
            endpoints[replica_id] = event_socket.getsockopt(zmq.LAST_ENDPOINT).decode()
            sockets.append(event_socket)
            event_sockets[replica_id] = event_socket
            publishers[replica_id] = create_worker_sequence_event_publisher(
                replica_id,
                model_name="model-revision-a",
                bind_endpoint="tcp://127.0.0.1:*",
            )

        workers = {
            replica_id: {
                "api_base_url": f"http://127.0.0.1:{http.server_address[1]}",
                "event_endpoint": endpoints[replica_id],
                "replay_endpoint": "tcp://127.0.0.1:65530",
                "worker_sequence_endpoint": publishers[replica_id].endpoint,
                "model_name": "model-revision-a",
                "checkpoint_identity": "rev-a",
                "block_size": 4,
                "max_num_batched_tokens": 1024,
                "dp_rank": 0,
            }
            for replica_id in ("replica-a", "replica-b")
        }
        replicas = [
            _Replica(SimpleNamespace(unique_id="replica-a")),
            _Replica(SimpleNamespace(unique_id="replica-b")),
        ]
        router = FuriosaOptServeKVRequestRouter.__new__(FuriosaOptServeKVRequestRouter)
        recorder = _RecordingSelectionService(service)
        router._service = recorder
        router._registry = _Registry(workers)
        router._model_name = "model-revision-a"
        router._routing_group = "default"
        router._tokenization_timeout_s = 1.0
        router._api_key = None
        router._routing_api_key = "routing-secret"
        router._worker_ids = {}
        router._worker_metadata = {}
        router._request_worker = {}
        router._prepared = {}
        router._membership_lock = asyncio.Lock()

        async def exercise():
            await router._sync_workers(replicas)

            for attempt in range(100):
                _send_native_block_event(event_sockets["replica-a"])
                await asyncio.sleep(0.05)
                score = await service.select(
                    {
                        "model_name": "model-revision-a",
                        "routing_group": "default",
                        "selection_id": f"score-probe-{attempt}",
                        "token_ids": [11, 12, 13, 14],
                        "cache_salt": '["rev-a","tenant-a"]',
                        "allowed_worker_ids": [
                            selection_worker_id("replica-a"),
                            selection_worker_id("replica-b"),
                        ],
                    }
                )
                if score["overlap"]["longest_matched"] > 0:
                    break
                await asyncio.sleep(0.05)
            assert score["worker_id"] == selection_worker_id("replica-a")
            # The upstream API reports matched tokens, not matched blocks.
            assert score["overlap"]["longest_matched"] == 4

            cross_tenant = await service.select(
                {
                    "model_name": "model-revision-a",
                    "routing_group": "default",
                    "selection_id": "tenant-b-probe",
                    "token_ids": [11, 12, 13, 14],
                    "cache_salt": '["rev-a","tenant-b"]',
                    "allowed_worker_ids": [
                        selection_worker_id("replica-a"),
                        selection_worker_id("replica-b"),
                    ],
                }
            )
            assert cross_tenant["overlap"]["longest_matched"] == 0

            pending = _PendingRequest(
                kwargs={
                    "request": {
                        "model": "model-revision-a",
                        "messages": [{"role": "user", "content": "hello"}],
                        "user": "tenant-a",
                        "max_completion_tokens": 32,
                        "stream": True,
                    }
                },
                metadata=SimpleNamespace(internal_request_id="ray-request-17"),
            )
            selected = await router.choose_replicas(replicas, pending)
            assert isinstance(router, RequestRouter)
            assert selected == [[replicas[0]]]
            assert recorder.last_selection["worker_id"] == selection_worker_id("replica-a")
            assert recorder.last_selection["overlap"]["longest_matched"] == 4
            assert recorder.last_selection["effective_prefill_tokens"] == 4

            async with asyncio.timeout(3):
                while _service_load(service)["active_requests"] != 1:
                    await asyncio.sleep(0.01)

            async def generated_output():
                yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'

            async for _chunk in mark_prefill_completed_on_first_output(
                generated_output(), publishers["replica-a"], "ray-request-17"
            ):
                pass
            async with asyncio.timeout(3):
                while _service_load(service)["potential_prefill_tokens"] != 0:
                    await asyncio.sleep(0.01)

            router.on_request_completed(replicas[0].replica_id, "ray-request-17")
            async with asyncio.timeout(3):
                while _service_load(service)["active_requests"] != 0:
                    await asyncio.sleep(0.01)

        async def run_with_service_shutdown():
            try:
                await exercise()
            finally:
                await service.shutdown_async()

        asyncio.run(run_with_service_shutdown())
    finally:
        for publisher in publishers.values():
            publisher.close()
        for socket in sockets:
            socket.close(linger=0)
        if "context" in locals():
            context.term()
        http.shutdown()
        http_thread.join()
        http.server_close()
