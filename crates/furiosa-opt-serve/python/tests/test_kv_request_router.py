import asyncio
import json
import warnings
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import dynamo.llm
import ray

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using extra keyword arguments on `Field` is deprecated",
    )
    from ray.serve.request_router import RequestRouter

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
        self.workers = {
            replica_id: metadata
            for replica_id, metadata in self.workers.items()
            if replica_id in set(live_replica_ids)
        }


class _SelectionService:
    def __init__(self, chosen_worker_id):
        self.chosen_worker_id = chosen_worker_id
        self.calls = []

    async def upsert_worker(self, worker):
        self.calls.append(("upsert_worker", worker))

    async def delete_worker(self, worker_id):
        self.calls.append(("delete_worker", worker_id))

    async def register_worker_publisher(self, endpoint):
        self.calls.append(("register_worker_publisher", endpoint))

    async def deregister_worker_publisher(self, endpoint):
        self.calls.append(("deregister_worker_publisher", endpoint))

    async def select_and_reserve(self, request):
        self.calls.append(("select_and_reserve", request))
        return {"worker_id": self.chosen_worker_id}

    async def free_reservation(self, selection_id):
        self.calls.append(("free_reservation", selection_id))


@dataclass
class _Replica:
    replica_id: SimpleNamespace


@dataclass
class _PendingRequest:
    kwargs: dict
    metadata: SimpleNamespace
    args: tuple = ()


def _router(workers, chosen_worker_id):
    router = FuriosaOptServeKVRequestRouter.__new__(FuriosaOptServeKVRequestRouter)
    router._service = _SelectionService(chosen_worker_id)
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
    return router


def test_initialize_state_enables_selection_service_worker_publishers(monkeypatch):
    class SelectionService:
        def __init__(self, *, indexer_threads, replica_sync_port):
            self.indexer_threads = indexer_threads
            self.replica_sync_port = replica_sync_port

    registry = object()
    monkeypatch.setenv("FURIOSA_OPT_SERVE_RAY_ROUTING_KEY", "routing-secret")
    monkeypatch.setattr(dynamo.llm, "SelectionService", SelectionService)
    monkeypatch.setattr(ray, "get_actor", lambda _name, *, namespace: registry)
    router = FuriosaOptServeKVRequestRouter.__new__(FuriosaOptServeKVRequestRouter)

    router.initialize_state(
        registry_name="registry",
        registry_namespace="serve",
        model_name="model-revision-a",
    )

    assert router._service.indexer_threads == 4
    assert 1 <= router._service.replica_sync_port <= 65535
    assert router._registry is registry
    assert router._routing_api_key == "routing-secret"


def test_ray_router_delegates_hashing_and_scoring_to_selection_service():
    cache_salt = '["rev-a","tenant-a"]'
    tokenized_request = {"prompt_token_ids": [11, 12, 13, 14], "cache_salt": cache_salt}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.headers["x-furiosa-opt-serve-routing-key"] == "routing-secret"
            length = int(self.headers["content-length"])
            body = json.loads(self.rfile.read(length))
            assert body == {
                "model": "model-revision-a",
                "messages": [{"role": "user", "content": "hello"}],
                "user": "tenant-a",
                "max_completion_tokens": 32,
                "stream": True,
            }
            payload = json.dumps(tokenized_request).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_address[1]}"
        workers = {
            replica_id: {
                "api_base_url": endpoint,
                "event_endpoint": "tcp://127.0.0.1:5557",
                "replay_endpoint": "tcp://127.0.0.1:5558",
                "worker_sequence_endpoint": f"tcp://127.0.0.1:{5559 + index}",
                "model_name": "model-revision-a",
                "checkpoint_identity": "rev-a",
                "block_size": 4,
                "max_num_batched_tokens": 1024,
                "dp_rank": 0,
            }
            for index, replica_id in enumerate(("replica-a", "replica-b"))
        }
        chosen_worker = selection_worker_id("replica-b")
        router = _router(workers, chosen_worker)
        replicas = [
            _Replica(SimpleNamespace(unique_id="replica-a")),
            _Replica(SimpleNamespace(unique_id="replica-b")),
        ]
        body = {
            "model": "model-revision-a",
            "messages": [{"role": "user", "content": "hello"}],
            "user": "tenant-a",
            "max_completion_tokens": 32,
            "stream": True,
        }
        pending = _PendingRequest(
            kwargs={"request": body},
            metadata=SimpleNamespace(internal_request_id="ray-request-17"),
        )

        async def exercise():
            selected = await router.choose_replicas(replicas, pending)

            assert isinstance(router, RequestRouter)
            assert selected == [[replicas[1]]]
            call = next(call for call in router._service.calls if call[0] == "select_and_reserve")[
                1
            ]
            assert call == {
                "model_name": "model-revision-a",
                "routing_group": "default",
                "selection_id": "ray-request-17",
                "token_ids": [11, 12, 13, 14],
                "cache_salt": cache_salt,
                "allowed_worker_ids": [
                    selection_worker_id("replica-a"),
                    selection_worker_id("replica-b"),
                ],
                "expected_output_tokens": 32,
            }
            assert pending.kwargs["request_token_ids"] == [11, 12, 13, 14]
            assert pending.kwargs["cache_salt"] == cache_salt
            assert pending.kwargs["opt_serve_selection_id"] == "ray-request-17"
            assert (
                len(
                    [
                        call
                        for call in router._service.calls
                        if call[0] == "register_worker_publisher"
                    ]
                )
                == 2
            )

            router.on_request_completed(replicas[1].replica_id, "ray-request-17")
            await asyncio.sleep(0)
            assert ("free_reservation", "ray-request-17") in router._service.calls
            assert "ray-request-17" not in router._prepared

        asyncio.run(exercise())
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
