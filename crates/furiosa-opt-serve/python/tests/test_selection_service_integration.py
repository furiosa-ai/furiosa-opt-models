import asyncio
import json
import threading
import warnings
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using extra keyword arguments on `Field` is deprecated",
    )
    from ray.serve.request_router import RequestRouter

from furiosa_opt_serve_ray.lifecycle import mark_prefill_completed_on_first_output
from furiosa_opt_serve_ray.request_router import (
    FuriosaOptServeKVRequestRouter,
    selection_worker_id,
)
from furiosa_opt_serve_ray.selection_service import SelectionServiceClient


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


@dataclass
class _Replica:
    replica_id: SimpleNamespace


@dataclass
class _PendingRequest:
    kwargs: dict
    metadata: SimpleNamespace
    args: tuple = ()


def test_ray_adapter_uses_standalone_selection_http_contract():
    request_log = []
    chosen_worker_id = selection_worker_id("replica-a")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length)) if length else {}
            request_log.append(("POST", self.path, body))
            if self.path == "/tokenize":
                response = {
                    "prompt_token_ids": [11, 12, 13, 14],
                    "cache_salt": '["rev-a","tenant-a"]',
                }
            elif self.path == "/select_and_reserve":
                response = {"worker_id": chosen_worker_id}
            else:
                response = {}
            encoded = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_DELETE(self):
            request_log.append(("DELETE", self.path, None))
            encoded = b"{}"
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_thread = threading.Thread(target=http.serve_forever, daemon=True)
    http_thread.start()
    selection_service_url = f"http://127.0.0.1:{http.server_address[1]}"
    try:
        client = SelectionServiceClient(selection_service_url)
        workers = {
            replica_id: {
                "api_base_url": selection_service_url,
                "event_endpoint": f"tcp://127.0.0.1:{5557 + index}",
                "replay_endpoint": f"tcp://127.0.0.1:{5560 + index}",
                "model_name": "model-revision-a",
                "checkpoint_identity": "rev-a",
                "block_size": 4,
                "max_num_batched_tokens": 1024,
                "dp_rank": 0,
            }
            for index, replica_id in enumerate(("replica-a", "replica-b"))
        }
        replicas = [
            _Replica(SimpleNamespace(unique_id="replica-a")),
            _Replica(SimpleNamespace(unique_id="replica-b")),
        ]
        router = FuriosaOptServeKVRequestRouter.__new__(FuriosaOptServeKVRequestRouter)
        router._selection_service = client
        router._registry = _Registry(workers)
        router._model_name = "model-revision-a"
        router._routing_group = "default"
        router._tokenization_timeout_s = 1.0
        router._api_key = None
        router._worker_ids = {}
        router._worker_metadata = {}
        router._request_worker = {}
        router._prepared = {}
        router._membership_lock = asyncio.Lock()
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

        async def exercise():
            selected = await router.choose_replicas(replicas, pending)
            assert isinstance(router, RequestRouter)
            assert selected == [[replicas[0]]]
            assert pending.kwargs["request_token_ids"] == [11, 12, 13, 14]
            assert pending.kwargs["cache_salt"] == '["rev-a","tenant-a"]'
            assert pending.kwargs["opt_serve_selection_id"] == "ray-request-17"

            worker_requests = [
                request for request in request_log if request[:2] == ("POST", "/workers")
            ]
            assert len(worker_requests) == 2
            assert worker_requests[0][2]["kv_events_endpoints"] == {
                "0": "tcp://127.0.0.1:5557"
            }
            selection = next(
                request for request in request_log if request[:2] == ("POST", "/select_and_reserve")
            )
            assert selection[2] == {
                "model_name": "model-revision-a",
                "routing_group": "default",
                "selection_id": "ray-request-17",
                "token_ids": [11, 12, 13, 14],
                "cache_salt": '["rev-a","tenant-a"]',
                "allowed_worker_ids": [
                    selection_worker_id("replica-a"),
                    selection_worker_id("replica-b"),
                ],
                "expected_output_tokens": 32,
            }

            async def generated_output():
                yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'

            async for _chunk in mark_prefill_completed_on_first_output(
                generated_output(), client, "ray-request-17"
            ):
                pass
            assert (
                "POST",
                "/reservations/ray-request-17/prefill_complete",
                {},
            ) in request_log

            router.on_request_completed(replicas[0].replica_id, "ray-request-17")
            async with asyncio.timeout(2):
                while ("DELETE", "/reservations/ray-request-17", None) not in request_log:
                    await asyncio.sleep(0.01)

        asyncio.run(exercise())
    finally:
        http.shutdown()
        http_thread.join()
        http.server_close()
