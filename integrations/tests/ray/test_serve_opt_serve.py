import asyncio
import importlib.util
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


_EXAMPLE_PATH = Path(__file__).resolve().parents[3] / "examples/ray/serve_opt_serve.py"
_EXAMPLE_SPEC = importlib.util.spec_from_file_location("serve_opt_serve", _EXAMPLE_PATH)
if _EXAMPLE_SPEC is None or _EXAMPLE_SPEC.loader is None:
    raise RuntimeError(f"could not load Ray Serve example at {_EXAMPLE_PATH}")
_EXAMPLE_MODULE = importlib.util.module_from_spec(_EXAMPLE_SPEC)
_EXAMPLE_SPEC.loader.exec_module(_EXAMPLE_MODULE)
OptServeReplica = _EXAMPLE_MODULE.OptServeReplica


class FakeUpstreamResponse:
    status_code = 200
    headers = {
        "content-type": "text/event-stream",
        "content-length": "26",
        "connection": "keep-alive",
        "x-request-id": "request-17",
    }

    def __init__(self):
        self.closed = False

    async def aiter_bytes(self):
        yield b'data: {"choices":[]}'
        yield b"\n\ndata: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


class ProxyContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_forwards_request_and_streams_response(self):
        sent = {}
        upstream = FakeUpstreamResponse()

        class FakeClient:
            def build_request(self, method, url, *, headers, content):
                sent.update(method=method, url=url, headers=headers, content=content)
                return object()

            async def send(self, request, *, stream):
                sent["stream"] = stream
                return upstream

            async def aclose(self):
                sent["client_closed"] = True

        class FakeStreamingResponse:
            def __init__(self, body, *, status_code, headers, background):
                self.body = body
                self.status_code = status_code
                self.headers = headers
                self.background = background

        class FakeBackgroundTask:
            def __init__(self, function):
                self.function = function

            async def __call__(self):
                await self.function()

        httpx = types.ModuleType("httpx")
        httpx.AsyncClient = lambda **kwargs: FakeClient()
        starlette = types.ModuleType("starlette")
        starlette.__path__ = []
        background = types.ModuleType("starlette.background")
        background.BackgroundTask = FakeBackgroundTask
        responses = types.ModuleType("starlette.responses")
        responses.StreamingResponse = FakeStreamingResponse
        modules = {
            "httpx": httpx,
            "starlette": starlette,
            "starlette.background": background,
            "starlette.responses": responses,
        }
        replica = object.__new__(OptServeReplica)
        replica._base_url = "http://127.0.0.1:8000"
        request = SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/v1/chat/completions", query="trace=1"),
            headers={
                "content-type": "application/json",
                "authorization": "Bearer test-key",
                "host": "ray.example",
                "connection": "keep-alive",
            },
            body=lambda: asyncio.sleep(0, result=b'{"model":"qwen3"}'),
        )

        with patch.dict(sys.modules, modules):
            response = await replica(request)
            body = b"".join([chunk async for chunk in response.body])
            await response.background()

        self.assertEqual(sent["method"], "POST")
        self.assertEqual(sent["url"], "http://127.0.0.1:8000/v1/chat/completions?trace=1")
        self.assertEqual(sent["headers"]["authorization"], "Bearer test-key")
        self.assertNotIn("host", sent["headers"])
        self.assertEqual(sent["content"], b'{"model":"qwen3"}')
        self.assertTrue(sent["stream"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/event-stream")
        self.assertNotIn("content-length", response.headers)
        self.assertEqual(body, b'data: {"choices":[]}\n\ndata: [DONE]\n\n')
        self.assertTrue(upstream.closed)
        self.assertTrue(sent["client_closed"])


class ChildLifecycleTests(unittest.TestCase):
    def test_starts_waits_for_ready_and_stops_child(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            config = directory / "opt-serve.toml"
            config.write_text(f'bind = "127.0.0.1:{port}"\n', encoding="utf-8")
            binary = directory / "fake-opt-serve"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import sys, tomllib\n"
                "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
                "with open(sys.argv[2], 'rb') as config_file: config = tomllib.load(config_file)\n"
                "host, port = config['bind'].rsplit(':', 1)\n"
                "class Handler(BaseHTTPRequestHandler):\n"
                " def do_GET(self):\n"
                "  self.send_response(200 if self.path == '/ready' else 404)\n"
                "  self.end_headers()\n"
                " def log_message(self, *args): pass\n"
                "HTTPServer((host, int(port)), Handler).serve_forever()\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)

            replica = OptServeReplica(str(binary), str(config), startup_timeout_s=5)
            process = replica._process
            self.assertIsNone(process.poll())
            replica.shutdown()
            self.assertIsNotNone(process.poll())


if __name__ == "__main__":
    unittest.main()
