"""The proxy's two hops, against stand-in instances."""

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from furiosa_opt_kvlink import proxy


def instance(answer):
    """A stand-in instance that records the bodies it was sent and answers `answer(body)`."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            status, reply = answer(body)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            data = b'{"data": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def post(server, path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_address[1]}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def bound(prefiller, decoder):
    server = proxy.serve(
        f"http://127.0.0.1:{prefiller.server_address[1]}",
        f"http://127.0.0.1:{decoder.server_address[1]}",
        "127.0.0.1",
        0,
        timeout=10,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_a_prompt_prefills_on_one_instance_and_decodes_on_the_other() -> None:
    held = {
        "do_remote_prefill": True,
        "remote_request_id": "r",
        "remote_host": "h",
        "remote_port": 1,
    }
    prefiller, prefilled = instance(lambda body: (200, {"kv_transfer_params": held}))
    decoder, decoded = instance(lambda body: (200, {"choices": [{"text": "ok"}]}))
    server = bound(prefiller, decoder)
    body = {
        "model": "m",
        "prompt": "p",
        "max_tokens": 32,
        "stream_options": {"include_usage": True},
    }
    assert post(server, "/v1/completions", body) == {"choices": [{"text": "ok"}]}
    assert prefilled == [
        {
            "model": "m",
            "prompt": "p",
            "max_tokens": 1,
            "stream": False,
            "kv_transfer_params": {"do_remote_decode": True},
        }
    ]
    assert decoded == [{**body, "kv_transfer_params": held}]


def test_a_failed_prefill_leaves_the_decode_instance_the_prompt() -> None:
    prefiller, _ = instance(lambda body: (500, {"error": "down"}))
    decoder, decoded = instance(lambda body: (200, {"choices": []}))
    server = bound(prefiller, decoder)
    body = {"model": "m", "messages": [{"role": "user", "content": "p"}]}
    assert post(server, "/v1/chat/completions", body) == {"choices": []}
    assert decoded == [body]


def test_other_requests_go_to_the_decode_instance() -> None:
    prefiller, prefilled = instance(lambda body: (200, {}))
    decoder, _ = instance(lambda body: (200, {}))
    server = bound(prefiller, decoder)
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/models"
    with urllib.request.urlopen(url, timeout=10) as response:
        assert json.load(response) == {"data": []}
    assert prefilled == []
