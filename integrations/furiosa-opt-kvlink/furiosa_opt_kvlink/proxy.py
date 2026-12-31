"""A proxy for disaggregated prefill: one OpenAI request in, a prefill on one instance and the
decode on another out.

A completion request goes to the prefill instance first, cut to one token and asking for a remote
decode; the `kv_transfer_params` it returns go to the decode instance with the client's own
request, whose answer streams back unchanged. A prefill that fails or names no transfer leaves
the decode instance to prefill the prompt itself. Every other request goes to the decode instance.

The direction is which instance is which: a GPU prefills for an RNGD, or an RNGD for a GPU. ::

    python -m furiosa_opt_kvlink.proxy --prefill http://gpu:8100 --decode http://rngd:8200 \\
        --port 8000
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Final

logger = logging.getLogger(__name__)

# The requests that carry a prompt to prefill.
PROMPTS: Final = ("/v1/chat/completions", "/v1/completions")
# Response headers that describe this hop, not the answer.
HOP: Final = {"connection", "transfer-encoding", "content-length", "keep-alive", "server", "date"}


def prefill(body: dict[str, Any]) -> dict[str, Any]:
    """`body` as the prefill instance takes it: one token, unstreamed, for a remote decode."""
    request = {key: value for key, value in body.items() if key != "stream_options"}
    request["stream"] = False
    request["max_tokens"] = 1
    if "max_completion_tokens" in request:
        request["max_completion_tokens"] = 1
    request["kv_transfer_params"] = {"do_remote_decode": True}
    return request


class Proxy(BaseHTTPRequestHandler):
    """One client connection."""

    protocol_version = "HTTP/1.1"
    prefiller: str
    decoder: str
    timeout_seconds: float

    def do_GET(self) -> None:  # noqa: N802 - the handler's interface
        self._forward(None)

    def do_POST(self) -> None:  # noqa: N802 - the handler's interface
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        if self.path.split("?")[0] in PROMPTS:
            try:
                body = json.loads(data)
            except ValueError:
                body = None
            if isinstance(body, dict):
                parameters = self._prefill(body)
                if parameters is not None:
                    body["kv_transfer_params"] = parameters
                    data = json.dumps(body).encode()
        self._forward(data)

    def _prefill(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """The transfer parameters of `body`'s prompt, prefilled, or nothing if it was not."""
        data = json.dumps(prefill(body)).encode()
        request = urllib.request.Request(
            self.prefiller + self.path, data, {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                answer = json.load(response)
        except (OSError, ValueError) as error:
            logger.warning("the prefill instance did not prefill: %s", error)
            return None
        parameters = answer.get("kv_transfer_params") if isinstance(answer, dict) else None
        return parameters if isinstance(parameters, dict) else None

    def _forward(self, data: bytes | None) -> None:
        """Send the request to the decode instance and its answer to the client as it arrives."""
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in ("host", "content-length", "connection", "accept-encoding")
        }
        request = urllib.request.Request(
            self.decoder + self.path, data, headers, method=self.command
        )
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as error:
            response = error
        except OSError as error:
            self.send_error(502, f"the decode instance did not answer: {error}")
            return
        with response:
            self.send_response(response.status)
            for key, value in response.headers.items():
                if key.lower() not in HOP:
                    self.send_header(key, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - the base's name
        logger.info("%s %s", self.address_string(), format % args)


def serve(
    prefiller: str, decoder: str, host: str, port: int, timeout: float = 600
) -> ThreadingHTTPServer:
    """A proxy on `host:port` that prefills at `prefiller` and decodes at `decoder`."""
    handler = type(
        "Bound",
        (Proxy,),
        {
            "prefiller": prefiller.rstrip("/"),
            "decoder": decoder.rstrip("/"),
            "timeout_seconds": timeout,
        },
    )
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prefill", required=True, help="the prefill instance's URL")
    parser.add_argument("--decode", required=True, help="the decode instance's URL")
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - a server's default
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=600, help="seconds one instance may take")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    server = serve(
        arguments.prefill, arguments.decode, arguments.host, arguments.port, arguments.timeout
    )
    logger.info("prefill at %s, decode at %s", arguments.prefill, arguments.decode)
    server.serve_forever()


if __name__ == "__main__":
    main()
