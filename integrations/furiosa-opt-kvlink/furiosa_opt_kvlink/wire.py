"""The side channel's messages: one JSON object a frame, a little-endian length before each."""

from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import socket

# A frame past this is a peer speaking another protocol, not a message.
LIMIT: Final = 64 << 20

Message = dict[str, object]


def send(sock: socket.socket, message: Message) -> None:
    """Send `message` as one frame."""
    data = json.dumps(message, separators=(",", ":")).encode()
    sock.sendall(struct.pack("<I", len(data)) + data)


def receive(sock: socket.socket) -> Message:
    """The next frame's message. Raises `ConnectionError` when the peer closed, and `ValueError` for
    a frame that is too long or holds no JSON object."""
    (length,) = struct.unpack("<I", _exactly(sock, 4))
    if length > LIMIT:
        raise ValueError(f"a {length} byte frame exceeds the {LIMIT} byte limit")
    message: object = json.loads(_exactly(sock, length))
    if not isinstance(message, dict):
        raise ValueError("a frame holds a JSON object")
    return message  # pyright: ignore[reportUnknownVariableType]


def _exactly(sock: socket.socket, length: int) -> bytes:
    data = bytearray()
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise ConnectionError("the peer closed the side channel")
        data += chunk
    return bytes(data)
