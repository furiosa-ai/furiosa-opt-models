"""Frames survive a socket that delivers them in pieces."""

from __future__ import annotations

import socket
import struct

import pytest

from furiosa_opt_kvlink import wire

pytestmark = pytest.mark.cpu


def test_round_trips_messages() -> None:
    left, right = socket.socketpair()
    with left, right:
        wire.send(left, {"kind": "load", "blocks": [3, 4, 9], "positions": 40})
        wire.send(left, {"kind": "done"})
        assert wire.receive(right) == {"kind": "load", "blocks": [3, 4, 9], "positions": 40}
        assert wire.receive(right) == {"kind": "done"}


def test_reports_a_closed_peer() -> None:
    left, right = socket.socketpair()
    with right:
        left.close()
        with pytest.raises(ConnectionError):
            _ = wire.receive(right)


def test_refuses_frames_that_are_no_message() -> None:
    left, right = socket.socketpair()
    with left, right:
        left.sendall(struct.pack("<I", wire.LIMIT + 1))
        with pytest.raises(ValueError, match="exceeds"):
            _ = wire.receive(right)
    left, right = socket.socketpair()
    with left, right:
        left.sendall(struct.pack("<I", 2) + b"[]")
        with pytest.raises(ValueError, match="JSON object"):
            _ = wire.receive(right)
