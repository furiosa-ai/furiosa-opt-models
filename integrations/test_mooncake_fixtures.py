"""Mooncake contract setup reaps its subprocess even before yielding a fixture."""

import subprocess
from types import SimpleNamespace

import pytest
from integrations.mooncake_contracts import fixtures


@pytest.mark.parametrize("interrupted", [False, True])
def test_master_setup_failure_terminates_and_kills_unresponsive_process(
    tmp_path, monkeypatch, interrupted: bool
):
    calls = []

    class Process:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")

        def wait(self, timeout):
            calls.append("wait")
            if calls.count("wait") == 1:
                raise subprocess.TimeoutExpired("mooncake_master", timeout)
            return 0

    monkeypatch.setattr(fixtures.shutil, "which", lambda _name: "mooncake_master")
    monkeypatch.setattr(fixtures, "_free_port", lambda **_kwargs: 50051)
    monkeypatch.setattr(fixtures.subprocess, "Popen", lambda *_args, **_kwargs: Process())
    clock = iter([0, 31])
    monkeypatch.setattr(fixtures.time, "monotonic", lambda: next(clock))

    def connect(*_args, **_kwargs):
        if interrupted:
            raise KeyboardInterrupt("setup interrupted")
        raise OSError("not ready")

    monkeypatch.setattr(fixtures.socket, "create_connection", connect)
    factory = SimpleNamespace(mktemp=lambda _name: tmp_path)
    generator = fixtures.mooncake_master.__wrapped__(factory)
    with pytest.raises(KeyboardInterrupt if interrupted else pytest.fail.Exception):
        next(generator)
    assert calls == ["terminate", "wait", "kill", "wait"]
