"""Chips are leased to one holder at a time, and returned however the holder ends."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.integrations.device import Device
from tests.integrations.inventory import REPO_ROOT


def make_devices(root: Path, *indices: int) -> Path:
    devices = root / "dev"
    devices.mkdir()
    for index in indices:
        (devices / f"npu{index}mgmt").touch()
    # Non-management device nodes are ignored.
    (devices / "npu0pe0").touch()
    (devices / "other").touch()
    return devices


def test_device_installed_sorts_numerically_and_formats_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Device discovery sorts indices numerically and formats or binds `FURIOSA_VISIBLE_CHIPS`."""
    assert Device.installed(tmp_path / "missing") == ()
    devices = make_devices(tmp_path, 10, 2, 0, 1)
    assert Device.installed(devices) == (0, 1, 2, 10)
    device = Device((2, 10))
    assert device.visible == "2,10"
    assert device.env({"EXISTING": "1"}) == {"EXISTING": "1", "FURIOSA_VISIBLE_CHIPS": "2,10"}

    monkeypatch.delenv("FURIOSA_VISIBLE_CHIPS", raising=False)
    with device.bind():
        assert os.environ["FURIOSA_VISIBLE_CHIPS"] == "2,10"
    assert "FURIOSA_VISIBLE_CHIPS" not in os.environ

    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "7")
    with device.bind():
        assert os.environ["FURIOSA_VISIBLE_CHIPS"] == "2,10"
    assert os.environ["FURIOSA_VISIBLE_CHIPS"] == "7"


def test_device_open_rejects_invalid_or_unavailable_counts(tmp_path: Path) -> None:
    """Opening fails immediately on non-positive counts or insufficient installed chips."""
    devices = make_devices(tmp_path, 0, 1)
    pool = tmp_path / "pool"
    with (
        pytest.raises(ValueError, match="at least 1"),
        Device.open(0, devices=devices, pool=pool),
    ):
        pass
    with (
        pytest.raises(RuntimeError, match="need 3 RNGD chips"),
        Device.open(3, devices=devices, pool=pool),
    ):
        pass


def test_device_open_allocates_disjoint_chips_and_releases_on_exit(tmp_path: Path) -> None:
    """Concurrent opens receive disjoint chip sets and return them on normal or error exit."""
    devices = make_devices(tmp_path, 0, 1, 2, 3)
    pool = tmp_path / "pool"
    with Device.open(2, devices=devices, pool=pool) as first:
        assert first.chips == (0, 1)
        with Device.open(2, devices=devices, pool=pool) as second:
            assert second.chips == (2, 3)
            with (
                pytest.raises(TimeoutError),
                Device.open(1, devices=devices, pool=pool, timeout=0.05),
            ):
                pass
        with pytest.raises(RuntimeError, match="boom"):
            with Device.open(1, devices=devices, pool=pool) as third:
                assert third.chips == (2,)
                raise RuntimeError("boom")
        with Device.open(2, devices=devices, pool=pool) as reused:
            assert reused.chips == (2, 3)


def test_device_open_releases_partial_locks_and_waits_for_multi_chip_capacity(
    tmp_path: Path,
) -> None:
    """A 2-chip waiter does not leak partial locks on timeout and proceeds once chips free."""
    devices = make_devices(tmp_path, 0, 1)
    pool = tmp_path / "pool"
    acquired: list[tuple[int, ...]] = []
    ready = threading.Event()

    def waiter() -> None:
        ready.set()
        with Device.open(2, devices=devices, pool=pool, timeout=5.0) as device:
            acquired.append(device.chips)

    with Device.open(1, devices=devices, pool=pool) as first:
        assert first.chips == (0,)
        # Chip 1 is free, so a 2-chip request takes it temporarily, drops it, and times out cleanly.
        with (
            pytest.raises(TimeoutError),
            Device.open(2, devices=devices, pool=pool, timeout=0.05),
        ):
            pass
        # Chip 1 must remain free after the failed 2-chip attempt.
        with Device.open(1, devices=devices, pool=pool, timeout=0.5) as second:
            assert second.chips == (1,)
        thread = threading.Thread(target=waiter)
        thread.start()
        assert ready.wait(timeout=2.0)
        time.sleep(0.1)
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert acquired == [(0, 1)]


def test_device_open_reclaims_chips_when_holder_process_is_killed(tmp_path: Path) -> None:
    """OS kernel releases `flock` locks immediately if a worker dies via SIGKILL."""
    devices = make_devices(tmp_path, 0)
    pool = tmp_path / "pool"
    script = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from tests.integrations.device import Device; "
        f"cm = Device.open(1, devices=Path({str(devices)!r}), pool=Path({str(pool)!r})); "
        "device = cm.__enter__(); print(device.chips, flush=True); "
        "import time; time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "(0,)"
            with (
                pytest.raises(TimeoutError),
                Device.open(1, devices=devices, pool=pool, timeout=0.05),
            ):
                pass
            proc.kill()
            _ = proc.wait(timeout=5)
            with Device.open(1, devices=devices, pool=pool, timeout=1.0) as reclaimed:
                assert reclaimed.chips == (0,)
        finally:
            if proc.poll() is None:
                proc.kill()
                _ = proc.wait(timeout=5)


def hold_one_chip(
    devices: str, pool: str, result_queue: multiprocessing.Queue[tuple[int, ...]]
) -> None:
    with Device.open(1, devices=Path(devices), pool=Path(pool), timeout=5.0) as device:
        time.sleep(0.15)
        result_queue.put(device.chips)


def test_device_open_serializes_across_processes(tmp_path: Path) -> None:
    """Two child processes competing for one chip run exclusively without overlap."""
    devices = make_devices(tmp_path, 0)
    pool = tmp_path / "pool"
    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue[tuple[int, ...]] = ctx.Queue()
    workers = [
        ctx.Process(target=hold_one_chip, args=(str(devices), str(pool), queue)) for _ in range(2)
    ]
    start = time.monotonic()
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
        assert worker.exitcode == 0
    elapsed = time.monotonic() - start
    results = [queue.get(timeout=1), queue.get(timeout=1)]
    assert results == [(0,), (0,)]
    assert elapsed >= 0.25
