import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from integrations.visible import installed, share

pytestmark = pytest.mark.cpu

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
VISIBLE_SCRIPT: Final = REPO_ROOT / ".config/visible"
_SCHEDULER_ENV: Final = frozenset(
    {
        "NEXTEST_TEST_GLOBAL_SLOT",
        "PYTEST_XDIST_WORKER",
        "FURIOSA_VISIBLE_CHIPS",
    }
)


def _populate_devices(directory: Path, indices: tuple[int, ...] = (10, 4, 5, 6, 7, 2)) -> None:
    for chip in indices:
        (directory / f"npu{chip}mgmt").touch()
        (directory / f"npu{chip}pe0").touch()
    # Non-matching device names must be ignored by both shell and Python selectors.
    (directory / "npu0_foo_mgmt").touch()
    (directory / "npumgmt").touch()


@pytest.mark.parametrize(
    ("worker", "size", "expected"),
    [("gw0", 2, [2, 4]), ("gw1", 2, [5, 6]), ("gw2", 2, [7, 10]), ("gw3", 2, []), ("gw3", 1, [6])],
)
def test_worker_sees_its_share_of_numerically_sorted_chips(
    tmp_path: Path, worker: str, size: int, expected: list[int]
) -> None:
    """`share()` ignores non-numeric device names and slices numerically sorted indices."""
    _populate_devices(tmp_path)
    assert installed(tmp_path) == [2, 4, 5, 6, 7, 10]
    assert share(worker, size, tmp_path) == expected


@pytest.mark.parametrize(("worker", "size"), [("bad", 1), ("gw", 1), ("gw-1", 1), ("gw0", 0)])
def test_share_refuses_invalid_worker_or_size(tmp_path: Path, worker: str, size: int) -> None:
    """Invalid worker identifiers and non-positive chip counts raise `ValueError`."""
    _populate_devices(tmp_path)
    with pytest.raises(ValueError):
        _ = share(worker, size, tmp_path)


def _run_visible(
    devices: Path,
    size: str,
    env: dict[str, str] | None = None,
    extra_args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k not in _SCHEDULER_ENV}
    if env:
        clean.update(env)
    return subprocess.run(
        [
            "bash",
            str(VISIBLE_SCRIPT),
            "--devices",
            str(devices),
            *extra_args,
            size,
            "bash",
            "-c",
            'printf "%s" "${FURIOSA_VISIBLE_CHIPS-<UNSET>}"',
        ],
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("slot", "size", "expected"),
    [("0", "2", "2,4"), ("1", "2", "5,6"), ("2", "2", "7,10"), ("0", "1", "2")],
)
def test_nextest_wrapper_sets_exact_chip_slice(
    tmp_path: Path, slot: str, size: str, expected: str
) -> None:
    """`.config/visible` exports the worker's exact chip slice on device hosts."""
    _populate_devices(tmp_path)
    result = _run_visible(tmp_path, size, {"NEXTEST_TEST_GLOBAL_SLOT": slot})
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected


@pytest.mark.parametrize(
    ("size", "extra_env", "label"),
    [
        ("2", {}, "missing-slot"),
        ("2", {"NEXTEST_TEST_GLOBAL_SLOT": "abc"}, "non-numeric-slot"),
        ("1", {"NEXTEST_TEST_GLOBAL_SLOT": "08"}, "octal-slot"),
        ("1", {"NEXTEST_TEST_GLOBAL_SLOT": "00"}, "leading-zero-slot"),
        ("0", {"NEXTEST_TEST_GLOBAL_SLOT": "0"}, "zero-size"),
        ("4", {"NEXTEST_TEST_GLOBAL_SLOT": "1"}, "short-slice"),
        ("2", {"NEXTEST_TEST_GLOBAL_SLOT": "3"}, "empty-slice"),
    ],
)
def test_nextest_wrapper_refuses_invalid_slot_or_short_slice(
    tmp_path: Path, size: str, extra_env: dict[str, str], label: str
) -> None:
    """`.config/visible` fails loudly without executing the child on invalid slots or slices."""
    _populate_devices(tmp_path)
    result = _run_visible(tmp_path, size, extra_env)
    assert result.returncode != 0, f"{label} unexpectedly succeeded: {result.stdout!r}"
    assert result.stdout == "", f"{label} executed child process: {result.stdout!r}"
    assert result.stderr.strip()


def test_nextest_wrapper_rejects_octal_slot_even_with_ten_devices(tmp_path: Path) -> None:
    """A leading-zero slot like `08` fails before arithmetic instead of running unmasked."""
    _populate_devices(tmp_path, tuple(range(10)))
    result = _run_visible(tmp_path, "1", {"NEXTEST_TEST_GLOBAL_SLOT": "08"})
    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip()


@pytest.mark.parametrize(
    ("slot", "size"),
    [("18446744073709551616", "1"), ("0", "18446744073709551616")],
)
def test_nextest_wrapper_rejects_integer_overflow_without_running_child(
    tmp_path: Path, slot: str, size: str
) -> None:
    """64-bit wrapping slot or size values fail before arithmetic instead of wrapping to slot 0."""
    (tmp_path / "npu7mgmt").touch()
    result = _run_visible(tmp_path, size, {"NEXTEST_TEST_GLOBAL_SLOT": slot})
    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip()


def test_nextest_wrapper_passes_through_without_devices(tmp_path: Path) -> None:
    """Without RNGD management devices, `.config/visible` leaves `FURIOSA_VISIBLE_CHIPS` alone."""
    missing = tmp_path / "absent"
    result = _run_visible(missing, "1", {"FURIOSA_VISIBLE_CHIPS": "preset"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "preset"


def test_nextest_wrapper_require_devices_fails_without_devices(tmp_path: Path) -> None:
    """With `--require-devices`, missing or empty device directories fail before running child."""
    missing = tmp_path / "absent"
    empty = tmp_path / "empty"
    empty.mkdir()
    for directory in (missing, empty):
        result = _run_visible(
            directory, "1", {"NEXTEST_TEST_GLOBAL_SLOT": "0"}, extra_args=("--require-devices",)
        )
        assert result.returncode != 0
        assert result.stdout == ""
        assert result.stderr.strip()

    populated = tmp_path / "devices"
    populated.mkdir()
    _populate_devices(populated)
    ok = _run_visible(
        populated, "2", {"NEXTEST_TEST_GLOBAL_SLOT": "1"}, extra_args=("--require-devices",)
    )
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout == "5,6"


def _configure_conftest(
    tmp_path: Path,
    devices: Path,
    worker: str | None,
    size: str,
    extra_env: dict[str, str] | None = None,
    extra_args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k not in _SCHEDULER_ENV}
    clean["PYTHONPATH"] = str(REPO_ROOT)
    if worker is not None:
        clean["PYTEST_XDIST_WORKER"] = worker
    if extra_env:
        clean.update(extra_env)
    dummy = tmp_path / "test_dummy.py"
    _ = dummy.write_text("def test_noop():\n    pass\n")
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from integrations import visible\n"
        "root = Path(sys.argv[1])\n"
        "original = visible.installed\n"
        "visible.installed = lambda devices=root: original(root)\n"
        "code = pytest.main([\n"
        "    '--collect-only', '-q', '-o', 'addopts=',\n"
        "    '-p', 'no:cacheprovider', '-p', 'no:xdist',\n"
        "    '-p', 'integrations.conftest', '--chips', sys.argv[2], *sys.argv[4:], sys.argv[3],\n"
        "])\n"
        "if code not in (0, 5):\n"
        "    raise SystemExit(code)\n"
        "print(os.environ.get('FURIOSA_VISIBLE_CHIPS', '<UNSET>'))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, str(devices), size, str(dummy), *extra_args],
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )


def test_conftest_sets_exact_visible_chips_for_xdist_worker(tmp_path: Path) -> None:
    """Configuring `integrations.conftest` inside an xdist worker pins its exact chip slice."""
    devices = tmp_path / "devices"
    devices.mkdir()
    _populate_devices(devices)
    result = _configure_conftest(tmp_path, devices, "gw1", "2")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1].strip() == "5,6"


@pytest.mark.parametrize(
    ("worker", "size"),
    [("gw1", "4"), ("gw3", "2"), ("bad", "1"), ("gw0", "0")],
)
def test_conftest_refuses_short_empty_or_invalid_xdist_slice(
    tmp_path: Path, worker: str, size: str
) -> None:
    """An xdist worker on a device host fails if its chip slice is short, empty, or invalid."""
    devices = tmp_path / "devices"
    devices.mkdir()
    _populate_devices(devices)
    result = _configure_conftest(tmp_path, devices, worker, size)
    assert result.returncode != 0, result.stdout


def test_conftest_leaves_mask_alone_without_devices(tmp_path: Path) -> None:
    """Without RNGD devices, `integrations.conftest` leaves `FURIOSA_VISIBLE_CHIPS` alone."""
    result = _configure_conftest(
        tmp_path, tmp_path / "absent", "gw0", "2", {"FURIOSA_VISIBLE_CHIPS": "preset"}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1].strip() == "preset"


@pytest.mark.parametrize("worker", ["gw0", None])
def test_conftest_require_devices_fails_without_devices(tmp_path: Path, worker: str | None) -> None:
    """With `--require-devices`, absent RNGD devices fail configuration in worker and controller."""
    missing = _configure_conftest(
        tmp_path, tmp_path / "absent", worker, "2", extra_args=("--require-devices",)
    )
    assert missing.returncode != 0, missing.stdout + missing.stderr

    devices = tmp_path / "devices"
    devices.mkdir()
    _populate_devices(devices)
    ok = _configure_conftest(tmp_path, devices, worker, "2", extra_args=("--require-devices",))
    assert ok.returncode == 0, ok.stdout + ok.stderr
