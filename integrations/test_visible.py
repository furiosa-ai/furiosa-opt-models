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
CHIP_PASSES_SCRIPT: Final = REPO_ROOT / ".github/actions/test/pass/chip-passes.sh"
_SCHEDULER_ENV: Final = frozenset(
    {
        "NEXTEST_TEST_GLOBAL_SLOT",
        "PYTEST_XDIST_WORKER",
        "FURIOSA_TEST_CHIPS",
        "FURIOSA_VISIBLE_CHIPS",
        "RNGD_DEVICES",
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


def _run_visible(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k not in _SCHEDULER_ENV}
    clean.update(env)
    return subprocess.run(
        [
            "bash",
            str(VISIBLE_SCRIPT),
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
    result = _run_visible(
        {
            "RNGD_DEVICES": str(tmp_path),
            "FURIOSA_TEST_CHIPS": size,
            "NEXTEST_TEST_GLOBAL_SLOT": slot,
        }
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected


@pytest.mark.parametrize(
    ("extra_env", "label"),
    [
        ({"FURIOSA_TEST_CHIPS": "2"}, "missing-slot"),
        ({"FURIOSA_TEST_CHIPS": "2", "NEXTEST_TEST_GLOBAL_SLOT": "abc"}, "non-numeric-slot"),
        ({"FURIOSA_TEST_CHIPS": "1", "NEXTEST_TEST_GLOBAL_SLOT": "08"}, "octal-slot"),
        ({"FURIOSA_TEST_CHIPS": "1", "NEXTEST_TEST_GLOBAL_SLOT": "00"}, "leading-zero-slot"),
        ({"FURIOSA_TEST_CHIPS": "0", "NEXTEST_TEST_GLOBAL_SLOT": "0"}, "zero-size"),
        ({"FURIOSA_TEST_CHIPS": "4", "NEXTEST_TEST_GLOBAL_SLOT": "1"}, "short-slice"),
        ({"FURIOSA_TEST_CHIPS": "2", "NEXTEST_TEST_GLOBAL_SLOT": "3"}, "empty-slice"),
    ],
)
def test_nextest_wrapper_refuses_invalid_slot_or_short_slice(
    tmp_path: Path, extra_env: dict[str, str], label: str
) -> None:
    """`.config/visible` fails loudly without executing the child on invalid slots or slices."""
    _populate_devices(tmp_path)
    result = _run_visible({"RNGD_DEVICES": str(tmp_path), **extra_env})
    assert result.returncode != 0, f"{label} unexpectedly succeeded: {result.stdout!r}"
    assert result.stdout == "", f"{label} executed child process: {result.stdout!r}"
    assert result.stderr.strip()


def test_nextest_wrapper_rejects_octal_slot_even_with_ten_devices(tmp_path: Path) -> None:
    """A leading-zero slot like `08` fails before arithmetic instead of running unmasked."""
    _populate_devices(tmp_path, tuple(range(10)))
    result = _run_visible(
        {
            "RNGD_DEVICES": str(tmp_path),
            "FURIOSA_TEST_CHIPS": "1",
            "NEXTEST_TEST_GLOBAL_SLOT": "08",
        }
    )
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
    result = _run_visible(
        {
            "RNGD_DEVICES": str(tmp_path),
            "FURIOSA_TEST_CHIPS": size,
            "NEXTEST_TEST_GLOBAL_SLOT": slot,
        }
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip()


def test_nextest_wrapper_passes_through_without_devices(tmp_path: Path) -> None:
    """Without RNGD management devices, `.config/visible` leaves `FURIOSA_VISIBLE_CHIPS` alone."""
    missing = tmp_path / "absent"
    result = _run_visible({"RNGD_DEVICES": str(missing), "FURIOSA_VISIBLE_CHIPS": "preset"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "preset"


def _import_conftest(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k not in _SCHEDULER_ENV}
    clean["PYTHONPATH"] = str(REPO_ROOT)
    clean.update(env)
    script = (
        "import os, integrations.conftest; "
        'print(os.environ.get("FURIOSA_VISIBLE_CHIPS", "<UNSET>"))'
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )


def test_conftest_sets_exact_visible_chips_for_xdist_worker(tmp_path: Path) -> None:
    """Importing `integrations.conftest` inside an xdist worker pins its exact chip slice."""
    _populate_devices(tmp_path)
    result = _import_conftest(
        {
            "RNGD_DEVICES": str(tmp_path),
            "PYTEST_XDIST_WORKER": "gw1",
            "FURIOSA_TEST_CHIPS": "2",
        }
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "5,6"


@pytest.mark.parametrize(
    ("worker", "size"),
    [("gw1", "4"), ("gw3", "2"), ("bad", "1"), ("gw0", "0")],
)
def test_conftest_refuses_short_empty_or_invalid_xdist_slice(
    tmp_path: Path, worker: str, size: str
) -> None:
    """An xdist worker on a device host fails if its chip slice is short, empty, or invalid."""
    _populate_devices(tmp_path)
    result = _import_conftest(
        {
            "RNGD_DEVICES": str(tmp_path),
            "PYTEST_XDIST_WORKER": worker,
            "FURIOSA_TEST_CHIPS": size,
        }
    )
    assert result.returncode != 0, result.stdout


def test_conftest_leaves_mask_alone_without_devices(tmp_path: Path) -> None:
    """Without RNGD devices, `integrations.conftest` leaves `FURIOSA_VISIBLE_CHIPS` alone."""
    result = _import_conftest(
        {
            "RNGD_DEVICES": str(tmp_path / "absent"),
            "PYTEST_XDIST_WORKER": "gw0",
            "FURIOSA_TEST_CHIPS": "2",
            "FURIOSA_VISIBLE_CHIPS": "preset",
        }
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "preset"


@pytest.mark.parametrize("chips", ["18446744073709551616", "0", "08", "-1", ""])
def test_chip_passes_refuses_overflow_or_invalid_count(chips: str) -> None:
    """`chip-passes.sh` fails loudly on wrapping 64-bit or invalid `CHIPS` without passing."""
    env = {k: v for k, v in os.environ.items() if k != "CHIPS"}
    env["CHIPS"] = chips
    result = subprocess.run(
        ["bash", str(CHIP_PASSES_SCRIPT), "rust", "false"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert result.stderr.strip()
