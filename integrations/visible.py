import re
from pathlib import Path
from typing import Final

_NODE: Final = re.compile(r"^npu([0-9]+)mgmt$")
_WORKER: Final = re.compile(r"^gw([0-9]+)$")
_DEFAULT_DEVICES: Final = Path("/dev/rngd")


def installed(devices: Path = _DEFAULT_DEVICES) -> list[int]:
    """Numerically sorted chip indices exposed under `devices` (default `/dev/rngd`)."""
    if not devices.is_dir():
        return []
    return sorted(
        int(match.group(1)) for entry in devices.iterdir() if (match := _NODE.match(entry.name))
    )


def share(worker: str, size: int, devices: Path = _DEFAULT_DEVICES) -> list[int]:
    """The installed chips of xdist worker `gwK`: installed[K*size : (K+1)*size]."""
    if size < 1:
        raise ValueError(f"chip count must be at least 1, got {size}")
    match = _WORKER.match(worker)
    if match is None:
        raise ValueError(f"xdist worker must match gw<N>, got {worker!r}")
    slot = int(match.group(1))
    chips = installed(devices)
    return chips[slot * size : (slot + 1) * size]
