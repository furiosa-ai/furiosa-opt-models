from pathlib import Path


def share(worker: str, size: int, devices: Path = Path("/dev/rngd")) -> list[int]:
    """The installed chips of xdist worker `gwK`: installed[K*size : (K+1)*size]."""
    installed = sorted(
        int(node.name.removeprefix("npu").removesuffix("mgmt")) for node in devices.glob("npu*mgmt")
    )
    slot = int(worker.removeprefix("gw"))
    return installed[slot * size : (slot + 1) * size]
