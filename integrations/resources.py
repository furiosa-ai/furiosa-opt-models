import os


def worker() -> int | None:
    name = os.getenv("PYTEST_XDIST_WORKER")
    return None if name is None else int(name.removeprefix("gw"))


def chip_ordinal() -> int:
    return (worker() or 0) * int(os.getenv("FURIOSA_TEST_CHIPS", "1"))


def ports() -> range:
    start = 17000 + 256 * (worker() or 0)
    return range(start, start + 256)
