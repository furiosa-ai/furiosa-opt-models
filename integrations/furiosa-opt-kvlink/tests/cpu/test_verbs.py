"""What a link holds of libibverbs and gives back, against a library that only counts."""

from __future__ import annotations

import ctypes as C

import pytest

from furiosa_opt_kvlink import verbs

pytestmark = pytest.mark.cpu


class Library:
    """libibverbs with one device, `fake0`, whose calls fail from `failing` on."""

    def __init__(self, failing: str | None = None) -> None:
        self.failing = failing
        self.calls: list[str] = []
        self.listed = (C.c_void_p * 1)(0x1000)
        self.regions: list[verbs._Mr] = []  # pyright: ignore[reportPrivateUsage]

    def _call(self, name: str, result: int) -> int:
        self.calls.append(name)
        return 0 if name == self.failing else result

    def ibv_get_device_list(self, count: object) -> object:
        count._obj.value = 1  # pyright: ignore[reportAttributeAccessIssue]
        self.calls.append("ibv_get_device_list")
        return None if self.failing == "ibv_get_device_list" else self.listed

    def ibv_free_device_list(self, devices: object) -> None:
        assert devices is self.listed
        self.calls.append("ibv_free_device_list")

    def ibv_get_device_name(self, device: object) -> bytes:
        return b"fake0"

    def ibv_open_device(self, device: object) -> int:
        return self._call("ibv_open_device", 0x2000)

    def ibv_alloc_pd(self, context: int) -> int:
        return self._call("ibv_alloc_pd", 0x3000)

    def ibv_create_cq(self, *arguments: object) -> int:
        return self._call("ibv_create_cq", 0x4000)

    def ibv_reg_dmabuf_mr(self, domain: int, *arguments: object) -> int:
        region = verbs._Mr(lkey=10 + len(self.regions), rkey=20 + len(self.regions))  # pyright: ignore[reportPrivateUsage]
        self.regions.append(region)
        return self._call("ibv_reg_dmabuf_mr", C.addressof(region))

    def ibv_dereg_mr(self, region: int) -> int:
        self.calls.append(f"ibv_dereg_mr:{[C.addressof(r) for r in self.regions].index(region)}")
        return 0

    def __getattr__(self, name: str) -> object:
        # The calls that give a handle back.
        if not name.startswith(("ibv_destroy_", "ibv_dealloc_", "ibv_close_")):
            raise AttributeError(name)
        return lambda handle: self._call(name, 0)


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Library:
    fake = Library()
    monkeypatch.setattr(verbs, "_ibverbs", lambda: fake)
    return fake


def test_link_frees_the_device_list_once_the_device_is_open(library: Library) -> None:
    library.failing = "ibv_alloc_pd"
    with pytest.raises(OSError, match="allocating on fake0"):
        _ = verbs.Link("fake0", 0)
    opened = library.calls.index("ibv_open_device")
    assert library.calls.index("ibv_free_device_list") == opened + 1


def test_link_frees_the_device_list_of_an_unknown_device(library: Library) -> None:
    with pytest.raises(LookupError, match="not among"):
        _ = verbs.Link("other0", 0)
    assert library.calls == ["ibv_get_device_list", "ibv_free_device_list"]


def test_link_that_lists_no_device_frees_nothing(library: Library) -> None:
    library.failing = "ibv_get_device_list"
    with pytest.raises(OSError, match="listing"):
        _ = verbs.Link("fake0", 0)
    assert library.calls == ["ibv_get_device_list"]


@pytest.mark.parametrize(
    ("failing", "released"),
    [
        ("ibv_open_device", []),
        # The completion queue was made beside the domain that failed.
        ("ibv_alloc_pd", ["ibv_destroy_cq", "ibv_close_device"]),
        ("ibv_create_cq", ["ibv_dealloc_pd", "ibv_close_device"]),
    ],
)
def test_link_that_fails_to_open_gives_back_what_it_took(
    library: Library, failing: str, released: list[str]
) -> None:
    library.failing = failing
    with pytest.raises(OSError):
        _ = verbs.Link("fake0", 0)
    closing = [call for call in library.calls if call.startswith(("ibv_d", "ibv_close"))]
    assert closing == released


def held(library: Library) -> verbs.Link:
    """A link past its opening, which holds a domain of `library`."""
    link = object.__new__(verbs.Link)
    link._context = link._completions = link._queue = 0  # pyright: ignore[reportPrivateUsage]
    link._domain = 0x3000  # pyright: ignore[reportPrivateUsage]
    link._regions = {}  # pyright: ignore[reportPrivateUsage]
    return link


def test_deregister_gives_one_region_back(library: Library) -> None:
    link = held(library)
    first, second = link.register(3, 4096), link.register(4, 8192)
    assert (first.key, first.remote, second.key, second.remote) == (10, 20, 11, 21)
    link.deregister(first)
    assert library.calls[-1] == "ibv_dereg_mr:0"
    with pytest.raises(ValueError, match="no such region"):
        link.deregister(first)
    # Closing gives back only what the link still holds.
    link.close()
    assert [call for call in library.calls if call.startswith("ibv_dereg_mr")] == [
        "ibv_dereg_mr:0",
        "ibv_dereg_mr:1",
    ]
