"""The served weights sleep, wake and reload by SGLang's requests, and no other update or read of
them starts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sglang.srt.managers.scheduler_components import weight_updater

from furiosa_opt_sglang.checkpoint import Source
from furiosa_opt_sglang.decoder import weights
from furiosa_opt_sglang.decoder.weights import Controls, Module


@dataclass(frozen=True)
class Decoder:
    """A decoder whose weights are the name of where they came from."""

    source: Source
    placed: str | None = "files"
    staged: str | None = None
    device: Any = field(default_factory=lambda: SimpleNamespace(synchronize=lambda: None))

    def sleep(self) -> Decoder:
        return replace(self, placed=None)

    def wake(self) -> Decoder:
        return replace(self, placed=self.staged or "files")

    def reopen(self) -> str:
        if not Path(self.source.model).is_dir():
            raise FileNotFoundError(self.source.model)
        return "reopened"

    def reload(self, source: str) -> Decoder:
        return replace(self, placed=source)


class Pool:
    def __init__(self) -> None:
        self.allocate()

    def allocate(self) -> None:
        self.storage: str | None = "pages"

    def release(self) -> None:
        self.storage = None


Open = Callable[..., tuple[Any, Controls, list[str]]]


@pytest.fixture
def opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Open:
    """A module that serves `tmp_path` and its controls, beside the cache flushes they asked for."""

    def build(*, saver: bool = True, staged: str | None = None) -> tuple[Any, Controls, list[str]]:
        features = SimpleNamespace(enable_memory_saver=saver)
        group = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None))
        monkeypatch.setattr(weights, "get_exec", lambda: SimpleNamespace(features=features))
        monkeypatch.setattr(weight_updater, "get_parallel", lambda: group)
        decoder: Any = Decoder(Source(str(tmp_path), None, {}), staged=staged)
        pool: Any = Pool()
        module = Module(decoder, pool, None)
        flushes: list[str] = []

        def flush(**_: object) -> bool:
            flushes.append("flush")
            return True

        controls = Controls(
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=module)),
            draft_worker=None,
            memory_saver_adapter=SimpleNamespace(pause=lambda _: None, resume=lambda _: None),
            flush_cache=flush,
            is_fully_idle=lambda **_: True,
        )
        return module, controls, flushes

    return build


@pytest.mark.parametrize(
    ("staged", "flushes"), [(None, ["flush"]), ("host", [])], ids=["files", "host-copy"]
)
def test_moves_the_memory_of_each_tag(opened: Open, staged: str | None, flushes: list[str]) -> None:
    """SGLang's tags release and restore the engine's memory; weights that come back from the files
    may be others than the cached rows were computed with, so releasing them flushes the cache."""
    module, controls, flushed = opened(staged=staged)
    adapter = controls.memory_saver_adapter
    adapter.pause("weights")
    assert (module.decoder.placed, module.pool.storage, flushed) == (None, "pages", flushes)
    adapter.pause("kv_cache")
    adapter.pause("cuda_graph")
    assert module.pool.storage is None
    adapter.resume("kv_cache")
    adapter.resume("weights")
    assert (module.decoder.placed, module.pool.storage) == (staged or "files", "pages")


def test_keeps_the_memory_without_the_saver(opened: Open) -> None:
    """Without `--enable-memory-saver` a release request moves nothing, as in SGLang."""
    module, controls, _ = opened(saver=False)
    controls.memory_saver_adapter.pause("weights")
    assert module.decoder.placed == "files"


def test_reloads_only_the_served_checkpoint(opened: Open, tmp_path: Path) -> None:
    """The served checkpoint reloads by its name or its directory; another source, format or part
    of it leaves the weights as they are, and so does a checkpoint that is gone."""
    module, _, _ = opened()
    for path, load_format, chosen in (
        ("another/checkpoint", None, None),
        (str(tmp_path.parent), None, None),
        (str(tmp_path), "dummy", None),
        (str(tmp_path), None, lambda _name: True),
    ):
        assert not module.update_weights_from_disk(path, load_format, chosen)[0]
    assert module.decoder.placed == "files"
    for path in (str(tmp_path), str(tmp_path / "sub" / "..")):
        assert module.update_weights_from_disk(path, "auto")[0]
        assert module.decoder.placed == "reopened"
    module.release("weights", lambda: True)
    assert module.update_weights_from_disk(str(tmp_path), None) == (
        False,
        "resume the weights first",
    )
    module.wake("weights")
    tmp_path.rmdir()
    assert not module.update_weights_from_disk(str(tmp_path), None)[0]
    assert module.decoder.placed == "files"


def test_starts_no_other_update_or_read(opened: Open) -> None:
    """Updates from tensors and reads of the weights fail with the plugin's reason, before SGLang
    opens an update session or a process group."""
    module, controls, _ = opened()
    tensors: Any = SimpleNamespace(serialized_named_tensors=[])
    begun: Any = SimpleNamespace(selector="all")
    replies = [
        controls.begin_weight_update(begun),
        controls.end_weight_update(begun),
        controls.update_weights_from_tensor(tensors),
        controls.update_weights_from_distributed(tensors),
    ]
    assert [(reply.success, reply.message) for reply in replies] == [
        (False, weights.LOAD_UNSUPPORTED)
    ] * 4
    name: Any = SimpleNamespace(name="lm_head.weight")
    assert controls.get_weights_by_name(name).parameter is None
    for update in (
        module.init_weights_update_group,
        module.destroy_weights_update_group,
        module.update_weights_from_ipc,
    ):
        assert update("group") == (False, weights.LOAD_UNSUPPORTED)
    for export in (
        module.init_weights_send_group_for_remote_instance,
        module.send_weights_to_remote_instance,
    ):
        assert export("address", "1", group_name="group") == (False, weights.READ_UNSUPPORTED)
    for save in (module.save_remote_model, module.save_sharded_model):
        with pytest.raises(NotImplementedError, match="does not export"):
            save(path="/tmp/weights")
