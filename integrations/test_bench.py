"""A benchmark run measures the checkpoints whose fingerprint changed, carrying the others."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Final, cast, final

import pytest
from integrations.bench import INVENTORY, KERNELS, RUNTIME, SERVING, Inventory, plan
from integrations.conftest import REPO_ROOT

pytestmark = pytest.mark.cpu

HOST: Final = "crates/furiosa-opt-models/src/models/decoder/launch.rs"
KERNEL: Final = "crates/furiosa-opt-kernels/src/models/decoder/wide.rs"
PLUGIN: Final = "integrations/furiosa-opt-vllm/furiosa_opt_vllm/worker.py"
REGISTRY: Final = "crates/furiosa-opt-models/src/registry/decoder.rs"
SATURDAY: Final = date(2026, 1, 3)
SUNDAY: Final = date(2026, 1, 4)
BOTH: Final = (["Base", "Wide"], ["Base", "Wide"])


@final
class Checkout:
    """A repository of two checkpoints, and the artifacts a run downloads into it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.inventory: Inventory = {
            "sweep": {"waves": 2},
            "tasks": {"text": {"serving": {"pr": [1], "nightly": [1]}}},
            "models": [
                {"id": "Base", "task": "text", "forward": "Base", "cadence": "nightly"},
                {"id": "Wide", "task": "text", "forward": "Wide"},
            ],
        }
        self.kernels = {"Base": "b", "Wide": "w"}
        _ = self.git("init", "--quiet")
        self.first = self.commit(HOST, KERNEL, PLUGIN, REGISTRY)

    def git(self, *args: str) -> str:
        user = ("-c", "user.name=test", "-c", "user.email=test@example.com")
        return subprocess.check_output(("git", *user, *args), cwd=self.root, text=True).strip()

    def write(self, path: str, content: object) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        _ = (self.root / path).write_text(json.dumps(content))

    def commit(self, *paths: str) -> str:
        """Commits the inventory and a change to each of `paths`."""
        self.write(INVENTORY, self.inventory)
        for path in paths:
            self.write(path, os.urandom(8).hex())
        _ = self.git("add", INVENTORY, *paths)
        _ = self.git("commit", "--quiet", "--allow-empty", "--message", "change")
        return self.git("rev-parse", "HEAD")

    def plan(
        self, today: date = SUNDAY, *, cadence: str = "auto", base: str = "", force: bool = False
    ) -> tuple[list[str], list[str]]:
        """The checkpoints whose forward test runs, and those served."""
        self.write("kernels/fingerprints.json", self.kernels)
        runs = {"run-forward": True, "run-serving": True, "force-all": force}
        scope = "pr" if base else "nightly"
        chosen = plan(self.root, {"scope": scope, "cadence": cadence, "base": base, **runs}, today)
        self.write("fingerprints.json", chosen.fingerprints)
        return [test.removeprefix("test(=")[:-1] for test in chosen.tests], chosen.served

    def measure(self) -> None:
        """Records the checkout as the last nightly run measured it."""
        _ = self.plan()
        fingerprints = cast("object", json.loads((self.root / "fingerprints.json").read_text()))
        self.write("previous/nightly.json", {"measured": fingerprints})


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


def test_fingerprinted_paths_exist() -> None:
    assert [path for path in RUNTIME + SERVING + KERNELS if not (REPO_ROOT / path).exists()] == []


def test_cadence_follows_the_weekday(checkout: Checkout) -> None:
    assert checkout.plan(SUNDAY) == BOTH
    assert checkout.plan(SATURDAY) == (["Base"], ["Base"])
    assert checkout.plan(SUNDAY, cadence="nightly") == (["Base"], ["Base"])
    assert checkout.plan(SATURDAY, cadence="weekly") == BOTH


def test_a_scheduled_run_measures_what_changed_since_the_last(checkout: Checkout) -> None:
    checkout.measure()
    _ = checkout.commit(KERNEL, REGISTRY, "docs/index.md")
    assert checkout.plan() == ([], [])
    assert checkout.plan(force=True) == BOTH
    checkout.kernels["Wide"] = "faster"
    assert checkout.plan() == (["Wide"], ["Wide"])
    del checkout.kernels["Wide"]
    assert checkout.plan() == (["Wide"], ["Wide"])
    checkout.measure()
    assert checkout.plan() == (["Wide"], ["Wide"])


@pytest.mark.parametrize("scope", ["nightly", "pr"])
def test_host_code_reaches_what_runs_it(checkout: Checkout, scope: str) -> None:
    checkout.measure()
    base = checkout.first if scope == "pr" else ""
    _ = checkout.commit(PLUGIN)
    assert checkout.plan(base=base) == ([], ["Base", "Wide"])
    _ = checkout.commit(HOST)
    assert checkout.plan(base=base) == BOTH


def test_an_inventory_change_reaches_the_rows_it_edits(checkout: Checkout) -> None:
    checkout.inventory["models"][0]["cadence"] = "weekly"
    checkout.inventory["models"][1]["forward"] = "Renamed"
    second = checkout.commit()
    assert checkout.plan(base=checkout.first) == (["Renamed"], ["Wide"])
    checkout.inventory["tasks"]["text"]["serving"]["nightly"] = [2]
    _ = checkout.commit()
    assert checkout.plan(base=second) == (["Base", "Renamed"], ["Base", "Wide"])


def test_a_pull_request_measures_only_the_kernels_it_changes(checkout: Checkout) -> None:
    checkout.measure()
    _ = checkout.commit(KERNEL)
    assert checkout.plan(base=checkout.first) == ([], [])
    checkout.inventory["models"].append({"id": "New", "task": "text", "forward": "New"})
    checkout.kernels["New"] = "n"
    _ = checkout.commit(KERNEL, REGISTRY)
    assert checkout.plan(base=checkout.first) == (["New"], ["New"])


def test_a_pull_request_that_builds_no_kernel_needs_no_nightly_run(checkout: Checkout) -> None:
    checkout.kernels.clear()
    _ = checkout.commit(PLUGIN)
    assert checkout.plan(base=checkout.first) == ([], ["Base", "Wide"])
    base = checkout.git("rev-parse", "HEAD")
    _ = checkout.commit("docs/index.md")
    assert checkout.plan(base=base) == ([], [])


def test_collect_carries_skipped_checkpoints_over(checkout: Checkout) -> None:
    old = {"commit": "a", "serving_fp": "old"}
    serving = [{"model": name, "scenario": "old"} for name in ("base", "wide", "removed")]
    checkout.write(
        "previous/nightly.json", {"measured": {"Base": old, "Wide": old}, "serving": serving}
    )
    checkout.write(
        "fingerprints.json", {"Base": {"serving_fp": "new"}, "Wide": {"serving_fp": "new"}}
    )
    result = [{"max_concurrency": 512, "num_prompts": 512}]
    checkout.write("sweep/wide/1024-1024/BENCH/summary.json", result)
    action = (REPO_ROOT / ".github/actions/metrics/collect/action.yml").read_text()
    step = re.search(r"name: Summarize nightly.*?run: \|\n(.*?)\n\n    - name", action, re.DOTALL)
    assert step
    github = dict.fromkeys(("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"), "")
    command = ("bash", "-eo", "pipefail", "-c", step[1])
    environment = {**os.environ, **github, "GITHUB_SHA": "b"}
    _ = subprocess.run(command, cwd=checkout.root, env=environment, check=True)

    nightly = cast("dict[str, object]", json.loads((checkout.root / "nightly.json").read_text()))
    measured = cast("dict[str, dict[str, str]]", nightly["measured"])
    assert measured["Base"] == old
    assert (measured["Wide"]["commit"], measured["Wide"]["serving_fp"]) == ("b", "new")
    rows = cast("list[dict[str, str]]", nightly["serving"])
    results = [(row["model"], row["scenario"]) for row in rows]
    assert results == [("wide", "1024-1024"), ("base", "old")]
