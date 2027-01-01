"""Plans a benchmark run: the checkpoints it measures, and why it skips the others.

A fingerprint covers what a measurement depends on: the compiled kernel, the code that runs it, and
the checkpoint's inventory row with its workloads. A measurement is skipped while its fingerprint
equals that of the last scheduled measurement, or in a pull request that of its base.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Final, NamedTuple, NotRequired, TypeAlias, TypedDict, cast

INVENTORY: Final = "docs/models/inventory.json"
# The host code of a model call. It leaves out the registry's tables, which only select a kernel,
# and the checkpoint loader, which runs before the first measurement.
RUNTIME: Final = """
    Cargo.toml rust-toolchain.toml
    crates/furiosa-opt-models/src/lib.rs crates/furiosa-opt-models/src/error.rs
    crates/furiosa-opt-models/src/tensor crates/furiosa-opt-models/src/models/decoder
    crates/furiosa-opt-models/src/models/mod.rs crates/furiosa-opt-models/src/models/model.rs
    crates/furiosa-opt-models/src/registry/mod.rs crates/furiosa-opt-models/src/registry/erased.rs
""".split()
# What serving runs besides.
SERVING: Final = """
    crates/furiosa-opt-python/src integrations/furiosa-opt-vllm/furiosa_opt_vllm
    integrations/furiosa-opt-vllm/pyproject.toml pyproject.toml uv.lock
""".split()
# Everything the kernels are compiled from.
KERNELS: Final = """
    Cargo.toml Cargo.lock rust-toolchain.toml .cargo
    crates/furiosa-opt-kernels crates/furiosa-opt-models/src
""".split()

Fingerprints: TypeAlias = Mapping[str, Mapping[str, str]]


class Row(TypedDict):
    id: str
    task: str
    cadence: NotRequired[str]
    forward: NotRequired[str]
    measured_as: NotRequired[str]


class Inventory(TypedDict):
    sweep: dict[str, int]
    tasks: dict[str, dict[str, dict[str, list[object]]]]
    models: list[Row]


class Plan(NamedTuple):
    """The checkpoints to serve, the forward tests to run, and why the others do neither."""

    served: list[str]
    tests: list[str]
    skipped: dict[str, str]
    fingerprints: Fingerprints


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=root, text=True).strip()


def read(path: Path) -> object:
    return json.loads(path.read_text()) if path.exists() else {}


def fingerprint(root: Path, commit: str, kernels: Mapping[str, str]) -> Fingerprints:
    """Each checkpoint's fingerprints at `commit`, empty where its kernel is unknown."""
    inventory = cast("Inventory", json.loads(git(root, "show", f"{commit}:{INVENTORY}")))
    runtime = git(root, "ls-tree", commit, "--", *RUNTIME)
    serving = runtime + git(root, "ls-tree", commit, "--", *SERVING)
    found: dict[str, dict[str, str]] = {}
    for row in inventory["models"]:
        sha = kernels.get(row["id"], "")
        spec = ({**row, "cadence": ""}, inventory["tasks"][row["task"]], inventory["sweep"])
        found[row["id"]] = {"kernel_sha": sha} | {
            name: sha and sha256(json.dumps((sha, code, spec), sort_keys=True).encode()).hexdigest()
            for name, code in (("forward_fp", runtime), ("serving_fp", serving))
        }
    return found


def plan(root: Path, inputs: Mapping[str, str | bool], today: date) -> Plan:
    """Selects the checkpoints of a run of the bench workflow on the checkout at `root`."""
    inventory = cast("Inventory", read(root / INVENTORY))
    kernels = cast("dict[str, str]", read(root / "kernels/fingerprints.json"))
    prior = cast("dict[str, Fingerprints]", read(root / "previous/nightly.json")).get(
        "measured", {}
    )
    if inputs["base"]:
        base = git(root, "merge-base", str(inputs["base"]), "HEAD")
        before = {name: run.get("kernel_sha", "") for name, run in prior.items()}
        if not git(root, "diff", "--name-only", base, "HEAD", "--", *KERNELS):
            kernels = before = {row["id"]: "unchanged" for row in inventory["models"]}
        prior = fingerprint(root, base, before)

    weekly = inputs["cadence"] in (("auto", "weekly") if today.isoweekday() == 7 else ("weekly",))
    tasks = {row["id"]: row["task"] for row in inventory["models"]}
    result = Plan([], [], {}, fingerprint(root, "HEAD", kernels))
    for row, (name, now) in zip(inventory["models"], result.fingerprints.items(), strict=True):
        old = prior.get(name, {})
        forward, serving = (
            inputs["force-all"] or not now[key] or now[key] != old.get(key)
            for key in ("forward_fp", "serving_fp")
        )
        # A checkpoint measured as another is served only for a task the other does not run.
        own = tasks.get(row.get("measured_as", "")) != row["task"]
        workloads = inventory["tasks"][row["task"]]["serving"].get(str(inputs["scope"]))
        if inputs["scope"] == "nightly" and not weekly and row.get("cadence") != "nightly":
            result.skipped[name] = "measured weekly"
        elif not (forward or serving):
            result.skipped[name] = "unchanged"
        else:
            if serving and own and workloads and inputs["run-serving"]:
                result.served.append(name)
            if forward and "forward" in row and inputs["run-forward"]:
                result.tests.append(f"test(={row['forward']})")
    return result


if __name__ == "__main__":
    given = cast("dict[str, str | bool]", json.loads(os.environ["INPUTS"]))
    chosen = plan(Path(), given, datetime.now(UTC).date())
    _ = Path("fingerprints.json").write_text(json.dumps(chosen.fingerprints))
    print(*map(": ".join, chosen.skipped.items()), sep="\n", file=sys.stderr)
    print(f"served={json.dumps(chosen.served)}")
    tests = " | ".join(chosen.tests)
    print(f"forward-filter={f'binary(=forward) & ({tests})' if tests else ''}")
