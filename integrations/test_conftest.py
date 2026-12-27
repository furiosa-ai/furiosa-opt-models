from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import NamedTuple, cast

import pytest
from integrations import checkpoints, conftest
from integrations.conftest import INVENTORY, REPO_ROOT, Device, GroupOrder, Session

pytestmark = pytest.mark.cpu


def test_checkpoint_option_preserves_local_paths(tmp_path: Path) -> None:
    """Explicit local inputs preserve the caller's cache-overlay namespace."""
    alias = tmp_path / "checkpoint-link"
    alias.symlink_to(tmp_path, target_is_directory=True)
    for selected in (tmp_path, alias):
        config = pytest.Config.fromdictargs(
            {}, [str(tmp_path), "-p", "integrations.checkpoints", "--checkpoint", str(selected)]
        )
        assert config.getoption("--checkpoint") == selected
        assert checkpoints.checkpoint_path(config) == selected.absolute()
    missing = pytest.Config.fromdictargs({}, [str(tmp_path), "-p", "integrations.checkpoints"])
    with pytest.raises(pytest.fail.Exception, match="--checkpoint PATH"):
        checkpoints.checkpoint_path(missing)


def test_h3_checkpoint_selects_release_profile(tmp_path: Path) -> None:
    from integrations.h3 import checkpoint

    root = tmp_path / "MiniMax-H3"
    profile = root / "FL2VA"
    profile.mkdir(parents=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}))
    (profile / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "fl2va"}}))
    assert checkpoint(root) == profile
    assert checkpoint(profile) == profile


class SampleTuple(NamedTuple):
    name: str
    size: int


def collect_groups(tmp_path: Path, source: str) -> dict[str, str | None]:
    target = tmp_path / "test_sample.py"
    _ = target.write_text(dedent(source))
    groups: dict[str, str | None] = {}

    class Recorder:
        def pytest_configure(self, config: pytest.Config) -> None:
            conftest.pytest_configure(config)

        def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
            conftest.pytest_collection_modifyitems(items)
            for item in items:
                groups[item.nodeid.split("::", 1)[1]] = GroupOrder.effective(item)

    exit_code = pytest.main(
        [
            str(target),
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
        ],
        plugins=[Recorder()],
    )
    assert exit_code == 0
    return groups


def test_groups_items_by_module_fixture_parameters(tmp_path: Path) -> None:
    """Module-scoped fixture parameters group matching setups and leave standalone tests apart."""
    groups = collect_groups(
        tmp_path,
        """
        import pytest

        PARSING = {"id": "m", "flags": ["--tool-call-parser"]}
        WATERMARKED = {"id": "m", "flags": ["--enable-watermark"]}

        @pytest.fixture(scope="session")
        def chips():
            return "chips"

        @pytest.fixture(scope="module")
        def server(request):
            return getattr(request, "param", {"id": "default"})

        @pytest.fixture(scope="module", params=["files", "host"])
        def mode(request):
            return request.param

        @pytest.fixture(scope="module")
        def model(row):
            return row

        def pytest_generate_tests(metafunc):
            if "row" in metafunc.fixturenames:
                metafunc.parametrize(
                    "row", [{"id": "a"}, {"id": "b"}], ids=["a", "b"], scope="module"
                )

        def test_standalone(chips):
            pass

        def test_default_first(server):
            pass

        def test_default_second(server):
            pass

        def test_direct_first(mode):
            pass

        def test_direct_second(mode):
            pass

        @pytest.mark.parametrize("server", [PARSING], indirect=True, ids=lambda r: r["id"])
        def test_indirect_same_first(server):
            pass

        @pytest.mark.parametrize("server", [PARSING], indirect=True, ids=lambda r: r["id"])
        def test_indirect_same_second(server):
            pass

        @pytest.mark.parametrize("server", [WATERMARKED], indirect=True, ids=lambda r: r["id"])
        def test_indirect_distinct(server):
            pass

        @pytest.mark.parametrize(
            ("server", "case"),
            [(PARSING, "x"), (PARSING, "y"), (WATERMARKED, "z")],
            indirect=["server"],
            ids=["p-x", "p-y", "w-z"],
        )
        def test_mixed_indirect(server, case):
            pass

        @pytest.mark.parametrize("case", [1, 2])
        def test_generated_first(model, case):
            pass

        def test_generated_second(model):
            pass
        """,
    )

    assert groups["test_standalone"] is None
    assert groups["test_default_first"] is not None
    assert groups["test_default_first"] == groups["test_default_second"]
    assert groups["test_direct_first[files]"] == groups["test_direct_second[files]"]
    assert groups["test_direct_first[files]"] != groups["test_direct_first[host]"]
    assert groups["test_indirect_same_first[m]"] == groups["test_indirect_same_second[m]"]
    assert groups["test_indirect_same_first[m]"] != groups["test_default_first"]
    assert groups["test_indirect_same_first[m]"] != groups["test_indirect_distinct[m]"]
    assert groups["test_mixed_indirect[p-x]"] == groups["test_mixed_indirect[p-y]"]
    assert groups["test_mixed_indirect[p-x]"] == groups["test_indirect_same_first[m]"]
    assert groups["test_mixed_indirect[w-z]"] == groups["test_indirect_distinct[m]"]
    assert groups["test_generated_first[a-1]"] == groups["test_generated_first[a-2]"]
    assert groups["test_generated_first[a-1]"] == groups["test_generated_second[a]"]
    assert groups["test_generated_first[a-1]"] != groups["test_generated_first[b-1]"]
    for name in groups.values():
        if name is not None:
            assert "@" not in name and "]" not in name


def test_canonical_encoding_is_typed_and_refuses_unknown_objects() -> None:
    """Canonical parameter encoding distinguishes types and rejects custom objects."""

    def encode(value: object) -> str:
        return json.dumps(GroupOrder.canonical(value), sort_keys=True, allow_nan=False)

    assert encode(True) != encode(1)
    assert encode((1, 2)) != encode([1, 2])
    assert encode({"b": 2, "a": 1}) == encode({"a": 1, "b": 2})
    assert encode(Path("a/b")) == encode(Path("a") / "b")
    assert encode(SampleTuple("x", 3)) == encode(SampleTuple("x", 3))
    assert encode(None) != encode("None")

    class Opaque:
        pass

    with pytest.raises(TypeError, match="Opaque"):
        _ = encode(Opaque())


def test_xdist_two_workers_group_matching_parameters_with_shared_display_id(tmp_path: Path) -> None:
    """Two real xdist workers isolate distinct setups sharing a display ID and share matches."""
    if not pytest.Config.fromdictargs({}, []).pluginmanager.hasplugin("xdist"):
        pytest.skip("pytest-xdist is not installed in this environment")
    log_file = tmp_path / "events.log"
    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            from integrations.conftest import (
                pytest_addoption,
                pytest_collection_modifyitems,
                pytest_configure,
            )
            """
        )
    )
    _ = (tmp_path / "test_xdist_groups.py").write_text(
        dedent(
            f"""
            import os
            from pathlib import Path
            import pytest

            LOG = Path({str(log_file)!r})
            FIRST = {{"id": "Qwen/Qwen3-1.7B", "flags": ["--mode", "a"]}}
            SECOND = {{"id": "Qwen/Qwen3-1.7B", "flags": ["--mode", "b"]}}

            @pytest.fixture(scope="module")
            def server(request):
                worker = os.environ["PYTEST_XDIST_WORKER"]
                mode = request.param["flags"][1]
                with LOG.open("a") as out:
                    out.write(f"setup:{{worker}}:{{mode}}\\n")
                return mode

            @pytest.mark.parametrize("server", [FIRST], indirect=True, ids=lambda r: r["id"])
            def test_first_one(server):
                assert server == "a"

            @pytest.mark.parametrize("server", [FIRST], indirect=True, ids=lambda r: r["id"])
            def test_first_two(server):
                assert server == "a"

            @pytest.mark.parametrize("server", [SECOND], indirect=True, ids=lambda r: r["id"])
            def test_second_one(server):
                assert server == "b"

            @pytest.mark.parametrize("server", [SECOND], indirect=True, ids=lambda r: r["id"])
            def test_second_two(server):
                assert server == "b"
            """
        )
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tmp_path / "test_xdist_groups.py"),
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-n",
            "2",
            "--max-worker-restart=0",
            "--dist",
            "loadgroup",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    setups = log_file.read_text().splitlines()
    assert sorted(line.split(":")[-1] for line in setups) == ["a", "b"]


def test_orders_keyword_and_stacked_xdist_group_marks_contiguously(tmp_path: Path) -> None:
    """Keyword, bare, and stacked `xdist_group` marks collect cleanly into contiguous groups."""
    target = tmp_path / "test_keyword_groups.py"
    _ = target.write_text(
        dedent(
            """
            import pytest

            @pytest.mark.xdist_group(name="shared")
            def test_kw_first():
                pass

            @pytest.mark.xdist_group("alpha")
            @pytest.mark.xdist_group(name="beta")
            def test_multi_ab():
                pass

            def test_ungrouped():
                pass

            @pytest.mark.xdist_group()
            def test_bare_first():
                pass

            @pytest.mark.xdist_group(name="shared")
            def test_kw_second():
                pass

            @pytest.mark.xdist_group(name="beta")
            @pytest.mark.xdist_group("alpha")
            def test_multi_ba():
                pass

            @pytest.mark.xdist_group
            def test_bare_second():
                pass
            """
        )
    )
    order: list[str] = []

    class Collector:
        def pytest_configure(self, config: pytest.Config) -> None:
            conftest.pytest_configure(config)

        @pytest.hookimpl(tryfirst=True)
        def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
            conftest.pytest_collection_modifyitems(items)

        def pytest_collection_finish(self, session: pytest.Session) -> None:
            order[:] = [item.name for item in session.items]

    exit_code = pytest.main(
        [
            str(target),
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
        ],
        plugins=[Collector()],
    )
    assert exit_code == 0
    assert order == [
        "test_kw_first",
        "test_kw_second",
        "test_multi_ab",
        "test_multi_ba",
        "test_ungrouped",
        "test_bare_first",
        "test_bare_second",
    ]


def test_all_models_option_and_signature_selection(tmp_path: Path) -> None:
    """Default collection selects one row per signature; `--all-models` selects every row."""
    text_rows = INVENTORY.task("text")
    embed_rows = INVENTORY.task("embedding")
    assert len(Session().select(text_rows)) == 5
    assert len(Session().select(embed_rows)) == 1
    assert len(Session(all_models=True).select(text_rows)) == len(text_rows)
    assert INVENTORY.row("Qwen/Qwen3-0.6B")["revision"] == INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    assert "Qwen/Qwen3-0.6B" in INVENTORY.nonquantized()
    assert INVENTORY.quantized().isdisjoint(INVENTORY.nonquantized())

    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            from integrations.conftest import (
                pytest_addoption,
                pytest_collection_modifyitems,
                pytest_configure,
            )
            """
        )
    )
    _ = (tmp_path / "test_signatures.py").write_text(
        dedent(
            """
            import pytest
            from integrations.conftest import Session

            ROWS = [
                {"id": "a1", "architecture": "Qwen3ForCausalLM"},
                {"id": "a2", "architecture": "Qwen3ForCausalLM"},
                {"id": "b1", "architecture": "Llama", "quantization": {"weights": ["FP8"]}},
            ]

            def pytest_generate_tests(metafunc):
                selected = Session.of(metafunc.config).select(ROWS)
                metafunc.parametrize("model_id", [row["id"] for row in selected])

            def test_selected(model_id):
                assert model_id
            """
        )
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(tmp_path / "test_signatures.py"),
                "--collect-only",
                "-q",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:xdist",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    default_run = run()
    assert default_run.returncode == 0, default_run.stdout + default_run.stderr
    assert "test_selected[a1]" in default_run.stdout
    assert "test_selected[b1]" in default_run.stdout
    assert "test_selected[a2]" not in default_run.stdout

    all_run = run("--all-models")
    assert all_run.returncode == 0, all_run.stdout + all_run.stderr
    assert "test_selected[a1]" in all_run.stdout
    assert "test_selected[a2]" in all_run.stdout
    assert "test_selected[b1]" in all_run.stdout


def test_references_option_and_xdg_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--references` overrides the XDG cache default for both config and cache callers."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert Session().references == tmp_path / "xdg" / "furiosa-opt-models" / "references"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert Session().references == Path.home() / ".cache" / "furiosa-opt-models" / "references"

    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            from integrations.conftest import (
                pytest_addoption,
                pytest_collection_modifyitems,
                pytest_configure,
            )
            """
        )
    )
    _ = (tmp_path / "test_references_cli.py").write_text(
        dedent(
            """
            import json
            import os
            from pathlib import Path
            import pytest
            from integrations.conftest import Session
            from integrations.reference import GreedyCache

            def test_report(request: pytest.FixtureRequest) -> None:
                session = Session.of(request.config)
                out = Path(os.environ["RESULT_PATH"])
                _ = out.write_text(
                    json.dumps(
                        {
                            "references": str(session.references),
                            "cache": str(GreedyCache.of(session).root),
                        }
                    )
                )
            """
        )
    )

    def run(env_overrides: dict[str, str | None], *args: str) -> dict[str, str]:
        result_path = tmp_path / "result.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["RESULT_PATH"] = str(result_path)
        for key, value in env_overrides.items():
            if value is None:
                _ = env.pop(key, None)
            else:
                env[key] = value
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(tmp_path / "test_references_cli.py"),
                "-q",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:xdist",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return cast("dict[str, str]", json.loads(result_path.read_text()))

    xdg = tmp_path / "xdg"
    expected_xdg = xdg / "furiosa-opt-models" / "references"
    assert run({"XDG_CACHE_HOME": str(xdg)}) == {
        "references": str(expected_xdg),
        "cache": str(expected_xdg / "greedy-cache"),
    }

    home = tmp_path / "home"
    expected_home = home / ".cache" / "furiosa-opt-models" / "references"
    assert run({"XDG_CACHE_HOME": None, "HOME": str(home)}) == {
        "references": str(expected_home),
        "cache": str(expected_home / "greedy-cache"),
    }

    explicit = tmp_path / "private-refs"
    assert run({"XDG_CACHE_HOME": str(xdg)}, "--references", str(explicit)) == {
        "references": str(explicit),
        "cache": str(explicit / "greedy-cache"),
    }


def test_every_integration_test_file_lives_under_known_root() -> None:
    """Every pytest file under `integrations/` belongs to the MECE root, cpu, or npu directory."""
    root = Path(__file__).resolve().parent
    ignored = {"__pycache__", "build", "dist"}
    found: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(
            part in ignored or part.startswith(".venv") or part.endswith(".egg-info")
            for part in rel.parts
        ):
            continue
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            found.append(rel)

    assert found, "No test files found under integrations/"
    roots = (
        Path("furiosa-opt-vllm/tests/cpu"),
        Path("furiosa-opt-vllm/tests/npu"),
        Path("furiosa-opt-sglang/tests/cpu"),
        Path("furiosa-opt-sglang/tests/npu"),
    )
    stray = [
        rel.as_posix()
        for rel in found
        if not (len(rel.parts) == 1 or any(rel.is_relative_to(known) for known in roots))
    ]
    assert not stray, f"Test files outside MECE CI discovery roots: {stray}"
    assert any(len(rel.parts) == 1 for rel in found)
    for known in roots:
        assert any(rel.is_relative_to(known) for rel in found), f"No tests under {known}"
    for framework in ("furiosa-opt-vllm", "furiosa-opt-sglang"):
        cpu_names = {
            rel.name for rel in found if rel.is_relative_to(Path(f"{framework}/tests/cpu"))
        }
        npu_names = {
            rel.name for rel in found if rel.is_relative_to(Path(f"{framework}/tests/npu"))
        }
        overlap = sorted(cpu_names & npu_names)
        assert not overlap, (
            f"{framework} has duplicate test basenames across cpu/ and npu/: {overlap}"
        )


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
        "from integrations.conftest import Device; "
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


def test_inventory_refuses_unknown_fixture_type_and_missing_snapshot(tmp_path: Path) -> None:
    """`Inventory.load` rejects unsupported fixture types and `snapshot` rejects unknown IDs."""
    bad = tmp_path / "inventory.json"
    _ = bad.write_text(
        json.dumps({"fixtures": [{"id": "org/bad", "revision": "a" * 40, "type": "space"}]})
    )
    with pytest.raises(ValueError, match="unsupported inventory type 'space'"):
        _ = conftest.Inventory.load(bad)
    with pytest.raises(KeyError, match="org/missing"):
        _ = INVENTORY.snapshot("org/missing")


@pytest.mark.parametrize(
    "checkpoint",
    [
        "Qwen/Qwen3-ASR-1.7B-hf",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "bezzam/audio_samples",
    ],
)
def test_test_checkpoints_are_pinned_and_resolved_on_demand(
    monkeypatch: pytest.MonkeyPatch, checkpoint: str
) -> None:
    """Feature-only checkpoints share inventory pins without joining global model downloads."""
    entry = INVENTORY.test_checkpoint(checkpoint)
    assert entry["revision"] == INVENTORY.revisions[checkpoint]
    assert checkpoint not in {row["id"] for row in INVENTORY.models}
    assert checkpoint not in {fixture["id"] for fixture in INVENTORY.fixtures}

    calls: list[dict[str, object]] = []

    def snapshot_download(*args: object, **kwargs: object) -> str:
        calls.append({"args": args, **kwargs})
        return "/cache/pinned-qwen3-asr"

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    assert INVENTORY.snapshot(checkpoint) == "/cache/pinned-qwen3-asr"
    assert calls == [
        {
            "args": (checkpoint,),
            "repo_type": entry.get("type", "model"),
            "revision": entry["revision"],
            "allow_patterns": entry.get("download"),
        }
    ]


@pytest.mark.parametrize(
    "checkpoint",
    [
        "Qwen/Qwen3-ASR-1.7B-hf",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "bezzam/audio_samples",
    ],
)
def test_test_snapshot_reuses_cache_and_scopes_online_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, checkpoint: str
) -> None:
    """A feature test fetches only its inventory pin and does not change the parent environment."""
    entry = INVENTORY.test_checkpoint(checkpoint)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout=f"{snapshot}\n", stderr="")

    monkeypatch.setattr(conftest.subprocess, "run", run)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

    assert INVENTORY.test_snapshot(checkpoint) == str(snapshot)
    command, kwargs = calls[0]
    assert command[2:] == [
        "import json, sys; from huggingface_hub import snapshot_download; "
        "patterns = json.loads(sys.argv[4]); "
        "print(snapshot_download(sys.argv[1], revision=sys.argv[2], repo_type=sys.argv[3], "
        "allow_patterns=patterns or None))",
        checkpoint,
        entry["revision"],
        entry.get("type", "model"),
        json.dumps(entry.get("download", [])),
    ]
    environment = kwargs["env"]
    assert isinstance(environment, dict)
    assert environment["HF_HOME"] == str(tmp_path / "hf")
    assert "HF_HUB_OFFLINE" not in environment
    assert "TRANSFORMERS_OFFLINE" not in environment
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_test_snapshot_does_not_hide_download_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable feature-only pin fails the test instead of being silently skipped."""
    failure = subprocess.CalledProcessError(1, ["hf"], stderr="network unavailable")

    def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise failure

    monkeypatch.setattr(conftest.subprocess, "run", run)

    with pytest.raises(RuntimeError, match="network unavailable"):
        INVENTORY.test_snapshot("Qwen/Qwen3-ASR-1.7B-hf")
