import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from integrations import conftest

pytestmark = pytest.mark.cpu


class _SampleTuple(NamedTuple):
    name: str
    size: int


def _collect_groups(tmp_path: Path, source: str) -> dict[str, str | None]:
    target = tmp_path / "test_sample.py"
    _ = target.write_text(dedent(source))
    groups: dict[str, str | None] = {}

    class Recorder:
        def pytest_configure(self, config: pytest.Config) -> None:
            conftest.pytest_configure(config)

        def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
            conftest.pytest_collection_modifyitems(items)
            for item in items:
                groups[item.nodeid.split("::", 1)[1]] = conftest._effective_group(item)  # pyright: ignore[reportPrivateUsage]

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
    groups = _collect_groups(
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


def test_encode_is_canonical_and_refuses_unknown_objects() -> None:
    """Canonical parameter encoding distinguishes types and rejects custom objects."""
    encode = conftest._encode  # pyright: ignore[reportPrivateUsage]
    assert encode(True) != encode(1)
    assert encode((1, 2)) != encode([1, 2])
    assert encode({"b": 2, "a": 1}) == encode({"a": 1, "b": 2})
    assert encode(Path("a/b")) == encode(Path("a") / "b")
    assert encode(_SampleTuple("x", 3)) == encode(_SampleTuple("x", 3))
    assert encode(None) != encode("None")

    class Opaque:
        pass

    with pytest.raises(TypeError, match="Opaque"):
        _ = encode(Opaque())


def test_rejects_conflicting_chip_class_marks(request: pytest.FixtureRequest) -> None:
    """An item carrying two chip-class marks fails collection with `UsageError`."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="conflict", callobj=lambda: None)
    item.add_marker(pytest.mark.chips2)
    item.add_marker(pytest.mark.chips4)
    with pytest.raises(pytest.UsageError, match="conflicting chip-class marks"):
        conftest.pytest_collection_modifyitems([item])


def test_xdist_two_workers_group_matching_parameters_with_shared_display_id(tmp_path: Path) -> None:
    """Two real xdist workers isolate distinct setups sharing a display ID and share matches."""
    if not pytest.Config.fromdictargs({}, []).pluginmanager.hasplugin("xdist"):
        pytest.skip("pytest-xdist is not installed in this environment")
    repo_root = Path(__file__).resolve().parents[1]
    log_file = tmp_path / "events.log"
    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            from pathlib import Path
            from integrations import visible
            from integrations.conftest import (
                pytest_addoption,
                pytest_collection_modifyitems,
                pytest_configure,
            )

            visible.installed = lambda devices=Path("/dev/rngd"): []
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
    env["PYTHONPATH"] = str(repo_root)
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
    # Each distinct parameter dict starts its module fixture exactly once across the two workers.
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


def test_cli_options_configure_scope_models_and_chips(tmp_path: Path) -> None:
    """`--chips`, `--scope`, and `--models` configure selection before test modules import."""
    repo_root = Path(__file__).resolve().parents[1]
    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            from pathlib import Path
            from integrations import visible
            from integrations.conftest import (
                pytest_addoption,
                pytest_collection_modifyitems,
                pytest_configure,
            )

            visible.installed = lambda devices=Path("/dev/rngd"): []
            """
        )
    )
    _ = (tmp_path / "test_options.py").write_text(
        dedent(
            """
            import json
            from pathlib import Path
            import pytest
            from integrations.selection import active, filter_rows

            rows_path = Path(__file__).resolve().with_name("rows.json")
            INVENTORY = json.loads(rows_path.read_text())
            SELECTED = [row["id"] for row in filter_rows(INVENTORY)]

            @pytest.mark.parametrize("model_id", SELECTED)
            def test_selected(model_id):
                assert model_id in SELECTED

            def test_active():
                assert active().scope in ("pr", "nightly")
            """
        )
    )
    _ = (tmp_path / "rows.json").write_text(
        json.dumps(
            [
                {"id": "Qwen/Qwen3-0.6B"},
                {"id": "Qwen/Qwen3-8B"},
                {"id": "nvidia/Llama-3.1-8B-Instruct-NVFP4"},
            ]
        )
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(tmp_path / "test_options.py"),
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

    all_run = run("--scope=pr", "--chips=2")
    assert all_run.returncode == 0, all_run.stdout + all_run.stderr
    assert "test_selected[Qwen/Qwen3-0.6B]" in all_run.stdout
    assert "test_selected[Qwen/Qwen3-8B]" in all_run.stdout
    assert "test_selected[nvidia/Llama-3.1-8B-Instruct-NVFP4]" in all_run.stdout

    models_run = run("--scope=pr", "--models=nvidia/Llama-3.1-8B-Instruct-NVFP4")
    assert models_run.returncode == 0, models_run.stdout + models_run.stderr
    assert "test_selected[nvidia/Llama-3.1-8B-Instruct-NVFP4]" in models_run.stdout
    assert "Qwen/Qwen3-0.6B" not in models_run.stdout

    bad_chips = run("--chips=0")
    assert bad_chips.returncode != 0
    assert "--chips must be a positive integer" in bad_chips.stderr + bad_chips.stdout

    bad_model = run("--models=unknown/Does-Not-Exist")
    assert bad_model.returncode != 0
    assert "unknown inventory models" in bad_model.stderr + bad_model.stdout


def test_every_integration_test_file_lives_under_known_root() -> None:
    """Every pytest file under `integrations/` belongs to a known CPU or device test root."""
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
        Path("furiosa-opt-vllm/cpu"),
        Path("furiosa-opt-sglang/cpu"),
        Path("furiosa-opt-vllm/tests"),
        Path("furiosa-opt-sglang/tests"),
    )
    stray = [
        rel.as_posix()
        for rel in found
        if not (len(rel.parts) == 1 or any(rel.is_relative_to(known) for known in roots))
    ]
    assert not stray, f"Test files outside known CI discovery roots: {stray}"
    assert any(len(rel.parts) == 1 for rel in found)
    assert any(rel.is_relative_to(Path("furiosa-opt-vllm/cpu")) for rel in found)
    assert any(rel.is_relative_to(Path("furiosa-opt-sglang/cpu")) for rel in found)
