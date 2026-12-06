import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple, cast

import pytest
from integrations import conftest, reference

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


def test_xdist_two_workers_group_matching_parameters_with_shared_display_id(tmp_path: Path) -> None:
    """Two real xdist workers isolate distinct setups sharing a display ID and share matches."""
    if not pytest.Config.fromdictargs({}, []).pluginmanager.hasplugin("xdist"):
        pytest.skip("pytest-xdist is not installed in this environment")
    repo_root = Path(__file__).resolve().parents[1]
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
    repo_root = Path(__file__).resolve().parents[1]
    inventory = cast(
        "dict[str, object]", json.loads((repo_root / "docs/models/inventory.json").read_text())
    )
    models = cast("list[dict[str, object]]", inventory["models"])
    text_rows = [row for row in models if row["task"] == "text"]
    embed_rows = [row for row in models if row["task"] == "embedding"]
    assert len(conftest.select_signatures(text_rows, include_all=False)) == 6
    assert len(conftest.select_signatures(embed_rows, include_all=False)) == 1
    assert len(conftest.select_signatures(text_rows, include_all=True)) == len(text_rows)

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
            from integrations.conftest import select_signatures

            ROWS = [
                {"id": "a1", "architecture": "Qwen3ForCausalLM"},
                {"id": "a2", "architecture": "Qwen3ForCausalLM"},
                {"id": "b1", "architecture": "Llama", "quantization": {"weights": ["FP8"]}},
            ]
            SELECTED = [row["id"] for row in select_signatures(ROWS)]

            @pytest.mark.parametrize("model_id", SELECTED)
            def test_selected(model_id):
                assert model_id in SELECTED
            """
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
    monkeypatch.setattr(reference, "_references_dir", None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert conftest.references_dir() == tmp_path / "xdg" / "furiosa-opt-models" / "references"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert conftest.references_dir() == Path.home() / ".cache" / "furiosa-opt-models" / "references"

    repo_root = Path(__file__).resolve().parents[1]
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
            from integrations.conftest import references_dir
            from integrations.reference import reference_cache_dir

            def test_report(request: pytest.FixtureRequest) -> None:
                out = Path(os.environ["RESULT_PATH"])
                _ = out.write_text(
                    json.dumps(
                        {
                            "from_config": str(references_dir(request.config)),
                            "from_default": str(references_dir()),
                            "cache_dir": str(reference_cache_dir()),
                        }
                    )
                )
            """
        )
    )

    def run(env_overrides: dict[str, str | None], *args: str) -> dict[str, str]:
        result_path = tmp_path / "result.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)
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
        "from_config": str(expected_xdg),
        "from_default": str(expected_xdg),
        "cache_dir": str(expected_xdg / "greedy-cache"),
    }

    home = tmp_path / "home"
    expected_home = home / ".cache" / "furiosa-opt-models" / "references"
    assert run({"XDG_CACHE_HOME": None, "HOME": str(home)}) == {
        "from_config": str(expected_home),
        "from_default": str(expected_home),
        "cache_dir": str(expected_home / "greedy-cache"),
    }

    explicit = tmp_path / "private-refs"
    assert run({"XDG_CACHE_HOME": str(xdg)}, "--references", str(explicit)) == {
        "from_config": str(explicit),
        "from_default": str(explicit),
        "cache_dir": str(explicit / "greedy-cache"),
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
