"""Each test states its axes once, and both plugins keep one layout and one vocabulary."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from textwrap import dedent

import pytest

from tests.integrations import conftest
from tests.integrations.inventory import INVENTORY, REPO_ROOT


def collect(*args: str) -> subprocess.CompletedProcess[str]:
    """Pytest's collection of `args` in a process of its own."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *args,
        ],
        env=os.environ | {"PYTHONPATH": str(REPO_ROOT)},
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("path", "marks"),
    [
        (
            "integrations/furiosa-opt-vllm/tests/npu/diffusion/test_media.py",
            [pytest.mark.npu, pytest.mark.vllm, pytest.mark.kind(name="diffusion")],
        ),
        (
            "integrations/furiosa-opt-sglang/tests/cpu/platform/test_platform.py",
            [pytest.mark.cpu, pytest.mark.sglang],
        ),
        ("tests/integrations/test_reference.py", [pytest.mark.cpu]),
    ],
    ids=["model-kind", "platform", "harness"],
)
def test_path_gives_tier_framework_and_kind(path: str, marks: list[pytest.MarkDecorator]) -> None:
    """The directory of a test is the one place that states its tier, framework and kind."""
    assert conftest.axes(REPO_ROOT / path) == marks


def test_only_the_path_marks_an_axis() -> None:
    """No test repeats by hand what its path states, or names a checkpoint outside the one mark."""
    derived = re.compile(r"pytest\.mark\.(cpu|npu|vllm|sglang|kind|model|local_checkpoint)\b")
    repeated = [
        f"{path.relative_to(REPO_ROOT)}: {found.group(0)}"
        for root in ("integrations", "tests")
        for path in sorted((REPO_ROOT / root).rglob("*.py"))
        if path != Path(__file__) and path.name != "conftest.py"
        for found in derived.finditer(path.read_text())
    ]
    assert not repeated, repeated


def test_selects_by_axis_and_keyword(tmp_path: Path) -> None:
    """`-m` selects by a derived axis, and by the keyword a mark names its feature or checkpoint
    with."""
    harness = "tests/integrations/test_reference.py"
    assert collect(harness, "-m", "cpu").returncode == 0
    assert collect(harness, "-m", "npu").returncode == pytest.ExitCode.NO_TESTS_COLLECTED

    suite = tmp_path / "test_marked.py"
    _ = suite.write_text(
        dedent(
            """
            import pytest

            @pytest.mark.feature(name="Text generation")
            def test_generates(): pass

            @pytest.mark.checkpoint(id="Qwen/Qwen3-0.6B")
            def test_loads(): pass
            """
        )
    )
    config = ("-c", "pyproject.toml", "--rootdir", ".", "-p", "tests.integrations.conftest")
    for expression, chosen in (
        ('feature(name="Text generation")', "test_generates"),
        ('checkpoint(id="Qwen/Qwen3-0.6B")', "test_loads"),
    ):
        result = collect(str(suite), *config, "-m", expression)
        assert result.returncode == 0, result.stdout + result.stderr
        assert chosen in result.stdout and "1/2 tests collected" in result.stdout


def test_local_source_waits_for_a_checkpoint(tmp_path: Path) -> None:
    """A test of a local checkpoint is skipped until `--checkpoint` names one, then opens it."""
    selected = tmp_path / "snapshot"
    selected.mkdir()
    _ = (tmp_path / "test_local.py").write_text(
        dedent(
            """
            import pytest

            pytestmark = pytest.mark.checkpoint(id="Qwen/Qwen3-0.6B", source="local")

            def test_opens(checkpoint):
                assert checkpoint.name == "snapshot"
            """
        )
    )

    def run(*args: str) -> str:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(tmp_path / "test_local.py"),
                "-q",
                "-rs",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-p",
                "tests.integrations.conftest",
                *args,
            ],
            env=os.environ | {"PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    assert "1 skipped" in run() and "requires --checkpoint PATH" in run()
    assert "1 passed" in run("--checkpoint", str(selected))


def test_checkpoint_mark_refuses_positional_arguments(request: pytest.FixtureRequest) -> None:
    """`-m` selects a mark by its keywords alone."""
    request.node.add_marker(pytest.mark.checkpoint("Qwen/Qwen3-0.6B"))
    with pytest.raises(ValueError, match="keyword arguments"):
        _ = conftest.Checkpoint.of(request.node)


def test_every_environment_selects_marks_by_keyword() -> None:
    """Keyword selection of marks needs pytest 8.3; 9.2 breaks `pytest-xdist` `loadgroup`."""
    projects = [
        "pyproject.toml",
        *(f"integrations/furiosa-opt-{name}/pyproject.toml" for name in BINDINGS),
    ]
    for project in projects:
        assert '"pytest>=8.3,<9.2"' in (REPO_ROOT / project).read_text(), project


@pytest.mark.parametrize("framework", ["vllm", "sglang"])
def test_every_plugin_test_mirrors_the_plugin_source(framework: str) -> None:
    """Every test file sits under `cpu/` or `npu/` in the directory of the source it tests, with a
    basename of its own, as pytest imports test files by basename."""
    plugin = REPO_ROOT / f"integrations/furiosa-opt-{framework}"
    source = plugin / f"furiosa_opt_{framework}"
    components = {path.stem for path in source.iterdir() if not path.name.startswith("_")}
    found = [
        path.relative_to(plugin / "tests")
        for path in sorted(plugin.rglob("test_*.py"))
        if not any(part.startswith(".venv") or part == "build" for part in path.parts)
    ]
    stray = [
        path.as_posix()
        for path in found
        if len(path.parts) != 3
        or path.parts[0] not in ("cpu", "npu")
        or path.parts[1] not in components
    ]
    assert not stray, f"Test files outside a tested source directory: {stray}"
    assert {path.parts[0] for path in found} == {"cpu", "npu"}
    names = [path.name for path in found]
    repeated = sorted({name for name in names if names.count(name) > 1})
    assert not repeated, f"{framework} repeats test basenames: {repeated}"


# A model family by name. Bare "mamba" is absent: frameworks name a layer kind so.
FAMILY = re.compile(
    r"llama|qwen|mistral|gemma|deepseek|minimax|bamba|fl2va|ref2va"
    r"|mamba2?forcausallm|(?<![0-9a-z])h3(?![0-9a-z])",
    re.IGNORECASE,
)

BINDINGS = {
    "vllm": {"bindings.py"},
    # SGLang Diffusion is an optional extra, so its classes bind apart from the names alone.
    "sglang": {"bindings.py", "diffusion/bindings.py"},
}


@pytest.mark.parametrize("framework", BINDINGS)
def test_only_the_bindings_name_a_model(framework: str) -> None:
    """The plugin selects by what a model does; the names its framework registers one under stay in
    the binding modules."""
    source = plugin_source(framework)
    named = [
        f"{path}:{number}: {line.strip()}"
        for file in sorted(source.rglob("*.py"))
        if (path := file.relative_to(source).as_posix()) not in BINDINGS[framework]
        for number, line in enumerate(file.read_text().splitlines(), start=1)
        if FAMILY.search(line)
    ]
    assert not named, "Name what the model does, or bind its name:\n" + "\n".join(named)
    unused = [
        path for path in BINDINGS[framework] if not FAMILY.search((source / path).read_text())
    ]
    assert not unused, f"binding modules that bind no name: {unused}"


def test_the_guard_knows_every_served_family() -> None:
    """A checkpoint of a new family extends `FAMILY`, or the guard would miss its name."""
    models = [row["id"] for row in INVENTORY.models]
    models += [entry["id"] for entry in INVENTORY.fixtures if entry.get("type") != "dataset"]
    unknown = [name for name in models if not FAMILY.search(name) and "Mamba" not in name]
    assert not unknown, f"FAMILY matches none of {unknown}"


def plugin_source(framework: str) -> Path:
    return REPO_ROOT / f"integrations/furiosa-opt-{framework}/furiosa_opt_{framework}"


@pytest.mark.parametrize("framework", BINDINGS)
def test_plugins_share_their_terms(framework: str) -> None:
    """Both plugins call one thing by one name: a class takes no vendor prefix, `decoder` is the
    model kind alone, a transfer helper uploads or downloads, and a contract serves every kind."""
    source = plugin_source(framework)
    names = {
        (path.relative_to(source).as_posix(), node.name)
        for path in source.rglob("*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    prefixed = [name for _, name in names if name.startswith("Furiosa")]
    overloaded = [
        name for path, name in names if path.startswith("diffusion/") and name.endswith("Decoder")
    ]
    transfers = [(path, name) for path, name in names if name in ("to_device", "to_host")]
    assert not (prefixed or overloaded or transfers), (prefixed, overloaded, transfers)
    assert [path for path, name in names if name == "Contract"] == ["config.py"]
    assert {("platform.py", "Platform"), ("worker.py", "Worker")} <= names

    project = tomllib.loads((source.parent / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    assert "diffusion" in extras and "omni" not in extras
    assert any("diffusion" in requirement for requirement in extras["test"])


def test_plugins_ship_one_draft_module() -> None:
    """The wheels share no third package, so each carries the draft scheduling; the copies are the
    same but for the package they import."""
    vllm, sglang = (
        (plugin_source(framework) / "decoder/speculative/draft.py").read_text()
        for framework in ("vllm", "sglang")
    )
    assert vllm == sglang.replace("furiosa_opt_sglang", "furiosa_opt_vllm")


def test_no_test_file_imports_another() -> None:
    """Helpers that several test files use live in a support module, so that collecting one file
    never runs another."""
    imports = re.compile(r"^\s*(?:from|import) test_\w+", re.MULTILINE)
    borrowed = [
        f"{path.relative_to(REPO_ROOT)}: {found.group(0).strip()}"
        for framework in BINDINGS
        for path in sorted((plugin_source(framework).parent / "tests").rglob("*.py"))
        for found in imports.finditer(path.read_text())
    ]
    assert not borrowed, borrowed


def test_no_helper_is_written_twice() -> None:
    """A module-level helper has one definition among a plugin's test files."""
    for framework in BINDINGS:
        bodies: dict[str, list[str]] = {}
        for path in sorted((plugin_source(framework).parent / "tests").rglob("*.py")):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, ast.FunctionDef) and not node.decorator_list:
                    bodies.setdefault(ast.dump(node), []).append(f"{path.name}::{node.name}")
        repeated = [places for places in bodies.values() if len(places) > 1]
        assert not repeated, repeated


def test_integrations_holds_only_the_plugins() -> None:
    """Shared test code lives in this package, so `integrations/` holds the plugin packages."""
    loose = [path.name for path in (REPO_ROOT / "integrations").glob("*.py")]
    assert not loose, f"Move shared test code to tests/integrations/: {loose}"
