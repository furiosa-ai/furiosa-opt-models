"""The serving table is backed by feature-marked tests without importing device suites."""

import ast
from pathlib import Path

import pytest
from conftest import parse_options, pytest_collection_modifyitems
from pydantic import ValidationError

from furiosa_opt_vllm.admission import Capability


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--language-model-only"], {"language_model_only": True}),
        (["--no-language-model-only"], {"language_model_only": False}),
        (["--no-enable-prefix-caching"], {"enable_prefix_caching": False}),
        (
            ["--no-enable-prefix-caching", "--enable-prefix-caching"],
            {"enable_prefix_caching": True},
        ),
    ],
)
def test_parses_booleans(flags: list[str], expected: dict[str, bool]) -> None:
    """Documented boolean flags preserve their polarity and last occurrence."""
    parsed = parse_options({"id": "checkpoint", "task": "text"}, flags)
    assert parsed == {"model": "checkpoint", **expected}


def test_refuses_unknown() -> None:
    """Unknown documented flags fail at the options boundary."""
    with pytest.raises(ValidationError):
        _ = parse_options({"id": "checkpoint", "task": "text"}, ["--no-unknown"])


@pytest.mark.parametrize("capability", list(Capability))
def test_skips_requirement(capability: Capability, request: pytest.FixtureRequest) -> None:
    """Capability requirements skip unavailable behavior before fixtures run."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    item.add_marker(pytest.mark.requires(capability.name))
    pytest_collection_modifyitems([item])
    assert (item.get_closest_marker("skip") is None) == capability.supported


def test_keeps_supported(request: pytest.FixtureRequest) -> None:
    """A contract with no unavailable requirement is never skipped by capability admission."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    pytest_collection_modifyitems([item])
    assert item.get_closest_marker("skip") is None


def test_covers_every_feature() -> None:
    """Every documented cell has a marked test, and every feature mark names a documented row."""
    directory = Path(__file__).resolve().parent
    section = (
        (directory.parents[2] / "docs/serving/index.md")
        .read_text()
        .split("## Feature support\n", 1)[1]
        .split("\n## ", 1)[0]
    )
    table = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("|")]
    column = [cell.strip() for cell in table[0]].index("vLLM")
    cells = {row[0].strip(): row[column].strip() for row in table[2:]}
    assert cells, "Feature support table has no cells"
    marks: set[str] = set()
    for path in sorted(directory.rglob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        roots = [
            decorator
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name.startswith(("test_", "Test"))
            for decorator in node.decorator_list
        ] + [
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in node.targets
            )
        ]
        for root in roots:
            for node in ast.walk(root):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.mark.feature":
                    assert len(node.args) == 1 and not node.keywords, (
                        f"Invalid feature mark: {path}"
                    )
                    argument = node.args[0]
                    assert isinstance(argument, ast.Constant) and isinstance(argument.value, str), (
                        path
                    )
                    marks.add(argument.value)
    missing = [f"vLLM: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    assert not missing + unknown, "\n".join(missing + unknown)
