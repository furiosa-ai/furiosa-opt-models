"""The serving table is backed by feature-marked tests without importing device suites."""

import ast
from pathlib import Path

import pytest
from integrations.features import features
from pydantic import ValidationError

from conftest import parse_options, pytest_collection_modifyitems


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


@pytest.mark.parametrize("name", list(features("vLLM")))
def test_follows_table(name: str, request: pytest.FixtureRequest) -> None:
    """Collection skips unsupported rows with the table cell's reason."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    item.add_marker(pytest.mark.feature(name))
    pytest_collection_modifyitems([item])
    support = features("vLLM")[name]
    skip = item.get_closest_marker("skip")
    assert (skip is None) == support.supported
    if skip is not None:
        assert skip.kwargs["reason"] == support.reason


def test_keeps_unmarked(request: pytest.FixtureRequest) -> None:
    """Collection leaves contracts without feature marks runnable."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    pytest_collection_modifyitems([item])
    assert item.get_closest_marker("skip") is None


def feature_marks(directory: Path) -> set[str]:
    """Return literal feature marks attached to test functions and modules."""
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
    return marks


def test_covers_every_feature() -> None:
    """Every documented vLLM feature has a marked test."""
    framework = "vLLM"
    cells = features(framework)
    assert cells, "Feature support table has no cells"
    marks = feature_marks(Path(__file__).resolve().parent)
    missing = [f"{framework}: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    assert not missing + unknown, "\n".join(missing + unknown)


def test_sglang_feature_marks_match_documented_rows() -> None:
    """Every SGLang feature mark resolves during collection against the support table."""
    framework = "SGLang"
    cells = features(framework)
    marks = feature_marks(Path(__file__).resolve().parents[2] / "furiosa-opt-sglang" / "tests")
    unknown = [f"Unknown {framework} feature mark: {name}" for name in sorted(marks - cells.keys())]
    assert not unknown, "\n".join(unknown)
