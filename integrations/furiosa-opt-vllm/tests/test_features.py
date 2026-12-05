"""The serving table is backed by feature-marked tests without importing device suites."""

import ast
from pathlib import Path

import pytest
from conftest import parse_options, prefix_caching_enabled, pytest_collection_modifyitems
from integrations.features import WHEN, When, features
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], True),
        (["--no-enable-prefix-caching"], False),
        (["--no-enable-prefix-caching", "--enable-prefix-caching"], True),
    ],
)
def test_prefix_caching_flag_last_wins(flags: list[str], expected: bool) -> None:
    """Row prefix-cache filtering respects polarity and last-flag-wins semantics."""
    assert (
        prefix_caching_enabled({"id": "checkpoint", "scope": "pr", "task": "text", "serve": flags})
        is expected
    )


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
@pytest.mark.parametrize("when", [None, "supported", "unsupported", "always"])
def test_follows_table(name: str, when: When | None, request: pytest.FixtureRequest) -> None:
    """Collection gates each feature mark according to its `when` mode and the support table."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    item.add_marker(
        pytest.mark.feature(name) if when is None else pytest.mark.feature(name, when=when)
    )
    pytest_collection_modifyitems([item])
    support = features("vLLM")[name]
    skip = item.get_closest_marker("skip")
    mode = "supported" if when is None else when
    if mode == "supported":
        assert (skip is None) == support.supported
        if skip is not None:
            assert skip.kwargs["reason"] == support.reason
    elif mode == "unsupported":
        assert (skip is None) == (not support.supported)
        if skip is not None:
            assert skip.kwargs["reason"] == f"{name}: {support.reason}"
    else:
        assert skip is None


def test_refuses_invalid_when(request: pytest.FixtureRequest) -> None:
    """Unknown `when` values fail at collection rather than silently falling through."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    item.add_marker(pytest.mark.feature("Text generation", when="invalid"))
    with pytest.raises(ValueError, match="when"):
        pytest_collection_modifyitems([item])


def test_keeps_unmarked(request: pytest.FixtureRequest) -> None:
    """Collection leaves contracts without feature marks runnable."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    pytest_collection_modifyitems([item])
    assert item.get_closest_marker("skip") is None


def test_covers_every_feature() -> None:
    """Every documented cell has a marked test, and every feature mark names a documented row."""
    directory = Path(__file__).resolve().parent
    cells = features("vLLM")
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
                    valid_keywords = len(node.keywords) <= 1 and all(
                        kw.arg == "when"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value in WHEN
                        for kw in node.keywords
                    )
                    assert len(node.args) == 1 and valid_keywords, f"Invalid feature mark: {path}"
                    argument = node.args[0]
                    assert isinstance(argument, ast.Constant) and isinstance(argument.value, str), (
                        path
                    )
                    marks.add(argument.value)
    missing = [f"vLLM: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    assert not missing + unknown, "\n".join(missing + unknown)
