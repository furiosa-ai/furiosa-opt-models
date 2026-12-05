"""The serving table is backed by feature-marked tests without importing device suites."""

import ast
from pathlib import Path

import pytest
from integrations.features import WHEN, When, features, mark_unsupported

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("name", list(features("SGLang")))
@pytest.mark.parametrize("when", [None, "supported", "unsupported", "always"])
def test_follows_table(name: str, when: When | None, request: pytest.FixtureRequest) -> None:
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    item.add_marker(
        pytest.mark.feature(name) if when is None else pytest.mark.feature(name, when=when)
    )
    mark_unsupported("SGLang", [item])
    support = features("SGLang")[name]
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
        mark_unsupported("SGLang", [item])


def test_covers_every_feature() -> None:
    """Every documented cell has a marked test, and every feature mark names a documented row."""
    directory = Path(__file__).resolve().parents[1] / "tests"
    cells = features("SGLang")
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
    missing = [f"SGLang: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    assert not missing + unknown, "\n".join(missing + unknown)
