"""The serving table is backed by feature-marked tests without importing device suites."""

import ast
from pathlib import Path
from typing import Final

import pytest
from integrations.features import WHEN, Support, When, features, mark_unsupported, parse_when

pytestmark = pytest.mark.cpu

FRAMEWORKS: Final = ("vLLM", "SGLang")
ROOTS: Final[dict[str, Path]] = {
    "vLLM": Path(__file__).resolve().parent / "furiosa-opt-vllm/tests",
    "SGLang": Path(__file__).resolve().parent / "furiosa-opt-sglang/tests",
}


def _extract_feature_call(node: ast.Call, path: Path) -> tuple[str, When]:
    assert len(node.args) == 1 and len(node.keywords) <= 1, f"Invalid feature mark: {path}"
    argument = node.args[0]
    assert isinstance(argument, ast.Constant) and isinstance(argument.value, str), path
    when_value: object = "supported"
    if node.keywords:
        keyword = node.keywords[0]
        assert keyword.arg == "when" and isinstance(keyword.value, ast.Constant), (
            f"Invalid feature mark: {path}"
        )
        when_value = keyword.value.value
        assert when_value in WHEN, f"Invalid feature mark: {path}"
    return argument.value, parse_when(when_value)


def _feature_calls(node: ast.AST, path: Path) -> list[tuple[str, When]]:
    return [
        _extract_feature_call(sub, path)
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.mark.feature"
    ]


def _param_mark_sets(decorator: ast.AST, path: Path) -> list[list[tuple[str, When]]]:
    sets: list[list[tuple[str, When]]] = []
    for sub in ast.walk(decorator):
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.param":
            for kw in sub.keywords:
                if kw.arg == "marks":
                    marks = _feature_calls(kw.value, path)
                    if marks:
                        sets.append(marks)
    return sets


def _is_active(cells: dict[str, Support], mark: tuple[str, When]) -> bool:
    name, mode = mark
    support = cells[name]
    if mode == "always":
        return True
    if mode == "supported":
        return support.supported
    return not support.supported


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("when", [None, *sorted(WHEN)])
def test_follows_table(framework: str, when: When | None, request: pytest.FixtureRequest) -> None:
    """Collection gates each feature mark according to its `when` mode and the support table."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    for name, support in features(framework).items():
        item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
        item.add_marker(
            pytest.mark.feature(name) if when is None else pytest.mark.feature(name, when=when)
        )
        mark_unsupported(framework, [item])
        skip = item.get_closest_marker("skip")
        mode: When = "supported" if when is None else when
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


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_refuses_invalid_when(framework: str, request: pytest.FixtureRequest) -> None:
    """Unknown `when` values fail at collection rather than silently falling through."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    item.add_marker(pytest.mark.feature("Text generation", when="invalid"))
    with pytest.raises(ValueError, match="when"):
        mark_unsupported(framework, [item])


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_keeps_unmarked(framework: str, request: pytest.FixtureRequest) -> None:
    """Collection leaves contracts without feature marks runnable."""
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    item = pytest.Function.from_parent(module, name="contract", callobj=lambda: None)
    mark_unsupported(framework, [item])
    assert item.get_closest_marker("skip") is None


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_covers_every_feature(framework: str) -> None:
    """Every documented cell has a marked test, and every supported cell has a runnable witness."""
    directory = ROOTS[framework]
    cells = features(framework)
    assert cells, "Feature support table has no cells"
    marks: set[str] = set()
    positive_witnesses: set[str] = set()

    for path in sorted(directory.rglob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        module_marks: list[tuple[str, When]] = []
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in stmt.targets
            ):
                module_marks.extend(_feature_calls(stmt.value, path))
        marks.update(name for name, _ in module_marks)

        def visit_functions(
            body: list[ast.stmt], inherited: list[tuple[str, When]], current_path: Path
        ) -> None:
            for stmt in body:
                if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
                    class_marks: list[tuple[str, When]] = []
                    for dec in stmt.decorator_list:
                        class_marks.extend(_feature_calls(dec, current_path))
                    marks.update(name for name, _ in class_marks)
                    visit_functions(stmt.body, [*inherited, *class_marks], current_path)
                elif isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and stmt.name.startswith("test_"):
                    base_marks = list(inherited)
                    param_sets: list[list[tuple[str, When]]] = []
                    for dec in stmt.decorator_list:
                        if isinstance(dec, ast.Call) and ast.unparse(dec.func) == (
                            "pytest.mark.feature"
                        ):
                            base_marks.append(_extract_feature_call(dec, current_path))
                        else:
                            found_params = _param_mark_sets(dec, current_path)
                            if found_params:
                                param_sets.extend(found_params)
                            else:
                                base_marks.extend(_feature_calls(dec, current_path))
                    effective_sets = (
                        [[*base_marks, *pset] for pset in param_sets]
                        if param_sets
                        else [base_marks]
                    )
                    for mark_set in effective_sets:
                        marks.update(name for name, _ in mark_set)
                        if mark_set and all(name in cells for name, _ in mark_set):
                            if all(_is_active(cells, mark) for mark in mark_set):
                                positive_witnesses.update(
                                    name
                                    for name, mode in mark_set
                                    if mode in ("supported", "always")
                                )

        visit_functions(tree.body, module_marks, path)

    missing = [f"{framework}: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    unwitnessed = [
        f"{framework}: Supported feature has no runnable positive witness: {name}"
        for name, support in sorted(cells.items())
        if support.supported and name not in positive_witnesses
    ]
    assert not missing + unknown + unwitnessed, "\n".join(missing + unknown + unwitnessed)
