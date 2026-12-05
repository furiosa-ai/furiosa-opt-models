"""The serving table is backed by feature-marked tests without importing device suites."""

import ast
import itertools
import json
from pathlib import Path
from typing import Final, cast

import pytest
from integrations.features import WHEN, Support, When, features, mark_unsupported, parse_when

pytestmark = pytest.mark.cpu

FRAMEWORKS: Final = ("vLLM", "SGLang")
QUANTIZED: Final = "Quantized checkpoints (FP8, NVFP4)"
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
INVENTORY_PATH: Final = REPO_ROOT / "docs/models/inventory.json"
ROOTS: Final[dict[str, Path]] = {
    "vLLM": Path(__file__).resolve().parent / "furiosa-opt-vllm/tests",
    "SGLang": Path(__file__).resolve().parent / "furiosa-opt-sglang/tests",
}
QUANTIZED_PARAM_OWNERS: Final[dict[str, tuple[str, str, str]]] = {
    "vLLM": ("conftest.py", "test_generation.py", "test_greedy_matches"),
    "SGLang": ("test_server.py", "test_server_features.py", "test_tokens_keep_bits"),
}
_SKIP_MARKS: Final = frozenset({"pytest.mark.skip", "pytest.mark.skipif", "pytest.mark.h3"})


def _mark_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        return ast.unparse(node.func)
    if isinstance(node, ast.Attribute):
        return ast.unparse(node)
    return None


def _has_skip(node: ast.AST) -> bool:
    return any(_mark_name(sub) in _SKIP_MARKS for sub in ast.walk(node))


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


def _param_entry(node: ast.AST, path: Path) -> tuple[list[tuple[str, When]], bool]:
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.param":
        for kw in node.keywords:
            if kw.arg == "marks":
                return _feature_calls(kw.value, path), _has_skip(kw.value)
        return [], False
    return [], False


def _parametrize_dimension(
    decorator: ast.AST, path: Path
) -> list[tuple[list[tuple[str, When]], bool]] | None:
    if not (
        isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "pytest.mark.parametrize"
    ):
        return None
    argvalues: ast.AST | None = None
    if len(decorator.args) >= 2:
        argvalues = decorator.args[1]
    else:
        for kw in decorator.keywords:
            if kw.arg == "argvalues":
                argvalues = kw.value
                break
    if argvalues is None:
        return None
    if isinstance(argvalues, (ast.List, ast.Tuple)):
        entries: list[tuple[list[tuple[str, When]], bool]] = []
        for elem in argvalues.elts:
            if isinstance(elem, ast.Starred):
                inner_params = [
                    _param_entry(sub, path)
                    for sub in ast.walk(elem.value)
                    if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.param"
                ]
                entries.extend(inner_params or [([], False)])
            else:
                entries.append(_param_entry(elem, path))
        return entries
    params = [
        _param_entry(sub, path)
        for sub in ast.walk(argvalues)
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.param"
    ]
    return params or [([], False)]


def _is_active(cells: dict[str, Support], mark: tuple[str, When]) -> bool:
    name, mode = mark
    support = cells[name]
    if mode == "always":
        return True
    if mode == "supported":
        return support.supported
    return not support.supported


def _scan_module_witnesses(
    tree: ast.Module, path: Path, cells: dict[str, Support]
) -> tuple[set[str], set[str], list[str], set[str]]:
    marks: set[str] = {name for name, _ in _feature_calls(tree, path)}
    positive_witnesses: set[str] = set()
    function_level_quantized: list[str] = []
    runnable_tests: set[str] = set()

    module_marks: list[tuple[str, When]] = []
    module_skipped = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in stmt.targets
        ):
            module_marks.extend(_feature_calls(stmt.value, path))
            module_skipped = module_skipped or _has_skip(stmt.value)

    def visit_functions(
        body: list[ast.stmt], inherited: list[tuple[str, When]], skipped_scope: bool
    ) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
                class_marks: list[tuple[str, When]] = []
                class_skipped = skipped_scope
                for dec in stmt.decorator_list:
                    class_marks.extend(_feature_calls(dec, path))
                    class_skipped = class_skipped or _has_skip(dec)
                visit_functions(stmt.body, [*inherited, *class_marks], class_skipped)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith(
                "test_"
            ):
                base_marks = list(inherited)
                func_skipped = skipped_scope
                dimensions: list[list[tuple[list[tuple[str, When]], bool]]] = []
                for dec in stmt.decorator_list:
                    if isinstance(dec, ast.Call) and ast.unparse(dec.func) == "pytest.mark.feature":
                        call = _extract_feature_call(dec, path)
                        base_marks.append(call)
                        if call[0] == QUANTIZED:
                            function_level_quantized.append(f"{path.name}::{stmt.name}")
                    elif (dim := _parametrize_dimension(dec, path)) is not None:
                        dimensions.append(dim)
                    else:
                        func_skipped = func_skipped or _has_skip(dec)
                        base_marks.extend(_feature_calls(dec, path))
                if func_skipped:
                    continue
                combinations: list[tuple[tuple[list[tuple[str, When]], bool], ...]] = (
                    list(itertools.product(*dimensions)) if dimensions else [()]
                )
                for combo in combinations:
                    if any(skipped for _, skipped in combo):
                        continue
                    combined_marks = list(base_marks)
                    for param_marks, _ in combo:
                        combined_marks.extend(param_marks)
                    if all(name in cells for name, _ in combined_marks) and all(
                        _is_active(cells, mark) for mark in combined_marks
                    ):
                        runnable_tests.add(stmt.name)
                        positive_witnesses.update(
                            name for name, mode in combined_marks if mode in ("supported", "always")
                        )

    visit_functions(tree.body, module_marks, module_skipped)
    return marks, positive_witnesses, function_level_quantized, runnable_tests


def _has_conditional_quantized_param(path: Path) -> bool:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.param":
            for kw in node.keywords:
                if kw.arg == "marks" and isinstance(kw.value, ast.IfExp):
                    body_marks = _feature_calls(kw.value.body, path)
                    else_marks = _feature_calls(kw.value.orelse, path)
                    if (
                        any(name == QUANTIZED for name, _ in body_marks)
                        and not else_marks
                        and "quantization" in ast.unparse(kw.value.test)
                    ):
                        return True
    return False


def _inventory_quantized_weights(path: Path) -> set[str]:
    data = cast("dict[str, object]", json.loads(path.read_text()))
    models = cast("list[dict[str, object]]", data["models"])
    weights: set[str] = set()
    for row in models:
        if row.get("task") != "text":
            continue
        quant = row.get("quantization")
        if isinstance(quant, dict):
            raw = cast("dict[str, object]", quant).get("weights")
            if isinstance(raw, list):
                weights.update(w for w in cast("list[object]", raw) if isinstance(w, str))
    return weights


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


def test_quantized_feature_gates_only_quantized_rows(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Flipping quantized support to unsupported skips quantized rows without skipping BF16 rows."""
    table = features("vLLM") | {QUANTIZED: Support(False, "Not yet")}

    def _table(_: str) -> dict[str, Support]:
        return table

    monkeypatch.setattr("integrations.features.features", _table)
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    bf16 = pytest.Function.from_parent(module, name="bf16_row", callobj=lambda: None)
    bf16.add_marker(pytest.mark.feature("Text generation"))
    quantized = pytest.Function.from_parent(module, name="quantized_row", callobj=lambda: None)
    quantized.add_marker(pytest.mark.feature("Text generation"))
    quantized.add_marker(pytest.mark.feature(QUANTIZED))
    mark_unsupported("vLLM", [bf16, quantized])
    assert bf16.get_closest_marker("skip") is None
    assert quantized.get_closest_marker("skip") is not None


def test_ast_witness_combines_stacked_parametrize_and_excludes_skips() -> None:
    """Stacked parametrize combines by product and skipped params never witness support."""
    cells = {
        "Supported": Support(True, "Supported"),
        "Unsupported": Support(False, "Not yet"),
    }
    source = """
import pytest

@pytest.mark.parametrize("a", [pytest.param(1, marks=pytest.mark.feature("Supported"))])
@pytest.mark.parametrize("b", [pytest.param(2, marks=pytest.mark.feature("Unsupported"))])
def test_blocked_by_second_dimension(a, b):
    pass

@pytest.mark.parametrize(
    "c",
    [pytest.param(1, marks=[pytest.mark.feature("Supported"), pytest.mark.skip(reason="off")])],
)
def test_skipped_param(c):
    pass
"""
    tree = ast.parse(source)
    _, witnesses, _, _ = _scan_module_witnesses(tree, Path("test_synthetic.py"), cells)
    assert "Supported" not in witnesses


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_covers_every_feature(framework: str) -> None:
    """Every documented cell has a marked test, and every supported cell has a runnable witness."""
    directory = ROOTS[framework]
    cells = features(framework)
    assert cells, "Feature support table has no cells"
    marks: set[str] = set()
    positive_witnesses: set[str] = set()
    function_level_quantized: list[str] = []
    runnable_by_file: dict[str, set[str]] = {}

    for path in sorted(directory.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        file_marks, file_witnesses, file_quant, file_runnable = _scan_module_witnesses(
            tree, path, cells
        )
        marks.update(file_marks)
        if path.name.startswith("test_"):
            positive_witnesses.update(file_witnesses)
            function_level_quantized.extend(file_quant)
            runnable_by_file[path.name] = file_runnable

    assert not function_level_quantized, (
        f"{framework}: {QUANTIZED} must mark quantized row parameters only, not entire functions: "
        f"{function_level_quantized}"
    )

    if cells.get(QUANTIZED, Support(False, "")).supported:
        owner_file, test_file, test_name = QUANTIZED_PARAM_OWNERS[framework]
        quant_weights = _inventory_quantized_weights(INVENTORY_PATH)
        if (
            {"FP8", "NVFP4"} <= quant_weights
            and _has_conditional_quantized_param(directory / owner_file)
            and test_name in runnable_by_file.get(test_file, set())
        ):
            positive_witnesses.add(QUANTIZED)

    missing = [f"{framework}: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    unwitnessed = [
        f"{framework}: Supported feature has no runnable positive witness: {name}"
        for name, support in sorted(cells.items())
        if support.supported and name not in positive_witnesses
    ]
    assert not missing + unknown + unwitnessed, "\n".join(missing + unknown + unwitnessed)
