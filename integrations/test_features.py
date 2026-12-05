"""Static feature-mark declarations and inventory parameter builders match the serving table.

AST scanning checks feature-mark syntax, table alignment, and active test declarations without
importing vLLM or SGLang; device execution is verified by the RNGD CI suites.
"""

import ast
import itertools
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Protocol, cast

import pytest
from integrations.features import WHEN, Support, When, features, mark_unsupported, parse_when

pytestmark = pytest.mark.cpu

FRAMEWORKS: Final = ("vLLM", "SGLang")
QUANTIZED: Final = "Quantized checkpoints (FP8, NVFP4)"
PREFIX_CACHING: Final = "Automatic prefix caching"
EMBEDDINGS: Final = "Embeddings"
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
INVENTORY_PATH: Final = REPO_ROOT / "docs/models/inventory.json"
ROOTS: Final[dict[str, Path]] = {
    "vLLM": Path(__file__).resolve().parent / "furiosa-opt-vllm/tests",
    "SGLang": Path(__file__).resolve().parent / "furiosa-opt-sglang/tests",
}
_SKIP_MARKS: Final = frozenset({"pytest.mark.skip", "pytest.mark.skipif", "pytest.mark.h3"})


class _Param(Protocol):
    @property
    def values(self) -> Sequence[object]: ...

    @property
    def marks(self) -> Sequence[pytest.MarkDecorator]: ...

    @property
    def id(self) -> str | None: ...


class _JsonAdapter:
    def validate_json(self, value: str) -> object:
        return cast("object", json.loads(value))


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
    # Only literal sequences can be proved non-empty statically; dynamic expressions return [].
    if not isinstance(argvalues, (ast.List, ast.Tuple)):
        return []
    entries: list[tuple[list[tuple[str, When]], bool]] = []
    for elem in argvalues.elts:
        if isinstance(elem, ast.Starred):
            if isinstance(elem.value, (ast.List, ast.Tuple)):
                entries.extend(_param_entry(inner, path) for inner in elem.value.elts)
        else:
            entries.append(_param_entry(elem, path))
    return entries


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
    """Collect declared feature marks and statically active positive declarations in one module."""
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


def _load_inventory(path: Path = INVENTORY_PATH) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text()))


def _inventory_rows(inventory: dict[str, object], task: str) -> list[dict[str, object]]:
    models = cast("list[dict[str, object]]", inventory["models"])
    return [row for row in models if row.get("task") == task]


def _load_functions(
    path: Path, names: tuple[str, ...], extra_globals: dict[str, object] | None = None
) -> dict[str, object]:
    """Compile selected top-level functions from `path` without importing framework dependencies."""
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted = set(names)
    selected = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    found = [node.name for node in selected]
    assert sorted(found) == sorted(names), f"{path}: expected {names}, found {found}"
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *selected,
        ],
        type_ignores=[],
    )
    _ = ast.fix_missing_locations(module)
    namespace: dict[str, object] = {"pytest": pytest}
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(module, str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def _find_function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(), filename=str(path))
    matches = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1, f"{path}: expected one {name}, found {len(matches)}"
    return matches[0]


def _has_active_declaration(
    path: Path, test_name: str, feature_name: str, cells: dict[str, Support]
) -> bool:
    func = _find_function(path, test_name)
    if any(_has_skip(dec) for dec in func.decorator_list):
        return False
    calls = [call for dec in func.decorator_list for call in _feature_calls(dec, path)]
    return any(
        name == feature_name and mode in ("supported", "always") for name, mode in calls
    ) and all(name in cells and _is_active(cells, (name, mode)) for name, mode in calls)


def _param_has_feature(param: _Param, feature_name: str) -> bool:
    return any(mark.name == "feature" and mark.args == (feature_name,) for mark in param.marks)


def _row_quant_weights(row: dict[str, object]) -> set[str]:
    quant = row.get("quantization")
    if not isinstance(quant, dict):
        return set()
    raw = cast("dict[str, object]", quant).get("weights")
    if not isinstance(raw, list):
        return set()
    return {weight for weight in cast("list[object]", raw) if isinstance(weight, str)}


def _assert_quantized_params(params: Sequence[_Param], rows: Sequence[dict[str, object]]) -> None:
    """Verify parameter marks attach `QUANTIZED` to all FP8/NVFP4 rows and zero BF16 rows."""
    assert len(params) == len(rows), f"Parameter count {len(params)} != row count {len(rows)}"
    marked_weights: set[str] = set()
    bf16_count = 0
    for param, row in zip(params, rows, strict=True):
        assert param.id == row["id"], f"Mismatched param id {param.id!r} for row {row['id']!r}"
        marked = _param_has_feature(param, QUANTIZED)
        if row.get("quantization"):
            assert marked, f"Quantized row {row['id']} missing {QUANTIZED} mark"
            marked_weights.update(_row_quant_weights(row))
        else:
            bf16_count += 1
            assert not marked, f"BF16 row {row['id']} unexpectedly carries {QUANTIZED} mark"
    assert bf16_count > 0, "Expected at least one BF16 text row in inventory"
    assert {"FP8", "NVFP4"} <= marked_weights, (
        f"Expected FP8 and NVFP4 quantized rows to be marked, got {sorted(marked_weights)}"
    )


def _build_framework_text_params(
    framework: str, text_rows: list[dict[str, object]]
) -> list[_Param]:
    if framework == "vLLM":
        funcs = _load_functions(ROOTS["vLLM"] / "conftest.py", ("row_param",))
        row_param = cast("Callable[[dict[str, object]], _Param]", funcs["row_param"])
        return [row_param(row) for row in text_rows]
    funcs = _load_functions(ROOTS["SGLang"] / "test_server.py", ("served",))
    served = cast("Callable[[list[dict[str, object]]], list[_Param]]", funcs["served"])
    params = served(text_rows)
    det_funcs = _load_functions(
        ROOTS["SGLang"] / "test_server_features.py",
        ("_deterministic_servers",),
        {"served": served, "TEXT": text_rows, "DETERMINISTIC": []},
    )
    deterministic = cast("Callable[[], list[_Param]]", det_funcs["_deterministic_servers"])
    _assert_quantized_params(deterministic(), text_rows)
    return params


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
def test_quantized_feature_gates_only_quantized_rows(
    framework: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """The real parameter builders gate FP8/NVFP4 rows on `QUANTIZED` without skipping BF16 rows."""
    text_rows = _inventory_rows(_load_inventory(), "text")
    params = _build_framework_text_params(framework, text_rows)
    _assert_quantized_params(params, text_rows)

    table = features(framework) | {QUANTIZED: Support(False, "Not yet")}

    def _table(_: str) -> dict[str, Support]:
        return table

    monkeypatch.setattr("integrations.features.features", _table)
    module = pytest.Module.from_parent(request.session, path=Path(__file__))
    items: list[tuple[dict[str, object], pytest.Function]] = []
    for param, row in zip(params, text_rows, strict=True):
        item = pytest.Function.from_parent(module, name=str(row["id"]), callobj=lambda: None)
        item.add_marker(pytest.mark.feature("Text generation"))
        for mark in param.marks:
            item.add_marker(mark)
        items.append((row, item))
    mark_unsupported(framework, [item for _, item in items])
    for row, item in items:
        if row.get("quantization"):
            assert item.get_closest_marker("skip") is not None, row["id"]
        else:
            assert item.get_closest_marker("skip") is None, row["id"]


def test_quantized_param_check_rejects_inverted_condition_and_missing_quantized_rows() -> None:
    """Inverting the quantized predicate or dropping quantized rows fails builder verification."""
    text_rows = _inventory_rows(_load_inventory(), "text")
    inverted = cast(
        "list[_Param]",
        [
            pytest.param(
                row,
                marks=[] if row.get("quantization") else [pytest.mark.feature(QUANTIZED)],
                id=str(row["id"]),
            )
            for row in text_rows
        ],
    )
    with pytest.raises(AssertionError, match="missing|unexpectedly"):
        _assert_quantized_params(inverted, text_rows)

    bf16_only = [row for row in text_rows if not row.get("quantization")]
    vllm_params = _build_framework_text_params("vLLM", bf16_only)
    with pytest.raises(AssertionError, match="FP8 and NVFP4"):
        _assert_quantized_params(vllm_params, bf16_only)


def test_ast_witness_combines_stacked_parametrize_and_excludes_skips_and_dynamic_empty() -> None:
    """Stacked literal params take a product; skipped or dynamic/empty dimensions never witness."""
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

@pytest.mark.feature("Supported")
@pytest.mark.parametrize("d", [r for r in []])
def test_dynamic_empty_comprehension(d):
    pass

@pytest.mark.feature("Supported")
@pytest.mark.parametrize("e", [*empty_rows()])
def test_starred_dynamic_dimension(e):
    pass
"""
    tree = ast.parse(source)
    _, witnesses, _, runnable = _scan_module_witnesses(tree, Path("test_synthetic.py"), cells)
    assert "Supported" not in witnesses
    assert runnable == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_covers_every_feature(framework: str) -> None:
    """Every table cell has a valid mark, and supported cells have active declarations/builders."""
    directory = ROOTS[framework]
    cells = features(framework)
    assert cells, "Feature support table has no cells"
    inventory = _load_inventory()
    text_rows = _inventory_rows(inventory, "text")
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
        params = _build_framework_text_params(framework, text_rows)
        _assert_quantized_params(params, text_rows)
        if framework == "vLLM":
            gen_fn = _find_function(directory / "conftest.py", "pytest_generate_tests")
            wired = "row_param" in ast.unparse(gen_fn) and (
                "test_greedy_matches" in runnable_by_file.get("test_generation.py", set())
            )
        else:
            tokens_fn = _find_function(
                directory / "test_server_features.py", "test_tokens_keep_bits"
            )
            wired = "_deterministic_servers" in ast.unparse(tokens_fn) and _has_active_declaration(
                directory / "test_server_features.py",
                "test_tokens_keep_bits",
                "Text generation",
                cells,
            )
        if wired:
            positive_witnesses.add(QUANTIZED)

    if framework == "vLLM" and cells.get(PREFIX_CACHING, Support(False, "")).supported:
        funcs = _load_functions(
            directory / "conftest.py",
            ("row_flags", "parse_flags", "prefix_caching_enabled"),
            {
                "INVENTORY": inventory,
                "JSON": _JsonAdapter(),
                "ValidationError": json.JSONDecodeError,
            },
        )
        enabled = cast("Callable[[dict[str, object]], bool]", funcs["prefix_caching_enabled"])
        if any(enabled(row) for row in text_rows) and _has_active_declaration(
            directory / "test_generation.py", "test_prefix_cache", PREFIX_CACHING, cells
        ):
            positive_witnesses.add(PREFIX_CACHING)

    if framework == "SGLang" and cells.get(EMBEDDINGS, Support(False, "")).supported:
        embed_rows = _inventory_rows(inventory, "embedding")
        embed_fn = _find_function(
            directory / "test_server.py", "test_embeddings_match_transformers"
        )
        if (
            embed_rows
            and "EMBEDDING" in ast.unparse(embed_fn)
            and _has_active_declaration(
                directory / "test_server.py",
                "test_embeddings_match_transformers",
                EMBEDDINGS,
                cells,
            )
        ):
            positive_witnesses.add(EMBEDDINGS)

    missing = [f"{framework}: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    unwitnessed = [
        f"{framework}: Supported feature has no active positive declaration: {name}"
        for name, support in sorted(cells.items())
        if support.supported and name not in positive_witnesses
    ]
    assert not missing + unknown + unwitnessed, "\n".join(missing + unknown + unwitnessed)
