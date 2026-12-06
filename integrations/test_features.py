"""Static feature-mark declarations and collection-gating rules match the serving table.

CPU tests verify `when=` gating, AST mark syntax, table alignment, and the real `--collect-only`
witness verifier; installed framework suites run that verifier against their own nightly collection.
"""

import ast
import itertools
import json
from pathlib import Path
from typing import Final, Literal

import pytest
from integrations.features import (
    QUANTIZED_FEATURE,
    WHEN,
    CollectedItem,
    Support,
    When,
    assert_quantized_witnesses,
    collect_nightly,
    features,
    mark_unsupported,
    parse_features,
    parse_when,
    quantized_rows,
)

pytestmark = pytest.mark.cpu

FRAMEWORKS: Final = ("vLLM", "SGLang")
ROOTS: Final[dict[str, Path]] = {
    "vLLM": Path(__file__).resolve().parent / "furiosa-opt-vllm/tests",
    "SGLang": Path(__file__).resolve().parent / "furiosa-opt-sglang/tests",
}
_SKIP_MARKS: Final = frozenset({"pytest.mark.skip", "pytest.mark.skipif", "pytest.mark.h3"})


def _mark_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        return ast.unparse(node.func)
    if isinstance(node, ast.Attribute):
        return ast.unparse(node)
    return None


def _has_skip(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if _mark_name(sub) in _SKIP_MARKS:
            return True
        if (
            isinstance(sub, ast.Call)
            and ast.unparse(sub.func) == "pytest.mark.xfail"
            and any(
                kw.arg == "run" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                for kw in sub.keywords
            )
        ):
            return True
    return False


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
) -> list[tuple[list[tuple[str, When]], bool]] | Literal["dynamic"] | None:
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
    if not isinstance(argvalues, (ast.List, ast.Tuple)):
        return "dynamic"
    entries: list[tuple[list[tuple[str, When]], bool]] = []
    for elem in argvalues.elts:
        if isinstance(elem, ast.Starred):
            if not isinstance(elem.value, (ast.List, ast.Tuple)):
                return "dynamic"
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
) -> tuple[set[str], set[str], set[str], list[str], set[str]]:
    """Collect declared marks, static/dynamic declarations, and parameter-level marks in a file."""
    marks: set[str] = {name for name, _ in _feature_calls(tree, path)}
    param_marks: set[str] = {
        name
        for sub in ast.walk(tree)
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.param"
        for kw in sub.keywords
        if kw.arg == "marks"
        for name, _ in _feature_calls(kw.value, path)
    }
    static_witnesses: set[str] = set()
    dynamic_declarations: set[str] = set()
    function_level_quantized: list[str] = []

    module_marks: list[tuple[str, When]] = []
    module_skipped = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in stmt.targets
        ):
            found = _feature_calls(stmt.value, path)
            module_marks.extend(found)
            if any(name == QUANTIZED_FEATURE for name, _ in found):
                function_level_quantized.append(f"{path.name}::pytestmark")
            module_skipped = module_skipped or _has_skip(stmt.value)

    def visit_functions(
        body: list[ast.stmt], inherited: list[tuple[str, When]], skipped_scope: bool
    ) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
                class_marks: list[tuple[str, When]] = []
                class_skipped = skipped_scope
                for dec in stmt.decorator_list:
                    found = _feature_calls(dec, path)
                    class_marks.extend(found)
                    if any(name == QUANTIZED_FEATURE for name, _ in found):
                        function_level_quantized.append(f"{path.name}::{stmt.name}")
                    class_skipped = class_skipped or _has_skip(dec)
                visit_functions(stmt.body, [*inherited, *class_marks], class_skipped)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith(
                "test_"
            ):
                base_marks = list(inherited)
                func_skipped = skipped_scope
                static_dims: list[list[tuple[list[tuple[str, When]], bool]]] = []
                has_dynamic_dim = False
                for dec in stmt.decorator_list:
                    if isinstance(dec, ast.Call) and ast.unparse(dec.func) == "pytest.mark.feature":
                        call = _extract_feature_call(dec, path)
                        base_marks.append(call)
                        if call[0] == QUANTIZED_FEATURE:
                            function_level_quantized.append(f"{path.name}::{stmt.name}")
                    elif (dim := _parametrize_dimension(dec, path)) is not None:
                        if dim == "dynamic":
                            has_dynamic_dim = True
                        else:
                            static_dims.append(dim)
                    else:
                        func_skipped = func_skipped or _has_skip(dec)
                        base_marks.extend(_feature_calls(dec, path))
                if func_skipped:
                    continue
                target = dynamic_declarations if has_dynamic_dim else static_witnesses
                for combo in itertools.product(*static_dims):
                    if any(skipped for _, skipped in combo):
                        continue
                    combined_marks = list(base_marks)
                    for param_mark_list, _ in combo:
                        combined_marks.extend(param_mark_list)
                    if all(name in cells for name, _ in combined_marks) and all(
                        _is_active(cells, mark) for mark in combined_marks
                    ):
                        target.update(
                            name for name, mode in combined_marks if mode in ("supported", "always")
                        )

    visit_functions(tree.body, module_marks, module_skipped)
    return marks, static_witnesses, dynamic_declarations, function_level_quantized, param_marks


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


def test_ast_witness_excludes_skips_empty_literals_and_dynamic_dimensions() -> None:
    """Static witness scanning never counts skipped, empty-literal, or dynamic dimensions."""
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
@pytest.mark.parametrize("d", [])
def test_empty_literal(d):
    pass

@pytest.mark.feature("Supported")
@pytest.mark.parametrize("e", [r for r in []])
def test_dynamic_empty_comprehension(e):
    pass

@pytest.mark.feature("Supported")
@pytest.mark.parametrize("f", [*empty_rows()])
def test_starred_dynamic_dimension(f):
    pass
"""
    tree = ast.parse(source)
    _, static_witnesses, _, _, _ = _scan_module_witnesses(tree, Path("test_synthetic.py"), cells)
    assert "Supported" not in static_witnesses


def test_dynamic_requires_eligible_static() -> None:
    """Dynamic declarations still require at least one eligible static parameter combination."""
    cells = {
        "f": Support(True, "Supported"),
        "u": Support(False, "Not yet"),
    }
    source = """
import pytest

@pytest.mark.feature("f")
@pytest.mark.parametrize("a", items)
@pytest.mark.parametrize("b", [pytest.param(1, marks=pytest.mark.skip(reason="off"))])
def test_dynamic_with_skipped_static(a, b):
    pass

@pytest.mark.feature("f")
@pytest.mark.parametrize("a", items)
@pytest.mark.parametrize("b", [pytest.param(1, marks=pytest.mark.feature("u"))])
def test_dynamic_with_unsupported_static(a, b):
    pass

@pytest.mark.feature("f")
@pytest.mark.parametrize("a", items)
@pytest.mark.parametrize("b", [pytest.param(1, marks=pytest.mark.feature("f", when="unsupported"))])
def test_dynamic_with_inactive_when_static(a, b):
    pass

@pytest.mark.feature("f", when="unsupported")
@pytest.mark.parametrize("a", items)
@pytest.mark.parametrize("b", [1])
def test_dynamic_with_when_unsupported_function(a, b):
    pass
"""
    tree = ast.parse(source)
    _, static_witnesses, dynamic_declarations, _, _ = _scan_module_witnesses(
        tree, Path("test_synthetic.py"), cells
    )
    assert not static_witnesses
    assert not dynamic_declarations


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_covers_every_feature(framework: str) -> None:
    """Every table cell has valid mark syntax and supported cells have active declarations."""
    directory = ROOTS[framework]
    cells = features(framework)
    assert cells, "Feature support table has no cells"
    marks: set[str] = set()
    static_witnesses: set[str] = set()
    dynamic_declarations: set[str] = set()
    param_marks: set[str] = set()
    function_level_quantized: list[str] = []

    for path in sorted(directory.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        file_marks, file_static, file_dynamic, file_quant, file_params = _scan_module_witnesses(
            tree, path, cells
        )
        marks.update(file_marks)
        param_marks.update(file_params)
        if path.name.startswith("test_"):
            static_witnesses.update(file_static)
            dynamic_declarations.update(file_dynamic)
            function_level_quantized.extend(file_quant)

    assert not function_level_quantized, (
        f"{framework}: {QUANTIZED_FEATURE} must mark quantized row parameters only, "
        f"not entire functions: {function_level_quantized}"
    )

    covered = static_witnesses | dynamic_declarations | (param_marks & {QUANTIZED_FEATURE})
    missing = [f"{framework}: {name}: {cells[name]}" for name in sorted(cells.keys() - marks)]
    unknown = [f"Unknown feature mark: {name}" for name in sorted(marks - cells.keys())]
    unwitnessed = [
        f"{framework}: Supported feature has no active positive declaration: {name}"
        for name, support in sorted(cells.items())
        if support.supported and name not in covered
    ]
    assert not missing + unknown + unwitnessed, "\n".join(missing + unknown + unwitnessed)


def test_quantized_rows_reads_inventory_dynamically(tmp_path: Path) -> None:
    """Required quantized witnesses derive from `inventory.json` without hardcoded model IDs."""
    current = quantized_rows()
    assert current, "Expected at least one quantized model in docs/models/inventory.json"
    assert "Qwen/Qwen3-0.6B" not in current

    custom = tmp_path / "inventory.json"
    _ = custom.write_text(
        json.dumps(
            {
                "models": [
                    {"id": "example/bf16-model"},
                    {"id": "example/fp8-model", "quantization": {"weights": ["FP8"]}},
                    {"id": "example/nvfp4-model", "quantization": {"weights": ["NVFP4"]}},
                ]
            }
        )
    )
    assert quantized_rows(custom) == frozenset({"example/fp8-model", "example/nvfp4-model"})

    partial = [
        CollectedItem("test_greedy", "t::bf16", "example/bf16-model", False, (), False),
        CollectedItem(
            "test_greedy",
            "t::fp8",
            "example/fp8-model",
            True,
            (QUANTIZED_FEATURE,),
            False,
        ),
    ]
    with pytest.raises(AssertionError, match="example/nvfp4-model"):
        assert_quantized_witnesses(partial, "test_greedy", inventory_path=custom)


def test_collect_nightly_catches_dropped_or_misapplied_quantized_rows(tmp_path: Path) -> None:
    """Real pytest collection verification catches filtered quantized rows and marked BF16 rows."""
    suite = tmp_path / "suite"
    suite.mkdir()
    _ = (suite / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\nmarkers = [\"feature(name, when='supported'): feature\"]\n"
    )
    rows: list[dict[str, object]] = [
        {"id": "Qwen/Qwen3-0.6B"},
        *(
            {"id": model_id, "quantization": {"weights": ["FP8"]}}
            for model_id in sorted(quantized_rows())
        ),
    ]
    rows_code = f"""
import pytest
from integrations.features import mark_unsupported

ROWS = {rows!r}

def row_param(row):
    marks = (
        [pytest.mark.feature("Quantized checkpoints (FP8, NVFP4)")]
        if row.get("quantization")
        else []
    )
    return pytest.param(row, marks=marks, id=row["id"])

def pytest_generate_tests(metafunc):
    if "row" in metafunc.fixturenames:
        metafunc.parametrize("row", [row_param(r) for r in ROWS], scope="module")

def pytest_collection_modifyitems(items):
    mark_unsupported("vLLM", items)
"""
    conftest = suite / "conftest.py"
    target = suite / "test_sample.py"
    _ = conftest.write_text(rows_code)
    _ = target.write_text(
        'import pytest\n@pytest.mark.feature("Text generation")\ndef test_greedy(row): pass\n'
    )

    items = collect_nightly([target], tmp_path / "good.json", cwd=suite)
    assert_quantized_witnesses(items, "test_greedy")

    # Dropping quantized rows in pytest_generate_tests must fail real collection verification.
    _ = conftest.write_text(
        rows_code.replace(
            "[row_param(r) for r in ROWS]",
            '[row_param(r) for r in ROWS if not r.get("quantization")]',
        )
    )
    dropped = collect_nightly([target], tmp_path / "dropped.json", cwd=suite)
    with pytest.raises(AssertionError, match="missing quantized witnesses"):
        assert_quantized_witnesses(dropped, "test_greedy")

    # Attaching the quantized mark at function level leaks onto BF16 items and must fail.
    _ = conftest.write_text(rows_code)
    _ = target.write_text(
        """import pytest
@pytest.mark.feature("Text generation")
@pytest.mark.feature("Quantized checkpoints (FP8, NVFP4)")
def test_greedy(row): pass
"""
    )
    leaked = collect_nightly([target], tmp_path / "leaked.json", cwd=suite)
    with pytest.raises(AssertionError, match="BF16 items unexpectedly carry"):
        assert_quantized_witnesses(leaked, "test_greedy")


def test_rejects_ineligible_witnesses(tmp_path: Path) -> None:
    """Nightly collection verification rejects skipif, non-running xfail, and row=None controls."""
    suite = tmp_path / "suite"
    suite.mkdir()
    _ = (suite / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\nmarkers = [\"feature(name, when='supported'): feature\"]\n"
    )
    conftest = suite / "conftest.py"
    target = suite / "test_sample.py"
    _ = target.write_text(
        'import pytest\n@pytest.mark.feature("Text generation")\ndef test_greedy(row): pass\n'
    )

    quantized_ids = sorted(quantized_rows())
    quantized_entries = [
        {"id": model_id, "quantization": {"weights": ["FP8"]}} for model_id in quantized_ids
    ]
    base_conftest = """
import pytest
from integrations.features import mark_unsupported

ROWS = [{bf16_row}, *{quantized_entries}]

def row_param(row):
    if row is None:
        return pytest.param(None, id="none")
    marks = (
        [pytest.mark.feature("Quantized checkpoints (FP8, NVFP4)")]
        if row.get("quantization")
        else []
    )
    {extra_marks}
    return pytest.param(row, marks=marks, id=row["id"])

def pytest_generate_tests(metafunc):
    if "row" in metafunc.fixturenames:
        metafunc.parametrize("row", [row_param(r) for r in ROWS], scope="module")

def pytest_collection_modifyitems(items):
    mark_unsupported("vLLM", items)
"""

    _ = conftest.write_text(
        base_conftest.format(
            bf16_row='{"id": "Qwen/Qwen3-0.6B"}',
            quantized_entries=repr(quantized_entries),
            extra_marks=(
                'if row.get("quantization"):\n'
                '        marks.append(pytest.mark.skipif(True, reason="off"))'
            ),
        )
    )
    skipif_items = collect_nightly([target], tmp_path / "skipif.json", cwd=suite)
    with pytest.raises(AssertionError, match="quantized items skipped or missing"):
        assert_quantized_witnesses(skipif_items, "test_greedy")

    _ = conftest.write_text(
        base_conftest.format(
            bf16_row='{"id": "Qwen/Qwen3-0.6B"}',
            quantized_entries=repr(quantized_entries),
            extra_marks=(
                f'if row["id"] == {quantized_ids[0]!r}:\n'
                '        marks.append(pytest.mark.xfail(run=False, reason="off"))'
            ),
        )
    )
    xfail_items = collect_nightly([target], tmp_path / "xfail.json", cwd=suite)
    with pytest.raises(AssertionError, match="quantized items skipped or missing"):
        assert_quantized_witnesses(xfail_items, "test_greedy")

    _ = conftest.write_text(
        base_conftest.format(
            bf16_row="None",
            quantized_entries=repr(quantized_entries),
            extra_marks="",
        )
    )
    missing_control = collect_nightly([target], tmp_path / "none.json", cwd=suite)
    with pytest.raises(AssertionError, match="non-quantized inventory item"):
        assert_quantized_witnesses(missing_control, "test_greedy")


def test_parse_features_rejects_duplicate_rows_and_invalid_support_classes() -> None:
    """Feature table parsing rejects duplicate feature names and non-canonical support classes."""
    valid = (
        "# Serving\n\n"
        "## Feature support\n\n"
        "| Feature | vLLM | SGLang |\n"
        "| --- | --- | --- |\n"
        '| Text generation | <span class="support support-yes">Supported</span>'
        ' | <span class="support support-no">Not yet</span> |\n'
    )
    assert parse_features(valid, "vLLM") == {"Text generation": Support(True, "Supported")}
    assert parse_features(valid, "SGLang") == {"Text generation": Support(False, "Not yet")}

    duplicate = (
        valid
        + '| Text generation | <span class="support support-no">Not yet</span>'
        + ' | <span class="support support-no">Not yet</span> |\n'
    )
    with pytest.raises(ValueError, match="duplicate feature name"):
        _ = parse_features(duplicate, "vLLM")

    for bad_class in ("support support-yess", "support", "support-yes support-no"):
        bad = (
            "## Feature support\n\n"
            "| Feature | vLLM |\n"
            "| --- | --- |\n"
            f'| Text generation | <span class="{bad_class}">Supported</span> |\n'
        )
        with pytest.raises(ValueError, match="support-yes or support-no"):
            _ = parse_features(bad, "vLLM")
