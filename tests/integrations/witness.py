"""Read the feature marks a test file declares from its source alone."""

from __future__ import annotations

import ast
import itertools
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, final

from tests.integrations.features import QUANTIZED_FEATURE, WHEN, FeatureTable, Support, When


@final
class WitnessScanner:
    """AST scanner for static/dynamic feature-mark declarations in integration test files."""

    SKIP_MARKS: Final = frozenset({"pytest.mark.skip", "pytest.mark.skipif"})

    @classmethod
    def scan(
        cls, tree: ast.Module, path: Path, table: Mapping[str, Support]
    ) -> tuple[set[str], set[str], set[str], list[str], set[str]]:
        """Collect declared marks, static/dynamic declarations, and parameter-level marks."""
        marks: set[str] = {name for name, _ in cls.feature_calls(tree, path)}
        param_marks: set[str] = {
            name
            for sub in ast.walk(tree)
            if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.param"
            for kw in sub.keywords
            if kw.arg == "marks"
            for name, _ in cls.feature_calls(kw.value, path)
        }
        static_witnesses: set[str] = set()
        dynamic_declarations: set[str] = set()
        function_level_quantized: list[str] = []

        module_marks: list[tuple[str, When]] = []
        module_skipped = False
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in stmt.targets
            ):
                found = cls.feature_calls(stmt.value, path)
                module_marks.extend(found)
                if any(name == QUANTIZED_FEATURE for name, _ in found):
                    function_level_quantized.append(f"{path.name}::pytestmark")
                module_skipped = module_skipped or cls.has_skip(stmt.value)

        def visit_functions(
            body: list[ast.stmt], inherited: list[tuple[str, When]], skipped_scope: bool
        ) -> None:
            for stmt in body:
                if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
                    class_marks: list[tuple[str, When]] = []
                    class_skipped = skipped_scope
                    for dec in stmt.decorator_list:
                        found = cls.feature_calls(dec, path)
                        class_marks.extend(found)
                        if any(name == QUANTIZED_FEATURE for name, _ in found):
                            function_level_quantized.append(f"{path.name}::{stmt.name}")
                        class_skipped = class_skipped or cls.has_skip(dec)
                    visit_functions(stmt.body, [*inherited, *class_marks], class_skipped)
                elif isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and stmt.name.startswith("test_"):
                    base_marks = list(inherited)
                    func_skipped = skipped_scope
                    static_dims: list[list[tuple[list[tuple[str, When]], bool]]] = []
                    has_dynamic_dim = False
                    for dec in stmt.decorator_list:
                        if (
                            isinstance(dec, ast.Call)
                            and ast.unparse(dec.func) == "pytest.mark.feature"
                        ):
                            call = cls.extract_feature_call(dec, path)
                            base_marks.append(call)
                            if call[0] == QUANTIZED_FEATURE:
                                function_level_quantized.append(f"{path.name}::{stmt.name}")
                        elif (dim := cls.parametrize_dimension(dec, path)) is not None:
                            if dim == "dynamic":
                                has_dynamic_dim = True
                            else:
                                static_dims.append(dim)
                        else:
                            func_skipped = func_skipped or cls.has_skip(dec)
                            base_marks.extend(cls.feature_calls(dec, path))
                    if func_skipped:
                        continue
                    target = dynamic_declarations if has_dynamic_dim else static_witnesses
                    for combo in itertools.product(*static_dims):
                        if any(skipped for _, skipped in combo):
                            continue
                        combined_marks = list(base_marks)
                        for param_mark_list, _ in combo:
                            combined_marks.extend(param_mark_list)
                        if all(name in table for name, _ in combined_marks) and all(
                            cls.is_active(table, mark) for mark in combined_marks
                        ):
                            target.update(
                                name
                                for name, mode in combined_marks
                                if mode in ("supported", "always")
                            )

        visit_functions(tree.body, module_marks, module_skipped)
        return marks, static_witnesses, dynamic_declarations, function_level_quantized, param_marks

    @classmethod
    def has_skip(cls, node: ast.AST) -> bool:
        for sub in ast.walk(node):
            mark_name = (
                ast.unparse(sub.func)
                if isinstance(sub, ast.Call)
                else ast.unparse(sub)
                if isinstance(sub, ast.Attribute)
                else None
            )
            if mark_name in cls.SKIP_MARKS:
                return True
            # A local checkpoint skips its test unless the command names one.
            if isinstance(sub, ast.Call) and any(
                ast.unparse(sub.func) == f"pytest.mark.{mark}"
                and kw.arg == option
                and isinstance(kw.value, ast.Constant)
                and kw.value.value == value
                for kw in sub.keywords
                for mark, option, value in (
                    ("xfail", "run", False),
                    ("checkpoint", "source", "local"),
                )
            ):
                return True
        return False

    @staticmethod
    def extract_feature_call(node: ast.Call, path: Path) -> tuple[str, When]:
        given = {
            keyword.arg: keyword.value.value
            for keyword in node.keywords
            if isinstance(keyword.value, ast.Constant)
        }
        name, when = given.get("name"), given.get("when", "supported")
        assert (
            not node.args
            and len(given) == len(node.keywords)
            and given.keys() <= {"name", "when"}
            and isinstance(name, str)
            and when in WHEN
        ), f"Invalid feature mark: {path}"
        return name, FeatureTable.parse_when(when)

    @classmethod
    def feature_calls(cls, node: ast.AST, path: Path) -> list[tuple[str, When]]:
        return [
            cls.extract_feature_call(sub, path)
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "pytest.mark.feature"
        ]

    @classmethod
    def param_entry(cls, node: ast.AST, path: Path) -> tuple[list[tuple[str, When]], bool]:
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.param":
            for kw in node.keywords:
                if kw.arg == "marks":
                    return cls.feature_calls(kw.value, path), cls.has_skip(kw.value)
            return [], False
        return [], False

    @classmethod
    def parametrize_dimension(
        cls, decorator: ast.AST, path: Path
    ) -> list[tuple[list[tuple[str, When]], bool]] | Literal["dynamic"] | None:
        if not (
            isinstance(decorator, ast.Call)
            and ast.unparse(decorator.func) == "pytest.mark.parametrize"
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
                entries.extend(cls.param_entry(inner, path) for inner in elem.value.elts)
            else:
                entries.append(cls.param_entry(elem, path))
        return entries

    @staticmethod
    def is_active(table: Mapping[str, Support], mark: tuple[str, When]) -> bool:
        name, mode = mark
        support = table[name]
        if mode == "always":
            return True
        if mode == "supported":
            return support.supported
        return not support.supported
