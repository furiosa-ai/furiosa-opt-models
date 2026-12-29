"""Level 1 AST and static hygiene gates enforcing clean-state architecture invariants."""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "furiosa_opt_scheduler"
TESTS_DIR = ROOT / "tests"
SCHEMA_DIR = ROOT / "schema"
DOMAIN_LAYERS = frozenset({"machine", "ir", "cost", "search", "refine", "cli"})
PIPELINE_LAYERS = frozenset({"ir", "cost", "refine", "search", "optimization"})
FORBIDDEN_TERMS: tuple[str, ...] = tuple(
    bytes.fromhex(hx).decode("ascii")
    for hx in (
        "7177656e",
        "646565707365656b",
        "6e656d6f",
        "6d69737472616c",
        "6c6c616d61",
        "67656d6d61",
    )
)
LEGACY_PATHS: tuple[str, ...] = (
    "furiosa_opt_scheduler/ir/schedule",
    "furiosa_opt_scheduler/ir/rl",
    "furiosa_opt_scheduler/cost/timeline.py",
    "furiosa_opt_scheduler/search/solver",
    "furiosa_opt_scheduler/search/program",
    "schema/schedule-ir.schema.json",
    "furiosa_opt_scheduler/command",
    "furiosa_opt_scheduler/diagnose",
    "furiosa_opt_scheduler/schedule",
    "furiosa_opt_scheduler/search/clean",
    "furiosa_opt_scheduler/search/realize",
    "furiosa_opt_scheduler/search/cover.py",
    "furiosa_opt_scheduler/search/proof.py",
    "furiosa_opt_scheduler/search/scope.py",
    "furiosa_opt_scheduler/search/verify.py",
    "furiosa_opt_scheduler/search/solver/synthesize",
    "furiosa_opt_scheduler/optimization/clean_csp",
    "furiosa_opt_scheduler/optimization/scalar.py",
    "furiosa_opt_scheduler/ir/schedule/rewrites",
    "furiosa_opt_scheduler/ir/schedule/tree.py",
    "furiosa_opt_scheduler/ir/schedule/ssa.py",
    "furiosa_opt_scheduler/ir/schedule/bridge.py",
    "furiosa_opt_scheduler/ir/schedule/layout.py",
    "furiosa_opt_scheduler/ir/schedule/terms.py",
    "furiosa_opt_scheduler/ir/schedule/emit_rust.py",
    "furiosa_opt_scheduler/ir/schedule/render.py",
    "furiosa_opt_scheduler/ir/visa/profile.py",
    "furiosa_opt_scheduler/ir/visa/span.py",
    "furiosa_opt_scheduler/cost/scale.py",
    "furiosa_opt_scheduler/refine/fit.py",
    "furiosa_opt_scheduler/refine/error.py",
    "furiosa_opt_scheduler/refine/measure.py",
    "furiosa_opt_scheduler/cli/inputs.py",
    "furiosa_opt_scheduler/cli/refiner.py",
    "furiosa_opt_scheduler/cli/scheduler.py",
    "furiosa_opt_scheduler/search/solver/order.py",
    "furiosa_opt_scheduler/search/solver/polish.py",
    "furiosa_opt_scheduler/optimization/csp/list_order.py",
    "furiosa_opt_scheduler/optimization/csp/list_sched.py",
    "furiosa_opt_scheduler/optimization/csp/warmstart.py",
    "furiosa_opt_scheduler/optimization/csp/warmstart_balance.py",
    "schema/schedule-ir-clean.schema.json",
)


def package_files() -> tuple[Path, ...]:
    """Returns all Python source files under `furiosa_opt_scheduler/`."""
    return tuple(sorted(PKG_DIR.rglob("*.py")))


def parse_ast(path: Path) -> ast.Module:
    """Parses `path` into a Python AST."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def is_dunder(name: str) -> bool:
    """Returns True iff `name` is a Python double-underscore special name."""
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def imported_targets(path: Path, tree: ast.Module) -> frozenset[str]:
    """Resolves every top-level external or subpackage module imported by `path`."""
    rel_parts = path.relative_to(PKG_DIR).with_suffix("").parts
    pkg_parts = rel_parts[:-1]
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "furiosa_opt_scheduler" and len(parts) > 1:
                    targets.add(parts[1])
                else:
                    targets.add(parts[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                parts = node.module.split(".")
                if parts[0] == "furiosa_opt_scheduler" and len(parts) > 1:
                    targets.add(parts[1])
                else:
                    targets.add(parts[0])
            elif node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else ()
                if node.module:
                    full = (*base, *node.module.split("."))
                    if full:
                        targets.add(full[0])
                else:
                    for alias in node.names:
                        full = (*base, alias.name)
                        if full:
                            targets.add(full[0])
    return frozenset(targets)


def object_dict(node: ast.AST) -> bool:
    """Returns True iff `node` is the annotation `dict[str, object]`."""
    if not isinstance(node, ast.Subscript):
        return False
    if not (isinstance(node.value, ast.Name) and node.value.id == "dict"):
        return False
    if not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) != 2:
        return False
    first, second = node.slice.elts
    return (
        isinstance(first, ast.Name)
        and first.id == "str"
        and isinstance(second, ast.Name)
        and second.id == "object"
    )


def test_arity() -> None:
    """Every function and method in `furiosa_opt_scheduler/` takes at most 5 parameters."""
    offenders: list[tuple[str, str, int]] = []
    for path in package_files():
        tree = parse_ast(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            params = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            if params and params[0].arg in ("self", "cls"):
                params = params[1:]
            if len(params) > 5:
                offenders.append((str(path.relative_to(ROOT)), node.name, len(params)))
    assert not offenders, f"functions exceeding 5 params: {offenders}"


def test_private_symbols() -> None:
    """No `_`-prefixed top-level defs, methods, or module variables exist outside dunders."""
    offenders: list[tuple[str, str]] = []
    for path in package_files():
        rel = str(path.relative_to(ROOT))
        tree = parse_ast(path)
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                if stmt.name.startswith("_") and not is_dunder(stmt.name):
                    offenders.append((rel, stmt.name))
            elif isinstance(stmt, ast.ClassDef):
                if stmt.name.startswith("_") and not is_dunder(stmt.name):
                    offenders.append((rel, stmt.name))
                for item in stmt.body:
                    if (
                        isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                        and item.name.startswith("_")
                        and not is_dunder(item.name)
                    ):
                        offenders.append((rel, f"{stmt.name}.{item.name}"))
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id.startswith("_")
                        and not is_dunder(target.id)
                    ):
                        offenders.append((rel, target.id))
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id.startswith("_")
                and not is_dunder(stmt.target.id)
            ):
                offenders.append((rel, stmt.target.id))
    assert not offenders, f"private symbols found: {offenders}"


def test_banned_constructs() -> None:
    """Package contains zero `re`, `Any`/`cast`/`dict[str, object]`, type ignores, or PR refs."""
    type_ignore = "type" + ": ignore"
    pr_prefix = "pr" + " #"
    offenders: list[tuple[str, str]] = []
    for path in package_files():
        rel = str(path.relative_to(ROOT))
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        if "re" in imported_targets(path, tree):
            offenders.append((rel, "import re"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                for alias in node.names:
                    if alias.name in ("Any", "cast"):
                        offenders.append((rel, f"typing.{alias.name}"))
            elif isinstance(node, ast.Name) and node.id in ("Any", "cast"):
                offenders.append((rel, node.id))
            elif object_dict(node):
                offenders.append((rel, "dict[str, object]"))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                if pr_prefix in low:
                    offenders.append((rel, f"line {node.lineno}: PR number reference"))
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                if type_ignore in tok.string:
                    offenders.append((rel, f"line {tok.start[0]}: {type_ignore}"))
                if pr_prefix in tok.string.lower():
                    offenders.append((rel, f"line {tok.start[0]}: PR number reference"))
    assert not offenders, f"banned constructs found: {offenders}"
