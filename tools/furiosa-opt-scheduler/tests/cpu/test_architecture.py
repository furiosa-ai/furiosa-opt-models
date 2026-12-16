"""Level 1 AST and static hygiene gates enforcing module ceilings and layer isolation."""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "furiosa_opt_scheduler"
TESTS_DIR = ROOT / "tests"
DOMAIN_LAYERS = frozenset({"machine", "ir", "cost", "search", "refine"})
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
    pkg_parts = rel_parts[:-1] if rel_parts[-1] == "__init__" else rel_parts[:-1]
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


def is_dict_str_object(node: ast.AST) -> bool:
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


def test_module_size_ceiling() -> None:
    """Every `.py` module under `furiosa_opt_scheduler/` stays within 250 lines."""
    oversized = [
        (str(path.relative_to(ROOT)), len(path.read_text(encoding="utf-8").splitlines()))
        for path in package_files()
        if len(path.read_text(encoding="utf-8").splitlines()) > 250
    ]
    assert not oversized, f"modules exceeding 250 lines: {oversized}"


def test_function_arity_ceiling() -> None:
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


def test_zero_private_symbols() -> None:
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


def test_zero_banned_constructs() -> None:
    """Package contains zero `re` imports, `Any`/`cast`/`dict[str, object]`, or type ignores."""
    type_ignore = "type" + ": ignore"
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
            elif is_dict_str_object(node):
                offenders.append((rel, "dict[str, object]"))
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT and type_ignore in tok.string:
                offenders.append((rel, f"line {tok.start[0]}: {type_ignore}"))
    assert not offenders, f"banned constructs found: {offenders}"


def test_layer_isolation() -> None:
    """Layer boundaries hold, no model strings appear in package AST, and `cli.main` is first."""
    violations: list[str] = []
    for path in package_files():
        rel = path.relative_to(PKG_DIR)
        top = rel.parts[0]
        tree = parse_ast(path)
        imports = imported_targets(path, tree)
        if top in ("structures", "optimization", "result.py", "space.py"):
            bad = sorted(imports & DOMAIN_LAYERS)
            if bad:
                violations.append(f"{rel}: imports domain layers {bad}")
        if top in ("structures", "search") and "ortools" in imports:
            violations.append(f"{rel}: imports ortools directly")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                for term in FORBIDDEN_TERMS:
                    if term in low:
                        violations.append(f"{rel}: forbidden model literal")
    cli_tree = parse_ast(PKG_DIR / "cli" / "__init__.py")
    first_fn = next(
        (s.name for s in cli_tree.body if isinstance(s, ast.FunctionDef | ast.AsyncFunctionDef)),
        None,
    )
    if first_fn != "main":
        violations.append(f"cli/__init__.py: first function is {first_fn!r}, expected 'main'")
    assert not violations, f"layer isolation violations: {violations}"


def test_no_tmp_paths_in_tests() -> None:
    """Zero hardcoded temporary-directory paths appear anywhere under `tests/`."""
    needle = "/" + "tmp"
    hits = [
        str(path.relative_to(ROOT))
        for path in sorted(TESTS_DIR.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and needle in path.read_text(encoding="utf-8", errors="ignore")
    ]
    assert not hits, f"forbidden temp paths found in: {hits}"


def test_all_declared_at_top() -> None:
    """Every module under `furiosa_opt_scheduler/` declares `__all__` before any class/def."""
    offenders: list[str] = []
    for path in package_files():
        rel = str(path.relative_to(ROOT))
        tree = parse_ast(path)
        all_idx = -1
        all_names: list[str] | None = None
        first_def_idx = len(tree.body)
        defined: set[str] = set()
        for idx, stmt in enumerate(tree.body):
            if isinstance(stmt, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                first_def_idx = min(first_def_idx, idx)
                defined.add(stmt.name)
            elif isinstance(stmt, ast.Import | ast.ImportFrom):
                for alias in stmt.names:
                    defined.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        defined.add(target.id)
                        if target.id == "__all__" and all_idx < 0:
                            all_idx = idx
                            if isinstance(stmt.value, ast.List | ast.Tuple) and all(
                                isinstance(el, ast.Constant) and isinstance(el.value, str)
                                for el in stmt.value.elts
                            ):
                                all_names = [
                                    str(el.value)
                                    for el in stmt.value.elts
                                    if isinstance(el, ast.Constant)
                                ]
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                defined.add(stmt.target.id)
        if all_names is None:
            offenders.append(f"{rel}: missing literal __all__")
            continue
        if all_idx > first_def_idx:
            offenders.append(f"{rel}: __all__ declared after first class/def")
        missing = sorted(name for name in all_names if name not in defined)
        if missing:
            offenders.append(f"{rel}: __all__ exports undefined names {missing}")
    assert not offenders, f"__all__ hygiene violations: {offenders}"


def test_no_root_plumbing_leaks() -> None:
    """No module defines top-level `def` functions absent from `__all__` with <= 1 internal ref."""
    offenders: list[str] = []
    for path in package_files():
        rel = str(path.relative_to(ROOT))
        tree = parse_ast(path)
        all_names: set[str] = set()
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
                and isinstance(stmt.value, ast.List | ast.Tuple)
            ):
                all_names = {
                    el.value
                    for el in stmt.value.elts
                    if isinstance(el, ast.Constant) and isinstance(el.value, str)
                }
                break
        for stmt in tree.body:
            if not isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if stmt.name in all_names:
                continue
            ext_refs = sum(
                1
                for other in tree.body
                if other is not stmt
                for node in ast.walk(other)
                if isinstance(node, ast.Name) and node.id == stmt.name
            )
            if ext_refs <= 1:
                offenders.append(f"{rel}: unexported single-use root def {stmt.name!r}")
    assert not offenders, f"root plumbing leaks found: {offenders}"


def test_cpu_test_hygiene() -> None:
    """`tests/cpu/` has zero nested imports, banned constructs, or `_`-prefixed top-level defs."""
    type_ignore = "type" + ": ignore"
    cpu_files = tuple(sorted((TESTS_DIR / "cpu").glob("*.py")))
    offenders: list[tuple[str, str]] = []
    for path in cpu_files:
        rel = str(path.relative_to(ROOT))
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                and stmt.name.startswith("_")
                and not is_dunder(stmt.name)
            ):
                offenders.append((rel, f"private top-level {stmt.name!r}"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                for child in ast.walk(node):
                    if isinstance(child, ast.Import | ast.ImportFrom):
                        offenders.append((rel, f"line {child.lineno}: nested import"))
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "re":
                        offenders.append((rel, f"line {node.lineno}: import re"))
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] == "re":
                    offenders.append((rel, f"line {node.lineno}: from re"))
                if node.module == "typing":
                    for alias in node.names:
                        if alias.name in ("Any", "cast"):
                            offenders.append((rel, f"line {node.lineno}: typing.{alias.name}"))
            elif isinstance(node, ast.Name) and node.id in ("Any", "cast"):
                offenders.append((rel, f"line {node.lineno}: {node.id}"))
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT and type_ignore in tok.string:
                offenders.append((rel, f"line {tok.start[0]}: {type_ignore}"))
    assert not offenders, f"tests/cpu hygiene violations: {offenders}"


def test_zero_tile_prefix_or_compat_shims() -> None:
    """Bans hardcoded `Tile<N>` prefix parsing, scattered `op.split('<')`, and compat shims."""
    for dead in ("ir/schedule/render.py", "search/verify.py"):
        assert not (PKG_DIR / dead).exists(), f"legacy compat shim must not exist: {dead}"
    offenders: list[tuple[str, str]] = []
    split_ok = frozenset({"ir/schedule/terms.py", "ir/schedule/tile.py"})
    for path in package_files():
        rel = str(path.relative_to(PKG_DIR))
        tree = parse_ast(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "startswith"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "Tile"
                ):
                    offenders.append((rel, f"line {node.lineno}: startswith('Tile')"))
                if (
                    rel not in split_ok
                    and node.func.attr == "split"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "<"
                ):
                    offenders.append((rel, f"line {node.lineno}: split('<')"))
            elif isinstance(node, ast.JoinedStr):
                for val in node.values:
                    if isinstance(val, ast.Constant) and val.value == "Tile":
                        offenders.append((rel, f"line {node.lineno}: f'Tile{{...}}'"))
    assert not offenders, f"stringly-typed tile/op-dispatch violations: {offenders}"


def test_design_lock_invariants() -> None:
    """Enforces locked 5-layer architecture: zero realize/synthesize/span, solver-free Certify."""
    assert not (PKG_DIR / "search/realize").exists(), "legacy search/realize/ must stay deleted"
    assert not (PKG_DIR / "search/solver/synthesize").exists(), (
        "legacy search/solver/synthesize/ must stay deleted"
    )
    assert not (PKG_DIR / "ir/visa/span.py").exists(), "legacy ir/visa/span.py must stay deleted"
    rewrite_tree = parse_ast(PKG_DIR / "ir/schedule/rewrite.py")
    wildcards = [
        node.lineno
        for node in ast.walk(rewrite_tree)
        if isinstance(node, ast.MatchAs) and node.name is None and node.pattern is None
    ]
    assert not wildcards, f"rewrite.py must match all Rewrite variants exhaustively: {wildcards}"

    for rel_cert in ("search/certify.py", "search/proof.py", "search/cover.py"):
        cert_tree = parse_ast(PKG_DIR / rel_cert)
        for node in ast.walk(cert_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("furiosa_opt_scheduler.search.solver"), (
                        f"{rel_cert}: forbidden solver import {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod.startswith("furiosa_opt_scheduler.search.solver")
                    or (node.level == 1 and (mod == "solver" or mod.startswith("solver.")))
                    or (node.level == 1 and not mod and any(a.name == "solver" for a in node.names))
                ):
                    raise AssertionError(f"{rel_cert}: forbidden solver import from {mod!r}")

    banned_defs = frozenset(
        {
            "named_scope",
            "VisaTable",
            "load_visa_table",
            "IdxExpr",
            "IdxArg",
            "ValArg",
            "RangeExt",
            "OpTag",
        }
    )
    rw_mods = frozenset(
        {
            "ir/schedule/rules.py",
            "ir/schedule/space_rules.py",
            "ir/schedule/temporal.py",
            "ir/schedule/rewrite.py",
        }
    )
    suffix_allow = frozenset(
        {
            "ir/schedule/format.py",
            "ir/schedule/tile.py",
            "ir/schedule/unquote.py",
            "search/scope.py",
        }
    )
    offenders: list[tuple[str, str]] = []
    for path in package_files():
        rel = str(path.relative_to(PKG_DIR))
        tree = parse_ast(path)
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                if stmt.name in banned_defs:
                    offenders.append((rel, f"banned design name {stmt.name!r}"))
                if rel in rw_mods and stmt.name.startswith("rewrite_"):
                    offenders.append((rel, f"redundant rewrite_ prefix {stmt.name!r}"))
        for node in ast.walk(tree):
            if (
                rel.startswith("ir/visa/")
                and rel != "ir/visa/__init__.py"
                and isinstance(node, ast.Attribute)
                and node.attr == "read_text"
            ):
                offenders.append((rel, f"line {node.lineno}: forbidden .rs read_text in ir/visa/"))
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and ("sequencer.rs" in node.value or "eval.rs" in node.value)
            ):
                offenders.append(
                    (rel, f"line {node.lineno}: hardcoded source heuristic {node.value!r}")
                )
            if (
                rel not in suffix_allow
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("removesuffix", "endswith")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ("_next", "_init", "_last", "_a", "_b", "_at")
            ):
                offenders.append(
                    (rel, f"line {node.lineno}: new string-suffix hack {node.args[0].value!r}")
                )
    assert not offenders, f"design-lock invariant violations: {offenders}"
