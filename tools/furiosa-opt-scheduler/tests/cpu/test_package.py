from __future__ import annotations

import ast
import io
import tokenize

from test_architecture import (
    DOMAIN_LAYERS,
    FORBIDDEN_TERMS,
    LEGACY_PATHS,
    PKG_DIR,
    ROOT,
    SCHEMA_DIR,
    TESTS_DIR,
    imported_targets,
    is_dunder,
    package_files,
    parse_ast,
)


def test_layers() -> None:
    """Layer boundaries hold, no model strings appear in package AST, and `cli.main` is first."""
    violations: list[str] = []
    for path in package_files():
        rel = path.relative_to(PKG_DIR)
        top = rel.parts[0]
        tree = parse_ast(path)
        imports = imported_targets(path, tree)
        layers = ("machine", "ir", "cost", "search", "cli")
        if top in layers and imports.intersection(layers[layers.index(top) + 1 :]):
            violations.append(f"{rel}: imports an upper layer")
        for term in (
            "ScheduleIr",
            "Quote",
            "RlIr",
            "RLIR",
            "JoinArms",
            "JoinPath",
            "AltOrigin",
            "branch_page_split",
            "Compiler.rngd",
            "extra_sync",
            "sub_ve_scale",
            "ir.schedule",
            "ir.rl",
            "--schedule",
            "MAX_FIXED_POINT_ITERS",
        ):
            if term in path.read_text():
                violations.append(f"{rel}: retired {term}")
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


def test_temporary_paths() -> None:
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


def test_exports() -> None:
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


def test_public_api() -> None:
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
            if stmt.name in all_names or is_dunder(stmt.name):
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


def test_test_hygiene() -> None:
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


def test_legacy_names() -> None:
    """Zero legacy paths, stale dirs, or temporary prefix naming remain in package/tests/schema."""
    for rel_legacy in LEGACY_PATHS:
        assert not (ROOT / rel_legacy).exists(), f"legacy path must stay deleted: {rel_legacy}"

    stale_dirs = [
        str(d.relative_to(ROOT))
        for d in sorted(PKG_DIR.rglob("*"))
        if d.is_dir() and d.name != "__pycache__" and not any(d.rglob("*.py"))
    ]
    assert not stale_dirs, f"stale empty directories found: {stale_dirs}"

    prefix_lo, prefix_hi = "cl" + "ean_", "Cl" + "ean"
    name_hits: list[str] = []
    for base in (PKG_DIR, SCHEMA_DIR, TESTS_DIR):
        for entry in sorted(base.rglob("*")):
            if "__pycache__" in entry.parts:
                continue
            if prefix_lo in entry.name or entry.name.startswith(prefix_hi):
                name_hits.append(str(entry.relative_to(ROOT)))
    for path in (*package_files(), *sorted((TESTS_DIR / "cpu").glob("*.py"))):
        rel = str(path.relative_to(ROOT))
        tree = parse_ast(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and (
                prefix_lo in node.name or prefix_hi in node.name
            ):
                name_hits.append(f"{rel}:{node.name}")
    assert not name_hits, f"temporary prefix files or symbols found: {name_hits}"
