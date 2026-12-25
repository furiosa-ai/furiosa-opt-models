"""Level 1 AST and static hygiene gates enforcing clean-state architecture invariants."""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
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
            elif is_dict_str_object(node):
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


def test_layer_isolation() -> None:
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


def test_zero_legacy_or_temporary_naming() -> None:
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


def test_tcb_isolation_and_pipeline_result_discipline() -> None:
    """Independent TCB never imports solver/csp/ortools; pipeline has zero `raise ValueError`."""
    tcb_files = ("search/certificate.py",)
    tcb_bad: list[str] = []
    banned_tcb_subs = ("solver", "csp", "ortools", "frontier", "tensor", "transfer", "method")
    for rel_cert in tcb_files:
        cert_tree = parse_ast(PKG_DIR / rel_cert)
        for node in ast.walk(cert_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        "search.solver" in alias.name
                        or "optimization.csp" in alias.name
                        or "program.build" in alias.name
                        or any(f"space.{sub}" in alias.name for sub in banned_tcb_subs[3:])
                        or alias.name.startswith("ortools")
                    ):
                        tcb_bad.append(f"{rel_cert}: forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                mod_parts = mod.split(".")
                if (
                    "solver" in mod_parts
                    or "csp" in mod_parts
                    or mod.startswith("ortools")
                    or (mod_parts and mod_parts[-1] == "build" and "program" in mod_parts)
                    or ("space" in mod_parts and any(s in mod_parts for s in banned_tcb_subs[3:]))
                    or any(a.name in ("solver", "csp", "ortools") for a in node.names)
                ):
                    tcb_bad.append(f"{rel_cert}: forbidden import from {mod!r}")
    assert not tcb_bad, f"TCB isolation violations: {tcb_bad}"

    val_err_hits: list[str] = []
    for path in package_files():
        rel = path.relative_to(PKG_DIR)
        if rel.parts[0] not in PIPELINE_LAYERS:
            continue
        tree = parse_ast(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            exc = node.exc
            if (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Name)
                and exc.func.id == "ValueError"
            ) or (isinstance(exc, ast.Name) and exc.id == "ValueError"):
                val_err_hits.append(f"{rel}:{node.lineno}")
    assert not val_err_hits, f"forbidden raise ValueError in pipeline code: {val_err_hits}"


def test_checker_transitive_solver_free_isolation() -> None:
    """Fresh process blocking solver, builder, catalog, and dominance imports checker cleanly."""
    blocked = (
        "ortools",
        "furiosa_opt_scheduler.optimization",
        "furiosa_opt_scheduler.search.solve",
        "furiosa_opt_scheduler.search.program.build",
        "furiosa_opt_scheduler.search.space.frontier",
        "furiosa_opt_scheduler.search.space.tensor",
        "furiosa_opt_scheduler.search.space.transfer",
        "furiosa_opt_scheduler.search.space.method",
    )
    probe = "\n".join(
        (
            "import sys",
            f"BLOCKED = {blocked!r}",
            "class BlockSolverAndCatalog:",
            "    def find_spec(self, fullname, path, target=None):",
            "        for pref in BLOCKED:",
            "            if fullname == pref or fullname.startswith(pref + '.'):",
            "                raise ModuleNotFoundError(f'blocked: {fullname}')",
            "        return None",
            "sys.meta_path.insert(0, BlockSolverAndCatalog())",
            "import furiosa_opt_scheduler",
            "import furiosa_opt_scheduler.search",
            "import furiosa_opt_scheduler.search.certificate",
            "for mod in list(sys.modules):",
            "    for pref in BLOCKED:",
            "        assert not (mod == pref or mod.startswith(pref + '.')), f'leaked {mod}'",
        )
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-P", "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, (
        f"checker imported solver transitively:\n{proc.stderr}\n{proc.stdout}"
    )


def test_production_laws() -> None:
    probe = "import sys,furiosa_opt_scheduler.cli; print(*sys.modules,sep='\\n')"
    loaded = subprocess.check_output(
        [sys.executable, "-P", "-c", probe], text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}
    ).splitlines()
    for path in package_files():
        rel = path.relative_to(PKG_DIR)
        if (
            rel.parts[0] in {"machine", "cost", "optimization", "search"}
            and path.name != "__init__.py"
        ):
            assert ".".join(path.relative_to(ROOT).with_suffix("").parts) in loaded
