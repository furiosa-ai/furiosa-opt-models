"""Architectural invariants: 0 _fn/_var, 8-layer unidirectional DAG, TCB isolation, <=250 LOC."""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2] / "furiosa_opt_scheduler"
LAYER_ORDER = {
    "machine": 1,
    "ir": 2,
    "cost": 3,
    "search.space": 4,
    "search.proof": 5,
    "search.solver": 6,
    "search.codegen": 7,
    "api": 8,
    "cli": 8,
    "": 8,
}


def pure_loc(text: str) -> int:
    lines: set[int] = set()
    prev = tokenize.INDENT
    skip = (
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    )
    for tok, _, (sl, _), (el, _), _ in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok in skip:
            continue
        if tok == tokenize.STRING and prev in (
            tokenize.INDENT,
            tokenize.NEWLINE,
            tokenize.NL,
            tokenize.ENCODING,
        ):
            prev = tok
            continue
        lines.update(range(sl, el + 1))
        prev = tok
    return len(lines)


def module_layer(rel_parts: tuple[str, ...]) -> tuple[str, int]:
    if not rel_parts:
        return ("", 8)
    head = rel_parts[0]
    if len(rel_parts) == 1:
        stem = Path(head).stem
        return (stem, LAYER_ORDER.get(stem, 8))
    if head == "search" and len(rel_parts) >= 3:
        key = f"search.{rel_parts[1]}"
        return (key, LAYER_ORDER[key])
    return (head, LAYER_ORDER.get(head, 8))


def resolve_internal_import(file_path: Path, node: ast.ImportFrom) -> tuple[str, ...] | None:
    rel = file_path.relative_to(PKG_ROOT)
    if node.level > 0:
        pkg_parts = list(rel.parent.parts)
        up = node.level - 1
        base = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
        tail = node.module.split(".") if node.module else []
        return tuple([*base, *tail])
    if node.module and node.module.startswith("furiosa_opt_scheduler."):
        return tuple(node.module.split(".")[1:])
    return None


def test_zero_leading_underscore_module_symbols() -> None:
    offenders: list[str] = []
    for py in sorted(PKG_ROOT.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        rel = py.relative_to(PKG_ROOT)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_") and not (
                    node.name.startswith("__") and node.name.endswith("__")
                ):
                    offenders.append(f"{rel}:{node.name}")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tg in tgts:
                    if (
                        isinstance(tg, ast.Name)
                        and tg.id.startswith("_")
                        and not (tg.id.startswith("__") and tg.id.endswith("__"))
                    ):
                        offenders.append(f"{rel}:{tg.id}")
    assert not offenders, f"module-level leading-underscore symbols found: {offenders}"


def test_per_file_pure_loc_ceiling_and_tuple_reduction() -> None:
    oversized: list[tuple[str, int]] = []
    tuple_count = 0
    for py in sorted(PKG_ROOT.rglob("*.py")):
        text = py.read_text(encoding="utf-8")
        loc = pure_loc(text)
        tuple_count += text.count("tuple[")
        if loc > 250:
            oversized.append((str(py.relative_to(PKG_ROOT)), loc))
    assert not oversized, f"files exceeding 250 pure LOC: {oversized}"
    assert tuple_count < 380, f"expected tuple[ reduction below 380, got {tuple_count}"


def resolve_from_paths(file_path: Path, node: ast.ImportFrom) -> list[Path]:
    rel = file_path.relative_to(PKG_ROOT)
    if node.level > 0:
        pkg_parts = list(rel.parent.parts)
        up = node.level - 1
        base = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
        tail = node.module.split(".") if node.module else []
        target = tuple([*base, *tail])
    elif node.module == "furiosa_opt_scheduler":
        target = ()
    elif node.module and node.module.startswith("furiosa_opt_scheduler."):
        target = tuple(node.module.split(".")[1:])
    else:
        return []
    mod_py = PKG_ROOT.joinpath(*target).with_suffix(".py") if target else None
    if mod_py and mod_py.is_file():
        return [mod_py]
    pkg_dir = PKG_ROOT.joinpath(*target)
    if not pkg_dir.is_dir():
        return []
    out: list[Path] = []
    needs_init = False
    for alias in node.names:
        if alias.name == "*":
            needs_init = True
            continue
        sub_py = pkg_dir / f"{alias.name}.py"
        sub_init = pkg_dir / alias.name / "__init__.py"
        if sub_py.is_file():
            out.append(sub_py)
        elif sub_init.is_file():
            out.append(sub_init)
        else:
            needs_init = True
    if needs_init and (pkg_dir / "__init__.py").is_file():
        out.append(pkg_dir / "__init__.py")
    return out


def internal_deps(file_path: Path) -> list[Path]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    out: list[Path] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "furiosa_opt_scheduler":
                    out.append(PKG_ROOT / "__init__.py")
                elif alias.name.startswith("furiosa_opt_scheduler."):
                    parts = alias.name.split(".")[1:]
                    p_py = PKG_ROOT.joinpath(*parts).with_suffix(".py")
                    p_init = PKG_ROOT.joinpath(*parts, "__init__.py")
                    if p_py.is_file():
                        out.append(p_py)
                    elif p_init.is_file():
                        out.append(p_init)
        elif isinstance(node, ast.ImportFrom):
            out.extend(resolve_from_paths(file_path, node))
    return out


def walk_imports(
    roots: list[Path],
    *,
    blocked: frozenset[Path] = frozenset(),
    include_parents: bool = False,
) -> set[Path]:
    seen: set[Path] = set()
    stack = [p for p in roots if p.is_file() and p not in blocked]
    while stack:
        cur = stack.pop()
        if cur in seen or cur in blocked:
            continue
        seen.add(cur)
        if include_parents:
            parent = cur.parent
            while parent != PKG_ROOT and PKG_ROOT in parent.parents:
                init = parent / "__init__.py"
                if init.is_file() and init not in seen and init not in blocked:
                    stack.append(init)
                parent = parent.parent
        for nxt in internal_deps(cur):
            if nxt not in seen and nxt not in blocked:
                stack.append(nxt)
    return seen


def test_unidirectional_eight_layer_dag_and_tcb_isolation() -> None:
    violations: list[str] = []
    for py in sorted(PKG_ROOT.rglob("*.py")):
        rel = py.relative_to(PKG_ROOT)
        src_key, src_rank = module_layer(rel.parts)
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if src_key == "search.proof" and alias.name.startswith("ortools"):
                        violations.append(f"{rel}: TCB imports ortools ({alias.name})")
            elif isinstance(node, ast.ImportFrom):
                if src_key == "search.proof" and node.module and node.module.startswith("ortools"):
                    violations.append(f"{rel}: TCB imports ortools ({node.module})")
                target = resolve_internal_import(py, node)
                if not target:
                    continue
                if target[0] == "search" and len(target) == 1:
                    for alias in node.names:
                        sub = ("search", alias.name, "mod.py")
                        dst_key, dst_rank = module_layer(sub)
                        if dst_rank > src_rank:
                            violations.append(f"{rel} ({src_key}) -> {dst_key}")
                    continue
                dst_parts = (*target, "mod.py") if len(target) >= 2 else target
                dst_key, dst_rank = module_layer(dst_parts)
                if src_key == "search.proof" and dst_key == "search.solver":
                    violations.append(f"{rel}: TCB imports search.solver")
                if src_rank < 8 and dst_rank > src_rank:
                    violations.append(f"{rel} ({src_key}={src_rank}) -> {dst_key}={dst_rank}")
    assert not violations, f"layer/TCB dependency violations: {violations}"


def test_all_production_modules_reachable_from_entry() -> None:
    """Every production module under furiosa_opt_scheduler/ must be reachable from entrypoints."""
    roots = [
        PKG_ROOT / "__init__.py",
        PKG_ROOT / "__main__.py",
        PKG_ROOT / "api.py",
        PKG_ROOT / "cli.py",
    ]
    reached = walk_imports(roots, include_parents=True)
    all_mods = set(PKG_ROOT.rglob("*.py"))
    unreachable = sorted(str(p.relative_to(PKG_ROOT)) for p in (all_mods - reached))
    assert not unreachable, f"unreachable production modules: {unreachable}"


def test_all_machine_modules_used_by_engine() -> None:
    """Every machine/*.py law module must be transitively imported by ir/, cost/, or search/."""
    engine_roots = [p for pkg in ("ir", "cost", "search") for p in (PKG_ROOT / pkg).rglob("*.py")]
    blocked = frozenset(
        {
            PKG_ROOT / "__init__.py",
            PKG_ROOT / "api.py",
            PKG_ROOT / "cli.py",
            PKG_ROOT / "machine" / "__init__.py",
        }
    )
    reached = walk_imports(engine_roots, blocked=blocked)
    exempt = frozenset({"__init__.py", "spec.py", "uncertainty.py"})
    machine_mods = {p for p in (PKG_ROOT / "machine").glob("*.py") if p.name not in exempt}
    unused = sorted(str(p.relative_to(PKG_ROOT)) for p in (machine_mods - reached))
    assert not unused, f"dead-in-prod machine modules (not used by ir/cost/search): {unused}"
