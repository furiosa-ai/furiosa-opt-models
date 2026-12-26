from __future__ import annotations

import ast
import os
import subprocess
import sys

from test_architecture import PIPELINE_LAYERS, PKG_DIR, ROOT, package_files, parse_ast


def test_checker_isolation() -> None:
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


def test_independent_checker() -> None:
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
