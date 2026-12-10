# furiosa-opt-scheduler

Pre-compile schedule search, independent proof certification, and silicon latency attribution for FuriosaAI RNGD kernels.

## Overview and rationale

Heuristic kernel search over an uncalibrated cost model conflates searcher bugs, compiler lowering leaks, missing hardware laws, and profiler artifacts whenever predicted and measured latency disagree.
`furiosa-opt-scheduler` separates mathematical optimality from empirical hardware fidelity by implementing the certifying cost loop documented in [`docs/design/scheduler.md`](../../docs/design/scheduler.md).

| Idea | Role |
| --- | --- |
| Certifying solver and TCB verifier | Pairs every chosen schedule with an independently checked proof of primal legality, `(+φ, -φ)` dual cancellation, complete branch-and-bound leaf cover, and pruning dominance. |
| Nested deductive and empirical loop | Parameterizes inner optimality proofs by outer machine laws so silicon recalibration tightens `T_silicon(x*) <= T_silicon(x_opt) + 2δ` without breaking proofs. |
| Three-boundary attribution and observability | Telescopes gaps across vISA, RLIR, and silicon (`L -> U_visa -> T_rlir -> T_image`) while gating verdicts on `lost_hits`, `probe_overhead`, `blind_spot`, `cluster_skew`, `host_gap`, and ABBA noise. |
| Reference-mapping inclusion | Translates legal reference mappings into the unified cut space before pruning so coverage gaps fail explicitly instead of requiring external harvesting. |
| Bidirectional `@generated`, `ScheduleIr` JSON, and CEGIS `refine` | Emits editable `@generated` configs, strict Pydantic v2 `ScheduleIr` JSON schedules (with `furiosa-opt-core` JSON-to-Rust CLI bridge), and real contraction tables while classifying manual edits into four exhaustive verdicts (`Over-constrained`, `Missing coverage`, `Cost-model misrank`, `Already optimal`). |
| Phase diagnosis and empirical admission (`diagnose`, `admit`) | Enforces Amdahl headroom bounds across execution phases and gates law changes against span, window, and pairwise silicon ranking corpora. |

Read [Scheduler principles](../../docs/design/scheduler.md) for the full formal equations, fault-isolation routing, and rejected alternatives.

## Component ownership tree

The package is organized as an eight-layer downward directed acyclic graph (DAG) enforced by AST tests (`tests/cpu/test_architecture.py`), where no lower layer imports an upper layer:

```text
furiosa_opt_scheduler/
├── machine/        # Layer 1: hardware spec, uncertainty bands, and physics laws (spec, uncertainty, laws, link_laws, engine_laws, kernel_laws, moe_laws, contention_laws)
├── ir/             # Layer 2: frozen IR, DagPoset, --dump-visa parser, hazard-checked VISA transform, RLIR/trace parsers
├── cost/           # Layer 3: EngineClock monoid, contention timeline, Interval semiring, attribution, phase diagnose, and corpus ratchet
├── search/
│   ├── space/      # Layer 4: 7-path translayout algebra, six-axis search vars, ParetoFrontier, dominance, and op cut spaces
│   ├── proof/      # Layer 5: independent TCB checker (cert, replay, bound, interval, dual, liveness, verify, waits; zero solver/ortools imports)
│   ├── solver/     # Layer 6: two-stage OR-Tools CP-SAT MM-RCPSP solver (cpsat_flow, cpsat, polish, solve, multicell)
│   └── codegen/    # Layer 7: Pydantic v2 ScheduleIr JSON + core CLI bridge (schedule_ir), contraction tables, @generated configs, and CEGIS refine
├── api.py          # Layer 8: pure functional Python API over frozen value types
└── cli.py          # Layer 8: eight-verb Cyclopts CLI entrypoint (with cli_gates.py)
```

| Layer | Owns | Depends on |
| --- | --- | --- |
| 1. `machine/` | Hardware `spec`, uncertainty bands, and compute/memory/link/contention `laws` | Standard library, `numpy`, `pydantic` |
| 2. `ir/` | Frozen `program` IR, `DagPoset`, `--dump-visa` parser, `visa_transform`, RLIR/trace parsers | `machine/`, `networkx`, `pydantic` |
| 3. `cost/` | `EngineClock` monoid, overlap/contention `timeline`, `attribute`, `diagnose`, `ratchet` | `machine/`, `ir/` |
| 4. `search/space/` | 7-path `translayout` algebra, six-axis `search_vars`, `ParetoFrontier`, dominance, op cuts | Layers 1 to 3 |
| 5. `search/proof/` | Independent TCB `replay`, `bound` (with `Fold` fixed-point), `liveness`, `dual`, `verify`, `waits` | Layers 1 to 4, `pydantic` (zero `solver`/`ortools`) |
| 6. `search/solver/` | Two-stage OR-Tools CP-SAT MM-RCPSP (`cpsat_flow`, `cpsat`), `polish`, `solve`, `multicell` | Layers 1 to 5, `ortools` |
| 7. `search/codegen/` | `ScheduleIr` JSON schema + `furiosa-opt-core` CLI bridge, contraction tables, CEGIS `refine` | Layers 1 to 5, `pydantic` |
| 8. `api.py`, `cli.py` | Public functional pipeline and eight-verb Cyclopts CLI dispatch | Layers 1 to 7, `cyclopts`, `pydantic` |

Strict TCB isolation enforces zero imports from `search/solver/` and zero `ortools` imports inside `search/proof/`, guaranteeing that certificate validation shares no search heuristics or external solver state with the solver.

## Install and plugin discovery

Install the standalone package with its runtime dependencies (`numpy`, `zstandard`, `networkx`, `ortools`, `pydantic`, and `cyclopts`):

```bash
uv pip install -e ./tools/furiosa-opt-scheduler
```

Include optional test-time and SMT verification dependencies (`pytest` and `z3-solver`):

```bash
uv pip install -e "./tools/furiosa-opt-scheduler[dev]"
```

Installing exposes both `furiosa-opt-scheduler` and `furiosa-opt-schedule` on `PATH`.
That enables `kubectl`-style subcommand discovery through `cargo furiosa-opt schedule <verb>` with zero Python dependency in the compiler toolchain.

## Functional API and CLI

The package exposes one pure pipeline over immutable `@dataclass(frozen=True, slots=True)` value types (`Source`, `SearchSpec`, `Program`, `Solution`, `Verdict`, `Attribution`, `Refinement`) and strict Pydantic v2 boundary schemas (`ScheduleIr`).
Boundary parsers validate external files (`--dump-visa` JSON, `seq-ssa/1` JSON, RLIR structure, and profiler traces) once into typed values, and every verb composes as a side-effect-free transformation (`transform_visa`, `parse_schedule_json`, and `emit_rust_via_core_cli` are also exposed directly on `api`):

```text
Source -> Program -> estimate  -> latency breakdown and wall audit
                  -> bound     -> certified lower floor (L)
                  -> solve     -> Solution (certificate, ScheduleIr JSON, contraction table, VISA transform)
                  -> verify    -> Verdict  (L > U | L == U | L < U | invalid)
                  -> attribute -> Attribution (vISA -> RLIR -> Image telemetry)
                  -> refine    -> Refinement  (4-way CEGIS counterexample verdict)
                  -> diagnose  -> phase diagnosis and Amdahl headroom gate
                  -> admit     -> empirical corpus ratchet and ranking gate
```

| Verb | Primary inputs | Primary output | Purpose |
| --- | --- | --- | --- |
| `estimate` | `Program` (`--dump-visa`, `seq-ssa/1`, or RLIR) | Cost breakdown and wall audit | Price a schedule or lowered RLIR structure under machine laws. |
| `bound` | `Program` | Certified lower bound (`L`) | Compute the resource and dual floor plus bottleneck headroom. |
| `solve` | `Program`, `SearchSpec` | `Solution` | Search mapping and issue order; `--emit-schedule`, `--emit-contractions`, `--emit-visa`, `--emit-rust`, `--emit-cert`, and `--exact` write artifacts and exact bounds. |
| `verify` | `Program`, `Solution` | `Verdict` | Independently check primal legality, dual cancellation, leaf cover, and wait-elision safety. |
| `attribute` | vISA, RLIR, profiler trace | `Attribution` | Decompose latency across all three boundaries inside the profiler observability envelope. |
| `refine` | Baseline and edited `@generated` config | `Refinement` | Classify a winning local edit into one of the four exhaustive CEGIS verdicts. |
| `diagnose` | Phase latency report JSON | Gate verdict (exit `0` or `2`) | Decompose phase gaps and enforce Amdahl headroom bounds across execution phases. |
| `admit` | Corpus measurements and ranking pairs JSON | Gate verdict (exit `0` or `2`) | Gate hardware law changes against span, window, and pairwise silicon ranking checks. |

## Testing and runtime guarantees

Verification follows [Testing principles](../../docs/design/testing.md): every contract lives at the lowest observable host boundary with no accelerator required.

- **Host-only contract suite (`tests/cpu/`):** tests architectural invariants (layer DAG, TCB isolation, pure-LOC ceiling), certificate soundness and tamper rejection, multi-path `translayout` offload, CP-SAT exactness against exhaustive oracles, reference-mapping inclusion, profiler observability gating, and bidirectional `refine` classification on zero-chip CPU runners.
- **Isolated TCB runtime verification:** certificate verification and wait-elision dependency-reachability validation live under `search/proof/` with zero `search/solver/` and zero `ortools` imports, running independently of the CP-SAT search engine.
- **Optional test-time SMT proofs:** `z3-solver` lives strictly in `[project.optional-dependencies].dev` to prove integer cut bijections and cross-check wait-elision reachability during testing without adding runtime overhead or packaging weight.

Run the suite with:

```bash
uv run --project tools/furiosa-opt-scheduler --extra dev pytest tools/furiosa-opt-scheduler/tests
```
