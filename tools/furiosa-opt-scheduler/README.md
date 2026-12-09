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
| Bidirectional `@generated` and CEGIS `refine` | Emits editable `@generated` mapping configs and classifies winning manual edits into four exhaustive verdicts (`Over-constrained`, `Missing coverage`, `Cost-model misrank`, `Already optimal`). |

Read [Scheduler principles](../../docs/design/scheduler.md) for the full formal equations, fault-isolation routing, and rejected alternatives.

## Component ownership tree

The package is organized as an eight-layer downward directed acyclic graph (DAG) enforced by AST tests (`tests/cpu/test_architecture.py`), where no lower layer imports an upper layer:

```text
furiosa_opt_scheduler/
├── machine/        # Layer 1: hardware spec and physics laws (spec, laws, link_laws, engine_laws)
├── ir/             # Layer 2: frozen IR, networkx DagPoset, unrolling, and parsers (program, dag, unroll, ssa, visa, rlir, trace)
├── cost/           # Layer 3: EngineClock monoid, timeline, Interval semiring, and cancellation-free attribution (clock, timeline, interval, refute, attribute)
├── search/
│   ├── space/      # Layer 4: multi-path translayout algebra, ParetoFrontier, dominance, and op cut spaces
│   ├── proof/      # Layer 5: independent TCB checker (cert, replay, bound, interval, dual, verify, waits; zero solver/ortools imports)
│   ├── solver/     # Layer 6: two-stage OR-Tools CP-SAT MM-RCPSP solver (cpsat_flow, cpsat, polish, solve, multicell)
│   └── codegen/    # Layer 7: editable @generated config emission and 4-way CEGIS refinement (emit, refine)
├── api.py          # Layer 8: pure functional Python API over frozen value types
└── cli.py          # Layer 8: six-verb CLI entrypoint
```

| Layer | Owns | Depends on |
| --- | --- | --- |
| 1. `machine/` | Hardware `spec` and engine/link physics `laws` | Standard library, `numpy` |
| 2. `ir/` | Frozen `program` IR, `networkx` `DagPoset`, `unroll`, and boundary parsers | `machine/`, `networkx` |
| 3. `cost/` | `EngineClock` monoid, overlap `timeline`, SRAM liveness, and `attribute` envelope | `machine/`, `ir/` |
| 4. `search/space/` | 6-path `translayout` algebra, `ParetoFrontier`, dominance, and op cut generators | Layers 1 to 3 |
| 5. `search/proof/` | Independent TCB `replay`, `bound` (with exact `Fold` fixed-point), `dual`, `verify`, `waits` | Layers 1 to 4 (zero `solver`/`ortools`) |
| 6. `search/solver/` | Two-stage OR-Tools CP-SAT MM-RCPSP (`cpsat_flow`, `cpsat`), `polish`, `solve`, `multicell` | Layers 1 to 5, `ortools` |
| 7. `search/codegen/` | Editable `@generated` Rust config `emit` and 4-way CEGIS `refine` | Layers 1 to 5 |
| 8. `api.py`, `cli.py` | Public functional pipeline and CLI verb dispatch | Layers 1 to 7 |

Strict TCB isolation enforces zero imports from `search/solver/` and zero `ortools` imports inside `search/proof/`, guaranteeing that certificate validation shares no search heuristics or external solver state with the solver.

## Install and plugin discovery

Install the standalone package with its runtime dependencies (`numpy`, `zstandard`, `networkx`, and `ortools`):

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

The package exposes one pure pipeline over immutable `@dataclass(frozen=True)` value types: `Source`, `SearchSpec`, `Program`, `Solution`, `Verdict`, `Attribution`, and `Refinement`.
Boundary parsers validate external files once into a `Program`, and every verb composes as a side-effect-free transformation:

```text
Source -> Program -> estimate  -> latency breakdown and wall audit
                  -> bound     -> certified lower floor (L)
                  -> solve     -> Solution (schedule, certificate, @generated config)
                  -> verify    -> Verdict  (L > U | L == U | L < U | invalid)
                  -> attribute -> Attribution (vISA -> RLIR -> Image telemetry)
                  -> refine    -> Refinement  (4-way CEGIS counterexample verdict)
```

| Verb | Primary inputs | Primary output | Purpose |
| --- | --- | --- | --- |
| `estimate` | `Program` (vISA or RLIR) | Cost breakdown and wall audit | Price a schedule or lowered RLIR structure under machine laws. |
| `bound` | `Program` | Certified lower bound (`L`) | Compute the resource and dual floor plus bottleneck headroom. |
| `solve` | `Program`, `SearchSpec` | `Solution` | Search mapping and issue order, emitting a certificate and editable `@generated` config. |
| `verify` | `Program`, `Solution` | `Verdict` | Independently check primal legality, dual cancellation, leaf cover, and wait-elision safety. |
| `attribute` | vISA, RLIR, profiler trace | `Attribution` | Decompose latency across all three boundaries inside the profiler observability envelope. |
| `refine` | Baseline and edited `@generated` config | `Refinement` | Classify a winning local edit into one of the four exhaustive CEGIS verdicts. |

## Testing and runtime guarantees

Verification follows [Testing principles](../../docs/design/testing.md): every contract lives at the lowest observable host boundary with no accelerator required.

- **Host-only contract suite (`tests/cpu/`):** tests architectural invariants (layer DAG, TCB isolation, pure-LOC ceiling), certificate soundness and tamper rejection, multi-path `translayout` offload, CP-SAT exactness against exhaustive oracles, reference-mapping inclusion, profiler observability gating, and bidirectional `refine` classification on zero-chip CPU runners.
- **Isolated TCB runtime verification:** certificate verification and wait-elision dependency-reachability validation live under `search/proof/` with zero `search/solver/` and zero `ortools` imports, running independently of the CP-SAT search engine.
- **Optional test-time SMT proofs:** `z3-solver` lives strictly in `[project.optional-dependencies].dev` to prove integer cut bijections and cross-check wait-elision reachability during testing without adding runtime overhead or packaging weight.

Run the suite with:

```bash
uv run --project tools/furiosa-opt-scheduler --extra dev pytest tools/furiosa-opt-scheduler/tests
```
