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

The package is organized as a five-layer downward directed acyclic graph (DAG) where no lower layer imports an upper layer:

```text
furiosa_opt_scheduler/
├── machine/        # Layer 1: hardware spec and physics laws (spec, laws)
├── ir/             # Layer 2: parsed boundary representations (program, ssa, visa, rlir, trace)
├── cost/           # Layer 3: multi-engine overlap pricing and attribution (timeline, attribute)
├── search/         # Layer 4: candidate generation, solving, verification, and codegen
│   ├── space/      #   FetchTopology bridges, pointwise dominance, contraction & op cut spaces
│   ├── solver/     #   certifying search (dual, bnb, hier, multicell)
│   ├── proof/      #   independent TCB checker (cert, replay, verify, waits; zero solver imports)
│   └── codegen/    #   editable @generated config emission and 4-way CEGIS refinement (emit, refine)
├── api.py          # Layer 5: pure functional Python API over frozen value types
└── cli.py          # Layer 5: six-verb CLI entrypoint
```

| Layer | Owns | Depends on |
| --- | --- | --- |
| 1. `machine/` | Hardware `spec` and engine physics `laws` | Standard library, `numpy` |
| 2. `ir/` | Frozen `program` IR and boundary parsers for `ssa`, `visa`, `rlir`, and `trace` | `machine/` |
| 3. `cost/` | Overlap `timeline`, SRAM liveness, and three-boundary `attribute` envelope | `machine/`, `ir/` |
| 4. `search/` | `space`, `solver`, isolated `proof` TCB, and bidirectional `codegen` | `machine/`, `ir/`, `cost/` |
| 5. `api.py`, `cli.py` | Public functional pipeline and CLI verb dispatch | Layers 1 to 4 |

Strict TCB isolation enforces zero imports from `search/solver/` inside `search/proof/`, guaranteeing that certificate validation shares no search heuristics or pruning logic with the solver.

## Install and plugin discovery

Install the standalone package with its minimal runtime dependencies (`numpy` and `zstandard` only):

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

- **Host-only contract suite (`tests/cpu/`):** tests certificate soundness and tamper rejection, unpruned exhaustive small-shape oracles, reference-mapping inclusion, profiler observability gating, and bidirectional `refine` classification on zero-chip CPU runners.
- **Zero-dependency runtime verification:** production execution requires only `numpy` and `zstandard`; both the certificate checker and the wait-elision dependency-reachability validator run in milliseconds with zero external solver dependencies.
- **Optional test-time SMT proofs:** `z3-solver` lives strictly in `[project.optional-dependencies].dev` to prove integer cut bijections and cross-check wait-elision reachability during testing without adding runtime overhead or packaging weight.

Run the suite with:

```bash
uv run --project tools/furiosa-opt-scheduler --extra dev pytest tools/furiosa-opt-scheduler/tests
```
