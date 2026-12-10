# Scheduler principles

An accelerator kernel scheduler selects tensor layout, tiling, memory residency, and issue order from a combinatorial space while targeting physical silicon whose bottlenecks surface as new workloads run.
Heuristic search over an uncalibrated cost model conflates four independent faults whenever predicted and measured latency disagree: a searcher or pruning bug, an unmodeled lowering pass, a missing hardware law, or a profiler artifact.
This repository separates mathematical optimality from empirical hardware fidelity through a certifying cost loop, implemented in [`tools/furiosa-opt-scheduler/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/pyproject.toml) (see its [`README.md`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/README.md) for component layout and CLI usage, and [Architecture](architecture.md) for how schedules fit the model stack).

| Principle | Question | Mechanism |
| --- | --- | --- |
| 1. Nested loop | How do optimality proofs survive law updates? | Deductive inner search parameterized by empirical outer laws |
| 2. Certifying search | Is the chosen schedule optimal in the model? | Independent checker verifies primal legality, dual bounds, and leaf cover |
| 3. Reference inclusion | Does the candidate space miss known mappings? | Reference mappings translate into the unified cut space before pruning |
| 4. Three-boundary attribution | Which stage caused a latency gap? | Telescoping identity across vISA, RLIR, and silicon under an observability envelope |
| 5. Bidirectional codegen | How do manual silicon wins improve future models? | 3-pass tagless-final `Schedule` compiler over `(Mapping, Method, Order)`, `Trace(emit(ast)) == ast` bijection check, editable `@generated` configs, and CEGIS `refine` |
| 6. Protocol boundary | How does the scheduler stay decoupled from the compiler? | Real `--dump-visa` JSON input, hazard-checked VISA transform, RLIR/trace artifacts, and `PATH` plugin discovery |
| 7. Verification by layer | Which proof technique owns each trust boundary? | Zero-dependency runtime TCB checks, `diagnose`/`admit` gates, test-time SMT and oracles, silicon ABBA ledgers |

Every run isolates at most one faulty component so fixes compound across workloads.

## Rejected alternatives

| Alternative | Why it is rejected |
| --- | --- |
| Heuristic search without a certificate | Cannot distinguish an optimal schedule from a missed mapping or a pruning bug, inviting endless tuning near a floor. |
| Additive-cost exact solvers | Certify optimality only over sums of isolated operator and layout costs, ignoring multi-engine overlap, cross-engine contention, and loop residency invariants. |
| End-to-end mechanized compiler proofs | Machine-proving every pass and cost rule breaks on each hardware discovery while remaining blind to whether assumed numbers match silicon. |
| Treating profiler traces as ground truth | Ring-buffer drops, probe perturbation, blind spots, and launch jitter masquerade as estimator errors or floor contradictions. |

## 1. Nested loop

The architecture nests a deductive inner layer inside an empirical outer layer so empirical law updates never invalidate optimality proofs.

```text
Outer layer (empirical falsification: evolves with silicon measurements)
  Measure silicon -> attribute gaps across vISA / RLIR / Image -> update machine laws -> shrink error δ
  Guarantee: | T_silicon(x) - Cost(x) | <= δ  (within the profiler observability envelope)

  Inner layer (deductive certification: invariant to numeric law changes)
    Input: any cost model satisfying non-negativity, monotonicity, and engine-floor axioms
    Output: legal schedule x* + proof certificate showing Cost(x*) <= Cost(x) for all legal x
    Guarantee: verified by a small independent checker sharing no search logic with the solver
```

The inner layer treats numeric hardware parameters as inputs rather than fixed axioms.
Recalibrating bandwidths or adding a contention penalty leaves the inner proof machinery intact.
Combining both layers bounds real silicon suboptimality directly:

```text
T_silicon(x*) <= T_silicon(x_opt) + 2δ
```

Shrinking empirical error `δ` therefore drives every certified schedule toward the physical silicon floor.

### Interval physics semiring

Point-valued law error can mask opposite-sign errors across compute, memory, switch, and collective engines.
To eliminate cancellation across primitives, `Machine` carries calibrated relative uncertainty bands per hardware subsystem (`mac`, `dma`, `collective`, and `switch`) and expands into a monotone endpoint pair `Machine.interval_pair() -> (Machine.lo, Machine.hi)`.
Under the nonnegative max-plus semiring `Interval(lo, hi)` (closed under `add`, `max_with`, and nonnegative `scale`), evaluating the independent TCB timeline lower bound under `Machine.lo` and replaying the certified schedule `x*` under `Machine.hi` yields an end-to-end silicon enclosure:

```text
L_phys(Machine.lo) <= min_x T_silicon(x) <= T_silicon(x*) <= U_phys(Machine.hi)
```

Because five-engine overlap replay is max-plus monotone in step durations, every physical law holding inside `[Machine.lo, Machine.hi]` preserves this enclosure without allowing opposite-sign errors to cancel.

## 2. Certifying search

A certifying solver pairs each chosen schedule with a compact certificate checked by an independent verifier whose trusted computing base (TCB) shares no search logic with the solver.

### What the certificate proves

The checker validates three claims using elementary arithmetic without running combinatorial search:

1. **Primal upper bound (`U`):** checks every hardware constraint independently (per-slice SRAM page ceiling, register-file capacity, multi-path `translayout` legality on `edge_bridges`, and cross-layer loop residency invariants) and evaluates the multi-engine overlap makespan.
2. **Dual and timeline lower bound (`L`):** verifies `(+φ, -φ)` engine dual projections, critical-path potentials, and the DAG-order timeline lower bound minimized across all legal `translayout` modes (accelerated by exact translation-invariant `Fold` fixed-point detection).
   When certificates include branch-and-bound leaf partitions, the checker verifies 100% space coverage with zero missing branches and checks that every pruned or evaluated leaf meets the claimed lower bound.
3. **Pruning dominance witnesses:** every candidate discarded before global search carries a witness pointing to a retained candidate with identical boundary cuts that is no worse on every engine and memory metric.

### Inner verdict rules

| Condition | Verdict | Meaning |
| --- | --- | --- |
| `L > U` | Contradiction | Defect in a lower-bound projection, pruning witness, or checker; halt and fix immediately. |
| `L == U` (legal primal, complete cover) | Proven optimal | Zero search error remains in the modeled space; any silicon discrepancy lies outside the solver. |
| `L < U` (legal primal, complete cover) | Valid gap | Model optimum lies inside `[L, U]`; search hit its budget or the overlap relaxation is loose. |
| Illegal primal, non-cancelling dual, or incomplete cover | Invalid certificate | Solver output is rejected regardless of reported latency. |

## 3. Reference inclusion

Optimality inside a narrow candidate space misses faster schedules outside it.
Rather than compiling with an external reference compiler solely to harvest mappings, coverage is enforced as an inclusion contract.
Every legal mapping emitted by a reference compiler must translate into the unified tensor-cut representation and appear inside the unpruned candidate space.
Any mapping that fails translation or inclusion identifies a concrete coverage gap (such as non-dividing tail tiles, higher-rank contractions, multi-chip reduction topologies, or layout inheritance) instead of an unattributed search miss.

## 4. Three-boundary attribution

Compiled kernels cross three observable boundaries: pre-lowering schedule (vISA), lowered instruction stream (RLIR), and device execution (Image).
Comparing only endpoints conflates compiler lowering overhead, hardware physics, and profiler artifacts.
Attribution enforces one telescoping identity across adjacent boundaries (`L -> U_visa -> T_rlir -> T_image`):

```text
T_image
  =   L                              (certified model floor)
    + (U_visa - L)                   (schedule headroom)
    + W_wall                         (known compiler lowering walls)
    + (T_rlir - U_visa - W_wall)     (lowering leak across vISA -> RLIR)
    + (T_image - T_rlir)             (hardware law miss across RLIR -> Image)
```

Because `U_visa`, `W_wall`, and `T_rlir` use the same machine laws, physical-law error cancels across the vISA-to-RLIR boundary and isolates compiler regressions before any silicon run.
Conversely, `T_rlir` and `T_image` share the exact lowered instruction stream, isolating hardware-law error from compiler lowering.

### Profiler observability envelope

Hardware profilers are imperfect instruments, so raw traces cannot be treated as exact timings.
Every silicon attribution is gated by an explicit observability envelope:

| Profiler limit | Failure mode if unmodeled | Explicit checker representation |
| --- | --- | --- |
| Ring-buffer drops | Missing spans understate sums and hide stalls | Non-zero `lost_hits` marks the trace untrusted and blocks law updates or floor contradictions. |
| Probe perturbation | Per-command tracing inflates latency or shifts DMA overlap | Separates `probe_overhead = T_traced - T_untraced`; verdicts use untraced task time while traces guide breakdown. |
| Unobserved blind spots | Rolled loops, hidden DMA FIFO stalls, and firmware waits vanish between spans | Reports `blind_spot = T_task - union(visible_spans)` so hidden latency is not blamed on visible operators. |
| Clock origin and host skew | Per-cluster origin subtraction hides launch skew and host queuing | Separates `cluster_skew` and `host_gap = T_wall - T_task` from on-device execution latency. |
| Run-to-run jitter | Small deltas fall inside thermal or scheduling noise | Bounds noise with mirrored ABBA drift (`max(|A1 - A0|, |B1 - B0|)`); deltas inside noise stay unresolved. |

### Cancellation-free refutation

Aggregate whole-step error hides opposing sub-step misses, and raw hardware spans include queue wait time (`span = wait + exec`).
Three explicit interval checks enforce cancellation-free falsification on silicon evidence:

| Check | Input | Sound rule | Refutation signal |
| --- | --- | --- | --- |
| Per-window (`WindowCheck`) | Disjoint barrier-delimited windows `W_1..W_P` | Verify `lo - noise <= measured <= hi + noise` on every window independently and report non-cancelling L1 residual and WAPE. | `LOWER_LAW_REFUTED` or `UPPER_LAW_REFUTED` on any failing window |
| Wait-free span (`SpanCheck`) | Hardware span `span_us` and `wait_free` flag | Always enforce `lo - noise <= span_us`; enforce `span_us <= hi + noise` only when `wait_free=True`. | `LOWER_LAW_REFUTED`, or `UPPER_LAW_REFUTED` when wait-free |
| ABBA delta (`DifferentialCheck`) | Uninstrumented ABBA delta, noise, and `cand.diff(base)` | Verify `delta_lo - noise <= delta_silicon <= delta_hi + noise` over the exact signed differential interval. | `DELTA_REFUTED` |

### Fault isolation

Combining inner certification, three-boundary attribution, and the observability envelope routes every discrepancy to a single owner:

| Signal | Faulty component | Corrective action |
| --- | --- | --- |
| `L > U`, invalid certificate, or wide `L < U` gap | Certifying solver | Repair the lower-bound projection, dominance witness, or branch ordering, and add a tamper regression test. |
| Reference mapping fails inclusion check | Candidate space | Add the missing tensor-cut, fusion, collective topology, or multi-cell form. |
| Lowering leak exceeds tolerance | Compiler or wall detector | Reduce to a minimal reproduction and fix lowering, or add a known wall detector. |
| `T_image < L` or hardware law miss exceeds tolerance | Machine laws | Diagnose on silicon, repair the pessimistic or missing law, and tighten `L`, `U_visa`, and `T_rlir` together. |
| Untrusted trace, large `blind_spot`, or large `probe_overhead` | Profiler | Fix drop rate, instrument the blind-spot phase, or cut probe overhead at the flagged site. |

## 5. Bidirectional codegen

One-way code generation fails whenever silicon discoveries outrun the current cost model.
Read-only artifacts marked "do not edit" force engineers either to block on a generator upgrade or to fork the output into manual code whose lessons never return to the solver.
The scheduler therefore emits editable `@generated` mapping configurations paired with a counterexample-guided inductive synthesis (CEGIS) `refine` feedback loop.

Four mechanisms turn every local silicon win into a permanent generator upgrade:

1. **Generation versus edit asymmetry:** searching a globally legal mapping across tile rows, buffering, stationarity, residency, and cross-operator bridges is combinatorial, whereas editing one emitted constant to test a silicon hypothesis takes seconds.
   Editable `@generated` configurations, real `specialize/contraction/generated.rs` tables, and tagless-final Rust `Schedule` functions let the solver carry the global search burden while preserving fast local experiments.
2. **Three-pass tagless-final `Schedule` compiler and bijection proof:** schedules compile through three pure passes over `(Mapping, Method, Order)`: (a) lowering `Program` and chosen `CutCandidate`s into a four-constructor AST (`RunStmt`, `ConvertStmt`, `EachStmt`, `ScheduleBlock`) inserting `ConvertStmt` only on mismatched mapping edges, (b) SSA and hardware-bound typechecking (`sram_pages <= 16`, `cluster * pe * slice_factor <= 512`, no `Transfer::Noop` on mismatch), and (c) pure pretty-printing to a polymorphic `pub fn <name><S: Schedule>(...)` function.
   Single-source-of-truth schema parity (`verify_rust_schema`) verifies exact 1:1 agreement with the Rust algebra schema, and `verify_trace_bijection` proves structural AST isomorphism `Trace(emit(ast)) == ast` with zero regex parsing.
3. **CEGIS counterexample classification through `refine`:** when a human or agent edits an emitted configuration and beats the generated schedule on silicon, `refine` parses the edit and classifies why the solver did not emit it into one of four exhaustive verdicts.
4. **Compounding cross-model learning:** each counterexample upgrades a model-independent guard, candidate family, or engine law rather than patching one kernel in place, so a discovery on one workload upgrades every model compiled afterward.
5. **Tracked escape hatch:** allowing direct edits inside `@generated` artifacts keeps silicon experiments on the tracked feedback path instead of in unmaintained forks.
   Once the counterexample upgrades the generator, regeneration reproduces the win automatically and retires the local edit.

### Counterexample verdicts

| `refine` verdict | Condition on edited mapping | Generator upgrade |
| --- | --- | --- |
| Over-constrained | Violates a modeled capacity or liveness guard despite winning on silicon | Relax or recalibrate the violated hardware guard. |
| Missing coverage | Satisfies every guard, yet falls outside the generated candidate space | Extend the candidate generator at the reported hierarchy level. |
| Cost-model misrank | Lies inside the candidate space, yet receives a higher modeled latency than the generated choice | Recalibrate the flagged engine law against silicon. |
| Already optimal | Legal, covered, and matches or improves modeled latency | No generator defect; adopt or retain the equivalent plan. |

## 6. Protocol boundary

The scheduler package at [`tools/furiosa-opt-scheduler/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/pyproject.toml) stays decoupled from the compiler through three versioned data artifacts and `PATH`-based plugin discovery, adding zero Python dependency to the compiler toolchain.

| Artifact | Producer | Consumed by | Carries |
| --- | --- | --- | --- |
| Compiler `--dump-visa` or `seq-ssa/1` JSON | Compiler front-end or schedule IR | Estimator, solver, verifier, VISA transformer | Functions, mappings, tensor ops, control flow, loop hints (lossless hazard-checked reorder and loop-hint emit via `--emit-visa`) |
| Post-lowering RLIR structure | Compiler lowering stage | Wall auditor, RLIR estimator, attributor | Lowered commands, DMA/compute engines, synchronization edges |
| Profiler trace | Device runtime profiler | Trace parser, observability gate, attributor | Per-cluster spans, task wall times, lost-hit counters |

Installing the standalone package places `furiosa-opt-schedule` on `PATH`, enabling `kubectl`-style subcommand discovery via `cargo furiosa-opt schedule` without embedding or linking a Python interpreter in the compiler.
See [`tools/furiosa-opt-scheduler/README.md`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/README.md) for the eight-layer package ownership tree, functional API, and eight-verb CLI (including `diagnose` phase-headroom and `admit` corpus-ratchet gates).

## 7. Verification by layer

Each proof technique matches one trust boundary and keeps the TCB isolated from the CP-SAT search engine (see [Testing principles](testing.md) for repository-wide verification rules):

| Layer | Technique | Dependencies | Catches |
| --- | --- | --- | --- |
| Runtime search verification | Independent TCB certificate and liveness checker (`search/proof/`) | Zero solver / `ortools` imports | Illegal primals, SRAM/code-budget overflows, non-cancelling duals, incomplete leaf covers, bad dominance witnesses |
| Codegen bijection check | Rust schema parity and `Trace(emit(ast)) == ast` verifier (`search/codegen/bijection.py`) | Standard library only | Enum/field drift against Rust algebra and any AST mismatch after tagless-final emission |
| Phase and corpus gates | CLI `diagnose` and `admit` gates (`cost/diagnose.py`, `cost/ratchet.py`) | Standard library only | Unattributed Amdahl phase gaps, window/span refutations, and pairwise silicon ranking flips |
| Runtime lowering audit | Dependency-reachability wait-elision checker (`DagPoset`) | `networkx` only (zero external solvers) | Wait-elision passes that break happens-before ordering over overlapping address intervals |
| Test-time algebra | Satisfiability modulo theories (SMT) checks | Optional test-only dependency | Broken integer-division or modulo cut bijections; cross-checks reachability validator |
| Test-time pruning | Unpruned exhaustive oracle | CPU test suite only | Unsound pruning on small multi-port and non-dividing shapes |
| Empirical hardware | Silicon ABBA calibration ledger | Real accelerator runs | Wrong or pessimistic machine laws that deductive proofs cannot detect |

Interactive theorem provers (such as Lean) remain reserved for small, settled algebraic kernels (such as cut bijection and overlap monotonicity) once the cut representation stabilizes, avoiding proof-maintenance churn during active hardware discovery.
