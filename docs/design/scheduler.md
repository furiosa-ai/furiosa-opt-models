# Scheduler

How `furiosa-opt-scheduler` searches for RNGD model schedules, proves legality against physical bounds, and attributes slowdowns to one owner.
For the package layout, installation, and CLI, see the [scheduler README](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/README.md); for verification principles, see [Testing principles](testing.md).

Every iteration answers three questions:

| Question | Answered by | Mechanism |
| --- | --- | --- |
| How much room remains? | Bounds and floor ladder | Compare device time $T$, primal bound $U$, dual bound $L$, and physical floors $F_0 \le \dots \le F_4 \le U$ |
| What binds the schedule? | Layer attribution | Separate hardware physics (`Machine`), compiler debt (`Compiler`), and unmodeled stage residuals (`refine`) |
| What changes next? | Editable Rust and counterfactuals | Edit `forward<S>`, relax individual `Law` pools, or calibrate parameters through the CLI |

## 1. Two loops

The scheduler runs counterexample-guided inductive synthesis (**CEGIS**) [[Solar-Lezama 2006](#references)] across two nested loops.

![Dual-loop CEGIS architecture: the automatic inner loop runs Quote, solve + verify, and forward<S>; Eval compiles through VisaIr and RlIr to RNGD Device; refine collects all three stages, feeds automatic parameter fits back to solve + verify, and routes unresolved gaps through Structural fix back into the outer loop.](../assets/scheduler-loop-light.svg#only-light)
![Dual-loop CEGIS architecture: the automatic inner loop runs Quote, solve + verify, and forward<S>; Eval compiles through VisaIr and RlIr to RNGD Device; refine collects all three stages, feeds automatic parameter fits back to solve + verify, and routes unresolved gaps through Structural fix back into the outer loop.](../assets/scheduler-loop-dark.svg#only-dark)

- **Inner loop (automatic):** `solve` searches legal schedules, `verify` checks the witness, `render` writes Rust `forward<S>`, and `fit` keeps `Machine` rates calibrated within physical ceilings.
- **Outer loop (structural):** when fitting and re-searching still leave a gap against measured device time, `analyze` and `refine` isolate one owner — a missing hardware law, compiler debt, an expanded leaf op, or a missing schedule axis — or return `Ambiguous` with a discriminating experiment.

## 2. Four stages and error bounds

A model crosses four transitions from Rust schedule to device execution.
Stage 1 optimizes the modeled problem and returns a primal upper bound $U$ and dual lower bound $L$, leaving solver gap $g = U - L$.
Stages 2–4 measure modeling fidelity across lowering and execution; each stage $k \in \{2, 3, 4\}$ records a signed residual $r_k = \text{Observed}_k - \text{Predicted}_k$ as a duration interval in microseconds [[Moore 1966](#references)].

| Stage | Transition | Predicted | Observed |
| --- | --- | --- | --- |
| 1 | `Model -> ScheduleIr` | Dual bound $L$ | Primal bound $U$ (gap $g = U - L$) |
| 2 | `ScheduleIr -> VisaIr` | `ScheduleIr` timeline | `VisaIr` timeline |
| 3 | `VisaIr -> RlIr` | `VisaIr` timeline | `RlIr` timeline |
| 4 | `RlIr -> Device` | `RlIr` timeline | RNGD trace |

Let $T(x)$ be measured device time, $\hat{T}(x)$ be Stage 1 predicted time, $x^*_H$ be the true optimum over the full hardware schedule space $H$, $x^*_S$ be the optimum over the modeled search space $S \subseteq H$, $x_{\mathrm{found}} \in S$ be the schedule returned by Stage 1, $\varepsilon = \sup_{x \in S} |T(x) - \hat{T}(x)|$ be the uniform model error across Stages 2–4, and $\Delta_{\mathrm{repr}} = T(x^*_S) - T(x^*_H) \ge 0$ be the representation gap between $S$ and $H$.
Three quantities govern decisions (all in microseconds):

$$
\begin{aligned}
\text{Pairwise ranking:} &\quad \hat{T}(y) - \hat{T}(x) > 2\varepsilon \implies T(y) > T(x) \\
\text{Hardware regret:} &\quad T(x_{\mathrm{found}}) - T(x^*_H) \le g + 2\varepsilon + \Delta_{\mathrm{repr}} \\
\text{Sample diagnostic:} &\quad g + 2\bigl(|r_2(x)| + |r_3(x)| + |r_4(x)|\bigr)
\end{aligned}
$$

Pairwise ranking compares two concrete schedules directly and does not depend on solver gap $g$.
Hardware regret bounds suboptimality relative to $x^*_H$ by combining solver gap $g$, modeling error $2\varepsilon$, and representation gap $\Delta_{\mathrm{repr}}$; widening the search space ($S_1 \subseteq S_2$) whenever `classify` detects a `CoverageGap` guarantees $\Delta_{\mathrm{repr}}(S_2) \le \Delta_{\mathrm{repr}}(S_1)$ (non-increasing representation gap).
The sample diagnostic ranks per-stage residuals so calibration targets the largest source of error first; pairwise decision quality is tracked directly via ranking accuracy (direction agreement across pairs) and counterfactual delta error $|\Delta_{\mathrm{pred}} - \Delta_{\mathrm{meas}}| / |\Delta_{\mathrm{meas}}|$.

## 3. Editable Rust schedules

Following tagless-final embedding [[Carette et al. 2009](#references)] and algorithm-schedule separation [[Ragan-Kelley et al. 2013](#references), [Ikarashi et al. 2022](#references)], schedules remain ordinary Rust (`forward<S: Sequencer>` under `crates/furiosa-opt-models/src/schedule/`).
Engineers and tools inspect, diff, and edit schedules in git rather than decoding opaque compiler state.

| Boundary | Role | Contract |
| --- | --- | --- |
| `Eval` | Device compilation | Compiles and runs `forward<S>` directly on RNGD through `furiosa-opt-std` |
| `Quote` | Schedule extraction | Evaluates `forward<S>` in under 1 ms via `--bin quote` to emit `ScheduleIr` JSON |
| `VisaIr` | Leaf work source | `--dump-visa` supplies lowered leaf commands by `origin`; Stage 2 diffs catch expansion drift |

During Stage 1 search, each discrete `Choice` projects duration and data-memory footprint analytically from the dumped `VisaIr` leaf commands; after recompilation, Stage 2 validates the realized `VisaIr` against those projections.
Rendering round-trips `ScheduleIr` through canonical Rust without semantic loss (`quote(render(ir)) == ir`; comments and formatting outside the IR are not preserved).
Each producer owns its schema (`furiosa-opt-models` owns `ScheduleIr`, the `furiosa-opt` compiler owns `VisaIr` and `RlIr`), and the scheduler parses all JSON strictly with unknown fields refused.

## 4. Hardware physics and compiler debt

The cost model separates immutable RNGD hardware physics (`Machine`) from snapshot-specific compiler debt (`Compiler`, denoted $\alpha$, with $\alpha = 0$ for an ideal compiler).

![RNGD physical machine hierarchy: Machine holds N Chips and Interconnect; each Chip holds Hbm, Dma, and two Clusters; each Cluster holds Switch and four Pes; each Pe holds Sram and TensorUnit with Dpe, Ve, and Te.](../assets/machine-hierarchy-light.svg#only-light)
![RNGD physical machine hierarchy: Machine holds N Chips and Interconnect; each Chip holds Hbm, Dma, and two Clusters; each Cluster holds Switch and four Pes; each Pe holds Sram and TensorUnit with Dpe, Ve, and Te.](../assets/machine-hierarchy-dark.svg#only-dark)

- **Hardware physics vs. compiler debt:** `Machine` carries fixed silicon parameters (`512 KiB` DM, `64 KiB` TRF, `16 KiB` VRF per slice; `256 MiB` chip DM; `4`-deep DMA FIFO). Snapshot debt (`rev`, `sram_reserve`, `extra_sync`) lives exclusively on `Compiler`, with `Compiler.ideal()` ($\alpha = 0$) as the target. `Compiler.dm_limit(machine)` caps usable DM for a pinned snapshot without mutating hardware physics.
- **Physics-only realized floor (`FloorScope`):** `cost.floor(schedule, visa, shape, machine)` computes the **realized VISA floor** (`FloorScope.REALIZED`) over lowered `VisaIr` work items (distinct from a logical workload floor `FloorScope.LOGICAL` independent of lowered layout/expansion) and propagates `FloorScope` onto `Certified`, `FloorHierarchy`, and CLI outputs. It combines Roofline compute ceilings [[Williams et al. 2009](#references)] (modeling dual-context `Main`/`Sub` compute per execution over single-execution duration $t_i$ and execution multiplicity $n_i$ as $\max(\max_i t_i,\; \tfrac{1}{2}\sum_i n_i t_i)$), red-blue pebble SRAM I/O bounds [[Hong & Kung 1981](#references), [Ballard et al. 2011](#references)], and collective link bounds [[Irony et al. 2004](#references)] using physical peaks only. The floor never accepts `Compiler` ($\alpha = 0$ by construction), so compiler regressions never masquerade as hardware limits.
- **Timeline estimator:** `cost.events.expand` builds a coordinate-indexed `EventGraph` (with exact dataflow and cross-scope broadcast/join edges), one duration formula prices every hardware block as an interval, and the chronological five-engine discrete-event timeline [[Baccelli et al. 1992](#references)] evaluates bounded fixed-point contention with explicit `Convergence` (`CONVERGED`, `OSCILLATING`, `BUDGET_EXHAUSTED`) while reporting hardware time and `compiler_gap` separately. Here `compiler_gap` measures modeled compiler-parameter sensitivity (`extra_sync` and `sram_reserve` spill) on the given graph, distinct from Stage-2 explicit lowering debt.

## 5. Global search

Search separates problem formulation (`program`), CP-SAT solving (`solver`), bottleneck diagnosis (`analyze`), and independent proof checking (`verify`).
Prose, equations, and code share seven canonical terms, one `Demand`, and four `Law` variants.

### Canonical vocabulary

| Term | Role |
| --- | --- |
| `Operation` | One schedulable leaf `Run` |
| `Choice` | One legal realization (unit, bus, memory, tile, hoisting, shift cap) |
| `ResourceId` | One bounded hardware pool (`Main`, `Sub`, `Tdma`, `Pdma`, `Pcie`, `HbmBus`, `Dm`, `Code`, `DmaFifo`, `Trf`, `Vrf`) |
| `Shape` | One runtime extent point $s$ inside an `Envelope` |
| `Demand` | Resource occupation over $[\mathrm{begin}, \max \mathrm{ends})$ |
| `Law` | Four-variant constraint union: `Duration`, `Precedence`, `Capacity`, `Allowed` |
| `Assignment` | Witness mapping each operation to $(\mathrm{choice}, \mathrm{shift})$ and each shape to timing and modulo bounds |

### Sequence Mapping, Tensor Mapping, and Method

External schedules keep readable `Each`, `Branch`, and `Run` blocks.
Internally, every operation lifts losslessly into one 3-axis model built on a single `Mapping` algebra (`Symbol`, `Stride`, `Modulo`, `Pair`, `Broadcast`, `At`, `Shift`):

- **Sequence Mapping (`SequenceMapping`):** represents each operation's exact execution coordinate as a `Mapping` — `Each` loops as `Symbol` / `Stride` (`Row / 64`), modulo pipeline offsets as `Shift(axis, offset)` (`Layer + Shift(1)`), and interleaved phase, branch-arm, and statement order as `At(index)` (`At(0)`, `At(1)`). Shared outer `At(k)` fuses operations into one loop; distinct `At(k)` fissions them or inserts an untiled middle phase.
- **Tensor Mapping (`TensorMapping`):** assigns each tensor's 5-level device residency (`HbmTensor`, `DmTensor`, `TrfTensor`, `VrfTensor` over `Chip`, `Cluster`, `Slice`, `[Lane,] Element`) using the same `Mapping` algebra. `ScheduleMapping(sequence, tensor)` pairs both coordinates with a 1:1 lossless round-trip to `ScheduleIr`.
- **Method (`Transfer` and compute realization):** algebraic `TensorMapping` deltas (`(src, dst)`) derive the required transfer method, `SwitchConfig`, and `work` items directly — `Direct` (`0` cost on identity; `8 B/cy/slice` `work.Sram` on per-slice `DM -> TRF/VRF`), `DmaCopy` (`HBM <-> DM`), intra-cluster `Switch` (`Broadcast1`, `TransposedBroadcast1`, `InterTranspose`, or `HbmMulticast` fallback when switch constraints fail), and `ClusterSwap` across clusters. For contractions, CP-SAT evaluates `(Cluster = Cols | Reduce, TrfOperand = Act | Weight)` realizations priced by these derived deltas.

Three structural transforms operate on `ScheduleMapping` while preserving `quote(render(ir)) == ir`:

- **Axis split:** turns a spatial axis into a tiled temporal `Each` loop, adding carry accumulation on `Reduction` axes.
- **Loop interchange:** permutes adjacent `Parallel` nested loops (such as row groups and output tiles) while rejecting `Reduction` swaps.
- **Loop fission:** splits independent phases across separate `At(k)` loops when combined pressure exceeds SRAM or register limits.

Disjunctive topology search evaluates candidate loop nests soundly.
Only `ProvenInfeasible` topologies are excluded; any `Unknown` topology contributes its dual bound to $L_{\mathrm{global}}$ and demotes the outcome from `Optimal` to `Bounded`:

$$
\begin{aligned}
U_{\mathrm{global}} &= \min_{g \text{ feasible}} U(g), \\
L_{\mathrm{global}} &= \min_{g \notin \mathrm{ProvenInfeasible}} L(g), \\
L_{\mathrm{global}} &\le \mathrm{OPT}_{\mathrm{global}} \le U_{\mathrm{global}}.
\end{aligned}
$$

### Six-layer constraint model

The CP-SAT modulo-scheduling model [[Rau 1994](#references), [Bondhugula et al. 2008](#references)] builds across six layers that map 1:1 onto the four `Law` variants.

#### 1. Operation durations

Under `Duration`, each operation $o$ at shape $s$ executes within steady-state period $P_s$ with duration $\tau_{o,s}$ fixed by its selected choice:

$$
0 \le \mathrm{start}_{o,s} \le \mathrm{end}_{o,s} \le P_s, \qquad
\mathrm{end}_{o,s} - \mathrm{start}_{o,s} = \tau_{o,s}(\mathrm{choice}_o).
$$

#### 2. Dataflow ordering

Under `Precedence`, producer $p$ finishes before consumer $c$ across loop-carried distance $\delta_{p,c} \ge 0$:

$$
\mathrm{end}_{p,s} \le \mathrm{start}_{c,s} + \delta_{p,c} \cdot P_s.
$$

#### 3. Resource capacity

Every hardware pool uses the same `Capacity` and `Demand` primitive:

| Pool class | Resources | Limit and span |
| --- | --- | --- |
| Engines | `Main`, `Sub`, `Tdma`, `Pdma`, `Pcie` | `limit = 1` over each operation's execution interval |
| DMA queue | `DmaFifo` | `limit = fifo_depth` over each active DMA operation |
| Register files | `Trf`, `Vrf` | Per-slice `64 KiB` and `16 KiB` over active tensor lifetimes |
| Data memory | `Dm` | `compiler.dm_limit(machine)` over SSA lifetimes, hoisted spans, and scratchpad |
| Code SRAM | `Code` | Per-PE code capacity over the full period $[0, P_s)$ |

For every demand $d \in D_r$ on resource $r$ (with `begin = None` starting at $0$ and empty `ends` extending to $P_s$), active occupation never exceeds pool capacity $C_r$:

$$
\begin{gathered}
I_s(d) = \Bigl[\,\mathrm{begin}_s(d),\; \max_{k \in d.\mathrm{ends}} \mathrm{end}_{k,s}\,\Bigr), \\[4pt]
\sum_{\substack{d \in D_r \\ \mathrm{active}(d) \,\land\, t \in I_s(d)}} d.\mathrm{amount} \le C_r \qquad \forall t \in [0, P_s).
\end{gathered}
$$

#### 4. Discrete choices and coupling

Optional demands attach to a specific `Choice`, charging a pool only when selected (`Main` vs. `Sub`, `Dm` vs. `Hbm`, or `HbmBus` taking `amount = 2` for `Uncontended` vs. `1` for `Contended` under `limit = 2`).
Cross-operation constraints — such as shared tile widths or paired carry hoisting — are pure `Allowed` compatibility tables:

$$
(\mathrm{choice}_{o_1}, \dots, \mathrm{choice}_{o_k}) \in \mathcal{A}.
$$

#### 5. Software pipelining

Eligible outer-loop operations carry an integer stage shift $0 \le \sigma_o \le \sigma^{\max}_o$, relaxing precedence by $(\sigma_p - \sigma_c + \delta_{p,c}) \cdot P_s$.
Every wrapped demand with carry distance $\delta_d$ spans an absolute lifetime $[a, b)$ that decomposes into $q$ full-period copies plus a circular remainder $r$:

$$
\begin{aligned}
a &= \mathrm{start}_{p,s}, \\
b &= \max\!\Bigl(\mathrm{end}_{p,s},\; \max_{c}\bigl(\mathrm{end}_{c,s} + (\sigma_p - \sigma_c + \delta_d) P_s\bigr)\Bigr), \\
b - a &= q \cdot P_s + r, \qquad 0 \le r < P_s.
\end{aligned}
$$

This exact $(q, r)$ split models tight cross-iteration wraps without over-constraining cases where the wrapped end phase precedes the start phase.
Every assignment records `prologue` and `epilogue` durations unconditionally, and code generation emits `1+n+1` Rust loops matching $N$-layer elapsed time:

$$
T_{\mathrm{total}}(N) = T_{\mathrm{prologue}} + (N - 1) \cdot P_s + T_{\mathrm{epilogue}}.
$$

The solver objective selects directly inside CP-SAT between steady-state period $P_s / T^*(s)$ and finite-execution latency $T_{\mathrm{total}}(N) / (N \cdot T^*(s))$.

#### 6. Multi-shape regret and envelope covers

Across a multi-shape region $S$, the solver minimizes relative minimax regret against each corner's solved optimum $T^*(s)$ (falling back to $\mathrm{floor}(s)$ on single-shape solves):

$$
\min \; \max_{s \in S} \frac{P_s}{T^*(s)}.
$$

Minimizing relative regret prevents shapes with loose floors from dominating shapes whose floors are tight; physical headroom $\max_s (P_s / \mathrm{floor}(s))$ is tracked separately.

Across a continuous 1D or 2D `Envelope`, parametric partitioning [[Acevedo & Pistikopoulos 1999](#references), [Dua & Pistikopoulos 2000](#references), [Bemporad et al. 2000](#references)] builds a critical-region cover without assuming monotonicity:

- Breakpoint collection enumerates all exact endpoints, capacity thresholds, and tile-ceiling jumps ($k \cdot \text{tile}$ and $k \cdot \text{tile} + 1$) without silent truncation.
- Split proposal stays separate from cover validation, which checks every candidate by choice-pinned solving against all program laws.
- Up to two interior CEGIS rounds scan interior breakpoints and midpoints for excess floor headroom, solve at the worst interior point, and re-partition around any strictly faster schedule.

### Floor hierarchy and counterfactuals

Reusing the exact same `Law` set and region solver, `search.analyze` progressively enables constraints to build a monotone ladder $F_0 \le F_1 \le F_2 \le F_3 \le F_4 \le U$:

| Level | Added constraints | What a gap reveals |
| --- | --- | --- |
| $F_0$ | Physics-only floor | Pure Roofline, SRAM I/O, and link ceilings |
| $F_1$ | `Precedence` | Dataflow critical-path serialization |
| $F_2$ | Engines, `HbmBus`, `DmaFifo` | Engine contention and HBM bus sharing |
| $F_3$ | `Dm`, `Trf`, `Vrf`, `Code` | On-chip memory and register pressure |
| $F_4$ | `Allowed` | Cross-operation tiling and hoisting coupling |

Each adjacent step reports a sound gap interval $[\max(0, L_i - U_{i-1}),\; U_i - L_{i-1}]$.
Lower bounds are never clamped to the primal; any breach $L_i > U_i + 1\text{ ns}$ returns `Err(InvariantViolation)`.
Counterfactual relaxation scales a pool (`dm_scale >= 1.0`) or drops a law class to return a sound gain interval between baseline and relaxed stages, returning `None` whenever either side is `Unknown` so uncertainty never collapses to zero gain.

### Trusted computing base and guarantee boundaries

`search/verify.py` (with `search/cover.py` and `search/realize.py`) is the sole trusted computing base (**TCB**) [[Pnueli et al. 1998](#references), [McConnell et al. 2011](#references)] and never imports `ortools` or `optimization.csp`.
It verifies modeled assignment legality (all four `Law`s, exact $(q, r)$ periodic wrap occupancy, unconditional modulo bounds, and disjoint `Envelope` covers) together with `SequenceMapping`-based realization equivalence (`check_realization`: exact per-regime ops, compute units, bidirectional tiled `Each` axes, and pipeline `Shift` offsets).

| Guarantee | Owner | Verified by | Boundary |
| --- | --- | --- | --- |
| Modeled assignment legality & realization equivalence | `verify`, `cover`, `realize` | Independent TCB | All four `Law`s, $(q, r)$ wrap, modulo bounds, loop transforms, disjoint `Envelope` cover, and `SequenceMapping` realization equivalence (`check_realization`); compiler lowering correctness beyond the modeled IR stays with Stage 2–4 diffs |
| Floor consistency | `verify`, `analyze` | Independent TCB | $\mathrm{floor}(s) \le P_s$ on every corner and $L_k \le U_k + 1\text{ ns}$ without clamping |
| Floor soundness | `floor` | Physics derivation | Realized VISA floor (`FloorScope.REALIZED`) with item-level dual-context bound and $\alpha = 0$; sound iff modeled peaks bound silicon |
| Solver optimality | `csp`, `partition` | Solver dual check | Dual bounds come from CP-SAT; any `Unknown` topology demotes `Optimal` to `Bounded` |
| Device performance | `timeline`, `refine` | Silicon profiler | Interval estimates subject to Stage 2–4 residuals; ranking holds on calibrated `lost_hits == 0` runs |

Every solve returns one of five explicit outcomes: `Optimal`, `Bounded`, `ProvenInfeasible`, `Unknown`, or `ModelInvalid`.

## 6. Fault isolation and calibration

- **Measurement boundary:** accepts only `lost_hits == 0` runs with ABBA interleaving and barrier-delimited windows [[Mytkowicz et al. 2009](#references)].
- **Non-cancelling refutation:** evaluates every barrier window separately, reports `(weighted, median, max, worst_shape)`, and tracks pairwise `ranking_accuracy` and counterfactual `delta_error`.
- **Conservation diff:** matches work graphs by `origin` across adjacent IR stages to flag extra HBM bytes, extra barriers, transfer downgrades, and PE code overflows.
- **Bounded calibration and classification:** `fit` adjusts `Machine` rates strictly under physical ceilings (`rate <= peak`). When a manual edit outperforms the solver, `classify` labels the cause as `WithinNoise`, `MachineError`, `CoverageGap`, `SolverGap`, or `Ambiguous` — attaching competing hypotheses and a discriminating experiment whenever noise fringes or cancelling window errors prevent a definitive call.

## 7. Verification

Soundness ("every emitted schedule is legal and satisfies $\mathrm{floor}(s) \le P_s$") and completeness ("no faster legal schedule is excluded") run as a four-file host suite under `tests/cpu/`:

| File | Scope |
| --- | --- |
| `test_architecture.py` | Layer DAG, TCB isolation (zero `ortools` in `search/`), and module hygiene gates |
| `test_formal.py` | Exhaustive small-graph oracles, CP-SAT/verifier equivalence, and Hypothesis fuzzing |
| `test_contracts.py` | Boundary parsers, `ScheduleMapping`/`ScheduleIr` round-trips, `TensorMapping` deltas, `cost/`, `refine/`, and CLI contracts |
| `test_verification.py` | End-to-end verification across the four axes below |

1. **SOTA inclusion:** concrete assignments for all six canonical schedules — Weight-in-TRF via loop interchange, Act-in-TRF, `shift = 1` cross-layer prefetch, multi-phase loop fission, DM-resident layer carry, and decode/prefill `Branch` with `HbmBus` contention — pass `verify()`.
2. **CEGIS completeness and ambiguity:** disabling a search axis triggers `CoverageGap`, and `classify` separates all five verdicts including `Ambiguous` with competing hypotheses and a discriminating experiment. Decision fidelity is pinned directly by `ranking_accuracy` and `delta_error`.
3. **Physics floor and compiler debt:** $\mathrm{floor}(s) \le P_s$ holds across all corners, and the floor ladder satisfies $F_0 \le F_1 \le F_2 \le F_3 \le F_4 \le U$. Relaxing DM produces a non-zero gain witness when DM binds, and adding `Compiler` reserve exposes `compiler_gap` without altering the physics floor.
4. **Disjunctive optimality and general modulo:** `ScheduleMapping` round-trips loops, `At` phases, and `Shift` offsets losslessly, `solve` selects the faster interchanged loop order and contraction `TensorMapping`, and relative minimax regret avoids floor-ratio distortion. Breakpoint sweeps split non-monotonic sawtooth curves, and generalized $(q, r)$ wraps and finite-layer latency match across solver and verifier.

## 8. Rejected alternatives

- **VISA-to-VISA search without editable Rust:** destroys git diffs and manual-edit CEGIS attribution.
- **Hand-annotated op summaries in `ScheduleIr`:** drifts from `ops/`; leaf work comes from `--dump-visa` and is verified by Stage 2 diffs.
- **Folding compiler debt into `Machine` or `cost.floor`:** hides compiler regressions inside hardware baselines and invalidates the floor whenever the compiler improves.
- **Minimizing $P_s / \mathrm{floor}(s)$ across multi-shape regions:** lets loose-floor shapes dominate tight-floor shapes; multi-shape search minimizes relative regret $P_s / T^*(s)$ instead.
- **Forcing definitive CEGIS labels on noisy boundaries:** hides confounded diagnoses; uncertain boundaries emit `Ambiguous` with a discriminating experiment.
- **Whole-step WAPE alone:** allows opposite-sign window residuals to cancel and ignores pairwise ranking accuracy.

## References

- **Acevedo & Pistikopoulos 1999:** J. Acevedo, E. N. Pistikopoulos, *An algorithm for multiparametric mixed-integer linear programming problems*, Operations Research Letters 24(3), 1999, [doi:10.1016/S0167-6377(99)00017-6](https://doi.org/10.1016/S0167-6377(99)00017-6).
- **Baccelli et al. 1992:** F. Baccelli, G. Cohen, G. J. Olsder, J.-P. Quadrat, *Synchronization and Linearity: An Algebra for Discrete Event Systems*, Wiley, 1992.
- **Ballard et al. 2011:** G. Ballard, J. Demmel, O. Holtz, O. Schwartz, *Minimizing Communication in Numerical Linear Algebra*, SIAM J. Matrix Anal. Appl. 32(3) / SPAA 2011, [doi:10.1145/1989493.1989529](https://doi.org/10.1145/1989493.1989529).
- **Bemporad et al. 2000:** A. Bemporad, M. Morari, V. Dua, E. N. Pistikopoulos, *The Explicit Solution of Model Predictive Control via Multiparametric Quadratic Programming*, ACC 2000, [doi:10.1109/ACC.2000.876624](https://doi.org/10.1109/ACC.2000.876624).
- **Bondhugula et al. 2008:** U. Bondhugula, A. Hartono, J. Ramanujam, P. Sadayappan, *A Practical Automatic Polyhedral Parallelizer and Locality Optimizer (Pluto)*, PLDI 2008, [doi:10.1145/1375581.1375595](https://doi.org/10.1145/1375581.1375595).
- **Carette et al. 2009:** J. Carette, O. Kiselyov, C.-c. Shan, *Finally Tagless, Partially Evaluated*, JFP 19(5), 2009, [doi:10.1017/S0956796809007205](https://doi.org/10.1017/S0956796809007205).
- **Dua & Pistikopoulos 2000:** V. Dua, E. N. Pistikopoulos, *An Algorithm for the Solution of Multiparametric Mixed Integer Linear Programming Problems*, Annals of Operations Research 99, 2000, [doi:10.1023/A:1019241000636](https://doi.org/10.1023/A:1019241000636).
- **Hong & Kung 1981:** J.-W. Hong, H. T. Kung, *I/O Complexity: The Red-Blue Pebble Game*, STOC 1981, [doi:10.1145/800076.802486](https://doi.org/10.1145/800076.802486).
- **Ikarashi et al. 2022:** Y. Ikarashi et al., *Exocompilation for Productive Programming of Hardware Accelerators (Exo)*, PLDI 2022, [doi:10.1145/3519939.3523446](https://doi.org/10.1145/3519939.3523446).
- **Irony et al. 2004:** D. Irony, S. Toledo, A. Tiskin, *Communication Lower Bounds for Distributed-Memory Matrix Multiplication*, JPDC 64(9), 2004, [doi:10.1016/j.jpdc.2004.03.021](https://doi.org/10.1016/j.jpdc.2004.03.021).
- **McConnell et al. 2011:** R. M. McConnell, K. Mehlhorn, S. Näher, P. Schweitzer, *Certifying Algorithms*, Computer Science Review 5(2), 2011, [doi:10.1016/j.cosrev.2011.01.001](https://doi.org/10.1016/j.cosrev.2011.01.001).
- **Moore 1966:** R. E. Moore, *Interval Analysis*, Prentice-Hall, 1966.
- **Mytkowicz et al. 2009:** T. Mytkowicz, A. Diwan, M. Hauswirth, P. F. Sweeney, *Producing Wrong Data Without Doing Anything Obviously Wrong!*, ASPLOS 2009, [doi:10.1145/1508244.1508275](https://doi.org/10.1145/1508244.1508275).
- **Pnueli et al. 1998:** A. Pnueli, M. Siegel, E. Singerman, *Translation Validation*, TACAS 1998, [doi:10.1007/BFb0054170](https://doi.org/10.1007/BFb0054170).
- **Ragan-Kelley et al. 2013:** J. Ragan-Kelley et al., *Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines*, PLDI 2013, [doi:10.1145/2491956.2462176](https://doi.org/10.1145/2491956.2462176).
- **Rau 1994:** B. R. Rau, *Iterative Modulo Scheduling*, MICRO 1994, [doi:10.1109/MICRO.1994.717408](https://doi.org/10.1109/MICRO.1994.717408).
- **Solar-Lezama 2006:** A. Solar-Lezama et al., *Combinatorial Sketching for Finite Programs*, ASPLOS 2006, [doi:10.1145/1168857.1168907](https://doi.org/10.1145/1168857.1168907).
- **Williams et al. 2009:** S. Williams, A. Waterman, D. Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 52(4), 2009, [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785).
