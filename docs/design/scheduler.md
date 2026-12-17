# Scheduler

How `furiosa-opt-scheduler` searches for RNGD model schedules, proves legality against physical bounds, and attributes slowdowns to one owner.

For the package layout, installation, and CLI, see the [scheduler README](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/README.md).
For verification principles, see [Testing principles](testing.md).

Every iteration answers three questions:

| Question | Answered by | Mechanism |
| --- | --- | --- |
| How much room remains? | Bounds and floor ladder | Compare measured time $T$, primal bound $U$, dual bound $L$, and physical floors $F_0$ to $F_4$ |
| What binds the schedule? | Layer attribution | Separate hardware physics (`Machine`), compiler debt (`Compiler`), and stage residuals (`refine`) |
| What changes next? | Editable Rust and counterfactuals | Edit `forward<S>`, relax individual `Constraint` pools, or inspect `compare` and `diff` |

## 1. Two loops

The scheduler runs counterexample-guided inductive synthesis (**CEGIS**) [[Solar-Lezama 2006](#references)] across two nested loops over one symmetric pipeline:

```text
Quote -> Schedule -> Certify -> Unquote -> Eval
```

![Dual-loop CEGIS architecture: the automatic inner loop runs Quote, Schedule, Certify, and Unquote to forward<S>; Eval compiles through vISA IR and RL IR to the RNGD Device; refine collects all three stages and routes unresolved gaps back into the outer loop.](../assets/scheduler-loop-light.svg#only-light)
![Dual-loop CEGIS architecture: the automatic inner loop runs Quote, Schedule, Certify, and Unquote to forward<S>; Eval compiles through vISA IR and RL IR to the RNGD Device; refine collects all three stages and routes unresolved gaps back into the outer loop.](../assets/scheduler-loop-dark.svg#only-dark)

- **Inner loop (automatic):**
    - `Quote` extracts `ScheduleIr` from Rust `forward<S>`.
    - `Schedule` (`solve`) searches legal schedules across an `Envelope`.
    - `Certify` (`certify`) checks the witness independently and issues `Certified`.
    - `Unquote` (`emit_rust`) emits verbatim Rust `forward<S>`.
- **Outer loop (structural):** when measured device time still exceeds the predicted timeline or physical floor, `analyze`, `refine.compare`, and `refine.diff` isolate one owner:
    - a missing hardware law in `Machine` / `cost`,
    - compiler lowering debt in `Compiler` or `npu-tools`,
    - an unmodeled leaf op or fixed-shape `VisaIr` assumption, or
    - a missing schedule axis or rewrite rule.

## 2. Four-stage IR pipeline and error bounds

A model crosses four typed IR stages joined universally by `OpId` (`"op:{id}"`), sharing one `Work` algebra (`Dpe | Ve | Te | Hbm | Sram | Switch | Link`) and one `Memory(dm, slice_dm, trf, vrf)` monoid:

```text
ScheduleIr -> VisaIr -> RlIr -> Trace
```

| Stage | Transition | Predicted | Observed |
| --- | --- | --- | --- |
| 1 | `Model -> ScheduleIr` | Dual bound $L$ | Primal bound $U$ (solver gap $g = U - L$) |
| 2 | `ScheduleIr -> VisaIr` | `ScheduleIr` timeline | `VisaIr` timeline |
| 3 | `VisaIr -> RlIr` | `VisaIr` timeline | `RlIr` timeline |
| 4 | `RlIr -> Trace` | `RlIr` timeline | RNGD `Trace` (`FURIOSA_OPT_PROFILE=trace`) |

- **Stage 1** optimizes the modeled problem and returns a primal upper bound $U$ and dual lower bound $L$.
- **Stages 2 to 4** measure modeling fidelity across lowering and silicon execution.
- Each stage $k \in \{2, 3, 4\}$ records a signed residual $r_k = \text{Observed}_k - \text{Predicted}_k$ as an interval in microseconds [[Moore 1966](#references)].

### Symbols

| Symbol | Meaning |
| --- | --- |
| $T(x)$ | Measured device time of schedule $x$ |
| $\hat{T}(x)$ | Stage 1 predicted time of schedule $x$ |
| $x_{H}^{\star}$ | True optimum over the full hardware schedule space $H$ |
| $x_{S}^{\star}$ | Optimum over the modeled search space $S \subseteq H$ |
| $x_{\mathrm{found}}$ | Schedule returned by Stage 1, with $x_{\mathrm{found}} \in S$ |
| $\varepsilon$ | Uniform model error across Stages 2 to 4 |
| $\Delta_{\mathrm{repr}}$ | Representation gap between $S$ and $H$ |
| $U, L, g$ | Primal upper bound, dual lower bound, and solver gap $g = U - L$ |

The uniform model error $\varepsilon$ and representation gap $\Delta_{\mathrm{repr}}$ bound how far any searched schedule can lie from the true hardware optimum:

$$
\displaystyle \varepsilon = \sup_{x \in S} \left| T(x) - \hat{T}(x) \right|, \qquad \Delta_{\mathrm{repr}} = T(x_{S}^{\star}) - T(x_{H}^{\star}) \ge 0
$$

### Decision quantities (all in microseconds)

Pairwise ranking compares two concrete schedules without depending on solver gap $g$:

$$
\displaystyle \hat{T}(y) - \hat{T}(x) > 2\varepsilon \implies T(y) > T(x)
$$

Hardware regret decomposes total suboptimality relative to $x_{H}^{\star}$ into three independent owners — solver gap, model error, and search-space coverage:

$$
\displaystyle T(x_{\mathrm{found}}) - T(x_{H}^{\star}) \le g + 2\varepsilon + \Delta_{\mathrm{repr}}
$$

Widening the search space ($S_1 \subseteq S_2$) never increases the representation gap ($\Delta_{\mathrm{repr}}(S_2) \le \Delta_{\mathrm{repr}}(S_1)$).
In practice, `refine.compare` and `refine.diff` localize per-stage residuals ($|r_2|$, $|r_3|$, $|r_4|$) by `OpId` so calibration attacks the largest gap first.

## 3. Editable Rust schedules

Schedules stay ordinary Rust, following tagless-final embedding [[Carette et al. 2009](#references)] and algorithm/schedule separation [[Ragan-Kelley et al. 2013](#references), [Ikarashi et al. 2022](#references)]:

- Schedules are generic `forward<S: Sequencer>` functions under `crates/furiosa-opt-models/src/generated/`.
- They invoke generic `src/ops/` leaves directly with zero model-specific `*_ops.rs` adapters.
- Engineers and tools inspect, diff, and review schedules in git instead of decoding opaque compiler dumps.

### Boundaries

| Boundary | Role | Contract |
| --- | --- | --- |
| `Device::scope` | Structured op attribution (`npu-tools`) | `device.scope("op:{id}", f)` propagates `OpId` through `VisaIr`, `RlIr`, and `Trace` with zero codegen impact |
| `Quote` | Schedule extraction | Evaluates `forward<S>` in under 1 ms on host CPU to emit `ScheduleIr` JSON conforming to `schema/schedule-ir.schema.json` |
| `VisaIr` | Leaf hardware work (`ir/visa`) | `VisaIr(function, chips, ops: Mapping[OpId, OpWork], static: Memory)` with `OpWork(items, scratch)` |
| `Trace` | Silicon trace parser (`ir/trace`) | Parses `FURIOSA_OPT_PROFILE=trace` TSV (`scope=op:{id}` -> `OpId`) into `Trace` spans, refusing `lost_hits > 0` |
| `Schedule` | Global search (`search/solver`) | Runs `Partition -> LoopNest (B&B) -> Program -> CP-SAT -> Derivation`, emitting an inductive `Proof = LeafProof \| SplitProof` |
| `Certify` | Independent TCB (`search/certify`) | Zero `solver`/`csp`/`ortools` imports; replays every `LeafProof.derivation` forward via `Result`/`fold` and verifies all `Program.constraints` |
| `Unquote` | Verbatim Rust emission (`ir/schedule/unquote`) | `emit_rust(certified.schedule)` emits `forward<S>` over the 4-method `Sequencer` with inferred generic input bounds |
| `Eval` | Device compilation | Runs `forward<S>` on `Device`, wrapping `Eval::op` in `device.scope("op:{id}", ...)` |

### Schedule IR and Layer 1 Rust

Layer 1 Rust `Sequencer` and Python `ScheduleIr` form a strict 1:1 dual:

- **Layer 1 Rust `Sequencer` surface** (reusing `crate::Op<I>` unchanged):
    - Unified `Transfer<Dst, Method>` across all memory and fabric moves — zero `TileLoad`, `TileStore`, or `HbmTile` ASTs.
    - Explicit `Range<Axis>::tiled::<N>()` and `Index<Tile<Axis, N>>` (`+ usize`, `- usize`).
    - `Handle<S, T>` — `&Handle` reads, by-value `Handle` updates in place.
    - Four `Sequencer` methods: `empty<T>()`, `op(op, args)`, `fold(range, init, body)`, and `branch(range, threshold, input, then_arm, else_arm)`.
- **Canonical SSA `ScheduleIr` (`schema/schedule-ir.schema.json`, `schema_version = 1`):**
    - Shares externally-tagged JSON encoding and the 5-level `Mapping` AST (`Symbol`, `Broadcast`, `Stride`, `Modulo`, `Padding`, `Pair`, `Shift`) with `VisaIr`.
    - `values` maps `ValId` to nameless `ValueType = Hbm | Dm | Trf | Vrf | Spm | Dpe | Scaled | Opaque` (`ValId` is sole identity, so layout equality is direct `t1 == t2`).
    - `Stmt` has four variants: `Empty(out)`, `Op(id, op, params, method, args, outs, aliases, origin)`, `Fold(axis, tile, start, end, var, carries, body)`, and `Branch(axis, threshold, inputs, merges, then_body, else_body)`.
    - Cloned ops produced by `Shift` or `Branch` keep a unique monotonic `id` while preserving `origin` back to their source `VisaIr` `OpId`.
    - Validation returns `Result[ScheduleIr, Violation]` with zero `raise ValueError` in pipeline code.

## 4. Hardware physics and compiler debt

The cost model separates immutable hardware physics from snapshot-specific compiler debt:

- **`Machine`:** immutable RNGD hardware physics.
- **`Compiler`:** snapshot-specific compiler debt, denoted $\alpha$. An ideal compiler has $\alpha = 0$.

![RNGD physical machine hierarchy: Machine holds N Chips and Interconnect; each Chip holds Hbm, Dma, and two Clusters; each Cluster holds Switch and four Pes; each Pe holds Sram and TensorUnit with Dpe, Ve, and Te.](../assets/machine-hierarchy-light.svg#only-light)
![RNGD physical machine hierarchy: Machine holds N Chips and Interconnect; each Chip holds Hbm, Dma, and two Clusters; each Cluster holds Switch and four Pes; each Pe holds Sram and TensorUnit with Dpe, Ve, and Te.](../assets/machine-hierarchy-dark.svg#only-dark)

### RNGD silicon ground truth (`Machine`)

Sources: `npu-virtual-platform` (`Parameter.hpp`), `npu-tools` (`renegade-8pe.yml`), and silicon characterization.
Every rate, clock, capacity, sector quantum, and overhead parameter lives on `Machine` or `Compiler`.

**Clock domains**

| Domain | Rate | Drives |
| --- | --- | --- |
| `core_clock` | 2.0 GHz | PE ARM core |
| `tcp_clock` | 1.0 GHz | Tensor Unit DPE, VE, and TE, SRAM, and DMN |

**On-chip SRAM (per slice; 512 slices = 2 clusters × 4 PEs × 64 slices)**

| Field | Value | Note |
| --- | --- | --- |
| `dm` | 512 KiB per slice | 256 MiB per chip |
| Physical pages | 16 pages, 32 KiB per slice | 16 MiB per chip |
| Banks | 16 banks × 8 B/bank | 64 consecutive same-bank access limit |
| DMN bandwidth | 128 B/cy per DMN | 2 TB/s per chip |
| `trf` | 64 KiB | Per slice |
| `vrf` | 8 KiB | `vrf_cache` = 1 KiB, leaving a 7 KiB live operand budget |

**Compute and shared engines**

| Engine | Configuration | Peak |
| --- | --- | --- |
| Dpe (`ResourceId.DPE`) | One shared physical DPE, `mac_rows = 8` | FP8 `fp8_cols = 64` (512 TFLOP/s), BF16 `bf16_cols = 32` (256 TFLOP/s) |
| Te | 8 B/cy | 1.0 GHz |
| VectorEngine (`ResourceId.VE`) | One shared physical VE, `ways = 8`, `fp_ways = 4` | Contested by `Main` and `Sub` |

**Off-chip HBM3, DMA, and PCIe**

| Item | Value | Note |
| --- | --- | --- |
| HBM3 channels | 2 stacks × 16 channels = 32 channels | 256 B bus, 5.2 GHz (1.3312 TB/s raw, ~1.26 TB/s usable) |
| Alignment | 256 B sector | Unaligned read 2×, unaligned write ~50× (read-modify-write) |
| DMA FIFO | 4 deep (`ResourceId.DMA_FIFO`) | FIFO start-order consistency |
| PCIe | Gen5 x16 | 64 GB/s peak |

### Compiler debt (`Compiler`), floor, and timeline

- **`Compiler`** carries snapshot-specific `rev`, `sram_reserve`, `extra_sync`, `dm_ppn_subunits = 2` (`enforce_ppn`), and lowering overheads. `Compiler.ideal()` sets $\alpha = 0$ and `enforce_ppn = False`.
- **Single physics formula (`cost.duration`):** `cost.floor`, `search.program.price`, and `cost.timeline` all call the same `cost.duration` law.
- **Physics-only floor (`cost.floor`):** computes the realized vISA floor (`FloorScope.REALIZED`) combining Roofline compute ceilings [[Williams et al. 2009](#references)], red-blue pebble SRAM I/O bounds [[Hong & Kung 1981](#references), [Ballard et al. 2011](#references)], and collective link bounds [[Irony et al. 2004](#references)]. It never accepts `Compiler` ($\alpha = 0$ by construction), so compiler regressions never masquerade as hardware limits.
- **Timeline estimator (`cost.timeline`):** expands `ScheduleIr` + `VisaIr` into a coordinate-indexed `EventGraph` (resolving cloned `Op.origin` and layout-aware `Transfer` HBM burst coalescing) and runs a chronological five-engine discrete-event simulation [[Baccelli et al. 1992](#references)] with bounded fixed-point contention (`CONVERGED | OSCILLATING | BUDGET_EXHAUSTED`), reporting hardware time and `compiler_gap` separately.

## 5. Global search: the mental model

Instead of burying scheduling decisions inside ad-hoc heuristics or tangled constraint indices, the entire search engine follows **one top-down decomposition** over **three orthogonal axes** and **one four-part mathematical program**:

```text
Input:  ScheduleIr + VisaIr + Envelope + Target
  │
  ▼  1. Partition (recursive binary split over Envelope + CEGIS + adjacent dedup)
  │     ├── Split(axis, threshold)  ──►  runtime Branch(then_proof, else_proof)
  │     └── Leaf(region)
  │           │
  │           ▼  2. LoopNest (outer Branch-and-Bound over loop structures)
  │                 │
  │                 ▼  3. Program = (Variables, Parameters, Constraints, Objective)
  │                       │  Variables   : (Sequence, Tensor, Method)
  │                       │  Parameters  : (shapes, op_costs, edge_costs, horizons)
  │                       │  Constraints : Precedence | Capacity | Coupling
  │                       │  Objective   : minimax relative regret
  │                       ▼
  │                     CP-SAT (direct) ──► Solution(Sequence, Tensor, Method)
  │                                     ──► Derivation (tuple of 13 pure Rewrites)
  ▼
  4. Certify (independent TCB: 0 solver/csp/ortools imports)
     walks Proof = LeafProof | SplitProof, replays Derivation, verifies Constraints & floor <= P
  │
  ▼
Output: Certified ──► emit_rust ──► verbatim Rust forward<S>
```

### Three orthogonal axes (`Sequence`, `Tensor`, `Method`)

Every layer of the system — Rust DSL (`Sequencer`, `Tensor`, `Method`), the 13 pure monadic `Rewrite` rules (`ir/schedule/rewrite/`), candidate generation (`search/space/`), `Program.variables`, and `Solution` — aligns 1:1 on the same three axes:

| Axis | Question answered | Rewrite primitives (13 total) | Core invariant |
| --- | --- | --- | --- |
| **1. Sequence** | *When & how often?* (loops, tiling, modulo shifts, statement order) | `Tile`, `Split`, `Fuse`, `Fission`, `Interchange`, `Elide`, `Hoist`, `Shift`, `Reorder` (9) | Preserves loop-carried reductions, SSA def-before-use, modulo precedence, and `1+n+1` peeling over `Range<Axis>::tiled::<N>()`. Multi-regime `Branch` lives only in `Partition` (zero `CaseSplit` in `Rewrite`). |
| **2. Tensor** | *Where & in what layout?* (residency, 256 B coalescing, edge transfers) | `Relayout`, `InsertTransfer`, `RemoveTransfer` (3) | Enforces DM, per-slice DM (`<= 512 KiB`), TRF (`<= 64 KiB`), VRF (`<= 7 KiB`), and `256 B` HBM alignment. Never elides collective transfers (`ClusterSwap`, `Pdma`, `HbmMulticast`). |
| **3. Method** | *On which engine & fabric?* (`Main`/`Sub`, `Direct`/`Switch`, `Tdma`/`Pdma`) | `Route` (1) | Assigns only typed legal `ExecMethod`s; illegal states (`Contract` on `Sub`, invalid `SwitchConfig`) are unrepresentable. |

Candidate generation composes strictly through `Space[T, Proof]` monadic chains (`map`, `bind`, `filter`, `dedup`, `reduce`) paired with `Result` / `Derivation` / `fold`.
Two cross-language invariants bind Python and Rust: `SwitchConfig` is uniquely derived from `(SrcMapping, DstMapping)` (parity-tested against Rust `route.rs`), and `ExecMethod` ADTs make illegal unit/fabric pairs unrepresentable.

### Four-part `Program` (`Variables`, `Parameters`, `Constraints`, `Objective`)

For a fixed candidate `LoopNest` on one region, `search/program/build.py` emits a declarative `Program` that `optimization/csp/` solves directly in OR-Tools CP-SAT [[Rau 1994](#references), [Bondhugula et al. 2008](#references)] with zero duplicate spec layer:

| Part | Contains | Role |
| --- | --- | --- |
| **Variables** | `Sequence` (`start`, `end`, `tile`, `hoist`, `shift`, `P_s`) · `Tensor` (per-op layout, per-edge transfer) · `Method` (per-op `ExecMethod`) | Factored along the 3 axes — replaces any flat multi-field choice blob. Edges are compressed by layout equivalence class before entering CP-SAT. |
| **Parameters** | `shapes`, `op_costs`, `edge_costs`, `horizons` | All priced through the single `cost.duration` law. Multi-engine ops aggregate per-engine parallel `max` instead of serial sums. |
| **Constraints** | Exactly three orthogonal laws: `Precedence`, `Capacity`, `Coupling` | Every hardware rule maps cleanly to one of these three primitives (details below). |
| **Objective** | Minimax relative regret with lexicographic tie-breaks | Minimizes worst-case regret across shapes, then `sum(shifts)`, then unweighted `sum(start)` for ASAP slack compaction. |

### The three `Constraint` laws

1. **`Precedence` (dataflow + modulo pipelining):**
   Every consumer $c$ starts after producer $p$ finishes, shifted by loop-carried distance $\delta_{p,c}$ and integer stage shifts $\sigma_p, \sigma_c \ge 0$ across steady-state period $P_s$:

$$
\displaystyle \mathrm{end}_{p,s} \le \mathrm{start}_{c,s} + \left(\sigma_p - \sigma_c + \delta_{p,c}\right) P_s
$$

   With `1+n+1` software pipelining over $N$ iterations, total elapsed time is $T_{\mathrm{total}}(N) = T_{\mathrm{prologue}} + (N - 1) P_s + T_{\mathrm{epilogue}}$.

2. **`Capacity` (engines, FIFO, and memory pools):**
   Every bounded pool uses one `Capacity` + `Demand` primitive so active occupation never exceeds pool capacity $C_r$ at any phase $t \in [0, P_s)$:
   - **Engines (`limit = 1`):** `Main`, `Sub`, `Dpe` (shared), `Ve` (shared), `Tdma`, `Pdma`, `Pcie`, `Switch`.
   - **DMA queue & bus:** `DmaFifo` (`limit = 4`, with FIFO start-order consistency), `HbmBus` (`limit = 2`: `Uncontended = 2`, `Contended = 1`).
   - **Memory pools:** `Dm` (`compiler.dm_limit(machine)`), `DmPpn` (`ppn_limit(machine)` with per-allocation page rounding), `DmPort` (`3`-port contention), `SliceDm`, `Trf` (`64 KiB`), `Vrf` (`7 KiB` live).
   - **Periodic wrap:** any wrapped lifetime of length $b - a = q P_s + r$ ($0 \le r < P_s$) contributes $q$ constant full-period copies plus one circular remainder interval of length $r$, avoiding false over-constraints when a wrapped tensor ends before its start phase.

3. **`Coupling` (discrete compatibility):**
   Enforces cross-op agreement without ad-hoc flags: shared tile widths within a `Fold`, producer/consumer layout agreement across an edge's `TransferPlan`, and paired hoist legality.

### Objective, two-level exact decomposition, and lowering

- **Minimax relative regret (single region):** across corners $s \in S$ with per-corner optimum $T^{\star}(s)$ (falling back to $\mathrm{floor}(s)$ on single-shape solves):

$$
\displaystyle \min \; \max_{s \in S} \frac{P_s}{T^{\star}(s)}
$$

  CP-SAT optimizes the lexicographic tuple `(regret, sum(shifts), sum(start))` with optimal higher-priority values pinned as hard bounds so lower-priority compaction never regresses makespan.
- **Outer `LoopNest` Branch-and-Bound:** evaluates candidate loop topologies soundly. Only `ProvenInfeasible` nests are pruned; any `Unknown` nest contributes its dual lower bound to $L_{\mathrm{global}}$ and demotes the outcome from `Optimal` to `Bounded`:

$$
\displaystyle L_{\mathrm{global}} \le \mathrm{OPT}_{\mathrm{global}} \le U_{\mathrm{global}}
$$

- **Outer `Partition` over `Envelope`:** recursive binary partitioning [[Acevedo & Pistikopoulos 1999](#references), [Dua & Pistikopoulos 2000](#references), [Bemporad et al. 2000](#references)] discovers capacity and tile-ceiling breakpoints ($k \cdot \text{tile}$, $k \cdot \text{tile} + 1$), runs up to two interior CEGIS refinement rounds, deduplicates adjacent identical leaves, and composes distinct regimes into runtime `Branch` nodes.
- **Fail-closed lowering (`search/solver/order.py`):** translates CP-SAT's `Solution(sequence, tensor, method)` mechanically into a canonical 13-rule `Derivation` using Kahn topological sort keyed strictly by `(start_tick, kind_tie_break, index)` (zero post-CP-SAT scheduling heuristics).

### Floor hierarchy and counterfactuals (`search/analyze.py`)

Reusing the same `Program` and region solver, `search.analyze` enables constraint classes one at a time to build a monotone ladder:

$$
\displaystyle F_0 \le F_1 \le F_2 \le F_3 \le F_4 \le U
$$

| Level | Added constraints | What a gap reveals |
| --- | --- | --- |
| $F_0$ | Physics-only floor | Pure Roofline, SRAM I/O, and link ceilings |
| $F_1$ | `Precedence` | Dataflow critical-path serialization |
| $F_2$ | Engines, `HbmBus`, `DmaFifo` | Engine contention and HBM bus sharing |
| $F_3$ | `Dm`, `Trf`, `Vrf`, `SliceDm` | On-chip memory and register pressure |
| $F_4$ | `Coupling` | Cross-operation tiling, layout, and hoisting coupling |

Each adjacent step reports a sound gap interval without clamping lower bounds to the primal; any breach $L_i > U_i + 1\,\text{ns}$ returns `Err(InvariantViolation)`.
Counterfactual relaxation (`relax(program, dm_scale)`) scales a pool and returns `None` whenever either side is `Unknown`, so uncertainty never collapses to zero gain.

### Independent TCB and guarantee boundaries (`search/certify.py`)

`search/certify.py` (with `search/check.py`) is the sole trusted computing base (**TCB**) [[Pnueli et al. 1998](#references), [McConnell et al. 2011](#references)].
It imports zero `search/solver`, `optimization/csp`, or `ortools` code (enforced mechanically by `tests/cpu/test_architecture.py`).

- Walks the inductive `Proof = LeafProof | SplitProof` tree.
- For each `LeafProof`, replays `derivation` forward from the quoted source `ScheduleIr` via `ir/schedule/rewrite.replay`, verifies every rewrite's local side condition and SSA scope (`check()`), checks all `Program.constraints` (including exact $(q, r)$ periodic wrap), and asserts $\mathrm{floor}(s) \le P_s$ on every corner.
- For each `SplitProof`, verifies disjoint complete `Envelope` coverage and composes arms into `Branch`.
- Issues a `Certified` witness consumed directly by `emit_rust`.

| Guarantee | Owner | Certified by | Boundary |
| --- | --- | --- | --- |
| Schedule legality & derivation equivalence | `search/certify`, `search/check` | Independent TCB | All `Program.constraints`, $(q, r)$ wrap, 13 rewrites, disjoint `Envelope` cover, SSA scope. Lowering beyond `ScheduleIr` is checked by Stage 2–4 diffs. |
| Floor consistency | `search/certify`, `search/analyze` | Independent TCB | $\mathrm{floor}(s) \le P_s$ on every corner; $L_k \le U_k + 1\,\text{ns}$ without clamping. |
| Floor soundness | `cost/floor` | Physics derivation | Realized vISA floor (`FloorScope.REALIZED`) with $\alpha = 0$; sound iff modeled peaks bound silicon. |
| Solver optimality | `optimization/csp`, `search/solver` | Solver dual check | Dual bounds come from CP-SAT; any `Unknown` nest demotes `Optimal` to `Bounded`. |
| Device performance | `cost/timeline`, `refine` | Silicon profiler | Interval estimates subject to Stage 2–4 residuals on `lost_hits == 0` traces. |

Every solve returns one of five explicit outcomes: `Optimal`, `Bounded`, `ProvenInfeasible`, `Unknown`, or `ModelInvalid`.

## 6. Measurement comparison and conservation diff (`refine/`)

`refine/` keeps the two sharp, zero-bloat empirical diagnostics joined directly by `OpId`:

- **`refine.compare(timeline, trace)`:**
    - Accepts only `lost_hits == 0` traces parsed from `FURIOSA_OPT_PROFILE=trace` (`scope=op:{id}` -> `OpId`) [[Mytkowicz et al. 2009](#references)].
    - Joins predicted `Timeline` spans against measured `Trace` spans per `OpId`, reporting signed per-op residuals and whole-step error without letting opposite-sign windows cancel silently.
- **`refine.diff(upper, lower)`:**
    - Compares work graphs across adjacent IR stages (`ScheduleIr -> VisaIr`, `VisaIr -> RlIr`) by `OpId`.
    - Flags extra HBM bytes, extra barriers, transfer downgrades, and PE code bloat directly at the offending op.

## 7. Host verification suite

Architectural discipline, rewrite soundness, cost physics, CP-SAT legality, and end-to-end certification are enforced across five host test suites under `tests/cpu/`:

- `test_architecture.py` — enforces the 250-line module ceiling, layer import DAG, TCB solver-isolation, zero banned constructs (`re`, `Any`, `cast`, `type: ignore`, model names, PR numbers), zero pipeline `raise ValueError`, and zero legacy/`clean_` leftovers.
- `test_ir.py` — validates nameless `ValueType`, `ScheduleIr` schema round-trips, all 13 monadic `Rewrite` primitives, `VisaIr`/`Trace` parsing, and verbatim `emit_rust` unquoting.
- `test_cost_refine.py` — checks `Op.origin` provenance across `Branch`/`Shift`, layout-aware `Transfer` HBM burst coalescing, `cost.floor` $\alpha = 0$ invariance, five-engine `cost.timeline`, `refine.compare`, and `refine.diff`.
- `test_program_csp.py` — tests 3-axis `Space` monad enumeration, 4-part `Program` construction, multi-engine parallel `max` pricing, direct CP-SAT solving, and `SwitchConfig` derivation.
- `test_e2e.py` — tests full `solve -> certify -> emit_rust` across single- and multi-regime `Envelope`s, `F0..F4` `analyze.hierarchy`, counterfactual `relax`, and all 5 CLI commands.

## 8. Rejected alternatives

- **VISA-to-VISA search without editable Rust.** Destroys git diffs, human review, and clean `Quote`/`Unquote` symmetry.
- **Hand-annotated op summaries in Schedule IR.** They drift from `src/ops/`. Leaf work comes directly from `--dump-visa` (`VisaIr`) and is verified by Stage 2 diffs.
- **Flat 13-field `Choice` blobs and duplicate `CspSpec` layers.** Couples independent axes and duplicates constraints; factoring `Program` along `(Sequence, Tensor, Method)` eliminates translation layers and cuts edge explosion via layout equivalence classes.
- **Folding compiler debt into `Machine` or `cost.floor`.** Hides compiler regressions inside hardware baselines and invalidates the floor whenever the compiler improves.
- **Minimizing $P_s / \mathrm{floor}(s)$ across multi-shape regions.** Loose-floor shapes dominate tight-floor shapes; multi-shape search minimizes relative regret $P_s / T^{\star}(s)$ instead.
- **Whole-step WAPE alone.** Opposite-sign op residuals cancel silently; `OpId`-keyed `refine.compare` isolates every op's residual directly.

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
