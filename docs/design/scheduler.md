# Scheduler

How `furiosa-opt-scheduler` searches for RNGD model schedules, proves legality against physical bounds, and attributes slowdowns to one owner.

For the package layout, installation, and CLI, see the [scheduler README](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/tools/furiosa-opt-scheduler/README.md).
For verification principles, see [Testing principles](testing.md).

Every iteration answers three questions:

| Question | Answered by | Mechanism |
| --- | --- | --- |
| How much room remains? | Bounds and floor ladder | Compare device time $T$, primal bound $U$, dual bound $L$, and physical floors $F_0$ to $F_4$ (see [Floor hierarchy](#floor-hierarchy-and-counterfactuals)) |
| What binds the schedule? | Layer attribution | Separate hardware physics (`Machine`), compiler debt (`Compiler`), and unmodeled stage residuals (`refine`) |
| What changes next? | Editable Rust and counterfactuals | Edit `forward<S>`, relax individual `Law` pools, or calibrate parameters through the CLI |

## 1. Two loops

The scheduler runs counterexample-guided inductive synthesis (**CEGIS**) [[Solar-Lezama 2006](#references)] across two nested loops over one symmetric pipeline:

```text
Quote -> Schedule -> Certify -> Unquote -> Eval
```

![Dual-loop CEGIS architecture: the automatic inner loop runs Quote, Schedule, Certify, and Unquote to forward<S>; Eval compiles through vISA IR and RL IR to the RNGD Device; refine collects all three stages, feeds automatic parameter fits back to Schedule and Certify, and routes unresolved gaps through Structural fix back into the outer loop.](../assets/scheduler-loop-light.svg#only-light)
![Dual-loop CEGIS architecture: the automatic inner loop runs Quote, Schedule, Certify, and Unquote to forward<S>; Eval compiles through vISA IR and RL IR to the RNGD Device; refine collects all three stages, feeds automatic parameter fits back to Schedule and Certify, and routes unresolved gaps through Structural fix back into the outer loop.](../assets/scheduler-loop-dark.svg#only-dark)

- **Inner loop (automatic):**
    - `Quote` extracts Schedule IR.
    - `Schedule` (`solve`) searches legal schedules.
    - `Certify` (`certify`) checks the witness and issues `Certified`.
    - `Unquote` (`unquote(certified)`) emits verbatim Rust `forward<S>`.
    - `fit` keeps `Machine` rates calibrated within physical ceilings.
- **Outer loop (structural):** when fitting and re-searching still leave a gap against measured device time, `analyze` and `refine` isolate one owner:
    - a missing hardware law,
    - compiler debt,
    - an expanded leaf op, or
    - a missing schedule axis.
    - Otherwise they return `Ambiguous` with a discriminating experiment.

## 2. Four-stage IR pipeline and error bounds

A model crosses four typed IR stages joined universally by `OpId` (`"op:{id}"`), sharing one `Work` algebra (`Dpe | Ve | Te | Hbm | Sram | Switch | Link`) and one `Memory(dm, slice_dm, trf, vrf)` monoid:

```text
ScheduleIr -> VisaIr -> RlIr -> Trace
```

| Stage | Transition | Predicted | Observed |
| --- | --- | --- | --- |
| 1 | `Model -> ScheduleIr` | Dual bound $L$ | Primal bound $U$ (gap $g = U - L$) |
| 2 | `ScheduleIr -> VisaIr` | `ScheduleIr` timeline | `VisaIr` timeline |
| 3 | `VisaIr -> RlIr` | `VisaIr` timeline | `RlIr` timeline |
| 4 | `RlIr -> Trace` | `RlIr` timeline | RNGD `Trace` (`FURIOSA_OPT_PROFILE=trace`) |

- **Stage 1** optimizes the modeled problem and returns a primal upper bound $U$ and a dual lower bound $L$, leaving solver gap $g$.
- **Stages 2 to 4** measure modeling fidelity across lowering and execution.
- Each stage $k \in \{2, 3, 4\}$ records a signed residual $r_k$ as a duration interval in microseconds [[Moore 1966](#references)].

### Symbols

| Symbol | Meaning |
| --- | --- |
| $T(x)$ | Measured device time of schedule $x$ |
| $\hat{T}(x)$ | Stage 1 predicted time of schedule $x$ |
| $x^*_H$ | True optimum over the full hardware schedule space $H$ |
| $x^*_S$ | Optimum over the modeled search space $S \subseteq H$ |
| $x_{\mathrm{found}}$ | Schedule returned by Stage 1, with $x_{\mathrm{found}} \in S$ |
| $\varepsilon$ | Uniform model error across Stages 2 to 4 |
| $\Delta_{\mathrm{repr}}$ | Representation gap between $S$ and $H$ |
| $U$ | Primal upper bound from Stage 1 |
| $L$ | Dual lower bound from Stage 1 |
| $g$ | Solver gap, $g = U - L$ |
| $r_k$ | Signed residual of stage $k$, $\text{Observed}_k - \text{Predicted}_k$ |

The uniform model error and representation gap are defined as:

$$
\varepsilon = \sup_{x \in S} \, |T(x) - \hat{T}(x)|
$$

$$
\Delta_{\mathrm{repr}} = T(x^*_S) - T(x^*_H) \ge 0
$$

### Decision quantities (all in microseconds)

- **Pairwise ranking:**

    $$
    \hat{T}(y) - \hat{T}(x) > 2\varepsilon \implies T(y) > T(x)
    $$

- **Hardware regret:**

    $$
    T(x_{\mathrm{found}}) - T(x^*_H) \le g + 2\varepsilon + \Delta_{\mathrm{repr}}
    $$

- **Sample diagnostic:**

    $$
    g + 2\bigl(|r_2(x)| + |r_3(x)| + |r_4(x)|\bigr)
    $$

What each one does:

- Pairwise ranking compares two concrete schedules directly. It does not depend on solver gap $g$.
- Hardware regret bounds suboptimality relative to $x^*_H$ by combining solver gap, modeling error, and representation gap.
- Widening the search space ($S_1 \subseteq S_2$) whenever `classify` detects a `CoverageGap` guarantees a representation gap that never grows:

    $$
    \Delta_{\mathrm{repr}}(S_2) \le \Delta_{\mathrm{repr}}(S_1)
    $$
- The sample diagnostic ranks per-stage residuals, so calibration targets the largest error source first.
- Pairwise decision quality is tracked directly through:
    - ranking accuracy (direction agreement across pairs), and
    - counterfactual delta error:

        $$
        \frac{\left|\Delta_{\mathrm{pred}} - \Delta_{\mathrm{meas}}\right|}{\left|\Delta_{\mathrm{meas}}\right|}
        $$

## 3. Editable Rust schedules

Schedules stay ordinary Rust, and the design follows two lines of prior work:

- tagless-final embedding [[Carette et al. 2009](#references)], and
- algorithm and schedule separation [[Ragan-Kelley et al. 2013](#references), [Ikarashi et al. 2022](#references)].

- Schedules are `forward<S: Sequencer>` under `crates/furiosa-opt-models/src/generated/`.
- They reference opaque `modules/` weight trees through `Resolve`.
- They call generic `src/ops/` leaves directly.
- There are zero model-specific `*_ops.rs` adapters.
- Engineers and tools inspect, diff, and edit schedules in git instead of decoding opaque compiler state.

### Boundaries

| Boundary | Role | Contract |
| --- | --- | --- |
| `Device::scope` | Structured op attribution (`npu-tools`) | `device.scope("op:{id}", f)` propagates `OpId` boundaries through `VisaIr`, `RlIr`, and `Trace` with zero codegen impact |
| `Quote` | Schedule extraction | Evaluates `forward<S>` in under 1 ms on host CPU to emit `ScheduleIr` JSON conforming to `schema/schedule-ir.schema.json` |
| `VisaIr` | Leaf hardware work (`ir/visa`) | `VisaIr(function, chips, ops: Mapping[OpId, OpWork], static: Memory)` with `OpWork(items: tuple[Work, ...], scratch: Memory)`; zero `pinned_ppns`, `dumped_axes`, or `edges` |
| `Trace` | Silicon trace parser (`ir/trace`) | Parses `FURIOSA_OPT_PROFILE=trace` TSV (`scope=op:{id}` -> `OpId`) into `Trace` spans and `WindowSample`s, refusing `lost_hits > 0` |
| `Schedule` | Global search | Runs `Partition -> LoopNest (Branch-and-Bound) -> Program(variables, parameters, constraints, objective) -> Solution(sequence, tensor, method) -> Derivation` over `Space[T, Proof]` monadic chains, emitting an inductive `Proof = Leaf(envelope, derivation, solution) | Split(axis, threshold, then_proof, else_proof)` |
| `Certify` | Independent proof check | Imports zero `search/solver` code; verifies all `constraints`, walks inductive `Proof = Leaf | Split`, replays each `Leaf.derivation` forward via `Result`/`fold` (`replay(source, derivation) == emitted`), and checks SSA scope |
| `Unquote` | Verbatim Rust emission | `unquote(certified)` emits `forward<S>` Rust directly from `Certified` over the 4-method `Sequencer` |
| `Eval` | Device compilation | Runs `forward<S>` on `Device`, wrapping `Eval::op` in `device.scope("op:{id}", ...)` (zero `scope` lines in model code) |

### Schedule IR, Visa IR, and Layer 1 Rust

The Layer 1 Rust `Sequencer` DSL and Python `ScheduleIr` form a strict 1:1 dual with zero string-encoded state:

- **Layer 1 Rust `Sequencer` surface** (reusing `crate::Op<I>` unchanged):
    - Unified `Transfer<Dst, Method>` across all memory/fabric moves — zero `TileLoad`, `TileStore`, or `HbmTile` ASTs.
    - Explicit `Range<Axis>::tiled::<N>()` and `Index<Tile<Axis, N>>` (`+ usize`, `- usize`) — zero `DescribeOp::INDEX_TILE`, `ValidCount`, `First`, `Last`, `At`, `Shift`, or `RangeExt` wrappers.
    - `Handle<S, T>` — zero methods (`Eval` is bare `T`, `Quote` is `ValId`; `&Handle` reads, by-value `Handle` updates in-place with zero `&mut Handle`).
    - Four `Sequencer` methods: `empty<T>()`, `op(op, args)`, `fold(range, init, body)`, and `branch(range, threshold, input, then_arm, else_arm)`.
- **Canonical SSA `ScheduleIr` (SoT: `schema/schedule-ir.schema.json`, `schema_version = 1`, `extra = "forbid"` / `deny_unknown_fields`):**
    - Shares externally-tagged JSON encoding and the exact `Mapping` AST (`Symbol`, `Broadcast`, `Stride`, `Modulo`, `Padding`, `Pair`, `Shift`) with `VisaIr`.
    - `values` maps `ValId` to nameless `ValueType = Tensor | Scaled | Opaque` (`ValId` is sole identity, so layout equality is direct `t1 == t2`) where `Tensor = Hbm | Dm | Trf | Vrf | Spm | Dpe`, `Scaled(data, scale)`, and `Opaque(rust_type)` (zero `_scales` suffix conventions, zero string `const_args`, zero `Reshape`/`Noop`).
    - `Stmt` has four variants:
        - `Empty(out)` — storage allocation.
        - `Op(id, op, params: tuple[Param, ...], method, args: tuple[Arg, ...], outs, aliases: tuple[tuple[int, int], ...])` — open `op: str`, typed `Param = Axis | Mapping | Tensor | int`, `Arg = Val(ValId) | Idx(LoopIndex)` where `LoopIndex = Start(axis, off) | Loop(var, off) | End(axis, off)`, and XLA/MLIR-style `aliases` pairs `(arg_idx, out_idx)` replacing `Read`/`Move` arg modes.
        - `Fold(axis, tile, start, end, var, carries, body)` with typed `Carry(init, param, result, out)`.
        - `Branch(axis, threshold, inputs, merges, then_body, else_body)` with typed `Merge(then_val, else_val, out)`.
    - Validation returns `Result[ScheduleIr, Violation]` with zero `raise ValueError` in pipeline code.
- **Direct `OpId` attribution across `VisaIr`, `RlIr`, and `Trace`:**
    - `Eval::op` and `Quote::op` issue identical monotonic `OpId`s (`0, 1, 2, ...`).
    - `Eval::op` wraps execution in `device.scope("op:{id}", ...)`, so `--dump-visa` (`VisaIr`), RLIR (`RlIr`), and silicon `FURIOSA_OPT_PROFILE=trace` (`Trace`) join directly by `OpId` with zero `caller_spans` heuristics, zero `pinned_ppns`, zero `dumped_axes`, zero `edges`, and zero `.rs` source scraping.

## 4. Hardware physics and compiler debt

The cost model separates two things:

- **`Machine`:** immutable RNGD hardware physics.
- **`Compiler`:** snapshot-specific compiler debt, denoted $\alpha$. An ideal compiler has $\alpha = 0$.

![RNGD physical machine hierarchy: Machine holds N Chips and Interconnect; each Chip holds Hbm, Dma, and two Clusters; each Cluster holds Switch and four Pes; each Pe holds Sram and TensorUnit with Dpe, Ve, and Te.](../assets/machine-hierarchy-light.svg#only-light)
![RNGD physical machine hierarchy: Machine holds N Chips and Interconnect; each Chip holds Hbm, Dma, and two Clusters; each Cluster holds Switch and four Pes; each Pe holds Sram and TensorUnit with Dpe, Ve, and Te.](../assets/machine-hierarchy-dark.svg#only-dark)

### RNGD silicon ground truth (`Machine`)

Sources: `npu-virtual-platform` (`Parameter.hpp`), `npu-tools` (`renegade-8pe.yml`), and silicon characterization.
Every hardware rate, clock, capacity, sector or alignment quantum, and overhead parameter lives on `Machine` or `Compiler`.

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
| Banks | 16 banks × 8 B/bank | |
| DMN bandwidth | 128 B/cy per DMN | 2 TB/s per chip |
| Same-bank access | 64 consecutive accesses | Access limit |
| `trf` | 64 KiB | |
| `vrf` | 8 KiB | `vrf_cache` = 1 KiB, leaving a 7 KiB live operand budget |

**Compute and shared engines**

| Engine | Configuration | Peak |
| --- | --- | --- |
| Dpe (`ResourceId.DPE`) | One shared physical Dpe, `mac_rows = 8` | |
| Dpe, FP8 | `fp8_cols = 64` | 512 TFLOP/s FP8 at 1.0 GHz |
| Dpe, BF16 | `bf16_cols = 32` | 256 TFLOP/s BF16 at 1.0 GHz |
| Te | 8 B/cy | 1.0 GHz |
| VectorEngine (`ResourceId.VE`) | One shared physical VE, `ways = 8`, `fp_ways = 4` | Contested by `Main` and `Sub` |

- A `Main` register-file store (`.to_trf()` or `.to_vrf()`) occupies both `Main` and `Sub` contexts.

**Off-chip HBM3, DMA, and PCIe**

| Item | Value | Note |
| --- | --- | --- |
| HBM3 channels | 2 stacks × 16 channels = 32 channels | 256 B bus |
| HBM clock | 5.2 GHz | Raw pin peak 1.3312 TB/s |
| Usable HBM ceiling | About 1.26 TB/s | About 5% refresh overhead |
| HBM at 6.0 GHz | 1.536 TB/s | Reference point |
| Alignment | 256 B sector | Unaligned read 2×, unaligned write about 50× (read-modify-write) |
| DMA FIFO | 4 deep (`ResourceId.DMA_FIFO`) | |
| PCIe | Gen5 x16 | 64 GB/s peak |

### Compiler and runtime debt (`Compiler`)

- **Snapshot fields:** `rev`, `sram_reserve`, and `extra_sync`.
- **DM page packing:**
    - `dm_ppn_subunits = 2` half-PPNs.
    - `enforce_ppn` is opt-in on `Compiler()`, and `Compiler.rngd()` enables it.
- **Lowering overheads:**
    - `Main` `TransposedDim1Broadcast` serialization.
    - `Sub` `to_trf` fill scaling through `sub_trf_scale`.
- **Target:** `Compiler.ideal()` with $\alpha = 0$ and `enforce_ppn = False`.
- **Helpers:**
    - `Compiler.dm_limit(machine)` caps usable per-chip DM. It allows `0` when the reserve leaves zero bytes.
    - `Compiler.ppn_bytes(machine)` and `Compiler.ppn_limit(machine)` derive chip-wide page bytes from `machine.chip` (`slices * cluster.pe.sram.page`).

### Physics-only realized floor (`FloorScope`)

`cost.floor(schedule, visa, shape, machine)` computes the **realized vISA floor** (`FloorScope.REALIZED`).

- It runs over lowered vISA IR work items.
- It is distinct from the logical workload floor (`FloorScope.LOGICAL`), which ignores lowered layout and expansion.
- It propagates `FloorScope` onto `Certified`, `FloorHierarchy`, and CLI outputs.

It combines three bounds, all using physical peaks only:

- **Roofline compute ceilings** [[Williams et al. 2009](#references)].
    - Models RNGD's single shared physical DPE and single shared physical VE per slice.
    - Uses execution duration $t_i$ and multiplicity $n_i$:

        $$
        \sum_i n_i \, t_i
        $$
- **Red-blue pebble SRAM I/O bounds** [[Hong & Kung 1981](#references), [Ballard et al. 2011](#references)].
- **Collective link bounds** [[Irony et al. 2004](#references)].

The floor never accepts `Compiler` ($\alpha = 0$ by construction). Compiler regressions therefore never masquerade as hardware limits.

### Timeline estimator

- `cost.events.expand` builds a coordinate-indexed `EventGraph`, with exact dataflow and cross-scope broadcast and join edges.
- One duration formula prices every hardware block as an interval.
- A chronological five-engine discrete-event timeline [[Baccelli et al. 1992](#references)] evaluates bounded fixed-point contention.
    - It reports an explicit `Convergence`: `CONVERGED`, `OSCILLATING`, or `BUDGET_EXHAUSTED`.
    - It reports hardware time and `compiler_gap` separately.
- `compiler_gap` measures modeled compiler-parameter sensitivity on the given graph:
    - `extra_sync`,
    - `sram_reserve` spill,
    - `branch_dispatch`, and
    - lowering rate scales.
- It is distinct from the Stage 2 explicit lowering debt.

## 5. Global search

Search separates four jobs:

- problem formulation (`program`),
- CP-SAT solving (`solver`),
- bottleneck diagnosis (`analyze`), and
- independent proof checking (`certify`).

Prose, equations, and code share one vocabulary: seven canonical terms, one `Demand`, and four `Law` variants.

### Canonical vocabulary

| Term | Role |
| --- | --- |
| `Program` | Mathematical program `(variables, parameters, constraints, objective)` built from `(ScheduleIr, VisaIr, Envelope, Target)` |
| `Operation` | One schedulable leaf `Op` keyed by `OpId` |
| `Choice` | One legal realization (`LayoutChoice(in_layouts, out_layout, work)`, unit, bus, memory, tile, shift cap) |
| `ResourceId` | One bounded hardware pool (`Main`, `Sub`, `Dpe`, `Ve`, `Tdma`, `Pdma`, `Pcie`, `HbmBus`, `Dm`, `DmPpn`, `DmPort`, `Switch`, `DmaFifo`, `Trf`, `Vrf`, `SliceDm`) |
| `Shape` | One runtime extent point $s$ inside an `Envelope` |
| `Demand` | Resource occupation over its active interval (see Resource capacity below) |
| `Constraint` | Four-variant constraint union: `Duration`, `Precedence`, `Capacity`, `Allowed` |
| `Solution` | Witness `(sequence, tensor, method)` mapping each operation to its solved schedule, layout/boundary transfers, execution method, and per-shape timing and modulo bounds |
| `Proof` | Inductive certificate tree `Leaf(envelope, derivation, solution) | Split(axis, threshold, then_proof, else_proof)` |

### Operational semantics and the 3-axis rewrite calculus

- External schedules keep readable `Empty`, `Op`, `Fold`, and `Branch` blocks with zero `Reshape` or `Noop` nodes.
- Every single-regime transformation executes through 13 pure monadic rewrites under `ir/schedule/rewrites/{sequence,tensor,method}` (`apply` / `replay` over `Result`, `Derivation`, and `fold` with zero pipeline `raise ValueError`) — never via an uncertified imperative synthesizer — and preserves value-producing dependencies, reduction order, and carried state across all valid runtime extents.
- Rewrites and search spaces align 1:1 across **three orthogonal axes `(Sequence, Tensor, Method)`** mirroring Rust (`Sequencer`, `Tensor`, `Method`), Python `ir/schedule/rewrites/{sequence,tensor,method}`, and `search/space/{sequence,tensor,method}` over one shared `Mapping` algebra (`Symbol`, `Stride`, `Modulo`, `Padding`, `Pair`, `Broadcast`, `Shift`):

| Axis | Primitives (13 total) | Soundness invariant |
| --- | --- | --- |
| **1. Sequence** (`rewrites/sequence`, 9) | `Tile`, `Split`, `Fuse`, `Fission`, `Interchange`, `Elide`, `Hoist`, `Shift`, `Reorder` | Preserves loop-carried reductions, SSA def-before-use, precedence (display below), exact $(q, r)$ periodic wrap occupancy, and `1+n+1` peeling via `Range<Axis>::tiled::<N>()`. Multi-regime `Branch` composition lives strictly in `Partition` and the inductive `Proof` tree (zero `CaseSplit` in `Rewrite`). |
| **2. Tensor** (`rewrites/tensor`, 3) | `Relayout`, `InsertTransfer`, `RemoveTransfer` | Enforces per-chip DM, per-slice DM (`<= 512 KiB`), `TRF <= 32 KiB`, `VRF <= 7 KiB`, and `256 B` HBM alignment on every shape. Rewrites nameless `ValueType` via `Relayout(val, layout)`, inserts minimal unified `Transfer<Dst, Method>` on any `u -> v` edge, and elides matching-layout transfers (`t1 == t2`). |
| **3. Method** (`rewrites/method`, 1) | `Route` | Assigns a legal typed `ExecMethod` (`Direct`, `Switch`, `ClusterSwap`, `HbmMulticast`, `Tdma`, `Pdma`) to an `Op` via `Route(op_id, method)`, keeping illegal combinations unrepresentable. |

Single-witness search pipeline and inductive `Proof` contracts:

- Search executes strictly along one pipeline: `Partition -> LoopNest (Branch-and-Bound) -> Program(variables, parameters, constraints, objective) -> Solution(sequence, tensor, method) -> Derivation`.
- `Proof` is an inductive tree `Leaf(envelope, derivation, solution) | Split(axis, threshold, then_proof, else_proof)` where each `Leaf` carries one `Derivation` (`tuple[Rewrite, ...]`) and its `Solution(sequence, tensor, method)` with zero duplicate replay payloads, and each `Split` lowers directly to a runtime `Branch(axis, threshold, ...)` over disjoint complete `Envelope` covers.
- Candidate generation composes strictly through `Space[T, Proof]` monadic chains (`map`, `bind`, `filter`, `dedup`, `reduce`) paired with `Result` / `Derivation` / `fold` (zero pipeline `raise ValueError`).

Temporal precedence (Sequence axis `Shift`):

$$
\mathrm{end}_{p,s} \le \mathrm{start}_{c,s} + \bigl(\sigma_p - \sigma_c + \delta_{p,c}\bigr) \cdot P_s
$$

Two strict representation invariants bind the Rust and Python boundary across these three axes:

1. **Unique `SwitchConfig` derivation.**
    - `SwitchConfig` is uniquely derived from `(SrcMapping, DstMapping)`, with zero kernel generic widening.
    - Rust `route.rs` derives the fabric route fail-closed at compile time.
    - It is parity-tested against Python `search/space/switch.py`, so illegal switch configurations never reach `Unquote` or `Eval`.
2. **Illegal states are unrepresentable.**
    - Execution methods use typed ADTs (`ir/schedule/method.py`), not unconstrained flags.
    - `Contract` leaves (`Dpe`) accept only `ContractMethod` (`ContractDirect` or `ContractSwitch`, statically pinned to `ComputeUnit.MAIN`).
    - `Contract<..., Sub>` is unrepresentable at both type-check and parse time.
    - Non-`Transfer` leaves never carry mutable `(Main, Sub)` unit choices.

### Disjunctive topology search

Disjunctive topology search evaluates candidate loop nests soundly:

- Only `ProvenInfeasible` topologies are excluded.
- Any `Unknown` topology contributes its dual bound to $L_{\mathrm{global}}$.
- Any `Unknown` topology also demotes the outcome from `Optimal` to `Bounded`.

$$
\begin{aligned}
U_{\mathrm{global}} &= \min_{g \text{ feasible}} U(g), \\
L_{\mathrm{global}} &= \min_{g \notin \mathrm{ProvenInfeasible}} L(g), \\
L_{\mathrm{global}} &\le \mathrm{OPT}_{\mathrm{global}} \le U_{\mathrm{global}}.
\end{aligned}
$$

### Six-layer constraint model

The CP-SAT modulo-scheduling model [[Rau 1994](#references), [Bondhugula et al. 2008](#references)] has six layers. They map 1:1 onto the four `Law` variants.

#### 1. Operation durations (`Duration`)

Each operation $o$ at shape $s$ runs within the steady-state period $P_s$. Its duration $\tau_{o,s}$ is fixed by its selected choice.

$$
\begin{aligned}
0 &\le \mathrm{start}_{o,s} \le \mathrm{end}_{o,s} \le P_s, \\
\mathrm{end}_{o,s} - \mathrm{start}_{o,s} &= \tau_{o,s}(\mathrm{choice}_o).
\end{aligned}
$$

#### 2. Dataflow ordering (`Precedence`)

Producer $p$ finishes before consumer $c$, across a loop-carried distance $\delta_{p,c} \ge 0$:

$$
\mathrm{end}_{p,s} \le \mathrm{start}_{c,s} + \delta_{p,c} \cdot P_s
$$

#### 3. Resource capacity (`Capacity`)

Every hardware pool uses the same `Capacity` and `Demand` primitive.

| Pool class | Resources | Limit and span |
| --- | --- | --- |
| Engines | `Main`, `Sub`, `Dpe`, `Ve`, `Tdma`, `Pdma`, `Pcie`, `Switch` | `limit = 1` over each operation's execution interval. `Dpe` and `Ve` are shared across `Main` and `Sub`. |
| DMA queue | `DmaFifo` | `limit = fifo_depth` over each active DMA operation, with FIFO start-order consistency |
| Register files | `Trf`, `Vrf` | Per slice, `64 KiB` and `7 KiB` live (`8 KiB` physical minus `1 KiB` `vrf_cache`), over active tensor lifetimes |
| Data memory | `Dm`, `DmPpn`, `DmPort` | Per chip, `compiler.dm_limit(machine)`. Page-aligned `ppn_limit(machine)`, with per-allocation rounding. `3`-port DM contention. |

For every demand $d \in D_r$ on resource $r$:

- If `begin` is `None`, the interval starts at $0$.
- If `ends` is empty, the interval extends to $P_s$.

Active occupation never exceeds pool capacity $C_r$:

$$
\begin{gathered}
I_s(d) = \Bigl[\,\mathrm{begin}_s(d),\; \max_{k \in d.\mathrm{ends}} \mathrm{end}_{k,s}\,\Bigr), \\[4pt]
\sum_{\substack{d \in D_r \\ \mathrm{active}(d) \,\land\, t \in I_s(d)}} d.\mathrm{amount} \le C_r \qquad \forall t \in [0, P_s).
\end{gathered}
$$

#### 4. Discrete choices and coupling (`Allowed`)

- Optional demands attach to a specific `Choice`. A demand charges its pool only when that choice is selected.
    - `Main` vs. `Sub`.
    - `Dm` vs. `Hbm`.
    - `HbmBus` takes `amount = 2` for `Uncontended` and `amount = 1` for `Contended`, under `limit = 2`.
- Cross-operation constraints are pure `Allowed` compatibility tables. Examples are shared tile widths and paired carry hoisting:

$$
(\mathrm{choice}_{o_1}, \dots, \mathrm{choice}_{o_k}) \in \mathcal{A}
$$

#### 5. Software pipelining (`Precedence` with shifts)

- Eligible outer-loop operations carry an integer stage shift $\sigma_o$ with $0 \le \sigma_o \le \sigma^{\max}_o$.
- The shift relaxes precedence by $(\sigma_p - \sigma_c + \delta_{p,c}) \cdot P_s$.
- A wrapped demand with carry distance $\delta_d$ spans an absolute lifetime $[a, b)$.
- That lifetime splits into $q$ full-period copies plus a circular remainder $r$:

$$
\begin{aligned}
a &= \mathrm{start}_{p,s}, \\
b &= \max\!\Bigl(\mathrm{end}_{p,s},\; \max_{c}\bigl(\mathrm{end}_{c,s} + (\sigma_p - \sigma_c + \delta_d) P_s\bigr)\Bigr), \\
b - a &= q \cdot P_s + r, \qquad 0 \le r < P_s.
\end{aligned}
$$

- This exact $(q, r)$ split models tight cross-iteration wraps. It does not over-constrain cases where the wrapped end phase precedes the start phase.
- Every assignment records `prologue` and `epilogue` durations unconditionally.
- Code generation emits `1+n+1` Rust loops that match $N$-layer elapsed time:

$$
T_{\mathrm{total}}(N) = T_{\mathrm{prologue}} + (N - 1) \cdot P_s + T_{\mathrm{epilogue}}
$$

- The solver objective selects inside CP-SAT between two forms:
    - steady-state period $P_s / T^*(s)$, and
    - finite-execution latency $T_{\mathrm{total}}(N) / (N \cdot T^*(s))$.

#### 6. Multi-shape regret and envelope covers

Across a multi-shape region $S$, the solver minimizes relative minimax regret against each corner's solved optimum $T^*(s)$:

$$
\min \; \max_{s \in S} \frac{P_s}{T^*(s)}
$$

- On single-shape solves, $T^*(s)$ falls back to $\mathrm{floor}(s)$.
- Relative regret keeps shapes with loose floors from dominating shapes with tight floors.
- Physical headroom $\max_s \bigl(P_s / \mathrm{floor}(s)\bigr)$ is tracked separately.

Across a continuous 1D or 2D `Envelope`, parametric partitioning [[Acevedo & Pistikopoulos 1999](#references), [Dua & Pistikopoulos 2000](#references), [Bemporad et al. 2000](#references)] builds a critical-region cover. It does not assume monotonicity.

- **Breakpoints:** collect all exact endpoints, capacity thresholds, and tile-ceiling jumps without silent truncation.
    - Tile-ceiling jumps are $k \cdot \text{tile}$ and $k \cdot \text{tile} + 1$.
- **Split proposal vs. validation:** proposing a split is separate from validating the cover.
    - Validation checks every candidate by choice-pinned solving against all program laws.
- **Interior CEGIS rounds:** up to two rounds.
    - Scan interior breakpoints and midpoints for excess floor headroom.
    - Solve at the worst interior point.
    - Re-partition around any strictly faster schedule.

### Single-scheduler lowering

CP-SAT is the sole scheduler across discrete choices, modulo pipelining, and statement ordering. There are zero post-CP-SAT scheduling heuristics and zero ad-hoc start-weight magic constants.

1. **Four-Law constraints and FIFO consistency.** CP-SAT enforces:
    - `Duration`,
    - `Precedence`,
    - `Capacity`, which includes exact GCD scaling, `limit = 0` soundness, shared `Ve`, per-chip `Dm` and `DmPpn`, and FIFO start-order consistency for queued async transfers, and
    - `Allowed`.
2. **Lexicographic tuple objective `(z, sum(shifts), sum(start))`.**
    - **Primary:** minimize minimax regret $z$, or finite-execution latency.
    - **Secondary:** minimize unnecessary modulo shifts (`sum(shifts)`).
        - Optimal $z$ and per-shape periods $P_s$ are pinned as hard upper bounds, so makespan never regresses by even one tick.
    - **Tertiary:** minimize unweighted `sum(start)`.
        - Optimal $z$, $P_s$, and the shift sum are pinned.
        - This is pure ASAP slack compaction, with no magic engine weights.
3. **Pure fail-closed topological lowering (`order_bundles`).**
    - Synthesis lowers the `start` ticks that CP-SAT solved into an SSA-valid Rust statement order.
    - It uses Kahn's topological sort, keyed strictly by `(start_tick, kind_tie_break, index)`.
    - The tie-break order is `Pdma < Tdma < Compute < Fold`, and it applies only to exact `start_tick` ties. It never overrides a solved `start`.
    - Cyclic bundle dependencies return `Err(Violation)` fail-closed.

### Floor hierarchy and counterfactuals

Reusing the same `Law` set and region solver, `search.analyze` enables constraints one at a time. This builds a monotone ladder:

$$
F_0 \le F_1 \le F_2 \le F_3 \le F_4 \le U
$$

| Level | Added constraints | What a gap reveals |
| --- | --- | --- |
| $F_0$ | Physics-only floor | Pure Roofline, SRAM I/O, and link ceilings |
| $F_1$ | `Precedence` | Dataflow critical-path serialization |
| $F_2$ | Engines, `HbmBus`, `DmaFifo` | Engine contention and HBM bus sharing |
| $F_3$ | `Dm`, `Trf`, `Vrf` | On-chip memory and register pressure |
| $F_4$ | `Allowed` | Cross-operation tiling and hoisting coupling |

- Each adjacent step reports a sound gap interval:

    $$
    \bigl[\max(0,\; L_i - U_{i-1}),\; U_i - L_{i-1}\bigr]
    $$

- Lower bounds are never clamped to the primal.
- Any breach, $L_i > U_i + 1\,\text{ns}$, returns `Err(InvariantViolation)`.
- Counterfactual relaxation returns a sound gain interval between the baseline and the relaxed stage.
    - It scales a pool (`dm_scale >= 1.0`) or drops a law class.
    - It returns `None` whenever either side is `Unknown`, so uncertainty never collapses to zero gain.

### Trusted computing base and guarantee boundaries

`search/certify.py` is the sole trusted computing base (**TCB**) [[Pnueli et al. 1998](#references), [McConnell et al. 2011](#references)].

- It works with `search/cover.py` and `search/proof.py`, walking the inductive `Proof = Leaf | Split` tree and replaying each `Leaf`'s typed `Derivation` forward through `ir/schedule/rewrites` (`replay`).
- It never imports `search/solver`, `ortools`, or `optimization.csp`.
- It checks two things:
    - **Modeled solution legality:** all four `Law`s, exact $(q, r)$ periodic wrap occupancy, unconditional modulo bounds, and disjoint complete `Envelope` covers across `Split` nodes.
    - **Forward proof replay and realization equivalence** (`search/proof.py::check_realization`): replays every `Leaf.derivation` forward from the source `ScheduleIr` (`replay(source, derivation) == emitted`) and verifies each rewrite's local side condition, `Solution(sequence, tensor, method)` choices, and SSA scope.
- It issues a `Certified` witness, consumed directly by `unquote(certified)`.

**Forward proof-carrying `Certify` pipeline.**

- `Schedule` emits `Certificate = (proof, dual_lower, primal_upper, cover_complete)` where `proof: Proof = Leaf(envelope, derivation, solution) | Split(axis, threshold, then_proof, else_proof)` carries:
    - `derivation`: the single witness sequence of typed 3-axis `Rewrite` steps (`ir/schedule/rewrites/{sequence,tensor,method}`, 13 rules).
    - `solution`: `Solution(sequence, tensor, method)` carrying the solved CP-SAT sequence/shift, tensor layout/transfer, method, and per-shape timing witnesses.
    - `Split`: multi-regime runtime `Branch(axis, threshold, ...)` composition over disjoint `Envelope` halves.
- `search/certify.py` and `search/proof.py` traverse `proof`, replay each `Leaf.derivation` forward from the quoted source `ScheduleIr` via `replay`, and compose `Split` arms into `Branch`.
- Every rewrite's local side condition, the resulting `Law`s, and SSA scope are checked independently before issuing `Certified` for `Unquote`.

Checks in `certify` and `analyze`:

$$
\mathrm{floor}(s) \le P_s \quad \text{on every corner}
$$

$$
L_k \le U_k + 1\,\text{ns} \quad \text{without clamping}
$$

| Guarantee | Owner | Certified by | Boundary |
| --- | --- | --- | --- |
| Modeled assignment legality and realization equivalence | `certify`, `cover`, `proof` | Independent TCB | All four `Law`s, $(q, r)$ wrap, modulo bounds, 3-axis transforms, disjoint `Envelope` cover, and forward derivation replay (`search/proof.py::check_realization` via `replay`). Compiler lowering correctness beyond the modeled IR stays with the Stage 2 to 4 diffs. |
| Floor consistency | `certify`, `analyze` | Independent TCB | Floor and gap checks (display above) |
| Floor soundness | `floor` | Physics derivation | Realized vISA floor (`FloorScope.REALIZED`) with item-level dual-context bound and $\alpha = 0$. Sound if and only if the modeled peaks bound silicon. |
| Solver optimality | `csp`, `partition` | Solver dual check | Dual bounds come from CP-SAT. Any `Unknown` topology demotes `Optimal` to `Bounded`. |
| Device performance | `timeline`, `refine` | Silicon profiler | Interval estimates, subject to Stage 2 to 4 residuals. Ranking holds on calibrated `lost_hits == 0` runs. |

Every solve returns one of five explicit outcomes: `Optimal`, `Bounded`, `ProvenInfeasible`, `Unknown`, or `ModelInvalid`.

## 6. Fault isolation and calibration

- **Measurement boundary:**
    - Accepts only `lost_hits == 0` runs.
    - Requires ABBA interleaving and barrier-delimited windows [[Mytkowicz et al. 2009](#references)].
- **Non-cancelling refutation:**
    - Evaluates every barrier window separately.
    - Reports `(weighted, median, max, worst_shape)`.
    - Tracks pairwise `ranking_accuracy` and counterfactual `delta_error`.
- **Conservation diff:**
    - Matches work graphs by `origin` across adjacent IR stages.
    - Flags extra HBM bytes, extra barriers, transfer downgrades, and PE code overflows.
- **Bounded calibration and classification:**
    - `fit` adjusts `Machine` rates strictly under physical ceilings (`rate <= peak`).
    - When a manual edit outperforms the solver, `classify` labels the cause as one of:
        - `WithinNoise`,
        - `MachineError`,
        - `CoverageGap`,
        - `SolverGap`, or
        - `Ambiguous`.
    - If noise fringes or cancelling window errors prevent a definitive call, `classify` attaches competing hypotheses and a discriminating experiment.

## 7. Certification and proof axioms

Soundness and completeness are enforced as **six proof axioms**. They run across the host test suite under `tests/cpu/`:

- `test_architecture.py`
- `test_formal.py`
- `test_contracts.py`
- `test_completeness.py`
- `test_verification.py`
- `test_soundness_gates.py`
- `test_capacity_gates.py`

1. **Solver, oracle, and certifier equivalence.**
    - On randomized small DAGs, including `0`-op, `0`-tick, `limit = 0`, `limit = 1`, and simultaneous same-span demands.
    - CP-SAT matches an exhaustive oracle on feasibility and optimum.
    - Every solution passes the independent TCB `certify()`.
2. **Resource monotonicity.**
    - Tightening any capacity pool (`Dm`, `DmPpn`, `Trf`, `Vrf`, `DmaFifo`, down to `0`) never expands the feasible set.
    - It never lowers the optimum.
3. **Floor ladder soundness.**
    - Holds across single- and multi-block `Envelope`s, including `Block = 1`, `Branch`, and hoisted carries.
    - Holds on every corner, without clamping:

        $$
        F_0 \le F_1 \le F_2 \le F_3 \le F_4 \le L \le U
        $$
4. **Per-allocation rounding, conservative bound.**
    - Modeled `DmPpn` never underestimates per-allocation page rounding.
    - This holds under scaling, multi-output `Scaled` handles, and disjoint scratch and output lifetimes.
5. **Bijection and realization equivalence.** Host tests check:
    - lossless `ScheduleMapping` round-trips,
    - `verify_cover` guard and regime dispatch,
    - `search/proof.py::check_realization` (forward `replay` derivation equality, assignment choices, units, tiles, shifts, and loop/branch context),
    - `ScopeChecker`,
    - fail-closed `order_bundles` start-order lowering,
    - `SwitchConfig` parity against Rust `route.rs`, and
    - strict `ContractMethod` typestate.
    - Cross-repo Rust checks on `furiosa-opt-models` enforce `quote(unquote(certified)) == certified.schedule`.
    - They also enforce `cargo furiosa-opt check` with zero `*_ops.rs`, for `Empty`, `Op`, `Fold`, and `Branch` schedules using `Range<Axis>::tiled::<N>()` and unified `Transfer<Dst, Method>`.
6. **Physics and compiler separation invariance.**
    - `cost/` contains zero unowned physical or debt constants outside `Machine` and `Compiler`.
    - `cost.floor` is bit-exact invariant to any `Compiler` mutation.

End-to-end checks also cover three areas:

- **SOTA inclusion:** all canonical schedules, including Weight-in-TRF, Act-in-TRF, `shift = 1` prefetch, fission, DM carry, and decode and prefill `Branch`.
- **CEGIS completeness and ambiguity:** `CoverageGap`, `Ambiguous`, `ranking_accuracy`, and `delta_error`.
- **Disjunctive topology optimality.**

## 8. Rejected alternatives

- **VISA-to-VISA search without editable Rust.** It destroys git diffs and manual-edit CEGIS attribution.
- **Hand-annotated op summaries in Schedule IR.** They drift from `ops/`. Leaf work comes from `--dump-visa` and is verified by Stage 2 diffs.
- **Folding compiler debt into `Machine` or `cost.floor`.** It hides compiler regressions inside hardware baselines, and it invalidates the floor whenever the compiler improves.
- **Minimizing $P_s / \mathrm{floor}(s)$ across multi-shape regions.** Loose-floor shapes dominate tight-floor shapes. Multi-shape search minimizes relative regret $P_s / T^*(s)$ instead.
- **Forcing definitive CEGIS labels on noisy boundaries.** It hides confounded diagnoses. Uncertain boundaries emit `Ambiguous` with a discriminating experiment.
- **Whole-step WAPE alone.** Opposite-sign window residuals can cancel, and it ignores pairwise ranking accuracy.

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
