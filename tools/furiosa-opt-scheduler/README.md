# furiosa-opt-scheduler

Global schedule search, physical floor analysis, and `OpId`-keyed trace comparison for FuriosaAI RNGD models.
See [Scheduler design](../../docs/design/scheduler.md) for the mental model, mathematical formulation, and TCB guarantees, and [Testing principles](../../docs/design/testing.md) for the test hierarchy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/scheduler-loop-dark.svg">
  <img alt="furiosa-opt-scheduler dual-loop architecture" src="../../docs/assets/scheduler-loop-light.svg">
</picture>

## Package layout

Dependencies point strictly downward across domain layers (`machine -> ir -> cost -> search -> refine -> cli`) over domain-agnostic `structures/` and `optimization/`.

```text
furiosa_opt_scheduler/
├── structures/             # DAG traversal and periodic interval sweep-line peak load
├── optimization/
│   └── csp/                # Direct OR-Tools CP-SAT solver over `Program`
├── machine/                # RNGD hardware physics (`Machine`), compiler debt (`Compiler`), unit-safe time
├── ir/                     # Four-stage IR (`ScheduleIr -> VisaIr -> RlIr -> Trace`) joined by `OpId`
│   ├── mapping/            # 5-level `Mapping` algebra and Rust syntax
│   ├── schedule/           # Canonical SSA `ScheduleIr`, typed `ExecMethod`, 13-rule `rewrite/`, `unquote`
│   ├── visa/               # Compiler `--dump-visa` loader and lowering into `VisaIr`
│   ├── rl/                 # Compiler `rlir-structure` loader into `RlIr`
│   ├── trace/              # `FURIOSA_OPT_PROFILE=trace` TSV parser (`scope=op:{id}`)
│   └── work/               # Shared `Work` algebra and `Memory(dm, slice_dm, trf, vrf)` monoid
├── cost/                   # Single `duration` law, `events`, physics-only `floor`, five-engine `timeline`
├── search/                 # 3-axis `space/`, 4-part `program/`, `solver/`, independent TCB `certify`, `analyze`
│   ├── space/              # Monadic `Space[T, Proof]` over `(Sequence, Tensor, Method)`
│   ├── program/            # `Program(variables, parameters, constraints, objective)`
│   ├── solver/             # `Partition -> LoopNest (B&B) -> CP-SAT -> Derivation`
│   ├── certify.py          # Independent TCB proof checker (zero `solver`/`csp`/`ortools` imports)
│   └── analyze.py          # `F0..F4` floor hierarchy and counterfactual relaxation
├── refine/                 # `OpId`-keyed `compare(timeline, trace)` and cross-stage conservation `diff`
└── cli/                    # `optimize`, `optimize-visa`, `certify`, `analyze`, `compare`, and `diff` CLI commands
```

## Install

```bash
uv pip install -e ./tools/furiosa-opt-scheduler
uv pip install -e "./tools/furiosa-opt-scheduler[dev]"   # host tests & property checks
```

## Quick start

```bash
# Synthesize, certify, and emit verbatim Rust `forward<S>`
furiosa-opt-scheduler optimize \
  --schedule model.schedule.json \
  --visa model.visa.json \
  --axis Row=1..1024 \
  --budget 35s \
  --import "crate::models::my_model::*" \
  --rust-out crates/furiosa-opt-models/src/generated/my_model.rs

# Pick every `choice:<name>` arm of a compiler dump and emit them as Rust constants
furiosa-opt-scheduler optimize-visa \
  --visa kernel.visa.json \
  --rust-out plan.rs \
  --report-out decision.json

# Independently certify a candidate schedule through the TCB
furiosa-opt-scheduler certify \
  --schedule model.schedule.json \
  --visa model.visa.json \
  --candidate candidate.schedule.json \
  --axis Row=1..1024

# Inspect the F0..F4 floor hierarchy and counterfactual DM relaxation
furiosa-opt-scheduler analyze \
  --schedule model.schedule.json \
  --visa model.visa.json \
  --axis Row=1..1024 \
  --dm-scale 2.0

# Join predicted Timeline spans against a silicon trace by OpId
furiosa-opt-scheduler compare \
  --schedule optimized.schedule.json \
  --visa model.visa.json \
  --trace trace.tsv \
  --axis Row=128

# Check physical conservation across adjacent IR stages
furiosa-opt-scheduler diff --upper model.visa.json --lower model.rlir.json

# Run the host verification suite
pytest tools/furiosa-opt-scheduler/tests/cpu -n 16
```
