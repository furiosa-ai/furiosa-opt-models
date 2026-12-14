# furiosa-opt-scheduler

Global schedule search, physical floor analysis, and CEGIS calibration for FuriosaAI RNGD models.
See [Scheduler design](../../docs/design/scheduler.md) for the mathematical model and guarantees, and [Testing principles](../../docs/design/testing.md) for the test hierarchy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/scheduler-loop-dark.svg">
  <img alt="furiosa-opt-scheduler dual-loop CEGIS architecture" src="../../docs/assets/scheduler-loop-light.svg">
</picture>

## Package layout

Dependencies point strictly downward across domain layers (`machine -> ir -> cost -> search -> refine -> cli`) over domain-agnostic `structures/` and `optimization/`.

```text
furiosa_opt_scheduler/
├── structures/             # DAG traversal and periodic interval sweep-line peak load
├── optimization/           # Scalar minimization, breakpoint covers, and CP-SAT
│   ├── scalar.py
│   └── csp/                # CP-SAT rules, capacity, modulo wrap, and objectives
├── machine/                # RNGD hardware physics, compiler debt, and unit-safe time
├── ir/                     # ScheduleIr, VisaIr, and RlIr loaders, layouts, and work graph
│   ├── rl/                 # Compiler rlir-structure loader and schema
│   ├── schedule/           # Schedule AST, tensor layouts, and Rust renderer
│   └── visa/               # Compiler --dump-visa schema, spans, lowering, and liveness
├── cost/                   # Physics-only lower bounds, block durations, and timeline estimator
├── search/                 # Scheduling program, solver, floor ladder, and TCB proof checker
│   ├── program/            # Declarative laws, spacetime/, choices, loops, and fission
│   └── solver/             # CP-SAT adapter, partition/ (sweep/validate/cegis), and synthesize/
├── refine/                 # Measurement boundary, conservation diffs, rate fit, and CEGIS
└── cli/                    # Symmetric `scheduler` and `refiner` CLI commands
```

## Install

```bash
uv pip install -e ./tools/furiosa-opt-scheduler
uv pip install -e "./tools/furiosa-opt-scheduler[dev]"   # host tests & fuzzing
```

## Quick start

```bash
# Synthesize an editable Rust schedule (Stage 1)
cargo run -p furiosa-opt-models --bin quote -- decoder::prenorm \
  | furiosa-opt-scheduler scheduler solve --visa prenorm.visa.json --budget 5s \
  > crates/furiosa-opt-models/src/schedule/decoder/prenorm.rs

# Inspect the F0..F4 floor ladder and counterfactual DM relaxation
cargo run -p furiosa-opt-models --bin quote -- decoder::prenorm \
  | furiosa-opt-scheduler scheduler analyze --visa prenorm.visa.json --budget 5s --dm-scale 2.0

# Isolate stage residuals, fit rates, and classify manual edits (Stages 2–4)
furiosa-opt-scheduler refiner diff --upper visa.json --lower rlir.json
furiosa-opt-scheduler refiner fit --rlir rlir.json --profile profile.json
furiosa-opt-scheduler refiner classify \
  --base base.json --edited edited.json --visa edited.visa.json \
  --base-profile base.prof.json --edited-profile edited.prof.json

# Run the host verification suite
pytest tools/furiosa-opt-scheduler/tests/cpu
```
