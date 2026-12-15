# CI principles

Check each change once, as it will land, and spend nothing on what did not change.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what a test covers, see [Testing principles](testing.md).

| Principle | Question | Decides |
| --- | --- | --- |
| 1. Guarantee | What does a green run promise? | Pipelines, scopes, the required check |
| 2. Cost | How long does a change wait? | Timeouts, caches, chip scheduling |
| 3. Trust | Whose code can change a result? | Forks, pinned inputs, a step's own output |
| 4. Reproducibility | Can a developer run what CI ran? | Commands, sources of truth, workarounds |

[Structure](#structure) lists the files and which pipeline runs which stage.

## 1. Guarantee

`ci.yml` hands each event to one pipeline, and a pipeline promises something about the tree it checks.
A change lands only on the merge queue's promise.

| Pipeline | Event | Promises | Scope |
| --- | --- | --- | --- |
| `pr` | `pull_request` | The change passes on its own | `pr` |
| `pr` | `merge_group` | The change passes on main as it lands | `pr` |
| `push` | Push to main | What landed is recorded: measurements and docs | none |
| `schedule` | `schedule` | The whole inventory passes and is measured | `nightly` |
| `tag` | Push of a `v*` tag | The release is built from the tag | none |
| `pr` or `schedule` | `workflow_dispatch` | Run the selected checks without deploying | chosen |

- **The merge queue checks the tree that lands.**
  A pull request is checked at its head, so a change that passes alone can still break main beside another change; only the merge group checks the tree that lands.
- **A tree is checked once.**
  A pull request that is up to date with main and first in the queue lands the tree its own run passed, so its merge group runs `lint / source` alone.
- **A pull request skips only what its diff cannot reach.**
  A documentation-only diff runs `lint / source` alone; a Python-only diff skips Rust tests; a diff in `furiosa-opt-engine` or `furiosa-opt-python` skips upstream `furiosa-opt-models` device tests; and a diff inside one plugin runs that plugin's tests.
  Every unlisted path fails closed and runs the full suite, so a new directory is never skipped by omission.
- **Measurements do not gate.**
  The merge queue does not measure, and the `bench` label only decides whether a pull request is measured.
- **One check is required, `pr / run`.**
  Branch protection counts a skipped job as passed, so a required job that a documentation-only pull request skips proves nothing.
  `pr / run` always runs, and fails unless each stage ended as the diff requires: passed, or skipped.

## 2. Cost

A change waits only for the work its inputs need.
The cost is wall time as an author sees it: until a pull request is green, and until it is green again after one more commit.

- **A timeout is a budget, not a safety net.**
  Each job's `timeout-minutes` is its expected time on warm caches, so a slower job fails and raising the number is a reviewed change.
  The one allowance is a source tree whose kernels are not stored yet, which may compile every kernel.
- **A test that needs no chip runs without one.**
  `test / cpu` runs beside `test / npu` on a runner with no device, so a host-only test never waits for chips and a test that opens one there fails at once.
- **Device tests run in one pass.**
  Each test opens the chips its topology needs and waits until they are free, so single- and multi-chip tests — including vLLM and SGLang together — share the 8-chip runner through one host lock pool ([Hardware](testing.md#hardware)).
  When Rust device tests fail, downstream Python suites stop immediately instead of holding the runner.
- **A pull request tests one checkpoint per signature.**
  The nightly run tests every checkpoint ([Scope](testing.md#scope)).
- **Caches live in S3, shared by every run.**
  GitHub's cache was rejected because a pull request's saves reach that pull request alone.
  Every trusted run writes, so a later push, a stacked pull request and the merge queue reuse what an earlier run compiled.
- **A tree's kernels are stored apart from every other tree's.**
  The compiler keeps one entry per kernel, so two trees that compile a kernel differently would replace each other's entry on every run.
  Each set is filed under a hash of the Rust sources it was compiled from: trees that agree share a set, and a new tree starts from its base's.

| Cache | Key |
| --- | --- |
| Kernel artifacts | The compiler's: its driver, its knobs and the inputs the kernel read |
| Rust objects | sccache's: the compiler, its arguments and its inputs |

## 3. Trust

A result counts only if code we trust produced it, from inputs we pinned, in a step that finished.

- **Inputs are pinned.**
  A run resolves the runner image to one digest, verifies the compiler against its published checksum, and downloads each checkpoint at the revision the inventory pins.
- **Forks read, never write.**
  A fork's run has no secrets and its code produced whatever it would store, so it reads the shared caches anonymously, keeps its own in a separate directory, and compiles what it misses.
- **Main's code reports a fork.**
  `report.yml` runs after the fork's run with main's code, holds the keys, and reads the fork's artifacts as data.
- **A step passes only with its output.**
  The container runner reports a step as passed when its log stream drops, which minutes of silence cause.
  A long silent step prints a heartbeat, and each test suite must report that it finished before its job passes.

## 4. Reproducibility

CI is a workflow manual that runs: a developer reads a stage top to bottom and runs the same commands locally.
Every step that exists for CI alone moves it away from that, so each one needs a reason.

- **A step runs the developer's command.**
  `cargo fmt`, `cargo furiosa-opt nextest`, `pytest` and `mkdocs build --strict` run as written, with no wrapper script and no variable that only CI sets.
- **A fact has one source.**
  Workflows read checkpoints and their revisions from `docs/models/inventory.json` and name no model themselves.
- **A workaround says why.**
  A step that serves the infrastructure and not the build, such as the pinned image digest, a heartbeat or the verdict job, carries a comment naming the constraint.
- **Files, jobs and inputs take one-word names.**
  `release.yml` takes its target as an input rather than splitting into a file per target.

## Structure

GitHub reads workflows only from `.github/workflows/`, so workflows stay flat and actions carry the hierarchy.
A step's data sits beside its action: the dashboard definitions in `metrics/dashboard/`, the runner's Dockerfile in `runner/image/`.

```text
.github/
├── workflows/
│   # Entrypoints: the workflows an event starts
│   ├── ci.yml          # every pull request, merge group, push, schedule and tag
│   ├── report.yml      # after CI: comments a pull request's measurements
│   ├── image.yml       # a change to the runner image on main: builds it
│   # Pipelines: one per event, called by ci.yml
│   ├── pr.yml          # gates a pull request and a merge group
│   ├── push.yml        # records what landed and deploys the docs
│   ├── schedule.yml    # tests and measures the whole inventory
│   ├── tag.yml         # builds and publishes a release
│   # Stages: called by pipelines
│   ├── lint.yml        # formatting, lints, docs and links
│   ├── build.yml       # compiler, Rust test archive, wheels
│   ├── test.yml        # CPU and NPU suites
│   ├── bench.yml       # engine and serving measurements
│   ├── record.yml      # metrics and dashboards
│   └── release.yml     # docs site or wheels
└── actions/
    ├── setup/          # what a job needs before it runs
    │   ├── compiler/      # pins and verifies the compiler
    │   ├── toolchain/     # installs the SDK, compiler and nextest
    │   ├── checkpoints/   # downloads the inventory's checkpoints and references
    │   └── python-suite/  # installs the wheels and runs pytest
    ├── cache/          # what a run reuses
    │   ├── paths/         # local cache directories, separate for forks
    │   ├── kernels/       # compiled kernels in S3
    │   └── sccache/       # Rust objects in S3
    ├── metrics/        # what a run measured
    │   ├── collect/       # reads traces and sweeps
    │   ├── publish/       # sends metrics and checks budgets
    │   └── dashboard/     # builds the dashboards
    └── runner/         # where jobs run
        └── image/         # the runner's container image
```

| Pipeline | `lint` | `build` | `test` | `bench` | `record` | `release` |
| --- | --- | --- | --- | --- | --- | --- |
| `pr` | ✅ | ✅ | ✅ | PR with `bench` | | |
| `push` | | ✅ Rust reference | | | ✅ Landed tree | `docs` |
| `schedule` | | ✅ | ✅ | ✅ | ✅ Measurements | `docs` (scheduled only) |
| `tag` | | ✅ Wheels | | | | `wheel` |
