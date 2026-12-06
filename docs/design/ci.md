# CI principles

Check each change once, as it will land, and spend nothing on what did not change.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what a test covers, see [Testing principles](testing.md).

| Principle | Question | Decides |
| --- | --- | --- |
| 1. Guarantee | What does a green run promise? | Pipelines, scopes, required checks |
| 2. Cost | How long does a change wait? | Timeouts, caches, chip scheduling |
| 3. Trust | Whose code can change a result? | Forks, provenance, a step's own output |
| 4. Reproducibility | Can a developer read and run CI locally? | Direct commands, single sources of truth, commented workarounds |

[Structure](#structure) lays out the files and which event runs which workflow.

## 1. Guarantee

`ci.yml` is the only workflow with events of its own besides `report.yml` and `image.yml`; it hands each event to one pipeline, which makes a promise about the tree it checks.
A change lands only on the promise of the merge queue's tree.

| Pipeline | Event | Promises | Scope |
| --- | --- | --- | --- |
| `pr` | `pull_request` | The change passes on its own | `pr` |
| `pr` | `merge_group` | The change passes on main as it lands | `pr` |
| `push` | Push to main | What landed is recorded: measurements and docs | none |
| `schedule` | `schedule` | The whole inventory passes and is measured | `nightly` |
| `tag` | Push of a `v*` tag | The release is built from the tag | none |
| `pr` or `schedule` | `workflow_dispatch` | Run the selected checks without deploying | chosen |

- **The merge queue runs every required check.**
  A pull request is checked at its head, so a change that compiles alone can still break main against a caller another change added meanwhile; only the merge group checks the tree that lands.
- **Fail-closed change-surface classification.**
  `pr / changes` classifies pull-request diffs with `dorny/paths-filter`, which checks both old and new paths on renames, and skips untouched surfaces only for pure documentation or isolated plugin changes.
  Pure documentation changes run `lint / source` alone; isolated `integrations/furiosa-opt-vllm/**` changes build wheels and run vLLM CPU and NPU tests (plus serving benchmarks under `bench`); isolated `integrations/furiosa-opt-sglang/**` changes build wheels and run SGLang CPU and NPU tests.
  Core code roots (`crates/**`, `Cargo.*`, `rust-toolchain.toml`, `clippy.toml`, `pyproject.toml`, `uv.lock`, `.cargo/**`, `.github/**`, `.config/**`, shared `integrations/*.py`, `docs/models/inventory.json`, `docs/serving/index.md`) and a fail-closed catch-all for any other non-doc path, as well as `merge_group`, `workflow_dispatch`, and empty diffs, run the full suite, while `schedule` adds `--all-models` and the long serving workloads.
- **Measurements do not gate.**
  The merge queue does not measure, and the `bench` label only decides whether a pull request is measured.
- **One required verdict check.**
  A job that its `if:` skips reports success to branch protection, so a required job that pure-docs pull requests skip proves nothing.
  When any job inside `lint`, `build`, or `test` fails or is cancelled, GitHub reports that outcome directly on the reusable workflow call; when all jobs inside a call are skipped, it reports `skipped`.
  `pr` therefore keeps one unconditional verdict job (`pr / run`, `if: always()`) verifying `changes` and `lint` succeeded and `build` and `test` matched their expected `success` or `skipped` outcome; require `pr / run` for pull requests and merge groups alike.

## 2. Cost

A change waits only for the work its inputs need, and each job's budget is its timeout.

The cost is wall time, as an author sees it: until a pull request is green, from the merge queue to main, and until green again after one more commit.

- **A timeout is the budget, not a safety net.**
  Each job's `timeout-minutes` is its hot-path budget, so a slower job fails and raising its budget is a reviewed change.
  The cold path is the one case a timeout allows for: a compiler revision whose kernel store is empty, which the `compiler` job probes and the build jobs' budgets follow.
  GitHub keeps every job's duration, so no run reports its own.
- **CPU and NPU tests split across runners; NPU tests lease chips dynamically.**
  `test / cpu` runs framework unit tests (`tests/cpu/`, plus engine Python tests when present under `crates/furiosa-opt-engine/python/tests`) on a chip-free container runner in parallel with `test / npu`, so a test that touches `/dev/rngd` fails immediately if placed under `tests/cpu/`.
  `test / npu` runs each enabled suite (Rust, vLLM, SGLang) in a single pass on an 8-chip runner (`test-threads = 10` in `.config/nextest.toml` for nextest, `-n 10 --dist loadgroup` for pytest), and dynamic device opening (`furiosa_opt_models::tests::open` in Rust, `Device.open` in Python) coordinates concurrent single- and multi-chip tests without chip-class passes.
  Pytest groups tests by module and module-scoped fixture parameters for xdist's `loadgroup` scheduler so tests sharing a server or model stay on one worker; pull requests run representative inventory witnesses while nightly adds `--all-models`.
- **One store in S3, shared across pull requests and events.**
  GitHub's cache was rejected: a pull request's saves reach that pull request alone.
  S3 shares `kernels/` and `sccache/` across runs; on trusted runs, `build` also uploads its Rust test archive to `tmp/<run>-<attempt>/rust.tar.zst` in S3 for fast regional handoff, while wheels (`build-wheel`) and fork Rust test archives (`build-rust`) move through GitHub Actions artifacts.
- **Every trusted run writes, commit by commit.**
  A later push of the same pull request, a stacked pull request and the merge queue then reuse what an earlier run compiled.
- **The engine's tests and the wheel share kernels.**
  The compiler files a kernel under the package being built, so the build copies entries between the two package directories; the compiler verifies each entry's driver and inputs on lookup, so a copy is never used wrongly.

| Cache | Key |
| --- | --- |
| Kernel artifacts | The compiler's: its driver, its knobs and the inputs the kernel read |
| Rust objects | sccache's: the compiler, its arguments and its inputs |

## 3. Trust

A result counts only if code we trust produced it from a step that finished.

- **Runs pin their inputs and verify provenance.**
  `build / compiler` resolves the runner image tag to one immutable OCI digest once per run, reads the expected SHA-256 digest of the verbatim upstream compiler tarball for the pinned `furiosa-opt-std` commit from `SHA256SUMS` on every run, and verifies any cached mirror or fresh download against that digest (`setup/toolchain` verifies the downloaded tarball again before extraction).
  Plugin wheel builds constrain their PEP 517 build backends with `--force-pep517`, jobs check out the commit SHA passed in `ref`, and `setup/checkpoints` requires pinned 40-hex revisions from `docs/models/inventory.json` for every model and test fixture.
- **Forks read, never write.**
  A fork's run gets no secrets and its code produced whatever it would store, so `write` is `false`, `cache/paths` isolates local caches under `/tmp/fork-cache`, S3 reads anonymously, any unpublished compiler, SDK, or Rust test archive travels only as a same-run GitHub artifact, and a miss compiles locally.
- **A fork is reported by main's code.**
  `report.yml` runs on `workflow_run` with main's code, holds the keys, and reads the fork's artifacts as data.
- **A step passes only with its output.**
  The container runner ends a step as passed when its stream to the job pod drops, which minutes of silence trigger.
  Long silent build steps keep the stream alive with a heartbeat and verify their outputs (proc-macro unit tests, `furiosa-opt-engine` and `furiosa-opt-models` doctests, and all three wheels); each enabled suite step in `test / cpu` and `test / npu` emits `completed=true` only after its command exits cleanly, and a final verifier rejects any enabled suite without `outcome == 'success'` and `completed == 'true'` or any disabled suite whose outcome is not `skipped`.

## 4. Reproducibility

CI is an executable, human-first workflow manual: a developer should be able to read any stage top to bottom and run the same commands locally.

- **Run developer commands directly.**
  Invoke the tools developers use (`cargo fmt`, `cargo clippy`, `cargo furiosa-opt nextest`, `cargo furiosa-opt run -p furiosa-opt-python --release --bin stub`, `pytest`, `mkdocs build --strict`) instead of hiding them behind ad-hoc wrapper scripts or custom CI-only environment variables.
- **Keep configuration in one source of truth.**
  `docs/models/inventory.json` holds every pinned checkpoint and test fixture so no workflow hardcodes model IDs or revisions; `cache/paths` exports fork-isolated vs. shared host cache paths in one place; every workflow uses crisp single-word file, job, and input names (`write`, `changes`, `engine`, `serving`, `release`).
- **Keep scripts readable and comment every infrastructure workaround.**
  Separate logical step groups and shell paragraphs with blank lines, and leave a short comment on every step forced by CI infrastructure rather than the build itself (immutable OCI digest pinning, container-runner keepalive heartbeats, branch-protection verdict aggregation, and top-level `workflow_run` or `push.paths` triggers).

## Structure

GitHub reads workflows only from `.github/workflows/` itself, so workflows stay flat, steps carry the hierarchy, and `workflows/` and `actions/` are the only top-level directories under `.github/`.
This index lists each workflow file and action directory (supporting data sits beside each action's `action.yml`):

```text
.github/
├── workflows/
│   # Entrypoints: the only workflows with GitHub event triggers
│   ├── ci.yml          # dispatches PR, merge_group, push, schedule, tag, and manual runs
│   ├── report.yml      # workflow_run: compares PR benchmarks with main's trusted code
│   ├── image.yml       # push.paths on main: builds and pushes the runner container image
│   # Pipelines: called by ci.yml
│   ├── pr.yml          # pull_request and merge_group gate, ending in required pr / run
│   ├── push.yml        # main push: builds Rust reference, records landed metrics, releases docs
│   ├── schedule.yml    # nightly: full build, test, bench, nightly summary, and docs release
│   ├── tag.yml         # v* tag: builds wheels and publishes a GitHub release
│   # Stages: called by pipelines
│   ├── lint.yml        # Rust fmt/clippy, Python lint/repo tests, docs build, link checks
│   ├── build.yml       # compiler/SDK prep, Rust test archive and docs, Python wheels
│   ├── test.yml        # parallel 0-chip CPU and 8-chip NPU test suites
│   ├── bench.yml       # engine forward traces and vLLM serving concurrency sweeps
│   ├── record.yml      # Datadog metric publishing, dashboards, and nightly summaries
│   └── release.yml     # parameterized release target: GitHub Pages docs or tag wheel
└── actions/
    ├── setup/          # run prerequisites and suite execution
    │   ├── compiler/      # resolves compiler pin, verifies SHA256SUMS, mirrors SDK/compiler
    │   ├── toolchain/     # installs Rust SDK, kernel compiler, and nextest (+ constraints.txt)
    │   ├── checkpoints/   # downloads pinned inventory models, fixtures, and reference outputs
    │   └── python-suite/  # installs built wheels in an isolated venv and runs pytest
    ├── cache/          # local and shared build caches
    │   ├── paths/         # exports fork-isolated or shared host cache paths
    │   ├── kernels/       # syncs compiled kernel artifacts with S3
    │   └── sccache/       # configures S3-backed sccache and compiler wrappers
    ├── metrics/        # benchmark collection and reporting
    │   ├── collect/       # extracts trace and sweep records and writes nightly.json
    │   ├── publish/       # posts Datadog series and checks regression budgets
    │   └── dashboard/     # builds and publishes Datadog dashboards (+ build.jq, *.json)
    └── runner/         # self-hosted runner image
        └── image/         # builds and pushes the runner container (+ Dockerfile)
```

- `docs/models/inventory.json` lists the pinned checkpoints, test fixtures, tasks, forward test names, and serving workloads that `setup/checkpoints` downloads and `bench / plan` selects directly.
- `test.yml` runs `cpu` (0-chip) and `npu` (8-chip, with Rust, vLLM, and SGLang steps in order) in parallel.
- `bench.yml` selects checkpoints in `plan` and runs `engine` (forward traces) and `serving` (per-checkpoint concurrency sweeps) in parallel.

A step's data sits beside it: wheel build constraints in `setup/toolchain/`, the dashboard definitions in `metrics/dashboard/`, the job image's Dockerfile in `runner/image/`.

| Pipeline | `lint` | `build` | `test` | `bench` | `record` | `release` |
| --- | --- | --- | --- | --- | --- | --- |
| `pr` | ✅ | ✅ | ✅ | PR with `bench` | | |
| `push` | | ✅ Rust reference | | | ✅ Landed tree | `docs` |
| `schedule` | | ✅ | ✅ | ✅ | ✅ Measurements | `docs` (scheduled only) |
| `tag` | | ✅ Wheels | | | | `wheel` |

`report.yml` runs after `CI` completes and compares a measured pull request with its baseline.
