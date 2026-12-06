# CI principles

Check each change once, as it will land, and spend nothing on what did not change.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what a test covers, see [Testing principles](testing.md).

| Principle | Question | Decides |
| --- | --- | --- |
| 1. Guarantee | What does a green run promise? | Pipelines, scopes, required checks |
| 2. Cost | How long does a change wait? | Timeouts, caches, chip scheduling |
| 3. Trust | Whose code can change a result? | Forks, provenance, a step's own output |

[Structure](#structure) lays out the files and which event runs which workflow.

## 1. Guarantee

`ci.yml` is the only workflow with events of its own besides `report.yml` and `runner.yml`; it hands each event to one pipeline, which makes a promise about the tree it checks.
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
- **Fail-closed change-surface allowlist.**
  `pr` begins with a `plan` job running `integrations/selection.py` over `git diff --name-status -z <base>...<head>` (capturing both old and new paths on renames and copies) and validates every output field with `jq -e` before exporting it.
  Only a strict allowlist on `pull_request` events skips untouched surfaces: pure documentation (`README.md`, `docs/**/*.md` except `docs/serving/index.md`, `docs/theme/**`, `docs/assets/**`, `mkdocs.yml`, `lychee.toml`, `LICENSE`, `NOTICE`, excluding package `README.md` files under `crates/` or `integrations/`) runs `lint / source` alone; isolated `integrations/furiosa-opt-vllm/**` changes build wheels and run vLLM tests (plus serving benchmarks under `bench`); isolated `integrations/furiosa-opt-sglang/**` changes build wheels and run SGLang tests.
  Everything else (`crates/**`, `Cargo.*`, `.github/**`, `.config/**`, shared `integrations/*.py`, `docs/models/inventory.json`, `docs/serving/index.md`, package READMEs, unknown paths), as well as `merge_group`, `nightly`, missing/empty diffs, or any diff error, fails closed to every surface and every inventory checkpoint, with `nightly` adding the long serving workloads.
- **Measurements do not gate.**
  The merge queue does not measure, and the `bench` label only decides whether a pull request is measured.
- **One required verdict check.**
  A job that its `if:` skips reports success, so a required job the merge group skips proves nothing.
  The lint, build and test workflows each end in a `run` job that checks every upstream job matched its planned `success` or `skipped` outcome and rejects failure, cancellation, and unexpected skips.
  `pr` itself ends in an unconditional `run` job (`pr / run`, `if: always()`) requiring `plan`, `lint`, `build` and `test` all to succeed, so even a failure in `plan` fails the required check; require `pr / run` for pull requests and merge groups alike.

## 2. Cost

A change waits only for the work its inputs need, and each job's budget is its timeout.

The cost is wall time, as an author sees it: until a pull request is green, from the merge queue to main, and until green again after one more commit.

- **A timeout is the budget, not a safety net.**
  Each job's `timeout-minutes` is its hot-path budget, so a slower job fails and raising its budget is a reviewed change.
  The cold path is the one case a timeout allows for: a compiler revision whose kernel store is empty, which the `compiler` job probes and the build jobs' budgets follow.
  GitHub keeps every job's duration, so no run reports its own.
- **Tests run in passes by chip class.**
  A test's chip count N, one of 1, 2, 4 or 8, is its `chipsN` Rust module or pytest marker, and an unmarked test takes one chip.
  A step runs one pass per class N up to the pod's chip count, each with `chips / N` concurrent workers, and worker `k` sees `installed[k*N : (k+1)*N]` as `FURIOSA_VISIBLE_CHIPS`, where `installed` lists the indices of `/dev/rngd/npu<i>mgmt` in numeric order.
  Rust gets its share from the per-class nextest wrappers (`chips1`, `chips2`, `chips4`, `chips8`, invoking `.config/visible --require-devices <N>`), and Python from `integrations/conftest.py` via `--chips <N> --require-devices` in each xdist worker (with `--scope` and `--models` selecting inventory rows).
  Before running passes, Rust validates every chip-class module segment and counts runnable tests per class via `cargo nextest list`, and Python pre-collects each class via `pytest --collect-only`, requiring class 1 to be nonempty and skipping classes 2, 4 and 8 only when zero tests exist.
  The same hook groups Python tests by module and module-scoped fixture parameters for xdist's `loadgroup` scheduler, so tests sharing a module-scoped server or model stay on one worker while distinct configurations and standalone tests run in parallel.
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
  `build / compiler` resolves the runner image tag to one immutable OCI digest once per run, reads the expected SHA-256 digest of the verbatim upstream compiler tarball for the pinned `furiosa-opt-std` commit from `SHA256SUMS` on every run, and verifies any cached mirror or fresh download against that digest (`build/toolchain` verifies the downloaded tarball again before extraction).
  Plugin wheel builds constrain their PEP 517 build backends with `--force-pep517`, every build, test, bench and publish job verifies its checked-out commit matches the requested 40-hex `ref`, and checkpoint downloads require pinned 40-hex revisions from `docs/models/inventory.json`.
- **Forks read, never write.**
  A fork's run gets no secrets and its code produced whatever it would store, so it reads the S3 store anonymously, carries any unpublished compiler, SDK, or Rust test archive only as a same-run GitHub artifact, and compiles on a miss.
- **A fork is reported by main's code.**
  `report.yml` runs on `workflow_run` with main's code, holds the keys, and reads the fork's artifacts as data.
- **A step passes only with its output.**
  The container runner ends a step as passed when its stream to the job pod drops, which minutes of silence trigger.
  A long silent build step prints a line a minute and verifies its outputs (workspace crate test coverage, proc-macro unit tests, `furiosa-opt-engine` and `furiosa-opt-models` doctests, nonempty Rust test archive, and all three wheels); each enabled device test step (Rust, vLLM, SGLang) emits `completed=true` only after every non-empty chip pass exits cleanly, and a final verifier rejects any enabled suite without `outcome == 'success'` and `completed == 'true'` or any disabled suite whose outcome is not `skipped`.

## Structure

GitHub reads workflows only from `.github/workflows/` itself, so workflows stay flat, steps carry the hierarchy, and `workflows/` and `actions/` are the only top-level directories under `.github/`.
This index lists each workflow file and action directory (supporting data sits beside each action's `action.yml`):

```text
.github/
├── workflows/
│   ├── ci.yml, report.yml, runner.yml
│   ├── pr.yml, push.yml, schedule.yml, tag.yml
│   ├── lint.yml, build.yml, test.yml, bench.yml
│   └── record.yml, deploy.yml, publish.yml
└── actions/
    ├── build/     toolchain, compiler, kernels, sccache, nextest
    ├── test/      checkpoints
    ├── report/    metrics, measurements, datadog, landed, dashboard
    └── runner/    image
```

- The first row of `workflows/` holds the only files with events; `ci.yml` calls the pipelines on the second row, and they call the rest.
- `docs/models/inventory.json` lists the checkpoints, Hugging Face `architecture` names, and workloads that `integrations/selection.py` combines with its fail-closed path allowlist in `pr / plan` to select surfaces, checkpoints, and `binary(=forward)` benchmark filters.
- `test.yml` has one RNGD job, with Rust, vLLM and SGLang test steps in that order, followed by the aggregate `run` job.

A step's data sits beside it: wheel build constraints in `build/toolchain/`, the dashboard definitions in `report/dashboard/`, the job image's Dockerfile in `runner/image/`.

| Pipeline | `lint` | `build` | `test` | `bench` | `record` | `deploy` | `publish` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pr` | ✅ | ✅ | ✅ | PR with `bench` | | | |
| `push` | | ✅ Rust reference | | | ✅ Landed tree | ✅ | |
| `schedule` | | ✅ | ✅ | ✅ | ✅ Measurements | ✅ Scheduled only | |
| `tag` | | ✅ Wheels | | | | | ✅ |

`report.yml` runs after CI completes and compares a measured pull request with its baseline.
