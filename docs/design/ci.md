# CI principles

Check each change once, as it will land, and spend nothing on what did not change.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what a test covers, see [Testing principles](testing.md).

| Principle | Question | Decides |
| --- | --- | --- |
| 1. Guarantee | What does a green run promise? | Pipelines, scopes, required checks |
| 2. Cost | How long does a change wait? | Timeouts, caches, result reuse |
| 3. Trust | Whose code can change a result? | Forks, secrets, a step's own output |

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
- **A scope selects inventory coverage, not an event.**
  `pr` covers the [model inventory](../models/inventory.json) rows that every pull request can afford; `nightly` covers all of them.
  The long workloads run nightly rather than weekly so regressions are caught daily instead of up to a week later.
- **Measurements do not gate.**
  The merge queue does not measure, and the `bench` label only decides whether a pull request is measured.
- **One required job per workflow.**
  A job that its `if:` skips reports success, so a required job the merge group skips proves nothing.
  The lint, build and test workflows each end in a `run` job that rejects failure and cancellation.
  Require `pr / lint / run`, `pr / build / run` and `pr / test / run`; the `pr` pipeline reports them for pull requests and merge groups alike.

## 2. Cost

A change waits only for the work its inputs need, and each job's budget is its timeout.

The cost is wall time, as an author sees it: until a pull request is green, from the merge queue to main, and until green again after one more commit.

- **A timeout is the budget, not a safety net.**
  Each job's `timeout-minutes` is its hot-path budget, so a slower job fails and raising its budget is a reviewed change.
  The cold path is the one case a timeout allows for: a compiler revision whose kernel store lacks completion markers for both Rust and Python builds, which the `compiler` job checks and the build jobs' budgets follow.
  GitHub keeps every job's duration, so no run reports its own.
- **Tests run in passes by chip class.**
  A test's chip count N, one of 1, 2, 4 or 8, is its `chipsN` Rust module or pytest marker, and an unmarked test takes one chip.
  A step runs one pass per class N up to the pod's chip count, each with `chips / N` concurrent workers, and worker `k` sees `installed[k*N : (k+1)*N]` as `FURIOSA_VISIBLE_CHIPS`, where `installed` lists the indices of `/dev/rngd/npu<i>mgmt` in numeric order.
  Rust gets its share from the `visible` nextest wrapper, and Python from `integrations/conftest.py` in each xdist worker.
  The same hook groups Python tests by module and module-scoped fixture parameters for xdist's `loadgroup` scheduler, so tests sharing a module-scoped server or model stay on one worker while distinct configurations and standalone tests run in parallel.
- **One store in S3, shared across pull requests and events.**
  GitHub's cache was rejected: a pull request's saves reach that pull request alone.
- **Every trusted run writes, commit by commit.**
  A later push of the same pull request, a stacked pull request and the merge queue then reuse what an earlier run compiled.
- **The engine's tests and the wheel share kernels.**
  The compiler files a kernel under the package being built, so the build copies entries between the two package directories; the compiler verifies each entry's driver and inputs on lookup, so a copy is never used wrongly.
- **A result is reused only for the same inputs.**
  `build / compiler` resolves the runner image tag to one immutable OCI digest once per run, reads the expected SHA-256 digest of the verbatim upstream compiler tarball for the pinned `furiosa-opt-std` commit from `SHA256SUMS` on every run, verifies any cached mirror or fresh download against that digest (with `build/toolchain` verifying the downloaded tarball again before extraction), and passes the image digest, compiler digest, and SDK locator downstream.
  Each build and pass key digests every participating input: the executed workflow blob from the caller revision (`workflow-ref`), checked git tree hashes of source, tests, actions, nextest installer, and PEP 517 wheel build-backend constraints (`maturin`, `uv-build`, enforced for plugins with `--force-pep517`); the immutable runner image digest; pinned 40-hex checkpoint revisions from `docs/models/inventory.json`; compiler revision and tarball digest; resolved Python environment (`python --version` and `uv pip freeze`); chip count; driver `srcversion`; and per-chip firmware versions.
  If hardware identity cannot be observed, pass reuse and pass recording are disabled for that suite.
  `build.yml` hands consumers keyed transport URIs (`s3://.../builds/<suite>/<key>...` or `gha:build-<suite>-<key>`); `test.yml`, `publish.yml`, and `bench.yml` each verify that the requested 40-hex commit matches `HEAD` and that every artifact locator equals the exact canonical GHA name or configured `CACHE_URI` S3 URI for its suite and key, and `test.yml` requires all four suites to either hit a verified receipt or finish cleanly with a completion output.
  Inputs are hashed rather than outputs, which needs no byte-reproducible build, and only passes are recorded, so a transient failure never sticks.
  Pull-request and merge-group runs skip suites whose pass record exists in S3; nightly and manual runs always execute fresh and refresh the records.

| Cache | Key |
| --- | --- |
| Kernel artifacts | The compiler's: its driver, its knobs and the inputs the kernel read |
| Rust objects | sccache's: the compiler, its arguments and its inputs |
| Test archives and wheels | Checked git tree hashes of the crate or plugin inputs (including READMEs and inventory), Cargo/uv configuration and lockfiles, toolchain, executed build workflow blob (`workflow-ref`), checked-out build actions, build-backend constraints, nextest installer, compiler revision and tarball digest, and immutable runner image digest |
| Device test passes | The build archive or wheel key, executed test workflow blob (`workflow-ref`), checked-out test/action/config/nextest-installer tree hashes, pinned checkpoint revisions (`inventory.json`), resolved Python environment (`python --version` and `uv pip freeze`), scope, chip count, immutable runner image digest, driver `srcversion` and per-chip firmware versions |

## 3. Trust

A result counts only if code we trust produced it from a step that finished.

- **Forks read, never write.**
  A fork's run gets no secrets and its code produced whatever it would store, so it reads the store anonymously and compiles on a miss.
- **A fork is reported by main's code.**
  `report.yml` runs on `workflow_run` with main's code, holds the keys, and reads the fork's artifacts as data.
- **A step passes only with its output.**
  The container runner ends a step as passed when its stream to the job pod drops, which minutes of silence trigger.
  A long silent build step prints a line a minute and checks its produced archive exists; each device test suite emits a `completed=true` output only after every required chip class passed (optional multi-chip classes may be empty and exit with pytest code 5), and both pass recording and the final four-suite verifier reject any miss lacking that output.

## Structure

GitHub reads workflows only from `.github/workflows/` itself, so workflows stay flat, steps carry the hierarchy, and `workflows/` and `actions/` are the only top-level directories under `.github/`.
This index lists each workflow file and action directory (supporting scripts and data sit beside each action's `action.yml`):

```text
.github/
├── workflows/
│   ├── ci.yml, report.yml, runner.yml
│   ├── pr.yml, push.yml, schedule.yml, tag.yml
│   ├── lint.yml, build.yml, test.yml, bench.yml
│   └── record.yml, deploy.yml, publish.yml
└── actions/
    ├── build/     artifact, toolchain, compiler, kernels, sccache, nextest
    ├── test/      checkpoints, pass
    ├── report/    metrics, measurements, datadog, landed, dashboard
    └── runner/    image
```

- The first row of `workflows/` holds the only files with events; `ci.yml` calls the pipelines on the second row, and they call the rest.
- `docs/models/inventory.json` lists the checkpoints and workloads the entries cover.
- `test.yml` has one RNGD job, with models Rust, engine Rust, vLLM and SGLang test steps in that order, followed by the aggregate `run` job.

A step's data sits beside it: the dashboard definitions in `report/dashboard/`, the job image's Dockerfile in `runner/image/`.

| Pipeline | `lint` | `build` | `test` | `bench` | `record` | `deploy` | `publish` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pr` | ✅ | ✅ | ✅ | PR with `bench` | | | |
| `push` | | ✅ Rust reference | | | ✅ Landed tree | ✅ | |
| `schedule` | | ✅ | ✅ | ✅ | ✅ Measurements | ✅ Scheduled only | |
| `tag` | | ✅ Wheels | | | | | ✅ |

`report.yml` runs after CI completes and compares a measured pull request with its baseline.
