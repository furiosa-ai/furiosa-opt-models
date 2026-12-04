# CI principles

Check each change once, as it will land, and spend nothing on what did not change.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what a test covers, see [Testing principles](testing.md).

| Principle | Question | Decides |
| --- | --- | --- |
| 1. Guarantee | What does a green run promise? | Events, tiers, required checks |
| 2. Efficiency | What does a run spend? | Caches, result reuse |
| 3. Trust | Whose code can change a result? | Forks, secrets, a step's own output |

[Structure](#structure) lays out the files and which event runs which workflow.

## 1. Guarantee

Each event promises one thing, and a change lands only on the promise of the tree it lands as.

| Event | Promises | Tier |
| --- | --- | --- |
| `pull_request` | The change passes on its own | `pr` |
| `merge_group` | The change passes on main as it lands | `pr` |
| Push to main | What landed is recorded: measurements and docs | none |
| `schedule` | The whole inventory passes and is measured | `nightly` |
| Push of a `v*` tag | The release is built from the tag | none |
| `workflow_dispatch` | A maintainer reruns a tier | chosen |

- **The merge queue runs every required check.**
  A pull request is checked at its head, so a change that compiles alone can still break main against a caller another change added meanwhile; only the merge group checks the tree that lands.
- **A tier is a coverage level, not an event.**
  `pr` covers the rows of `benchmarks.json` that every pull request can afford; `nightly` covers all of them.
  The long workloads run nightly rather than weekly: reused results keep them affordable, and a weekly run leaves a regression unseen for up to a week.
- **Measurements do not gate.**
  The merge queue does not measure, and the `bench` label only decides whether a pull request is measured.
- **One required job per workflow.**
  A job that its `if:` skips reports success, so a required job the merge group skips proves nothing.
  Each workflow ends in a `run` job that fails when any of its jobs failed or was cancelled, and the ruleset requires `lint / run`, `build / run` and `test / run`.

## 2. Efficiency

Every run reads one store, and work whose inputs are unchanged is not redone.

| Cache | Key |
| --- | --- |
| Kernel artifacts | The compiler's: its driver, its knobs and the inputs the kernel read |
| Rust objects | sccache's: the compiler, its arguments and its inputs |

- **One store in S3, shared across pull requests and events.**
  GitHub's cache was rejected: a pull request's saves reach that pull request alone.
- **Every trusted run writes, commit by commit.**
  A later push of the same pull request, a stacked pull request and the merge queue then reuse what an earlier run compiled.
- **The engine's tests and the wheel share kernels.**
  The compiler files a kernel under the package being built, so the build copies entries between the two package directories; the compiler verifies each entry's driver and inputs on lookup, so a copy is never used wrongly.
- **A result is reused only for the same inputs.**
  The key digests every input by content: a source path by its git tree hash, a checkpoint by its commit, an image by its digest, plus the compiler revision and the driver and firmware versions.
  Inputs are hashed rather than outputs, which needs no byte-reproducible build, and only passes are recorded, so a transient failure never sticks.

## 3. Trust

A result counts only if code we trust produced it from a step that finished.

- **Forks read, never write.**
  A fork's run gets no secrets and its code produced whatever it would store, so it reads the store anonymously and compiles on a miss.
- **A fork is reported by main's code.**
  `report.yml` runs on `workflow_run` with main's code, holds the keys, and reads the fork's artifacts as data.
- **A step passes only with its output.**
  The container runner ends a step as passed when its stream to the job pod drops, which minutes of silence trigger.
  A long silent step prints a line a minute, and a step that produces an artifact checks the artifact exists.

## Structure

GitHub reads workflows only from `.github/workflows/` itself, so workflows stay flat, steps carry the hierarchy, and `.github/` holds nothing else.

```text
.github/
├── workflows/         jobs; ci.yml is the entry
│   ├── ci.yml         events → workflows
│   ├── lint.yml  build.yml  test.yml  bench.yml
│   ├── report.yml     also the entry for a pull request's report
│   ├── deploy.yml  publish.yml
│   └── runner.yml     entry for the job image
└── actions/           steps, under the workflow that owns them
    ├── build/         toolchain, compiler, kernels, sccache
    ├── test/          checkpoints
    ├── bench/         serving
    ├── report/        metrics, measurements, datadog, landed, dashboard
    └── runner/        image
benchmarks.json        the inventory that tests, measurements and docs read
```

A step's data sits beside it: the dashboard definitions in `report/dashboard/`, the job image's Dockerfile in `runner/image/`.

| Workflow | Does | Runs on | `pull_request` | `merge_group` | Push to main | `schedule` | Tag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lint` | Format, Ruff, docs build | GitHub | ● | ● | | | |
| `build` | Compiler, test binaries, wheels, clippy | CPU | ● | ● | References | ● | Wheels |
| `test` | Rust device tests, framework suites | RNGD | ● | ● | | ● | |
| `bench` | Forward and serving measurements | RNGD | `bench` label | | | ● | |
| `report` | Records and compares measurements | GitHub | `workflow_run` | | ● | ● | |
| `deploy` | Docs site | GitHub | | | ● | ● | |
| `publish` | GitHub release | GitHub | | | | | ● |
