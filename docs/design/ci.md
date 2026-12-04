# CI principles

Check each change once, as it will land, and spend nothing on what did not change.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what a test covers, see [Testing principles](testing.md).

| Principle | Question | Decides |
| --- | --- | --- |
| 1. Guarantee | What does a green run promise? | Pipelines, scopes, required checks |
| 2. Efficiency | What does a run spend? | Caches, result reuse |
| 3. Trust | Whose code can change a result? | Forks, secrets, a step's own output |

[Structure](#structure) lays out the files and which event runs which workflow.

## 1. Guarantee

Each entry workflow is one pipeline: it names its events and makes a promise about the tree it checks.
A change lands only on the promise of the merge queue's tree.

| Pipeline | Event | Promises | Scope |
| --- | --- | --- | --- |
| `pr` | `pull_request` | The change passes on its own | `pr` |
| `pr` | `merge_group` | The change passes on main as it lands | `pr` |
| `main` | Push to main | What landed is recorded: measurements and docs | none |
| `nightly` | `schedule` | The whole inventory passes and is measured | `nightly` |
| `release` | Push of a `v*` tag | The release is built from the tag | none |
| `pr` or `nightly` | `workflow_dispatch` | Run the selected checks without deploying | chosen |

- **The merge queue runs every required check.**
  A pull request is checked at its head, so a change that compiles alone can still break main against a caller another change added meanwhile; only the merge group checks the tree that lands.
- **A scope selects inventory coverage, not an event.**
  `pr` covers the [model inventory](../models/inventory.json) rows that every pull request can afford; `nightly` covers all of them.
  The long workloads run nightly rather than weekly: reused results keep them affordable, and a weekly run leaves a regression unseen for up to a week.
- **Measurements do not gate.**
  The merge queue does not measure, and the `bench` label only decides whether a pull request is measured.
- **One required job per workflow.**
  A job that its `if:` skips reports success, so a required job the merge group skips proves nothing.
  The lint, build and test workflows each end in a `run` job that rejects failure and cancellation.
  Require `lint / run`, `build / run` and `test / run`; the `pr` workflow reports them for pull requests and merge groups alike.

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

The job summary shows gate wall time, initial queue time, and cache activity.
The trusted completion report records the same measures for unsuccessful attempts and includes the line in existing performance comments, not in a new comment on every push.
For a PR and the merge queue, optional measurements never extend gate wall time.
Merge queue wall time starts when GitHub creates the run, not when the author presses Merge.

| Datadog metric (`furiosa_opt.ci.*`) | Meaning |
| --- | --- |
| `wall_s` | From run creation to the last required check (`workflow:pipeline`), or from the first job start to the last job completion of a named workflow |
| `attempt_wall_s` | Gate wall time from the start of this attempt, excluding time between attempts |
| `queue_s` | Time to the first job start, from run creation for the initial attempt and from attempt start for a rerun |
| `kernels_compiled` | Distinct kernel entries written in each build job after cache restore, including replacements and runs that cannot upload to the store |
| `sccache_misses` | Rust and C compiler cache misses from the build jobs |

Group by `pipeline`, `event`, `attempt`, `temperature`, `workflow` and `conclusion`.
Use `pipeline:merge_queue` for merge-group runs and filter on `conclusion:success` for time to green.
A run is hot when it writes no kernel entries and cold when it writes any.
Incomplete counters are unknown rather than zero.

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
├── workflows/         jobs
│   ├── pr.yml  main.yml  nightly.yml  release.yml   entries: one pipeline each
│   ├── lint.yml  build.yml  test.yml  bench.yml
│   ├── report.yml     trusted completion report
│   ├── record.yml  cost.yml
│   ├── deploy.yml  publish.yml
│   └── runner.yml     entry for the job image
└── actions/           steps, under the workflow that owns them
    ├── build/         toolchain, compiler, kernels, sccache, nextest, cost
    ├── test/          checkpoints
    ├── report/        metrics, measurements, datadog, landed, dashboard, cost
    └── runner/        image
docs/models/inventory.json  checkpoints and workloads
```

A step's data sits beside it: the dashboard definitions in `report/dashboard/`, the job image's Dockerfile in `runner/image/`.

| Pipeline | `lint` | `build` | `test` | `bench` | `record` | `deploy` | `publish` | `cost` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pr` | ✅ | ✅ | ✅ | PR with `bench` | | | | ✅ |
| `main` | | ✅ Rust reference | | | ✅ Landed tree | ✅ | | ✅ |
| `nightly` | | ✅ | ✅ | ✅ | ✅ Measurements | ✅ Scheduled only | | ✅ |
| `release` | | ✅ Wheels | | | | | ✅ | ✅ |

The `report` workflow is separate: it runs after a pipeline completes, publishes cost metrics, and compares measured PRs against their baseline.
