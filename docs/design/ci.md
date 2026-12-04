# CI principles

- [One entry workflow decides what runs.](#one-entry-workflow-decides-what-runs)
- [Each event guarantees one thing.](#each-event-guarantees-one-thing)
- [The tier sets how much of the inventory runs.](#the-tier-sets-how-much-of-the-inventory-runs)
- [The merge queue checks what lands.](#the-merge-queue-checks-what-lands)
- [Caches are shared by content.](#caches-are-shared-by-content)
- [A result is reused only for the same inputs.](#a-result-is-reused-only-for-the-same-inputs)
- [A step passes only with its output.](#a-step-passes-only-with-its-output)

To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what the tests cover, see [Testing principles](testing.md).

## One entry workflow decides what runs

`ci.yml` maps each event to the jobs it runs; every other workflow takes its inputs and never reads the event.

| Unit | Holds | Lives in |
| --- | --- | --- |
| Entry workflow | Events, and the jobs each runs | `.github/workflows/ci.yml` |
| Reusable workflow | Jobs: what needs a runner, a matrix or an order | `.github/workflows/<name>.yml` |
| Composite action | Steps of a job | `.github/actions/<workflow>/<step>/` |

- GitHub reads workflows only from `.github/workflows/` itself, so workflows stay flat and actions carry the hierarchy: an action's path names the workflow that owns it.
- Two workflows have events of their own:
    - `report.yml` reports pull requests. A fork's run gets no secrets, so main's code, started by `workflow_run`, holds the keys and reads the run's artifacts as data.
    - `runner.yml` builds the image the jobs run in.

## Each event guarantees one thing

| Event | Guarantees | Runs |
| --- | --- | --- |
| `pull_request` | The change passes on its own | Lint, build, test; bench when labeled `bench` |
| `merge_group` | The change passes on main as it lands | Lint, build, test |
| Push to main | What landed is recorded | Report, docs |
| `schedule` | The whole inventory passes and is measured | Build, test, bench, report, docs |
| Push of a `v*` tag | The release is built from the tag | Wheels, publish |
| `workflow_dispatch` | A maintainer reruns a tier | Build, test, bench, report; lint for `pr` |

- A measurement never decides whether a change lands, so the merge queue does not measure.
- The `bench` label is a job condition, not a tier.

## The tier sets how much of the inventory runs

The tier selects rows of `.github/benchmarks.json`: `pr` on pull requests and in the merge queue, `nightly` on the schedule.

- There is no weekly tier: the long workloads run nightly.
- Rust device tests need every checkpoint in both tiers, as they run the ignored device tests too.

## The merge queue checks what lands

A pull request is checked at its head; only the merge group checks it against main as it lands.

- A change that compiles alone can fail there, against a caller that another change added to main meanwhile.
- A job skipped by its `if:` reports success, so a required job that the merge group skips checks nothing.
- Each workflow therefore reports one job, `<workflow> / run`, that fails when any of its jobs failed or was cancelled.
  The ruleset requires `lint / run`, `build / run` and `test / run`.

## Caches are shared by content

Every cache lives in one S3 store, keyed by content and read by every run.

| Cache | Key |
| --- | --- |
| Kernel artifacts | The compiler's: its driver, its knobs and the inputs the kernel read |
| Rust objects | sccache's: the compiler, its arguments and its inputs |

- GitHub's cache cannot be the store: a pull request's saves reach that pull request alone.
- Runs of this repository's code read and write; a fork's pull request only reads, as its code produced whatever it would store.
- The compiler files a kernel under the package being built, so the engine's tests and the wheel would each compile it.
  The build copies entries between the two package directories; a copy is safe because the compiler verifies an entry's driver and inputs on every lookup.

## A result is reused only for the same inputs

A job may skip only when a pass is recorded for a digest of every input it reads.

- Inputs are named by content: a source path by its git tree hash, a checkpoint by its commit, an image by its digest; a branch, tag or `latest` changes without changing the key.
- The digest also covers what the repository does not hold: the compiler revision and the driver and firmware versions.
- Only passes are recorded, so a transient failure never sticks.
- Hashing inputs rather than outputs needs no byte-reproducible build.

## A step passes only with its output

The container runner ends a step as passed when its stream to the job pod drops, which a step silent for minutes triggers.

- A long silent step prints a line a minute, as the engine wheel's build does.
- A step that produces an artifact checks the artifact exists, so a dropped step fails on the next one.
