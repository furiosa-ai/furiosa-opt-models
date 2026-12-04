# CI principles

Run each check at the earliest event that can fail it, and share compiled inputs with every later run.
Each event guarantees one thing, and build caches use content keys so runs can share them without trusting a previous run's source tree.
To run the checks locally, see [Testing and benchmarking](../develop/testing.md); for what the tests themselves cover, see [Testing principles](testing.md).

## Structure

GitHub runs workflows only from `.github/workflows/` itself, not from its subdirectories, so the workflows stay flat and the composite actions carry the hierarchy.

| Unit | Holds | Lives in |
| --- | --- | --- |
| Entry workflow | The events, and which jobs each event runs | `.github/workflows/ci.yml` |
| Reusable workflow | Jobs: anything that needs a runner, a matrix or an order | `.github/workflows/<name>.yml` |
| Composite action | Steps a job runs | `.github/actions/<workflow>/<step>/` |

- An action lives under the workflow that owns its purpose, so its path names its context even when another workflow calls it.
- The entry selects the tier and passes jobs the inputs they need rather than having each reusable workflow interpret the event.
- Two more workflows have events of their own:
    - `report.yml` reports pull requests, including forks. A fork's run receives no secrets, so a run of main's code, started by `workflow_run`, holds the keys and comments. The report reads the artifacts as data only. In-run reporting on trusted events uses the same measurement action.
    - `runner.yml` builds the image the self-hosted jobs run in.

## Events and tiers

The event decides which jobs run; the tier decides how much of the inventory in `.github/benchmarks.json` a job covers.
Each event guarantees one thing:

| Event | Guarantees | Jobs | Tier |
| --- | --- | --- | --- |
| `pull_request` | The change passes on its own | Lint, build, test; bench if labeled `bench` | `pr` |
| `merge_group` | The change passes on main as it will land | Lint, build, test | `pr` |
| Push to main | What landed is recorded: its measurements and the docs | Build references, report, deploy | Unused |
| `schedule` | The full inventory is verified and measured daily | Build, test, bench, report, deploy | `nightly` |
| Push of a version tag | The released wheel is built from the tagged commit | Build wheels, publish | Unused |
| `workflow_dispatch` | A maintainer can exercise either tier without publishing a release or deploying docs | Build, test, bench, report; lint for `pr` | Selected input |

- The `bench` label decides whether a pull request is measured; it is a job condition, not a tier.
  A merge group carries no labels and is never measured, as a measurement does not decide whether a change lands.
- Nightly runs include the long text workloads. Rust tests run ignored device contracts in either tier, so their prerequisites include checkpoints outside the pull request's framework contract subset.

## Required checks

A merge group runs every required check that a pull request runs.
A pull request is checked on its head, and only the merge group checks it against main as it lands; a change that compiles alone can fail there against a caller another change added to main meanwhile.

- A job that its `if:` skips reports success to a required check.
  A ruleset that requires the jobs of a run that skips them can therefore let a change land without checking the merge group.
- Each required workflow reports one job, `<workflow> / run`, that fails when any of its jobs failed or was cancelled. Require `lint / run`, `build / run` and `test / run` only.
  `bench / run` reports measurements separately and is not required because the bench workflow is not called on every change.

## Caches

The build shares kernel artifacts and Rust objects through the S3 location configured for the repository.
GitHub's cache cannot be that store: a pull request's saves are visible to that pull request alone, and only the default branch's saves reach every run.

| Cache | Key |
| --- | --- |
| Kernel artifacts | The compiler's own: its driver binary, its knobs and the inputs the kernel read. The store groups entries by compiler revision. |
| Rust objects | sccache's: the compiler and its arguments and inputs |

- Only trusted runs write; a fork's pull request reads anonymously when the store permits it and compiles on a miss.
- The compiler files a kernel under the package being built, so the engine's tests and the wheel each compile the same kernel into a directory of their own.
  The build copies missing binary entries between those package directories before compiling.
  The compiler verifies an entry on every lookup: an entry whose driver or inputs differ is compiled again, never used.

## Result reuse

A reusable result would need a digest of every input the job reads, not a branch name, a mutable checkpoint name, or an image tag.
That digest must include the compiler revision, the driver and firmware versions, and the resolved checkpoint and runner image identities as well as the source and workload.
Lookups must reuse only passes, so a transient failure never sticks.
Tree hashes can establish source identity without requiring test binaries to be reproducible byte for byte.

## When a run passes without doing its work

A step that the runner reports as passed may not have run to its end.
A pod killed for memory has reported success on the container runner, leaving the step's output missing, so the wheel job checks for the engine wheel before packaging it.
