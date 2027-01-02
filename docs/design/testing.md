# Testing principles

Guarantee each invariant at the highest level that can hold it, and write a test only when no higher level can.
To run the tests, see [Testing and benchmarking](../develop/testing.md).

| Level | Guarantee | Fails |
| --- | --- | --- |
| 1. Type system | Illegal states do not compile | At build |
| 2. Checked construction | Input is refined once | At the boundary |
| 3. Runtime check | Outside answers are verified on entry | At the boundary |
| 4. Test | A contract that no type or boundary check enforces | In CI |

A level is higher when it fails earlier and covers every caller.

## Level 1: type system

Listed by how much each removes.

| Tool | Example |
| --- | --- |
| Axis-typed shapes | `tensor::live::Rows<const N: usize>` in [`tensor/live.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/live.rs) |
| Const assert | `Live::groups` in [`tensor/live.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/live.rs) |
| Phantom types | `Rows<D, Row>` in [`tensor/rows.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/tensor/rows.rs) |
| Newtypes, enums | `Keep` in [`models/decoder/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/models/decoder/mod.rs) |
| Checked constructors | `Rotary::read` in [`checkpoint/config/common/rotary.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/common/rotary.rs) |
| Typestate | Call order as one type per state |

- Exhaustive `match` makes a new variant a compile error at every use.
- Runtime values need a checked constructor; constants need a const assert.

## Level 2: checked construction

Bytes, configs, framework arguments, driver answers and request fields are untrusted.
Parse each once into a refined type with `TryFrom` or a validating `new`, and name what was refused and why.

- Past the boundary, take the refined type and do not check again.
- Inside it, a violated invariant is a bug: `assert!` it.

## Level 3: runtime check

When no type can hold a value, check it where it enters:
`registry::select`, which `new` of a decoder root calls ([`registry/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs)), rejects a chip count that the chosen model does not run on with `Error::Unsupported`; a level 4 test only pins that the check fires.

## Level 4: tests

A test covers only:

- A parser's accepted and refused inputs.
- A contract with an outside party: hardware, compiler, framework, checkpoint format.
- Numerical agreement with a reference.

### Scope

Test each property at the lowest surface where a caller observes it, named for the guarantee (`test_prefix_cache`), and keep model coverage orthogonal to serving feature coverage so suite cost grows as `O(M) + O(F)` rather than `O(M × F)`.

| Layer | Scaling | Scope |
| --- | --- | --- |
| furiosa-opt-models forward table | `O(M)` | Every inventory checkpoint verified once against its reference |
| Framework adapter smoke | Signatures on PR, `O(M)` on nightly | One representative per unique `(architecture, quantization, serve-flags)` signature by default; every inventory checkpoint with `--all-models` |
| Framework feature contracts | `O(F)` | One witness checkpoint per feature by default, expanding to distinct kernel precision paths (BF16, FP8) under `--all-models` |

| Contract | Surface |
| --- | --- |
| Device kernel | `launch` on a real device, in [`functional/elementwise/add.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/functional/elementwise/add.rs) |
| vLLM behavior | `LLM.generate`, in [`test_generation.py`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/tests/npu/decoder/test_generation.py) |
| SGLang behavior | HTTP endpoints, in [`test_server.py`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/tests/npu/decoder/test_server.py) |
| Parallelism limits | Startup, in [`test_parallelism_config.py`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/tests/cpu/platform/test_parallelism_config.py) |
| Cache transfers | Copy hooks, in [`test_cache.py`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/tests/npu/decoder/test_cache.py) |

Write one generic parameterized contract over a data table rather than duplicating per-model or per-option test functions: adding a checkpoint to `docs/models/inventory.json` (served `models` or ancillary `fixtures`) or a refusal case to a table extends coverage without boilerplate test code.
Use real hardware and the pinned framework version, because a mock shares the code's wrong assumptions.

### Layout

A Rust unit test sits inline, in a `#[cfg(test)] mod tests { ... }` of the file that owns the behavior.
Do not add a `tests.rs`, a `tests/` directory or a `#[path]` module for it; a test file of its own is for an integration test that exercises a public boundary across modules or crates.

Every framework integration suite splits its tests into two mutually exclusive, collectively exhaustive directories:

- `tests/cpu/`: host-only contracts (admission, config refusals, batching, scheduling, host sampling) that never open an RNGD device and run on zero-chip CPU runners.
- `tests/npu/`: hardware contracts that open RNGD devices and run on accelerator runners.

Inside each, a test sits in the directory named after the plugin source it tests: `decoder/`, `encoder/`, `diffusion/` or `platform/`.

Public exports of the installed `furiosa_opt_models` wheel are checked against its type stubs at build time by `mypy.stubtest` (Level 1/2), so they need no separate Python export test.
Optional plugin dependencies required by feature tests (such as diffusion, Mooncake, or NIXL extras) belong in each plugin's `[project.optional-dependencies].test` so adding a feature needs no CI workflow edits.
Shared test infrastructure lives in `tests/integrations/` and enforces that every plugin test file sits in one of those directories and that no two of a plugin share a basename.

### Marks { #marks }

A test is classified along independent axes, each stated in one place, so that no two can disagree:

| Axis | Mark | Stated by |
| --- | --- | --- |
| Tier | `cpu`, `npu` | The test's directory |
| Framework | `vllm`, `sglang` | The plugin that holds the test |
| Model kind | `kind(name=...)` | The test's directory: `decoder/`, `encoder/` or `diffusion/` |
| Serving feature | `feature(name=..., when=...)` | The test, by a row of the [feature table](../serving/index.md#feature-support) |
| Checkpoint | `checkpoint(id=..., source=...)` | The test, by the inventory row it opens; `source` says where its weights come from |

The shared harness in `tests/integrations/` derives the first three at collection, so a test never writes them.
A module that opens one fixed checkpoint names it with `checkpoint(id=...)` and takes the `checkpoint` fixture, which finds it through the model inventory; `source="local"` reads the copy that `--checkpoint` names and skips the test without one.
Marks take keyword arguments, which `-m` selects by. They need pytest 8.3 or later, below 9.2, as each plugin's `test` extra requires.

### Hardware

Never annotate tests with static chip-count marks or statically partition chips per worker.
Rust device tests open hardware through `furiosa_opt_kernels::tests::open` (exposed under the `test-support` feature for downstream crates), queueing behind the shared host FIFO gate until the requested topology is free.
Each Python launch choke point derives the required chip count directly from the launch topology (`tp * dp`, plus separate draft-model chips when placed apart) and opens free chips dynamically through `Device.open` (`tests/integrations/device.py`) using kernel-managed `flock` locks over the same FIFO gate and per-chip lock pool.
Leased chips are bound through `FURIOSA_VISIBLE_CHIPS` for the launch and released only after the process tree exits; if a worker dies abruptly, the kernel releases its locks automatically.

### Oracles { #assert-against-an-oracle }

Never compare with a recording of our own output, or re-implement the code under test.
`adds_elementwise` computes the expected sum on the host in `f32`.

Oracles are Transformers on the same checkpoint, the same request through another path (batched vs single, cache hit vs miss), framework semantics, and the upstream framework's [reference outputs](../develop/testing.md#reference-outputs) when it cannot run beside the test.
Expensive CPU Transformers greedy checks cache top-token probability ratios atomically on disk keyed by checkpoint, revision, config overrides, prompt hash, and reference code hash so vLLM and SGLang share one evaluation without weakening the oracle.

Tolerances are chosen for each comparison, not fitted to past runs:

- Log-probabilities are centered before cosine similarity.
- Require exact greedy tokens across batch compositions only under the invariant option.
- Adaptive-path numerical comparisons need an independent, quantization-matched reference and a tolerance justified for that comparison.

### Rejections

Each way to be refused gets its own case asserting the kind and the reason.

- `refusals_read_no_weight` checks the kind of each refused load choice: `Unsupported` for an architecture the registry does not list or an option its model does not serve, `InvalidData` for a config that no listed size serves.
- `test_refuses_parallelism_at_startup` matches each refused option by name.

## Checklist

Stop at the first yes:

1. A type can make it unrepresentable: do that, no test.
2. The input is untrusted: parse once, test accepted and refused inputs.
3. No type can hold it: check at the boundary, test each refusal.
4. A higher test already covers it: write nothing, delete duplicates.
5. Otherwise write one parameterized contract at the lowest observable boundary, placed in `tests/cpu/` when host-only or `tests/npu/` on dynamically leased hardware, against an oracle.

Speed is measured as [Models](../models/index.md#what-is-measured) describes.
