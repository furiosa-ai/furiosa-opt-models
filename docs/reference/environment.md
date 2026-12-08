# Environment variables

Variables that furiosa-opt-models, its build and its runtime read.
Framework variables, such as vLLM's, keep their framework's meaning.

## Build

| `CARGO` | The Cargo that builds the engine during `uv pip install`. Set it to `cargo-furiosa-opt` so model functions compile for RNGD. |
| `FURIOSA_OPT_OUT_DIR` | Directory where `cargo-furiosa-opt` writes and finds compiled kernels. |
| `RUSTFLAGS` | Compiler flags for the build. |

## Runtime

| `FURIOSA_VISIBLE_CHIPS` | Comma-separated chip indices, such as `2,3`. The engine's `Placement.visible` places position `i` on the `i`-th listed chip, and a plugin opens its device index `i` there; the runtime's automatic placement (a Rust `Device::new` of a `Topology`, as the engine's tests open devices) chooses from the listed chips. Unset or empty, position `i` is the `i`-th installed chip in index order, and automatic placement chooses from every installed chip. An explicit engine `Placement` names its own chips. |
| `FURIOSA_OPT_PROFILE` | `info`, `debug` or `trace` records device spans at that level for a tracing subscriber installed before the functions load, as the forward tests' Chrome trace does. Another value prints a warning and runs unprofiled. |

## Tests

Pytest options select test coverage (`--all-models`), [reference output location](../develop/testing.md#reference-outputs) (`--references`, defaulting to `${XDG_CACHE_HOME:-~/.cache}/furiosa-opt-models/references`), and feature-specific inputs documented with each test.
The stub generator's `--ruff` option formats generated stubs.
