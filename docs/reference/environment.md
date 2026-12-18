# Environment variables

Variables that furiosa-opt-models, its build and its runtime read.
Framework variables, such as vLLM's, keep their framework's meaning.

## Build

| Variable | Effect |
| --- | --- |
| `CARGO` | The Cargo that builds the engine during `uv pip install`. Set it to `cargo-furiosa-opt` so model functions compile for RNGD. |
| `FURIOSA_OPT_OUT_DIR` | Directory where `cargo-furiosa-opt` writes and finds compiled kernels. |
| `RUSTFLAGS` | Compiler flags for the build. |

## Runtime

| Variable | Effect |
| --- | --- |
| `FURIOSA_VISIBLE_CHIPS` | Comma-separated chip indices, such as `2,3`. The engine's `Placement.visible` places position `i` on the `i`-th listed chip, and a plugin opens its device index `i` there; the runtime's automatic placement (a Rust `Device::new` of a `Topology`, as the engine's tests open devices) chooses from the listed chips. Unset or empty, position `i` is the `i`-th installed chip in index order, and automatic placement chooses from every installed chip. An explicit engine `Placement` names its own chips. |
| `FURIOSA_OPT_PROFILE` | `info`, `debug` or `trace` records device spans at that level for a tracing subscriber installed before the functions load, as the forward tests' Chrome trace does. Another value prints a warning and runs unprofiled. |

## Tests

Model selection (`--all-models`), [reference outputs](../develop/testing.md#reference-outputs) (`--references`, defaulting to `${XDG_CACHE_HOME:-~/.cache}/furiosa-opt-models/references`), H3 opt-in (`--h3`), and the stub generator's formatter (`--ruff`) are CLI options rather than environment variables.

| Variable | Effect |
| --- | --- |
| `FURIOSA_H3_CHECKPOINT` | Local MiniMax H3 checkpoint root or `FL2VA` directory for the opt-in [H3 reference tests](../develop/testing.md#h3-reference-tests). |
| `FURIOSA_WAN_CHECKPOINT` | Local Wan 2.1 T2V 14B or Wan 2.2 T2V A14B Diffusers snapshot for the [Wan pipeline test](../develop/testing.md#wan-pipeline-test). |
