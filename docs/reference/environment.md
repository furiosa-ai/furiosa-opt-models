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

### Qwen3-TTS

Variables read by the vLLM-Omni Qwen3-TTS worker (`integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/`):

| Variable | Default | Effect |
| --- | --- | --- |
| `FURIOSA_PE_RANGE` | unset (`0..8`) | Half-chip PE slice opened on the stage's chip, formatted as `lo..hi` or `lo:hi` (for example `0..4` or `4..8`). Enables 4-PE half-chip workers and selects the 4-PE encoder/speaker warmup shapes. |
| `FURIOSA_FAST_TALKER` | `1` | Enables the dense-KV fast talker path (`FastTalkerPe4`). Set to `0` to fall back to the paged-cache talker path. |
| `FURIOSA_DISABLE_FAST_STEP` | `0` | Set to `1` to disable the chained zero-host-sync `fast_step_pe4` launch (talker, on-device first-codebook sampler, 15-step predictor, and asynchronous next-row builder) and run separate decode and predictor calls instead. |
| `FURIOSA_DISABLE_VOICE_CACHE` | `0` | Set to `1` to disable caching computed speaker embeddings and reference codec frames across requests. |
| `FURIOSA_SHARED_VOICE_CACHE_DIR` | unset | Directory path for sharing cached voice embeddings and reference codes across worker processes. Created if absent; ignored when `FURIOSA_DISABLE_VOICE_CACHE=1`. |
| `FURIOSA_PRECOMPUTE_TEXT_TABLE` | `1` | Precomputes the projected talker text-embedding table in HBM at startup. Set to `0` to project text tokens on demand. |
