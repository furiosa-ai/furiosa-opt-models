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

### Qwen3-ASR

Variables read by the vLLM Qwen3-ASR integration (`integrations/furiosa-opt-vllm/furiosa_opt_vllm/fast_asr.py`):

| Variable | Default | Effect |
| --- | --- | --- |
| `FURIOSA_FAST_ASR` | `1` | Enables the 8-PE fused `FastAsr` engine (dense `64 × 1024` KV cache, zero-host audio splicing, fused `FastAsrMixedLaunch` chunked prefill + decode) and the zero-GIL `RustMelExtractor` `WhisperFeatureExtractor` frontend hook for eligible single-chip `Qwen/Qwen3-ASR-1.7B-hf` runs (`max_model_len <= 1024`, no LoRA / sleep mode / quantization / TP > 1). Set to `0` to fall back to the paged generic decoder and HuggingFace's Python mel extractor. |
