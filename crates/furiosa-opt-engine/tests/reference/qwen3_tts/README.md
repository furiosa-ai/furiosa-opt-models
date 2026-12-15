# Qwen3-TTS test references

`capture.py` creates the six safetensors files consumed by `tests/qwen3_tts.rs` from the pinned
`Qwen/Qwen3-TTS-12Hz-1.7B-Base` checkpoint. It synthesizes a fixed 24 kHz chirp in memory for the
speaker encoder and speech-tokenizer encoder, and uses greedy TTS generation for the talker and
decoder stages. No recorded speech file is required.

The direct Python dependencies are pinned in `requirements.txt`. Install CPU PyTorch separately,
then install the remaining packages. `qwen-tts` also requires `gradio`, `torchaudio`, `soundfile`,
`sox`, and `onnxruntime`; their resolved versions are recorded in the generated `freeze.txt`.

```sh
uv venv --python 3.11 .venv-qwen3-tts-reference
uv pip install --python .venv-qwen3-tts-reference/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1 torchaudio==2.7.1
uv pip install --python .venv-qwen3-tts-reference/bin/python \
  --index-url https://pypi.org/simple \
  -r crates/furiosa-opt-engine/tests/reference/qwen3_tts/requirements.txt
```

Capture into the cache root used by Rust tests:

```sh
cache_root="${XDG_CACHE_HOME:-$HOME/.cache}/furiosa-opt-models"
hf_home="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
hf_cache="${HF_HUB_CACHE:-$hf_home/hub}"
HF_HOME="$hf_home" HF_HUB_OFFLINE=1 \
  .venv-qwen3-tts-reference/bin/python \
  crates/furiosa-opt-engine/tests/reference/qwen3_tts/capture.py \
  --cache-dir "$hf_cache" \
  --output "$cache_root/references/Qwen--Qwen3-TTS-12Hz-1.7B-Base@fd4b254"
```

The command reads the exact model revision named in the script from the Hugging Face cache; it fails
if that snapshot is missing rather than downloading another copy. It writes `inputs.safetensors`,
`outputs.safetensors`, `text.safetensors`, `speaker.safetensors`, `encoder.safetensors`,
`codec.safetensors`, `capture.py`, `freeze.txt`, and a SHA-256 `manifest.json`. The model capture
runs on CPU. The speech-tokenizer encoder, codec, and speaker files retain FP32 stages and also
record BF16 passes under the `_bf16` suffix. The encoder file stores both FP32 `codes` and
BF16-run `codes_bf16`; Rust compares discrete device codes with that BF16 oracle and reports FP32
code agreement separately. The talker capture includes both FP32 references and matching
BF16-generated rows, hidden states, scores, and codes under that suffix. The latter use BF16 weights
for the speaker embedding and talker, matching the device-loaded checkpoint. `torch`
deterministic mode, a fixed seed, one CPU thread, and greedy generation make repeated captures
reproducible for the recorded `freeze.txt` environment.

The Rust lookup accepts `FURIOSA_OPT_REFERENCES` as the cache root. If unset, it uses
`${XDG_CACHE_HOME:-$HOME/.cache}/furiosa-opt-models`. On the NPU pod, the helper points that
variable at the persistent `/workspace/.cache/furiosa-opt-models` cache unless explicitly
overridden.

The reference release is not part of generic CI checkpoint setup: adding it to the global fixture
inventory would download the large Qwen3-TTS snapshot and references for unrelated jobs. A focused
checkpoint/reference fetch should be wired when these assets are published and a CI job selects
the six ignored Qwen3-TTS device cases.
