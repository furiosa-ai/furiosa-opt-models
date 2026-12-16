# Qwen3-ASR test references

`capture.py` creates the three compact Safetensors fixtures consumed by `tests/qwen3_asr.rs` from
the pinned `Qwen/Qwen3-ASR-1.7B-hf` checkpoint and the pinned LibriSpeech “Mr. Quilter” recording
from `bezzam/audio_samples`. The WAV is SHA-256 checked before capture. The CPU Transformers run
records the processor prompt, audio rows, greedy transcript, padded convolutional frontend, and
full audio-tower rows. The frontend keeps both the FP32 result and an independent BF16 run
with BF16 weights, input frames, and intermediate activations; the BF16 reference is not a cast
of the FP32 result.

Install CPU PyTorch separately, then the pinned capture dependencies:

```sh
uv venv --python 3.11 .venv-qwen3-asr-reference
uv pip install --python .venv-qwen3-asr-reference/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1
uv pip install --python .venv-qwen3-asr-reference/bin/python \
  --index-url https://pypi.org/simple \
  -r crates/furiosa-opt-engine/tests/reference/qwen3_asr/requirements.txt
```

The capture writes `inputs.safetensors`, `outputs.safetensors`, `encoder.safetensors`, `capture.py`,
`freeze.txt`, and a SHA-256 manifest to the requested output directory. The checked-in fixture
folder contains only the three files consumed by the tests. To refresh them, download the exact
revision into the Hugging Face cache and capture into a temporary directory:

```sh
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
uvx --from huggingface-hub==0.36.0 hf download Qwen/Qwen3-ASR-1.7B-hf \
  --revision bcd2b5b7f32b480ab5790554cfa8347f246a14f3 \
  --cache-dir "$HF_HUB_CACHE" --include '*.json' '*.safetensors' '*.jinja'
.venv-qwen3-asr-reference/bin/python \
  crates/furiosa-opt-engine/tests/reference/qwen3_asr/capture.py \
  --cache-dir "$HF_HUB_CACHE" --output /tmp/qwen3-asr-reference
```

Rust embeds these reference bytes in the test binary with `include_bytes!`; no external release,
cache variable, or runtime reference download is required. The pinned model checkpoint itself is
still fetched through the existing checkpoint helper when needed.
