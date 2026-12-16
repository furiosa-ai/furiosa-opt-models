# Qwen3-TTS test references

`capture.py` creates the six Safetensors fixtures consumed by `tests/qwen3_tts.rs` from the
pinned `Qwen/Qwen3-TTS-12Hz-1.7B-Base` checkpoint. It synthesizes a fixed 0.5 s, 24 kHz chirp in
memory for the speaker encoder and speech-tokenizer encoder, and uses greedy TTS generation for the
talker and decoder stages. No recorded speech file is required. These durations exercise all
compared temporal stages: 46 speaker frames and 7 speech-tokenizer code frames.

The capture dependencies are pinned in `requirements.txt`. Install CPU PyTorch separately, then the
remaining packages. `qwen-tts` also needs `gradio`, `torchaudio`, `soundfile`, `sox`, and `onnxruntime`;
their resolved versions are recorded in the generated `freeze.txt`.

```sh
uv venv --python 3.11 .venv-qwen3-tts-reference
uv pip install --python .venv-qwen3-tts-reference/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1 torchaudio==2.7.1
uv pip install --python .venv-qwen3-tts-reference/bin/python \
  --index-url https://pypi.org/simple \
  -r crates/furiosa-opt-engine/tests/reference/qwen3_tts/requirements.txt
```

To refresh a fixture, capture into a temporary directory:

```sh
hf_home="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
hf_cache="${HF_HUB_CACHE:-$hf_home/hub}"
HF_HOME="$hf_home" HF_HUB_OFFLINE=1 \
  .venv-qwen3-tts-reference/bin/python \
  crates/furiosa-opt-engine/tests/reference/qwen3_tts/capture.py \
  --cache-dir "$hf_cache" \
  --output /tmp/qwen3-tts-reference
```

The command reads the exact revision named in the script and fails if it is absent from the local
Hugging Face cache. It writes the six Safetensors files, `capture.py`, `freeze.txt`, and a SHA-256
`manifest.json`. Only the six runtime files used by Rust tests are checked in. Speaker tests retain
their FP32 assertion inputs, and codec tests retain both FP32 and BF16 references to calibrate the
rounding error bound. The speech-tokenizer encoder retains every BF16 stage expectation and both
independently generated FP32/BF16 codebook oracles; its diagnostic-only FP32 stage arrays are omitted.
Talker tests also preserve both generation oracles.

The six files total 14.3 MB: 5.5 MB for the speech-tokenizer encoder, 7.4 MB for the codec, 1.0 MB
for the speaker, and 0.3 MB for talker/text inputs and outputs. Omitting the encoder's unused FP32
stage arrays saves 11.0 MB (43%) without shortening the inputs or removing a stage assertion.
These generated activations are absent from the model checkpoint, so downloading that checkpoint
cannot replace them. Keeping the assertion inputs embedded makes standard archive runs independent
of a separate fixture download or release.

Rust embeds the fixture bytes in the test binary with `include_bytes!`, so nextest archive runs do
not depend on an external reference cache or release. Tests fetch only the pinned model checkpoint
through the existing checkpoint helper; generated test data adds no global CI checkpoint download.
