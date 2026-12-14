# Qwen3-ASR test references

capture.py creates the three safetensors bundles consumed by tests/qwen3_asr.rs from the pinned
Qwen/Qwen3-ASR-1.7B-hf checkpoint. It uses the pinned LibriSpeech “Mr. Quilter” recording from
bezzam/audio_samples; the WAV is SHA-256 checked before capture. The capture runs Transformers on
CPU in float32, computes the padded convolutional frontend and full ASR audio rows, and records a
greedy transcript. PyTorch deterministic mode, one CPU thread, a fixed seed, and greedy generation
make repeated captures reproducible for the installed environment recorded in freeze.txt.

Install CPU PyTorch separately, then install the pinned capture dependencies:

    uv venv --python 3.11 .venv-qwen3-asr-reference
    uv pip install --python .venv-qwen3-asr-reference/bin/python \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==2.7.1
    uv pip install --python .venv-qwen3-asr-reference/bin/python \
      --index-url https://pypi.org/simple \
      -r crates/furiosa-opt-engine/tests/reference/qwen3_asr/requirements.txt

Download the model once at the exact revision and capture into the Rust reference cache:

    export HF_HOME="$HOME/.cache/huggingface"
    export HF_HUB_CACHE="$HF_HOME/hub"
    uvx --from huggingface-hub==0.36.0 hf download Qwen/Qwen3-ASR-1.7B-hf \
      --revision bcd2b5b7f32b480ab5790554cfa8347f246a14f3 \
      --cache-dir "$HF_HUB_CACHE" --include '*.json' '*.safetensors' '*.jinja'

    export FURIOSA_OPT_REFERENCES="$HOME/.cache/furiosa-opt-models"
    .venv-qwen3-asr-reference/bin/python \
      crates/furiosa-opt-engine/tests/reference/qwen3_asr/capture.py \
      --cache-dir "$HF_HUB_CACHE" \
      --output "$FURIOSA_OPT_REFERENCES/references/Qwen--Qwen3-ASR-1.7B-hf@bcd2b5b"

The capture writes inputs.safetensors, outputs.safetensors, encoder.safetensors, the script,
package freeze, and a SHA-256 manifest. The Rust test lookup uses FURIOSA_OPT_REFERENCES when set,
otherwise the XDG cache or HOME cache root. The Pod helper points it to the persistent
/workspace/.cache/furiosa-opt-models cache.
