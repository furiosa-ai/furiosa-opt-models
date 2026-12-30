# Installation

This page installs a serving framework profile, the compiler, and the vLLM or SGLang plugin.
Installing a plugin also builds furiosa-opt-models and compiles every model function.

## Prerequisites

- Linux on x86_64.
- One or more RNGD devices with the RNGD driver of Furiosa SDK 2026.4 or later, installed as described in [Installing Prerequisites](https://developer.furiosa.ai/latest/en/get_started/prerequisites.html); `ls /dev/rngd` then lists the device nodes. The SDK documentation lists driver and firmware versions.
- Access to `/dev/dma_heap/system` for the serving user, which only root has by default; a udev rule such as `SUBSYSTEM=="dma_heap", KERNEL=="system", GROUP="<group>", MODE="0660"` grants it.
- For the vLLM plugin: Python `{{ vllm_project["requires-python"] }}` and the build tools required by vLLM's source distribution.
- For the SGLang plugin: Python `{{ sglang_project["requires-python"] }}`.
- [uv](https://docs.astral.sh/uv/), [rustup](https://rustup.rs/), and the aarch64 toolchain the compiler links the NPU programs with, which it does not ship: `sudo apt install gcc-aarch64-linux-gnu libc6-dev-arm64-cross`.

## Compatibility

| Component | Version |
| --- | --- |
| RNGD driver | Furiosa SDK 2026.4 or later |
| vLLM plugin `furiosa-opt-vllm` {{ vllm_project.version }} | vLLM {{ vllm_version }} `empty` profile, Python `{{ vllm_project["requires-python"] }}` |
| SGLang plugin `furiosa-opt-sglang` {{ sglang_project.version }} | SGLang {{ sglang_version }} `srt_empty` profile, Python `{{ sglang_project["requires-python"] }}` |
| Compiler | The `cargo-furiosa-opt` snapshot of furiosa-opt-preview [`{{ std_rev[:9] }}`](https://github.com/furiosa-ai/furiosa-opt-preview/commit/{{ std_rev }}), which [`Cargo.toml`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/Cargo.toml) pins |

## Install the compiler

This repository pins the tip of furiosa-opt-preview's default branch, `next`, where the next `cargo-furiosa-opt` release lands first: the models use compiler and `furiosa-opt-std` features that the latest release does not have yet. `cargo binstall` installs that snapshot:

```bash
curl -L --proto '=https' --tlsv1.2 -sSf https://raw.githubusercontent.com/cargo-bins/cargo-binstall/main/install-from-binstall-release.sh | bash
cargo binstall --git https://github.com/furiosa-ai/furiosa-opt-preview cargo-furiosa-opt
```

The plugin build runs the compiler by name through `CARGO`.
A compiler of another snapshot refuses the kernels with `this kernel was expanded by rev …, but the driver is rev …`; run the second command again after pulling a change that moves the pin.

## Install a plugin

Clone the repository and create a Python environment for one framework, separate from other serving frameworks:

```bash
git clone https://github.com/furiosa-ai/furiosa-opt-models && cd furiosa-opt-models
uv venv && source .venv/bin/activate
```

Run the install commands of the next sections from the repository root.

### vLLM

<!-- --8<-- [start:vllm] -->
```bash
uv pip install --torch-backend cpu \
  "cmake>=3.26.1" ninja "packaging>=24.2" "setuptools>=77,<81" \
  "setuptools-scm>=8.0" "setuptools-rust>=1.9.0" "torch==2.13.0" wheel jinja2
git clone --depth 1 --branch v{{ vllm_version }} \
  https://github.com/vllm-project/vllm.git /tmp/vllm
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE={{ vllm_version }} \
  uv pip install --torch-backend cpu --no-build-isolation /tmp/vllm
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/furiosa-opt-vllm
```
<!-- --8<-- [end:vllm] -->

The source build uses vLLM's `empty` target. Install from the checked-out tag so setuptools generates dependency metadata using `VLLM_TARGET_DEVICE=empty`; resolving the sdist by package name can use PyPI's precomputed default-CUDA metadata. The empty target selects common framework requirements rather than CPU or CUDA backend dependencies, while the target environment supplies CPU PyTorch. The deployment profile fails if Intel OpenMP or CUDA/NVIDIA runtime packages appear. The plugin package does not declare vLLM, so its installation cannot replace this separately built framework. Installation registers the platform plugin with vLLM.
The `omni` extra, `./integrations/furiosa-opt-vllm[omni]`, installs vLLM-Omni for [diffusion serving](../serving/diffusion.md).
The pinned vLLM-Omni release supports Python 3.10 through 3.13; with this plugin's Python range, its `omni` extra supports Python 3.11 through 3.13. The extra also constrains Whisper's unbounded Numba dependency to versions compatible with these Python releases.

### SGLang

<!-- --8<-- [start:sglang] -->
```bash
git clone --depth 1 --branch v{{ sglang_version }} https://github.com/sgl-project/sglang.git /tmp/sglang
cp /tmp/sglang/python/pyproject_other.toml /tmp/sglang/python/pyproject.toml
rustup toolchain install 1.92.0
RUSTUP_TOOLCHAIN=1.92.0 uv pip install --torch-backend cpu -e "/tmp/sglang/python[srt_empty]"
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/furiosa-opt-sglang
```
<!-- --8<-- [end:sglang] -->

The `srt_empty` source profile compiles a native SGLang extension, so this install requires Cargo from Rust 1.92.0. The profile omits CUDA runtime dependencies, `torch`, and `xgrammar`; it follows the device-agnostic profile used for out-of-tree plugins such as [SGLang TorchTPU](https://github.com/sgl-project/sglang-torchtpu). The Furiosa plugin adds CPU PyTorch 2.14.1, torchvision 0.29.2, `compressed-tensors`, and XGrammar as base dependencies. XGrammar is present in the default installation for the required structured-output implementation, but this plugin currently refuses structured-output options and leaves the grammar backend at SGLang's default; the feature remains unsupported. The plugin package does not declare SGLang, so its installation cannot replace the separately installed framework profile. Installation registers the platform and worker through SGLang's plugin entry points; furiosa-opt-models owns RNGD execution and memory.

The vLLM empty-target build uses CPU PyTorch 2.13.0; the SGLang plugin uses CPU PyTorch 2.14.1 with torchvision 0.29.2. `--torch-backend cpu` selects CPU wheels, whose metadata has no CUDA or NVIDIA runtime dependencies. The PyTorch wheel includes the BSL-1.0 license for SLEEF; its complete license files stay in the wheel and must be preserved if it is redistributed.
The `diffusion` extra installs SGLang's native [diffusion serving](../serving/diffusion.md) APIs:

```bash
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu './integrations/furiosa-opt-sglang[diffusion]'
```

## Verify the installation

To check that the compiled furiosa-opt-models loads, run this command; it imports its types without opening a device:

```bash
python -c "import furiosa_opt_models; print(furiosa_opt_models.Decoder, furiosa_opt_models.Vision, furiosa_opt_models.Audio)"
```

[Quickstart](quickstart.md) checks that a server runs on RNGD.


## Build time

!!! note
    The first build compiles the model functions. Build time depends on the kernel cache and available parallelism; add `-v` to see compilation progress.

uv builds each install in a fresh Python environment, so reinstalling recompiles pyo3 and furiosa-opt-models.
To reuse the previous build, install `maturin` into your environment and add `--no-build-isolation`.

## Next steps

- [Quickstart](quickstart.md)
