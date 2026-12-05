# Diffusion serving

The plugins expose diffusion pipelines through each framework's native API, while the engine runs supported model computations on RNGD.
Install the framework-specific extra described in [Installation](../getting-started/installation.md) to use these APIs.

| Framework API | Plugin extra | Install guide |
| --- | --- | --- |
| vLLM-Omni | `omni` | [Install vLLM](../getting-started/installation.md#vllm) |
| SGLang Diffusion | `diffusion` | [Install SGLang](../getting-started/installation.md#sglang) |

The currently validated diffusion model is MiniMax H3 FL2VA. See its [profile](minimax-h3.md) for checkpoint revision, request shape, serving commands, and framework-specific limits.
