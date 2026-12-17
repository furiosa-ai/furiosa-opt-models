# furiosa-opt-engine

[![Rust reference](https://img.shields.io/badge/reference-Rust-orange)](https://developer.furiosa.ai/furiosa-opt-models/reference/rust/) [![Python reference](https://img.shields.io/badge/reference-Python-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/python/)

Load furiosa-opt-models checkpoints onto RNGD and run them for a serving frontend: the engine chooses the model a checkpoint loads as, loads its weights into device memory and submits its calls, while the frontend schedules requests and assigns cache blocks.
Frontends call it through the `furiosa_opt_engine` Python package, which the binding crate `furiosa-opt-python` builds.

- [Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/): each frontend plugin installs the engine, the `furiosa_opt_engine` Python package, as a dependency.
- [Using the engine](https://developer.furiosa.ai/furiosa-opt-models/engine/python/)
- [Architecture](https://developer.furiosa.ai/furiosa-opt-models/design/architecture/#4-engine-host-composition): why the engine is shaped this way.

To add a model, follow [Adding a model](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/).

Serving frontends keep scheduling and sampling policy. `sampling` applies their normalized token transforms and request-local RNG history in Rust; `sampling.sample_hbm_batch` is the Python bridge for submitted FP32 logit rows and copies them to the host before sampling.
