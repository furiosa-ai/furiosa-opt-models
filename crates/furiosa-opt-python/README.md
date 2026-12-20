# furiosa-opt-engine Python package

This project owns the `furiosa-opt-engine` Python distribution: `pyproject.toml` configures its wheel, `python/furiosa_opt_engine` contains the public package and generated type stubs, and `python/tests` checks its shared Python contracts.
Maturin builds this project's `furiosa-opt-python` Rust crate as `furiosa_opt_engine._native` and packages it with the Python sources.

The Rust binding depends on `furiosa-opt-engine`, which owns model loading and execution. The engine does not depend on the binding or link Python. Shared Python container conversion stays independent of serving frameworks; each framework adapter supplies its tensor operations and configuration.

See [Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/), [Using the engine](https://developer.furiosa.ai/furiosa-opt-models/engine/python/), and the [Python reference](https://developer.furiosa.ai/furiosa-opt-models/reference/python/).
