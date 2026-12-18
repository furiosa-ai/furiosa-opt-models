# furiosa-opt-engine's Rust API

furiosa-opt-engine's Rust API documentation is built from `main`, together with the numerical operations and model definitions in furiosa-opt-models.

- [`furiosa_opt_models`]({{ config.site_url }}api/rust/furiosa_opt_models/index.html): numerical operations, modules, model definitions and how weights load.
- [`furiosa_opt_engine`]({{ config.site_url }}api/rust/furiosa_opt_engine/index.html): the model registry, load options, launches and decoder calls.

`furiosa-opt-serve` calls furiosa-opt-engine's Rust API directly; vLLM and SGLang use [furiosa-opt-engine's Python API](python.md). The generated Rust API documentation includes internal items for developers adding a model.
