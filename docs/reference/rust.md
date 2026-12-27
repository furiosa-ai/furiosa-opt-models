# Rust reference

The reference is built from `main`.

- [`furiosa_opt_kernels`]({{ config.site_url }}api/rust/furiosa_opt_kernels/index.html): numerical operations, modules, and model definitions.
- [`furiosa_opt_models`]({{ config.site_url }}api/rust/furiosa_opt_models/index.html): the model registry, model roots and tensors in `host::Storage`, `host::Dram` or `device::Dram`, weight loading and memory transfers, launches and decoder calls. Frameworks call furiosa-opt-models through its Python module ([Python reference](python.md)), so this reference also documents its internal items, for developers adding a model.
