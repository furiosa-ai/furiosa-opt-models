# Rust reference

The reference is built from `main`.

- [`furiosa_opt_kernels`]({{ config.site_url }}api/rust/furiosa_opt_kernels/index.html): numerical operations, modules, model definitions and how weights load.
- [`furiosa_opt_models`]({{ config.site_url }}api/rust/furiosa_opt_models/index.html): the model registry, three-tier (`Storage`, `Host`, `Hbm`) model roots, weight loading and tier transfers, launches and decoder calls. Frameworks call the engine through its Python module ([Python reference](python.md)), so this reference also documents its internal items, for developers adding a model.
