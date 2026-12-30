# furiosa-opt-kernels

[![Kernels reference](https://img.shields.io/badge/reference-Kernels-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/kernels/)

Device computation for RNGD, in six layers: `tensor` < `primitives` < `kernels` < `functional` < `modules` < `models`.
Each layer names only the layers before it. Parameters belong to a module, and each call supplies operands and writable state.

- [Adding a model](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/)
- [Model composition](https://developer.furiosa.ai/furiosa-opt-models/develop/compose/)
- [Testing and benchmarking](https://developer.furiosa.ai/furiosa-opt-models/develop/testing/)
- [Architecture](https://developer.furiosa.ai/furiosa-opt-models/design/architecture/#furiosa-opt-kernels)
