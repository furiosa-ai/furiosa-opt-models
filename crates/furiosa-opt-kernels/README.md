# furiosa-opt-kernels

[![Kernels reference](https://img.shields.io/badge/reference-Kernels-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/kernels/)

Build NPU functions from numerical operations and reusable module compositions.
Parameters belong to a module, and each call supplies operands and writable state.

- [Adding a model](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/)
- [Model composition](https://developer.furiosa.ai/furiosa-opt-models/develop/compose/)
- [Testing and benchmarking](https://developer.furiosa.ai/furiosa-opt-models/develop/testing/)
- [Architecture](https://developer.furiosa.ai/furiosa-opt-models/design/architecture/#3-device-kernels)

## Repository layout

```text
src/
  lib.rs          Crate root; exports Module
  module.rs       Module<Args> trait
  tensor/         Axes, mappings, storage and quantized layouts
  ops/            Numerical operations
    primitives/   The six device commands an operation is written in
    functional/   Operations over them, such as attention
  modules/        Reusable function structures
    generic/      Layer stacks and choice wrappers
  models/         Model definitions, weight trees, and device entries
```

Add numerical behavior to an operation and connect it through a module composition.
Model definitions choose those compositions and the checkpoint parameters they consume.

