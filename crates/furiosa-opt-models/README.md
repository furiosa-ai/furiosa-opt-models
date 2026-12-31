# furiosa-opt-models

[![Models reference](https://img.shields.io/badge/reference-Models-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/models/)

Load `furiosa-opt-kernels` checkpoints onto RNGD and run them for a serving framework: `furiosa-opt-models` chooses the model a checkpoint loads as, loads its weights into device memory and submits its calls, while the framework schedules requests and assigns cache blocks.
Frameworks call it through the `furiosa_opt_models` Python package, which the sibling `furiosa-opt-python` crate builds and packages.

- [Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/): each framework plugin installs the `furiosa_opt_models` Python package as a dependency.
- [Python usage](https://developer.furiosa.ai/furiosa-opt-models/serving/python/)
- [Architecture](https://developer.furiosa.ai/furiosa-opt-models/design/architecture/#furiosa-opt-models): the boundaries and guarantees of host serving.

To add a model, follow [Adding a model](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/).
