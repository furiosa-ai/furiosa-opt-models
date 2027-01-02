# furiosa-opt-models

[![Models reference](https://img.shields.io/badge/reference-Models-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/models/)

`furiosa-opt-models` loads supported checkpoints onto RNGD and exposes their model calls. Serving-engine integrations use it through the `furiosa_opt_models` Python package, built by the sibling `furiosa-opt-python` crate.

- [Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/): the vLLM and SGLang plugins install the `furiosa_opt_models` Python package as a dependency.
- [Python usage](https://developer.furiosa.ai/furiosa-opt-models/serving/python/)
- [Architecture](https://developer.furiosa.ai/furiosa-opt-models/design/architecture/#furiosa-opt-models): package responsibilities.

To add a model, follow [Adding a model](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/).
