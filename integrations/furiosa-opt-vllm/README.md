# furiosa-opt-vllm

[![Models reference](https://img.shields.io/badge/reference-Models-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/models/)

Use vLLM's Python and HTTP APIs with model functions on RNGD.
The plugin registers the RNGD platform and adapts vLLM requests to `furiosa-opt-models`.
It also includes `RNGDTransferConnector` (`furiosa_opt_vllm.kvlink`) for disaggregated prefill over RDMA with a GPU vLLM instance in either direction; see [Disaggregated prefill](https://developer.furiosa.ai/furiosa-opt-models/serving/disaggregated-prefill/).

- [Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/)
- [Quickstart](https://developer.furiosa.ai/furiosa-opt-models/getting-started/quickstart/)
- [Integrating frameworks](https://developer.furiosa.ai/furiosa-opt-models/develop/frameworks/)
- [vLLM options](https://developer.furiosa.ai/furiosa-opt-models/serving/vllm/)
- [Disaggregated prefill](https://developer.furiosa.ai/furiosa-opt-models/serving/disaggregated-prefill/)
- [Integration tests](https://developer.furiosa.ai/furiosa-opt-models/design/testing/)
