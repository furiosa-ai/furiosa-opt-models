# furiosa-opt-kvlink

Moves KV cache blocks between a GPU node and an RNGD node over RDMA, without a host copy on either side.
It is the transport under disaggregated prefill: vLLM on a GPU computes a prompt's cache and writes it into the cache of [`furiosa-opt-vllm`](../furiosa-opt-vllm/README.md), which decodes.

The package depends on neither vLLM nor the engine, so the same wheel installs on both nodes.
It needs `libibverbs` with the NIC's provider, and on the GPU node the CUDA driver library.
