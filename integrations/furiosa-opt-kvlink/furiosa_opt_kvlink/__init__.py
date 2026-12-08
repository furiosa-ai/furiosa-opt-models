"""RDMA transport for KV cache blocks between a GPU producer and an RNGD consumer.

- `verbs`: a queue pair over libibverbs whose memory regions are dma-bufs of device memory.
- `npu`, `cuda`: the dma-buf of a range of RNGD DRAM, and of GPU memory.
- `layout`: where each cache block's bytes lie on either side, and the copies a transfer makes.
- `wire`: the messages the two sides exchange on their TCP side channel.
"""
