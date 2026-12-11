# furiosa-opt-mlxcel

The engine as an RNGD plugin for [mlxcel](https://github.com/lablup/mlxcel): a shared library that
mlxcel loads at run time to serve models on RNGD chips.

Neither project links the other. `include/mlxcel_rngd.h` is the whole contract, and `src/ffi.rs`
its declarations in Rust; both are copies of mlxcel's. mlxcel `dlopen`s the library and calls its
one exported symbol, `mlxr_plugin_entry`, which returns a table of functions.

## Division of labour

- **mlxcel** schedules requests, assigns cache blocks to sequences, detokenizes and streams.
- **This library** opens chips, loads a checkpoint as the decoder the registry serves it as,
  allocates its cache and submits its calls. It never chooses a block.

## What it implements

- Loading a checkpoint on one chip, and its limits and cache layout.
- Calls that return each kept row's greedy token ID. A request may take its tokens from an earlier
  call's rows on the device, so decoding does not round-trip tokens through the host.
- Cache import and read: keys and values move between host arrays (BF16, F16 or F32, position by
  position) and a sequence's blocks, for a cache another runtime prefilled.
- Cache export: a cache group's storage as a dma-buf, for a peer device such as an RDMA NIC to
  write directly.

It does not implement scores or hidden-state outputs, adapters, quantized weights, or models that
need more than one chip; it refuses those loads with the reason.

## Build

```bash
cargo furiosa-opt build --release -p furiosa-opt-mlxcel
```

The result is `target/release/libfuriosa_opt_mlxcel.so`. At run time it needs the compiled kernels
(`FURIOSA_OPT_OUT_DIR`, as every use of the engine does) and the checkpoint directory mlxcel passes
it.

## Use

With an mlxcel built with its `rngd-backend` feature:

```bash
MLXCEL_BACKEND=rngd MLXCEL_RNGD_PLUGIN=target/release/libfuriosa_opt_mlxcel.so MLXCEL_RNGD_CHIP=0 \
  mlxcel serve -m <checkpoint directory> --temp 0
```

## Rules of the interface

- No function unwinds across the boundary; a panic is reported as an internal failure, with a
  message the calling thread reads through `last_error`.
- Handles of one device are used from one thread at a time. The device handle holds a lock that
  only makes that rule safe to break.
- After a device failure, the device's handles can only be freed.
