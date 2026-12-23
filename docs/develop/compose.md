# Model composition

A model is a tree of modules that all implement one trait, `Module`.
The tree also holds the model's weights, which load from a checkpoint by its field names.
It runs on the device whole, or a tile of rows at a time.
The worked example is Mistral NeMo ([`models/decoder/attention/mistral.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/attention/mistral.rs)); to add a model, see [Adding a model](add-model.md).

## The `Module` contract

Every leaf and composite implements one trait, `Module<Args>`, and computes in one `forward`:

```rust
--8<-- "crates/furiosa-opt-kernels/src/module.rs:module"
```

`self` holds weights and constants read from the checkpoint's config at load; `args` carries only what the call needs:

| Role in `args` | Holds | When present |
| --- | --- | --- |
| `input` | The data flowing through, and destinations the caller owns behind `&mut` | Every module |
| `env` | Facts of the call that children read, such as positions, block tables and live rows | Composites that forward call context, as `(input, env)` or `(input, env, state)` |
| `state` | What the call lends for writing, such as KV cache blocks or recurrent state | Stateful modules, as `(input, state)` or `(input, env, state)` |

- A module owns its weights, never its state, so one loaded tree serves any number of requests.
- A stateless module takes only its input (`Module<Input>`), without empty env or unit state placeholders.
- A composite's state is its children's states: `&mut (BodyState, HeadState)` for a pair of stateful children, `&mut [LayerState; N]` for `N` layers.
- A composite that forwards call context passes `env` on as a generic `Env`, so only the module that reads a fact names its type.
- The tree below one `#[device]` entry fuses into one kernel.

## Four kinds of module

| Kind | Location | Examples |
|---|---|---|
| Leaf operation | `ops/` | `Add`, `RmsNorm`, `Linear` |
| Generic combinator | `modules/generic/`, re-exported at the crate root | `Layers`, `Interleave`, `Repeat` |
| Relation | `modules/` | `Attention`, `Residual` |
| Model definition | `models/` | `mistral::Model`, `qwen3::Catalog` |

- Only leaves touch hardware.
- A leaf implements `Module<Args>` over only the operands it uses.
- Combinators and relations hold no model constants; they take their children as type parameters.
- A model definition fixes the constants, such as axis sizes, the layer count and the norm's epsilon.

A composite module gives each child its part of the input and threads the outputs forward; a mismatch fails to compile at that step.
A relation is a composite whose children have named roles: [`Residual`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/modules/residual/mod.rs) computes `x + branch(norm(x))` from a norm, a branch and an add:

```rust
impl<X, Y, Z, O, Env, S, Norm, Branch, Add> Module<(X, Env, S)> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    Branch: for<'y> Module<(&'y Y, Env, S), Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (X, Env, S)) -> O {
        let normalized = self.0.forward(&mut *device, &input);
        let branch = self.1.forward(&mut *device, (&normalized, env, state));
        self.2.forward(device, (&input, &branch))
    }
}
```

## Variant selection

A module has one impl for each argument type it takes, and the compiler picks the impl from the argument and child types.
Nothing dispatches at run time.
These choices are types or values:

- **Weight form:** a type in [`tensor/form`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/form/mod.rs) that says how a weight is stored and restored to values, such as `BlockScaled` under the FP8 [`Block`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/form/fp8.rs) contract or NVFP4's [`Early` and `Late`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/form/nvfp4.rs).
- **Strategy:** a value in [`specialize/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/specialize/mod.rs), such as a contraction's tiling, which the contraction looks up by its shape, or the `Strategy` that attention takes as a parameter.
- **Cache:** `Scatter` has an impl for each cache it writes into, such as a layer's paged blocks.
- **Placement:** a model alias takes `Parallel<N>`, tensor parallelism over `N` chips, as a type, so one alias yields the single-chip and the tensor-parallel model.
- **Rows:** a launch compiles for an envelope of `R` rows, and [`Live<X, R>`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/live.rs) carries the rows a call fills. Leaves bound their loops by these live rows, so one envelope serves any row count up to `R`.

## Traits beside `Module`

Only `forward` acts on the device.
A trait beside it is sound when its implementor's type alone decides what it says.
That leaves two shapes:

- **A public trait maps a data type to types and constants.** `Parallelism` gives a placement's local width and computes nothing, so any module may use it.
- **A private trait maps an operand type to the one step an operation does differently for it.** Flash attention stages whole spans for `Visible`, whose absent keys are a suffix, and clears every span for `Scattered`, whose absent keys may lie anywhere. The caller chooses by the type of the data it holds. The trait's methods act on the device, so it stays inside the operation.

What fails the test goes elsewhere:

| Instead of a trait | When |
|---|---|
| an enum or a const parameter | the cases differ by a value, not by a type |
| impls in the model definition | the impls list one model's sizes |
| a private method of the operation | several `forward` impls share a step |

## One model, top to bottom

NeMo stacks 40 pre-norm layers, normalizes, and projects to logits:

```rust
--8<-- "crates/furiosa-opt-kernels/src/models/decoder/attention/mistral.rs:composition"
```

`MistralForCausalLM` is the catalog's name for the upstream architecture: a template of generic modules, which NeMo's alias fills with sized leaves.
It expands to this nesting:

- `Readout`: `Normalized` over `Backbone`, then the head
    - `Backbone`: the embedding, then `Layers` of 40 layers
        - `PreNorm`: a `Residual` over attention, then a `Residual` over the gated MLP

See [`modules/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/modules/mod.rs) and [`generic/layers.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/modules/generic/layers.rs) for each level.

## The device entry

`module::entry::one` is the single-chip `#[device]` entry that runs a module on the arguments of its launch:

```rust
--8<-- "crates/furiosa-opt-models/src/module.rs:entry"
```

Each launch compiles the entry for its module and argument types, so a model adds no entry of its own.

- **A tensor the module writes must arrive behind `&mut`.** `DeviceSend` binds a tensor behind `&` read-only.
- **Work beyond the model is a module of the launched tree,** never a method of an argument. Qwen3's `rotary_emb`, which prepares the call's attention context, and the `Store` that moves its rows to HBM are modules of its tree.

## Weights and loading

A model's weights are the leaves of its tree.
`furiosa-opt-models` owns all checkpoint loading and tier transfers in [`checkpoint/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/mod.rs) via a crate-internal `Load` trait (stage 1: `Checkpoint -> T<Storage>` or `T<Delta>`) and leaf-level `Transfer` (stage 2: `Storage -> Host / Hbm`, `Host <-> Hbm`, `borrow`, `replace`, `overwrite`).

- **The model and its weights are one type.** A tree is generic over its memory ([`memory.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/memory.rs)): `T<Hbm>` owns its leaves in HBM, and a call borrows it as `T<&Hbm>`, which kernels run on.
- **Direct HBM loads keep nothing on host.** `Storage -> Hbm` streams one leaf at a time from mmap through kernel layout packing into HBM without retaining host copies. Dropping the tree frees that HBM.
- **Fields carry the checkpoint's names.** `Named<"name", M>` names a generic child, as Qwen3's `Named<"embed_tokens", ..>` does ([`qwen3.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/attention/qwen3/mod.rs)). Leaf loaders handle fused projections, config-derived tables, and the scales of the [quantized formats](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/quantization.rs).
- **Loads are strict.** A name the tree reads that the checkpoint lacks fails the load, and so does a checkpoint name that no field reads and no `ignore` prefix covers. A checkpoint that does not match the tree never loads in part.
- **Tying is decided by type.** A size's geometry type fixes whether its head ties to its embedding, and the config must agree, so an untied fine-tune of a tied size is another size type. A tied leaf shares its target's HBM.
- **Overwrites write in place; replacements share unchanged leaves.** [`checkpoint::overwrite`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/mod.rs) parses a partial delta into `T<Delta>` and writes present leaves in place, while `checkpoint::replace` builds a new tree that aliases untouched leaves zero-copy.

## Execution order

`forward` runs a module's whole output before the next module starts.
A decoder runs instead in the order its family's schedule writes, kept in [`schedule/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/schedule/decoder/mod.rs) apart from the tree and its leaves: a leaf computes, the schedule says when.

Attention is a decoder's only step that reads other tokens' rows, so a launch's row tiles meet only there.
`Decoder` runs the loops: the first layer's stores over the embedded tiles, then each layer's attention once and, tile by tile, the work up to the next layer's store or the head.
That work is a `Tokenwise`: the end of one part, a layer after its attention or the embedded rows, then the start of the next, a layer up to its attention's store or the final norm.
A layer shape is cut at its attention, and its weights' landings are placed, only in its `Cut` impl, whose steps the `Tokenwise` impls run.

- **The order is written, not derived.** A schedule is one `forward` of plain loops, so the scheduler gets the order a reader sees. Polled streams kept the order in node state, and the device compile spent minutes on its branches.
- **A weight lands one part ahead of its use, never during an attention.** A paged attention's fold fills most of data memory: an MLP weight live there is refused at allocation. The next layer's projections land between this layer's MLP steps, the output projection's while the attention's last history is in flight.
- **A device loop cannot carry a struct whose fields it also reads apart.** A period loop that carries a staging struct and reads the struct's own stored rows is refused with `Loop inputs/outputs contain duplicate tensor indices`; keep the rows in a place of their own.
- **A capture-free closure is not a value on the device.** Passing one is refused with `unsupported aggregate constant`; split the step around the work instead.
- **A non-generic caller of device-only code fails the host build.** Host codegen monomorphizes tile sizes the device compile never reaches and fails their const checks; keep a root's `Module` impl generic in its state, so only the launches that run it compile it.

## The model registry

[The registry](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry.rs) names every upstream architecture once, under its model family, with the decoders its checkpoints load as, or none.
Of the decoders a name lists, the one whose size serves the checkpoint loads; choosing it reads the config and the tensor names, never a weight.
A refused name fails as `Unsupported` and an unknown one as `InvalidData`, so an error tells a model the stack does not serve yet from a name that does not exist.
Opening a `Decoder` returns one `Decoder<Storage>` handle whatever its model, so the registry is a plain table and dispatches nothing; what a model computes stays in its family's code.

## On the host

The engine runs a loaded tree directly with `launch(entry::one, (device, &module, args))` (or `entry::four` on four chips).
Submitting that launch returns once the device accepts it, and its output stays a device tensor.
A decoder's call is one launch of its root: Qwen3's causal model runs its base model's loops, then its greedy head on the rows its requests keep.
[Architecture](../design/architecture.md#4-models-host-composition) states the engine's guarantees.

To write an operation that has no kernel yet, see [Writing a kernel](kernel.md).
