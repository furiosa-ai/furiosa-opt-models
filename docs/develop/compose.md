# Model composition

A model is a tree of modules that all implement one trait, `Module`.
The tree also holds the model's weights, which load from a checkpoint by its field names.
It runs on the device whole, or a tile of rows at a time.
The worked example is Mistral NeMo ([`models/decoder/mistral/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/mistral/mod.rs)); to add a model, see [Adding a model](add-model.md).

## The `Module` contract

Every leaf and composite implements one trait, `Module<Args>`, and computes in one `forward`:

```rust
--8<-- "crates/furiosa-opt-kernels/src/module.rs:module"
```

`self` owns the weights and the constants read from the checkpoint's config at load.
`args` carries only the operands the module uses:

- A stateless op takes its single operand, as `Module<&X>` for a borrowed input, with no placeholder for context or state.
- A module that reads call context takes it in a tuple beside its input, and a module that writes state takes a `&mut` state there. Only the modules that read context or write state name it, so no empty or unit placeholder is passed.

- A module owns its weights, never its state, so one loaded tree serves any number of requests.
- A composite's state is its children's states: `&mut (BodyState, HeadState)` for a pair of stateful children, `&mut [LayerState; N]` for `N` layers.
- The tree below one `#[device]` entry fuses into one kernel.

## Design rationale

The shape of the API follows from four choices.

- **One device trait, no host trait.** Every device computation implements `Module<Args>`, so kernels, blocks, and whole models compose the same way.
  A call from `furiosa-opt-models` has a different contract, with memories, metadata and caches, so it stays outside this trait.
- **Imperative `forward`, not point-free combinators.** A module's data flow is plain Rust, so a reader follows the operands and the weight tree stays free of execution wrappers and unit state tuples.
- **Named structs, not closures.** A device weight tree must name each child, load it by its checkpoint name, and stack it across layers.
  A closure cannot carry those names, and the compiler inlines a named tree into one kernel.
- **Two-stage host loading.** A checkpoint first becomes a tree of validated leaf recipes with zero bytes loaded.
  Validation and KV cache sizing then finish before any HBM is allocated, and only one leaf occupies host memory at a time.
  The kernel crate depends on no checkpoint or serialization library.

## Kinds of module

| Kind | Location | Examples |
|---|---|---|
| Primitive | [`primitives/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/primitives/mod.rs) | `Contramap`, `Map`, `ZipWith`, `Reduce`, `Contract`, `Scan`, `FlatMap` |
| Leaf operation | [`functional/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/functional/mod.rs) | `Add`, `RmsNorm`, `Linear` |
| Structural module | `modules/` | `Attention`, `Residual`, `PreNorm`, `Backbone`, `HybridLayers` |
| Model definition | `models/<kind>/<model_type>/` | `mistral::MistralForCausalLM`, `qwen3::CatalogBody` |
| Schedule | `models/<kind>/<model_type>/schedule.rs`, crate-private [`models/<kind>/schedule/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/schedule/mod.rs) where models share one | `Scheduled<M>` |

Each kind names only the kinds above it and the types of `tensor/`, which all of them share and which hold data alone.

- Only primitives run a pass of a Tensor Unit: a primitive is one transfer, contraction or vector-engine pass, or a loop of them, and knows no model function.
- A leaf operation composes primitives into one mathematical function, and implements `Module<Args>` over only the operands it uses. The leaves are grouped as `torch.nn.functional` groups its functions: activation, attention, convolution, embedding, linear, normalization, rotary, routing and shape.
- Structural modules reach primitives only through leaf operations.
- Structural modules hold no model constants; they take their children as type parameters. An array `[L; N]` stacks one kind of layer, and runs as a device loop with one copy of its code; a model whose layers differ holds one collection of each kind and orders them in its `forward`.
- A model definition fixes the constants, such as axis sizes, the layer count and the norm's epsilon. It says what is computed, and never names how it runs.
- A schedule runs a whole model as one program ([Execution order](#execution-order)). A shared one knows sizes only through traits, and names no model's own schedule.

A composite module gives each child its part of the input and threads the outputs forward; a mismatch fails to compile at that step.
A structural module with named child roles is a composite, such as [`Residual`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/modules/residual/mod.rs), which computes `x + branch(norm(x))` from a norm, a branch and an add:

```rust
impl<X, Y, Z, O, Norm, Branch, Add> Module<&X> for Residual<Norm, Branch, Add>
where
    Norm: for<'x> Module<&'x X, Output = Y>,
    Branch: for<'y> Module<&'y Y, Output = Z>,
    Add: for<'x, 'z> Module<(&'x X, &'z Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let normalized = self.0.forward(&mut *device, input);
        let branch = self.1.forward(&mut *device, &normalized);
        self.2.forward(device, (input, &branch))
    }
}
```

## Variant selection

A module has one impl for each argument type it takes, and the compiler picks the impl from the argument and child types.
Nothing dispatches at run time.
These choices are types or values:

- **Weight form:** a weight stored quantized is a [`Scaled`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/quantization.rs), whose `Quantization` parameter says how its codes are restored to values, such as `Fp8Channel`, or `Nvfp4` with its scale applied `Early` or `Late`.
- **Strategy:** a value defined beside its operation (such as a contraction's tiling in [`functional/linear/tiling.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/functional/linear/tiling.rs), or the [`Strategy`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/functional/attention/strategy.rs) that attention takes as a parameter).
- **Cache:** `Scatter` has an impl for each cache it writes into, such as a layer's paged blocks.
- **Placement:** an alias of a model that runs on several chips takes `Parallel<N>`, tensor parallelism over `N` chips, as a type, so one alias yields the single-chip and the tensor-parallel model.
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
--8<-- "crates/furiosa-opt-kernels/src/models/decoder/mistral/mod.rs:composition"
```

`MistralForCausalLM` composes the generic `language::Decoder` and `transformer::PreNorm` from NeMo's sized leaves.
It expands to this nesting:

- `Readout`: `Normalized` over `Backbone`, then the head
    - `Backbone`: the embedding, then an array of 40 layers
        - `PreNorm`: a `Residual` over attention, then a `Residual` over the gated MLP

See [`modules/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/modules/mod.rs) and [`language/layers.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/modules/language/layers.rs) for each level.

## The device entry

`models::forward` is the one `#[device]` entry: it runs a module on the arguments of its launch, on the chips the module declares.

```rust
--8<-- "crates/furiosa-opt-models/src/models/mod.rs:entry"
```

Each launch compiles the entry for its module and argument types, so a model adds no entry of its own.

- **A module launched on more than one chip sets `Module::TOPOLOGY`,** which defaults to one chip of eight processing elements. Only the launched root's value counts, and `&M` passes its module's on.
- **A tensor the module writes must arrive behind `&mut`.** `DeviceSend` binds a tensor behind `&` read-only.
- **Work beyond the model is a module of the launched tree,** never a method of an argument. Qwen3's `rotary_emb`, which prepares the call's attention context, and the `Store` that moves its rows to HBM are modules of its tree.

## Weights and loading

A model's weights are the leaves of its tree.
`furiosa-opt-models` owns all checkpoint loading and memory transfers in [`checkpoint/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/mod.rs) in two steps. The crate-internal `Load` parses a checkpoint into `T<Storage>`, or an update into `T<Delta>`, and `checkpoint::transfer` moves trees between memories: `stage`, `load`, `upload`, `download`, `borrow`, `replace` and `overwrite`.
A tree in `Storage`, `Host` or `Dram` is what a model root in `host::Storage`, `host::Dram` or `device::Dram` holds.

- **The model and its weights are one type.** A tree is generic over its memory `X: Memory` ([`memory.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/tensor/memory.rs)): `T<Dram>` owns its leaves in HBM, and a call borrows it as `T<&Dram>`, which kernels run on.
- **A stack of equal layers is one tree.** In `(Depth<N>, X)` each leaf holds its `N` layers in one tensor with `Depth<N>` outermost, and `Depth::layer` takes one of them, so a device loop indexes layers without a second tree type.
- **Direct loads keep nothing on host.** `Storage -> Dram` streams one leaf at a time from mmap through kernel layout packing into HBM without retaining host copies. Dropping the tree frees that HBM.
- **A load names each field.** `Loader::rename` lists the children whose checkpoint names differ from their fields, such as `("query", "q_proj")` ([`attention_ffn.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/load/modules/attention_ffn.rs)), so kernels hold no checkpoint name. Leaf loaders handle fused projections, config-derived tables, and the scales of the [quantized formats](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/quantization.rs).
- **Loads are strict.** A name the tree reads that the checkpoint lacks fails the load, and so does a checkpoint name that no field reads and no `ignore` prefix covers. A checkpoint that does not match the tree never loads in part.
- **Tying is decided by type.** A size's type fixes whether its head ties to its embedding, and the config must agree, so an untied fine-tune of a tied size is another size type. A tied leaf shares its target's HBM.
- **Overwrites write in place; replacements share unchanged leaves.** [`transfer::overwrite`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/transfer.rs) parses a partial delta into `T<Delta>` and writes present leaves in place, while `transfer::replace` builds a new tree that aliases untouched leaves zero-copy.

## Execution order

`forward` runs a module's whole output before the next module starts.
A decoder, or any model with a schedule of its own, runs instead in an order written for the whole launch and kept apart from the tree: the tree says what is computed, the order says when.
The order lies in the model type's `schedule.rs`, or in the crate-private `models/<kind>/schedule/` when several models run by it, and takes one of three forms:

| Form | Where | Runs |
|---|---|---|
| [`Scheduled<M>`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/module.rs) | The model type's `schedule.rs`, such as [`qwen3/schedule.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/qwen3/schedule.rs) | The whole model `M` as one flat device schedule for its sizes |
| [`Sequential<M>`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/module.rs) | Nowhere: the tree is the order, as in [`gemma4/windowed.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/gemma4/windowed.rs) | The whole model `M` by its own `forward`, one module after the next |
| The family's loop | [`models/decoder/schedule/tokenwise.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/schedule/tokenwise.rs) | Any pre-norm decoder whose layer has a `Cut`, in every projection form, and every decoder launch with adapters |

### One schedule for a whole model

`Scheduled<M>` wraps a finished model, never one of its layers or steps, and adds no weight: it loads under the same checkpoint names as `M`.
Its `Module` impl takes the launch's arguments and writes the layers out as plain loops over leaf operations and primitives, so weights land, rows store and passes run across the borders of the tree's modules.
`M` stays the definition of what the schedule must compute, and its own `forward` never reaches the schedule: a caller that wants it launches `Scheduled::of(&model)`.
A family whose sizes differ only in axes and tiling writes the schedule once over a configuration trait, in `models/<kind>/schedule/` when more than one model type has such sizes, and each size fills in the types.

### The family's loop

Attention is a decoder's only step that reads other tokens' rows, so a launch's row tiles meet only there.
`Decoder` runs the loops: the first layer's stores over the embedded tiles, then each layer's attention once and, tile by tile, the work up to the next layer's store or the head.
That work is a `Tokenwise`: the end of one part, a layer after its attention or the embedded rows, then the start of the next, a layer up to its attention's store or the final norm.
A layer shape is cut at its attention, and its weights' landings are placed, only in its `Cut` impl, whose steps the `Tokenwise` impls run.

### Rules for either form

- **The order is written, not derived.** A schedule is one `forward` of plain loops, so the device compiler gets the order a reader sees. Polled streams kept the order in node state, and the device compile spent minutes on its branches.
- **A weight lands one part ahead of its use, never during an attention.** A paged attention's fold fills most of data memory: an MLP weight live there is refused at allocation. The next layer's projections land between this layer's MLP steps, the output projection's while the attention's last history is in flight.
- **A device loop cannot carry a struct whose fields it also reads apart.** A period loop that carries a staging struct and reads the struct's own stored rows is refused with `Loop inputs/outputs contain duplicate tensor indices`; keep the rows in a place of their own.
- **A capture-free closure is not a value on the device.** Passing one is refused with `unsupported aggregate constant`; split the step around the work instead.
- **A non-generic caller of device-only code fails the host build.** Host codegen monomorphizes tile sizes the device compile never reaches and fails their const checks; keep a root's `Module` impl generic in its state, or mark a `forward` over concrete types `#[inline]`, so only the launches that run it compile it. This also keeps the kernel library's own build short: a concrete `forward` without `#[inline]` compiles every layer of its model there.

## The model registry

[The registry](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs) holds one table for each kind of model: `DECODERS`, `VISION_ENCODERS`, `AUDIO_ENCODERS` and `DIFFUSIONS`.
A `Candidate` implements one upstream architecture at one size. The one whose `check` accepts the checkpoint loads; choosing it reads the config and the tensor names, never a weight.
An architecture the table does not list fails as `Unsupported`.
The registry dispatches nothing after that choice; what a model computes stays in its family's code.

## On the host

`furiosa-opt-models` runs a loaded tree directly with `launch(forward, (device, &module, args))`, on the topology the module declares.
Submitting that launch returns once the device accepts it, and its output stays a device tensor.
A decoder's call is one launch of its root: Qwen3's causal model runs its base model's loops, then its greedy head on the rows its requests keep.
[Architecture](../design/architecture.md#furiosa-opt-models) states what `furiosa-opt-models` guarantees its callers.

To write an operation that has no kernel yet, see [Writing a kernel](kernel.md).
