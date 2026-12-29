# Adding a model

Add a model whose leaf operations already have kernels.
If one is missing, add it first, as the conditional first step below describes.
The composition example is Mistral NeMo, and the later steps follow the Qwen3 files; to write the composition itself, see [Model composition](compose.md).

A model whose layers the decoder family's loop already runs takes three edits: its file in `models/`, its checks and loads in `checkpoint/`, and its row in `registry/mod.rs`.

| Step | File |
|---|---|
| Add missing leaf ops (if needed) | `crates/furiosa-opt-kernels/src/ops/functional/`, see [Writing a kernel](kernel.md) |
| Define the composition | `crates/furiosa-opt-kernels/src/models/<kind>/<model type>.rs` |
| Schedule it (if needed) | The model type's file, or [`models/decoder/tokenwise.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/tokenwise.rs) |
| Validate its config | [`checkpoint/config/kinds/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/kinds/mod.rs) |
| Load its weights | [`checkpoint/impls/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/impls/mod.rs) |
| Wire it into `furiosa-opt-models` | `crates/furiosa-opt-models/src/model/decoder/execution.rs` |
| Add it to the registry | [`registry/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs) |
| List the checkpoint | `docs/models/inventory.json` |
| Document it | `docs/models/<name>.md`, `nav` in `mkdocs.yml` |
| Test it | `crates/furiosa-opt-models/tests/<model type>.rs` |

## Add missing leaf ops

Skip this step when every operation the model needs already has a kernel in `crates/furiosa-opt-kernels/src/ops/functional/`.
Otherwise, write each missing operation as a leaf over the primitives of `ops/primitives/`, following [Writing a kernel](kernel.md), before the composition uses it.
A leaf that lacks a kernel still lets the model compile and load, but its first launch fails, so add the leaf before the first run.

## Define the composition

Create the model type's file in its kind's directory of `models/`, declare it in that directory's `mod.rs` with `pub mod <model type>;`, and compose existing modules at the checkpoint's dimensions:

```rust
--8<-- "crates/furiosa-opt-kernels/src/models/decoder/mistral.rs:composition"
```

The config lives apart from the composition, in [`checkpoint/config/kinds/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/kinds/mod.rs) of `furiosa-opt-models`, and checks `config.json` against the compiled dimensions.
A model type that `furiosa-opt-models` serves also declares each published size, as [`qwen3.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/qwen3/mod.rs) does:

- `Size<const N: &'static str>` names each published size by its hub spelling, such as `Size<"0.6B">`, and its classes are aliases over a size, the form of its projections, a placement, a KV cache form and a memory, such as `ForCausalLM<Size<"0.6B">, form::Affine, Parallel<1>, cache::Bf16, X>`.
- Each size implements `Geometry`, the values its checkpoints declare, and `Decode`, how a call of it compiles.
- Converting the parsed `Config` to a size checks every value the size fixes, and refuses a feature the model type does not serve as `Unsupported`.

Keep two conventions in model files:

- Declare items top-down, in this order:
    1. The model type the file defines, with its doc.
    2. Its parts, in the order the model uses them (embedding, layers, norm, head), each below its first use.
    3. The input, output and context types.
    4. Geometry axes and constants.
    5. `Config` and its parsing.
    6. Tests.
- Give a composition that follows an upstream file a `/// Source: <URL>` line that names the vLLM or Transformers file, at a pinned commit.

A decoder that mixes attention with recurrent layers holds them as `language::HybridLayers { attention, recurrent }`, each kind in checkpoint order, and its `forward` runs them in the order the checkpoint interleaves them.

## Schedule it

A model runs in one of the two forms that [Execution order](compose.md#execution-order) describes.

To give a model a device schedule of its own, implement `Module` for `Optimized<M>` in the model type's file, where `M` is the finished model that the composition defines:

- Write the schedule over leaf operations and primitives, and keep `M` unchanged: its tree holds the weights and defines what the schedule must compute.
- Wrap the model only. A part that needs its own order, such as a layer, is a function the schedule calls.
- When several sizes share the schedule, put it in one generic function and let each size supply its axes and tiling, as [`qwen3/dense.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/qwen3/dense.rs) does through [`dense/affine.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/dense/affine.rs).
- Mark a `forward` over concrete types `#[inline]`, so that the crate that launches the model compiles it, not the kernel library.

A decoder that runs by the family's loop, and whose layer shape the loop does not cut yet, needs a `Cut` impl in [`models/decoder/tokenwise.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/tokenwise.rs): the steps its leaves take over one row tile, up to its attention's store and from its attention to its next input rows. The `Tokenwise` impls run those steps between the embedded rows and the final norm.
Reuse the leaves' own phases (a projection's landing, a cache stage's store and reads); a new phase belongs to the leaf, not to the loop.
A shape whose layers differ along the stack, such as a sliding-window layer between full ones, repeats one pattern of layer kinds; the loop runs the pattern unrolled and the periods rolled, so no branch picks a layer's kind at run time.

## Load its weights

Implement the crate-internal `checkpoint::Load` and `checkpoint::Transfer` traits in [`furiosa-opt-models/src/checkpoint/impls/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/impls/mod.rs) for each struct the composition adds, reading each field under the checkpoint's segment name.
[Weights and loading](compose.md#weights-and-loading) describes the two-stage load and memory-transfer contract.

A checkpoint tensor that no field reads fails the load unless an `ignore` prefix covers it, so declare the prefixes of the tensors the model leaves unused.

## Wire it into `furiosa-opt-models`

A framework calls a model through the `Decoder` (or `Vision` / `Audio`) of `furiosa-opt-models` directly, with no per-model Python class:

- The one decoder in `furiosa-opt-models` serves every `Root` in [`model/decoder/execution.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/model/decoder/execution.rs), launching the root once a call. A root the decoder family's loop runs, such as `decoder::Model`, is one already; another root implements `Root`: its size, where its rows land and the adapters it takes.
- `furiosa_opt_models.CausalLM`, `Decoder` and `Classifier` expose every registered decoder by what its calls return (reporting its upstream architecture on `.spec.architecture`), so adding a decoder model needs no Python binding changes. If the Python surface itself changes, regenerate the type stubs with `cargo furiosa-opt run -p furiosa-opt-python --release --bin stub` (pass `-- --ruff <path>` to use an installed `ruff` binary directly), putting `sysconfig.get_config_var("LIBDIR")` on `LD_LIBRARY_PATH`. CI fails when the stubs differ from the code.

## Add it to the registry

In [the registry](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs), add an `Implementation::of::<Model>(size, matcher)` entry in the matching kind module (`registry/decoder.rs`, `registry/encoder.rs`, or `registry/diffusion.rs`) for each concrete type, one per size (`Optimized<Model>` where the model has a schedule of its own), and bind it to the row of each upstream architecture name in `registry/mod.rs`.
The matcher in that kind module checks that the type serves a checkpoint and returns the prefix its tensors are read under.
A type is listed once the registry has its size, matcher, and `decoder::Model` impl; a name without one stays refused, `&[]`.
[The model registry](compose.md#the-model-registry) states how a load chooses among them.

## List the checkpoint

Add a row to `models` in `docs/models/inventory.json`, copying a similar model's row:

```json
{
  "id": "org/Model-Name",
  "architecture": "ModelNameForCausalLM",
  "task": "text",
  "doc": "model-name",
  "serve": ["--max-model-len", "40960"],
  "download": ["*.json", "*.safetensors"]
}
```

- `architecture` names the checkpoint's Hugging Face architecture key in `registry/mod.rs`.
- `doc` names the model's page.
- `serve` adds server flags to the task's defaults.
- `quantization` lists a quantized checkpoint's `weights` and `activations` precisions, each naming the layers it applies to when they differ; a row without it runs BF16.
- `forward` names the row's device test, which CI runs when measuring that checkpoint.
- `download` lists the files CI downloads as `hf download --include` patterns; without it, CI downloads every file.
- `revision` pins the checkpoint commit that CI downloads.
- `reference` names the [reference outputs](testing.md#reference-outputs) that the row's tests compare with.

## Document the model

Create `docs/models/<name>.md` and add it under `Models:` in the `nav` of `mkdocs.yml`; `mkdocs build --strict` fails on a page outside the `nav`.
The page holds only a title and the benchmark include; the include renders the serve command and dashboard from the inventory:

```markdown title="docs/models/llama3-8b.md"
--8<-- "docs/models/llama3-8b.md"
```

## Test it

Test the model type in `crates/furiosa-opt-models/tests/<model type>.rs`, following [`qwen3_bf16.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/tests/qwen3_bf16.rs): load the checkpoint, compare a greedy continuation with Transformers' on the same checkpoint, and pin each refusal.
[Test a model](testing.md#test-a-model) runs the tests on a chip.
