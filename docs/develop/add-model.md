# Adding a model

Add a model whose leaf operations already have kernels.
If one is missing, add it first, as the conditional first step below describes.
The composition example is Mistral NeMo, and the later steps follow the Qwen3 files; to write the composition itself, see [Model composition](compose.md).

A model whose kind is already scheduled takes three edits: its file in `models/`, its checks and loads in `checkpoint/`, and its row in `registry/mod.rs`.

| Step | File |
|---|---|
| Add missing leaf ops (if needed) | `crates/furiosa-opt-kernels/src/ops/`, see [Writing a kernel](kernel.md) |
| Define the composition | `crates/furiosa-opt-kernels/src/models/<kind>/<model type>.rs` |
| Schedule it | [`models/decoder/schedule/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/schedule/mod.rs) |
| Validate its config | [`checkpoint/config/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/mod.rs) |
| Load its weights | [`checkpoint/load/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/load/mod.rs) |
| Wire it into `furiosa-opt-models` | `crates/furiosa-opt-models/src/models/decoder/backend.rs`, only for a new kind of call |
| Add it to the registry | [`registry/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs) |
| List the checkpoint | `docs/models/inventory.json` |
| Document it | `docs/models/<name>.md`, `nav` in `mkdocs.yml` |
| Test it | `crates/furiosa-opt-models/tests/<model type>.rs` |

## Add missing leaf ops

Skip this step when every operation the model needs already has a kernel in `crates/furiosa-opt-kernels/src/ops/`.
Otherwise, write each missing operation as a leaf, following [Writing a kernel](kernel.md), before the composition uses it.
A leaf that lacks a kernel still lets the model compile and load, but its first launch fails, so add the leaf before the first run.

## Define the composition

Create the model type's file in its kind's directory of `models/`, declare it in that directory's `mod.rs` with `pub mod <model type>;`, and compose existing modules at the checkpoint's dimensions:

```rust
--8<-- "crates/furiosa-opt-kernels/src/models/decoder/mistral.rs:composition"
```

The config lives apart from the composition, in [`checkpoint/config/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/mod.rs) of `furiosa-opt-models`, and checks `config.json` against the compiled dimensions.
A model type that `furiosa-opt-models` serves is an alias over its dimensions, as [`qwen3/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/qwen3/mod.rs) declares:

- `qwen3::Dimensions` names the axes a checkpoint declares and the windows of history a row attends, and `Qwen3ForCausalLM` takes them with the form of its projections, its layer count and whether its head is tied.
- The kernels name no checkpoint. The registry entry in [`registry/decoder.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/decoder.rs) pairs the hub's spelling of a size with the model type at that size's dimensions.
- The config check compares every value the model type fixes, and refuses a feature it does not serve as `Unsupported`.

Keep these conventions in model files:

- Every directory directly under `models/` is a kind of model. A block that several models share belongs in `modules/`, and an operation in `ops/`.
- A model's file is named after its checkpoints' `model_type`. Its weight formats are types inside it, never part of the name.
- Declare items top-down, in this order:
    1. The model type the file defines, with its doc.
    2. Its parts, in the order the model uses them (embedding, layers, norm, head), each below its first use.
    3. The input, output and context types.
    4. Axes, dimensions and constants.
    5. Tests.
- Give a composition that follows an upstream file a `/// Source: <URL>` line that names the vLLM or Transformers file, at a pinned commit.

A decoder that mixes attention with recurrent layers holds them as `language::HybridLayers { attention, recurrent }`, each kind in checkpoint order, and its `forward` runs them in the order the checkpoint interleaves them.

## Schedule it

A decoder whose layer shape the schedule does not cut yet needs a `Cut` impl in [`models/decoder/schedule/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/schedule/mod.rs): the steps its leaves take over one row tile, up to its attention's store and from its attention to its next input rows. The `Tokenwise` impls run those steps between the embedded rows and the final norm.
Reuse the leaves' own phases (a projection's landing, a cache stage's store and reads); a new phase belongs to the leaf, not to the schedule.
A shape whose layers differ along the stack, such as a sliding-window layer between full ones, repeats one pattern of layer kinds; the loop runs the pattern unrolled and the periods rolled, so no branch picks a layer's kind at run time.

## Load its weights

Derive `Transfer` on each struct the composition adds, and implement the crate-internal `checkpoint::Load` for it in [`furiosa-opt-models/src/checkpoint/load/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/load/mod.rs): `Loader::tree` reads each field under its own name, and `Loader::rename` lists the fields the checkpoint names otherwise.
[Weights and loading](compose.md#weights-and-loading) describes the load and the transfers between memories.

A checkpoint tensor that no field reads fails the load unless an `ignore` prefix covers it, so declare the prefixes of the tensors the model leaves unused.

## Wire it into `furiosa-opt-models`

A framework calls a model through the `Decoder` (or `Vision` / `Audio`) of `furiosa-opt-models` directly, with no per-model Python class:

- [`models/decoder/backend.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/models/decoder/backend.rs) launches every decoder tree through one entry, once a call. Its `Calls` states what a call returns and whether it runs adapters, so a tree that takes the decoder family's input and state needs no code there.
- `furiosa_opt_models.CausalLM`, `Decoder` and `Classifier` expose every registered decoder by what its calls return (reporting its upstream architecture on `.spec.architecture`), so adding a decoder model needs no Python binding changes. If the Python surface itself changes, regenerate the type stubs with `cargo furiosa-opt run -p furiosa-opt-python --release --bin stub` (pass `-- --ruff <path>` to use an installed `ruff` binary directly), putting `sysconfig.get_config_var("LIBDIR")` on `LD_LIBRARY_PATH`. CI fails when the stubs differ from the code.

## Add it to the registry

In [the registry](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs), add a `Candidate` for each concrete type, one per size, to the table of its kind: `DECODERS`, `VISION_ENCODERS`, `AUDIO_ENCODERS` or `DIFFUSIONS`.
A candidate names its architecture and size, a matcher that checks a checkpoint's config and tensor names and returns the prefix its tensors are read under, and the function that builds the model.
An architecture no table lists is refused as unsupported.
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
