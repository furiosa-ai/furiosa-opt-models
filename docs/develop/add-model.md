# Adding a model

Add a model whose leaf operations already have kernels.
If one is missing, add it first, as the conditional first step below describes.
To write the composition itself, see [Model composition](compose.md); for how the crates and memories fit together, see [Architecture](../design/architecture.md).

The kernels say what a model computes at given dimensions, and `furiosa-opt-models` says which checkpoints it serves.
A new size of a served model reuses its kernels if they compile at its dimensions, so start at [its config check](#check-its-config).

| Step | Where |
|---|---|
| [Add missing leaf ops](#add-missing-leaf-ops), if any | `furiosa-opt-kernels/src/functional/` |
| [Define the composition](#define-the-composition) | `furiosa-opt-kernels/src/models/<model_kind>/<model_type>` |
| [Check its config](#check-its-config) | [`furiosa-opt-models/src/checkpoint/config/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/mod.rs), in `common`, `decoder`, `encoder` or `diffusion` |
| [Load its weights](#load-its-weights) | [`furiosa-opt-models/src/checkpoint/load/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/load/mod.rs) |
| [Register it](#register-it) | [`furiosa-opt-models/src/registry/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs) |
| [Pack its calls](#pack-its-calls), for a new kind of call | `furiosa-opt-models/src/models/<decoder, encoder or diffusion>/` |
| [List the checkpoint](#list-the-checkpoint) | `docs/models/inventory.json` |
| [Document it](#document-the-model) | `docs/models/<name>.md`, `nav` in `mkdocs.yml` |
| [Test it](#test-it) | `furiosa-opt-models/tests/<model_type>.rs` |

## Add missing leaf ops

Skip this step when every operation the model needs already has a kernel in `crates/furiosa-opt-kernels/src/functional/`.
Otherwise, write each missing operation as a leaf over the primitives of `primitives/`, following [Writing a kernel](kernel.md), before the composition uses it.
A leaf that lacks a kernel still lets the model compile and load, but its first launch fails, so add the leaf before the first run.

## Define the composition

`furiosa-opt-kernels` has five layers in strict dependency order, `tensor` < `primitives` < `functional` < `modules` < `models`, and each new item belongs to exactly one:

| Layer | Holds |
|---|---|
| `tensor` | Data types that operations share: parameters, quantized forms, memories, live rows, caches |
| `primitives` | The seven atomic operations (`contramap`, `map`, `zip_with`, `reduce`, `contract`, `scan`, `flat_map`), with `Fill`, `upload` and `Sink`; the only code that runs a pass of a Tensor Unit |
| `functional` | PyTorch stateless tensor ops: the canonical operations, grouped as `torch.nn.functional` groups them. No strategy traits or enums, no host packing, no paged KV, and no `furiosa_opt_std`, raw views or `unsafe` |
| `modules` | `nn.Module` mirrors that several models compose: weight-owning blocks, with no traits, no free functions, no strategy enums and no callbacks |
| `models` | Sized models under their Hugging Face or Diffusers names: `llama` is the shared origin, with thin aliases such as `qwen3.rs` and `mistral3.rs`; `minimax_h3` holds its four Diffusers components; `vision_language/gemma4` |

### Where the file goes

Three rules fix a model's place in `models/`:

1. **A directory directly under `models/` is a `model_kind`.** There are five: `decoder`, `encoder`, `encoder_decoder`, `vision_language` and `diffusion`. A block that several models of other kinds share goes to `modules`. The shared decoder forms live in `models/decoder/llama/` (`mod.rs` and `schedule.rs`), beside the decoders that bind them.
2. **A model's module is named by its upstream.** Use the `model_type` of its Hugging Face config as it is, such as `qwen3_moe`, or for a Diffusers model its `_class_name` in snake case, such as `autoencoder_kl`. A model is a directory `<model_type>/` holding `mod.rs`, its composition, and `schedule.rs`, its flat program, or one file `<model_type>.rs` while no schedule runs it.
3. **The kernels name no checkpoint size.** They state dimensions, and a name such as `8B` appears in the registry alone. Weight formats are types inside the model, never part of its name either.

### Dimensions

A decoder's dimensions are one `Config`, a constant of plain numbers that is a const parameter of the model's type.
It lists only independent numbers, as the checkpoint's config does:

```rust
--8<-- "crates/furiosa-opt-kernels/src/models/decoder/mistral.rs:config"
```

Widths that follow from these, such as `query_width()`, are methods of `Config`, so no two numbers can disagree.
Axes such as `Hidden<C>` and `QueryHeads<C>` take their sizes from the `Config` `C`, and a mismatch between two modules fails to compile.

### Composition

Compose existing modules at those dimensions:

```rust
--8<-- "crates/furiosa-opt-kernels/src/models/decoder/mistral.rs:composition"
```

- Derive `DeviceSend` and `Transfer` on each struct the composition adds: `#[derive(DeviceSend, Transfer)]`. The first lets a launch take the struct, and the second moves its leaves between memories, so a model writes no transfer code.
- Name fields as Hugging Face does, such as `lm_head`, so that they load under their own names.
- A decoder runs in the order a schedule writes. One whose layers have a shape that no schedule runs yet needs that order written too ([Execution order](compose.md#execution-order)).
- A decoder that mixes attention with recurrent layers holds one array of each kind in checkpoint order, as `HybridLayers` of [`bamba.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/src/models/decoder/bamba.rs) does, and its `forward` runs them in the order the checkpoint interleaves them.

### Weights

A leaf holds each weight in one of two forms:

| Type | Holds |
|---|---|
| `Parameter` | A weight as stored values, BF16 unless its type says otherwise |
| `Scaled<Codes, Scales, const Q: Quantization, Extra = ()>` | A quantized weight: its codes, their scales, and `Extra`, whatever else restoring the values takes |

`Q` is the numerical contract, such as `Quantization::Fp8Channel`, so two formats that differ in their numbers are different types and no kernel checks a format at run time.
A new format adds a `Quantization` variant, not another struct.

### Chips

A tensor's type maps its elements twice: `Chip` says which chips hold what, and `Element` how each chip lays out its part.
Together they are the pair `Pair<Chip, Element>`, and a model that spans `N` chips writes one of these for each tensor:

| Placement of axis `A` | `Chip` | `Element` |
|---|---|---|
| One chip | `m![1]` | `m![A]` |
| A copy on each of `N` chips | `m![N]` | `m![A]` |
| Split over `N` chips | `m![A / (A / N)]` | `m![A % (A / N)]` |

!!! warning "`m![1 # N]` is not a copy on each chip"
    `#` pads: only the first chip holds the values, and the others read undefined ones.
    Write a copy as the broadcast `m![N]`.

### Item order

Declare items top-down:

1. The model type the file defines, with its doc.
2. Its parts, in the order the model uses them (embedding, layers, norm, head), each below its first use.
3. The input, output and context types.
4. Axes, dimensions and constants.
5. Tests.

Give a composition that follows an upstream file a `/// Source: <URL>` line that names the vLLM or Transformers file, at a pinned commit.

## Check its config

A check compares `config.json` with what the kernels compiled, before any weight is read.
Add it to [`checkpoint/config/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/config/mod.rs): read the fields into a plain struct and compare each with the model's dimensions.

- Compare every value the model fixes, including the ones that change only its numbers, such as the norm's epsilon. A field no check reads can differ without a refusal.
- Refuse a malformed value as `Invalid`, and a well-formed one the model does not compile as `Unsupported`.

## Load its weights

A struct that derives `Transfer` loads each field under the field's name, with nothing to write.
When the checkpoint names some of them otherwise, mark the struct `#[transfer(manual)]` and implement the crate-internal `checkpoint::Load` for it in [`checkpoint/load/`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/load/mod.rs).
The derived `build` asks for each field, so the impl lists only the names that differ, as the modulated layer of diffusion transformers does:

```rust
--8<-- "crates/furiosa-opt-models/src/checkpoint/load/models/diffusion/mod.rs:load"
```

A checkpoint tensor that no field reads fails the load unless an `ignore` prefix covers it, so declare the prefixes of the tensors the model leaves unused.
[Weights and loading](compose.md#weights-and-loading) describes what happens to a tree after it loads.

## Register it

Add one `registry::Entry` for each size and weight format to the table of its kind: `DECODERS`, `VISION_ENCODERS`, `AUDIO_ENCODERS` or `DIFFUSIONS`.
This is where a size gets its name:

| Field | States |
|---|---|
| `architecture` | The upstream class the checkpoint names |
| `size` | The size as the hub spells it, such as `8B` |
| `chips` | The chips the model compiles for, read from its topology |
| `scope` | The prefix the checkpoint stores the model's tensors under, empty when there is none |
| `check` | The function that refuses a checkpoint or option this entry does not serve |
| `quantizes` | Whether its load quantizes the BF16 projections of the checkpoint |
| `ops` | How its parameters move and its calls are packed and launched |

Exactly one entry must accept a checkpoint: `check` reads the config and tensor names, and two entries that both accept one are an error.
[`registry/decoder.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/decoder.rs) calls a constructor for each way a decoder is launched, so a row names only the model type, its architecture, its size and its check:

| Constructor | Launches |
|---|---|
| `dense` | Each part of a call at once |
| `adapted` | As `dense`, and its calls may run LoRA adapters |
| `tp2` | Each part of a call at once, over two chips |
| `windowed_gemma`, `windowed_muse` | The rows of a decoder whose sliding and full attention layers cache apart |

The registry alone chooses how a model runs: `Sequential<M>` walks its tree, or `Scheduled<M>` runs its `schedule.rs` ([Execution order](compose.md#execution-order)).

The model's type ends here.
[`registry`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/registry/mod.rs) names it only inside the functions of an entry's `ops`, and a root holds that `registry::Entry` beside its parameters.
Roots and the Python binding therefore need no change for a new model.

## Pack its calls

Skip this step when the model takes its family's calls, as a decoder over the shared `Input` and caches does.

What a call reads beside its input and weights is its [`Metadata<X>`](../design/architecture.md#metadata).
A model with a new kind of call adds its arrays to the family's `metadata.rs`, and keeps the three steps apart:

- `metadata` packs `Metadata<host::Dram>` on the CPU alone and refuses a request that breaks a rule of the call.
- `to_device` places it.
- `forward` reads what is placed and uploads nothing itself, so that a framework can prepare one call while another runs.

If the Python surface changes, regenerate the type stubs with `cargo furiosa-opt run -p furiosa-opt-python --release --bin stub` (pass `-- --ruff <path>` to use an installed `ruff` binary directly), putting `sysconfig.get_config_var("LIBDIR")` on `LD_LIBRARY_PATH`. CI fails when the stubs differ from the code.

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

- `architecture` names the checkpoint's Hugging Face architecture key in the registry.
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

Test the model type in `crates/furiosa-opt-models/tests/npu/<model_type>.rs`, following [`tests/npu/qwen3.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/tests/npu/qwen3.rs), and register it as a `[[test]]` in `crates/furiosa-opt-models/Cargo.toml`.
The test loads the checkpoint, compares a greedy continuation with Transformers' on the same checkpoint, and pins each refusal.
Config checks that fetch no weights go to `tests/cpu/`.
[Test a model](testing.md#test-a-model) runs the tests on a chip.
