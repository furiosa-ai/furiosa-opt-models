//! The layers of the crate: a tensor is data, only `primitives` runs a pass of the hardware, an op is
//! composed in `functional`, `modules` own weights, `models` are trees of modules, and a schedule runs
//! a whole model as one program.

use std::path::{Path, PathBuf};
use std::{env, fs};

/// What only a primitive names: the vector engine's operators and the order of their operands.
const OPERATOR: &[&str] = &[
    "FpBinaryOp",
    "FpUnaryOp",
    "FpTernaryOp",
    "BinaryArgMode",
    "TernaryArgMode",
];

/// What only a primitive calls: the stages of a Tensor Unit pass. `collect` has a mapping here, and
/// a container where an iterator ends.
const PASS: &[&str] = &[
    ".begin(",
    ".begin_interleaved",
    ".fetch::",
    ".collect::<m![",
    ".vector_init(",
];

const PRIMITIVES: &str = "src/primitives/";
const MODULES: &str = "src/modules/";

/// What the crate and its operations hold, and nothing beside them.
const TREE: &[(&str, &[&str])] = &[
    (
        "src",
        &[
            "error.rs",
            "functional",
            "lib.rs",
            "models",
            "module.rs",
            "modules",
            "primitives",
            "tensor",
        ],
    ),
    (
        "src/primitives",
        &[
            "contract",
            "contramap",
            "flat_map",
            "hardware",
            "map",
            "mod.rs",
            "reduce",
            "scan.rs",
            "zip_with",
        ],
    ),
    (
        "src/primitives/hardware",
        &["engine.rs", "layout", "mod.rs", "ve"],
    ),
    // The kinds of model a serving engine tells apart.
    (
        "src/models",
        &[
            "decoder",
            "diffusion",
            "encoder",
            "encoder_decoder",
            "mod.rs",
            "vision_language",
        ],
    ),
    // One entry a `model_type`, beside the geometry and the launch operands every decoder shares.
    (
        "src/models/decoder",
        &[
            "bamba.rs",
            "deepseek_v2.rs",
            "gemma4",
            "launch.rs",
            "llama",
            "mamba.rs",
            "mamba2.rs",
            "mistral",
            "mistral3",
            "mixtral.rs",
            "mod.rs",
            "muse_glimmer",
            "olmoe.rs",
            "qwen3",
            "qwen3_moe.rs",
            "rows.rs",
        ],
    ),
    // The functions of `torch.nn.functional`.
    (
        "src/functional",
        &[
            "activation",
            "attention",
            "collective",
            "collective.rs",
            "convolution",
            "embedding",
            "linear",
            "mod.rs",
            "normalization",
            "quantization",
            "quantization.rs",
            "rotary",
            "routing.rs",
            "scalar.rs",
            "shape",
            "shape.rs",
        ],
    ),
];

/// Models whose published name holds a version.
const PUBLISHED: &[&str] = &["deepseek_v2"];

/// Every layer, below the ones that may name it.
const LAYERS: &[&str] = &["tensor", "primitives", "functional", "modules", "models"];

/// Every Rust file of the crate's `folder`, by its path from the crate.
fn sources(folder: &str) -> Vec<(String, String)> {
    fn visit(folder: &Path, files: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, files);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files.push(path);
            }
        }
    }
    // Read when the test runs: an archive of it runs in another checkout.
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let mut files = Vec::new();
    visit(&root.join(folder), &mut files);
    files.sort();
    files
        .into_iter()
        .map(|file| {
            let text = fs::read_to_string(&file).unwrap();
            let path = file.strip_prefix(&root).unwrap().to_str().unwrap();
            (path.to_owned(), text)
        })
        .collect()
}

/// `text` without its line comments and white space, so a call broken over lines is still found.
fn code(text: &str) -> String {
    text.lines()
        .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
        .flat_map(str::chars)
        .filter(|c| !c.is_whitespace())
        .collect()
}

/// `text` before its inline tests.
fn shipped(text: &str) -> &str {
    let mut items = text.match_indices("#[cfg(test)]\n");
    let tests = items.find(|(at, attribute)| {
        let item = text[at + attribute.len()..].lines().next().unwrap();
        item.contains("mod tests {")
    });
    tests.map_or(text, |(at, _)| &text[..at])
}

/// Whether `path` is a model's schedule.
fn schedules(path: &str) -> bool {
    path.starts_with("src/models/") && path.ends_with("/schedule.rs")
}

fn names(code: &str, words: &[&str]) -> bool {
    words.iter().any(|word| code.contains(word))
}

/// The files outside the primitives that name any of `words`.
fn outside_primitives(words: &[&str]) -> Vec<String> {
    sources("src")
        .into_iter()
        .filter(|(path, text)| !path.starts_with(PRIMITIVES) && names(&code(text), words))
        .map(|(path, _)| path)
        .collect()
}

#[test]
fn the_crate_holds_its_layers_and_the_kinds_of_model() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    for (folder, entries) in TREE {
        let mut found: Vec<String> = fs::read_dir(root.join(folder))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        found.sort();
        assert_eq!(found, *entries, "{folder}");
    }
}

/// Shipped code names only its own layer and the ones below. Inline tests may build on any.
#[test]
fn layers_point_down() {
    let inverted: Vec<_> = (LAYERS.iter().enumerate())
        .flat_map(|(level, layer)| {
            let above = &LAYERS[level + 1..];
            sources(&format!("src/{layer}"))
                .into_iter()
                .flat_map(move |(path, text)| {
                    let code = code(shipped(&text));
                    (above.iter())
                        .filter(move |above| code.contains(&format!("crate::{above}")))
                        .map(move |above| format!("{path} names {above}"))
                })
        })
        .collect();
    assert!(inverted.is_empty(), "{inverted:#?}");
}

/// A tensor is data: whatever moves or computes one is an op.
#[test]
fn tensors_run_nothing() {
    let running: Vec<_> = sources("src/tensor")
        .into_iter()
        .filter(|(_, text)| {
            let code = code(text);
            names(
                &code,
                &[
                    "crate::Module",
                    "Module<",
                    "device.tdma",
                    "device.sub",
                    "device.main",
                ],
            )
        })
        .map(|(path, _)| path)
        .collect();
    assert!(running.is_empty(), "move to `functional`: {running:#?}");
}

#[test]
fn models_include_no_file_by_path() {
    let found: Vec<_> = sources("src/models")
        .into_iter()
        .filter(|(_, text)| code(text).contains("#[path"))
        .map(|(path, _)| path)
        .collect();
    assert!(found.is_empty(), "{found:#?}");
}

/// A model file is named for its part of the model, never for a version; how the model runs is
/// `schedule`.
#[test]
fn model_files_are_named_for_their_part() {
    let named: Vec<_> = sources("src/models")
        .into_iter()
        .map(|(path, _)| path)
        .filter(|path| {
            path.split('/').any(|part| {
                let name = part.trim_end_matches(".rs");
                (name.contains("schedule") && name != "schedule")
                    || (name.contains("_v2") && !PUBLISHED.contains(&name))
            })
        })
        .collect();
    assert!(named.is_empty(), "{named:#?}");
}

/// A model is a tree in its own files and runs as one program only in its `schedule`, which it
/// keeps private.
#[test]
fn a_model_tree_does_not_name_how_it_runs() {
    let named: Vec<_> = sources("src/models")
        .into_iter()
        .filter(|(path, text)| {
            !schedules(path)
                && names(
                    &code(text),
                    &[
                        "Scheduled<",
                        "super::schedule",
                        "crate::schedule",
                        "pubmodschedule;",
                    ],
                )
        })
        .map(|(path, _)| path)
        .collect();
    assert!(named.is_empty(), "move to `schedule.rs`: {named:#?}");
}

/// A decoder is its `model_type`'s tree in `mod.rs` and, where it has one, its schedule beside it: no
/// folder of schedules, no second tree by how a launch windows its rows.
#[test]
fn a_decoder_is_a_tree_and_its_schedule() {
    let split: Vec<_> = sources("src/models/decoder")
        .into_iter()
        .map(|(path, _)| path)
        .filter(|path| {
            let part = path.trim_start_matches("src/models/decoder/");
            part.starts_with("schedule/")
                || part
                    .split_once('/')
                    .is_some_and(|(_, file)| !matches!(file, "mod.rs" | "schedule.rs"))
        })
        .collect();
    assert!(split.is_empty(), "fold into the model: {split:#?}");
}

/// A decoder's schedule is a sequence of calls: no trait describes the models or the row counts it
/// runs, and no leaf is begun, kept as a guest or deferred by a combinator.
#[test]
fn a_decoder_schedule_has_no_language_of_its_own() {
    const RETIRED: &[&str] = &[
        "traitSpec",
        "traitMode",
        "traitCut",
        "structFew",
        "structMany",
        "structGuest",
        "structDeferred",
        "Begin(",
    ];
    let spoken: Vec<_> = sources("src/models/decoder")
        .into_iter()
        .filter(|(_, text)| names(&code(text), RETIRED))
        .map(|(path, _)| path)
        .collect();
    assert!(
        spoken.is_empty(),
        "call the functions in order: {spoken:#?}"
    );
}

/// How a model is launched is not part of its name, and the engine's registry alone chooses it.
#[test]
fn only_the_registry_chooses_how_a_model_runs() {
    const ENGINE: &str = "../furiosa-opt-models/src";
    let chosen: Vec<_> = sources("src")
        .into_iter()
        .filter(|(_, text)| {
            names(
                &code(text),
                &["ForCausalLM=Scheduled<", "ForCausalLM=Sequential<"],
            )
        })
        .chain(sources(ENGINE).into_iter().filter(|(path, text)| {
            !path.starts_with(&format!("{ENGINE}/registry/"))
                && names(
                    &code(text),
                    &["Scheduled<", "Scheduled::", "Sequential<", "Sequential::of"],
                )
        }))
        .map(|(path, _)| path)
        .collect();
    assert!(chosen.is_empty(), "choose in the registry: {chosen:#?}");
}

/// An alias belongs to the op, the module or the model that takes it, not to all of the models.
#[test]
fn the_models_module_owns_no_alias() {
    let (_, root) = sources("src/models")
        .into_iter()
        .find(|(path, _)| path == "src/models/mod.rs")
        .unwrap();
    assert!(!root.contains("type "), "{root}");
}

#[test]
fn only_primitives_name_an_operator() {
    let named = outside_primitives(OPERATOR);
    assert!(
        named.is_empty(),
        "call a stream's method instead: {named:#?}"
    );
}

#[test]
fn only_primitives_run_a_pass() {
    let running = outside_primitives(PASS);
    assert!(
        running.is_empty(),
        "compose the primitives instead: {running:#?}"
    );
}

/// A module composes functions, as `torch.nn` does. It may name a layout and move a tensor itself,
/// which compute nothing.
#[test]
fn modules_compute_only_through_functions() {
    let direct: Vec<_> = sources(MODULES)
        .into_iter()
        .filter(|(_, text)| {
            code(shipped(text))
                .replace("primitives::{Transport,contramap}", "")
                .replace("primitives::hardware::layout", "")
                .contains("primitives")
        })
        .map(|(path, _)| path)
        .collect();
    assert!(
        direct.is_empty(),
        "import `functional` instead: {direct:#?}"
    );
}

/// A function is no module, and takes none: its caller hands over what to apply. Inline tests too.
#[test]
fn functions_implement_no_module() {
    let implementing: Vec<_> = sources("src/functional")
        .into_iter()
        .filter(|(_, text)| {
            // A bound comes after `:` or `+`, once its own lifetimes are gone.
            let mut code = code(text).replace("crate::", "");
            while let Some(from) = code.find("for<'") {
                let to = from + code[from..].find('>').unwrap();
                code.replace_range(from..=to, "");
            }
            names(&code, &["implModule<", ">Module<"])
        })
        .map(|(path, _)| path)
        .collect();
    assert!(
        implementing.is_empty(),
        "move to `modules`: {implementing:#?}"
    );
}

/// A tensor moves with `contramap` or `flat_map`, in inline tests too. Only the values of a host go
/// to and from a chip without one, by PCIe, which shipped code does in one statement.
#[test]
fn no_raw_transfers_outside_primitives() {
    const HOST: &[&str] = &[
        "HostTensor::",
        "HostBufferSlice::",
        ".to_host(",
        ".to_host::<",
    ];
    let mut raw = Vec::new();
    for (path, text) in sources("src") {
        if path.starts_with(PRIMITIVES) || path == "src/lib.rs" {
            continue;
        }
        let moves = names(
            &code(&text),
            &[
                ".tdma",
                ".to_dm(&mutdevice.",
                ".to_hbm_view(&mutdevice.",
                ".cluster_swap(",
                ".chip_shuffle(",
                ".hbm_chip_shuffle(",
                ".hbm_chip_shuffle::<",
            ],
        );
        let copies = code(shipped(&text))
            .split(';')
            .any(|statement| statement.contains("device.pdma") && !names(statement, HOST));
        if moves || copies {
            raw.push(path);
        }
    }
    assert!(raw.is_empty(), "move with a primitive instead: {raw:#?}");
}

#[test]
fn primitives_do_not_know_functions() {
    let inverted: Vec<_> = sources(PRIMITIVES)
        .into_iter()
        .filter(|(_, text)| {
            let shipped = text.split("#[cfg(test)]").next().unwrap();
            code(shipped).contains("functional")
        })
        .map(|(path, _)| path)
        .collect();
    assert!(inverted.is_empty(), "{inverted:#?}");
}

/// A primitive is read whole: a short file, no macro to expand, no `Module` impl, and no trait a
/// caller can name or implement.
#[test]
fn primitives_stay_small_and_closed() {
    const LINES: usize = 350;
    const SEALED: &[&str] = &[
        "src/primitives/mod.rs",
        "src/primitives/hardware/layout/reflect.rs",
    ];
    let open: Vec<_> = sources(PRIMITIVES)
        .into_iter()
        .filter(|(path, text)| {
            let lines = (text.lines().map(str::trim))
                .filter(|line| !line.is_empty() && !line.starts_with("//"))
                .count();
            let code = code(text);
            let bad_trait = names(text, &["pub trait"]) && !SEALED.contains(&path.as_str());
            let leaks_sealed = names(
                &code,
                &[
                    "pubusecommand::Command",
                    "pubusereflect::ConstMapping",
                    "private_bounds",
                    "private_interfaces",
                ],
            );
            let runs_module = names(&code, &["crate::Module", "Module<", "implModule"]);
            lines > LINES
                || bad_trait
                || leaks_sealed
                || runs_module
                || names(text, &["macro_rules!"])
        })
        .map(|(path, _)| path)
        .collect();
    assert!(open.is_empty(), "{open:#?}");
}

#[test]
fn no_file_names_a_customer_model() {
    let words = [
        ["deepseek", "v4"].join("_"),
        ["dsv", "4"].concat(),
        ["43", "l"].concat(),
    ];
    let named: Vec<_> = ["src", "tests"]
        .into_iter()
        .flat_map(sources)
        .filter(|(_, text)| {
            let text = text.to_lowercase();
            words.iter().any(|word| text.contains(word.as_str()))
        })
        .map(|(path, _)| path)
        .collect();
    assert!(named.is_empty(), "{named:#?}");
}

/// A wrapper owns its model's type and is named wherever it is entered: a launch views the model
/// with `of`, and no method of the model is reached through its wrapper.
#[test]
fn a_wrapper_owns_its_model_and_never_derefs() {
    let bad: Vec<_> = sources("src")
        .into_iter()
        .filter(|(path, text)| {
            let code = code(text);
            let derefs = code.split("impl").any(|item| {
                let header = item.split('{').next().unwrap();
                header.contains("Deref") && names(header, &["Sequential<", "Scheduled<"])
            });
            derefs
                || names(&code, &["Scheduled<&", "Sequential<&"])
                || (schedules(path) && code.contains("Sequential<"))
        })
        .map(|(path, _)| path)
        .collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A part of a model runs inside the model's schedule, never as a program of its own.
#[test]
fn scheduled_wraps_only_models() {
    let parts = [
        "Attention",
        "Backbone",
        "Block",
        "BlockWeights",
        "Embedding",
        "Enter",
        "FeedForward",
        "Glu",
        "Layer",
        "Layers",
        "Leave",
        "LmHead",
        "Mlp",
        "Probe",
        "Stack",
    ];
    let mut models = Vec::new();
    let mut bad = Vec::new();
    for (path, text) in sources("src") {
        if path == "src/module.rs" {
            continue;
        }
        let code = code(&text);
        for (at, wrapper) in code.match_indices("Scheduled<") {
            let wrapped = code[at + wrapper.len()..]
                .split(['<', '>', ','])
                .next()
                .unwrap();
            let name = wrapped.rsplit("::").next().unwrap().to_owned();
            if !schedules(&path) || parts.contains(&name.as_str()) {
                bad.push(format!("{path} wraps {name}"));
            }
            models.push(name);
        }
    }
    assert!(!models.is_empty(), "no model runs under `Scheduled`");
    assert!(bad.is_empty(), "{bad:#?}");
}
