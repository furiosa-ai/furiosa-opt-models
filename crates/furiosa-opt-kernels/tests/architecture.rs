//! The layers of the crate: a tensor is data, only `primitives` runs a pass of the hardware, `kernels`
//! compose passes into an op, `functional` names the ops that hold no register, `modules` own weights,
//! `models` are trees of modules, and a schedule runs a whole model as one program.

use std::collections::{BTreeMap, BTreeSet};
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

/// What only a kernel takes or returns: the registers of a pass and the engine that moves. So is the
/// end of a pass, the `Sink` of the primitives.
const REGISTER: &[&str] = &["VrfTensor", "TrfTensor", "Transport"];

const PRIMITIVES: &str = "src/primitives/";
const FUNCTIONS: &str = "src/functional/";
const MODULES: &str = "src/modules/";

/// The modules that one model takes so far: a schedule or a checkpoint's loader names them here, or
/// they hold a weight format that any model may be stored in.
const ONE_MODEL: &[&str] = &[
    "src/modules/attention/items.rs",
    "src/modules/convolution/transpose.rs",
    "src/modules/linear/joint.rs",
    "src/modules/linear/scaled.rs",
];

/// The parts of a model, beside its schedule, that still compose passes themselves.
const MODEL_PASSES: &[&str] = &[
    "src/models/diffusion/minimax_h3/audio/latent.rs",
    "src/models/diffusion/minimax_h3/audio/snake.rs",
    "src/models/diffusion/minimax_h3/audio/waveform.rs",
    "src/models/diffusion/minimax_h3/block/mapping.rs",
    "src/models/diffusion/minimax_h3/split.rs",
];

/// The programs that several decoders run, beside the model that calls each.
const PROGRAMS: &[&str] = &[
    "src/models/decoder/channel_scaled.rs",
    "src/models/decoder/dense.rs",
];

/// What a folder of models holds beside a model.
const SHARED: &[&str] = &["channel_scaled", "dense", "launch", "mod", "rows"];

/// What the crate and its operations hold, and nothing beside them.
const TREE: &[(&str, &[&str])] = &[
    (
        "src",
        &[
            "error.rs",
            "functional",
            "kernels",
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
    ("src/primitives/hardware", &["engine.rs", "mod.rs", "ve"]),
    (
        "src/tensor",
        &[
            "buffer.rs",
            "cache.rs",
            "layout",
            "live.rs",
            "memory.rs",
            "mod.rs",
            "parameter.rs",
            "prelude.rs",
            "quantization.rs",
            "scalar.rs",
            "view.rs",
        ],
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
    // One entry a `model_type`, beside the geometry, the launch operands and the programs that decoders
    // share.
    (
        "src/models/decoder",
        &[
            "bamba.rs",
            "channel_scaled.rs",
            "deepseek_v2.rs",
            "dense.rs",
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
            "activation.rs",
            "attention.rs",
            "collective.rs",
            "convolution.rs",
            "elementwise.rs",
            "embedding.rs",
            "linear.rs",
            "mod.rs",
            "normalization.rs",
            "quantization.rs",
            "rotary.rs",
            "routing.rs",
            "shape.rs",
        ],
    ),
    // How each of them runs.
    (
        "src/kernels",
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
const LAYERS: &[&str] = &[
    "tensor",
    "primitives",
    "kernels",
    "functional",
    "modules",
    "models",
];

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
        item.contains("mod ") && item.ends_with("tests {")
    });
    tests.map_or(text, |(at, _)| &text[..at])
}

/// Whether `path` is a model's schedule, a part of one, or a program that schedules share.
fn schedules(path: &str) -> bool {
    path.starts_with("src/models/")
        && (path.ends_with("/schedule.rs")
            || path.contains("/schedule/")
            || PROGRAMS.contains(&path))
}

/// The model that `path` is a part of: `src/models/<kind>/<model>`, a folder or a file.
fn model(path: &str) -> Option<&str> {
    let mut parts = path.strip_prefix("src/models/")?.split('/').skip(1);
    let name = parts.next()?.trim_end_matches(".rs");
    (!SHARED.contains(&name)).then_some(name)
}

/// Whether `code` names a primitive that computes. A move computes nothing.
fn computes(code: &str) -> bool {
    code.replace("primitives::{Transport,contramap}", "")
        .contains("primitives")
}

/// The module that the file at `path` is.
fn module(path: &str) -> String {
    let path = path.trim_end_matches(".rs");
    let path = path.trim_end_matches("/mod").trim_end_matches("/lib");
    path.replacen("src", "crate", 1).replace('/', "::")
}

/// The shipped text of every module of the crate by its path, without comments. A module written in
/// its parent's file is one of its own.
fn modules() -> BTreeMap<String, String> {
    fn visit(name: &str, text: &str, modules: &mut BTreeMap<String, String>) {
        let mut own = String::new();
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            let child = (line.strip_suffix(" {"))
                .and_then(|line| line.split_once("mod "))
                .filter(|(visibility, _)| visibility.is_empty() || visibility.starts_with("pub"));
            let Some((_, child)) = child else {
                own.extend([line, "\n"]);
                continue;
            };
            let body: String = (lines.by_ref())
                .take_while(|line| *line != "}")
                .flat_map(|line| [line.strip_prefix("    ").unwrap_or(line), "\n"])
                .collect();
            visit(&format!("{name}::{child}"), &body, modules);
        }
        modules.insert(name.to_owned(), own);
    }
    let mut modules = BTreeMap::new();
    for (path, text) in sources("src") {
        let name = module(&path);
        let text: String = (shipped(&text).lines())
            .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .flat_map(|line| [line.trim_end(), "\n"])
            .collect();
        visit(&name, &text, &mut modules);
    }
    modules
}

/// Every name the `use` declarations of `text` bring in, with the path it stands for.
fn imports(text: &str) -> Vec<(String, String)> {
    fn expand(prefix: &str, tree: &str, found: &mut Vec<(String, String)>) {
        let Some((path, group)) = tree.split_once('{') else {
            let (path, renamed) = tree.split_once(" as ").unwrap_or((tree, ""));
            let path = format!("{prefix}{}", path.trim());
            let path = path.trim_end_matches("::self");
            let last = path.rsplit("::").next().unwrap();
            let name = if renamed.is_empty() { last } else { renamed };
            found.push((name.to_owned(), path.to_owned()));
            return;
        };
        let prefix = format!("{prefix}{}", path.trim());
        let mut depth = 0;
        let separates = |c: char| {
            depth += i32::from(c == '{') - i32::from(c == '}');
            c == ',' && depth == 0
        };
        (group.trim().strip_suffix('}').unwrap().split(separates))
            .filter(|tree| !tree.trim().is_empty())
            .for_each(|tree| expand(&prefix, tree, found));
    }
    let mut found = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let declared = (line.split_once("use "))
            .filter(|(visibility, _)| visibility.is_empty() || visibility.starts_with("pub"));
        let Some((_, tree)) = declared else { continue };
        let mut tree = tree.to_owned();
        while !tree.ends_with(';') {
            tree.push_str(lines.next().unwrap());
        }
        expand("", tree.trim_end_matches(';'), &mut found);
    }
    found
}

/// The identifiers and paths of `code`.
fn paths(code: &str) -> impl Iterator<Item = &str> {
    code.split(|c: char| !c.is_alphanumeric() && c != '_' && c != ':')
        .map(|path| path.trim_matches(':'))
        .filter(|path| !path.is_empty())
}

/// What a module's `text` declares as `name`: a function without its body, anything else whole.
fn item<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    const KEYWORDS: &[&str] = &["fn", "type", "struct", "enum", "trait", "const"];
    let mut axes = (text.split("axes![").skip(1)).map(|axes| axes.split(']').next().unwrap());
    if let Some(axes) = axes.find(|axes| paths(axes).any(|axis| axis == name)) {
        return Some(axes);
    }
    let mut lines = text.split_inclusive('\n').scan(0, |end, line| {
        let start = *end;
        *end += line.len();
        Some((start, line))
    });
    // An item starts at its module's margin.
    let (start, first, keyword) = lines.by_ref().find_map(|(start, line)| {
        let words: Vec<_> = paths(line).take_while(|_| !line.starts_with(' ')).collect();
        let pair =
            (words.windows(2)).find(|pair| KEYWORDS.contains(&pair[0]) && pair[1] == name)?;
        Some((start, line, pair[0]))
    })?;
    let mut depth = 0;
    let (end, last) = [(start, first)]
        .into_iter()
        .chain(lines)
        .find(|(_, line)| {
            let count = |brackets: [char; 3]| line.matches(brackets).count() as i32;
            depth += count(['(', '[', '{']) - count([')', ']', '}']);
            let line = line.trim_end();
            match keyword {
                "fn" => line.ends_with('{') && !line.starts_with(' '),
                _ => depth == 0 && line.ends_with([';', '}']),
            }
        })?;
    Some(&text[start..end + last.len()])
}

/// The module that declares what `path` stands for in `module`, and its name there.
fn resolve(
    modules: &BTreeMap<String, String>,
    module: &str,
    path: &str,
) -> Option<(String, String)> {
    let text = modules.get(module)?;
    let (first, rest) = path.split_once("::").unwrap_or((path, ""));
    let child = match first {
        "crate" => first.to_owned(),
        "self" => module.to_owned(),
        "super" => module.rsplit_once("::")?.0.to_owned(),
        _ => format!("{module}::{first}"),
    };
    if !rest.is_empty() && modules.contains_key(&child) {
        return resolve(modules, &child, rest);
    }
    if rest.is_empty() && item(text, first).is_some() {
        return Some((module.to_owned(), first.to_owned()));
    }
    let (_, imported) = imports(text).into_iter().find(|(name, _)| name == first)?;
    if imported.split("::").next() == Some(first) {
        return None;
    }
    let path = [imported.as_str(), rest].join("::");
    resolve(modules, module, path.trim_end_matches(':'))
}

/// Whether what `module` declares as `name` names a register, itself or through a type alias.
fn holds_register(modules: &BTreeMap<String, String>, module: &str, name: &str) -> bool {
    let mut open = vec![(module.to_owned(), name.to_owned())];
    let mut seen = BTreeSet::new();
    while let Some((module, name)) = open.pop() {
        for path in paths(item(&modules[&module], &name).unwrap()) {
            let register = |part: &str| REGISTER.iter().any(|name| part.starts_with(name));
            let named = resolve(modules, &module, path);
            let ends = |(module, name): &(String, String)| {
                module.starts_with("crate::primitives") && name == "Sink"
            };
            if path.split("::").any(register) || named.as_ref().is_some_and(ends) {
                return true;
            }
            let aliased = named.filter(|(module, name)| {
                let declared = item(&modules[module], name).unwrap();
                declared.split('<').next().unwrap().contains("type ")
            });
            open.extend(aliased.filter(|alias| seen.insert(alias.clone())));
        }
    }
    false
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

/// Shipped code names only its own layer and the ones below, and of a model only its schedule names
/// a kernel or a pass. Inline tests may build on any.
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

    let passes: Vec<_> = sources("src/models")
        .into_iter()
        .filter(|(path, text)| {
            let code = code(shipped(text));
            !schedules(path) && (code.contains("crate::kernels") || computes(&code))
        })
        .map(|(path, _)| path)
        .collect();
    assert_eq!(
        passes, MODEL_PASSES,
        "call a function, or move to `schedule.rs`"
    );
}

/// A function is the name of a kernel, and nothing beside it.
#[test]
fn functions_only_reexport_kernels() {
    let written: Vec<_> = sources(FUNCTIONS)
        .into_iter()
        .filter(|(_, text)| {
            let code = code(text).replace("pub(crate)", "pub");
            let mut rest = code.as_str();
            while !rest.is_empty() {
                let end = if rest.starts_with("pubusecrate::kernels::") {
                    rest.find(';')
                } else if rest.starts_with("pubmod") {
                    rest.find([';', '{'])
                } else {
                    rest.starts_with('}').then_some(0)
                };
                let Some(end) = end else { return true };
                rest = &rest[end + 1..];
            }
            false
        })
        .map(|(path, _)| path)
        .collect();
    assert!(written.is_empty(), "write it in `kernels`: {written:#?}");
}

/// A caller of a function holds tensors alone: no register is in a signature, nor behind a type alias
/// it names, and no module is re-exported whole.
#[test]
fn functions_expose_no_register() {
    let modules = modules();
    let exposed: Vec<_> = (modules.iter())
        .filter(|(module, _)| module.starts_with("crate::functional"))
        .flat_map(|(_, text)| imports(text))
        .map(|(_, path)| path)
        .filter(|path| {
            resolve(&modules, "crate", path)
                .is_none_or(|(module, name)| holds_register(&modules, &module, &name))
        })
        .collect();
    assert!(exposed.is_empty(), "keep in `kernels`: {exposed:#?}");
}

/// Every exported function of `functional` carries its `torch.nn.functional` name directly at its
/// kernel definition (no `as` aliases), and every re-export is used by a module or model tree.
#[test]
fn functions_have_torch_names() {
    fn allowed(group: &str, name: &str) -> bool {
        let prefixes: &[&str] = match group {
            "activation" => &[
                "gelu",
                "quick_gelu",
                "sigmoid",
                "silu",
                "tanh",
                "softplus",
                "swiglu",
            ],
            "attention" => &[
                "scaled_dot_product_attention",
                "rms_norm",
                "linear_joint",
                "copy_tokens",
                "diagonal_mask",
                "scale",
                "byte_offset",
                "byte_offsets",
            ],
            "collective" => &["all_reduce", "all_gather", "add_partial", "reduce_packed"],
            "convolution" => &[
                "conv1d",
                "conv_transpose1d",
                "interpolate",
                "unfold",
                "patchify_channels",
                "unpatchify_channels",
                "add_scaled",
                "mean",
                "rows",
                "store",
            ],
            "elementwise" => &[
                "add",
                "addcmul",
                "mul",
                "cast",
                "clamp",
                "lerp",
                "denormalize",
                "full",
            ],
            "embedding" => &["embedding", "scatter", "slice_scatter", "reorder"],
            "linear" => &[
                "linear",
                "argmax",
                "swiglu",
                "shift_scale",
                "read",
                "write",
                "land_columns",
            ],
            "normalization" => &["rms_norm", "layer_norm", "apply_norm", "store"],
            "quantization" => &["quantize"],
            "rotary" => &["rotate", "embedding", "temper"],
            "routing" => &[
                "topk",
                "normalize_l1",
                "router_weights",
                "combine_experts",
                "reduce_experts",
            ],
            "shape" => &["reshape", "cat", "trim", "read_span", "write_span"],
            _ => &[],
        };
        prefixes
            .iter()
            .any(|prefix| name == *prefix || name.starts_with(&format!("{prefix}_")))
    }

    let modules = modules();
    let mut bad = Vec::new();

    for (path, text) in sources(FUNCTIONS) {
        if shipped(&text)
            .lines()
            .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .any(|line| line.contains(" as "))
        {
            bad.push(format!("{path} re-exports with `as`"));
        }
    }

    let files: BTreeMap<_, _> = sources("src")
        .into_iter()
        .map(|(path, _)| (module(&path), path))
        .collect();
    let file = |mut name: &str| {
        while !files.contains_key(name) {
            name = name.rsplit_once("::").unwrap().0;
        }
        files[name].as_str()
    };
    let consumers: Vec<(Vec<(String, String)>, &str)> = modules
        .iter()
        .filter(|(name, text)| {
            text.contains("functional")
                && (name.starts_with("crate::modules")
                    || (name.starts_with("crate::models") && !schedules(file(name))))
        })
        .map(|(_, text)| (imports(text), text.as_str()))
        .collect();

    for (module, text) in &modules {
        let Some(rest) = module.strip_prefix("crate::functional::") else {
            continue;
        };
        let group = rest.split("::").next().unwrap();
        let rel_mod = module.strip_prefix("crate::").unwrap();
        for (name, path) in imports(text) {
            let is_fn = resolve(&modules, "crate", &path)
                .and_then(|(decl_mod, decl_name)| item(&modules[&decl_mod], &decl_name))
                .is_some_and(|decl| {
                    decl.lines().any(|line| {
                        let words: Vec<_> = paths(line).collect();
                        words.windows(2).any(|w| w[0] == "fn" && w[1] == name)
                    })
                });
            if is_fn && !allowed(group, &name) {
                bad.push(format!("{module}::{name} is not an approved name"));
            }
            let full = format!("{rel_mod}::{name}");
            let used = consumers.iter().any(|(uses, clean)| {
                clean.contains(&full)
                    || uses.iter().any(|(alias, upath)| {
                        upath.ends_with(&full)
                            || upath.split_once("functional::").is_some_and(|(_, suffix)| {
                                let prefix = format!("functional::{suffix}::");
                                full.strip_prefix(&prefix)
                                    .is_some_and(|tail| clean.contains(&format!("{alias}::{tail}")))
                            })
                            || (upath.ends_with("::functional")
                                && full.strip_prefix("functional::").is_some_and(|tail| {
                                    clean.contains(&format!("{alias}::{tail}"))
                                }))
                    })
            });
            if !used {
                bad.push(format!("{module}::{name} is unused by modules/models"));
            }
        }
    }

    assert!(bad.is_empty(), "fix functional surface: {bad:#?}");
}

/// A module calls functions, not the kernels that run them.
#[test]
fn modules_name_no_kernel() {
    let named: Vec<_> = sources(MODULES)
        .into_iter()
        .filter(|(_, text)| code(shipped(text)).contains("crate::kernels"))
        .map(|(path, _)| path)
        .collect();
    assert!(named.is_empty(), "import `functional` instead: {named:#?}");
}

/// A file of `modules` serves several models, whether they name it or a module that does. What one
/// model takes is a part of that model.
#[test]
fn a_module_serves_several_models() {
    let modules = modules();
    let files: BTreeMap<_, _> = sources("src")
        .into_iter()
        .map(|(path, _)| (module(&path), path))
        .collect();
    // A module written in its parent's file belongs to that file.
    let file = |module: &str| {
        let mut module = module;
        while !files.contains_key(module) {
            module = module.rsplit_once("::").unwrap().0;
        }
        files[module].as_str()
    };
    let mut callers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, text) in &modules {
        let caller = file(name);
        let named = (imports(text).into_iter().map(|(_, path)| path)).chain(
            paths(text)
                .filter(|path| path.contains("::"))
                .map(str::to_owned),
        );
        for (declaring, _) in named.filter_map(|path| resolve(&modules, name, &path)) {
            let declaring = file(&declaring);
            // A folder names what it re-exports, which is no use of it.
            let folder = caller.strip_suffix("mod.rs");
            if declaring != caller && folder.is_none_or(|folder| !declaring.starts_with(folder)) {
                callers.entry(declaring).or_default().insert(caller);
            }
        }
    }
    let single: Vec<_> = (sources(MODULES).iter())
        .filter(|(_, text)| {
            shipped(text)
                .lines()
                .any(|line| line.starts_with("pub struct "))
        })
        .filter_map(|(path, _)| {
            let mut open = vec![path.as_str()];
            let (mut seen, mut models) = (BTreeSet::new(), BTreeSet::new());
            while let Some(path) = open.pop() {
                for caller in callers.get(path).into_iter().flatten() {
                    if caller.starts_with("src/models/") {
                        models.insert(model(caller));
                    } else if seen.insert(caller) {
                        open.push(caller);
                    }
                }
            }
            // What the decoders share serves each of them.
            (models.len() < 2 && !models.contains(&None)).then(|| path.clone())
        })
        .collect();
    assert_eq!(single, ONE_MODEL, "move into its model");
}

/// An operation without a program yet is a leaf of the catalog: a module, or a part of a model's
/// tree. No kernel, primitive or schedule stops at one.
#[test]
fn todo_stays_in_the_catalog() {
    let stopping: Vec<_> = sources("src")
        .into_iter()
        .filter(|(path, text)| {
            let catalog =
                path.starts_with(MODULES) || path.starts_with("src/models/") && !schedules(path);
            !catalog && code(text).contains("todo!(")
        })
        .map(|(path, _)| path)
        .collect();
    assert!(stopping.is_empty(), "write its program: {stopping:#?}");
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
    assert!(running.is_empty(), "move to `kernels`: {running:#?}");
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

/// A schedule runs its own model: what two models run alike is a program that names neither, and
/// what a model takes from another is in its tree.
#[test]
fn a_schedule_names_no_other_model() {
    let files = sources("src/models");
    let models: BTreeSet<_> = files.iter().filter_map(|(path, _)| model(path)).collect();
    let named: BTreeSet<_> = (files.iter())
        .filter(|(path, _)| schedules(path))
        .flat_map(|(path, text)| {
            (shipped(text).lines())
                .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
                .flat_map(paths)
                .flat_map(|names| names.split("::"))
                .filter(|name| models.contains(name) && model(path) != Some(name))
                .map(move |name| format!("{path} names {name}"))
        })
        .collect();
    assert!(
        named.is_empty(),
        "share a program, or name it in the model's tree: {named:#?}"
    );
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
        "traitMode",
        "traitCut",
        "structFew",
        "structMany",
        "structGuest",
        "structDeferred",
        "Begin(",
    ];
    // A trait that carries a program's shape is such a language, whatever comes before `Spec`.
    let specifies = |code: &str| {
        code.split("trait").skip(1).any(|rest| {
            let name = rest.find(|c: char| !c.is_alphanumeric() && c != '_');
            rest[..name.unwrap_or(rest.len())].ends_with("Spec")
        })
    };
    let spoken: Vec<_> = sources("src/models/decoder")
        .into_iter()
        .map(|(path, text)| (path, code(&text)))
        .filter(|(_, code)| names(code, RETIRED) || specifies(code))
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

/// The engine launches models: what it packs, binds or loads for one is named by the model, the
/// module or the tensor that takes it, in its tests too.
#[test]
fn the_engine_names_no_kernel_or_primitive() {
    let below = ["functional", "kernels", "primitives"]
        .map(|layer| format!("furiosa_opt_kernels::{layer}"));
    let named: Vec<_> = sources("../furiosa-opt-models/src")
        .into_iter()
        .filter(|(_, text)| {
            let code = code(text);
            // A test module's `use` is indented.
            let text: Vec<_> = text.lines().map(str::trim_start).collect();
            (imports(&text.join("\n")).iter())
                .any(|(_, path)| below.iter().any(|b| path.starts_with(b)))
                || below.iter().any(|below| code.contains(below))
        })
        .map(|(path, _)| path)
        .collect();
    assert!(
        named.is_empty(),
        "name it in a module or a model: {named:#?}"
    );
}

/// The engine's models and registry read its checkpoints, which name neither.
#[test]
fn a_checkpoint_names_no_model_that_reads_it() {
    let upward: Vec<_> = sources("../furiosa-opt-models/src/checkpoint")
        .into_iter()
        .filter(|(path, text)| {
            // A config is checked before any model exists, in its tests too.
            let text = match path.contains("/checkpoint/config/") {
                true => text.as_str(),
                false => shipped(text),
            };
            imports(text).iter().any(|(_, path)| {
                ["crate::models", "crate::registry"]
                    .iter()
                    .any(|up| path.starts_with(up))
            }) || names(&code(text), &["crate::models::", "crate::registry::"])
        })
        .map(|(path, _)| path)
        .collect();
    assert!(
        upward.is_empty(),
        "move what they share into the checkpoint: {upward:#?}"
    );
}

/// A load lies with the module, the quantization or the model it loads.
#[test]
fn a_load_is_filed_by_what_it_loads() {
    const LOAD: &str = "../furiosa-opt-models/src/checkpoint/load/";
    let misfiled: Vec<_> = sources(LOAD)
        .into_iter()
        .filter_map(|(path, _)| {
            let place = path.strip_prefix(LOAD).unwrap();
            let filed = ["mod.rs", "modules/", "quantization/", "models/"];
            (!filed.iter().any(|folder| place.starts_with(folder))).then_some(path)
        })
        .collect();
    assert!(
        misfiled.is_empty(),
        "file a load by its subject: {misfiled:#?}"
    );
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
        .filter(|(_, text)| computes(&code(shipped(text))))
        .map(|(path, _)| path)
        .collect();
    assert!(
        direct.is_empty(),
        "import `functional` instead: {direct:#?}"
    );
}

/// A kernel is no module, and takes none: its caller hands over what to apply. Inline tests too.
#[test]
fn kernels_implement_no_module() {
    let implementing: Vec<_> = sources("src/kernels")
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

/// A unit of the device runs a pass of a primitive. Shipped code hands the whole device over, under
/// any name, and neither fills nor rounds a tensor on a unit itself.
#[test]
fn kernels_use_no_raw_unit() {
    const UNITS: &[&str] = &[".main", ".sub", ".tdma", ".pdma"];
    let takes = |code: &str| {
        UNITS.iter().any(|unit| {
            // A method of that name is no unit: `x.sub(y)`.
            code.match_indices(unit).any(|(at, _)| {
                let next = code[at + unit.len()..].chars().next();
                !next.is_some_and(|c| c.is_alphanumeric() || "_(:".contains(c))
            })
        })
    };
    let raw: Vec<_> = ["src/kernels", "src/modules", "src/models"]
        .into_iter()
        .flat_map(sources)
        .filter(|(_, text)| {
            let code = code(shipped(text));
            takes(&code) || names(&code, &[".memset(", ".round_to("])
        })
        .map(|(path, _)| path)
        .collect();
    assert!(raw.is_empty(), "call a primitive instead: {raw:#?}");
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
            names(&code(shipped), &["kernels", "functional"])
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
    let open: Vec<_> = sources(PRIMITIVES)
        .into_iter()
        .filter(|(path, text)| {
            let lines = (text.lines().map(str::trim))
                .filter(|line| !line.is_empty() && !line.starts_with("//"))
                .count();
            let code = code(text);
            let bad_trait = names(text, &["pub trait"]) && path != "src/primitives/mod.rs";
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
