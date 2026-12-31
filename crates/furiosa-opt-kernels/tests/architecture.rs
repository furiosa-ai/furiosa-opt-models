//! The layers of the crate: a tensor is data, only `primitives` runs a pass of the hardware,
//! `functional` composes passes into the functions of a model, `modules` own weights and hold no
//! register, `models` are trees of modules, and a schedule runs a whole model as one program.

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

/// What only a function or a schedule holds: the registers of a pass. So is the end of a pass, the
/// `Sink` of the primitives.
const REGISTER: &[&str] = &["VrfTensor", "TrfTensor"];

const PRIMITIVES: &str = "src/primitives/";
const FUNCTIONS: &str = "src/functional/";
const MODULES: &str = "src/modules/";

/// The modules that one model takes so far: a schedule or a checkpoint's loader names them here, or
/// they hold a weight format that any model may be stored in.
const ONE_MODEL: &[&str] = &["src/modules/diffusion/block.rs"];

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
    // The groups of `torch.nn.functional`.
    (
        "src/functional",
        &[
            "activation",
            "attention",
            "collective",
            "convolution",
            "elementwise",
            "embedding",
            "linear",
            "mod.rs",
            "normalization",
            "quantization",
            "rotary",
            "routing.rs",
            "shape",
        ],
    ),
];

/// Models whose published name holds a version.
const PUBLISHED: &[&str] = &["deepseek_v2"];

/// Every layer, below the ones that may name it.
const LAYERS: &[&str] = &["tensor", "primitives", "functional", "modules", "models"];

/// The functions of `functional`, by the module that owns each: the names of `torch.nn.functional`
/// and `torch`.
const CANONICAL: &[(&str, &[&str])] = &[
    (
        "activation/mod.rs",
        &[
            "gelu",
            "gelu_tanh",
            "quick_gelu",
            "sigmoid",
            "silu",
            "softplus",
            "swiglu",
            "tanh",
        ],
    ),
    ("attention/mod.rs", &["scaled_dot_product_attention"]),
    ("collective/mod.rs", &["all_gather", "all_reduce"]),
    ("convolution/mod.rs", &["conv1d", "interpolate", "unfold"]),
    (
        "elementwise/mod.rs",
        &["add", "addcmul", "cast", "clamp", "lerp", "mul"],
    ),
    ("embedding/mod.rs", &["embedding", "scatter"]),
    ("linear/mod.rs", &["argmax", "linear"]),
    ("normalization/mod.rs", &["layer_norm", "rms_norm"]),
    ("quantization/mod.rs", &["quantize"]),
    ("rotary/mod.rs", &["rotate"]),
    ("routing.rs", &["normalize", "topk"]),
    ("shape/mod.rs", &["cat", "reshape"]),
];

/// What the compiler's own library calls the lanes, tags and casts of a pass, and an allocation.
/// `tensor` and `primitives` have names of their own for each.
const VISA: &[&str] = &[
    "furiosa_opt_std",
    ".narrow(",
    ".widen(",
    "BitReq",
    "TagGuard",
    "Branched",
    "CommitScalar",
    "FetchCast",
    "CastEngineCast",
    "DmTensor::new",
    "HbmTensor::new",
];

/// The views that nothing proves, or that `tensor::view` names. A buffer's `alias` takes its bytes.
const RAW_VIEW: &[&str] = &[
    ".reshape(",
    ".reshape::<",
    ".relabel(",
    ".relabel::<",
    ".alias()",
    ".alias::<",
    ".tile::<m![",
    ".pad::<",
];

/// How a name says what holds a value or how it is computed, which its type or its module says.
const BANNED_SUFFIXES: &[&str] = &[
    "_dm",
    "_hbm",
    "_vrf",
    "_trf",
    "_held",
    "_carried",
    "_staged",
    "_live",
    "_tile",
    "_tiles",
    "_rows",
    "_views",
    "_window",
    "_blocked",
    "_panel",
    "_panels",
    "_prefix",
    "_spread",
    "_interleaved",
    "_parts",
    "_bands",
    "_groups",
    "_heads",
    "_sums",
    "_wide",
    "_single",
    "_fp8",
    "_nvfp4",
    "_codes",
    "_scalar",
    "_unweighted",
    "_retained",
    "_inner",
    "_helper",
    "_impl",
    "_fn",
    "_raw",
    "_direct",
    "_fast",
];

/// The traits that another crate implements.
const BOUNDARIES: &[&str] = &[
    "Audio",
    "Build",
    "Child",
    "Memory",
    "Module",
    "Patch",
    "RowEncoder",
    "Transfer",
    "Vision",
    "Visit",
];

/// Makes the sizes a span names the constant arguments of its views, which only the span's own
/// parameters can be.
const EXTENT: &str = "Extent";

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

/// The free functions of a file's shipped `text`: what comes before each `fn`, and its name.
fn free_functions(text: &str) -> Vec<(&str, &str)> {
    let mut previous = "";
    (shipped(text).lines())
        .filter(|line| {
            let tested = std::mem::replace(&mut previous, line) == "#[cfg(test)]";
            !tested && !line.starts_with([' ', '/'])
        })
        .filter_map(|line| line.split_once("fn "))
        .filter(|(before, _)| {
            (before
                .split(' ')
                .map(|word| word.split('(').next().unwrap()))
            .all(|word| matches!(word, "" | "pub" | "const" | "unsafe" | "async"))
        })
        .map(|(before, rest)| (before, paths(rest).next().unwrap()))
        .collect()
}

/// The names that `text` declares with `keyword`.
fn declared<'a>(text: &'a str, keyword: &str) -> Vec<&'a str> {
    (text.lines())
        .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            words.find(|word| *word == keyword)?;
            paths(words.next()?).next()
        })
        .collect()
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

/// The modules beside the schedules that call functions: those of `modules`, and the trees of models
/// that compose no pass themselves.
fn callers(modules: &BTreeMap<String, String>) -> Vec<(&str, &str)> {
    let files: BTreeMap<_, _> = sources("src")
        .into_iter()
        .map(|(path, _)| (module(&path), path))
        .collect();
    (modules.iter())
        .filter(|(name, _)| {
            let mut name = name.as_str();
            while !files.contains_key(name) {
                name = name.rsplit_once("::").unwrap().0;
            }
            let path = files[name].as_str();
            path.starts_with(MODULES)
                || path.starts_with("src/models/")
                    && !schedules(path)
                    && !MODEL_PASSES.contains(&path)
        })
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect()
}

/// What `text`, a part of `module`, names of `functional`: the declaring module and the name.
fn functions(
    modules: &BTreeMap<String, String>,
    module: &str,
    text: &str,
) -> BTreeSet<(String, String)> {
    let named = (imports(text).into_iter().map(|(_, path)| path)).chain(
        paths(text)
            .filter(|path| path.contains("::"))
            .map(str::to_owned),
    );
    named
        .filter_map(|path| resolve(modules, module, &path))
        .filter(|(declaring, _)| declaring.starts_with("crate::functional::"))
        .collect()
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

/// Shipped code names only its own layer and the ones below, and of a model only its schedule composes
/// passes. Inline tests may build on any.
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
        .filter(|(path, text)| !schedules(path) && computes(&code(shipped(text))))
        .map(|(path, _)| path)
        .collect();
    assert_eq!(
        passes, MODEL_PASSES,
        "call a function, or move to `schedule.rs`"
    );
}

/// The code beside the schedules, a module or a part of a model's tree, holds tensors alone: it names
/// no register, and nothing of `functional` whose signature has one, itself or behind a type alias.
#[test]
fn modules_hold_no_register() {
    let modules = modules();
    let mut held = Vec::new();
    for (module, text) in callers(&modules) {
        if paths(text).any(|path| REGISTER.contains(&path)) {
            held.push(format!("{module} names a register"));
        }
        for (declaring, name) in functions(&modules, module, text) {
            if holds_register(&modules, &declaring, &name) {
                held.push(format!("{module} takes {declaring}::{name}"));
            }
        }
    }
    assert!(held.is_empty(), "leave it to a function: {held:#?}");
}

/// A function that a module or a model's tree calls has its `torch.nn.functional` name, where it is
/// written: `functional` renames nothing.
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
                "quantize",
            ],
            "normalization" => &["rms_norm", "layer_norm", "apply_norm", "store"],
            "quantization" => &["quantize"],
            "rotary" => &["rotate", "embedding", "temper"],
            "routing" => &["topk", "normalize"],
            "shape" => &["reshape", "cat", "trim", "read_span", "write_span"],
            _ => &[],
        };
        prefixes
            .iter()
            .any(|prefix| name == *prefix || name.starts_with(&format!("{prefix}_")))
    }

    let modules = modules();
    let mut bad: Vec<_> = sources(FUNCTIONS)
        .into_iter()
        .flat_map(|(path, text)| {
            (shipped(&text).lines().map(str::to_owned))
                .filter(|line| line.starts_with("pub") && line.contains("use "))
                .filter(|line| {
                    let mut named = line.split(" as ").skip(1);
                    named.any(|name| name.starts_with(|c: char| c.is_ascii_lowercase()))
                })
                .map(move |line| format!("{path} renames: {line}"))
                .collect::<Vec<_>>()
        })
        .collect();
    for (module, text) in callers(&modules) {
        for (declaring, name) in functions(&modules, module, text) {
            let group = declaring.split("::").nth(2).unwrap();
            let is_fn = (item(&modules[&declaring], &name).unwrap().lines()).any(|line| {
                let words: Vec<_> = paths(line).collect();
                words.windows(2).any(|pair| pair == ["fn", name.as_str()])
            });
            if is_fn && !allowed(group, &name) {
                bad.push(format!("{module} calls {declaring}::{name}"));
            }
        }
    }
    assert!(bad.is_empty(), "name it as torch does: {bad:#?}");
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
/// tree. No function, primitive or schedule stops at one.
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
fn the_engine_names_no_function_or_primitive() {
    let below = ["functional", "primitives"].map(|layer| format!("furiosa_opt_kernels::{layer}"));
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

/// The compiler's library stays below `functional`: only `tensor` and `primitives` name it, so the
/// other layers hold its layout language alone, and no view that nothing proves.
#[test]
fn only_tensor_and_primitives_import_furiosa_opt_std() {
    let mut named = Vec::new();
    for (path, text) in [FUNCTIONS, MODULES, "src/models"]
        .into_iter()
        .flat_map(sources)
    {
        // A type's arguments are no part of its name.
        let code = code(shipped(&text)).replace("Tensor::<", "Tensor<");
        let allocates = (code.split("Tensor<").skip(1)).any(|rest| {
            let mut depth = 1;
            let end = rest.find(|c| {
                depth += i32::from(c == '<') - i32::from(c == '>');
                depth == 0
            });
            end.is_some_and(|end| rest[end..].starts_with(">::new("))
        });
        // The entries of a pool are the host's to bound.
        let safe = code.replace("unsafe{Entry::from_layer", "");
        let views = !path.starts_with("src/models/") && names(&safe, RAW_VIEW);
        let vouches = !path.starts_with("src/models/") && safe.contains("unsafe");
        named.extend(
            (VISA.iter().filter(|word| code.contains(**word)))
                .copied()
                .chain(allocates.then_some("Tensor::<..>::new"))
                .chain(views.then_some("a raw view"))
                .chain(vouches.then_some("unsafe"))
                .map(|word| format!("{path} names {word}")),
        );
    }
    assert!(
        named.is_empty(),
        "take it from `tensor` or `primitives`: {named:#?}"
    );
}

/// `functional` is the functions of torch: each once, in the module of its kind, and no other beside
/// them. What they are made of is a method of the type it serves.
#[test]
fn functional_exposes_only_canonical_ops() {
    let files = sources(FUNCTIONS);
    let mut exposed: Vec<_> = (files.iter())
        .flat_map(|(path, text)| {
            (free_functions(text).into_iter())
                .filter(|(before, _)| before.starts_with("pub"))
                .map(|(_, name)| (path.strip_prefix(FUNCTIONS).unwrap(), name))
        })
        .collect();
    exposed.sort_unstable();
    let canonical: Vec<_> = (CANONICAL.iter())
        .flat_map(|(file, names)| names.iter().map(move |name| (*file, *name)))
        .collect();
    assert_eq!(exposed, canonical, "make it a method, or private");

    let renamed: Vec<_> = (files.iter())
        .flat_map(|(path, text)| {
            (shipped(text).split(';').map(str::trim_start))
                .filter(|item| item.starts_with("pub use ") && item.contains(" as "))
                .map(move |item| format!("{path}: {item}"))
        })
        .collect();
    assert!(renamed.is_empty(), "name it once: {renamed:#?}");
}

/// A private function has two callers. One caller's is its body, a closure in it, or a method.
#[test]
fn no_single_use_private_free_functions() {
    let mut single = Vec::new();
    for (path, text) in LAYERS
        .iter()
        .flat_map(|layer| sources(&format!("src/{layer}")))
    {
        let code: String = (shipped(&text).lines())
            .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .flat_map(|line| [line, "\n"])
            .collect();
        for (before, name) in free_functions(&text) {
            let calls = code.match_indices(name).filter(|(at, _)| {
                let (head, tail) = (&code[..*at], &code[at + name.len()..]);
                let whole = !head.ends_with(|c: char| c.is_alphanumeric() || "_.".contains(c));
                whole
                    && !head.ends_with("fn ")
                    && (tail.starts_with('(') || tail.starts_with("::<"))
            });
            if !before.starts_with("pub") && calls.count() < 2 {
                single.push(format!("{path}: {name}"));
            }
        }
    }
    assert!(single.is_empty(), "fold it into its caller: {single:#?}");
}

/// What a module does is its `forward`, or a method.
#[test]
fn no_free_functions_in_modules() {
    let files = sources(MODULES);
    let free: Vec<_> = (files.iter())
        .flat_map(|(path, text)| {
            (free_functions(text).into_iter()).map(move |(_, name)| format!("{path}: {name}"))
        })
        .collect();
    assert!(free.is_empty(), "make it a method: {free:#?}");
}

/// Beside the names of torch, a function is a verb of one or two words: its type says what it holds,
/// and its module what it is about.
#[test]
fn internal_functions_obey_naming_grammar() {
    let canonical: BTreeSet<_> = (CANONICAL.iter())
        .flat_map(|(_, names)| names.iter().copied())
        .collect();
    let mut bad = Vec::new();
    for (path, text) in sources(FUNCTIONS) {
        let modules: Vec<_> = (path.strip_prefix(FUNCTIONS).unwrap().split('/').rev())
            .map(|part| part.trim_end_matches(".rs"))
            .filter(|part| *part != "mod")
            .take(2)
            .collect();
        for name in declared(shipped(&text), "fn") {
            let long = name.matches('_').count() > 1;
            let suffixed = BANNED_SUFFIXES.iter().any(|suffix| name.ends_with(suffix));
            let prefixed = (modules.iter()).any(|module| {
                name.strip_prefix(module)
                    .is_some_and(|rest| rest.starts_with('_'))
            });
            if !canonical.contains(name) && (long || suffixed || prefixed) {
                bad.push(format!("{path}: {name}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// A trait has a name of its own and at least two implementations: with one, it is a method of the
/// type. One for every type of a bound is many.
#[test]
fn no_duplicate_traits_or_single_impl_traits() {
    let files = sources("src");
    let mut places: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (path, text) in &files {
        for name in declared(shipped(text), "trait") {
            places.entry(name).or_default().push(path);
        }
    }
    let repeated: Vec<_> = places.iter().filter(|(_, paths)| paths.len() > 1).collect();
    assert!(
        repeated.is_empty(),
        "name each for what it is: {repeated:#?}"
    );

    let mut impls: BTreeMap<&str, usize> = BTreeMap::new();
    let texts: Vec<_> = (files.iter())
        .map(|(_, text)| {
            (shipped(text).lines())
                .map(|line| line.split_once("//").map_or(line, |(code, _)| code).trim())
                .map(|line| line.strip_prefix("unsafe ").unwrap_or(line))
                .flat_map(|line| [line, "\n"])
                .collect::<String>()
        })
        .collect();
    for item in texts.iter().flat_map(|text| text.split("\nimpl").skip(1)) {
        // The bounds of an impl's parameters come before its trait.
        let (mut depth, mut last) = (0, ' ');
        let end = item.find(|c| {
            depth += i32::from(c == '<') - i32::from(c == '>' && last != '-');
            last = c;
            depth == 0
        });
        let (parameters, header) = item.split_at(end.unwrap());
        let header = header.split(" {").next().unwrap().replace('\n', " ");
        let Some((name, implementer)) = header.split_once(" for ") else {
            continue;
        };
        let name = paths(name).next().unwrap().rsplit("::").next().unwrap();
        let Some((name, _)) = places.get_key_value(name) else {
            continue;
        };
        let implementer = implementer.split(" where").next().unwrap().trim();
        let blanket = (parameters.split(['<', ',']))
            .any(|parameter| parameter.split(':').next().unwrap().trim() == implementer);
        *impls.entry(name).or_default() += if blanket { 2 } else { 1 };
    }
    let single: Vec<_> = (places.iter())
        .filter(|(name, _)| !BOUNDARIES.contains(name) && **name != EXTENT)
        .filter(|(name, _)| impls.get(*name).is_none_or(|count| *count < 2))
        .collect();
    assert!(single.is_empty(), "write its method instead: {single:#?}");
}

/// A function is no module, and takes none: its caller hands over what to apply. Inline tests too.
#[test]
fn functional_implements_no_module() {
    let implementing: Vec<_> = sources(FUNCTIONS)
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
fn only_primitives_use_a_raw_unit() {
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
    let raw: Vec<_> = [FUNCTIONS, MODULES, "src/models"]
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
