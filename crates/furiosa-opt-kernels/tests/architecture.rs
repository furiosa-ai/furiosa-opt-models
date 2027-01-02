//! The layers of the crate: a tensor is data, only `primitives` runs a pass of the hardware,
//! `functional` composes passes into the functions of a model, `modules` own weights and hold no
//! register, `models` are trees of modules, and a schedule runs a whole model as one program.

use std::collections::{BTreeMap, BTreeSet};
use std::iter::repeat_n;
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
const ONE_MODEL: &[&str] = &[];

/// The parts of a model, beside its schedule, that still compose passes themselves.
const MODEL_PASSES: &[&str] = &[
    "src/models/diffusion/minimax_h3/audio_vae.rs",
    "src/models/diffusion/minimax_h3/text_encoder.rs",
    "src/models/diffusion/minimax_h3/transformer/mod.rs",
];

/// What a folder of models holds beside a model.
const SHARED: &[&str] = &["mod"];

/// The tree and the launch that several decoders are aliases of.
const BINDING: &str = "src/models/decoder/llama/mod.rs";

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
    // One entry a `model_type`, beside the geometry that decoders share.
    (
        "src/models/decoder",
        &[
            "bamba.rs",
            "deepseek_v2.rs",
            "deepseek_v4",
            "deepseek_v41",
            "gemma4",
            "llama",
            "mamba.rs",
            "mamba2.rs",
            "mistral.rs",
            "mistral3.rs",
            "mixtral.rs",
            "mod.rs",
            "muse_glimmer",
            "olmoe.rs",
            "qwen3.rs",
            "qwen3_moe.rs",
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
            "routing.rs",
            "shape",
        ],
    ),
];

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
    (
        "convolution/mod.rs",
        &["conv1d", "conv_transpose1d", "interpolate"],
    ),
    (
        "elementwise/mod.rs",
        &["add", "addcmul", "cast", "clamp", "lerp", "mul", "sqrt"],
    ),
    ("embedding/mod.rs", &["embedding", "scatter"]),
    ("linear/mod.rs", &["argmax", "linear"]),
    (
        "normalization/mod.rs",
        &["layer_norm", "rms_norm", "sinkhorn"],
    ),
    ("quantization/mod.rs", &["quantize"]),
    ("routing.rs", &["normalize", "topk"]),
    ("shape/mod.rs", &["cat", "reshape"]),
];

/// The canonical `nn.Module` structs of `modules`, by the file that owns each: PyTorch layers and
/// shared multi-model architectural blocks. `AxisName` markers are checked separately.
const CANONICAL_MODULES: &[(&str, &[&str])] = &[
    (
        "activation.rs",
        &["Gelu", "NewGelu", "Silu", "Softplus", "SwiGlu", "Tanh"],
    ),
    ("attention/dot_product/mod.rs", &["DotProduct"]),
    (
        "attention/mod.rs",
        &["Attention", "Compressor", "Indexer", "Projection"],
    ),
    ("convolution/kernel.rs", &["Convolution", "Upsample"]),
    ("diffusion/denoiser.rs", &["Time", "Transformer"]),
    ("diffusion/modulation.rs", &["AdaptiveNorm"]),
    ("elementwise.rs", &["Add", "Multiply"]),
    ("feedforward/experts.rs", &["Experts"]),
    ("feedforward/mod.rs", &["ExpertMlp", "Mlp"]),
    ("feedforward/moe.rs", &["TopK"]),
    ("identity.rs", &["Identity"]),
    ("language/backbone.rs", &["Backbone"]),
    ("language/embedding.rs", &["Embedding", "Engram"]),
    ("language/head/classifier.rs", &["Classifier"]),
    ("language/head/mod.rs", &["Readout"]),
    ("language/head/pooled.rs", &["Pooler"]),
    ("linear/dense.rs", &["Linear"]),
    ("lora.rs", &["Layer", "Term"]),
    ("multimodal/cross.rs", &["EncoderDecoder"]),
    ("normalization/layer_norm.rs", &["LayerNorm"]),
    ("normalization/rms_norm.rs", &["RmsNorm"]),
    ("recurrent.rs", &["CausalConvolution", "Mamba2", "Ssm"]),
    ("residual/mod.rs", &["HyperConnection", "Residual"]),
    ("rotary/mod.rs", &["Rotary"]),
    ("transformer/cross.rs", &["CrossLayer"]),
    ("transformer/layer.rs", &["PreNorm", "SandwichNorm"]),
    ("vision.rs", &["Embedding"]),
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

/// The views that nothing proves, or that `tensor::view` names.
const RAW_VIEW: &[&str] = &["alias", "pad", "relabel", "reshape", "tile"];

/// Where `functional` still holds more than the stateless functions of torch, by the start of a path:
/// how rows are scheduled, windowed, paged or split is a model's.
const NOT_TORCH: &[&str] = &[
    "attention/flash",
    "attention/full/paged",
    "attention/gqa",
    "attention/latent",
    "attention/single",
    "linear/fp8/rows",
    "linear/nvfp4/rows",
    "linear/owners",
    "linear/panels",
    "linear/projection",
    "linear/restore",
    "linear/rows",
    "linear/sharded",
    "linear/stream",
    "linear/tiling",
    "rotary",
];

/// The models of each kind, by the `model_type` of Hugging Face or the class of Diffusers.
const PUBLISHED: &[(&str, &[&str])] = &[
    (
        "decoder",
        &[
            "bamba",
            "deepseek_v2",
            "deepseek_v4",
            "deepseek_v41",
            "gemma4",
            "llama",
            "mamba",
            "mamba2",
            "mistral",
            "mistral3",
            "mixtral",
            "muse_glimmer",
            "olmoe",
            "qwen3",
            "qwen3_moe",
        ],
    ),
    (
        "diffusion",
        &[
            "autoencoder_kl",
            "dit_transformer_2d_model",
            "flux_transformer_2d_model",
            "minimax_h3",
        ],
    ),
    ("encoder", &["bert", "clip", "siglip", "xlm_roberta"]),
    ("encoder_decoder", &["mt5", "t5", "whisper"]),
    ("vision_language", &["gemma4", "llava", "mllama"]),
];

/// What Hugging Face and Diffusers call the parts of a model that have a config of their own.
const COMPONENTS: &[&str] = &[
    "audio_tower",
    "audio_vae",
    "decoder",
    "encoder",
    "image_encoder",
    "language_model",
    "multi_modal_projector",
    "scheduler",
    "text_encoder",
    "text_encoder_2",
    "text_model",
    "transformer",
    "unet",
    "vae",
    "video_vae",
    "vision_model",
    "vision_tower",
    "vocoder",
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
    "Build", "Child", "Memory", "Module", "Patch", "Transfer", "Visit",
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

/// The length of the comment or the literal that `rest` starts with, and what stands for it. `before`
/// tells the prefix of a raw string from the end of a name.
fn opaque(before: &str, rest: &str) -> Option<(usize, &'static str)> {
    let until = |from: usize, end: &str| {
        (rest[from..].find(end)).map_or(rest.len(), |at| from + at + end.len())
    };
    if rest.starts_with("//") {
        return Some((rest.find('\n').unwrap_or(rest.len()), ""));
    }
    if rest.starts_with("/*") {
        let (mut at, mut depth) = (2, 1);
        while depth > 0 && at < rest.len() {
            let (step, change) = match &rest.as_bytes()[at..] {
                [b'/', b'*', ..] => (2, 1),
                [b'*', b'/', ..] => (2, -1),
                _ => (1, 0),
            };
            (at, depth) = (at + step, depth + change);
        }
        return Some((at, " "));
    }
    if let Some(raw) = rest.strip_prefix('r') {
        let prefix = before.trim_end_matches(['b', 'c']);
        let named = prefix.ends_with(|c: char| c.is_alphanumeric() || c == '_');
        let hashes = raw.len() - raw.trim_start_matches('#').len();
        if !named && raw[hashes..].starts_with('"') {
            let end = format!("\"{}", "#".repeat(hashes));
            return Some((until(hashes + 2, &end), "\"\""));
        }
    }
    if let Some(held) = rest.strip_prefix('"') {
        let mut escaped = false;
        let end = held.find(|c| {
            let ends = c == '"' && !escaped;
            escaped = c == '\\' && !escaped;
            ends
        });
        return Some((end.map_or(rest.len(), |end| end + 2), "\"\""));
    }
    // A lifetime has no closing quote.
    let quoted = rest.strip_prefix('\'')?;
    let first = quoted.chars().next()?;
    match first {
        '\\' => Some((until(3, "'"), "''")),
        _ => (quoted[first.len_utf8()..].starts_with('\'')).then_some((first.len_utf8() + 2, "''")),
    }
}

/// `text` without its comments and without what its literals hold, so a bracket or a name is code.
fn uncommented(text: &str) -> String {
    let mut code = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let length = match opaque(&code, rest) {
            Some((length, stands)) => {
                code.push_str(stands);
                length
            }
            None => {
                code.push(c);
                c.len_utf8()
            }
        };
        rest = &rest[length..];
    }
    code
}

/// `text` without its comments and white space, so a call broken over lines is still found.
fn code(text: &str) -> String {
    uncommented(text).split_whitespace().collect()
}

/// Every character of `text`, uncommented, with how many brackets are open after it. An angle bracket
/// is one unless it compares, shifts or ends an arrow.
fn nesting(text: &str) -> impl Iterator<Item = (usize, char, i32)> {
    const OPERATORS: &[&str] = &["< ", "<= ", "<< ", "<<= "];
    let (mut brackets, mut angles, mut last) = (0, 0, ' ');
    text.char_indices().map(move |(at, c)| {
        let operates = || OPERATORS.iter().any(|o| text[at..].starts_with(o));
        match c {
            '(' | '[' | '{' => brackets += 1,
            ')' | ']' | '}' => brackets -= 1,
            '<' if !operates() => angles += 1,
            '>' if angles > 0 && !matches!(last, '-' | '=') => angles -= 1,
            _ => {}
        }
        last = c;
        (at, c, brackets + angles)
    })
}

/// The length of the item, field or statement that `text`, uncommented, starts with.
fn extent(text: &str) -> usize {
    const DECLARES: &[&str] = &[
        "async",
        "enum",
        "extern",
        "fn",
        "impl",
        "macro_rules",
        "mod",
        "struct",
        "trait",
        "unsafe",
    ];
    const ASSIGNS: &[&str] = &["let", "static", "type", "use"];
    let mut item = text.trim_start();
    while item.starts_with("#[") {
        item = item[1 + arguments(&item[1..]).1..].trim_start();
    }
    let attributes = text.len() - item.len();
    let mut keywords = words(item).skip_while(|word| matches!(*word, "pub" | "crate" | "super"));
    let first = keywords.next().unwrap_or("");
    let constant = first == "const" && !keywords.next().is_some_and(|w| DECLARES.contains(&w));
    // A comma ends a field or an argument, and separates the bounds of a declaration.
    let assigns = ASSIGNS.contains(&first) || constant;
    let declares = DECLARES.contains(&first) || assigns || first == "const";
    for (at, c, depth) in nesting(item) {
        let ends = match c {
            _ if depth < 0 => return attributes + at,
            ';' => depth == 0,
            ',' => depth == 0 && !declares,
            '}' => depth == 0 && !assigns,
            _ => false,
        };
        if ends {
            return attributes + at + 1;
        }
    }
    text.len()
}

/// The arguments between the bracket that `text` starts with and the one that closes it, split at
/// their own commas, and the length of it all.
fn arguments(text: &str) -> (Vec<&str>, usize) {
    let mut from = 1;
    let mut found = Vec::new();
    for (at, c, depth) in nesting(text) {
        if depth == 0 || depth == 1 && c == ',' {
            found.extend(Some(text[from..at].trim()).filter(|argument| !argument.is_empty()));
            from = at + 1;
        }
        if depth == 0 {
            return (found, at + 1);
        }
    }
    (found, text.len())
}

/// `text` uncommented and without what only its tests compile, wherever it stands.
fn shipped(text: &str) -> String {
    const TESTED: &str = "#[cfg(test)]";
    let mut text = uncommented(text);
    while let Some(at) = text.find(TESTED) {
        let item = at + TESTED.len();
        text.replace_range(at..item + extent(&text[item..]), "");
    }
    text
}

/// The free functions at the margin of a module's `text`: whether each is public, and its name.
fn free_functions(text: &str) -> Vec<(bool, &str)> {
    (text.lines())
        .filter(|line| !line.starts_with(' '))
        .filter_map(|line| {
            let (before, rest) = line.split_once("fn ")?;
            let public = before.strip_prefix("pub");
            let qualifiers = match public {
                Some(scope) if scope.starts_with('(') => scope.split_once(')')?.1,
                _ => public.unwrap_or(before),
            };
            let qualifies = |word| matches!(word, "const" | "unsafe" | "async" | "extern" | "\"\"");
            let free = qualifiers.split_whitespace().all(qualifies);
            free.then_some((public.is_some(), words(rest).next()?))
        })
        .collect()
}

/// The identifiers of `text`.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|word| !word.is_empty())
}

/// `line`, once for every identifier `name` of `text`.
fn mentions(text: &str, name: &str, line: String) -> impl Iterator<Item = String> {
    repeat_n(line, words(text).filter(|word| *word == name).count())
}

/// Holds `found` to `tests/pending/<guard>.txt`, what the contract forbids and the crate still has:
/// nothing is added, and what is gone leaves the ledger. A line found again ends with how often.
/// Without a ledger nothing is pending.
fn ratchet(guard: &str, found: Vec<String>) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for line in found {
        *counts.entry(line).or_default() += 1;
    }
    let found: BTreeSet<_> = (counts.into_iter())
        .map(|(line, count)| match count {
            1 => line,
            _ => format!("{line} x{count}"),
        })
        .collect();
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let ledger = fs::read_to_string(root.join(format!("tests/pending/{guard}.txt")));
    let ledger = ledger.unwrap_or_default();
    let lines: Vec<_> = ledger.lines().collect();
    let ordered = lines.is_sorted_by(|line, next| line < next);
    assert!(ordered, "{guard}: sort the ledger, a line once");
    let pending: BTreeSet<_> = lines.into_iter().map(str::to_owned).collect();
    let new: Vec<_> = found.difference(&pending).collect();
    let stale: Vec<_> = pending.difference(&found).collect();
    assert!(
        new.is_empty() && stale.is_empty(),
        "{guard}: new violations to remove {new:#?}, stale lines to delete {stale:#?}"
    );
}

/// The names that `text` declares with `keyword`.
fn declared<'a>(text: &'a str, keyword: &str) -> Vec<&'a str> {
    (text.lines())
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            words.find(|word| *word == keyword)?;
            paths(words.next()?).next()
        })
        .collect()
}

/// The traits that `text` implements, without their paths: each with the type that has it, and
/// whether that is every type of a bound.
fn implementations(text: &str) -> Vec<(String, String, bool)> {
    let lines: String = (text.lines().map(str::trim))
        .map(|line| line.strip_prefix("unsafe ").unwrap_or(line))
        .flat_map(|line| ["\n", line])
        .collect();
    (lines.split("\nimpl").skip(1))
        .filter_map(|item| {
            // The bounds of an impl's parameters come before its trait.
            let (parameters, length) = match item.starts_with('<') {
                true => arguments(item),
                false => (Vec::new(), 0),
            };
            let header = item[length..].split(" {").next()?.replace('\n', " ");
            let (name, implementer) = header.split_once(" for ")?;
            let name = paths(name).find(|path| *path != "const")?;
            let implementer = implementer.split(" where").next()?.trim();
            let blanket = (parameters.iter())
                .any(|parameter| parameter.split(':').next().unwrap().trim() == implementer);
            let name = name.rsplit("::").next()?;
            Some((name.to_owned(), implementer.to_owned(), blanket))
        })
        .collect()
}

/// Whether `path` is a model's schedule, or a part of one.
fn schedules(path: &str) -> bool {
    path.starts_with("src/models/")
        && (path.ends_with("/schedule.rs") || path.contains("/schedule/"))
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
            .flat_map(|line| [line.trim_end(), "\n"])
            .collect();
        visit(&name, &text, &mut modules);
    }
    modules
}

/// The file of every module that has one.
fn files() -> BTreeMap<String, String> {
    (sources("src").into_iter())
        .map(|(path, _)| (module(&path), path))
        .collect()
}

/// The file that `module` is written in: its own, or that of the module around it.
fn file<'a>(files: &'a BTreeMap<String, String>, mut module: &str) -> &'a str {
    while !files.contains_key(module) {
        module = module.rsplit_once("::").unwrap().0;
    }
    &files[module]
}

/// The file and the own text of every module in `folder`, inline ones too.
fn parts(folder: &str) -> Vec<(String, String)> {
    let files = files();
    (modules().into_iter())
        .map(|(name, text)| (file(&files, &name).to_owned(), text))
        .filter(|(path, _)| path.starts_with(folder))
        .collect()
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
        let declared = (line.trim_start().split_once("use "))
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
    let files = files();
    (modules.iter())
        .filter(|(name, _)| {
            let path = file(&files, name);
            path.starts_with(MODULES)
                || path.starts_with("src/models/")
                    && !schedules(path)
                    && !MODEL_PASSES.contains(&path)
        })
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect()
}

/// Every path that `text` names, imported or in place.
fn named(text: &str) -> BTreeSet<String> {
    let places = paths(text).filter(|path| path.contains("::"));
    (imports(text).into_iter().map(|(_, path)| path))
        .chain(places.map(str::to_owned))
        .collect()
}

/// The layer that `path` leads to from `module`, through whatever renames or exports it again.
fn layer(modules: &BTreeMap<String, String>, module: &str, path: &str) -> Option<usize> {
    let (first, rest) = path.split_once("::").unwrap_or((path, ""));
    let head = match first {
        "crate" | "furiosa_opt_kernels" => "crate".to_owned(),
        "self" => module.to_owned(),
        "super" => module.rsplit_once("::")?.0.to_owned(),
        _ => {
            let (_, imported) = (imports(modules.get(module)?).into_iter())
                .find(|(name, path)| name == first && path.split("::").next() != Some(first))?;
            let path = format!("{imported}::{rest}");
            return layer(modules, module, path.trim_end_matches(':'));
        }
    };
    if rest == "super" || rest.starts_with("super::") {
        return layer(modules, &head, rest);
    }
    let path = format!("{head}::{rest}");
    let name = path.split("::").nth(1)?;
    (LAYERS.iter().position(|layer| *layer == name)).or_else(|| {
        let (module, _) = resolve(modules, "crate", path.strip_prefix("crate::")?)?;
        (LAYERS.iter()).position(|layer| Some(*layer) == module.split("::").nth(1))
    })
}

/// The free functions of `functional`, inline modules' too: the public ones that `CANONICAL` lists,
/// and all others.
fn functional_free_functions() -> (Vec<String>, Vec<String>) {
    let (mut listed, mut other) = (Vec::new(), Vec::new());
    for (path, text) in parts(FUNCTIONS) {
        for (public, name) in free_functions(&text) {
            let canonical = (CANONICAL.iter()).any(|(file, names)| {
                public && path.strip_prefix(FUNCTIONS) == Some(*file) && names.contains(&name)
            });
            let side = if canonical { &mut listed } else { &mut other };
            side.push(format!("{path}: fn {name}"));
        }
    }
    listed.sort();
    (listed, other)
}

/// What `text`, a part of `module`, names of `functional`: the declaring module and the name.
fn functions(
    modules: &BTreeMap<String, String>,
    module: &str,
    text: &str,
) -> BTreeSet<(String, String)> {
    (named(text).into_iter())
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
    let modules = modules();
    let mut inverted = Vec::new();
    for (name, text) in &modules {
        let own = name.split("::").nth(1);
        let Some(level) = LAYERS.iter().position(|layer| Some(*layer) == own) else {
            continue;
        };
        let above = |path: &String| layer(&modules, name, path).is_some_and(|at| at > level);
        inverted.extend((named(text).into_iter().filter(above)).map(|at| format!("{name}: {at}")));
    }
    assert!(inverted.is_empty(), "{inverted:#?}");

    let passes: Vec<_> = sources("src/models")
        .into_iter()
        .filter(|(path, text)| !schedules(path) && computes(&code(&shipped(text))))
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

/// A file of `modules` serves several models, whether they name it or a module that does. What one
/// model takes is a part of that model.
#[test]
fn a_module_serves_several_models() {
    let modules = modules();
    let files = files();
    let mut callers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, text) in &modules {
        let caller = file(&files, name);
        for (declaring, _) in (named(text).iter()).filter_map(|path| resolve(&modules, name, path))
        {
            let declaring = file(&files, &declaring);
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
                        models.insert(model(caller).filter(|_| *caller != BINDING));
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
                    || (name.contains("_v2")
                        && !PUBLISHED.iter().any(|(_, names)| names.contains(&name)))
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
                .flat_map(words)
                .filter(|name| models.contains(name) && model(path) != Some(name))
                .map(|name| format!("{path} names {name}"))
                .collect::<Vec<_>>()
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
                true => uncommented(text),
                false => shipped(text),
            };
            imports(&text).iter().any(|(_, path)| {
                ["crate::models", "crate::registry"]
                    .iter()
                    .any(|up| path.starts_with(up))
            }) || names(&code(&text), &["crate::models::", "crate::registry::"])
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
        .filter(|(_, text)| computes(&code(&shipped(text))))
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
    // A buffer's `alias` takes its bytes, a stream's `pad` nothing and a weight's `tile` fewer types.
    let raw = |view: &str, call: &str| {
        let views = call.starts_with("::<");
        match view {
            "alias" => views || call.starts_with("()"),
            "pad" => views,
            "tile" => views && arguments(&call[2..]).0.len() == 3,
            _ => views || call.starts_with('('),
        }
    };
    let (mut named, mut views) = (Vec::new(), Vec::new());
    for (path, text) in [FUNCTIONS, MODULES, "src/models"]
        .into_iter()
        .flat_map(sources)
    {
        let shipped = shipped(&text);
        let code = code(&shipped);
        // A type's arguments are no part of its name.
        let allocates = (code.replace("Tensor::<", "Tensor<").split("Tensor").skip(1))
            .filter(|rest| rest.starts_with('<'))
            .any(|rest| rest[arguments(rest).1..].starts_with("::new("));
        named.extend(
            (VISA.iter().filter(|word| code.contains(**word)))
                .copied()
                .chain(allocates.then_some("Tensor::<..>::new"))
                .map(|word| format!("{path} names {word}")),
        );
        views.extend(mentions(&shipped, "unsafe", format!("{path}: unsafe")));
        for view in RAW_VIEW {
            let method = format!(".{view}");
            let calls = (code.match_indices(&method))
                .filter(|(at, _)| raw(view, &code[at + method.len()..]));
            views.extend(calls.map(|_| format!("{path}: {method}")));
        }
    }
    assert!(
        named.is_empty(),
        "take it from `tensor` or `primitives`: {named:#?}"
    );
    ratchet("raw_views", views);
}

/// `functional` has the functions of torch: each once, public, in the module of its kind.
#[test]
fn functional_exposes_only_canonical_ops() {
    let (canonical, _) = functional_free_functions();
    let expected: Vec<_> = (CANONICAL.iter())
        .flat_map(|(file, names)| {
            names
                .iter()
                .map(move |name| format!("{FUNCTIONS}{file}: fn {name}"))
        })
        .collect();
    assert_eq!(canonical, expected, "make it a method, or private");

    let renamed: Vec<_> = (sources(FUNCTIONS).iter())
        .flat_map(|(path, text)| {
            (shipped(text).split(';').map(str::trim_start))
                .filter(|item| item.starts_with("pub use ") && item.contains(" as "))
                .map(|item| format!("{path}: {item}"))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(renamed.is_empty(), "name it once: {renamed:#?}");
}

/// `functional` is the stateless functions of torch and nothing beside them. What they are made of
/// is a method of the type it serves.
#[test]
fn functional_has_only_pytorch_ops() {
    let (_, mut found) = functional_free_functions();
    let other = |path: &String| {
        let path = path.strip_prefix(FUNCTIONS).unwrap();
        NOT_TORCH.iter().any(|start| path.starts_with(start))
    };
    found.extend(
        (sources(FUNCTIONS).into_iter())
            .map(|(path, _)| path)
            .filter(other),
    );
    ratchet("functional_non_pytorch", found);
}

/// A function of torch takes tensors: the one trait beside it dispatches it, the one type names an
/// axis, and no choice of how it runs is a type of its own.
#[test]
fn functional_has_no_strategy_traits_enums_or_ad_hoc_structs() {
    let plain = |name: &str| name.replace('_', "").to_lowercase();
    let dispatched: BTreeSet<_> = (CANONICAL.iter())
        .flat_map(|(_, names)| names.iter().map(|name| plain(name)))
        .collect();
    let mut found = Vec::new();
    for (path, text) in parts(FUNCTIONS) {
        let axes: BTreeSet<_> = (implementations(&text).into_iter())
            .filter(|(name, _, _)| name == "AxisName")
            .filter_map(|(_, axis, _)| words(&axis).next().map(str::to_owned))
            .collect();
        for keyword in ["enum", "struct", "trait", "union"] {
            let extra = |name: &&str| match keyword {
                "struct" => !axes.contains(*name),
                "trait" => !dispatched.contains(&plain(name)),
                _ => true,
            };
            let declared = declared(&text, keyword).into_iter().filter(extra);
            found.extend(declared.map(|name| format!("{path}: {keyword} {name}")));
        }
    }
    ratchet("functional_ad_hoc", found);
}

/// A kernel starts from tensors: what packs a request or a weight on the host is the engine's.
#[test]
fn kernels_has_no_host_packing() {
    let mut found = Vec::new();
    for (path, text) in sources("src") {
        let text = shipped(&text);
        let grouped = (imports(&text).into_iter().map(|(_, path)| path))
            .filter(|path| !text.contains(path.as_str()));
        let results = (paths(&text).map(str::to_owned).chain(grouped))
            .filter(|path| path.ends_with("io::Result"));
        found.extend(results.map(|_| format!("{path}: io::Result")));
        found.extend(mentions(&text, "Vec", format!("{path}: Vec")));
        let literals = code(&text).matches("vec![").count();
        found.extend(repeat_n(format!("{path}: vec!"), literals));
        let packs = (declared(&text, "fn").into_iter())
            .filter(|name| *name == "pack" || name.starts_with("pack_"));
        found.extend(packs.map(|name| format!("{path}: fn {name}")));
    }
    ratchet("kernels_host_packing", found);
}

/// A private function has two callers. One caller's is its body, a closure in it, or a method.
#[test]
fn no_single_use_private_free_functions() {
    let shipped: BTreeMap<_, _> = (sources("src").into_iter())
        .map(|(path, text)| (path, shipped(&text)))
        .collect();
    let mut single = Vec::new();
    for (path, text) in LAYERS
        .iter()
        .flat_map(|layer| parts(&format!("src/{layer}/")))
    {
        let code = &shipped[&path];
        for (public, name) in free_functions(&text) {
            let calls = code.match_indices(name).filter(|(at, _)| {
                let (head, tail) = (&code[..*at], &code[at + name.len()..]);
                let whole = !head.ends_with(|c: char| c.is_alphanumeric() || "_.".contains(c));
                whole
                    && !head.ends_with("fn ")
                    && (tail.starts_with('(') || tail.starts_with("::<"))
            });
            if !public && calls.count() < 2 {
                single.push(format!("{path}: {name}"));
            }
        }
    }
    ratchet("single_use_functions", single);
}

/// A module owns weights and composes functions in its `forward`: it defines no interface, picks no
/// strategy, calls back no schedule and drives no pipeline.
#[test]
fn modules_has_no_traits_strategy_enums_or_callbacks() {
    const CALLBACKS: &[&str] = &[
        "AsyncFn",
        "AsyncFnMut",
        "AsyncFnOnce",
        "Fn",
        "FnMut",
        "FnOnce",
        "boundary",
    ];
    const DRIVERS: &[&str] = &["Guider", "Pipeline", "Sampler"];
    let mut found = Vec::new();
    for (path, text) in parts(MODULES) {
        let functions = free_functions(&text).into_iter();
        found.extend(functions.map(|(_, name)| format!("{path}: fn {name}")));
    }
    for (path, text) in sources(MODULES) {
        let text = shipped(&text);
        let traits = declared(&text, "trait").into_iter();
        found.extend(traits.map(|name| format!("{path}: trait {name}")));
        let drivers = (declared(&text, "struct").into_iter())
            .filter(|name| DRIVERS.iter().any(|driver| name.ends_with(driver)));
        found.extend(drivers.map(|name| format!("{path}: struct {name}")));
        found.extend(
            (CALLBACKS.iter()).flat_map(|name| mentions(&text, name, format!("{path}: {name}"))),
        );
        // A number sizes a module, and a `Quantization` is the format of its weight.
        let code = code(&text);
        let parameters = (code.split("<const").skip(1)).chain(code.split(",const").skip(1));
        found.extend(parameters.filter_map(|parameter| {
            let (name, rest) = parameter.split_once(':')?;
            let kind = paths(rest).next()?.rsplit("::").next()?;
            let chooses = kind.starts_with(|c: char| c.is_uppercase()) && kind != "Quantization";
            chooses.then(|| format!("{path}: const {name}: {kind}"))
        }));
    }
    ratchet("modules_ad_hoc", found);
}

/// `modules` declares only the canonical `nn.Module` structs and `AxisName` markers, with no
/// ad-hoc wrappers, enums, unions or renamed re-exports.
#[test]
fn modules_exposes_only_canonical_modules() {
    let mut found = Vec::new();
    let mut non_struct = Vec::new();
    for (path, text) in parts(MODULES) {
        let axes: BTreeSet<_> = (implementations(&text).into_iter())
            .filter(|(name, _, _)| name == "AxisName")
            .filter_map(|(_, axis, _)| words(&axis).next().map(str::to_owned))
            .collect();
        for keyword in ["enum", "trait", "union"] {
            let declared = declared(&text, keyword).into_iter();
            non_struct.extend(declared.map(|name| format!("{path}: {keyword} {name}")));
        }
        let structs = (declared(&text, "struct").into_iter()).filter(|name| !axes.contains(*name));
        found.extend(structs.map(|name| format!("{path}: struct {name}")));
    }
    found.sort();
    let mut expected: Vec<_> = (CANONICAL_MODULES.iter())
        .flat_map(|(file, names)| {
            names
                .iter()
                .map(move |name| format!("{MODULES}{file}: struct {name}"))
        })
        .collect();
    expected.sort();
    assert!(
        non_struct.is_empty(),
        "leave enums, traits and unions out of `modules`: {non_struct:#?}"
    );
    assert_eq!(
        found, expected,
        "keep only canonical `nn.Module` structs in `modules`"
    );

    let renamed: Vec<_> = (sources(MODULES).iter())
        .flat_map(|(path, text)| {
            (shipped(text).split(';').map(str::trim_start))
                .filter(|item| item.starts_with("pub use ") && item.contains(" as "))
                .map(|item| format!("{path}: {item}"))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(renamed.is_empty(), "name it once: {renamed:#?}");
}

/// A model is `<name>.rs`, or `<name>/mod.rs` and its `schedule.rs`. One of several components holds
/// each beside its `mod.rs`, in either form. A kind of model holds nothing that is no model.
#[test]
fn models_follows_hf_layout_and_file_rule() {
    let mut models: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
    let mut found = Vec::new();
    for (path, _) in sources("src/models") {
        let parts: Vec<_> = path.split('/').skip(2).collect();
        let published = |kind: &str, name: &str| {
            (PUBLISHED.iter()).any(|(k, names)| *k == kind && names.contains(&name))
        };
        match parts[..] {
            ["mod.rs"] | [_, "mod.rs"] => {}
            [kind, file] if published(kind, file.trim_end_matches(".rs")) => {}
            [kind, name, ..] if published(kind, name) => {
                let model = (kind.to_owned(), name.to_owned());
                models
                    .entry(model)
                    .or_default()
                    .insert(parts[2..].join("/"));
            }
            _ => found.push(path),
        }
    }
    for ((kind, name), files) in models {
        let component = |file: &str| match file.split_once('/') {
            Some((name, "mod.rs" | "schedule.rs")) => {
                let forms = ["mod.rs", "schedule.rs"].map(|form| format!("{name}/{form}"));
                COMPONENTS.contains(&name) && forms.iter().all(|form| files.contains(form))
            }
            Some(_) => false,
            None => COMPONENTS.contains(&file.trim_end_matches(".rs")),
        };
        let composed = files.iter().any(|file| component(file));
        let misplaced = |file: &&String| match file.as_str() {
            _ if !files.contains("mod.rs") => true,
            // Alone it is `<name>.rs`.
            "mod.rs" => files.len() == 1,
            "schedule.rs" => composed,
            file => !component(file),
        };
        let files = files.iter().filter(misplaced);
        found.extend(files.map(|file| format!("src/models/{kind}/{name}/{file}")));
    }
    ratchet("models_layout", found);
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
        for name in declared(&shipped(&text), "fn") {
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
    let files: Vec<_> = (sources("src").into_iter())
        .map(|(path, text)| (path, shipped(&text)))
        .collect();
    let mut places: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (path, text) in &files {
        for name in declared(text, "trait") {
            places.entry(name).or_default().push(path);
        }
    }
    let repeated: Vec<_> = places.iter().filter(|(_, paths)| paths.len() > 1).collect();
    assert!(
        repeated.is_empty(),
        "name each for what it is: {repeated:#?}"
    );

    let mut impls: BTreeMap<String, usize> = BTreeMap::new();
    for (name, _, blanket) in files.iter().flat_map(|(_, text)| implementations(text)) {
        *impls.entry(name).or_default() += if blanket { 2 } else { 1 };
    }
    let single: Vec<_> = (places.iter())
        .filter(|(name, _)| !BOUNDARIES.contains(name))
        .filter(|(name, _)| impls.get(**name).is_none_or(|count| *count < 2))
        .collect();
    assert!(single.is_empty(), "write its method instead: {single:#?}");
}

/// A function is no module, in inline tests too, and shipped code takes none under any name: its
/// caller hands over what to apply.
#[test]
fn functional_implements_no_module() {
    let (mut implementing, mut taking) = (Vec::new(), Vec::new());
    for (path, text) in sources(FUNCTIONS) {
        let implements = implementations(&uncommented(&text)).into_iter();
        implementing.extend(
            implements
                .filter(|(name, _, _)| name == "Module")
                .map(|(_, implementer, _)| format!("{path}: {implementer}")),
        );
        taking.extend(mentions(
            &shipped(&text),
            "Module",
            format!("{path}: Module"),
        ));
    }
    assert!(
        implementing.is_empty(),
        "move to `modules`: {implementing:#?}"
    );
    ratchet("functional_takes_module", taking);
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
            let code = code(&shipped(text));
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
        let copies = code(&shipped(&text))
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
        .filter(|(_, text)| shipped(text).contains("functional"))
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
    let words = [["dsv", "4"].concat(), ["43", "l"].concat()];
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

/// Every guard sees shipped code whole: behind a test, inside an inline module, however it is
/// imported, and whatever a comment or a literal holds.
#[test]
fn the_scanners_see_all_that_ships() {
    let text = r##"
#[cfg(test)]
use crate::{Module, tensor};
struct Held<'a> {
    #[cfg(test)]
    seen: Pair<usize, Hidden>,
    kept: &'a str,
}
#[cfg(test)]
mod tests {
    const BRACES: (&str, char, &str) = ("}", '}', r#"}"}"#); // }
    fn tested() {}
}
/* fn commented() {} /* nested */ */
#[cfg(test)]
#[derive(Debug)]
const fn double<A, const N: usize = { 2 }>() -> usize where A: Fn() -> bool, B: Hidden { 1 << N }
pub mod geometry {
    pub(in crate::functional) const fn scale() -> usize { 1 }
}
async fn land() {}
"##;
    let shipped = shipped(text);
    assert!(!names(
        &shipped,
        &["tests", "seen", "Hidden", "double", "commented", "Module"]
    ));
    assert!(names(&shipped, &["kept: &'a str"]));
    assert_eq!(free_functions(&shipped), [(false, "land")]);

    let module = |name: &str, text: &str| (name.to_owned(), text.to_owned());
    let modules = BTreeMap::from([
        module("crate", "pub use modules::Mlp;\n"),
        module("crate::modules", "pub struct Mlp;\n"),
        module("crate::functional", ""),
        module("crate::functional::linear", "use crate as root;\n"),
    ]);
    let modules_layer = LAYERS.iter().position(|layer| *layer == "modules");
    for path in [
        "crate::modules::Mlp",
        "super::super::modules",
        "crate::Mlp",
        "root::modules::Mlp",
        "furiosa_opt_kernels::modules::*",
    ] {
        let found = layer(&modules, "crate::functional::linear", path);
        assert_eq!(found, modules_layer, "{path}");
    }
    assert_eq!(
        imports("    use crate::{functional::add, modules::{self, Mlp as M}};\n")
            .into_iter()
            .map(|(_, path)| path)
            .collect::<Vec<_>>(),
        [
            "crate::functional::add",
            "crate::modules",
            "crate::modules::Mlp"
        ],
    );
}
