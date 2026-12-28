//! The layers of the crate: `models` and `modules` call ops, an op is composed in `functional`, and
//! only `primitives` runs a pass of the hardware.
//!
//! `OPERATORS` and `PASSES` list the files that predate the rule. A file that no longer breaks it
//! must leave its list, so the lists only shrink.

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

const PRIMITIVES: &str = "src/ops/primitives/";
const MODULES: &str = "src/modules/";
/// Where a file may still wait for its migration.
const LEGACY: &str = "src/ops/functional/";

/// What the crate and its operations hold, and nothing beside them.
const TREE: &[(&str, &[&str])] = &[
    (
        "src",
        &["lib.rs", "models", "module.rs", "modules", "ops", "tensor"],
    ),
    ("src/ops", &["functional", "mod.rs", "primitives"]),
    // The functions of `torch.nn.functional`.
    (
        "src/ops/functional",
        &[
            "activation",
            "attention",
            "convolution",
            "embedding",
            "linear",
            "mod.rs",
            "normalization",
            "rotary",
            "routing.rs",
        ],
    ),
];

/// Models whose published name holds a version.
const PUBLISHED: &[&str] = &["deepseek_v2"];

/// Every layer, below the ones that may name it.
const LAYERS: &[&str] = &["tensor", "ops", "modules", "models"];

/// Files that still compile a decoder's layers for one size by including them by path.
const INCLUDES: &[&str] = &[
    "src/models/decoder/dense/layers.rs",
    "src/models/decoder/dense/mod.rs",
    "src/models/decoder/llama/dense.rs",
    "src/models/decoder/llama/fp8.rs",
    "src/models/decoder/llama/nvfp4.rs",
    "src/models/decoder/qwen3/dense.rs",
    "src/models/decoder/qwen3/fp8.rs",
];

/// Files that still name an operator, and run their own passes.
const OPERATORS: &[&str] = &[
    "src/ops/functional/activation/swiglu/spans/fp8/channel_down.rs",
    "src/ops/functional/attention/flash.rs",
    "src/ops/functional/attention/flash/single_pass.rs",
    "src/ops/functional/attention/flash/single_pass/half.rs",
    "src/ops/functional/attention/full/head.rs",
    "src/ops/functional/attention/full/mod.rs",
    "src/ops/functional/attention/full/paged/append/fresh.rs",
    "src/ops/functional/attention/full/paged/append/history.rs",
    "src/ops/functional/attention/full/paged/append/panel.rs",
    "src/ops/functional/attention/full/paged/append/state.rs",
    "src/ops/functional/attention/full/paged/append/wide_causal.rs",
    "src/ops/functional/attention/full/paged/causal/resident/state.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/score.rs",
    "src/ops/functional/attention/full/paged/gqa/items/attend.rs",
    "src/ops/functional/attention/full/paged/gqa/items/slots/attend.rs",
    "src/ops/functional/attention/gqa/shard.rs",
    "src/ops/functional/attention/output.rs",
    "src/ops/functional/attention/softmax/merge.rs",
    "src/ops/functional/convolution/mod.rs",
    "src/ops/functional/linear/affine/mod.rs",
    "src/ops/functional/linear/affine/output/fp8/scale.rs",
    "src/ops/functional/linear/affine/query/fp8/value.rs",
    "src/ops/functional/linear/fp8/block.rs",
    "src/ops/functional/linear/kernel.rs",
    "src/ops/functional/linear/nvfp4/rows.rs",
    "src/ops/functional/linear/nvfp4/summed.rs",
    "src/ops/functional/linear/quantize.rs",
    "src/ops/functional/linear/restore.rs",
    "src/ops/functional/linear/rows.rs",
    "src/ops/functional/linear/scale/pass.rs",
    "src/ops/functional/linear/split.rs",
    "src/ops/functional/linear/stream.rs",
    "src/ops/functional/linear/vector.rs",
    "src/ops/functional/rotary/mod.rs",
];

/// Files that still run their own passes, and name no operator.
const PASSES: &[&str] = &[
    "src/ops/functional/activation/swiglu/spans/fp8/contract.rs",
    "src/ops/functional/activation/swiglu/spans/fp8/down.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/mask.rs",
    "src/ops/functional/attention/producer/key_value.rs",
    "src/ops/functional/attention/producer/leaves.rs",
    "src/ops/functional/attention/producer/mod.rs",
    "src/ops/functional/convolution/output.rs",
    "src/ops/functional/convolution/transpose.rs",
    "src/ops/functional/linear/affine/query/fp8/mod.rs",
    "src/ops/functional/linear/axis.rs",
    "src/ops/functional/linear/decode.rs",
    "src/ops/functional/linear/scale.rs",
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
    text.split("#[cfg(test)]\nmod tests")
        .next()
        .and_then(|text| text.split("#[cfg(test)]\npub(crate) mod tests").next())
        .unwrap()
}

fn names(code: &str, words: &[&str]) -> bool {
    words.iter().any(|word| code.contains(word))
}

/// The files outside the primitives that break the rule, but for `known`, and those of `known` that
/// no longer do.
fn differences(known: &[&str], breaks: impl Fn(&str) -> bool) -> (Vec<String>, Vec<String>) {
    let found: Vec<String> = sources("src")
        .into_iter()
        .filter(|(path, text)| !path.starts_with(PRIMITIVES) && breaks(&code(text)))
        .map(|(path, _)| path)
        .collect();
    let new = found.iter().filter(|path| !known.contains(&path.as_str()));
    let done = known
        .iter()
        .filter(|path| !found.iter().any(|f| f == *path));
    (
        new.cloned().collect(),
        done.map(|path| (*path).to_owned()).collect(),
    )
}

#[test]
fn the_crate_holds_tensors_ops_modules_and_models() {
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

#[test]
fn models_include_no_file_by_path() {
    let found: Vec<_> = sources("src/models")
        .into_iter()
        .filter(|(_, text)| code(text).contains("#[path"))
        .map(|(path, _)| path)
        .collect();
    assert_eq!(found, *INCLUDES);
}

/// A model file is named for its part of the model, neither for a version nor for how it is run.
#[test]
fn model_files_are_named_for_their_part() {
    let named: Vec<_> = sources("src/models")
        .into_iter()
        .map(|(path, _)| path)
        .filter(|path| {
            path.split('/').any(|part| {
                let name = part.trim_end_matches(".rs");
                name.contains("schedule") || (name.contains("_v2") && !PUBLISHED.contains(&name))
            })
        })
        .collect();
    assert!(named.is_empty(), "{named:#?}");
}

#[test]
fn only_primitives_name_an_operator() {
    let (new, done) = differences(OPERATORS, |code| names(code, OPERATOR));
    assert!(new.is_empty(), "call a stream's method instead: {new:#?}");
    assert!(
        done.is_empty(),
        "migrated, so remove from OPERATORS: {done:#?}"
    );
}

#[test]
fn only_primitives_run_a_pass() {
    let (new, done) = differences(PASSES, |code| names(code, PASS) && !names(code, OPERATOR));
    assert!(new.is_empty(), "compose the primitives instead: {new:#?}");
    assert!(
        done.is_empty(),
        "migrated, so remove from PASSES: {done:#?}"
    );
}

#[test]
fn only_old_ops_wait_for_their_migration() {
    let misplaced: Vec<_> = (OPERATORS.iter().chain(PASSES))
        .filter(|path| !path.starts_with(LEGACY))
        .collect();
    assert!(misplaced.is_empty(), "{misplaced:#?}");
}

#[test]
fn modules_reach_primitives_only_through_functions() {
    let direct: Vec<_> = sources(MODULES)
        .into_iter()
        .filter(|(_, text)| code(text).contains("primitives"))
        .map(|(path, _)| path)
        .collect();
    assert!(
        direct.is_empty(),
        "import `ops::functional` instead: {direct:#?}"
    );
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

#[test]
fn no_file_names_a_customer_model() {
    let words = [
        ["deepseek", "v4"].join("_"),
        ["dsv", "4"].concat(),
        ["43", "l"].concat(),
    ];
    let named: Vec<_> = ["src", "examples", "tests"]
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
