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
const LEGACY: &[&str] = &["src/ops/functional/", "src/models/decoder/"];

/// Files that still name an operator, and run their own passes.
const OPERATORS: &[&str] = &[
    "src/ops/functional/attention/flash/single_pass/half.rs",
    "src/ops/functional/attention/flash/single_pass.rs",
    "src/ops/functional/attention/flash.rs",
    "src/ops/functional/attention/full/head.rs",
    "src/ops/functional/attention/full/mod.rs",
    "src/ops/functional/attention/full/paged/append/fresh.rs",
    "src/ops/functional/attention/full/paged/append/history.rs",
    "src/ops/functional/attention/full/paged/append/panel.rs",
    "src/ops/functional/attention/full/paged/append/state.rs",
    "src/ops/functional/attention/full/paged/append/wide_causal.rs",
    "src/ops/functional/attention/full/paged/causal/resident/normalize.rs",
    "src/ops/functional/attention/full/paged/causal/resident/sample.rs",
    "src/ops/functional/attention/full/paged/causal/resident/score.rs",
    "src/ops/functional/attention/full/paged/causal/resident/state.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/normalize.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/score.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/state.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/weigh.rs",
    "src/ops/functional/attention/full/paged/gqa/items/attend.rs",
    "src/ops/functional/attention/full/paged/gqa/items/slots/attend.rs",
    "src/ops/functional/attention/full/paged/gqa/items/wide/attend.rs",
    "src/ops/functional/attention/gqa/shard.rs",
    "src/ops/functional/attention/output.rs",
    "src/ops/functional/attention/softmax/merge.rs",
    "src/ops/functional/collective/mod.rs",
    "src/ops/functional/convolution/activation.rs",
    "src/ops/functional/convolution/mod.rs",
    "src/ops/functional/convolution/residual.rs",
    "src/ops/functional/index/table/mod.rs",
    "src/ops/functional/linear/affine/mod.rs",
    "src/ops/functional/linear/affine/output/fp8/scale.rs",
    "src/ops/functional/linear/affine/query/fp8/value.rs",
    "src/ops/functional/linear/experts.rs",
    "src/ops/functional/linear/fp8/block.rs",
    "src/ops/functional/linear/fp8/mod.rs",
    "src/ops/functional/linear/kernel.rs",
    "src/ops/functional/linear/nvfp4/mod.rs",
    "src/ops/functional/linear/nvfp4/rows.rs",
    "src/ops/functional/linear/nvfp4/summed.rs",
    "src/ops/functional/linear/quantize.rs",
    "src/ops/functional/linear/restore.rs",
    "src/ops/functional/linear/rows.rs",
    "src/ops/functional/linear/scale/pass.rs",
    "src/ops/functional/linear/scale.rs",
    "src/ops/functional/linear/split.rs",
    "src/ops/functional/linear/stream.rs",
    "src/ops/functional/normalization/adaptive/blocks.rs",
    "src/ops/functional/normalization/adaptive/mod.rs",
    "src/ops/functional/normalization/adaptive/rows.rs",
    "src/ops/functional/normalization/gain.rs",
    "src/ops/functional/normalization/layer_norm.rs",
    "src/ops/functional/normalization/moments.rs",
    "src/ops/functional/normalization/rms_norm/pass.rs",
    "src/ops/functional/normalization/rms_norm/spread.rs",
    "src/ops/functional/normalization/standardize.rs",
    "src/ops/functional/pointwise/accumulate.rs",
    "src/ops/functional/pointwise/activation.rs",
    "src/ops/functional/pointwise/add.rs",
    "src/ops/functional/pointwise/arithmetic.rs",
    "src/ops/functional/pointwise/guidance.rs",
    "src/ops/functional/pointwise/mod.rs",
    "src/ops/functional/pointwise/multiply.rs",
    "src/ops/functional/pointwise/rescale.rs",
    "src/ops/functional/pointwise/softplus.rs",
    "src/ops/functional/pointwise/subtract.rs",
    "src/ops/functional/reduction/argmax.rs",
    "src/ops/functional/rotary/normalized_heads.rs",
    "src/ops/functional/rotary/turn.rs",
    "src/ops/functional/rotary.rs",
    "src/ops/functional/routing.rs",
    "src/ops/functional/swiglu/mod.rs",
    "src/ops/functional/swiglu/rows.rs",
    "src/ops/functional/swiglu/spans/fp8/channel_down.rs",
    "src/ops/functional/swiglu/spans/fp8/contract.rs",
    "src/ops/functional/swiglu/spans/fp8/down.rs",
    "src/ops/functional/swiglu/spans/product.rs",
    "src/ops/functional/vector/mod.rs",
];

/// Files that still run their own passes, and name no operator.
const PASSES: &[&str] = &[
    "src/models/decoder/attention/dense/restored.rs",
    "src/ops/functional/attention/full/paged/append/mod.rs",
    "src/ops/functional/attention/full/paged/causal/resident/decode.rs",
    "src/ops/functional/attention/full/paged/causal/resident/mask.rs",
    "src/ops/functional/attention/full/paged/causal/resident/product.rs",
    "src/ops/functional/attention/full/paged/causal/resident/weigh.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/land.rs",
    "src/ops/functional/attention/full/paged/causal/streamed/mask.rs",
    "src/ops/functional/attention/full/paged/chunks.rs",
    "src/ops/functional/attention/full/paged/gqa/items/packed/attend.rs",
    "src/ops/functional/attention/full/paged/gqa/items/wide/merge.rs",
    "src/ops/functional/attention/gqa/mod.rs",
    "src/ops/functional/attention/mask.rs",
    "src/ops/functional/attention/producer/key_value.rs",
    "src/ops/functional/attention/producer/leaves.rs",
    "src/ops/functional/attention/producer/mod.rs",
    "src/ops/functional/collective/packed.rs",
    "src/ops/functional/convolution/output.rs",
    "src/ops/functional/convolution/transpose.rs",
    "src/ops/functional/embedding.rs",
    "src/ops/functional/index/scatter.rs",
    "src/ops/functional/index/table/derive.rs",
    "src/ops/functional/linear/affine/output/fp8/channel.rs",
    "src/ops/functional/linear/affine/output/fp8/contract.rs",
    "src/ops/functional/linear/affine/output/fp8/quantize.rs",
    "src/ops/functional/linear/affine/query/fp8/activation.rs",
    "src/ops/functional/linear/affine/query/fp8/mod.rs",
    "src/ops/functional/linear/affine/query/fp8/spread.rs",
    "src/ops/functional/linear/affine/query/fp8/to_dm.rs",
    "src/ops/functional/linear/decode.rs",
    "src/ops/functional/linear/projection.rs",
    "src/ops/functional/linear/rows/live.rs",
    "src/ops/functional/linear/rows/tiled.rs",
    "src/ops/functional/normalization/rms_norm/gain.rs",
    "src/ops/functional/normalization/span/mod.rs",
    "src/ops/functional/pointwise/abs.rs",
    "src/ops/functional/pointwise/cast.rs",
    "src/ops/functional/pointwise/clamp.rs",
    "src/ops/functional/pointwise/sum.rs",
    "src/ops/functional/reduction/axis.rs",
    "src/ops/functional/rotary/ahead.rs",
    "src/ops/functional/scalar.rs",
    "src/ops/functional/swiglu/spans/fp8/activation.rs",
    "src/ops/functional/swiglu/spans/fp8/channel.rs",
    "src/ops/functional/swiglu/spans/fp8/input.rs",
    "src/ops/functional/swiglu/spans/fp8/spread.rs",
    "src/ops/functional/swiglu/spans/gate.rs",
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
fn only_old_ops_and_decoders_wait_for_their_migration() {
    let misplaced: Vec<_> = (OPERATORS.iter().chain(PASSES))
        .filter(|path| !LEGACY.iter().any(|folder| path.starts_with(folder)))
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
