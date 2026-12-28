//! Qwen3 selects its compiled decoder lines from published checkpoints and loads their weights
//! strictly.

mod common;

use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Error, decoder, host};

use common::Published;

const QWEN3_8B: Published =
    Published::new("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218");

const QWEN3_0_6B: Published = Published::new(
    "Qwen/Qwen3-0.6B",
    "c1899de289a04d12100db370d81485cdf75e47ca",
);

/// Qwen3-8B in block-scaled E4M3, as the hub publishes it.
const QWEN3_8B_FP8: Published = Published::new(
    "furiosa-ai/Qwen3-8B-FP8",
    "6124ba90c39c8e2299ddd57f4b4f0df5845480c8",
);

/// The refusal of the weights of `checkpoint`, whose config selects a decoder.
fn refusal(checkpoint: &Checkpoint) -> Error {
    let model = CausalLM::<host::Storage>::new(checkpoint, decoder::Options::new()).unwrap();
    model.to_host().map(drop).unwrap_err()
}

/// A load of Qwen3-8B reads every tensor its checkpoint stores and no other: one it lacks is
/// `Missing` and one no weight reads is `Unexpected`, each named alone, so every other name, dtype
/// and shape was accepted. Both are refused from the headers, before any value is read.
#[test]
fn qwen3_8b_loads_strictly() {
    const LAST: &str = "model.layers.35.mlp.down_proj.weight";
    let mut checkpoint = QWEN3_8B.declared();
    let stored = checkpoint.tensors.remove(LAST).unwrap();
    let missing = refusal(&checkpoint);
    assert!(
        matches!(&missing, Error::Missing(names) if names == &[LAST]),
        "{missing:?}"
    );
    checkpoint.tensors.insert(LAST.into(), stored.clone());
    checkpoint.tensors.insert("model.extra".into(), stored);
    let unexpected = refusal(&checkpoint);
    assert!(
        matches!(&unexpected, Error::Unexpected(names) if names == &["model.extra"]),
        "{unexpected:?}"
    );
}

/// A whole checkpoint loads into host memory.
#[test]
fn a_whole_checkpoint_loads() {
    let checkpoint = QWEN3_0_6B.declared();
    let model = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let loaded: CausalLM<host::Dram> = model.to_host().unwrap();
    assert_eq!(
        (loaded.spec().size, loaded.spec().precision),
        ("0.6B", Dtype::Bf16)
    );
}

/// The BF16 Qwen3-8B causal line serves only a BF16 checkpoint, and the block-FP8 tree only a
/// block-FP8 one.
#[test]
fn one_line_serves_each_precision() {
    let (bf16, fp8) = (QWEN3_8B.checkpoint(), QWEN3_8B_FP8.checkpoint());
    let model = CausalLM::<host::Storage>::new(&bf16, decoder::Options::new()).unwrap();
    assert_eq!(
        (model.spec().size, model.spec().precision),
        ("8B", Dtype::Bf16)
    );
    let quantized = CausalLM::<host::Storage>::new(&fp8, decoder::Options::new()).unwrap();
    assert_eq!(
        (quantized.spec().size, quantized.spec().precision),
        ("8B", Dtype::F8E4M3)
    );
}
