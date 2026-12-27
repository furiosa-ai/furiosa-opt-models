//! Qwen3-8B in BF16 and FP8 select their compiled decoder lines from published checkpoints.

mod common;

use furiosa_opt_models::{CausalLM, Dtype, decoder, host};

use common::Published;

const QWEN3_8B: Published =
    Published::new("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218");

/// Qwen3-8B in block-scaled E4M3, as the hub publishes it.
const QWEN3_8B_FP8: Published = Published::new(
    "furiosa-ai/Qwen3-8B-FP8",
    "6124ba90c39c8e2299ddd57f4b4f0df5845480c8",
);

/// Qwen3-8B opens from the headers of its checkpoint, zeros for values, as its size in BF16.
#[test]
fn qwen3_8b_loads_strictly() {
    let checkpoint = QWEN3_8B.declared();
    let model =
        CausalLM::<host::Storage>::from_checkpoint(&checkpoint, decoder::Options::new()).unwrap();
    assert_eq!(
        (model.spec().size, model.spec().precision),
        ("8B", Dtype::Bf16)
    );
}

/// The BF16 Qwen3-8B causal line serves only a BF16 checkpoint, and the block-FP8 tree only a
/// block-FP8 one.
#[test]
fn one_line_serves_each_precision() {
    let (bf16, fp8) = (QWEN3_8B.checkpoint(), QWEN3_8B_FP8.checkpoint());
    let model = CausalLM::<host::Storage>::from_checkpoint(&bf16, decoder::Options::new()).unwrap();
    assert_eq!(
        (model.spec().size, model.spec().precision),
        ("8B", Dtype::Bf16)
    );
    let quantized =
        CausalLM::<host::Storage>::from_checkpoint(&fp8, decoder::Options::new()).unwrap();
    assert_eq!(
        (quantized.spec().size, quantized.spec().precision),
        ("8B", Dtype::F8E4M3)
    );
}
