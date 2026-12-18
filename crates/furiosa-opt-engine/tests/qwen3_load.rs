//! Qwen3-8B in BF16 loads strictly from its published checkpoint, on host: every name its tree reads
//! is checked by name, dtype and shape as an HBM load checks it.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use furiosa_opt_engine::{Decoder, Quantization, decoder};
use furiosa_opt_models::load::{Context, Load, LoadError, Shapes};
use furiosa_opt_models::models::Implements;
use furiosa_opt_models::models::decoder::attention::{self, qwen3};
use furiosa_opt_models::models::decoder::{form, launch};
use furiosa_opt_models::ops::attention::full::{HeadNorm, head::Replicated};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::memory::Memory;
use furiosa_opt_models::tensor::scalar::F32;
use furiosa_opt_std::prelude::bf16;
use safetensors::Dtype;

use common::Published;

const QWEN3_8B: Published =
    Published::new("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218");

/// Qwen3-8B in block-scaled E4M3, as the hub publishes it.
const QWEN3_8B_FP8: Published = Published::new(
    "furiosa-ai/Qwen3-8B-FP8",
    "6124ba90c39c8e2299ddd57f4b4f0df5845480c8",
);

/// Qwen3-8B's BF16 catalog body.
type Body = qwen3::CatalogBody<qwen3::Size<"8B">, form::Affine, bf16, Shapes>;

/// The BF16 causal LM of Qwen3-8B as a launch reads a checkpoint, over the memory that checks
/// shapes: its body under `model`, then its head. A launch's rotary table is computed from the
/// config, not read, so the model holds none.
type Catalog = attention::ForCausalLM<
    qwen3::Size<"8B">,
    attention::Model<qwen3::Size<"8B">, Body, (), form::Affine>,
    qwen3::LmHead<qwen3::Size<"8B">, Shapes>,
    form::Affine,
>;

/// The BF16 Qwen3-8B causal line.
type Causal = launch::Model<qwen3::Size<"8B">, form::Affine>;

/// Qwen3-8B loads as its size with its own head.
#[test]
fn qwen3_8b_loads_strictly() {
    let checkpoint = QWEN3_8B.declared();
    <Catalog as Load<_>>::load(&mut Context::new(None), &checkpoint).unwrap();
}

/// A head norm refuses a non-float dtype or a wrong shape without reading declared values.
#[test]
fn rejects_invalid_headers() {
    use furiosa_opt_std::prelude::*;

    axes![Head = 4];
    type Norm = HeadNorm<
        Head,
        m![1],
        Weight<Replicated<Head>, m![1], <Shapes as Memory>::Tensor<bf16, m![1], Replicated<Head>>>,
        F32<0>,
    >;
    for (dtype, shape, bytes) in [("U8", vec![4], 4), ("BF16", vec![2, 2], 8)] {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("config.json"), b"{}").unwrap();
        let header = serde_json::to_vec(&serde_json::json!({
            "weight": {"dtype": dtype, "shape": shape, "data_offsets": [0, bytes]},
        }))
        .unwrap();
        let length = u64::try_from(header.len()).unwrap().to_le_bytes();
        std::fs::write(
            folder.path().join("model.safetensors"),
            [&length[..], &header].concat(),
        )
        .unwrap();
        let checkpoint = furiosa_opt_models::load::Checkpoint::declared(folder.path()).unwrap();
        let result = Norm::load(&mut Context::new(None), &checkpoint);
        assert!(matches!(result, Err(LoadError::InvalidData { name, .. }) if name == "weight"));
    }
}

/// The BF16 Qwen3-8B causal line serves BF16 weights with BF16 or unit-scale FP8 KV; the separate
/// block-FP8 tree serves only its block-FP8 checkpoint.
#[test]
fn one_line_serves_each_precision() {
    let (bf16, fp8) = (QWEN3_8B.checkpoint(), QWEN3_8B_FP8.checkpoint());
    assert_eq!(Causal::scope(&bf16).unwrap(), "");
    assert!(matches!(
        Causal::scope(&fp8),
        Err(LoadError::Unsupported { .. })
    ));
    assert_eq!(qwen3::fp8::ForCausalLM::scope(&fp8).unwrap(), "");
    assert!(qwen3::fp8::ForCausalLM::scope(&bf16).is_err());
    let config = Decoder::new(&bf16, decoder::Options::new()).unwrap();
    assert_eq!((config.size(), config.precision()), ("8B", Dtype::BF16));
    let fp8_cache = Decoder::new(&bf16, decoder::Options::new().kv_cache(Dtype::F8_E4M3)).unwrap();
    assert_eq!(
        (
            fp8_cache.size(),
            fp8_cache.precision(),
            fp8_cache.kv_cache()
        ),
        ("8B", Dtype::BF16, Dtype::F8_E4M3)
    );
}

/// FP8 KV admission comes from a matching registry implementation, not from the weight dtype.
#[test]
fn fp8_cache_refuses_other_qwen3_precision_combinations() {
    let error = Decoder::new(
        &QWEN3_8B_FP8.checkpoint(),
        decoder::Options::new().kv_cache(Dtype::F8_E4M3),
    )
    .err()
    .expect("the cache choice is unsupported");
    assert!(matches!(
        error,
        LoadError::Unsupported { ref name, ref reason }
            if name == "kv_cache"
                && reason == "Qwen3ForCausalLM checkpoint supports KV cache dtype(s) [BF16], not F8_E4M3"
    ));

    let error = Decoder::new(
        &QWEN3_8B.checkpoint(),
        decoder::Options::new()
            .quantization(Quantization::Fp8PerTensor)
            .kv_cache(Dtype::F8_E4M3),
    )
    .err()
    .expect("the cache choice is unsupported");
    assert!(matches!(
        error,
        LoadError::Unsupported { ref name, .. } if name == "kv_cache"
    ));
}
