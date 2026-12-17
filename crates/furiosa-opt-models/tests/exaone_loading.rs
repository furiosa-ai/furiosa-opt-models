//! K-EXAONE checkpoint and four-chip input placement.

#![cfg(feature = "test-support")]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::load::{Checkpoint, Context, Load};
use furiosa_opt_models::models::decoder::attention::exaone_moe::{
    Chips, Embeddings, Hidden, Tokens,
};
use furiosa_opt_models::tensor::form::exaone::{Count, Experts, Projection};
use furiosa_opt_std::prelude::*;

axes![Entries = 17, Samples = 4];

#[device(chip = 4)]
fn embed(
    device: &mut Device,
    embeddings: &Embeddings<Entries>,
    tokens: &Tokens<Samples>,
) -> HbmTensor<bf16, Chips, m![Samples, Hidden]> {
    embeddings.forward(device, tokens)
}

#[tokio::test(flavor = "current_thread")]
async fn embedding_reassembles_checkpoint_columns() -> Result<(), Box<dyn std::error::Error>> {
    use furiosa_opt_models::tensor::memory::Dtype;
    let values = (0..Entries::SIZE * Hidden::SIZE)
        .map(|at| bf16::from_f32((at % 251) as f32))
        .collect::<Vec<_>>();
    let mut source = Checkpoint::default();
    source.insert(
        "weight",
        Dtype::BF16,
        &[Entries::SIZE, Hidden::SIZE],
        bf16::to_buf(&values),
    )?;
    let mut device = furiosa_opt_models::tests::open(embed.topology());
    let embeddings = source.load::<Embeddings<Entries>>(&mut device)?;
    let ids = [16, 0, 11, 0];
    let tokens: Tokens<Samples> =
        HostTensor::<i32, m![{ Chips }, Samples]>::from_vec(ids.repeat(Chips::SIZE))
            .to_hbm(&mut device.pdma)
            .await?;
    let output = launch(embed, (&mut device, &embeddings, &tokens))
        .await?
        .to_host::<m![{ Chips }, Samples, Hidden]>(&mut device.pdma)
        .await?
        .into_vec();
    for (at, row) in output.chunks_exact(Hidden::SIZE).enumerate() {
        let start = ids[at % Samples::SIZE] as usize * Hidden::SIZE;
        assert_eq!(row, &values[start..start + Hidden::SIZE]);
    }
    Ok(())
}

/// Exercise the real checkpoint without loading all 47 expert banks. Sample the beginning,
/// middle and end of each local matrix and recover the corresponding original bytes.
#[test]
#[ignore = "requires EXAONE_CHECKPOINT and four RNGDs"]
fn first_expert_bank_preserves_checkpoint_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let source = Checkpoint::new(std::env::var("EXAONE_CHECKPOINT")?, None)?;
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 4, pes: 8 });
    let scope = "model.layers.1.mlp.experts";
    let experts =
        Context::new(&mut device).field(scope, scope, |cx| Experts::<Hidden>::load(cx, &source))?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let factors = experts
            .reciprocal
            .into_buffer()
            .to_host(&mut device.pdma)
            .await?;
        let split = experts
            .decode_factors
            .into_buffer()
            .to_host(&mut device.pdma)
            .await?;
        for (word, projection) in [(0, "gate_proj"), (2, "up_proj"), (4, "down_proj")] {
            for expert in 0..Count::SIZE {
                let name = format!("{scope}.{expert}.{projection}.weight_global_scale");
                let scale = f32::from_le_bytes(source.get(&name).unwrap().data().try_into()?);
                let pair = &split[expert * 32 + word * 4..][..8];
                check_decode_pair(scale.recip(), pair);
                for chip in 0..Chips::SIZE {
                    let start = (chip * Count::SIZE + expert) * 32 + word * 4;
                    assert_eq!(&split[start..start + 8], pair, "{name}, chip {chip}");
                    assert_eq!(
                        &factors[start..start + 4],
                        &scale.recip().to_le_bytes(),
                        "{name}, chip {chip}"
                    );
                }
            }
        }
        check(&mut device, &source, scope, "gate_proj", experts.gate_proj).await?;
        check(&mut device, &source, scope, "up_proj", experts.up_proj).await?;
        check(&mut device, &source, scope, "down_proj", experts.down_proj).await
    })
}

// Verify actual uploaded terms against every finite E4M3 block scale and
// all positive E2M1 magnitudes, including subnormal values. The negatives
// are symmetric. The device uses a fixed multiplier two FP32 ulps above 1.
fn check_decode_pair(reciprocal: f32, pair: &[u8]) {
    let a = f32::from_le_bytes(pair[..4].try_into().unwrap());
    let b = f32::from_le_bytes(pair[4..].try_into().unwrap());
    assert!(a >= 0.0 && b >= 0.0);
    let scale = f32::from_bits(1.0_f32.to_bits() + 2);
    let round = |v| bf16::from_f32(v).to_f32();
    for bits in 0..=126 {
        let exponent = bits / 8;
        let significand = bits % 8 + if exponent == 0 { 0 } else { 8 };
        let block = significand as f32 * 2.0_f32.powi(exponent.max(1) - 10);
        let high = round(block * a);
        let low = round(block * b);
        for code in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] {
            assert_eq!(
                round((code * high + code * low) * scale),
                round((code * block) * reciprocal),
                "reciprocal {reciprocal}, E4M3 {bits}, E2M1 {code}"
            );
        }
    }
}

async fn check<I: AxisName, O: AxisName>(
    device: &mut Device,
    source: &Checkpoint,
    scope: &str,
    projection: &str,
    weights: Projection<I, O>,
) -> Result<(), Box<dyn std::error::Error>> {
    for (storage, suffix, row_bytes) in [
        (weights.codes.into_buffer(), "weight_packed", I::SIZE / 2),
        (weights.scales.into_buffer(), "weight_scale", I::SIZE / 16),
    ] {
        for expert in [0, Count::SIZE / 2, Count::SIZE - 1] {
            let name = format!("{scope}.{expert}.{projection}.{suffix}");
            let tensor = source.get(&name).unwrap();
            let striped = suffix == "weight_packed" && projection == "down_proj";
            let bands = [2, 3, 95, 96, 191, 192, 385, 577, 767, 768];
            for row in [0, O::SIZE / 2, O::SIZE - 1]
                .into_iter()
                .chain(bands.into_iter().filter(|_| striped))
            {
                let rows = if suffix == "weight_scale" && projection != "down_proj" {
                    8
                } else {
                    1
                };
                let stored = if striped {
                    // Each 768-row block alternates three rows from each
                    // of its four contiguous bands of 192 checkpoint rows.
                    let block = row / 768 * 768;
                    let within = row % 192;
                    block + (within / 3) * 12 + (row % 768 / 192) * 3 + within % 3
                } else {
                    row / rows * rows
                };
                let at = (expert * O::SIZE + stored) * row_bytes;
                let size = rows * row_bytes;
                let got = storage
                    .slice(.., at..at + size)?
                    .to_host(&mut device.pdma)
                    .await?;
                for (chip, bytes) in got.chunks_exact(size).enumerate() {
                    let start = match projection {
                        "down_proj" => row * tensor.shape()[1] + chip * row_bytes,
                        _ => (chip * O::SIZE + row) * tensor.shape()[1],
                    };
                    let width = if rows == 8 { row_bytes / 4 } else { row_bytes };
                    for (part, expected) in tensor.data()[start..start + row_bytes]
                        .chunks_exact(width)
                        .enumerate()
                    {
                        let at = (part * rows + row % rows) * width;
                        assert_eq!(
                            &bytes[at..at + width],
                            expected,
                            "{name}, chip {chip}, row {row}, part {part}"
                        );
                    }
                }
            }
        }
    }
    println!(
        "checked {projection} codes, scales, and all {} replicated globals across {} chips",
        Count::SIZE,
        Chips::SIZE
    );
    Ok(())
}

/// Decode usually appends one token for each request. Each token can be a separate
/// view of the previous call's output. Check the same gather order on all four chips.
#[tokio::test(flavor = "current_thread")]
async fn copies_noncontiguous_tokens_on_each_chip() -> Result<(), Box<dyn std::error::Error>> {
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 4, pes: 8 });
    for n in [4, 16, 128] {
        let ids = (0..n * Chips::SIZE).map(|i| i as i32).collect::<Vec<_>>();
        let bytes = i32::to_buf(&ids);
        let source = HostBufferSlice::from(&bytes[..])
            .to_hbm(&mut device.pdma)
            .await?;
        let target = HbmBuffer::alloc(&device, n * 4)?;
        let words = |buffer: &HbmBuffer| {
            (0..n)
                .map(|i| buffer.alias(i * 4..(i + 1) * 4))
                .collect::<Result<Vec<_>, _>>()
        };
        let from = words(&source)?;
        let mut to = words(&target)?;
        furiosa_opt_models::ops::index::copy_four(&mut device, from.iter().rev().zip(&mut to))?;
        let got = target.to_host(&mut device.pdma).await?;
        let expected: Vec<_> = ids
            .chunks_exact(n)
            .flat_map(|chunk| chunk.iter().rev().copied())
            .collect();
        assert_eq!(&got[..], &i32::to_buf(&expected));
    }
    Ok(())
}

/// Invalid packed values, scales and global factors are rejected at their original checkpoint
/// names, before the loader needs a device. All missing names are reported in one traversal.
#[test]
fn refuses_invalid_expert_tensors() {
    use furiosa_opt_models::load::LoadError;
    use furiosa_opt_models::tensor::memory::Dtype;
    axes![Width = 16];
    let read = |source: &Checkpoint| {
        Experts::<Width>::load(&mut Context::new(None), source)
            .err()
            .unwrap()
    };
    let missing = read(&Checkpoint::default());
    assert!(matches!(missing, LoadError::Missing(names) if names.len() == 128 * 3 * 3));
    for (leaf, dtype, shape, bytes, reason) in [
        (
            "weight_packed",
            Dtype::I8,
            &[2048, 8][..],
            vec![0; 2048 * 8],
            "expected U8 [2048, 8]",
        ),
        (
            "weight_scale",
            Dtype::F8_E4M3,
            &[128, 16][..],
            vec![0; 2048],
            "expected F8_E4M3 [2048, 1]",
        ),
        (
            "weight_global_scale",
            Dtype::F32,
            &[1][..],
            0f32.to_le_bytes().to_vec(),
            "finite and positive",
        ),
        (
            "weight_global_scale",
            Dtype::F32,
            &[1][..],
            f32::NAN.to_le_bytes().to_vec(),
            "finite and positive",
        ),
    ] {
        let mut source = Checkpoint::default();
        let key = format!("0.gate_proj.{leaf}");
        source.insert(&key, dtype, shape, bytes).unwrap();
        let error = read(&source);
        assert!(
            matches!(&error, LoadError::InvalidData { name, reason: why }
            if *name == key && why.contains(reason)),
            "{error}"
        );
    }
}

#[test]
#[ignore = "requires EXAONE_CHECKPOINT"]
fn validates_checkpoint_semantics() {
    use furiosa_opt_models::models::Family;
    use furiosa_opt_models::models::decoder::attention::exaone_moe::Size;
    use serde_json::json;
    let checkpoint = Checkpoint::new(std::env::var("EXAONE_CHECKPOINT").unwrap(), None).unwrap();
    Size::parse(checkpoint.config()).unwrap();
    for (path, value, reason) in [
        ("/layer_types/3", json!("sliding_attention"), "layer_types"),
        ("/is_moe_layer/0", json!(true), "is_moe_layer"),
        ("/rope_parameters/rope_theta", json!(10000.), "rope_theta"),
        ("/sliding_window", json!(256), "sliding_window"),
        ("/num_experts_per_tok", json!(4), "num_experts_per_tok"),
        ("/routed_scaling_factor", json!(1.), "routed_scaling_factor"),
        (
            "/quantization_config/config_groups/group_0/weights/group_size",
            json!(32),
            "group_size",
        ),
        (
            "/quantization_config/config_groups/group_0/input_activations",
            json!({}),
            "input_activations",
        ),
    ] {
        let mut document = checkpoint.config().clone();
        *document.pointer_mut(path).unwrap() = value;
        let error = Size::parse(&document).err().unwrap();
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::Unsupported,
            "{path}: {error}"
        );
        assert!(error.to_string().contains(reason), "{path}: {error}");
    }
}

/// Load every primary-model tensor under strict name accounting, then reserve the entire KV
/// store for a full-length request, a null page and a small surplus. Each layer
/// is a separate allocation, as in the decoder's layer-relative cache.
#[cfg(backend = "npu")]
#[test]
#[ignore = "requires EXAONE_CHECKPOINT and four RNGDs"]
fn full_checkpoint_fits() -> Result<(), Box<dyn std::error::Error>> {
    use furiosa_opt_models::models::Implements;
    use furiosa_opt_models::models::decoder::attention::exaone_moe::{
        DEPTH, ForCausalLM, Head, LocalKvHeads,
    };
    use furiosa_opt_models::tensor::cache::{Block, Blocks};
    use std::time::Instant;

    let source = Checkpoint::new(std::env::var("EXAONE_CHECKPOINT")?, None)?;
    <ForCausalLM as Implements>::scope(&source)?;
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 4, pes: 8 });
    let available = device.memory().usage().available;
    println!("before load: {available} bytes available per chip");
    let start = Instant::now();
    let model = source.load::<ForCausalLM>(&mut device)?;
    let loaded = device.memory().usage();
    println!(
        "full checkpoint loaded in {:.3}s: {} bytes per chip, {} free, largest span {}",
        start.elapsed().as_secs_f64(),
        available - loaded.available,
        loaded.available,
        loaded.largest
    );
    let pages = 16500;
    assert!(pages > 262144 / Block::SIZE);
    type Layer = Blocks<LocalKvHeads, Head, bf16, Chips>;
    let bytes = pages * Layer::BLOCK_STRIDE as usize;
    let cache = (0..DEPTH)
        .map(|_| {
            Layer::from_buffers([HbmBuffer::alloc(&device, bytes).map_err(std::io::Error::other)?])
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    let bytes = bytes * DEPTH;
    let with_cache = device.memory().usage();
    println!(
        "KV: {bytes} bytes per chip, {} free, largest span {}",
        with_cache.available, with_cache.largest
    );
    assert!(with_cache.available > 1 << 30);
    drop((cache, model));
    Ok(())
}
