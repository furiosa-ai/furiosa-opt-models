//! FLUX.1-dev's text encoders on the chip, against transformers' FP32 activations of the same
//! prompt.
//!
//! The tests read the published checkpoint and a recorded reference, both local: set
//! `FURIOSA_FLUX_CHECKPOINT` to the pipeline's directory and `FURIOSA_FLUX_REFERENCES` to the
//! reference directory (`inputs.safetensors`, `encoders.safetensors`). Without them the tests
//! are ignored: `cargo furiosa-opt test -p furiosa-opt-engine --release --test flux_text --
//! --ignored --test-threads 1`.

#![feature(adt_const_params, unsized_const_params)]

use std::path::PathBuf;

use furiosa_opt_engine::forward;
use furiosa_opt_models::load::Checkpoint;
use furiosa_opt_models::models::diffusion::flux::text::{
    self as t5, Block, Embedding, Final, Model, Offsets, PositionBias, Rows, Tokens,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use safetensors::SafeTensors;

fn directory(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {variable}"))
}

/// The T5 encoder's tensors `rename` names, under the names it gives them.
fn select(rename: impl Fn(&str) -> Option<String>) -> Checkpoint {
    let encoder = Checkpoint::new(
        directory("FURIOSA_FLUX_CHECKPOINT").join("text_encoder_2"),
        None,
    )
    .unwrap();
    let mut part = Checkpoint::default();
    for name in encoder.names() {
        if let Some(renamed) = rename(&name) {
            let view = encoder.get(&name).unwrap();
            part.insert(&renamed, view.dtype(), view.shape(), view.data().to_vec())
                .unwrap();
        }
    }
    part
}

/// Block `index`'s tensors, without block 0's bucket table.
fn block(index: usize) -> Checkpoint {
    let prefix = format!("encoder.block.{index}.");
    select(|name| {
        let rest = name.strip_prefix(&prefix)?;
        (!rest.contains("relative_attention_bias")).then(|| rest.to_owned())
    })
}

fn bias() -> Checkpoint {
    select(|name| {
        name.strip_prefix("encoder.block.0.layer.0.SelfAttention.")
            .filter(|rest| rest.starts_with("relative_attention_bias"))
            .map(str::to_owned)
    })
}

fn tensor<'a>(tensors: &'a SafeTensors<'a>, name: &str) -> safetensors::tensor::TensorView<'a> {
    tensors.tensor(name).unwrap_or_else(|_| panic!("{name}"))
}

/// The recorded FP32 values of `name` in `file`.
fn recorded(file: &str, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(directory("FURIOSA_FLUX_REFERENCES").join(file)).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensor(&tensors, name);
    assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
    (view.data().as_chunks::<4>().0.iter())
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// The T5 token ids of the reference prompt.
fn ids() -> Vec<i32> {
    let bytes =
        std::fs::read(directory("FURIOSA_FLUX_REFERENCES").join("inputs.safetensors")).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensor(&tensors, "t5_input_ids");
    (view.data().as_chunks::<4>().0.iter())
        .map(|bytes| i32::from_le_bytes(*bytes))
        .collect()
}

async fn rows(device: &mut Device, values: &[f32]) -> Rows {
    let values = values
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();
    HostTensor::<bf16, m![Tokens, Model]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn host(device: &mut Device, rows: Rows) -> Vec<f32> {
    rows.to_host::<m![Tokens, Model]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect()
}

async fn offsets(device: &mut Device) -> Offsets {
    HostTensor::<i32, m![Tokens]>::from_vec(t5::offsets(&ids()))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

/// The RMS of the difference over the RMS of the reference, and the worst row's.
fn relative(got: &[f32], expected: &[f32], width: usize) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let rms = |values: &mut dyn Iterator<Item = f64>| -> f64 {
        let (sum, count) = values.fold((0.0, 0usize), |(s, c), v| (s + v * v, c + 1));
        (sum / count as f64).sqrt()
    };
    let whole = rms(&mut got.iter().zip(expected).map(|(g, e)| f64::from(g - e)))
        / rms(&mut expected.iter().map(|e| f64::from(*e)));
    let worst = got
        .chunks_exact(width)
        .zip(expected.chunks_exact(width))
        .map(|(g, e)| {
            rms(&mut g.iter().zip(e).map(|(g, e)| f64::from(g - e)))
                / rms(&mut e.iter().map(|e| f64::from(*e))).max(1e-6)
        })
        .fold(0.0, f64::max);
    (whole, worst)
}

fn device() -> Device {
    furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 })
}

/// The host's position bias from block 0's bucket table is transformers' exactly.
#[test]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
fn position_bias_matches_transformers() {
    let checkpoint = bias();
    let view = checkpoint.get("relative_attention_bias.weight").unwrap();
    assert_eq!(view.dtype(), safetensors::Dtype::BF16);
    let table: Vec<f32> = (view.data().as_chunks::<2>().0.iter())
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    let bias = t5::position_bias(&table);
    let expected = recorded("encoders.safetensors", "t5.position_bias");
    let worst = bias
        .iter()
        .zip(&expected)
        .map(|(b, e)| (b - e).abs())
        .fold(0.0, f32::max);
    assert_eq!(worst, 0.0, "worst difference {worst}");
}

/// The embedded rows and the first block's rows agree with transformers'.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn first_block_matches_transformers() {
    let mut device = device();
    let embedding: Embedding = select(|name| name.strip_prefix("shared.").map(str::to_owned))
        .load(&mut device)
        .unwrap();
    let offsets = offsets(&mut device).await;
    let embedded = launch(forward, (&mut device, &embedding, (), &mut (), &offsets))
        .await
        .unwrap();
    let embedded = host(&mut device, embedded).await;
    let expected = recorded("encoders.safetensors", "t5.embedded");
    let embedded_error = relative(&embedded, &expected, Model::SIZE);

    let block: Block = block(0).load(&mut device).unwrap();
    let bias: PositionBias = bias().load(&mut device).unwrap();
    let input = rows(&mut device, &expected).await;
    let output = launch(forward, (&mut device, &block, &bias, &mut (), &input))
        .await
        .unwrap();
    let output = host(&mut device, output).await;
    let block_error = relative(
        &output,
        &recorded("encoders.safetensors", "t5.block.0"),
        Model::SIZE,
    );
    eprintln!("t5: embedded {embedded_error:?}, block 0 {block_error:?}");
    assert!(embedded_error.0 < 0.01 && block_error.0 < 0.02);
}

/// The whole encoder's rows agree with transformers' FP32 rows as closely as its BF16 rows do.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn encoder_matches_transformers() {
    let mut device = device();
    let embedding: Embedding = select(|name| name.strip_prefix("shared.").map(str::to_owned))
        .load(&mut device)
        .unwrap();
    let blocks: Vec<Block> = (0..24)
        .map(|i| block(i).load(&mut device).unwrap())
        .collect();
    let last: Final = select(|name| {
        name.strip_prefix("encoder.")
            .filter(|rest| rest.starts_with("final_layer_norm"))
            .map(str::to_owned)
    })
    .load(&mut device)
    .unwrap();
    let bias: PositionBias = bias().load(&mut device).unwrap();
    let offsets = offsets(&mut device).await;
    let started = std::time::Instant::now();
    let mut x = launch(forward, (&mut device, &embedding, (), &mut (), &offsets))
        .await
        .unwrap();
    for block in &blocks {
        x = launch(forward, (&mut device, block, &bias, &mut (), &x))
            .await
            .unwrap();
    }
    let x = launch(forward, (&mut device, &last, (), &mut (), &x))
        .await
        .unwrap();
    device.synchronize().await.unwrap();
    let elapsed = started.elapsed();
    let x = host(&mut device, x).await;
    let expected = recorded("encoders.safetensors", "t5.last_hidden_state");
    let error = relative(&x, &expected, Model::SIZE);
    eprintln!("t5 encoder: {error:?} in {elapsed:?}");
    // transformers' own BF16 encoder is 5.5% from its FP32 rows, 162% on its worst padding row: the
    // padding rows' residual streams nearly cancel, which BF16 rounding does not keep.
    assert!(error.0 < 0.08, "{error:?}");
}

/// CLIP-L's rows against transformers' FP32 rows of the reference prompt's 77 tokens.
mod clip {
    use super::*;
    use furiosa_opt_models::models::diffusion::flux::clip::{
        self, Embeddings, Final, Layer, Mask, Offsets, POSITIONS, PooledOffsets, Tokens as Prompt,
        Width,
    };
    use furiosa_opt_models::models::diffusion::flux::transformer::{Batch, Pooled};

    /// CLIP's tensors under `prefix`, without it.
    fn under(prefix: &str) -> Checkpoint {
        under_keeping(prefix, "")
    }

    /// CLIP's tensors under `prefix` whose rest starts with `keep`, without the prefix.
    fn under_keeping(prefix: &str, keep: &str) -> Checkpoint {
        let encoder = Checkpoint::new(
            directory("FURIOSA_FLUX_CHECKPOINT").join("text_encoder"),
            None,
        )
        .unwrap();
        let mut part = Checkpoint::default();
        for name in encoder.names() {
            if let Some(rest) = name
                .strip_prefix(prefix)
                .filter(|rest| rest.starts_with(keep))
            {
                let view = encoder.get(&name).unwrap();
                part.insert(rest, view.dtype(), view.shape(), view.data().to_vec())
                    .unwrap();
            }
        }
        part
    }

    fn ids() -> Vec<i32> {
        let bytes =
            std::fs::read(directory("FURIOSA_FLUX_REFERENCES").join("inputs.safetensors")).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let view = tensor(&tensors, "clip_input_ids");
        (view.data().as_chunks::<4>().0.iter())
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect()
    }

    async fn rows(device: &mut Device, values: &[f32]) -> clip::Rows {
        let mut values: Vec<bf16> = values.iter().map(|v| bf16::from_f32(*v)).collect();
        values.resize(Prompt::SIZE * Width::SIZE, bf16::from_f32(0.0));
        HostTensor::<bf16, m![Prompt, Width]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    /// The prompt's rows, without the padding's.
    async fn host(device: &mut Device, rows: clip::Rows) -> Vec<f32> {
        let mut values: Vec<f32> = rows
            .to_host::<m![Prompt, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
            .iter()
            .map(|v| v.to_f32())
            .collect();
        values.truncate(POSITIONS * Width::SIZE);
        values
    }

    async fn offsets(device: &mut Device) -> Offsets {
        HostTensor::<i32, m![Prompt]>::from_vec(clip::offsets(&ids()))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    async fn pooled_offsets(device: &mut Device) -> PooledOffsets {
        HostTensor::<i32, m![Batch]>::from_vec(clip::pooled_offsets(&ids()))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    /// The embedded rows and the first layer's rows agree with transformers'.
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
    async fn first_layer_matches_transformers() {
        let mut device = device();
        let embeddings: Embeddings = under("text_model.embeddings.").load(&mut device).unwrap();
        let offsets = offsets(&mut device).await;
        let embedded = launch(forward, (&mut device, &embeddings, (), &mut (), &offsets))
            .await
            .unwrap();
        let embedded = host(&mut device, embedded).await;
        let expected = recorded("encoders.safetensors", "clip.embeddings");
        let embedded_error = relative(&embedded, &expected, Width::SIZE);

        let layer: Layer = under("text_model.encoder.layers.0.")
            .load(&mut device)
            .unwrap();
        let mask: Mask = Checkpoint::default().load(&mut device).unwrap();
        let input = rows(&mut device, &expected).await;
        let output = launch(forward, (&mut device, &layer, &mask, &mut (), &input))
            .await
            .unwrap();
        let output = host(&mut device, output).await;
        let layer_error = relative(
            &output,
            &recorded("encoders.safetensors", "clip.layers.0"),
            Width::SIZE,
        );
        eprintln!("clip: embedded {embedded_error:?}, layer 0 {layer_error:?}");
        assert!(embedded_error.0 < 0.01 && layer_error.0 < 0.02);
    }

    /// The whole encoder's pooled row agrees with transformers', on every batch row.
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
    async fn encoder_matches_transformers() {
        let mut device = device();
        let embeddings: Embeddings = under("text_model.embeddings.").load(&mut device).unwrap();
        let layers: Vec<Layer> = (0..12)
            .map(|i| {
                under(&format!("text_model.encoder.layers.{i}."))
                    .load(&mut device)
                    .unwrap()
            })
            .collect();
        let last: Final = under_keeping("text_model.", "final_layer_norm")
            .load(&mut device)
            .unwrap();
        let mask: Mask = Checkpoint::default().load(&mut device).unwrap();
        let offsets = offsets(&mut device).await;
        let pooled_offsets = pooled_offsets(&mut device).await;
        let started = std::time::Instant::now();
        let mut x = launch(forward, (&mut device, &embeddings, (), &mut (), &offsets))
            .await
            .unwrap();
        for layer in &layers {
            x = launch(forward, (&mut device, layer, &mask, &mut (), &x))
                .await
                .unwrap();
        }
        let pooled = launch(
            forward,
            (&mut device, &last, (), &mut (), (&x, &pooled_offsets)),
        )
        .await
        .unwrap();
        device.synchronize().await.unwrap();
        let elapsed = started.elapsed();
        let pooled: Vec<f32> = pooled
            .to_host::<m![Batch, Pooled]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let expected = recorded("encoders.safetensors", "clip.pooled").repeat(Batch::SIZE);
        let error = relative(&pooled, &expected, Pooled::SIZE);
        eprintln!("clip encoder: pooled {error:?} in {elapsed:?}");
        assert!(error.1 < 0.03, "{error:?}");
    }
}
