//! Qwen-Image's image decoder on two chips against a recorded Diffusers FP32 decode on the
//! published weights.
//!
//! The test needs a recorded decode and the published autoencoder's folder, so it is ignored by
//! default:
//!
//! - `QWEN_IMAGE_REFS`: the directory of the recorded `vae_<tag>.safetensors` files, each the
//!   `latents` a decode takes and the `image` it returns.
//! - `QWEN_IMAGE_VAE`: the `vae` folder of `Qwen/Qwen-Image`.
//! - `QWEN_IMAGE_TAG`: the 1024×1024 run whose decode is compared, `r1024_s50_fp32` by default.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]
#![feature(adt_const_params, unsized_const_params)]
#![feature(proc_macro_hygiene)]

use std::path::PathBuf;
use std::time::Instant;

use furiosa_opt_engine::Checkpoint;
use furiosa_opt_models::load::{Context, Load};
use furiosa_opt_models::models::diffusion::qwen_image::autoencoder::Decoder;
use furiosa_opt_models::tests::open;
use furiosa_opt_std::prelude::*;
use safetensors::SafeTensors;

/// The FP32 tensor `name` of a recorded decode.
fn recorded(file: &[u8], name: &str) -> Vec<f32> {
    let file = SafeTensors::deserialize(file).unwrap();
    let view = file.tensor(name).unwrap();
    assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
    let values = view.data().as_chunks::<4>().0.iter();
    values.map(|&bytes| f32::from_le_bytes(bytes)).collect()
}

/// The image lies within 45 dB of the FP32 decode; Diffusers' own BF16 decode of the default run
/// lies within 50.9 dB.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs the published weights and a recorded decode"]
async fn decodes_the_recorded_latents() {
    let variable = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let tag = std::env::var("QWEN_IMAGE_TAG").unwrap_or_else(|_| "r1024_s50_fp32".into());
    let path = PathBuf::from(variable("QWEN_IMAGE_REFS")).join(format!("vae_{tag}.safetensors"));
    let file = std::fs::read(path).unwrap();
    let (latents, want) = (recorded(&file, "latents"), recorded(&file, "image"));
    let checkpoint = Checkpoint::new(PathBuf::from(variable("QWEN_IMAGE_VAE")), None).unwrap();

    let mut device = open(Topology { chips: 2, pes: 8 });
    let decoder = Decoder::load(&mut Context::new(&mut device), &checkpoint).unwrap();
    let mut image = Vec::new();
    // The first decode includes loading the kernels.
    for _ in 0..2 {
        let start = Instant::now();
        image = decoder.decode(&mut device, &latents).await.unwrap();
        println!("decoded in {:.2?}", start.elapsed());
    }
    assert_eq!(image.len(), want.len());
    let squares = image.iter().zip(&want).map(|(got, want)| {
        assert!(got.is_finite());
        f64::from(got - want.clamp(-1.0, 1.0)).powi(2)
    });
    let error = squares.sum::<f64>() / want.len() as f64;
    // Pixels span 2, from -1 to 1.
    let decibels = 10.0 * (4.0 / error).log10();
    println!("{tag}: {decibels:.2} dB");
    assert!(decibels > 45.0, "{decibels:.2} dB");
}
