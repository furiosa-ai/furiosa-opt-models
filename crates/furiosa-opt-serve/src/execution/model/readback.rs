//! Typed host readback through the public model tensor API.

use furiosa_opt_models::{Dtype, Tensor};
use furiosa_opt_std::prelude::Device;
use std::io;

use crate::{ServeError, cpu::CpuWorkLimiter};

pub(crate) async fn read_f32_values(
    output: &Tensor,
    device: &mut Device,
    cpu_workers: CpuWorkLimiter,
) -> io::Result<Vec<f32>> {
    if output.shape().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "readback requires a non-scalar tensor",
        ));
    }
    let host = output.to_host(device).await.map_err(io::Error::other)?;
    let dtype = output.dtype();
    // One policy for every floating output keeps model-sized conversions off async workers.
    cpu_workers
        .spawn_blocking_to_completion("float output readback task", move || {
            decode_f32_values(host.bytes().map_err(io::Error::other)?, dtype)
                .map_err(|error| ServeError::Device(error.to_string()))
        })
        .await
        .map_err(io::Error::other)
}

fn decode_f32_values(bytes: &[u8], dtype: Dtype) -> io::Result<Vec<f32>> {
    match dtype {
        Dtype::Bf16 => Ok(bytes
            .chunks_exact(2)
            .map(|word| f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16))
            .collect()),
        Dtype::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().expect("four-byte element")))
            .collect()),
        dtype => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("model output dtype {dtype:?} is not BF16 or F32"),
        )),
    }
}

pub(crate) async fn read_i32(output: &Tensor, device: &mut Device) -> io::Result<Vec<i32>> {
    if output.dtype() != Dtype::I32 || output.shape().len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "decoder output is not a one-dimensional I32 tensor",
        ));
    }
    let host = output.to_host(device).await.map_err(io::Error::other)?;
    Ok(host
        .bytes()
        .map_err(io::Error::other)?
        .chunks_exact(4)
        .map(|word| i32::from_le_bytes(word.try_into().expect("four-byte element")))
        .collect())
}
