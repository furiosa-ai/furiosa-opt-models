//! Typed host readback through the public model tensor API.

use furiosa_opt_models::{Dtype, Tensor};
use furiosa_opt_std::prelude::Device;
use std::io;

use crate::EngineError;

pub(crate) async fn read_f32_values(output: &Tensor, device: &mut Device) -> io::Result<Vec<f32>> {
    if output.shape().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "readback requires a non-scalar tensor",
        ));
    }
    let host = output.to_host(device).await.map_err(io::Error::other)?;
    let dtype = output.dtype();
    // One policy for every floating output keeps model-sized conversions off async workers.
    crate::lifecycle::spawn_blocking_to_completion("float output readback task", move || {
        decode_f32_values(host.bytes().map_err(io::Error::other)?, dtype)
            .map_err(|error| EngineError::Device(error.to_string()))
    })
    .await
    .map_err(io::Error::other)
}

fn decode_f32_values(bytes: &[u8], dtype: Dtype) -> io::Result<Vec<f32>> {
    match dtype {
        Dtype::Bf16 => {
            if bytes.len() % 2 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BF16 output byte count is not a multiple of two",
                ));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|word| f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16))
                .collect())
        }
        Dtype::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "F32 output byte count is not a multiple of four",
                ));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|word| f32::from_le_bytes(word.try_into().expect("four-byte element")))
                .collect())
        }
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
    let bytes = host.bytes().map_err(io::Error::other)?;
    if bytes.len() % 4 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "I32 output byte count is not a multiple of four",
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| i32::from_le_bytes(word.try_into().expect("four-byte element")))
        .collect())
}
