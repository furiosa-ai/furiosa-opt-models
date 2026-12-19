//! Typed host readback after frontend model completions have ended.

use std::io;

use furiosa_opt_engine::decoder::HbmTensor;
use furiosa_opt_std::prelude::Device;
use safetensors::Dtype;

pub(crate) async fn read_f32_values(
    output: &HbmTensor,
    device: &mut Device,
    rank: usize,
) -> io::Result<Vec<f32>> {
    if output.shape.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "decoder output must have at least one dimension",
        ));
    }
    let count = output
        .shape
        .iter()
        .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
        .ok_or_else(|| io::Error::other("decoder output element count overflows"))?;
    let (element_bytes, convert): (usize, fn(&[u8]) -> f32) = if output.dtype == Dtype::BF16 {
        (2, |word| {
            f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16)
        })
    } else if output.dtype == Dtype::F32 {
        (4, |word| {
            f32::from_le_bytes(word.try_into().expect("four-byte element"))
        })
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("decoder output dtype {:?} is not BF16 or F32", output.dtype),
        ));
    };
    let bytes = count
        .checked_mul(element_bytes)
        .ok_or_else(|| io::Error::other("decoder output size overflows"))?;
    if output.buffer.size() != bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "decoder output shape does not match its HBM buffer",
        ));
    }
    let mut host = vec![0; bytes];
    output
        .buffer
        .slice(rank, ..)
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .map_err(io::Error::other)?;
    Ok(host.chunks_exact(element_bytes).map(convert).collect())
}

pub(crate) async fn read_i32(
    output: &HbmTensor,
    device: &mut Device,
    rank: usize,
) -> io::Result<Vec<i32>> {
    if output.dtype != Dtype::I32 || output.shape.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "decoder output is not a one-dimensional I32 tensor",
        ));
    }
    let count = output.shape[0];
    let bytes = count
        .checked_mul(size_of::<i32>())
        .ok_or_else(|| io::Error::other("decoder output size overflow"))?;
    if output.buffer.size() != bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "decoder output shape does not match its HBM buffer",
        ));
    }
    let mut host = vec![0; bytes];
    output
        .buffer
        .slice(rank, ..)
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .map_err(io::Error::other)?;
    Ok(host
        .chunks_exact(size_of::<i32>())
        .map(|word| i32::from_le_bytes(word.try_into().expect("four-byte chunk")))
        .collect())
}
