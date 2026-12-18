//! Bounded host-staged transfer of completed decoder activations.

use furiosa_opt_engine::{Submission, decoder};
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBufferSlice, bf16};
use std::{io, num::NonZeroUsize};

/// Move one completed BF16 hidden-state tensor between one-chip PP stage devices.
///
/// The bounded host-staged path is fallback when runtime exposes no supported peer transfer.
/// Passing the tracked submission makes this wait for producer completion before reading its
/// output. A caller must poison its model group if this accepted stage or either DMA fails.
pub async fn transfer_hidden_activation(
    source_device: &mut Device,
    destination_device: &mut Device,
    submission: Submission<decoder::HbmTensor>,
    max_bytes: NonZeroUsize,
) -> io::Result<decoder::HbmTensor> {
    let Submission { output, completion } = submission;
    completion.ended().await.map_err(io::Error::other)?;

    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    if source_device.topology().chips != 1 || destination_device.topology().chips != 1 {
        return Err(invalid(
            "host-staged pipeline activation transfer requires one-chip stage devices",
        ));
    }
    if output.dtype != furiosa_opt_models::tensor::memory::dtype::<bf16>()? {
        return Err(invalid("pipeline activation output must use BF16"));
    }
    if output.shape.len() != 2 || output.shape.contains(&0) {
        return Err(invalid(
            "pipeline activation output must have non-empty [rows, hidden] shape",
        ));
    }
    let bytes = output
        .shape
        .iter()
        .try_fold(size_of::<bf16>(), |bytes, dimension| {
            bytes.checked_mul(*dimension)
        })
        .ok_or_else(|| invalid("pipeline activation size overflows"))?;
    if bytes > max_bytes.get() {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "pipeline activation needs {bytes} bytes; transfer limit is {}",
                max_bytes.get()
            ),
        ));
    }
    if output.buffer.size() != bytes {
        return Err(invalid(
            "pipeline activation shape does not match its HBM buffer",
        ));
    }

    let mut host = vec![0; bytes];
    output
        .buffer
        .slice(0, ..)
        .map_err(io::Error::other)?
        .to_host(&mut source_device.pdma)
        .output(&mut host[..])
        .await
        .map_err(io::Error::other)?;

    let mut buffer = HbmBuffer::alloc(destination_device, bytes).map_err(io::Error::other)?;
    let destination = buffer.slice_mut(.., ..).map_err(io::Error::other)?;
    destination_device
        .pdma
        .to_hbm([(HostBufferSlice::from(&host[..]), destination)])
        .await
        .map_err(io::Error::other)?;
    Ok(decoder::HbmTensor {
        buffer,
        shape: output.shape,
        dtype: output.dtype,
    })
}
