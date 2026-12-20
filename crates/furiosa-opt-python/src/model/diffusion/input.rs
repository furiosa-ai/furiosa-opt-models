//! Shared mechanical HostTensor parsing at the diffusion request boundary.

use crate::tensor::HostTensor;
use furiosa_opt_models::tensor::memory::Dtype;
use pyo3::{exceptions::PyValueError, prelude::*};

pub(super) fn tensor_shape<const N: usize>(
    tensor: &HostTensor,
    dtype: Dtype,
    name: &str,
) -> PyResult<[usize; N]> {
    let bytes = tensor
        .shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    if tensor.dtype != dtype || bytes != Some(tensor.buffer.len()) {
        return Err(PyValueError::new_err(format!(
            "{name} must hold contiguous {dtype:?} values"
        )));
    }
    tensor
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} dimensions")))
}

pub(super) fn floats(host: &HostTensor) -> PyResult<Vec<f32>> {
    if host.dtype != Dtype::F32 {
        return Err(PyValueError::new_err(
            "diffusion inputs must be host float32",
        ));
    }
    Ok(host
        .buffer
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}
