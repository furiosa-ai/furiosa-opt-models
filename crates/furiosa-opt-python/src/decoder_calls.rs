//! Compose decoder calls from framework batch data using the models crate's public interface.

use crate::Error;
use crate::models::Adapter;
use crate::models::decoder::{self as binding, Cache, Keep, Metadata, Sequence, Spec};
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::{self as models, decoder};
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use std::ops::Range;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(partition_paged, module)?)?;
    module.add_function(wrap_pyfunction!(upload_token_ids, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_paged, module)?)?;
    Ok(())
}

/// Partition an ordered paged batch through `spec`, without Python `Sequence` or `Table` objects.
/// Each tuple holds the appended token count, cached token count and block IDs of each cache.
/// This Python composition bridge delegates every partition rule to Rust `Spec.partition`.
///
/// Raises:
///     ValueError: A token count, row limit or cache table is invalid.
///     OverflowError: A count or block ID is outside its unsigned integer type.
#[gen_stub_pyfunction(module = "furiosa_opt_models.decoder_calls")]
#[pyfunction]
#[gen_stub(override_return_type(type_repr = "list[range]"))]
fn partition_paged<'py>(
    py: Python<'py>,
    spec: &Spec,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, collections.abc.Sequence[collections.abc.Sequence[int]]]]", imports = ("collections.abc",)))]
    sequences: Vec<(usize, usize, Vec<Vec<u32>>)>,
) -> Result<Vec<Bound<'py, PyRange>>, Error> {
    let spec = &spec.0;
    let calls = py.detach(|| {
        let sequences = sequences
            .into_iter()
            .map(|(len, past, cache)| Sequence::paged(len, past, cache, &Keep::Last {}, None))
            .collect::<Result<Vec<_>, Error>>()?;
        spec.partition(&sequences).map_err(Error::from)
    })?;
    ranges(py, calls)
}

/// Validate `ids`, form their I32 tensor and upload it to `device` in one binding call.
/// Returns once the transfer is submitted, using the same lifetime and completion path as
/// `Tensor.to_device`.
///
/// Raises:
///     ValueError: An ID is outside the vocabulary or signed-I32 operand.
///     RuntimeError: The device refuses the transfer.
#[gen_stub_pyfunction(module = "furiosa_opt_models.decoder_calls")]
#[pyfunction]
#[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
fn upload_token_ids(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
    ids: Vec<i64>,
    vocabulary: usize,
    device: &Device,
) -> Result<Py<PyAny>, Error> {
    let tensor = py.detach(|| token_ids(ids, vocabulary))?;
    tensor.to_device(py, device, None).map_err(Into::into)
}

/// Pack and place a paged call in one binding call, ready for the existing `model.forward`.
/// Each tuple holds token count, cached count, each cache's block IDs, kept rows and an optional
/// adapter. The caller supplies their order and Keep choices; host packing runs without the GIL,
/// and placement submits the existing metadata transfer without waiting for its completion.
///
/// Raises:
///     TypeError: The model or an adapter is not in device.Dram.
///     ValueError: The sequences or caches do not fit the model.
///     RuntimeError: The device refuses the metadata transfer.
#[gen_stub_pyfunction(module = "furiosa_opt_models.decoder_calls")]
#[pyfunction]
#[gen_stub(override_return_type(type_repr = "decoder.Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models", "furiosa_opt_models.decoder")))]
fn prepare_paged(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "furiosa_opt_models.Decoder[furiosa_opt_models.device.Dram] | furiosa_opt_models.CausalLM[furiosa_opt_models.device.Dram] | furiosa_opt_models.Classifier[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    model: &Bound<'_, PyAny>,
    device: &Device,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, collections.abc.Sequence[collections.abc.Sequence[int]], decoder.Keep, furiosa_opt_models.Adapter[furiosa_opt_models.device.Dram] | None]]", imports = ("collections.abc", "furiosa_opt_models", "furiosa_opt_models.decoder")))]
    sequences: Vec<(usize, usize, Vec<Vec<u32>>, Py<Keep>, Option<Py<Adapter>>)>,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc", "furiosa_opt_models.decoder")))]
    caches: Vec<PyRef<'_, Cache>>,
) -> Result<Metadata, Error> {
    let sequences = sequences
        .into_iter()
        .map(|(len, past, cache, keep, adapter)| {
            Sequence::paged(len, past, cache, keep.get(), adapter.as_ref().map(Py::get))
        })
        .collect::<Result<Vec<_>, _>>()?;
    binding::prepare_paged(py, model, device, &sequences, &caches)
}

/// Convert flat Rust row ranges to Python ranges for either partition interface.
pub(crate) fn ranges<'py>(
    py: Python<'py>,
    calls: Vec<Range<usize>>,
) -> Result<Vec<Bound<'py, PyRange>>, Error> {
    calls
        .into_iter()
        .map(|rows| {
            let bound = |at| {
                isize::try_from(at)
                    .map_err(|_| PyOverflowError::new_err("step row index exceeds Python's range"))
            };
            Ok(PyRange::new(py, bound(rows.start)?, bound(rows.end)?)?)
        })
        .collect()
}

fn token_ids(ids: Vec<i64>, vocabulary: usize) -> Result<Tensor, Error> {
    decoder::validate_token_ids(&ids, vocabulary)?;
    let count = ids.len();
    let bytes: Vec<_> = ids
        .into_iter()
        .flat_map(|id| (id as i32).to_ne_bytes())
        .collect();
    Ok(Tensor::from_host_buffer(
        bytes.into(),
        vec![count],
        models::Dtype::I32,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Token packing checks the IDs before forming their signed-I32 operand, without a device.
    #[test]
    fn packs_checked_token_ids_as_i32() {
        Python::initialize();
        Python::attach(|py| {
            for ids in [vec![], vec![0, 1, i32::MAX as i64]] {
                let tensor = token_ids(ids.clone(), i32::MAX as usize + 1).unwrap();
                let bytes: Vec<_> = ids
                    .iter()
                    .flat_map(|&id| (id as i32).to_ne_bytes())
                    .collect();
                assert_eq!(tensor.read_host_bytes(py).unwrap(), bytes);
                let (_, shape, dtype) = tensor.as_host().unwrap();
                assert_eq!(shape, [ids.len()]);
                assert_eq!(dtype, models::Dtype::I32);
            }
            for (ids, vocabulary) in [
                (vec![-1], 8),
                (vec![8], 8),
                (vec![i32::MAX as i64 + 1], usize::MAX),
            ] {
                let error = PyErr::from(token_ids(ids, vocabulary).err().unwrap());
                assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            }
        });
    }

    /// The fused upload retains the normal submitted tensor through a later input and readback.
    #[test]
    fn uploads_checked_ids_through_the_existing_transfer() {
        crate::tensor::tests::run_on_device(
            c"
for ids, vocabulary in (([], 8), ([0, 1, 7], 8), ([2147483647], 2147483648)):
    tensor = engine.decoder_calls.upload_token_ids(ids, vocabulary, device)
    assert tensor.shape == [len(ids)] and tensor.dtype == 'int32'
    _ = engine.decoder.Input.ids(tensor)
    assert tensor.to_host(device).numpy().tolist() == ids
for ids, vocabulary in (([-1], 8), ([8], 8), ([2147483648], 4294967296)):
    before = device.available
    try:
        engine.decoder_calls.upload_token_ids(ids, vocabulary, device)
    except ValueError:
        assert device.available == before
    else:
        raise AssertionError(ids)
",
        );
    }
}
