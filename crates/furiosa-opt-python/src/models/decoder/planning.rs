//! Thin bindings of the decoder's host checks and scheduled call boundaries.

use super::{Sequence, cache};
use crate::Error;
use furiosa_opt_models::decoder;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(partition, module)?)?;
    module.add_function(wrap_pyfunction!(validate_token_ids, module)?)?;
    Ok(())
}

/// Partition scheduled sequences' flat rows into bounded calls, in input order.
/// A call separates sequences whose physical cache blocks have a read/write or write/write
/// conflict, including partial blocks. Shared committed prefixes remain in one call.
/// `rows`, `prompt_slots` and `cache` are the corresponding fields of the model's `spec`.
///
/// Raises:
///     ValueError: A row limit or cache table is invalid.
#[gen_stub_pyfunction(module = "furiosa_opt_models.decoder")]
#[pyfunction]
#[pyo3(signature = (sequences, *, rows, prompt_slots=None, cache=None))]
#[gen_stub(override_return_type(type_repr = "list[range]"))]
fn partition<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[Sequence]", imports = ("collections.abc",)))]
    sequences: Vec<PyRef<'py, Sequence>>,
    rows: usize,
    prompt_slots: Option<usize>,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[cache.Spec] | None", imports = ("collections.abc",)))]
    cache: Option<Vec<PyRef<'py, cache::Spec>>>,
) -> Result<Vec<Bound<'py, PyRange>>, Error> {
    let sequences = sequences
        .iter()
        .map(|sequence| sequence.read())
        .collect::<Result<Vec<_>, _>>()?;
    let cache = cache
        .unwrap_or_default()
        .iter()
        .map(|spec| decoder::cache::Spec::from(&**spec))
        .collect::<Vec<_>>();
    let calls = py.detach(|| decoder::partition(&sequences, rows, prompt_slots, &cache))?;
    calls
        .into_iter()
        .map(|rows| {
            let bound = |at| {
                isize::try_from(at).map_err(|_| {
                    PyOverflowError::new_err("scheduled row index exceeds Python's range")
                })
            };
            Ok(PyRange::new(py, bound(rows.start)?, bound(rows.end)?)?)
        })
        .collect()
}

/// Refuse host IDs outside `vocabulary` or the decoder's signed-I32 operand before upload.
///
/// Raises:
///     ValueError: An ID is outside the vocabulary or the I32 operand.
#[gen_stub_pyfunction(module = "furiosa_opt_models.decoder")]
#[pyfunction]
fn validate_token_ids(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
    ids: Vec<i64>,
    vocabulary: usize,
) -> Result<(), Error> {
    py.detach(|| decoder::validate_token_ids(&ids, vocabulary))
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;

    #[test]
    fn plans_and_checks_tokens_without_a_device() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "decoder").unwrap();
            super::super::register(&module).unwrap();
            let scope = PyDict::new(py);
            scope.set_item("decoder", module).unwrap();
            scope
                .set_item("Table", py.get_type::<cache::Table>())
                .unwrap();
            scope
                .set_item("Spec", py.get_type::<cache::Spec>())
                .unwrap();
            py.run(c"
cache = [Spec.Paged([0], 4, 64)]
sequences = [decoder.Sequence(4, 0, [Table.Paged([0])]), decoder.Sequence(1, 4, [Table.Paged([0, 1])])]
assert decoder.partition(sequences, rows=8, cache=cache) == [range(4), range(4, 5)]
decoder.validate_token_ids([0, 7], 8)
for ids, vocabulary in (([-1], 8), ([8], 8), ([1 << 31], 1 << 32)):
    try:
        decoder.validate_token_ids(ids, vocabulary)
    except ValueError:
        pass
    else:
        raise AssertionError(ids)
", Some(&scope), None).unwrap();
        });
    }
}
