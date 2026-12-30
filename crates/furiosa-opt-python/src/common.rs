//! Python-only batch composition, separate from the models crate's mirrored modules.

use crate::Error;
use crate::models::decoder::Spec;
use furiosa_opt_models::{self as models, decoder};
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use std::num::NonZeroUsize;
use std::ops::Range;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(partition_paged, module)?)?;
    Ok(())
}

/// Partition an ordered paged batch through `spec`, without Python `Sequence` or `Table` objects.
/// Each tuple holds the appended token count, cached token count and block IDs of each cache.
/// This private Python composition bridge delegates every partition rule to Rust `Spec.partition`.
///
/// Raises:
///     ValueError: A token count, row limit or cache table is invalid.
///     OverflowError: A count or block ID is outside its unsigned integer type.
#[gen_stub_pyfunction(module = "furiosa_opt_models._common")]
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
            .map(|(len, past, cache)| {
                Ok(decoder::Sequence {
                    len: NonZeroUsize::new(len).ok_or_else(|| {
                        models::Error::InvalidInput("request has no tokens".into())
                    })?,
                    past,
                    cache: cache
                        .into_iter()
                        .map(decoder::cache::Table::Paged)
                        .collect(),
                    position: decoder::Position::Sequential,
                    mask: decoder::Mask::Causal,
                    keep: decoder::Keep::Last,
                    adapter: None,
                })
            })
            .collect::<Result<Vec<_>, models::Error>>()?;
        spec.partition(&sequences)
    })?;
    ranges(py, calls)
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
