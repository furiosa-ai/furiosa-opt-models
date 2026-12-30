//! Convert the ordered sequences in a decoder step into call ranges.

use super::Sequence;
use crate::Error;
use furiosa_opt_models::decoder;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use std::ops::Range;

/// The row ranges of the sequences in this step, using only `spec`'s limits.
pub(super) fn partition<'py>(
    py: Python<'py>,
    spec: &decoder::Spec,
    sequences: Vec<PyRef<'py, Sequence>>,
) -> Result<Vec<Bound<'py, PyRange>>, Error> {
    let sequences = sequences
        .iter()
        .map(|sequence| sequence.read())
        .collect::<Result<Vec<_>, _>>()?;
    let calls = py.detach(|| spec.partition(&sequences))?;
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
