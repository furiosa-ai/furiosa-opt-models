//! Convert the ordered sequences in a decoder step into call ranges.

use super::Sequence;
use crate::Error;
use furiosa_opt_models::decoder;
use pyo3::prelude::*;
use pyo3::types::PyRange;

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
    crate::decoder_calls::ranges(py, calls)
}
