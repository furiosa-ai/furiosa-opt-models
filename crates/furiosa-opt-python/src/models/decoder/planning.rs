//! Thin bindings of the decoder's host checks and scheduled call boundaries.

use super::Sequence;
use crate::Error;
use furiosa_opt_models::decoder;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(validate_token_ids, module)?)?;
    Ok(())
}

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
    use super::super::{CausalLM, cache};
    use super::*;

    #[test]
    fn plans_and_checks_tokens_without_a_device() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "decoder").unwrap();
            super::super::register(&module).unwrap();
            let scope = crate::checkpoint::tests::scope(py);
            scope.set_item("decoder", module).unwrap();
            scope
                .set_item("CausalLM", py.get_type::<CausalLM>())
                .unwrap();
            scope
                .set_item("Table", py.get_type::<cache::Table>())
                .unwrap();
            py.run(c"
config = {
    'architectures': ['Qwen3ForCausalLM'], 'hidden_size': 1024,
    'intermediate_size': 3072, 'num_hidden_layers': 28, 'num_attention_heads': 16,
    'num_key_value_heads': 8, 'head_dim': 128, 'vocab_size': 151936,
    'rms_norm_eps': 1e-6, 'max_position_embeddings': 40960, 'rope_scaling': None,
    'rope_theta': 1000000, 'tie_word_embeddings': True, 'use_sliding_window': False,
    'attention_bias': False,
}
spec = CausalLM(Checkpoint({'config.json': config})).spec
(cache,) = spec.cache
block = cache.block_size
sequences = [decoder.Sequence(block, 0, [Table.Paged([0])]), decoder.Sequence(1, block, [Table.Paged([0, 1])])]
assert spec.partition(sequences) == [range(block), range(block, block + 1)]
assert spec.partition([]) == []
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
