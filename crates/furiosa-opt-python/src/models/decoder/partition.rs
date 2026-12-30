//! Convert the ordered sequences in a decoder step into call ranges.

use super::Sequence;
use crate::Error;
use furiosa_opt_models::decoder;
use pyo3::exceptions::PyOverflowError;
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

#[cfg(test)]
mod tests {
    use super::super::{CausalLM, cache};
    use super::*;

    #[test]
    fn partitions_step_sequences_without_a_device() {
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
", Some(&scope), None).unwrap();
        });
    }
}
