//! The K-EXAONE class a load of a K-EXAONE checkpoint returns: `ForCausalLM`, a `Decoder` whose
//! calls return the greedy token of each kept row.

use super::{Constructor, Decoder};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::gen_stub_pyclass;

/// Adds the K-EXAONE class to `module`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ForCausalLM>()
}

/// The K-EXAONE class by name, as the constructor of its objects.
pub(super) const CLASSES: &[(&str, Constructor)] =
    &[("ForCausalLM", Decoder::object::<ForCausalLM>)];

/// HF `ExaoneMoEForCausalLM`, loaded on a device: the four-chip greedy decoder.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Decoder, module = "engine.exaone_moe")]
#[derive(Default)]
pub(super) struct ForCausalLM;
