//! The input of a decoder's call (`Input`): token IDs, or embeddings in their place.

use crate::tensor::Tensor;
use furiosa_opt_models::{self as models, Dtype, decoder};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// The input of a call's rows, those of each of its sequences in turn.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Input(pub(super) decoder::Input);

impl Input {
    /// The one-dimensional I32 token IDs `tensor` holds on a device.
    fn token_ids(tensor: &Tensor) -> PyResult<models::Tensor> {
        let ids = tensor.as_device()?;
        match (ids.dtype(), ids.shape()) {
            (Dtype::I32, [_]) => Ok(ids.clone()),
            _ => Err(PyValueError::new_err("tokens are one-dimensional I32 IDs")),
        }
    }

    /// The two-dimensional BF16 embedding rows `tensor` holds on a device.
    fn embedding_rows(tensor: &Tensor) -> PyResult<models::Tensor> {
        let rows = tensor.as_device()?;
        match (rows.dtype(), rows.shape()) {
            (Dtype::Bf16, [_, _]) => Ok(rows.clone()),
            _ => Err(PyValueError::new_err(
                "embeddings are two-dimensional BF16 rows",
            )),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Input {
    /// One-dimensional I32 token IDs across all appended tokens of a call, which refuses an ID
    /// outside the model's vocabulary. It knows the range of IDs copied from the host and of those a
    /// `CausalLM` returned, also after `Device.copy` joined them; it waits for any others.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs.
    #[staticmethod]
    fn ids(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        ids: &Tensor,
    ) -> PyResult<Self> {
        Self::token_ids(ids).map(decoder::Input::Ids).map(Self)
    }

    /// One-dimensional I32 token IDs, of which some rows take embeddings instead: each of
    /// `overrides` is an offset within the call's rows and the BF16 rows `[count, hidden]` that the
    /// `count` rows from it take.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs, or an override's rows are not
    ///         two-dimensional BF16 ones.
    #[staticmethod]
    fn mixed(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        ids: &Tensor,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]]", imports = ("collections.abc", "furiosa_opt_models")))]
        overrides: Vec<(usize, PyRef<'_, Tensor>)>,
    ) -> PyResult<Self> {
        let overrides = (overrides.iter())
            .map(|(offset, rows)| Ok((*offset, Self::embedding_rows(rows)?)))
            .collect::<PyResult<_>>()?;
        Ok(Self(decoder::Input::Mixed {
            ids: Self::token_ids(ids)?,
            overrides,
        }))
    }

    /// Two-dimensional BF16 embeddings `[tokens, hidden]` on the device.
    ///
    /// Raises:
    ///     ValueError: `embeddings` are not two-dimensional BF16 rows.
    #[staticmethod]
    fn embeddings(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        embeddings: &Tensor,
    ) -> PyResult<Self> {
        Self::embedding_rows(embeddings)
            .map(decoder::Input::Embeddings)
            .map(Self)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Input::Ids(ids) => format!("Input.ids({})", Tensor::describe(ids)),
            decoder::Input::Mixed { ids, overrides } => {
                let overrides: Vec<_> = overrides
                    .iter()
                    .map(|(offset, rows)| format!("({offset}, {})", Tensor::describe(rows)))
                    .collect();
                format!(
                    "Input.mixed({}, [{}])",
                    Tensor::describe(ids),
                    overrides.join(", ")
                )
            }
            decoder::Input::Embeddings(rows) => {
                format!("Input.embeddings({})", Tensor::describe(rows))
            }
            input => format!("{input:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    /// An operand of another rank or dtype raises `ValueError`, and a host tensor `TypeError`.
    #[test]
    fn takes_device_tensors_of_each_operand() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
tensor = lambda shape, dtype: engine.Tensor.empty(shape, dtype, device=device)
ids = tensor([2], 'int32')
assert repr(decoder.Input.ids(ids)) == 'Input.ids(<int32 [2]>)'
one, other = decoder.Input.ids(ids), decoder.Input.ids(ids)
assert one == one and one != other, 'equal addresses on two devices name different values'
mixed = decoder.Input.mixed(ids, [(1, tensor([1, 4], 'bfloat16'))])
assert repr(mixed) == 'Input.mixed(<int32 [2]>, [(1, <bfloat16 [1, 4]>)])', mixed
host = engine.Tensor([1, 2])
for call in (
    lambda: decoder.Input.ids(host),
    lambda: decoder.Input.embeddings(host),
    lambda: decoder.Input.mixed(ids, [(0, host)]),
):
    try:
        call()
    except TypeError:
        pass
    else:
        raise AssertionError('a host tensor operand must be refused with TypeError')
tokens = 'tokens are one-dimensional I32 IDs'
embeddings = 'embeddings are two-dimensional BF16 rows'
for take, shape, dtype, reason in (
    (decoder.Input.ids, [1, 2], 'int32', tokens),
    (decoder.Input.ids, [2], 'int64', tokens),
    (decoder.Input.embeddings, [2], 'bfloat16', embeddings),
    (decoder.Input.embeddings, [1, 2], 'float16', embeddings),
    (lambda rows: decoder.Input.mixed(ids, [(0, rows)]), [2], 'int32', embeddings),
):
    try:
        take(tensor(shape, dtype))
    except ValueError as error:
        assert str(error) == reason, (shape, dtype, error)
    else:
        raise AssertionError(f'{shape} {dtype} must be refused')
",
        );
    }
}
