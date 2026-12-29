//! Nested Python lists of numbers as the values of a tensor.

use super::Element;
use furiosa_opt_models::Dtype;
use half::bf16;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyTuple};

/// The little-endian values of nested lists or tuples, whose nesting is their shape.
pub(super) struct Listed {
    pub(super) bytes: Vec<u8>,
    pub(super) shape: Vec<usize>,
    pub(super) dtype: Dtype,
}

impl Listed {
    /// Reads `values` as `dtype`, by default int32 when every value is an integer and float32
    /// otherwise.
    pub(super) fn read(values: &Bound<'_, PyAny>, dtype: Option<Element>) -> PyResult<Self> {
        let (mut shape, mut leaves) = (Vec::new(), Vec::new());
        walk(values, 0, &mut shape, &mut leaves)?;
        let dtype = match dtype {
            Some(Element(dtype)) => dtype,
            None if leaves.iter().all(|leaf| leaf.is_instance_of::<PyInt>()) => Dtype::I32,
            None => Dtype::F32,
        };
        let range = |_| PyValueError::new_err("value does not fit the tensor dtype");
        let bytes = leaves
            .iter()
            .map(|leaf| {
                let integer = || leaf.extract::<i64>();
                Ok(match dtype {
                    Dtype::Bool => vec![u8::from(leaf.extract::<bool>()?)],
                    Dtype::U8 => vec![u8::try_from(integer()?).map_err(range)?],
                    Dtype::I8 => i8::try_from(integer()?)
                        .map_err(range)?
                        .to_le_bytes()
                        .to_vec(),
                    Dtype::I16 => i16::try_from(integer()?)
                        .map_err(range)?
                        .to_le_bytes()
                        .to_vec(),
                    Dtype::I32 => i32::try_from(integer()?)
                        .map_err(range)?
                        .to_le_bytes()
                        .to_vec(),
                    Dtype::I64 => integer()?.to_le_bytes().to_vec(),
                    Dtype::F16 => half::f16::from_f64(leaf.extract()?).to_le_bytes().to_vec(),
                    Dtype::Bf16 => bf16::from_f64(leaf.extract()?).to_le_bytes().to_vec(),
                    Dtype::F32 => (leaf.extract::<f64>()? as f32).to_le_bytes().to_vec(),
                    Dtype::F64 => leaf.extract::<f64>()?.to_le_bytes().to_vec(),
                    _ => return Err(PyValueError::new_err("use from_dlpack for this dtype")),
                })
            })
            .collect::<PyResult<Vec<_>>>()?
            .concat();
        Ok(Self {
            bytes,
            shape,
            dtype,
        })
    }
}

/// Collects the numbers of `value` into `leaves` in order and the lengths of its nesting into
/// `shape`, refusing lists of unequal lengths at one `depth`.
fn walk<'py>(
    value: &Bound<'py, PyAny>,
    depth: usize,
    shape: &mut Vec<usize>,
    leaves: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<()> {
    let items = match value.cast::<PyList>() {
        Ok(list) => list.iter().collect::<Vec<_>>(),
        Err(_) => match value.cast::<PyTuple>() {
            Ok(tuple) => tuple.iter().collect(),
            Err(_) if depth == shape.len() => {
                leaves.push(value.clone());
                return Ok(());
            }
            Err(_) => return Err(PyValueError::new_err("values must not be ragged")),
        },
    };
    if depth == shape.len() && leaves.is_empty() {
        shape.push(items.len());
    } else if shape.get(depth) != Some(&items.len()) {
        return Err(PyValueError::new_err("values must not be ragged"));
    }
    items
        .iter()
        .try_for_each(|item| walk(item, depth + 1, shape, leaves))
}

#[cfg(test)]
mod tests {
    use super::super::tests::run;

    /// Nested lists take their shape from the nesting; integers default to int32, other numbers
    /// to float32, and bfloat16 snapshots read as float32.
    #[test]
    fn infers_list_shape_and_dtype() {
        run(c"
listed = Tensor([[1, 2, 3], (4, 5, 6)])
assert listed.shape == [2, 3] and listed.dtype == 'int32'
np.testing.assert_array_equal(listed.numpy(), [[1, 2, 3], [4, 5, 6]])
assert Tensor([1, 2.5]).dtype == 'float32'
halves = Tensor([1.0, -2.0], dtype='bfloat16').numpy()
assert halves.dtype == np.float32
np.testing.assert_array_equal(halves, [1.0, -2.0])
");
    }

    /// Ragged nesting, values outside the dtype and a dtype a list cannot spell are refused with
    /// `ValueError`, each with its reason.
    #[test]
    fn refuses_ragged_and_overflowing_lists() {
        run(c"
ragged, wide, dlpack = (
    'values must not be ragged',
    'value does not fit the tensor dtype',
    'use from_dlpack for this dtype',
)
for values, dtype, reason in (
    ([[1], [2, 3]], 'int32', ragged),
    ([[1], 2], 'int32', ragged),
    ([2**31], 'int32', wide),
    ([256], 'uint8', wide),
    ([128], 'int8', wide),
    ([2**15], 'int16', wide),
    ([1.0], 'float8_e4m3fn', dlpack),
    ([1.0], 'float8_e5m2', dlpack),
):
    try:
        Tensor(values, dtype=dtype)
    except ValueError as error:
        assert str(error) == reason, (values, dtype, error)
    else:
        raise AssertionError(f'{values} as {dtype} must be refused')
for values, dtype in (([255], 'uint8'), ([-128], 'int8'), ([2**15 - 1], 'int16')):
    assert Tensor(values, dtype=dtype).numpy().tolist() == values
");
    }
}
