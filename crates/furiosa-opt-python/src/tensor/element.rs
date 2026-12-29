//! The element types of tensors, by the names Python gives them.

use furiosa_opt_models::Dtype;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;
use pyo3_stub_gen::{PyStubType, TypeInfo};

/// A tensor element type, which Python names as PyTorch names its dtypes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Element(pub(crate) Dtype);

/// Every element type with its PyTorch name and its DLPack `(code, bits)`; the dtypes vLLM
/// exchanges with a platform.
const ELEMENTS: [(&str, Dtype, [u8; 2]); 12] = [
    ("bool", Dtype::Bool, [6, 8]),
    ("uint8", Dtype::U8, [1, 8]),
    ("int8", Dtype::I8, [0, 8]),
    ("int16", Dtype::I16, [0, 16]),
    ("int32", Dtype::I32, [0, 32]),
    ("int64", Dtype::I64, [0, 64]),
    ("float16", Dtype::F16, [2, 16]),
    ("bfloat16", Dtype::Bf16, [4, 16]),
    ("float32", Dtype::F32, [2, 32]),
    ("float64", Dtype::F64, [2, 64]),
    ("float8_e4m3fn", Dtype::F8E4M3, [10, 8]),
    ("float8_e5m2", Dtype::F8E5M2, [12, 8]),
];

impl Element {
    /// The element type of [`ELEMENTS`] that `matches`.
    fn find(
        matches: impl Fn(&(&str, Dtype, [u8; 2])) -> bool,
    ) -> PyResult<(&'static str, Dtype, [u8; 2])> {
        ELEMENTS
            .iter()
            .find(|element| matches(element))
            .copied()
            .ok_or_else(|| PyValueError::new_err("unsupported tensor dtype"))
    }

    pub(crate) fn name(self) -> PyResult<&'static str> {
        Self::find(|&(_, dtype, _)| dtype == self.0).map(|(name, _, _)| name)
    }

    pub(super) fn from_dlpack(code: [u8; 2]) -> PyResult<Self> {
        Self::find(|&(_, _, held)| held == code).map(|(_, dtype, _)| Self(dtype))
    }

    pub(super) fn to_dlpack(self) -> PyResult<[u8; 2]> {
        Self::find(|&(_, dtype, _)| dtype == self.0).map(|(_, _, code)| code)
    }

    /// Bytes a contiguous tensor of `shape` spans.
    pub(super) fn bytes(self, shape: &[usize]) -> PyResult<usize> {
        shape
            .iter()
            .try_fold(self.0.size(), |size, &axis| size.checked_mul(axis))
            .ok_or_else(|| PyValueError::new_err("tensor size overflows"))
    }
}

impl TryFrom<&str> for Element {
    type Error = PyErr;

    fn try_from(name: &str) -> PyResult<Self> {
        Self::find(|&(label, _, _)| label == name).map(|(_, dtype, _)| Self(dtype))
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Element {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Self::try_from(object.extract::<&str>()?)
    }
}

impl<'py> IntoPyObject<'py> for Element {
    type Target = PyString;
    type Output = Bound<'py, PyString>;

    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        Ok(PyString::new(py, self.name()?))
    }
}

impl PyStubType for Element {
    fn type_output() -> TypeInfo {
        TypeInfo::builtin("str")
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::run;

    /// Dtypes outside the supported element types are refused with `ValueError` by every way of
    /// making a host `Tensor`.
    #[test]
    fn refuses_unsupported_dtypes() {
        run(c"
for dtype in ('complex64',):
    for make in (
        lambda: Tensor([1], dtype=dtype),
        lambda: Tensor.empty([1], dtype=dtype),
        lambda: Tensor.from_dlpack(np.zeros(1, dtype=dtype)),
    ):
        try:
            make()
        except ValueError as error:
            assert str(error) == 'unsupported tensor dtype', error
        else:
            raise AssertionError(f'{dtype} must be refused')
");
    }

    /// Every NumPy dtype among the supported element types round-trips through lists, DLPack and
    /// `numpy`.
    #[test]
    fn round_trips_numpy_dtypes() {
        run(c"
for dtype in ('bool', 'uint8', 'int8', 'int16', 'int32', 'int64', 'float16', 'float32', 'float64'):
    values = np.array([0, 1, 1], dtype=dtype)
    for host in (Tensor(values.tolist(), dtype=dtype), Tensor.from_dlpack(values)):
        assert host.dtype == dtype
        np.testing.assert_array_equal(host.numpy(), values)
");
    }
}
