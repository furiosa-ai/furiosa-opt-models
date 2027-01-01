//! One sequence's part of a decoder's call (`Sequence`): its appended rows, the cache entries they
//! use and the ones the call returns.

use super::cache::Table;
use super::{Adapter, optional};
use crate::Error;
use crate::tensor::{Tensor, describe};
use furiosa_opt_models::{self as models, decoder};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pymethods};
use std::num::NonZeroUsize;

/// One sequence's part of a call.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Sequence {
    /// Number of appended tokens for this sequence.
    #[pyo3(get)]
    len: usize,
    /// Positions already committed to the caches before this call.
    #[pyo3(get)]
    past: usize,
    /// The entries the sequence reads and writes of each cache of the call, in order.
    #[pyo3(get)]
    cache: Vec<Py<Table>>,
    /// The positions of this sequence's appended rows.
    #[pyo3(get)]
    position: Py<Position>,
    /// In-step attention visibility mask for this sequence's appended rows.
    #[pyo3(get)]
    mask: Py<Mask>,
    /// The appended rows the call returns.
    #[pyo3(get)]
    keep: Keep,
    /// Optional LoRA adapter this sequence runs with.
    #[pyo3(get)]
    adapter: Option<Py<Adapter>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Sequence {
    /// Append `len` tokens after the `past` positions committed before this call, on the entries
    /// `cache` names, a `Table` for each cache of the call. `position` follows the cached ones,
    /// `mask` is causal and `keep` the last row unless given.
    ///
    /// Raises:
    ///     TypeError: `adapter` is not in `device.Dram`.
    #[new]
    #[pyo3(signature = (
        len,
        past,
        cache,
        *,
        position=None,
        mask=None,
        keep=Keep::Last {},
        adapter=None,
    ))]
    fn new(
        py: Python<'_>,
        len: usize,
        past: usize,
        cache: Vec<Py<Table>>,
        position: Option<Py<Position>>,
        mask: Option<Py<Mask>>,
        keep: Keep,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Adapter[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
        adapter: Option<Py<Adapter>>,
    ) -> PyResult<Self> {
        if let Some(adapter) = &adapter {
            adapter.get().as_device()?;
        }
        let position = match position {
            Some(position) => position,
            None => Py::new(py, Position::sequential())?,
        };
        let mask = match mask {
            Some(mask) => mask,
            None => Py::new(py, Mask::causal())?,
        };
        Ok(Self {
            len,
            past,
            cache,
            position,
            mask,
            keep,
            adapter,
        })
    }

    fn __repr__(&self) -> String {
        let tables: Vec<_> = (self.cache.iter())
            .map(|table| table.get().__repr__())
            .collect();
        format!(
            "Sequence(len={}, past={}, cache=[{}], position={}, mask={}, keep={}, adapter={})",
            self.len,
            self.past,
            tables.join(", "),
            self.position.get().__repr__(),
            self.mask.get().__repr__(),
            self.keep.__repr__(),
            optional(self.adapter.as_ref().map(|_| "<Adapter>"))
        )
    }
}

impl Sequence {
    /// The default paged input of a call, composed without Python sequence or table objects.
    pub(crate) fn paged(
        len: usize,
        past: usize,
        cache: Vec<Vec<u32>>,
        keep: &Keep,
        adapter: Option<&Adapter>,
    ) -> Result<decoder::Sequence, Error> {
        Ok(decoder::Sequence {
            len: NonZeroUsize::new(len)
                .ok_or_else(|| models::Error::InvalidInput("request has no tokens".into()))?,
            past,
            cache: cache
                .into_iter()
                .map(decoder::cache::Table::Paged)
                .collect(),
            position: decoder::Position::Sequential,
            mask: decoder::Mask::Causal,
            keep: keep.into(),
            adapter: adapter.map(Adapter::as_device).transpose()?,
        })
    }

    /// This sequence as a call reads it.
    pub(super) fn read(&self) -> Result<decoder::Sequence, Error> {
        Ok(decoder::Sequence {
            len: NonZeroUsize::new(self.len)
                .ok_or_else(|| models::Error::InvalidInput("request has no tokens".into()))?,
            past: self.past,
            cache: (self.cache.iter())
                .map(|table| table.get().into())
                .collect(),
            position: self.position.get().0.clone(),
            mask: self.mask.get().0.clone(),
            keep: (&self.keep).into(),
            adapter: (self.adapter.as_ref())
                .map(|adapter| adapter.get().as_device())
                .transpose()?,
        })
    }
}

/// The positions of a sequence's appended rows.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Position(decoder::Position);

#[gen_stub_pymethods]
#[pymethods]
impl Position {
    /// Positions `past .. past + len`.
    #[staticmethod]
    fn sequential() -> Self {
        Self(decoder::Position::Sequential)
    }

    /// Explicit I32 positions `[len]` or `[sections, len]`.
    #[staticmethod]
    fn explicit(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        positions: &Tensor,
    ) -> PyResult<Self> {
        let positions = positions.as_device()?.clone();
        Ok(Self(decoder::Position::Explicit(positions)))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Position::Sequential => "Position.sequential()".to_owned(),
            decoder::Position::Explicit(rows) => format!("Position.explicit({})", describe(rows)),
            position => format!("{position:?}"),
        }
    }
}

/// In-step attention visibility mask for one sequence's appended rows.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Mask(decoder::Mask);

#[gen_stub_pymethods]
#[pymethods]
impl Mask {
    /// Standard causal visibility among appended rows.
    #[staticmethod]
    fn causal() -> Self {
        Self(decoder::Mask::Causal)
    }

    /// Bidirectional visibility across all appended rows.
    #[staticmethod]
    fn full() -> Self {
        Self(decoder::Mask::Full)
    }

    /// Causal visibility with bidirectional attention inside each `range` span.
    ///
    /// Raises:
    ///     ValueError: A span has a step other than 1, a negative bound, or ends before it starts.
    #[staticmethod]
    fn spans(
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[range]",
            imports = ("collections.abc",)
        ))]
        spans: Vec<Bound<'_, PyRange>>,
    ) -> PyResult<Self> {
        let bound = |value: isize| usize::try_from(value).ok();
        let ranges = spans
            .iter()
            .map(
                |span| match (span.step()?, bound(span.start()?), bound(span.stop()?)) {
                    (1, Some(start), Some(stop)) if start <= stop => Ok(start..stop),
                    _ => Err(PyValueError::new_err(
                        "mask spans are ranges of consecutive rows",
                    )),
                },
            )
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(decoder::Mask::Spans(ranges)))
    }

    /// Arbitrary `[len, len]` boolean or uint8 visibility matrix.
    #[staticmethod]
    fn custom(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        mask: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(decoder::Mask::Custom(mask.as_device()?.clone())))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Mask::Causal => "Mask.causal()".to_owned(),
            decoder::Mask::Full => "Mask.full()".to_owned(),
            decoder::Mask::Spans(spans) => {
                let spans: Vec<_> = spans
                    .iter()
                    .map(|span| format!("range({}, {})", span.start, span.end))
                    .collect();
                format!("Mask.spans([{}])", spans.join(", "))
            }
            decoder::Mask::Custom(mask) => format!("Mask.custom({})", describe(mask)),
            mask => format!("{mask:?}"),
        }
    }
}

/// The appended rows of a request that a call returns.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder")]
#[derive(Clone, PartialEq)]
pub(crate) enum Keep {
    /// None of them; the call only writes their keys and values.
    Nothing {},
    /// The last one.
    Last {},
    /// All of them, in position order.
    All {},
    /// Those from `start` to `stop - 1`, in position order.
    Range { start: usize, stop: usize },
}

#[gen_stub_pymethods]
#[pymethods]
impl Keep {
    fn __repr__(&self) -> String {
        match self {
            Self::Nothing {} => "Keep.Nothing()".to_owned(),
            Self::Last {} => "Keep.Last()".to_owned(),
            Self::All {} => "Keep.All()".to_owned(),
            Self::Range { start, stop } => format!("Keep.Range({start}, {stop})"),
        }
    }
}

impl From<&Keep> for decoder::Keep {
    fn from(keep: &Keep) -> Self {
        match *keep {
            Keep::Nothing {} => Self::None,
            Keep::Last {} => Self::Last,
            Keep::All {} => Self::All,
            Keep::Range { start, stop } => Self::Range(start..stop),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;

    /// Primitive paged construction preserves the mirrored Sequence defaults and every Keep form.
    #[test]
    fn paged_inputs_preserve_sequence_defaults_and_kept_rows() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "decoder").unwrap();
            super::super::register(&module).unwrap();
            let cache = PyModule::new(py, "cache").unwrap();
            super::super::cache::register(&cache).unwrap();
            module.add_submodule(&cache).unwrap();
            let scope = PyDict::new(py);
            scope.set_item("decoder", module).unwrap();
            let sequences = py.eval(c"[decoder.Sequence(3, 4, [decoder.cache.Table.Paged([0, 1])], keep=keep) for keep in (decoder.Keep.Nothing(), decoder.Keep.Last(), decoder.Keep.All(), decoder.Keep.Range(1, 3))]", Some(&scope), None).unwrap().extract::<Vec<PyRef<'_, Sequence>>>().unwrap();
            for sequence in sequences {
                let expected = sequence.read().unwrap();
                let paged = Sequence::paged(3, 4, vec![vec![0, 1]], &sequence.keep, None).unwrap();
                assert_eq!(
                    (paged.len, paged.past, paged.cache, paged.keep),
                    (expected.len, expected.past, expected.cache, expected.keep)
                );
                assert!(matches!(paged.position, decoder::Position::Sequential));
                assert!(matches!(paged.mask, decoder::Mask::Causal));
                assert!(paged.adapter.is_none());
            }
            assert!(Sequence::paged(0, 0, vec![], &Keep::Last {}, None).is_err());
        });
    }

    /// Kept rows compare by content, match as variants and print as the calls that build them.
    #[test]
    fn matches_kept_rows() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope.set_item("Keep", py.get_type::<Keep>()).unwrap();
            let code = c"
values = [Keep.Nothing(), Keep.Last(), Keep.All(), Keep.Range(1, 3), Keep.Range(1, 4)]
for index, value in enumerate(values):
    assert [value == other for other in values] == [index == at for at in range(len(values))]
    assert eval(repr(value)) == value, value
match values[3]:
    case Keep.Range(start, stop):
        assert (start, stop) == (1, 3)
    case _:
        raise AssertionError(values[3])
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }

    /// A sequence prints as the call that builds it and equals only itself.
    #[test]
    fn prints_sequences_and_compares_them_by_identity() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
table = decoder.cache.Table.Paged([0, 1])
rows = engine.Tensor.empty([2], 'int32', device=device)
sequence = decoder.Sequence(2, 3, [table])
for one, other in (
    (sequence, decoder.Sequence(2, 3, [table])),
    (decoder.Position.explicit(rows), decoder.Position.explicit(rows)),
    (decoder.Mask.custom(rows), decoder.Mask.custom(rows)),
):
    assert one == one and one != other, one
assert repr(sequence) == (
    'Sequence(len=2, past=3, cache=[Table.Paged([0, 1])], position=Position.sequential(), '
    'mask=Mask.causal(), keep=Keep.Last(), adapter=None)'
), sequence
for part in (decoder.Position.explicit, decoder.Mask.custom):
    try:
        part(engine.Tensor([1, 2]))
    except TypeError:
        pass
    else:
        raise AssertionError('a host tensor operand must be refused with TypeError')
",
        );
    }
}
