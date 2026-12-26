//! Host tensor packing and float conversion for checkpoint leaves.
//!
//! - A checkpoint stores a leaf's values over the axes its element mapping names, in the order it
//!   first names them, each whole; a stored dimension may hold a run of them.
//! - A chip mapping naming one of them splits it, a share a chip; one naming none replicates every
//!   value on every chip.

use std::borrow::Cow;

use furiosa_opt_std::prelude::{
    AxisTerm, HostTensor, Index, M, Mapping, MappingExt, MaterializableScalar, Pair, m,
};
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;
use safetensors::tensor::TensorView;

use super::{Checkpoint, LoadError, Loader};
use crate::tensor::{Dtype, Source, dtype};

const CHUNK_BYTES: usize = 1 << 20;

#[derive(Clone, Copy)]
struct Run {
    dst: usize,
    src: usize,
    len: usize,
}

impl Checkpoint {
    /// The bytes of the float tensor `view` of `name` as BF16: its own, or its FP32 values rounded
    /// as a leaf converts them.
    pub(crate) fn bf16<'v>(
        view: &'v TensorView<'_>,
        name: &str,
    ) -> Result<Cow<'v, [u8]>, LoadError> {
        Self::admit_bf16(view.dtype(), name)?;
        Ok(match view.dtype() {
            Dtype::F32 => {
                let src = view.data();
                let mut bytes = vec![0; src.len() / Dtype::F32.size() * Dtype::BF16.size()];
                let chunk = (CHUNK_BYTES / Dtype::BF16.size()).max(1);
                bytes
                    .par_chunks_mut(chunk * Dtype::BF16.size())
                    .zip(src.par_chunks(chunk * Dtype::F32.size()))
                    .for_each(|(dst, src)| convert(dst, src, Dtype::F32, Dtype::BF16));
                Cow::Owned(bytes)
            }
            _ => Cow::Borrowed(view.data()),
        })
    }

    /// Validates that `dtype` converts to BF16 as [`Self::bf16`] does: BF16 itself, or FP32.
    pub(crate) fn admit_bf16(dtype: Dtype, name: &str) -> Result<(), LoadError> {
        match dtype {
            Dtype::BF16 | Dtype::F32 => Ok(()),
            dtype => Err(LoadError::InvalidData {
                name: name.into(),
                reason: format!("stored as {dtype:?}, the leaf holds BF16"),
            }),
        }
    }

    /// Prepares an owned host tensor laid out as `E` from the tensor or config at `loader`'s
    /// current position, without touching a device.
    pub(crate) fn host<D: MaterializableScalar, S: M, E: M>(
        &self,
        loader: &mut Loader<'_>,
    ) -> Result<HostTensor<D, E>, LoadError> {
        if let Some(key) = loader.config_key().map(str::to_owned) {
            let (name, value) = loader.config_number(&key)?;
            return Self::config_host::<D, S, E>(value, &name);
        }
        let (name, view) = loader.tensor()?;
        Self::value::<D, S, E>(&view, &name)
    }

    /// Validates the header at `loader`'s current position without copying bytes and returns a
    /// lazy [`Source`] that packs into `m![{ C }, { S }]` when materialized in Stage 2.
    pub(crate) fn source<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &self,
        loader: &mut Loader<'_>,
    ) -> Result<Source<D, C, S>, LoadError> {
        if let Some(key) = loader.config_key().map(str::to_owned) {
            let (name, value) = loader.config_number(&key)?;
            let shape: Vec<usize> = Self::stored_axes(&S::to_value())
                .iter()
                .map(|axis| axis.size)
                .collect();
            Self::admit::<D, S, m![{ C }, { S }]>(Dtype::F32, &shape, &name)?;
            return Ok(Source::new(move || {
                Self::config_host::<D, S, m![{ C }, { S }]>(value, &name)
            }));
        }
        let (name, (dtype, shape)) = loader.header()?;
        Self::admit::<D, S, m![{ C }, { S }]>(dtype, shape, &name)?;
        let stored = self.tensor(&name).expect("header found this tensor");
        Ok(Source::new(move || {
            let view = stored.view(&name);
            Self::value::<D, S, m![{ C }, { S }]>(&view, &name)
        }))
    }

    /// Validates the leaf at `loader`'s position against `E` without reading tensor values.
    pub(crate) fn check<D: MaterializableScalar, S: M, E: M>(
        &self,
        loader: &mut Loader<'_>,
    ) -> Result<(), LoadError> {
        if loader.config_key().is_some() {
            return self.host::<D, S, E>(loader).map(drop);
        }
        let (name, (dtype, shape)) = loader.header()?;
        Self::admit::<D, S, E>(dtype, shape, &name).map(drop)
    }

    fn config_host<D: MaterializableScalar, S: M, E: M>(
        value: f64,
        name: &str,
    ) -> Result<HostTensor<D, E>, LoadError> {
        let shape: Vec<usize> = Self::stored_axes(&S::to_value())
            .iter()
            .map(|axis| axis.size)
            .collect();
        let data = (value as f32).to_le_bytes().repeat(shape.iter().product());
        let view = TensorView::new(Dtype::F32, shape, &data).expect("one value per element");
        Self::value::<D, S, E>(&view, name)
    }

    /// Validates that `shape` and `from` match a leaf of scalar `D`, element mapping `S`, and
    /// host layout `E`, returning the target storage [`Dtype`].
    pub(crate) fn admit<D: MaterializableScalar, S: M, E: M>(
        from: Dtype,
        shape: &[usize],
        name: &str,
    ) -> Result<Dtype, LoadError> {
        let invalid = |reason: String| LoadError::InvalidData {
            name: name.into(),
            reason,
        };
        let stored = Self::stored_axes(&S::to_value());
        let leaf: Vec<usize> = stored.iter().map(|axis| axis.size).collect();
        let one = |shape: &[usize]| shape.len() <= 1 && shape.iter().product::<usize>() == 1;
        let runs = || {
            let mut sizes = leaf.iter();
            shape.iter().all(|&dimension| {
                let mut run = 1;
                while run < dimension {
                    match sizes.next() {
                        Some(size) => run *= size,
                        None => return false,
                    }
                }
                run == dimension
            }) && sizes.next().is_none()
        };
        if !runs() && !(one(shape) && one(&leaf)) {
            return Err(invalid(format!("shape {shape:?}, the leaf holds {leaf:?}")));
        }
        let held = E::to_value().axes();
        let whole = |axis: &AxisTerm| {
            let mut pieces: Vec<_> = held.iter().filter(|h| h.symbol == axis.symbol).collect();
            pieces.sort_by_key(|piece| piece.stride);
            let tiled = pieces.iter().try_fold(1, |covered, piece| {
                (piece.stride == covered).then_some(covered * piece.modulo)
            });
            tiled == Some(axis.size)
        };
        if let Some(axis) = stored.iter().find(|axis| !whole(axis)) {
            return Err(LoadError::Unsupported {
                name: name.into(),
                reason: format!("the leaf holds part of the axis {}", axis.symbol),
            });
        }
        let to = dtype::<D>().map_err(|error| LoadError::Unsupported {
            name: name.into(),
            reason: error.to_string(),
        })?;
        let float = |dtype| matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16);
        match from == to || (float(from) && float(to)) {
            true => Ok(to),
            false => Err(invalid(format!(
                "stored as {from:?}, the leaf holds {to:?}"
            ))),
        }
    }

    /// Converts and packs `view` into host layout `E`, zero-filling padding cells.
    pub(crate) fn value<D: MaterializableScalar, S: M, E: M>(
        view: &TensorView<'_>,
        name: &str,
    ) -> Result<HostTensor<D, E>, LoadError> {
        let to = Self::admit::<D, S, E>(view.dtype(), view.shape(), name)?;
        let from = view.dtype();
        let src = view.data();
        let width = to.size();
        let (stored, layout) = (Self::stored_axes(&S::to_value()), E::to_value());
        let total = layout.size();
        let image = if total == 0 {
            Vec::new()
        } else {
            let mut image = vec![0; total * width];
            let from_width = from.size();
            let chunk = (CHUNK_BYTES / width).max(1);
            let ordered = Mapping::from_terms(stored.iter().map(|axis| axis.to_term()));
            if layout.normalize() == ordered.normalize() {
                image
                    .par_chunks_mut(chunk * width)
                    .zip(src.par_chunks(chunk * from_width))
                    .for_each(|(dst, src)| convert(dst, src, from, to));
            } else {
                let iter = layout.iter(&stored, &Index::new(), true);
                image
                    .par_chunks_mut(chunk * width)
                    .enumerate()
                    .for_each(|(index, slice)| {
                        let start = index * chunk;
                        let count = slice.len() / width;
                        let mut run: Option<Run> = None;
                        let flush = |dst: &mut [u8], run: Run| {
                            convert(
                                &mut dst[run.dst * width..][..run.len * width],
                                &src[run.src * from_width..][..run.len * from_width],
                                from,
                                to,
                            );
                        };
                        for (cell, at) in iter.range(start, start + count).enumerate() {
                            match (at, run) {
                                (Some(off), Some(prev)) if off == prev.src + prev.len => {
                                    run = Some(Run {
                                        len: prev.len + 1,
                                        ..prev
                                    });
                                }
                                (Some(off), Some(prev)) => {
                                    flush(slice, prev);
                                    run = Some(Run {
                                        dst: cell,
                                        src: off,
                                        len: 1,
                                    });
                                }
                                (Some(off), None) => {
                                    run = Some(Run {
                                        dst: cell,
                                        src: off,
                                        len: 1,
                                    });
                                }
                                (None, Some(prev)) => {
                                    flush(slice, prev);
                                    run = None;
                                }
                                (None, None) => {}
                            }
                        }
                        if let Some(prev) = run {
                            flush(slice, prev);
                        }
                    });
            }
            image
        };
        HostTensor::try_from(HostBuffer::from_vec(image)).map_err(|error| LoadError::InvalidData {
            name: name.into(),
            reason: error.to_string(),
        })
    }

    /// The values of `view` as FP32, when it stores FP32, BF16, or F16 values.
    pub(crate) fn floats(view: &TensorView<'_>) -> Option<Vec<f32>> {
        let data = view.data();
        match view.dtype() {
            Dtype::F32 => Some(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
            ),
            Dtype::BF16 => Some(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| half::bf16::from_le_bytes(b).to_f32())
                    .collect(),
            ),
            Dtype::F16 => Some(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| half::f16::from_le_bytes(b).to_f32())
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Whether chip mapping `C` names an axis stored by element mapping `S`.
    pub(crate) fn splits<C: M, S: M>() -> bool {
        let chips = C::to_value().idents();
        Self::stored_axes(&S::to_value())
            .iter()
            .any(|axis| chips.contains(&axis.symbol))
    }

    /// The axes a checkpoint stores for `element`, outermost first, each whole.
    pub(super) fn stored_axes(element: &Mapping) -> Vec<AxisTerm> {
        let mut axes: Vec<AxisTerm> = Vec::new();
        let mut pending = vec![element];
        while let Some(mapping) = pending.pop() {
            match mapping {
                Mapping::Symbol { symbol, size }
                    if axes.iter().all(|axis| axis.symbol != *symbol) =>
                {
                    axes.push(AxisTerm {
                        symbol: *symbol,
                        size: *size,
                        stride: 1,
                        modulo: *size,
                    });
                }
                Mapping::Stride { inner, .. }
                | Mapping::Modulo { inner, .. }
                | Mapping::Resize { inner, .. }
                | Mapping::Padding { inner, .. } => pending.push(&**inner),
                Mapping::Pair { left, right } => pending.extend([&**right, &**left]),
                Mapping::Symbol { .. } | Mapping::Broadcast { .. } => {}
            }
        }
        axes
    }
}

pub(crate) fn convert(dst: &mut [u8], src: &[u8], from: Dtype, to: Dtype) {
    debug_assert_eq!(dst.len() % to.size(), 0);
    debug_assert_eq!(src.len() % from.size(), 0);
    debug_assert_eq!(dst.len() / to.size(), src.len() / from.size());
    if from == to {
        dst.copy_from_slice(src);
        return;
    }
    match (from, to) {
        (Dtype::F32, Dtype::BF16) => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                *out = half::bf16::from_f32(f32::from_le_bytes(inp)).to_le_bytes();
            }
        }
        (Dtype::F32, Dtype::F16) => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                *out = half::f16::from_f32(f32::from_le_bytes(inp)).to_le_bytes();
            }
        }
        (Dtype::BF16, Dtype::F32) => {
            for (out, &inp) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                *out = half::bf16::from_le_bytes(inp).to_f32().to_le_bytes();
            }
        }
        (Dtype::F16, Dtype::F32) => {
            for (out, &inp) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                *out = half::f16::from_le_bytes(inp).to_f32().to_le_bytes();
            }
        }
        (Dtype::BF16, Dtype::F16) => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                *out = half::f16::from_f32(half::bf16::from_le_bytes(inp).to_f32()).to_le_bytes();
            }
        }
        (Dtype::F16, Dtype::BF16) => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                *out = half::bf16::from_f32(half::f16::from_le_bytes(inp).to_f32()).to_le_bytes();
            }
        }
        _ => unreachable!("`admit` converts only float dtypes"),
    }
}
