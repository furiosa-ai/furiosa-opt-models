//! Host tensor packing and float conversion for checkpoint leaves.
//!
//! - A checkpoint stores a leaf's values over the axes its element mapping names, in the order it
//!   first names them, each whole; a stored dimension may hold a run of them.
//! - A chip mapping naming one of them splits it, a share a chip; one naming none replicates every
//!   value on every chip.
//! - A stack's leaf stores each layer under its own name, so it packs one layer at a time.

use std::borrow::Cow;
use std::sync::Arc;

use furiosa_opt_std::prelude::{
    AxisTerm, HostTensor, Index, M, Mapping, MappingExt, MaterializableScalar,
};
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use crate::Error;
use crate::checkpoint::transfer::{Source, depth, layer};
use crate::checkpoint::{Checkpoint, Load, Loader, Reader, View};
use crate::tensor::{Dtype, TensorView, dtype};

const CHUNK_BYTES: usize = 1 << 20;

#[derive(Clone, Copy)]
struct Run {
    dst: usize,
    src: usize,
    len: usize,
}

/// Validates the tensor or config at `loader`'s current name, or that of each layer of a
/// stack, and captures lazy readers, resolving tied leaves through `loader`'s tie table.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Load
    for Source<D, Chip, Element>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.leaf_source(|l| {
                let element = layer::<Element>();
                let layout = Chip::to_value().pair(element.clone());
                let layers = l.layers(depth::<Element>(), |l| {
                    l.source().image::<D>(l, element.clone(), layout.clone())
                })?;
                Ok(Self::new(layers))
            })
        })
    }
}

/// An update leaf: `Some(Source)` when present in the delta checkpoint, `None` when absent.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Load
    for Option<Source<D, Chip, Element>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| l.optional(Source::<D, Chip, Element>::load))
    }
}

impl View<'_> {
    /// Validates the tensor or config at `loader`'s current position without copying bytes and
    /// returns the reader that packs it into host layout `E` when a transfer runs it.
    pub(crate) fn host<D: MaterializableScalar, S: M + 'static, E: M + 'static>(
        &self,
        loader: &mut Loader<'_>,
    ) -> Result<Reader<HostTensor<D, E>>, Error> {
        let name = loader.name();
        let image = self.image::<D>(loader, S::to_value(), E::to_value())?;
        Ok(Arc::new(move || Checkpoint::typed(image()?, &name)))
    }

    /// [`Self::host`] of a leaf of `element` in `layout`, which are known only at run time.
    fn image<D: MaterializableScalar>(
        &self,
        loader: &mut Loader<'_>,
        element: Mapping,
        layout: Mapping,
    ) -> Result<Reader<HostBuffer>, Error> {
        if let Some(key) = loader.config_key().map(str::to_owned) {
            let (name, value) = loader.config_number(&key)?;
            let shape: Vec<usize> = Checkpoint::stored_axes(&element)
                .iter()
                .map(|axis| axis.size)
                .collect();
            Checkpoint::admit_layout::<D>(Dtype::F32, &shape, &name, &element, &layout)?;
            return Ok(Arc::new(move || {
                let data = (value as f32).to_le_bytes().repeat(shape.iter().product());
                let view = TensorView::new(Dtype::F32, shape.clone(), &data)
                    .expect("one value per element");
                Checkpoint::pack::<D>(&view, &name, &element, &layout)
            }));
        }
        let (name, (dtype, shape)) = loader.header()?;
        Checkpoint::admit_layout::<D>(dtype, shape, &name, &element, &layout)?;
        let stored = loader.stored(&name);
        Ok(Arc::new(move || {
            Checkpoint::pack::<D>(&stored.view(), &name, &element, &layout)
        }))
    }
}

/// The cells of `host` in `layout`, whose padding is zero; an axis `layout` alone names repeats
/// them.
pub(super) fn lay_out<D: MaterializableScalar, E: M>(
    host: HostTensor<D, E>,
    layout: &Mapping,
) -> HostBuffer {
    let from = E::to_value();
    if from.size() == layout.size() && from.normalize() == layout.normalize() {
        return host.into_buffer();
    }
    let axes = Checkpoint::stored_axes(&from);
    let dense = Mapping::from_terms(axes.iter().map(|axis| axis.to_term()));
    // Where `host` holds each element of the dense axes, unless it lies there itself.
    let cells = (from.normalize() != dense.normalize()).then(|| {
        let mut cells = vec![u32::MAX; dense.size()];
        for (cell, at) in from.iter(&axes, &Index::new(), true).enumerate() {
            if let Some(at) = at {
                cells[at] = u32::try_from(cell).expect("a layer of fewer than 2^32 cells");
            }
        }
        cells
    });
    let src = host.into_buffer();
    let src: &[u8] = &src;
    let mut dst = vec![0; D::size_in_bytes_from_length(layout.size())];
    // An even count of cells, so that no byte of a 4-bit scalar straddles two chunks.
    let chunk = CHUNK_BYTES;
    let iter = layout.iter(&axes, &Index::new(), true);
    dst.par_chunks_mut(D::size_in_bytes_from_length(chunk))
        .enumerate()
        .for_each(|(index, slice)| {
            let (start, count) = (index * chunk, D::length_from_bytes(slice.len()));
            for (cell, at) in iter.range(start, start + count).enumerate() {
                if let Some(at) = at {
                    let at = cells.as_ref().map_or(at, |cells| cells[at] as usize);
                    D::store(slice, cell, D::load(src, at));
                }
            }
        });
    HostBuffer::from_vec(dst)
}

impl Checkpoint {
    /// The bytes of the float tensor `view` of `name` as BF16: its own, or its FP32 values rounded
    /// as a leaf converts them.
    pub(crate) fn bf16<'v>(view: &'v TensorView<'_>, name: &str) -> Result<Cow<'v, [u8]>, Error> {
        Self::admit_bf16(view.dtype(), name)?;
        Ok(match view.dtype() {
            Dtype::F32 => {
                let src = view.data();
                let mut bytes = vec![0; src.len() / Dtype::F32.size() * Dtype::Bf16.size()];
                let chunk = (CHUNK_BYTES / Dtype::Bf16.size()).max(1);
                bytes
                    .par_chunks_mut(chunk * Dtype::Bf16.size())
                    .zip(src.par_chunks(chunk * Dtype::F32.size()))
                    .for_each(|(dst, src)| convert(dst, src, Dtype::F32, Dtype::Bf16));
                Cow::Owned(bytes)
            }
            _ => Cow::Borrowed(view.data()),
        })
    }

    /// Validates that `dtype` converts to BF16 as [`Self::bf16`] does: BF16 itself, or FP32.
    pub(crate) fn admit_bf16(dtype: Dtype, name: &str) -> Result<(), Error> {
        match dtype {
            Dtype::Bf16 | Dtype::F32 => Ok(()),
            dtype => Err(Error::InvalidData {
                name: name.into(),
                reason: format!("stored as {dtype}, the leaf holds BF16"),
            }),
        }
    }

    /// Validates that `shape` and `from` match a leaf of scalar `D`, element mapping `S`, and
    /// host layout `E`, returning the target storage [`Dtype`].
    pub(crate) fn admit<D: MaterializableScalar, S: M, E: M>(
        from: Dtype,
        shape: &[usize],
        name: &str,
    ) -> Result<Dtype, Error> {
        Self::admit_layout::<D>(from, shape, name, &S::to_value(), &E::to_value())
    }

    /// [`Self::admit`] of a leaf of `element` in `layout`, which are known only at run time.
    fn admit_layout<D: MaterializableScalar>(
        from: Dtype,
        shape: &[usize],
        name: &str,
        element: &Mapping,
        layout: &Mapping,
    ) -> Result<Dtype, Error> {
        let invalid = |reason: String| Error::InvalidData {
            name: name.into(),
            reason,
        };
        let stored = Self::stored_axes(element);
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
        let held = layout.axes();
        let whole = |axis: &AxisTerm| {
            let mut pieces: Vec<_> = held.iter().filter(|h| h.symbol == axis.symbol).collect();
            pieces.sort_by_key(|piece| piece.stride);
            let tiled = pieces.iter().try_fold(1, |covered, piece| {
                (piece.stride == covered).then_some(covered * piece.modulo)
            });
            tiled == Some(axis.size)
        };
        if let Some(axis) = stored.iter().find(|axis| !whole(axis)) {
            return Err(Error::Unsupported {
                name: name.into(),
                reason: format!("the leaf holds part of the axis {}", axis.symbol),
            });
        }
        let to = dtype::<D>().map_err(|error| Error::Unsupported {
            name: name.into(),
            reason: error.to_string(),
        })?;
        match from == to || (from.is_float() && to.is_float()) {
            true => Ok(to),
            false => Err(invalid(format!("stored as {from}, the leaf holds {to}"))),
        }
    }

    /// Converts and packs `view` into host layout `E`, zero-filling padding cells.
    pub(crate) fn value<D: MaterializableScalar, S: M, E: M>(
        view: &TensorView<'_>,
        name: &str,
    ) -> Result<HostTensor<D, E>, Error> {
        Self::typed(
            Self::pack::<D>(view, name, &S::to_value(), &E::to_value())?,
            name,
        )
    }

    /// [`Self::value`] of a leaf of `element` in `layout`, which are known only at run time.
    fn pack<D: MaterializableScalar>(
        view: &TensorView<'_>,
        name: &str,
        element: &Mapping,
        layout: &Mapping,
    ) -> Result<HostBuffer, Error> {
        let to = Self::admit_layout::<D>(view.dtype(), view.shape(), name, element, layout)?;
        let from = view.dtype();
        let src = view.data();
        let width = to.size();
        let stored = Self::stored_axes(element);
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
        Ok(HostBuffer::from_vec(image))
    }

    /// The host tensor whose memory `bytes` are, refused under the leaf's `name`.
    fn typed<D: MaterializableScalar, E: M>(
        bytes: HostBuffer,
        name: &str,
    ) -> Result<HostTensor<D, E>, Error> {
        HostTensor::try_from(bytes).map_err(|error| Error::InvalidData {
            name: name.into(),
            reason: error.to_string(),
        })
    }

    /// The host tensor whose memory `bytes` are, refused with the reason alone.
    pub(crate) fn packed<D: MaterializableScalar, E: M>(
        bytes: Vec<u8>,
    ) -> Result<HostTensor<D, E>, String> {
        HostTensor::try_from(HostBuffer::from_vec(bytes)).map_err(|error| error.to_string())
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
            Dtype::Bf16 => Some(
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
        (Dtype::F32, Dtype::Bf16) => {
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
        (Dtype::Bf16, Dtype::F32) => {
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
        (Dtype::Bf16, Dtype::F16) => {
            for (out, &inp) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                *out = half::f16::from_f32(half::bf16::from_le_bytes(inp).to_f32()).to_le_bytes();
            }
        }
        (Dtype::F16, Dtype::Bf16) => {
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

#[cfg(test)]
mod tests {
    use super::lay_out;
    use furiosa_opt_std::prelude::*;

    axes![Rows = 8, Columns = 32];

    /// A layer laid out by mappings known at run time holds the bytes a transpose to them gives:
    /// split and padded axes, sources that are padded or hold a stride, and 4-bit scalars.
    #[test]
    fn lays_out_as_a_transpose_does() {
        fn check<D: MaterializableScalar, Held: M, Laid: M>(value: impl Fn(usize) -> D) {
            let host = HostTensor::<D, Held>::from_vec((0..Held::SIZE).map(value));
            let transposed = host.clone().into_inner().transpose::<Laid>(true);
            let expected = HostTensor::from(transposed).into_buffer();
            assert_eq!(*lay_out(host, &Laid::to_value()), *expected);
        }
        type Table = m![Rows, Columns];
        type Split = m![2, Columns / 16, Rows, Columns % 16];
        type Padded = m![Rows, Columns # 40];
        let bits = |at: usize| bf16::from_bits(at as u16);
        check::<f4e2m1, Table, Split>(|at| f4e2m1::from_bits((at % 13) as u8));
        check::<bf16, Table, Table>(bits);
        check::<bf16, Table, m![Columns, Rows # 16]>(bits);
        check::<bf16, Padded, m![Columns, Rows]>(|at| bits(if at % 40 < 32 { at } else { 0 }));
        check::<i32, m![Rows, Columns / 16], m![Columns / 16, Rows]>(|at| at as i32);
        check::<f32, m![1 # 8], m![4, 1 # 8]>(|at| if at == 0 { 1.0 } else { 0.0 });
    }
}
