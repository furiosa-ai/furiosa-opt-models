//! A checkpoint tensor made into a leaf's host value: shape checked, floats converted, laid out
//! as the leaf's chips hold it.
//!
//! - A checkpoint stores a leaf's values over the axes its element mapping names, in the order it
//!   first names them, each whole; a stored dimension may hold a run of them, as `q_proj`'s rows
//!   hold the leaf's query heads and their features.
//! - A chip mapping naming one of them splits it, a share a chip (`m![W / 1024]` with
//!   `m![W % 1024, In]`); one naming none holds every value on every chip, read as one copy.

use std::borrow::Cow;
use std::thread;

use furiosa_opt_std::prelude::{
    AxisTerm, HostTensor, Index, M, Mapping, MappingExt, MappingIter, MaterializableScalar,
};
use furiosa_opt_std::runtime::HostBuffer;
use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::{Checkpoint, Context, LoadError};
use crate::tensor::memory::dtype;

const PARALLEL_BYTES: usize = 8 << 20;
const MAX_THREADS: usize = 16;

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
                let count = view.data().len() / Dtype::F32.size();
                let mut bytes = vec![0; count * Dtype::BF16.size()];
                Self::copy_bf16(&mut bytes, view, name)?;
                Cow::Owned(bytes)
            }
            _ => Cow::Borrowed(view.data()),
        })
    }

    /// Writes the BF16 bytes of `view` of `name` directly into `dst`, rounding FP32 as a leaf
    /// converts it.
    pub(crate) fn copy_bf16(
        dst: &mut [u8],
        view: &TensorView<'_>,
        name: &str,
    ) -> Result<(), LoadError> {
        Self::admit_bf16(view.dtype(), name)?;
        let from = view.dtype();
        let src = view.data();
        assert!(src.len().is_multiple_of(from.size()));
        assert_eq!(dst.len(), src.len() / from.size() * Dtype::BF16.size());
        Self::copy_flat(dst, src, from, Dtype::BF16);
        Ok(())
    }

    /// That the float tensor `name`, stored as `dtype`, converts to BF16 as [`Self::bf16`] does:
    /// BF16 itself, or FP32.
    pub(crate) fn admit_bf16(dtype: Dtype, name: &str) -> Result<(), LoadError> {
        match dtype {
            Dtype::BF16 | Dtype::F32 => Ok(()),
            dtype => Err(LoadError::InvalidData {
                name: name.into(),
                reason: format!("stored as {dtype:?}, the leaf holds BF16"),
            }),
        }
    }

    /// Prepare an owned host value for a storage backend, without accessing a device.
    ///
    /// Reads the tensor at `context`'s current checkpoint name, or its config value, checking
    /// its shape against element mapping `S` and dtype against `D`. F32, BF16 and F16 convert
    /// among one another; other dtypes must match exactly. The result follows host mapping `E`,
    /// with zero-filled padding. `E` must cover every stored axis in full. Use `E = S` for one
    /// replicated copy, or `E = m![{ C }, { S }]` for chip shares when [`Self::splits`] is true
    /// for `C` and `S`.
    ///
    /// The read participates in `context`'s name accounting. The caller supplies the outer
    /// [`Context::checkpoint`] traversal for strict unused-name checks and [`Context::leaf`]
    /// for tied-leaf comparison and sharing; this method performs neither scope itself.
    /// The returned bytes can be retained after the checkpoint is dropped. They are not
    /// guaranteed to be page-locked.
    ///
    /// # Panics
    ///
    /// Panics when reading a tensor from a declared checkpoint that contains headers only.
    pub fn host<D: MaterializableScalar, S: M, E: M>(
        &self,
        context: &mut Context<'_>,
    ) -> Result<HostTensor<D, E>, LoadError> {
        if let Some(key) = context.config_key().map(str::to_owned) {
            let (name, value) = context.config_number(self, &key)?;
            let shape: Vec<usize> = Self::stored(&S::to_value())
                .iter()
                .map(|axis| axis.size)
                .collect();
            let data = (value as f32).to_le_bytes().repeat(shape.iter().product());
            let view = TensorView::new(Dtype::F32, shape, &data).expect("one value per element");
            return Self::value::<D, S, E>(&view, &name);
        }
        let (name, view) = context.tensor(self)?;
        Self::value::<D, S, E>(&view, &name)
    }

    /// The leaf at the context's position, laid out as `E`, checked as `host` checks it without
    /// reading values: for other crates' tests of a published checkpoint, declared or stored.
    pub(crate) fn check<D: MaterializableScalar, S: M, E: M>(
        &self,
        context: &mut Context<'_>,
    ) -> Result<(), LoadError> {
        if context.config_key().is_some() {
            return self.host::<D, S, E>(context).map(drop);
        }
        let (name, (dtype, shape)) = context.header(self)?;
        Self::admit::<D, S, E>(dtype, shape, &name).map(drop)
    }

    /// The dtype in which a leaf of `D`, element mapping `S` and layout `E` holds tensor `name`:
    /// each dimension of `shape` is a run of the stored axes, each whole in `E`, and `from` is `D`
    /// or a float that converts.
    fn admit<D: MaterializableScalar, S: M, E: M>(
        from: Dtype,
        shape: &[usize],
        name: &str,
    ) -> Result<Dtype, LoadError> {
        let invalid = |reason: String| LoadError::InvalidData {
            name: name.into(),
            reason,
        };
        let stored = Self::stored(&S::to_value());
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

    /// The host value of a leaf of `D` and element mapping `S` holding the checkpoint tensor
    /// `view`, laid out as `E` (`S` for one copy, `m![{ C }, { S }]` for each chip's share), once
    /// `admit` admits it: float values converted to `D`, zero in the padding.
    pub(crate) fn value<D: MaterializableScalar, S: M, E: M>(
        view: &TensorView<'_>,
        name: &str,
    ) -> Result<HostTensor<D, E>, LoadError> {
        let to = Self::admit::<D, S, E>(view.dtype(), view.shape(), name)?;
        let from = view.dtype();
        let src = view.data();
        let width = to.size();
        let (stored, layout) = (Self::stored(&S::to_value()), E::to_value());
        let total = layout.size();
        let image = if total == 0 {
            Vec::new()
        } else {
            let mut image = vec![0; total * width];
            let ordered = Mapping::from_terms(stored.iter().map(|axis| axis.to_term()));
            if layout.normalize() == ordered.normalize() {
                Self::copy_flat(&mut image, src, from, to);
            } else {
                Self::copy_layout(&mut image, src, &stored, &layout, from, to);
            }
            image
        };
        HostTensor::try_from(HostBuffer::from_vec(image)).map_err(|error| LoadError::InvalidData {
            name: name.into(),
            reason: error.to_string(),
        })
    }

    /// The values of `view` as FP32, when it stores FP32, BF16 or F16 ones.
    pub(crate) fn floats(view: &TensorView<'_>) -> Option<Vec<f32>> {
        let data = view.data();
        match view.dtype() {
            Dtype::F32 => Some(
                (data.as_chunks::<4>().0.iter())
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
            ),
            Dtype::BF16 => Some(
                (data.as_chunks::<2>().0.iter())
                    .map(|&b| half::bf16::from_le_bytes(b).to_f32())
                    .collect(),
            ),
            Dtype::F16 => Some(
                (data.as_chunks::<2>().0.iter())
                    .map(|&b| half::f16::from_le_bytes(b).to_f32())
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Whether chip mapping `C` names an axis stored by element mapping `S`.
    ///
    /// When true, prepare each chip's share with [`Self::host`] using host mapping
    /// `m![{ C }, { S }]`. Otherwise prepare one replicated copy using `S`. This is a layout
    /// classification, not validation: `host` checks that its host mapping covers every stored
    /// axis in full. No device or checkpoint values are accessed here.
    pub fn splits<C: M, S: M>() -> bool {
        let chips = C::to_value().idents();
        Self::stored(&S::to_value())
            .iter()
            .any(|axis| chips.contains(&axis.symbol))
    }

    /// The axes a checkpoint stores the values of a leaf laid out as `element` over, outermost
    /// first: those it names, in the order it first names them, each whole.
    pub(super) fn stored(element: &Mapping) -> Vec<AxisTerm> {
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

    /// Splits `dst` into `unit`-element chunks and runs `work(start_unit, slice)` across worker
    /// threads once the buffer reaches [`PARALLEL_BYTES`].
    pub(crate) fn parallel_chunks<T: Send>(
        dst: &mut [T],
        unit: usize,
        work: impl Fn(usize, &mut [T]) + Sync,
    ) {
        assert!(unit > 0 && dst.len().is_multiple_of(unit));
        let units = dst.len() / unit;
        let threads = if size_of_val(dst) >= PARALLEL_BYTES && units >= 2 {
            Self::threads().min(units)
        } else {
            1
        };
        if threads <= 1 {
            work(0, dst);
            return;
        }
        let per_thread = units.div_ceil(threads);
        let work = &work;
        thread::scope(|scope| {
            for (worker, slice) in dst.chunks_mut(per_thread * unit).enumerate() {
                scope.spawn(move || work(worker * per_thread, slice));
            }
        });
    }

    /// Copies a contiguous run of elements from `src` to `dst`, converting between float dtypes.
    pub(crate) fn write_run(dst: &mut [u8], src: &[u8], from: Dtype, to: Dtype) {
        debug_assert!(dst.len().is_multiple_of(to.size()));
        debug_assert!(src.len().is_multiple_of(from.size()));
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
                    let value = half::bf16::from_le_bytes(inp).to_f32();
                    *out = half::f16::from_f32(value).to_le_bytes();
                }
            }
            (Dtype::F16, Dtype::BF16) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    let value = half::f16::from_le_bytes(inp).to_f32();
                    *out = half::bf16::from_f32(value).to_le_bytes();
                }
            }
            _ => unreachable!("`admit` takes another dtype only among float ones"),
        }
    }

    fn copy_flat(dst: &mut [u8], src: &[u8], from: Dtype, to: Dtype) {
        let from_width = from.size();
        let to_width = to.size();
        assert!(dst.len().is_multiple_of(to_width));
        assert_eq!(src.len(), dst.len() / to_width * from_width);
        Self::parallel_chunks(dst, to_width, |start, slice| {
            let count = slice.len() / to_width;
            Self::write_run(
                slice,
                &src[start * from_width..][..count * from_width],
                from,
                to,
            );
        });
    }

    fn copy_layout(
        dst: &mut [u8],
        src: &[u8],
        stored: &[AxisTerm],
        layout: &Mapping,
        from: Dtype,
        to: Dtype,
    ) {
        let width = to.size();
        assert_eq!(dst.len(), layout.size() * width);
        let iter = layout.iter(stored, &Index::new(), true);
        Self::parallel_chunks(dst, width, |start, slice| {
            let count = slice.len() / width;
            Self::copy_cells(slice, src, iter.range(start, start + count), from, to);
        });
    }

    fn copy_cells(dst: &mut [u8], src: &[u8], cells: MappingIter, from: Dtype, to: Dtype) {
        #[derive(Clone, Copy)]
        struct Run {
            dst: usize,
            src: usize,
            len: usize,
        }

        let from_width = from.size();
        let to_width = to.size();
        let flush = |dst: &mut [u8], run: Run| {
            Self::write_run(
                &mut dst[run.dst * to_width..][..run.len * to_width],
                &src[run.src * from_width..][..run.len * from_width],
                from,
                to,
            );
        };
        let mut run: Option<Run> = None;
        for (cell, at) in cells.enumerate() {
            match (at, run) {
                (Some(off), Some(prev)) if off == prev.src + prev.len => {
                    run = Some(Run {
                        len: prev.len + 1,
                        ..prev
                    });
                }
                (Some(off), Some(prev)) => {
                    flush(dst, prev);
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
                    flush(dst, prev);
                    run = None;
                }
                (None, None) => {}
            }
        }
        if let Some(prev) = run {
            flush(dst, prev);
        }
    }

    fn threads() -> usize {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(MAX_THREADS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::*;

    axes![O = 2, I = 4];

    /// A backend can retain converted, padded chip images without a device or the checkpoint.
    #[test]
    fn host_preparation_retains_chip_layout_and_padding() {
        use crate::tensor::parallel::Shard;

        let values = [0.1_f32, -1.25, 2.5, 3.75, -4.125, 5.5, 6.25, -7.0];
        let mut source = Checkpoint::default();
        source
            .insert(
                "weight",
                Dtype::F32,
                &[2, 4],
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .unwrap();
        type Replicated = m![O, I, 1 # 2];
        type Sharded = m![O, I % 2, 1 # 2];
        assert!(!Checkpoint::splits::<m![{ Symbol<Shard<2>> }], Replicated>());
        assert!(Checkpoint::splits::<m![I / 2], Sharded>());
        let mut context = Context::new(None);
        let (replicated, sharded) = context
            .checkpoint(&source, |cx| {
                cx.field("weight", "weight", |cx| {
                    Ok((
                        source.host::<bf16, Replicated, Replicated>(cx)?,
                        source.host::<bf16, Sharded, m![I / 2, { Sharded }]>(cx)?,
                    ))
                })
            })
            .unwrap();
        drop(source);
        let padded = |order: &[usize]| {
            order
                .iter()
                .flat_map(|&i| [bf16::from_f32(values[i]), bf16::from_f32(0.0)])
                .collect::<Vec<_>>()
        };
        assert_eq!(replicated.into_vec(), padded(&[0, 1, 2, 3, 4, 5, 6, 7]));
        assert_eq!(sharded.into_vec(), padded(&[0, 1, 4, 5, 2, 3, 6, 7]));
    }

    /// Host preparation records scoped reads but leaves strict traversal to its caller.
    #[test]
    fn host_preparation_accounts_for_scoped_names() {
        let mut source = Checkpoint::default();
        for name in ["model.weight", "model.unused"] {
            source
                .insert(name, Dtype::F32, &[2, 4], vec![0; 32])
                .unwrap();
        }
        let mut context = Context::new(None);
        let result = context.checkpoint(&source, |cx| {
            cx.field("model", "model", |cx| {
                cx.field("weight", "weight", |cx| {
                    source.host::<f32, m![O, I], m![O, I]>(cx)
                })
            })
        });
        assert!(matches!(result, Err(LoadError::Unexpected(names)) if names == ["model.unused"]));
        let result = context.field("missing", "model.missing", |cx| {
            source.host::<f32, m![O, I], m![O, I]>(cx)
        });
        assert!(matches!(result, Err(LoadError::Missing(names)) if names == ["model.missing"]));
    }

    /// A chip mapping splitting an axis gives each chip its share of the whole stored tensor; a
    /// leaf holding part of an axis on every chip is refused.
    #[test]
    fn chips_hold_their_shares_of_the_stored_tensor() {
        let data: Vec<u8> = (0..8).flat_map(|at| (at as f32).to_le_bytes()).collect();
        let tensor = TensorView::new(Dtype::F32, vec![2, 4], &data).unwrap();
        let split = Checkpoint::value::<f32, m![O, I % 2], m![I / 2, O, I % 2]>(&tensor, "w");
        assert_eq!(
            split.unwrap().into_vec(),
            [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]
        );
        let part = Checkpoint::value::<f32, m![O, I % 2], m![O, I % 2]>(&tensor, "w").err();
        assert!(
            matches!(&part, Some(LoadError::Unsupported { name, reason })
                if name == "w" && reason == "the leaf holds part of the axis I"),
            "{part:?}"
        );
    }

    /// A stored dimension holding a run of the leaf's axes reads as the axes; one that splits an
    /// axis, or leaves one out, is refused.
    #[test]
    fn a_dimension_holds_a_run_of_the_leaf_axes() {
        axes![H = 2, F = 2];
        let data: Vec<u8> = (0..8).flat_map(|at| (at as f32).to_le_bytes()).collect();
        let flat = TensorView::new(Dtype::F32, vec![4, 2], &data).unwrap();
        let heads = Checkpoint::value::<f32, m![H, F, O], m![H, F, O]>(&flat, "w").unwrap();
        assert_eq!(heads.into_vec(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let split = Checkpoint::value::<f32, m![O, I], m![O, I]>(&flat, "w").err();
        assert!(
            matches!(split, Some(LoadError::InvalidData { .. })),
            "{split:?}"
        );
        let short = TensorView::new(Dtype::F32, vec![8], &data).unwrap();
        let short = Checkpoint::value::<f32, m![H, F, O, I], m![H, F, O, I]>(&short, "w").err();
        assert!(
            matches!(short, Some(LoadError::InvalidData { .. })),
            "{short:?}"
        );
    }

    /// Tiled, sharded, transposed, replicated, broadcast, and resized layouts match the oracle.
    #[test]
    fn relayout_matches_oracle() {
        use crate::tensor::parallel::Shard;

        axes![Out = 64, In = 128, Chunk = 32];
        type Grouped = m![Out / 32, In / Chunk, Out % 32, In % Chunk];
        type ByInput = m![In / 64, Out, In % 64];
        type ByOutput = m![Out / 4, Out % 4, In];
        type Replicated = m![{ Symbol<Shard<4>> }, Out, In];
        type OuterBroadcast = m![3, Out, In];
        type InnerBroadcast = m![Out, In, 3];
        type Resized = m![Out # 68 = 66, In];

        let data: Vec<u8> = (0..Out::SIZE * In::SIZE)
            .flat_map(|i| half::bf16::from_f32(sample(i)).to_le_bytes())
            .collect();
        let matrix = TensorView::new(Dtype::BF16, vec![Out::SIZE, In::SIZE], &data).unwrap();

        check_value::<bf16, m![Out, In], m![Out, In]>(&matrix);
        check_value::<bf16, m![Out, In], Grouped>(&matrix);
        check_value::<bf16, m![Out, In], ByInput>(&matrix);
        check_value::<bf16, m![Out, In], ByOutput>(&matrix);
        check_value::<bf16, m![Out, In], Replicated>(&matrix);
        check_value::<bf16, m![Out, In], m![In, Out]>(&matrix);
        check_value::<bf16, m![Out, In], OuterBroadcast>(&matrix);
        check_value::<bf16, m![Out, In], InnerBroadcast>(&matrix);
        check_value::<bf16, m![Out, In], Resized>(&matrix);
    }

    /// Padded matrix, vector, and scalar layouts zero-fill padding and match the oracle.
    #[test]
    fn padded_matches_oracle() {
        let data: Vec<u8> = [0.0_f32, -0.0, 0.1, -1.25, 2.5, 3.75, -4.125, 65504.0]
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let matrix = TensorView::new(Dtype::BF16, vec![2, 4], &data).unwrap();
        check_value::<bf16, m![O, I], m![O, I # 8]>(&matrix);
        check_value::<bf16, m![O, I], m![O # 4, I]>(&matrix);
        check_value::<bf16, m![O, I], m![O, (I / 2) # 4, I % 2]>(&matrix);
        check_value::<bf16, m![O, I], m![(O, I) # 10]>(&matrix);

        let vector = TensorView::new(Dtype::BF16, vec![2], &data[..4]).unwrap();
        check_value::<bf16, m![O, 1 # 8], m![O, 1 # 8]>(&vector);

        let scalar = TensorView::new(Dtype::BF16, vec![1], &data[..2]).unwrap();
        check_value::<bf16, m![1], m![1]>(&scalar);
        check_value::<bf16, m![1], m![1 # 8]>(&scalar);
    }

    /// Float conversions and verbatim integer dtypes match the oracle across layout shapes.
    #[test]
    fn conversions_match_oracle() {
        let values = [0.0_f32, -0.0, 0.1, -1.25, 2.5, 3.75, -4.125, 65504.0];
        let f32_bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let bf16_bytes: Vec<u8> = values
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let f16_bytes: Vec<u8> = values
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let i32_bytes: Vec<u8> = [0_i32, -1, 42, -1000, i32::MIN, i32::MAX, 123456, -654321]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let u8_bytes = [0_u8, 1, 17, 127, 128, 200, 254, 255];

        let view_f32 = TensorView::new(Dtype::F32, vec![2, 4], &f32_bytes).unwrap();
        let view_bf16 = TensorView::new(Dtype::BF16, vec![2, 4], &bf16_bytes).unwrap();
        let view_f16 = TensorView::new(Dtype::F16, vec![2, 4], &f16_bytes).unwrap();
        let view_i32 = TensorView::new(Dtype::I32, vec![2, 4], &i32_bytes).unwrap();
        let view_u8 = TensorView::new(Dtype::U8, vec![2, 4], &u8_bytes).unwrap();

        type PaddedShard = m![O, I % 2, 1 # 2];
        type PaddedHost = m![I / 2, { PaddedShard }];
        type SmallResize = m![O # 4 = 3, I];

        for view in [&view_bf16, &view_f32, &view_f16] {
            check_value::<bf16, m![O, I], m![O, I]>(view);
            check_value::<bf16, m![O, I], m![I / 2, O, I % 2]>(view);
            check_value::<bf16, PaddedShard, PaddedHost>(view);
            check_value::<bf16, m![O, I], SmallResize>(view);
            check_value::<f32, m![O, I], m![O, I]>(view);
            check_value::<f32, m![O, I], m![I / 2, O, I % 2]>(view);
            check_value::<f32, PaddedShard, PaddedHost>(view);
            check_value::<f32, m![O, I], SmallResize>(view);
        }
        check_value::<i32, m![O, I], m![O, I]>(&view_i32);
        check_value::<i32, m![O, I], m![I / 2, O, I % 2]>(&view_i32);
        check_value::<i32, PaddedShard, PaddedHost>(&view_i32);
        check_value::<i32, m![O, I], SmallResize>(&view_i32);
        check_value::<u8, m![O, I], m![O, I]>(&view_u8);
        check_value::<u8, m![O, I], m![I / 2, O, I % 2]>(&view_u8);
        check_value::<u8, PaddedShard, PaddedHost>(&view_u8);
        check_value::<u8, m![O, I], SmallResize>(&view_u8);

        let mut f16_from_f32 = vec![0u8; f16_bytes.len()];
        Checkpoint::write_run(&mut f16_from_f32, &f32_bytes, Dtype::F32, Dtype::F16);
        assert_eq!(f16_from_f32, f16_bytes);
        let mut f16_from_bf16 = vec![0u8; f16_bytes.len()];
        Checkpoint::write_run(&mut f16_from_bf16, &bf16_bytes, Dtype::BF16, Dtype::F16);
        let expected_f16: Vec<u8> = bf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&b| half::f16::from_f32(half::bf16::from_le_bytes(b).to_f32()).to_le_bytes())
            .collect();
        assert_eq!(f16_from_bf16, expected_f16);
    }

    /// Tensors above `PARALLEL_BYTES` match the oracle on both flat and relayout paths.
    #[test]
    fn parallel_matches_oracle() {
        axes![ParO = 1024, ParI = 2048];
        type ParByOutput = m![ParO / 4, ParO % 4, ParI];
        type ParByInput = m![ParI / 64, ParO, ParI % 64];
        type ParResize = m![ParO # 1032 = 1028, ParI];

        let count = ParO::SIZE * ParI::SIZE;
        let bf16_bytes: Vec<u8> = (0..count)
            .flat_map(|i| ((i as u16).wrapping_mul(251).wrapping_add(17)).to_le_bytes())
            .collect();
        let bf16_view =
            TensorView::new(Dtype::BF16, vec![ParO::SIZE, ParI::SIZE], &bf16_bytes).unwrap();
        let f32_bytes: Vec<u8> = (0..count).flat_map(|i| sample(i).to_le_bytes()).collect();
        let f32_view =
            TensorView::new(Dtype::F32, vec![ParO::SIZE, ParI::SIZE], &f32_bytes).unwrap();

        check_value::<f32, m![ParO, ParI], ParByOutput>(&bf16_view);
        check_value::<f32, m![ParO, ParI], ParByInput>(&f32_view);
        check_value::<f32, m![ParO, ParI], ParResize>(&f32_view);
    }

    /// `bf16` and `copy_bf16` borrow or copy BF16 verbatim, round FP32 bit-for-bit, and refuse
    /// other dtypes.
    #[test]
    fn bf16_copies_and_converts() {
        for count in [8usize, PARALLEL_BYTES / 2 + 13] {
            let f32_bytes: Vec<u8> = (0..count)
                .flat_map(|i| (((i % 257) as f32 - 128.0) * 0.1375).to_le_bytes())
                .collect();
            let expected: Vec<u8> = f32_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&b| half::bf16::from_f32(f32::from_le_bytes(b)).to_le_bytes())
                .collect();

            let bf16_view = TensorView::new(Dtype::BF16, vec![count], &expected).unwrap();
            let borrowed = Checkpoint::bf16(&bf16_view, "w").unwrap();
            assert!(matches!(borrowed, Cow::Borrowed(_)));
            assert_eq!(&*borrowed, expected.as_slice());
            let mut copied = vec![0u8; expected.len()];
            Checkpoint::copy_bf16(&mut copied, &bf16_view, "w").unwrap();
            assert_eq!(copied, expected);

            let f32_view = TensorView::new(Dtype::F32, vec![count], &f32_bytes).unwrap();
            let owned = Checkpoint::bf16(&f32_view, "w").unwrap();
            assert!(matches!(owned, Cow::Owned(_)));
            assert_eq!(&*owned, expected.as_slice());
            let mut converted = vec![0u8; expected.len()];
            Checkpoint::copy_bf16(&mut converted, &f32_view, "w").unwrap();
            assert_eq!(converted, expected);
        }

        let bad_bytes = [0u8; 4];
        let bad_view = TensorView::new(Dtype::F16, vec![2], &bad_bytes).unwrap();
        assert!(matches!(
            Checkpoint::bf16(&bad_view, "w"),
            Err(LoadError::InvalidData { .. })
        ));
        let mut dst = [0u8; 4];
        assert!(matches!(
            Checkpoint::copy_bf16(&mut dst, &bad_view, "w"),
            Err(LoadError::InvalidData { .. })
        ));
    }

    fn check_value<D: MaterializableScalar, S: M, E: M>(view: &TensorView<'_>) {
        let actual = Checkpoint::value::<D, S, E>(view, "w")
            .unwrap()
            .into_buffer();
        let expected = oracle::<D, S, E>(view, "w");
        assert_eq!(&*actual, expected.as_slice());
    }

    fn oracle<D: MaterializableScalar, S: M, E: M>(view: &TensorView<'_>, name: &str) -> Vec<u8> {
        let to = Checkpoint::admit::<D, S, E>(view.dtype(), view.shape(), name).unwrap();
        let from = view.dtype();
        let data = match from == to {
            true => view.data().to_vec(),
            false => {
                let values = Checkpoint::floats(view).unwrap();
                match to {
                    Dtype::F32 => values.into_iter().flat_map(f32::to_le_bytes).collect(),
                    Dtype::BF16 => values
                        .into_iter()
                        .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
                        .collect(),
                    Dtype::F16 => values
                        .into_iter()
                        .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
                        .collect(),
                    _ => unreachable!(),
                }
            }
        };
        let width = to.size();
        let (stored, layout) = (Checkpoint::stored(&S::to_value()), E::to_value());
        let ordered = Mapping::from_terms(stored.iter().map(|axis| axis.to_term()));
        match layout.normalize() == ordered.normalize() {
            true => data,
            false => {
                let mut image = vec![0; layout.size() * width];
                let cells = layout.iter(&stored, &Index::new(), true).enumerate();
                for (cell, at) in cells.filter_map(|(cell, at)| Some((cell, at?))) {
                    image[cell * width..][..width].copy_from_slice(&data[at * width..][..width]);
                }
                image
            }
        }
    }

    fn sample(i: usize) -> f32 {
        ((i % 257) as f32 - 128.0) * 0.1375 + ((i / 257) as f32) * 0.03125
    }
}
