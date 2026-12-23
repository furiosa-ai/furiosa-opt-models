//! A checkpoint tensor made into a leaf's host value: shape checked, floats converted, laid out
//! as the leaf's chips hold it.
//!
//! - A checkpoint stores a leaf's values over the axes its element mapping names, in the order it
//!   first names them, each whole; a stored dimension may hold a run of them, as `q_proj`'s rows
//!   hold the leaf's query heads and their features.
//! - A chip mapping naming one of them splits it, a share a chip (`m![W / 1024]` with
//!   `m![W % 1024, In]`); one naming none holds every value on every chip, read as one copy.

use std::borrow::Cow;

use furiosa_opt_std::prelude::{
    AxisTerm, HostTensor, Index, M, Mapping, MappingExt, MaterializableScalar, Pair, m,
};
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;
use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::{Checkpoint, Context, LoadError};
use crate::tensor::memory::{Source, dtype};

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
    /// [`Context::checkpoint`] traversal for strict unused-name checks and `Context::leaf`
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
            return Self::config_host::<D, S, E>(value, &name);
        }
        let (name, view) = context.tensor(self)?;
        Self::value::<D, S, E>(&view, &name)
    }

    pub(crate) fn source<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &self,
        context: &mut Context<'_>,
    ) -> Result<Source<D, C, S>, LoadError> {
        if let Some(key) = context.config_key().map(str::to_owned) {
            let (name, value) = context.config_number(self, &key)?;
            let shape: Vec<usize> = Self::stored(&S::to_value())
                .iter()
                .map(|axis| axis.size)
                .collect();
            Self::admit::<D, S, m![{ C }, { S }]>(Dtype::F32, &shape, &name)?;
            return Ok(Source::new(move || {
                Self::config_host::<D, S, m![{ C }, { S }]>(value, &name)
            }));
        }
        let (name, (dtype, shape)) = context.header(self)?;
        Self::admit::<D, S, m![{ C }, { S }]>(dtype, shape, &name)?;
        let stored = self.tensor(&name).expect("header found this tensor");
        Ok(Source::new(move || {
            let view = stored.view(&name);
            Self::value::<D, S, m![{ C }, { S }]>(&view, &name)
        }))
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

    fn config_host<D: MaterializableScalar, S: M, E: M>(
        value: f64,
        name: &str,
    ) -> Result<HostTensor<D, E>, LoadError> {
        let shape: Vec<usize> = Self::stored(&S::to_value())
            .iter()
            .map(|axis| axis.size)
            .collect();
        let data = (value as f32).to_le_bytes().repeat(shape.iter().product());
        let view = TensorView::new(Dtype::F32, shape, &data).expect("one value per element");
        Self::value::<D, S, E>(&view, name)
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

    /// Multi-chunk padded relayout and every float conversion pair match the serial mapping oracle.
    #[test]
    fn parallel_relayout_and_conversions_match_serial_oracle() {
        fn oracle<S: M, E: M>(view: &TensorView<'_>, to: Dtype) -> Vec<u8> {
            let from = view.dtype();
            let src = view.data();
            let (from_width, width) = (from.size(), to.size());
            let (stored, layout) = (Checkpoint::stored(&S::to_value()), E::to_value());
            let mut out = vec![0_u8; layout.size() * width];
            for (cell, at) in layout.iter(&stored, &Index::new(), true).enumerate() {
                if let Some(off) = at {
                    let dst = &mut out[cell * width..][..width];
                    if from == to {
                        dst.copy_from_slice(&src[off * from_width..][..from_width]);
                    } else {
                        let value = match from {
                            Dtype::F32 => {
                                f32::from_le_bytes(src[off * 4..][..4].try_into().unwrap())
                            }
                            Dtype::BF16 => {
                                half::bf16::from_le_bytes(src[off * 2..][..2].try_into().unwrap())
                                    .to_f32()
                            }
                            Dtype::F16 => {
                                half::f16::from_le_bytes(src[off * 2..][..2].try_into().unwrap())
                                    .to_f32()
                            }
                            _ => unreachable!(),
                        };
                        match to {
                            Dtype::F32 => dst.copy_from_slice(&value.to_le_bytes()),
                            Dtype::BF16 => {
                                dst.copy_from_slice(&half::bf16::from_f32(value).to_le_bytes())
                            }
                            Dtype::F16 => {
                                dst.copy_from_slice(&half::f16::from_f32(value).to_le_bytes())
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            out
        }

        axes![Rows = 259, Cols = 512];
        type Padded = m![2, Rows # 260, Cols # 515];
        assert!(Padded::SIZE * size_of::<f32>() > CHUNK_BYTES);
        assert!(!(CHUNK_BYTES / size_of::<f32>()).is_multiple_of(515));
        let large: Vec<u8> = (0..Rows::SIZE * Cols::SIZE)
            .flat_map(|i| half::bf16::from_f32(((i % 1021) as f32 - 510.0) * 0.125).to_le_bytes())
            .collect();
        let view = TensorView::new(Dtype::BF16, vec![Rows::SIZE, Cols::SIZE], &large).unwrap();
        let actual = Checkpoint::value::<f32, m![Rows, Cols], Padded>(&view, "w").unwrap();
        assert_eq!(
            &*actual.into_buffer(),
            oracle::<m![Rows, Cols], Padded>(&view, Dtype::F32).as_slice()
        );

        let values = [-7.5_f32, -1.25, -0.0625, 0.0, 0.125, 1.75, 3.25, 12.5];
        let f32_bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let bf16_bytes: Vec<u8> = values
            .into_iter()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let f16_bytes: Vec<u8> = values
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let views = [
            TensorView::new(Dtype::F32, vec![O::SIZE, I::SIZE], &f32_bytes).unwrap(),
            TensorView::new(Dtype::BF16, vec![O::SIZE, I::SIZE], &bf16_bytes).unwrap(),
            TensorView::new(Dtype::F16, vec![O::SIZE, I::SIZE], &f16_bytes).unwrap(),
        ];
        type Transposed = m![I, O # 3];
        for view in &views {
            for (actual, expected) in [
                (
                    Checkpoint::value::<f32, m![O, I], m![O, I]>(view, "w")
                        .unwrap()
                        .into_buffer(),
                    oracle::<m![O, I], m![O, I]>(view, Dtype::F32),
                ),
                (
                    Checkpoint::value::<f32, m![O, I], Transposed>(view, "w")
                        .unwrap()
                        .into_buffer(),
                    oracle::<m![O, I], Transposed>(view, Dtype::F32),
                ),
                (
                    Checkpoint::value::<bf16, m![O, I], m![O, I]>(view, "w")
                        .unwrap()
                        .into_buffer(),
                    oracle::<m![O, I], m![O, I]>(view, Dtype::BF16),
                ),
                (
                    Checkpoint::value::<bf16, m![O, I], Transposed>(view, "w")
                        .unwrap()
                        .into_buffer(),
                    oracle::<m![O, I], Transposed>(view, Dtype::BF16),
                ),
            ] {
                assert_eq!(&*actual, expected.as_slice());
            }
            let mut to_f16 = vec![0_u8; f16_bytes.len()];
            convert(&mut to_f16, view.data(), view.dtype(), Dtype::F16);
            assert_eq!(to_f16, oracle::<m![O, I], m![O, I]>(view, Dtype::F16));
        }

        let i32_bytes: Vec<u8> = (0_i32..8).flat_map(i32::to_le_bytes).collect();
        let i32_view = TensorView::new(Dtype::I32, vec![O::SIZE, I::SIZE], &i32_bytes).unwrap();
        assert_eq!(
            &*Checkpoint::value::<i32, m![O, I], Transposed>(&i32_view, "w")
                .unwrap()
                .into_buffer(),
            oracle::<m![O, I], Transposed>(&i32_view, Dtype::I32).as_slice()
        );
    }
}
