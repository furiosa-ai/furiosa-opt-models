//! Typed handles to retained host parameters, loaded through the public named-tree rules.
//!
//! Cloning a handle shares its parameter. Device copies are only lent under residency admission;
//! loading a cell never produces an independently owned HBM tensor.

use super::parameter::{Destination, Parameter};
use super::source::Source;
use crate::checkpoint::{
    self, LeafOp, LoadError, Path, TieCache, Transfer, map_source, map_stacked_sources,
};
use crate::tensor::{Source as TensorSource, Storage};
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::{HostTensor, M, MaterializableScalar};
use std::{io, marker::PhantomData, sync::Arc};

/// The storage of a tree whose typed leaves share movable parameters.
pub(crate) struct Cells;

impl Memory for Cells {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Cell<D, C, S>;
}

/// One typed occurrence of a parameter; every clone refers to the same retained source and copy.
pub(crate) struct Cell<D, C, S> {
    parameter: Arc<Parameter>,
    form: PhantomData<(D, C, S)>,
}

impl<D, C, S> Cell<D, C, S> {
    pub(super) fn parameter(&self) -> &Arc<Parameter> {
        &self.parameter
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Cell<D, C, S> {
    /// Retain only a checked, already prepared host layout; this does not pack or upload it.
    pub(super) fn prepared<E: M>(host: HostTensor<D, E>, name: &str) -> Result<Self, LoadError> {
        let source = Source::from_host::<D, C, S, E>(host, name)?;
        Ok(Self {
            parameter: Arc::new(Parameter::new(source)),
            form: PhantomData,
        })
    }

    pub(super) fn upload(&self, destination: &Destination<'_>, path: &str) -> io::Result<()> {
        self.parameter.upload::<D, C, S>(destination, path)
    }
}

impl<D, C, S> Clone for Cell<D, C, S> {
    fn clone(&self) -> Self {
        Self {
            parameter: self.parameter.clone(),
            form: PhantomData,
        }
    }
}

#[derive(Default)]
struct StorageToCells {
    ties: TieCache,
}

impl<'a> LeafOp<'a, Storage, Cells> for StorageToCells {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a TensorSource<D, C, S>,
        path: &Path,
    ) -> Result<Cell<D, C, S>, LoadError> {
        let name = path.join();
        map_source(from, &mut self.ties, |host| Cell::prepared(host, &name))
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [TensorSource<D, C, S>; N],
        path: &Path,
    ) -> Result<[Cell<D, C, S>; N], LoadError> {
        map_stacked_sources(from, &mut self.ties, |layer, host| {
            Cell::prepared(host, &path.layer(layer))
        })
    }
}

pub(crate) fn to_cells<T: Transfer>(source: &T::In<Storage>) -> Result<T::In<Cells>, LoadError> {
    checkpoint::map_leaves::<T, Storage, Cells, _>(source, &mut StorageToCells::default())
}

#[cfg(test)]
mod tests {
    use super::{Cell, Cells, to_cells};
    use crate::checkpoint::{
        self, Checkpoint, Children, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, TieCache,
        Transfer, ZipOp, map_source,
    };
    use crate::tensor::{Dtype, Source as TensorSource, Storage};
    use furiosa_opt_kernels::ops::linear::Linear;
    use furiosa_opt_kernels::tensor::form::grouped::{Grouped, Layout};
    use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
    use furiosa_opt_kernels::tensor::parallel::Shard;
    use furiosa_opt_std::prelude::*;
    use std::sync::Arc;

    axes![Width = 128, Out = 512, Rows = 4, Columns = 4];
    type Chips = m![{ Symbol<Shard<4>> }];
    type Projection<X> = Linear<
        Width,
        Out,
        Chips,
        Grouped<Width, Out, Chips, <X as Memory>::Tensor<bf16, Chips, Layout<Width, Out>>>,
    >;

    struct Norm<W> {
        weight: W,
    }

    type NormHbm = Norm<HbmTensor<bf16, Chips, m![Width]>>;
    type NormStorage = Norm<TensorSource<bf16, Chips, m![Width]>>;
    type NormCells = Norm<Cell<bf16, Chips, m![Width]>>;

    impl Load for NormStorage {
        fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
            loader.strict(|l| {
                Ok(Self {
                    weight: l.field("weight", "weight", Load::load)?,
                })
            })
        }
    }

    impl Transfer for NormHbm {
        type In<X: Memory> = Norm<X::Tensor<bf16, Chips, m![Width]>>;

        fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
            from: &'a Self::In<From>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<Self::In<To>, LoadError> {
            Ok(Norm {
                weight: path.push("weight", |p| {
                    op.leaf::<bf16, Chips, m![Width]>(&from.weight, p)
                })?,
            })
        }

        fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
            base: &'a Self::In<Base>,
            patch: &'a Self::In<Patch>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<Self::In<Out>, LoadError> {
            Ok(Norm {
                weight: path.push("weight", |p| {
                    op.leaf::<bf16, Chips, m![Width]>(&base.weight, &patch.weight, p)
                })?,
            })
        }

        fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
            target: &mut Self::In<Target>,
            patch: &'a Self::In<Patch>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<(), LoadError> {
            path.push("weight", |p| {
                op.leaf::<bf16, Chips, m![Width]>(&mut target.weight, &patch.weight, p)
            })
        }
    }

    struct Tree<N, P> {
        norm: N,
        tied: N,
        separate: N,
        projection: P,
    }

    type TreeHbm = Tree<NormHbm, Projection<Hbm>>;
    type TreeStorage = Tree<NormStorage, Projection<Storage>>;
    type TreeCells = Tree<NormCells, Projection<Cells>>;

    impl Load for TreeStorage {
        fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
            loader.strict(|l| {
                l.ties(&["norm"], |l| {
                    let mut children = Children::default();
                    let norm = children.ask(l.field("norm", "norm", Load::load))?;
                    let tied = children.ask(l.tied("tied", "tied", "norm", Load::load))?;
                    let separate = children.ask(l.field("separate", "separate", Load::load))?;
                    let projection =
                        children.ask(l.field("projection", "projection", Load::load))?;
                    children.node(match (norm, tied, separate, projection) {
                        (Some(norm), Some(tied), Some(separate), Some(projection)) => Some(Self {
                            norm,
                            tied,
                            separate,
                            projection,
                        }),
                        _ => None,
                    })
                })
            })
        }
    }

    impl Transfer for TreeHbm {
        type In<X: Memory> =
            Tree<<NormHbm as Transfer>::In<X>, <Projection<Hbm> as Transfer>::In<X>>;

        fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
            from: &'a Self::In<From>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<Self::In<To>, LoadError> {
            Ok(Tree {
                norm: path.push("norm", |p| NormHbm::map::<From, To, O>(&from.norm, op, p))?,
                tied: path.push("tied", |p| NormHbm::map::<From, To, O>(&from.tied, op, p))?,
                separate: path.push("separate", |p| {
                    NormHbm::map::<From, To, O>(&from.separate, op, p)
                })?,
                projection: path.push("projection", |p| {
                    Projection::<Hbm>::map::<From, To, O>(&from.projection, op, p)
                })?,
            })
        }

        fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
            base: &'a Self::In<Base>,
            patch: &'a Self::In<Patch>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<Self::In<Out>, LoadError> {
            Ok(Tree {
                norm: path.push("norm", |p| {
                    NormHbm::zip::<Base, Patch, Out, O>(&base.norm, &patch.norm, op, p)
                })?,
                tied: path.push("tied", |p| {
                    NormHbm::zip::<Base, Patch, Out, O>(&base.tied, &patch.tied, op, p)
                })?,
                separate: path.push("separate", |p| {
                    NormHbm::zip::<Base, Patch, Out, O>(&base.separate, &patch.separate, op, p)
                })?,
                projection: path.push("projection", |p| {
                    Projection::<Hbm>::zip::<Base, Patch, Out, O>(
                        &base.projection,
                        &patch.projection,
                        op,
                        p,
                    )
                })?,
            })
        }

        fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
            target: &mut Self::In<Target>,
            patch: &'a Self::In<Patch>,
            op: &mut O,
            path: &mut Path,
        ) -> Result<(), LoadError> {
            path.push("norm", |p| {
                NormHbm::overwrite::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
            })?;
            path.push("tied", |p| {
                NormHbm::overwrite::<Target, Patch, O>(&mut target.tied, &patch.tied, op, p)
            })?;
            path.push("separate", |p| {
                NormHbm::overwrite::<Target, Patch, O>(&mut target.separate, &patch.separate, op, p)
            })?;
            path.push("projection", |p| {
                Projection::<Hbm>::overwrite::<Target, Patch, O>(
                    &mut target.projection,
                    &patch.projection,
                    op,
                    p,
                )
            })
        }
    }

    struct CloneCells;

    impl<'a> LeafOp<'a, Cells, Cells> for CloneCells {
        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            from: &'a Cell<D, C, S>,
            _: &Path,
        ) -> Result<Cell<D, C, S>, LoadError> {
            Ok(from.clone())
        }

        fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
            &mut self,
            from: &'a [Cell<D, C, S>; N],
            _: &Path,
        ) -> Result<[Cell<D, C, S>; N], LoadError> {
            Ok(std::array::from_fn(|layer| from[layer].clone()))
        }
    }

    fn checkpoint() -> Checkpoint {
        let mut source = Checkpoint::default();
        for name in ["norm.weight", "separate.weight"] {
            source
                .insert(name, Dtype::BF16, &[Width::SIZE], vec![0; Width::SIZE * 2])
                .unwrap();
        }
        let weights = (0..Out::SIZE * Width::SIZE)
            .flat_map(|i| {
                bf16::from_f32((i % 61) as f32 / 32.0)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        source
            .insert(
                "projection.weight",
                Dtype::BF16,
                &[Out::SIZE, Width::SIZE],
                weights,
            )
            .unwrap();
        source
    }

    fn load(source: &Checkpoint) -> Result<TreeCells, LoadError> {
        let staged = checkpoint::load::<TreeStorage>(source)?;
        to_cells::<TreeHbm>(&staged)
    }

    #[test]
    fn loads_and_clones_a_strict_host_tree_with_packed_weights() {
        let source = checkpoint();
        let tree = load(&source).unwrap();
        drop(source);
        let parameter = tree.norm.weight.parameter();
        assert!(parameter.owner().is_none());
        assert_eq!(parameter.source().len(), Width::SIZE * size_of::<bf16>());
        assert!(Arc::ptr_eq(parameter, tree.tied.weight.parameter()));
        assert!(!Arc::ptr_eq(parameter, tree.separate.weight.parameter()));
        assert_eq!(
            Arc::strong_count(parameter),
            2,
            "the tie cache released its owner"
        );

        let copy =
            checkpoint::map_leaves::<TreeHbm, Cells, Cells, _>(&tree, &mut CloneCells).unwrap();
        assert!(Arc::ptr_eq(parameter, copy.norm.weight.parameter()));
        assert!(Arc::ptr_eq(parameter, copy.tied.weight.parameter()));
        assert!(Arc::ptr_eq(
            tree.separate.weight.parameter(),
            copy.separate.weight.parameter()
        ));
        assert_eq!(Arc::strong_count(parameter), 4);
        drop(tree);
        assert!(copy.norm.weight.parameter().owner().is_none());
    }

    #[test]
    fn missing_names_are_aggregated_and_unexpected_names_are_refused() {
        let mut source = checkpoint();
        source.remove("norm.weight");
        source.remove("projection.weight");
        let error = load(&source).err().expect("two leaves are missing");
        assert!(matches!(error, LoadError::Missing(names)
            if names == ["norm.weight", "projection.weight"]));

        let mut source = checkpoint();
        source
            .insert("extra", Dtype::BF16, &[1], vec![0; 2])
            .unwrap();
        let error = load(&source).err().expect("extra is unused");
        assert!(matches!(error, LoadError::Unexpected(names) if names == ["extra"]));
    }

    #[test]
    fn stored_tied_copies_are_compared_before_sharing() {
        let mut source = checkpoint();
        source
            .insert(
                "tied.weight",
                Dtype::BF16,
                &[Width::SIZE],
                vec![0; Width::SIZE * 2],
            )
            .unwrap();
        let tree = load(&source).unwrap();
        assert!(Arc::ptr_eq(
            tree.norm.weight.parameter(),
            tree.tied.weight.parameter()
        ));

        source.remove("tied.weight");
        let mut conflicting = vec![0; Width::SIZE * 2];
        conflicting[..2].copy_from_slice(&bf16::from_f32(1.0).to_bits().to_le_bytes());
        source
            .insert("tied.weight", Dtype::BF16, &[Width::SIZE], conflicting)
            .unwrap();
        let error = load(&source).err().expect("the stored tie differs");
        assert!(matches!(error, LoadError::InvalidData { name, reason }
            if name == "tied.weight" && reason == "tied copy differs from norm.weight"));
    }

    #[test]
    fn malformed_leaf_shapes_and_dtypes_are_refused() {
        for (dtype, shape, reason) in [
            (Dtype::BF16, 127, "shape [127], the leaf holds [128]"),
            (Dtype::I32, 128, "stored as I32, the leaf holds BF16"),
        ] {
            let mut source = checkpoint();
            source.remove("norm.weight");
            source
                .insert(
                    "norm.weight",
                    dtype,
                    &[shape],
                    vec![0; shape * dtype.size()],
                )
                .unwrap();
            let error = load(&source)
                .err()
                .expect("the norm cannot hold this tensor");
            assert!(
                matches!(error, LoadError::InvalidData { name, reason: actual }
                if name == "norm.weight" && actual == reason)
            );
        }
    }

    #[test]
    fn ordinary_sharded_leaves_preserve_each_chips_bytes() {
        type Shape = m![Rows, Columns % 2];
        type Leaf = TensorSource<f32, m![Columns / 2], Shape>;
        let mut source = Checkpoint::default();
        source
            .insert(
                "weight",
                Dtype::F32,
                &[Rows::SIZE, Columns::SIZE],
                (0..16).flat_map(|i| (i as f32).to_le_bytes()).collect(),
            )
            .unwrap();
        let leaf = Loader::new(&source)
            .field("weight", "weight", Leaf::load)
            .unwrap();
        let mut ties = TieCache::default();
        let cell: Cell<f32, m![Columns / 2], Shape> =
            map_source(&leaf, &mut ties, |host| Cell::prepared(host, "weight")).unwrap();
        let source = cell.parameter().source();
        assert_eq!(source.len(), 8 * size_of::<f32>());
        let expected: Vec<_> = (0..2)
            .flat_map(|chip| {
                (0..Rows::SIZE).flat_map(move |row| {
                    (0..Columns::SIZE / 2)
                        .map(move |column| (row * Columns::SIZE + chip * 2 + column) as f32)
                })
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        super::super::source::tests::assert_prepared_bytes(
            &source.pieces(2).unwrap(),
            2,
            source.len(),
            &expected,
        );
        assert!(source.pieces(4).is_err());
    }

    #[test]
    fn deferred_tied_leaves_build_once_and_share_the_parameter() {
        type Shape = Layout<Width, Out>;
        type Leaf = Cell<bf16, Chips, Shape>;
        type Host = HostTensor<bf16, m![{ Chips }, { Shape }]>;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let source = TensorSource::<bf16, Chips, Shape>::new(move || {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Host::from_vec(vec![
                bf16::from_f32(0.5);
                Chips::SIZE * Shape::SIZE
            ]))
        })
        .with_tie(0);
        let mut ties = TieCache::default();
        let first: Leaf =
            map_source(&source, &mut ties, |host| Cell::prepared(host, "weight")).unwrap();
        let second: Leaf =
            map_source(&source, &mut ties, |host| Cell::prepared(host, "tied")).unwrap();
        drop(ties);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(first.parameter(), second.parameter()));
        assert_eq!(Arc::strong_count(first.parameter()), 2);
        assert_eq!(
            first.parameter().source().len(),
            Shape::SIZE * size_of::<bf16>()
        );
        assert!(first.parameter().owner().is_none());
    }
}
