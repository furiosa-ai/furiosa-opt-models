//! Bind a request's checked block prefix to a feed-forward MLP while preserving owned live results.

use crate::Module;
use crate::load::Load;
use crate::modules::feedforward;
use crate::ops::linear::FusedSwiGlu;
use crate::ops::pointwise::SwiGlu;
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

/// Execute a gated MLP over a checked block prefix, routing gate/up through [`FusedSwiGlu`].
///
/// The environment is `(&prefix, env)`. Loading and residency preserve the wrapped child's
/// existing names and leaf identities.
#[derive(Clone, Copy, DeviceSend, Load, Residency)]
#[residency(children(M))]
pub struct Prefix<M>(
    #[load(rename = "")]
    #[residency(transparent)]
    pub M,
);

impl<I, M> !crate::Op<I> for Prefix<M> {}

impl<
    'i,
    'p,
    's,
    W: AxisName,
    F: AxisName,
    R: AxisName,
    B: AxisName,
    Chips: M,
    Up,
    Down,
    UpState,
    DownState,
    E: Copy,
>
    Module<
        &'i Live<HbmTensor<bf16, Chips, m![R, W]>, R>,
        (&'p BlockPrefix<(), R, B>, E),
        &'s mut (UpState, ((), DownState)),
    > for Prefix<feedforward::Mlp<Up, SwiGlu, Down>>
where
    Up: for<'v> Module<
            FusedSwiGlu<'v, R, B, W, Chips>,
            E,
            &'s mut UpState,
            Output = Live<HbmTensor<bf16, Chips, m![R, F]>, R>,
        >,
    Down: for<'v> Module<
            &'v BlockPrefix<&'v HbmTensor<bf16, Chips, m![R, F]>, R, B>,
            E,
            &'s mut DownState,
            Output = Live<HbmTensor<bf16, Chips, m![R, W]>, R>,
        >,
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, W]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (prefix, env): (&'p BlockPrefix<(), R, B>, E),
        (up_state, ((), down_state)): &'s mut (UpState, ((), DownState)),
        input: &'i Live<HbmTensor<bf16, Chips, m![R, W]>, R>,
    ) -> Self::Output {
        let rows = prefix.with(input.value());
        let activated = self
            .0
            .0
            .forward(&mut *device, env, up_state, FusedSwiGlu(&rows));
        self.0
            .1
            .1
            .forward(device, env, down_state, &prefix.with(activated.value()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{Checkpoint, Context, LoadError, Named};
    use crate::tensor::memory::Memory;
    use crate::tensor::memory::residency::{Leaves, Path, Visit};
    use std::convert::Infallible;
    use std::sync::Arc;

    struct HostWeight(HostTensor<bf16, m![1]>);

    impl<'a> Load<&'a Checkpoint> for HostWeight {
        fn load(cx: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
            from.host::<bf16, m![1], m![1]>(cx).map(Self)
        }
    }

    impl<'a> Load<&'a HostWeight> for &'a HostWeight {
        fn load(_: &mut Context<'_>, from: &'a HostWeight) -> Result<Self, LoadError> {
            Ok(from)
        }
    }

    struct Sources;

    impl Memory for Sources {
        type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Arc<usize>;
    }

    #[derive(Default)]
    struct Paths(Vec<String>);

    impl Visit<Sources> for Paths {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            _: &Arc<usize>,
            path: Path<'_>,
        ) -> Result<(), Self::Error> {
            self.0.push(path.to_string());
            Ok(())
        }
    }

    impl<'t> Leaves<'t, Sources, Sources> for Paths {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            leaf: &'t Arc<usize>,
            path: Path<'_>,
        ) -> Result<Arc<usize>, Self::Error> {
            self.0.push(path.to_string());
            Ok(Arc::clone(leaf))
        }
    }

    #[test]
    fn residency_adds_no_path_segment_or_new_leaf_identity() {
        type Tree = Prefix<Named<"weight", HbmTensor<bf16, m![1], m![1]>>>;
        let tree: <Tree as Residency>::In<Sources> = Prefix(Named(Arc::new(7)));
        let mut mapped = Paths::default();
        let copy = Tree::map::<Sources, Sources, _>(&tree, &mut mapped, Path::ROOT).unwrap();
        assert_eq!(mapped.0, ["weight"]);
        assert!(Arc::ptr_eq(&tree.0.0, &copy.0.0));
        let mut visited = Paths::default();
        Tree::visit::<Sources, _>(&copy, &mut visited, Path::ROOT).unwrap();
        assert_eq!(visited.0, ["weight"]);
    }

    #[test]
    fn named_host_loading_remains_strict_and_borrowing_keeps_the_child() {
        type Tree = Prefix<Named<"weight", HostWeight>>;
        let mut source = Checkpoint::default();
        source
            .insert(
                "weight",
                safetensors::Dtype::BF16,
                &[1],
                bf16::from_f32(2.0).to_bits().to_le_bytes().to_vec(),
            )
            .unwrap();
        let tree = Tree::load(&mut Context::new(None), &source).unwrap();
        let borrowed =
            Prefix::<Named<"weight", &HostWeight>>::load(&mut Context::new(None), &tree).unwrap();
        assert!(std::ptr::eq(borrowed.0.0, &tree.0.0));
        assert_eq!(tree.0.0.0.into_vec(), [bf16::from_f32(2.0)]);

        source
            .insert("unused", safetensors::Dtype::BF16, &[1], vec![0; 2])
            .unwrap();
        assert!(matches!(
            Tree::load(&mut Context::new(None), &source),
            Err(LoadError::Unexpected(names)) if names == ["unused"]
        ));
        assert!(matches!(
            Tree::load(&mut Context::new(None), &Checkpoint::default()),
            Err(LoadError::Missing(names)) if names == ["weight"]
        ));
    }
}
