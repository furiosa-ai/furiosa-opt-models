use crate::ops::functional::linear;
use crate::ops::functional::linear::kernel::Tiling;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Query, key and value weights of scalar `D` joined in memory `X` as `S`, each head's rows in that
/// order.
#[derive(DeviceSend)]
pub struct Packed<KvHeads: AxisName, S: M + 'static, X: Memory, D: MaterializableScalar = bf16>(
    pub X::Tensor<D, m![1], S>,
    pub PhantomData<KvHeads>,
);

/// A projection form reads the joined weight it holds, owned or borrowed.
impl<KvHeads: AxisName, S: M + 'static, X: Memory, D: MaterializableScalar>
    Borrow<HbmTensor<D, m![1], S>> for Packed<KvHeads, S, X, D>
where
    X::Tensor<D, m![1], S>: Borrow<HbmTensor<D, m![1], S>>,
{
    fn borrow(&self) -> &HbmTensor<D, m![1], S> {
        self.0.borrow()
    }
}

/// A packed weight in row-major `[rows, inputs]` order reads as the tensor it holds.
impl<KvHeads: AxisName, S: M + 'static, X: Memory, D: MaterializableScalar> linear::Matrix
    for Packed<KvHeads, S, X, D>
where
    X::Tensor<D, m![1], S>: linear::Matrix,
{
    type In = <X::Tensor<D, m![1], S> as linear::Matrix>::In;
    type Out = <X::Tensor<D, m![1], S> as linear::Matrix>::Out;

    fn tile<T: Tiling<Self::In, Self::Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, m![1], T::Cluster, T::Slices, m![{ T::Rows }, { T::Inputs }]> {
        self.0.tile::<T>(device, at)
    }
}
