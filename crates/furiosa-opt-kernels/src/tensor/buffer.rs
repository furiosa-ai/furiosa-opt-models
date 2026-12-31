//! Tensors that hold nothing yet, for a later transfer or pass to write.

use furiosa_opt_std::prelude::{DmTensor, HbmTensor, M, MaterializableScalar};

/// A tensor whose memory a kernel allocates by its type alone.
pub trait Storage {
    fn alloc() -> Self;
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M> Storage
    for DmTensor<D, Chip, Cluster, Slice, Elem>
{
    #[inline(always)]
    fn alloc() -> Self {
        Self::new()
    }
}

impl<D: MaterializableScalar, Chip: M, Elem: M> Storage for HbmTensor<D, Chip, Elem> {
    #[inline(always)]
    fn alloc() -> Self {
        Self::new()
    }
}

/// A `T` whose contents are unwritten.
#[inline(always)]
pub fn alloc<T: Storage>() -> T {
    T::alloc()
}

/// [`alloc`] in data memory.
#[inline(always)]
pub fn dm<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M>()
-> DmTensor<D, Chip, Cluster, Slice, Elem> {
    alloc()
}

/// [`alloc`] in HBM.
#[inline(always)]
pub fn hbm<D: MaterializableScalar, Chip: M, Elem: M>() -> HbmTensor<D, Chip, Elem> {
    alloc()
}
