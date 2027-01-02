//! Tensors that hold nothing yet, for a later transfer or pass to write.

use furiosa_opt_std::prelude::{DmTensor, HbmTensor, M, MaterializableScalar};

/// A tensor whose memory a kernel allocates by its type alone.
pub trait Storage {
    fn alloc() -> Self;
}

impl<D: MaterializableScalar, P: M, C: M, S: M, E: M> Storage for DmTensor<D, P, C, S, E> {
    #[inline(always)]
    fn alloc() -> Self {
        Self::new()
    }
}

impl<D: MaterializableScalar, P: M, E: M> Storage for HbmTensor<D, P, E> {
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
pub fn dm<D: MaterializableScalar, P: M, C: M, S: M, E: M>() -> DmTensor<D, P, C, S, E> {
    alloc()
}

/// [`alloc`] in HBM.
#[inline(always)]
pub fn hbm<D: MaterializableScalar, P: M, E: M>() -> HbmTensor<D, P, E> {
    alloc()
}
