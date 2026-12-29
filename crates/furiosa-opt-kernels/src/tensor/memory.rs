//! Memories of weight trees, and the axis that stacks a tree's layers.
//!
//! - A tree is generic over its memory `X: Memory`; each of its leaves is an
//!   `X::Tensor<D, Chip, Element>` of scalar `D`, chip mapping `Chip` and element mapping `Element`.
//! - [`Dram`] owns every leaf in device memory, and `&X` borrows the leaves of a tree in `X`.
//! - `(Depth<N>, X)` holds `N` layers of a tree as one: each leaf is one tensor of `X` with
//!   [`Depth`] as its outermost axis, and [`Depth::layer`] is one layer of it.

use furiosa_opt_std::prelude::{
    AxisName, Broadcast, HbmTensor, Ident, M, MaterializableScalar, Padding, PaddingKind, Pair,
    Resize, Symbol, m,
};

/// One signed token, position or segment index per row of `Count`.
pub type Ids<Count> = HbmTensor<i32, m![1], m![Count]>;

/// `Count` rows of `Width` features, a copy on each chip of `Chip`.
pub type Rows<D, Count, Width, Chip = m![1]> = HbmTensor<D, Chip, m![Count, Width]>;

/// A memory as a type family: one tensor type for each scalar, chip mapping and element mapping.
pub trait Memory {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>;
}

/// Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dram;

impl Memory for Dram {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        HbmTensor<D, Chip, Element>;
}

impl<'a, X: Memory> Memory for &'a X {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        &'a X::Tensor<D, Chip, Element>;
}

/// The layers of a stack, its outermost axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depth<const N: usize>;

impl<const N: usize> AxisName for Depth<N> {
    const NAME: Ident = Ident::new("Depth");
    const SIZE: usize = N;
}

impl<const N: usize> Depth<N> {
    /// Layer `at` of `stack`, sharing its storage.
    pub fn layer<D: MaterializableScalar, Chip: M, Element: M>(
        stack: &HbmTensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>,
        at: usize,
    ) -> HbmTensor<D, Chip, Element> {
        // SAFETY: parameters are read-only; the selected outer-axis tile retains one layer's order.
        unsafe {
            stack
                .view()
                .tile::<m![{ Symbol<Depth<N>> }], 1, m![
                    { Symbol<Depth<N>> } = 1 # ({ Symbol<Depth<N>> }),
                    { Element }
                ]>(at)
                .alias::<Chip, Element>()
        }
    }
}

/// A stack in `X`: every leaf holds its `N` layers one after another.
impl<const N: usize, X: Memory> Memory for (Depth<N>, X) {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        X::Tensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>;
}
