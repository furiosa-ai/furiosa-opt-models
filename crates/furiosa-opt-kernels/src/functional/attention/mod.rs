//! Scaled dot-product attention: each query's softmax-weighted values over the keys it sees.

use crate::functional::linear;
use crate::tensor::layout::RowGroups as Layout;
use crate::tensor::{Chip, prelude::*};

pub mod full;
mod softmax {
    pub(super) mod merge;
}
pub mod table;

/// What grouped-query attention returns on chip.
pub(crate) mod gqa {
    use super::{Layout, RowGroups};
    use crate::tensor::{Chip, prelude::*};

    /// Every head's attention over its values, one slice per lane and head.
    pub(crate) type Attended<Rows, KvHeads, Groups, Head> = DmTensor<
        bf16,
        Chip,
        m![{ Layout<Rows>::Lanes } # 8 / 4],
        m![KvHeads, { Layout<Rows>::Lanes } # 8 % 4, 1 # 8],
        m![{ RowGroups<Rows, Groups> }, Head],
    >;
}

/// Waves of each domain of a decode launch's items.
pub(crate) const WAVES: usize = 128;

/// Wide item slots, each an item's f32 output and log-sum-exp a merge reads.
pub(crate) const SLOTS: usize = 2048;

/// Wide rows a launch holds, each a merge job.
pub(crate) const DECODES: usize = 1024;

/// Items a merge combines into one row.
pub(crate) const INPUTS: usize = 64;

/// Queries, the keys and values they see and the multiplier of their scores, by how the history lies:
/// [`scaled_dot_product_attention`].
pub trait ScaledDotProductAttention {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

pub(crate) type Rows<D, Count, Width, Chips = m![1]> = HbmTensor<D, Chips, m![Count, Width]>;
pub(crate) type Scale = HbmTensor<f32, m![1], m![1]>;

/// Width constructors a model module names its attention widths with; head counts, head width
/// and window envelope are the model's own.
pub mod geometry {
    use crate::tensor::prelude::*;
    pub use crate::tensor::scalar::scale;

    /// Hidden feature width of a decoder.
    #[derive(Clone, Debug)]
    pub struct Hidden<const N: usize>;

    impl<const N: usize> AxisName for Hidden<N> {
        const NAME: Ident = Ident::new("Hidden");
        const SIZE: usize = N;
    }

    /// Rows of a token table: `vocab_size` tokens.
    #[derive(Clone, Debug)]
    pub struct Vocabulary<const N: usize>;

    impl<const N: usize> AxisName for Vocabulary<N> {
        const NAME: Ident = Ident::new("Vocabulary");
        const SIZE: usize = N;
    }

    /// Attention heads of a layer, or its key and value heads.
    #[derive(Clone, Debug)]
    pub struct Heads<const N: usize>;

    impl<const N: usize> AxisName for Heads<N> {
        const NAME: Ident = Ident::new("Heads");
        const SIZE: usize = N;
    }

    /// Features of a head.
    #[derive(Clone, Debug)]
    pub struct Head<const N: usize>;

    impl<const N: usize> AxisName for Head<N> {
        const NAME: Ident = Ident::new("Head");
        const SIZE: usize = N;
    }

    /// Leading features of a head that rotate.
    #[derive(Clone, Debug)]
    pub struct Rotated<const N: usize>;

    impl<const N: usize> AxisName for Rotated<N> {
        const NAME: Ident = Ident::new("Rotated");
        const SIZE: usize = N;
    }

    /// Total feature width across all key heads, or all value heads.
    #[derive(Clone, Debug)]
    pub struct KvWidth<const N: usize>;

    impl<const N: usize> AxisName for KvWidth<N> {
        const NAME: Ident = Ident::new("KvWidth");
        const SIZE: usize = N;
    }

    /// Cache windows a layer's history spans.
    #[derive(Clone, Debug)]
    pub struct Windows<const N: usize>;

    impl<const N: usize> AxisName for Windows<N> {
        const NAME: Ident = Ident::new("Windows");
        const SIZE: usize = N;
    }

    /// Total feature width across all query heads.
    #[derive(Clone, Debug)]
    pub struct QueryWidth<const N: usize>;

    impl<const N: usize> AxisName for QueryWidth<N> {
        const NAME: Ident = Ident::new("QWidth");
        const SIZE: usize = N;
    }

    /// Query heads of a row: `num_attention_heads`.
    #[derive(Clone, Debug)]
    pub struct QueryHeads<const N: usize>;

    impl<const N: usize> AxisName for QueryHeads<N> {
        const NAME: Ident = Ident::new("QueryHeads");
        const SIZE: usize = N;
    }

    /// Query heads sharing one key/value head.
    #[derive(Clone, Debug)]
    pub struct QueryGroups<const N: usize>;

    impl<const N: usize> AxisName for QueryGroups<N> {
        const NAME: Ident = Ident::new("Groups");
        const SIZE: usize = N;
    }
}

/// One slice per lane and KV head, holding the head's query rows or its key or value row of each
/// row group; a row's key and value scatter from here, so its group stays in the element. Fewer
/// than eight KV heads leave the slices of the absent ones empty.
pub(super) type HeadSlice<Rows, KvHeads> = m![{ Layout<Rows>::Lanes } # 8, KvHeads # 8, 1 # 4];

pub(super) type RowGroups<Rows, Group> = m![{ linear::Groups<Rows> }, Group];

/// The query heads of each of `Rows` rows as attention reads them.
pub type Heads<Rows, KvHeads, Group, Head> =
    DmTensor<bf16, Chip, m![1 # 2], HeadSlice<Rows, KvHeads>, m![{ RowGroups<Rows, Group> }, Head]>;

/// `softmax(scale * q kᵀ) v` over the keys that each query sees.
#[inline(always)]
pub fn scaled_dot_product_attention<A: ScaledDotProductAttention>(
    device: &mut Device,
    args: A,
) -> A::Output {
    args.execute(device)
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::tensor::cache;
    use furiosa_opt_std::prelude::*;

    // The geometry attention tests run at: eight KV heads of 128 channels and 80 windows.
    axes![KvHeads = 8, Head = 128, Chunks = 80];

    pub(crate) type Blocks = cache::Blocks<KvHeads, Head>;
}
