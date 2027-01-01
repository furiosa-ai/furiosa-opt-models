//! Scaled dot-product attention as one layer; a submodule for each kind of history it attends.

use crate::Module;
use crate::functional::attention::table::{KeyValue, Read};
use crate::functional::attention::{Rows, Scale};
use crate::functional::embedding::gather::RowStorage;
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::{memory::Transfer, prelude::*, scalar::F32};
use std::marker::PhantomData;

mod items;
mod paged;

/// Scaled dot-product attention `softmax(scale * QK^T) V` over the keys each query sees, query
/// heads grouped over key/value heads.
#[derive(DeviceSend, Transfer)]
pub struct DotProduct<Heads = usize, Scale = f64> {
    /// Query-head geometry.
    pub heads: Heads,
    /// Multiplier applied to query/key scores before additive bias.
    pub scale: Scale,
}

/// The attention a kernel compiles whole: its heads a type and its scale a compile-time FP32.
impl<Heads, const BITS: usize> Default for DotProduct<PhantomData<Heads>, F32<BITS>> {
    fn default() -> Self {
        Self {
            heads: PhantomData,
            scale: F32,
        }
    }
}

impl<
    D: Scalar,
    Width: AxisName,
    KvWidth: AxisName,
    Queries: AxisName,
    Keys: AxisName,
    Heads: AxisName,
    Bias,
>
    Module<(
        &Rows<D, Queries, Width>,
        &Rows<D, Keys, KvWidth>,
        &Rows<D, Keys, KvWidth>,
        Bias,
    )> for DotProduct<PhantomData<Heads>, Scale>
{
    type Output = Rows<D, Queries, Width>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &Rows<D, Queries, Width>,
            &Rows<D, Keys, KvWidth>,
            &Rows<D, Keys, KvWidth>,
            Bias,
        ),
    ) -> Self::Output {
        const {
            assert!(Heads::SIZE > 0 && Width::SIZE > 0 && Width::SIZE % Heads::SIZE == 0);
            assert!(KvWidth::SIZE > 0 && KvWidth::SIZE % (Width::SIZE / Heads::SIZE) == 0);
            assert!(Width::SIZE % KvWidth::SIZE == 0);
        }
        todo!("NPU scaled dot-product attention with broadcast additive bias")
    }
}

impl<
    D: Scalar,
    Width: AxisName,
    KvWidth: AxisName,
    Queries: AxisName,
    Keys: AxisName,
    Heads: AxisName,
>
    Module<(
        &Rows<D, Queries, Width>,
        &Rows<D, Keys, KvWidth>,
        &Rows<D, Keys, KvWidth>,
    )> for DotProduct<PhantomData<Heads>, Scale>
{
    type Output = Rows<D, Queries, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value): (
            &Rows<D, Queries, Width>,
            &Rows<D, Keys, KvWidth>,
            &Rows<D, Keys, KvWidth>,
        ),
    ) -> Self::Output {
        self.forward(device, (query, key, value, ()))
    }
}

impl<D: Scalar, W: AxisName, R: AxisName, H: AxisName>
    Module<&(Rows<D, R, W>, Rows<D, R, W>, Rows<D, R, W>)> for DotProduct<PhantomData<H>, Scale>
{
    type Output = Rows<D, R, W>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value): &(Rows<D, R, W>, Rows<D, R, W>, Rows<D, R, W>),
    ) -> Self::Output {
        self.forward(device, (query, key, value))
    }
}

impl<'k, 'v, D: Scalar, W: AxisName, K: AxisName, Q: AxisName, H: AxisName>
    Module<(
        &Rows<D, Q, W>,
        &&'k RowStorage<K, D>,
        &&'v RowStorage<K, D>,
        &Read<'_>,
    )> for DotProduct<PhantomData<H>, Scale>
{
    type Output = Rows<D, Q, W>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &Rows<D, Q, W>,
            &&'k RowStorage<K, D>,
            &&'v RowStorage<K, D>,
            &Read<'_>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                H::SIZE > 0
                    && W::SIZE > 0
                    && W::SIZE % H::SIZE == 0
                    && K::SIZE > 0
                    && K::SIZE % (W::SIZE / H::SIZE) == 0
                    && W::SIZE % K::SIZE == 0
            );
        }
        todo!(
            "NPU indexed attention over the first count physical offsets; bias is query-major, empty/all-masked rows return zero, chunks share one softmax denominator"
        )
    }
}

impl<D: Scalar, W: AxisName, K: AxisName, Q: AxisName, H: AxisName>
    Module<(&Rows<D, Q, W>, &KeyValue<RowStorage<K, D>>, &Read<'_>)>
    for DotProduct<PhantomData<H>, Scale>
{
    type Output = Rows<D, Q, W>;

    fn forward(
        &self,
        device: &mut Device,
        (query, cache, read): (&Rows<D, Q, W>, &KeyValue<RowStorage<K, D>>, &Read<'_>),
    ) -> Self::Output {
        self.forward(device, (query, &&cache.0, &&cache.1, read))
    }
}

/// One row's query heads over the history its cache blocks hold.
impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Queries: AxisName,
    D: Scalar,
    Chips: M,
    const SCALE: usize,
>
    Module<(
        &HbmTensor<bf16, Chips, m![Queries, Head]>,
        &Blocks<KvHeads, Head, Block, D, Chips>,
        &Read<'_, Chips>,
    )> for DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>
{
    type Output = HbmTensor<bf16, Chips, m![Queries, Head]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<bf16, Chips, m![Queries, Head]>,
            &Blocks<KvHeads, Head, Block, D, Chips>,
            &Read<'_, Chips>,
        ),
    ) -> Self::Output {
        const { assert!(Queries::SIZE == KvHeads::SIZE * Groups::SIZE) }
        todo!(
            "NPU grouped-query attention of one row over the cache rows at the given byte offsets"
        )
    }
}
