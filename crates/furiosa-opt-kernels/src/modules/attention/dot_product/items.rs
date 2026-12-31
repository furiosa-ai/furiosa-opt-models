//! Decode attention over work items.

#![allow(private_bounds, private_interfaces)]

use crate::Module;
use crate::functional::attention::full::paged::gqa::items::{Items, Shape};
use crate::functional::attention::full::paged::{LayerPool, Records};
use crate::functional::attention::scaled_dot_product_attention;
use crate::modules::attention::dot_product::DotProduct;
use crate::tensor::cache::{Block, Blocks, Layer};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M + 'static,
    Kv: Records,
    Time: AxisName,
    const SCALE: usize,
>
    Module<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<KvHeads, Head, Block, Kv, Chips>,
        &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
    )> for DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    fn forward(
        &self,
        device: &mut Device,
        (query, blocks, items): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<KvHeads, Head, Block, Kv, Chips>,
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
        ),
    ) -> Self::Output {
        let shape = items.shape();
        scaled_dot_product_attention(
            device,
            (query, Layer { blocks, entry: 0 }, items, shape, self.scale),
        )
    }
}

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M + 'static,
    Kv: Records,
    Time: AxisName,
    const SCALE: usize,
>
    Module<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<KvHeads, Head, Block, Kv, Chips>,
        &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
        &Shape<Kv::Shape>,
    )> for DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    fn forward(
        &self,
        device: &mut Device,
        (query, blocks, items, shape): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<KvHeads, Head, Block, Kv, Chips>,
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
            &Shape<Kv::Shape>,
        ),
    ) -> Self::Output {
        scaled_dot_product_attention(
            device,
            (query, Layer { blocks, entry: 0 }, items, *shape, self.scale),
        )
    }
}

impl<
    'a,
    'b,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M + 'static,
    Kv: Records,
    Time: AxisName,
    const SCALE: usize,
>
    Module<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &'a LayerPool<'b, KvHeads, Head, Kv, Chips>,
        (
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
            &Shape<Kv::Shape>,
        ),
        usize,
    )> for DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    fn forward(
        &self,
        device: &mut Device,
        (query, pool, (items, shape), layer): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &'a LayerPool<'b, KvHeads, Head, Kv, Chips>,
            (
                &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
                &Shape<Kv::Shape>,
            ),
            usize,
        ),
    ) -> Self::Output {
        let entry = layer * pool.stride;
        scaled_dot_product_attention(
            device,
            (
                query,
                Layer {
                    blocks: &*pool.blocks,
                    entry,
                },
                items,
                *shape,
                self.scale,
            ),
        )
    }
}

impl<
    'a,
    'b,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    LocalQ: M + 'static,
    Chips: M + 'static,
    Kv: Records,
    Time: AxisName,
    const SCALE: usize,
>
    Module<(
        &HbmTensor<bf16, Chips, m![Rows, { LocalQ }, Head]>,
        &'a LayerPool<'b, KvHeads, Head, Kv, Chips>,
        (
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
            &Shape<Kv::Shape>,
        ),
        usize,
    )> for DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, { LocalQ }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (query, pool, (items, shape), layer): (
            &HbmTensor<bf16, Chips, m![Rows, { LocalQ }, Head]>,
            &'a LayerPool<'b, KvHeads, Head, Kv, Chips>,
            (
                &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
                &Shape<Kv::Shape>,
            ),
            usize,
        ),
    ) -> Self::Output {
        scaled_dot_product_attention(
            device,
            (
                query,
                Layer {
                    blocks: &*pool.blocks,
                    entry: layer * pool.stride,
                },
                items,
                *shape,
                self.scale,
            ),
        )
    }
}
