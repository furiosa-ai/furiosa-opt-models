//! A launch's key and value rows written into the pages that attention reads them from.

use super::Scatter;
use crate::Module;
use crate::functional::attention;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::Rows;
use crate::tensor::Chip;
use crate::tensor::cache::Layer;
use furiosa_opt_std::prelude::*;
use std::ops::Range;

impl<Reach: AxisName, Heads: AxisName, Head: AxisName, R: AxisName, Chips: M + 'static>
    Module<Rows<'_, Reach, Heads, Head, R, Chips>> for Scatter
{
    type Output = ();

    fn forward(&self, device: &mut Device, rows: Rows<'_, Reach, Heads, Head, R, Chips>) {
        scatter::scatter_rows(device, rows)
    }
}

impl<
    'a,
    'k,
    'v,
    'c,
    'w,
    Reach: AxisName,
    Sequences: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    Cap: AxisName,
>
    Module<(
        attention::full::paged::Cache<'a, Heads, Head, Reach, Cap>,
        (
            &'k HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
            &'v HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
        ),
        &'c attention::full::paged::Context<'w, Sequences, Heads, Groups, Head, Waves, W, Cap>,
        usize,
    )> for Scatter
{
    type Output = attention::full::paged::Cache<'a, Heads, Head, Reach, Cap>;

    fn forward(
        &self,
        device: &mut Device,
        (cache, pair, _work, layer): (
            attention::full::paged::Cache<'a, Heads, Head, Reach, Cap>,
            (
                &'k HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
                &'v HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
            ),
            &'c attention::full::paged::Context<'w, Sequences, Heads, Groups, Head, Waves, W, Cap>,
            usize,
        ),
    ) -> Self::Output {
        self.forward(
            device,
            Rows {
                pair,
                slot: cache.slots,
                rows: cache.rows,
                pool: Layer {
                    blocks: cache.blocks,
                    entry: layer * cache.stride,
                },
            },
        );
        cache
    }
}

impl<
    'a,
    'k,
    'v,
    R: AxisName,
    SlotsCap: AxisName,
    Heads: AxisName,
    Head: AxisName,
    Chips: M + 'static,
>
    Module<(
        attention::full::paged::LayerPool<'a, Heads, Head, f8e4m3, Chips>,
        &HbmTensor<i32, Chips, m![SlotsCap]>,
        (
            &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
        (usize, Range<usize>),
    )> for Scatter
{
    type Output = attention::full::paged::LayerPool<'a, Heads, Head, f8e4m3, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (pool, slots, rows, at): (
            attention::full::paged::LayerPool<'a, Heads, Head, f8e4m3, Chips>,
            &HbmTensor<i32, Chips, m![SlotsCap]>,
            (
                &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
            (usize, Range<usize>),
        ),
    ) -> Self::Output {
        scatter::scatter_codes(device, pool, slots, rows, at)
    }
}

impl<
    'a,
    'k,
    'v,
    R: AxisName,
    SlotsCap: AxisName,
    Heads: AxisName,
    Head: AxisName,
    Chips: M + 'static,
>
    Module<(
        attention::full::paged::LayerPool<'a, Heads, Head, f8e4m3, Chips>,
        &HbmTensor<i32, Chips, m![SlotsCap]>,
        (
            &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
        (usize, usize),
    )> for Scatter
{
    type Output = attention::full::paged::LayerPool<'a, Heads, Head, f8e4m3, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (pool, slots, rows, at): (
            attention::full::paged::LayerPool<'a, Heads, Head, f8e4m3, Chips>,
            &HbmTensor<i32, Chips, m![SlotsCap]>,
            (
                &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
            (usize, usize),
        ),
    ) -> Self::Output {
        scatter::scatter_code_tile(device, pool, slots, rows, at)
    }
}
