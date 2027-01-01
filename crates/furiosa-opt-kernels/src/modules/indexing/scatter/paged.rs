//! A launch's key and value rows written into the pages that attention reads them from.

use super::Scatter;
use crate::Module;
use crate::functional::embedding::scatter;
use crate::tensor::cache::{Block, Blocks, Cache, Layer, LayerPool};
use crate::tensor::{Chip, live::Live, prelude::*};
use std::ops::Range;

impl<Reach: AxisName, Heads: AxisName, Head: AxisName, R: AxisName, Chips: M + 'static>
    Module<(
        Layer<&mut Blocks<Heads, Head, Block, bf16, Chips>>,
        &HbmTensor<i32, Chips, m![Reach]>,
        Live<(), R>,
        (
            &HbmTensor<bf16, Chips, m![Reach, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![Reach, Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        args: (
            Layer<&mut Blocks<Heads, Head, Block, bf16, Chips>>,
            &HbmTensor<i32, Chips, m![Reach]>,
            Live<(), R>,
            (
                &HbmTensor<bf16, Chips, m![Reach, Heads, Head]>,
                &HbmTensor<bf16, Chips, m![Reach, Heads, Head]>,
            ),
        ),
    ) {
        scatter(device, args)
    }
}

/// The live rows of a launch written into the range of layer `.2`.
impl<'a, Reach: AxisName, Heads: AxisName, Head: AxisName, R: AxisName>
    Module<(
        Cache<'a, Heads, Head, Reach, R>,
        (
            &HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
            &HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
        ),
        usize,
    )> for Scatter
{
    type Output = Cache<'a, Heads, Head, Reach, R>;

    fn forward(
        &self,
        device: &mut Device,
        (cache, rows, layer): (
            Cache<'a, Heads, Head, Reach, R>,
            (
                &HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
                &HbmTensor<bf16, Chip, m![Reach, Heads, Head]>,
            ),
            usize,
        ),
    ) -> Self::Output {
        let pool = Layer {
            blocks: &mut *cache.blocks,
            entry: layer * cache.stride,
        };
        self.forward(device, (pool, cache.slots, cache.rows, rows));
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
        LayerPool<'a, Heads, Head, f8e4m3, Chips>,
        &HbmTensor<i32, Chips, m![SlotsCap]>,
        (
            &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
        (usize, Range<usize>),
    )> for Scatter
{
    type Output = LayerPool<'a, Heads, Head, f8e4m3, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (pool, slots, rows, at): (
            LayerPool<'a, Heads, Head, f8e4m3, Chips>,
            &HbmTensor<i32, Chips, m![SlotsCap]>,
            (
                &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
            (usize, Range<usize>),
        ),
    ) -> Self::Output {
        scatter(device, (pool, slots, rows, at))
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
        LayerPool<'a, Heads, Head, f8e4m3, Chips>,
        &HbmTensor<i32, Chips, m![SlotsCap]>,
        (
            &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
        (usize, usize),
    )> for Scatter
{
    type Output = LayerPool<'a, Heads, Head, f8e4m3, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (pool, slots, rows, at): (
            LayerPool<'a, Heads, Head, f8e4m3, Chips>,
            &HbmTensor<i32, Chips, m![SlotsCap]>,
            (
                &'k HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &'v HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
            (usize, usize),
        ),
    ) -> Self::Output {
        scatter(device, (pool, slots, rows, at))
    }
}
