//! Rows written by index.

use crate::Module;
use crate::functional::attention;
use crate::functional::attention::table;
use crate::functional::attention::table::{Access, Length, Offsets};
use crate::functional::embedding::gather::RowStorage;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::{HiddenRows, Rows, Slots};
use crate::functional::linear::argmax::Selected;
use crate::functional::normalization::Spread;
use crate::primitives::hardware::layout::{Single, Tile};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::cache::{Block, Blocks, KeyValue, Layer};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::ops::Range;

/// Write key and value rows to distinct physical byte offsets, bounded by the supplied count.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Scatter;

/// Store rows in HBM: projection feature slices as contiguous BF16 rows, a selection's tokens, or
/// a tensor or a tile of rows into storage its caller owns.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Store;

impl<Width: AxisName, Rows: AxisName, Chips: M + 'static> Module<&Spread<Width, Rows, Chips>>
    for Store
{
    type Output = HiddenRows<Chips, Width, Rows>;

    fn forward(&self, device: &mut Device, input: &Spread<Width, Rows, Chips>) -> Self::Output {
        scatter::store_spread(device, input)
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        (&Spread<Width, Rows, Chips>, Live<(), Rows>),
        &mut HiddenRows<Chips, Width, Rows>,
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (rows, output): (
            (&Spread<Width, Rows, Chips>, Live<(), Rows>),
            &mut HiddenRows<Chips, Width, Rows>,
        ),
    ) {
        scatter::store_live(device, rows, output)
    }
}

/// Only the live rows, into a new place.
impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(&Spread<Width, Rows, Chips>, Live<(), Rows>)> for Store
{
    type Output = HiddenRows<Chips, Width, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: (&Spread<Width, Rows, Chips>, Live<(), Rows>),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&Live<Spread<Width, Rows, Chips>, Rows>> for Store
{
    type Output = HiddenRows<Chips, Width, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Self::Output {
        self.forward(device, (input.value(), input.with(())))
    }
}

impl<D: MaterializableScalar, Chips: M, E: M>
    Module<(&HbmTensor<D, Chips, E>, &mut HbmTensor<D, Chips, E>)> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (&HbmTensor<D, Chips, E>, &mut HbmTensor<D, Chips, E>),
    ) {
        scatter::store(device, input, output)
    }
}

impl<D: MaterializableScalar, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<(
        &Live<&HbmTensor<D, C, m![R, W]>, R, B>,
        &mut HbmTensor<D, C, m![R, W]>,
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &Live<&HbmTensor<D, C, m![R, W]>, R, B>,
            &mut HbmTensor<D, C, m![R, W]>,
        ),
    ) {
        scatter::store_prefix(device, input, output)
    }
}

impl<D: MaterializableScalar, R: AxisName, S: AxisName, const N: usize, Chips: M + 'static>
    Module<(
        &HbmTensor<D, Chips, m![{ Symbol<Tile<R, N>> }, S]>,
        (&mut HbmTensor<D, Chips, m![R, S]>, usize),
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, target): (
            &HbmTensor<D, Chips, m![{ Symbol<Tile<R, N>> }, S]>,
            (&mut HbmTensor<D, Chips, m![R, S]>, usize),
        ),
    ) {
        scatter::store_tile(device, tile, target)
    }
}

impl<R: AxisName, Chips: M + 'static> Module<&Selected<R, Chips>> for Store {
    type Output = HbmTensor<i32, Chips, m![R]>;

    fn forward(&self, device: &mut Device, tokens: &Selected<R, Chips>) -> Self::Output {
        scatter::store_chosen(device, tokens)
    }
}

impl<R: AxisName, Capacity: AxisName, Chips: M + 'static>
    Module<(
        &Selected<R, Chips>,
        (&mut HbmTensor<i32, Chips, m![Capacity]>, usize),
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tokens, target): (
            &Selected<R, Chips>,
            (&mut HbmTensor<i32, Chips, m![Capacity]>, usize),
        ),
    ) {
        scatter::store_chosen_at(device, tokens, target)
    }
}

/// A tile's live rows into storage its caller owns, so a launch stores its tiles in turn.
impl<Width: AxisName, Rows: AxisName, Chips: M + 'static>
    crate::Module<(
        &Live<Spread<Width, Rows, Chips>, Rows>,
        &mut HiddenRows<Chips, Width, Rows>,
    )> for Store
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &Live<Spread<Width, Rows, Chips>, Rows>,
            &mut HiddenRows<Chips, Width, Rows>,
        ),
    ) {
        crate::Module::forward(self, device, ((input.value(), input.with(())), output));
    }
}

/// The offsets and count are owned or borrowed, so a count every layer shares stays one operand.
impl<
    Width: AxisName,
    Rows: AxisName,
    D: MaterializableScalar,
    O: Borrow<Offsets<Rows, Chips>>,
    L: Borrow<Length<Chips>>,
    Chips: M + 'static,
>
    Module<(
        &mut table::KeyValue<RowStorage<Width, D, Chips>>,
        &(O, L),
        (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (cache, (offsets, count), (keys, values)): (
            &mut table::KeyValue<RowStorage<Width, D, Chips>>,
            &(O, L),
            (
                &HbmTensor<D, Chips, m![Rows, Width]>,
                &HbmTensor<D, Chips, m![Rows, Width]>,
            ),
        ),
    ) {
        let (offsets, count): (&Offsets<Rows, Chips>, &Length<Chips>) =
            (offsets.borrow(), count.borrow());
        self.forward(&mut *device, (&mut cache.0, &offsets.0, count, keys));
        self.forward(device, (&mut cache.1, &offsets.1, count, values));
    }
}

impl<Width: AxisName, Rows: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut Access<Width, Rows, D, Chips>,
        &HbmTensor<D, Chips, m![Rows, Width]>,
        &HbmTensor<D, Chips, m![Rows, Width]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (cache, keys, values): (
            &mut Access<Width, Rows, D, Chips>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
        ),
    ) {
        self.forward(device, (&mut cache.0, &cache.1, (keys, values)))
    }
}

impl<W: AxisName, N: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut (
            &mut table::KeyValue<RowStorage<W, D, Chips>>,
            &(Offsets<N, Chips>, Length<Chips>),
        ),
        &HbmTensor<D, Chips, m![N, W]>,
        &HbmTensor<D, Chips, m![N, W]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((cache, write), keys, values): (
            &mut (
                &mut table::KeyValue<RowStorage<W, D, Chips>>,
                &(Offsets<N, Chips>, Length<Chips>),
            ),
            &HbmTensor<D, Chips, m![N, W]>,
            &HbmTensor<D, Chips, m![N, W]>,
        ),
    ) {
        self.forward(device, (&mut **cache, *write, (keys, values)))
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut RowStorage<W, D, Chips>,
        &(Offsets<Q, Chips>, Length<Chips>),
        &HbmTensor<D, Chips, m![Q, W]>,
        &HbmTensor<D, Chips, m![Q, W]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (storage, write, keys, values): (
            &mut RowStorage<W, D, Chips>,
            &(Offsets<Q, Chips>, Length<Chips>),
            &HbmTensor<D, Chips, m![Q, W]>,
            &HbmTensor<D, Chips, m![Q, W]>,
        ),
    ) {
        self.forward(device, (storage, write, (keys, values)))
    }
}

impl<
    R: M,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Spread: M,
>
    Module<(
        &mut Blocks<Heads, Head, Block, D, Chips>,
        &HbmTensor<i32, Chips, R>,
        &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![{ R }, KeyValue, Head]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slot, token): (
            &mut Blocks<Heads, Head, Block, D, Chips>,
            &HbmTensor<i32, Chips, R>,
            &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![{ R }, KeyValue, Head]>,
        ),
    ) {
        scatter::scatter_pairs(device, layer, slot, token)
    }
}

impl<Heads: AxisName, Head: AxisName, D: MaterializableScalar, Chips: M>
    Module<(
        &mut Blocks<Heads, Head, Block, D, Chips>,
        &HbmTensor<i32, Chips, m![1]>,
        (
            &HbmTensor<D, Chips, m![Heads, Head]>,
            &HbmTensor<D, Chips, m![Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slot, (key, value)): (
            &mut Blocks<Heads, Head, Block, D, Chips>,
            &HbmTensor<i32, Chips, m![1]>,
            (
                &HbmTensor<D, Chips, m![Heads, Head]>,
                &HbmTensor<D, Chips, m![Heads, Head]>,
            ),
        ),
    ) {
        type Slices<Heads> = m![Heads, 1 # (256 / Heads)];
        let mut token: DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![1, KeyValue, Head]> =
            DmTensor::new();
        let key = contramap::<
            DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, key);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head]>(0),
            ),
        );
        let value = contramap::<
            DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, value);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head]>(1),
            ),
        );
        self.forward(device, (layer, slot, &token))
    }
}

impl<
    R: AxisName,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Spread: M,
>
    Module<(
        &mut Blocks<Heads, Head, Block, D, Chips>,
        Slots<'_, R, Chips>,
        &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![R, KeyValue, Head]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, token): (
            &mut Blocks<Heads, Head, Block, D, Chips>,
            Slots<'_, R, Chips>,
            &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![R, KeyValue, Head]>,
        ),
    ) {
        scatter::scatter_live_pairs(device, layer, slots, token)
    }
}

/// Rows spread over the lanes of each head's slices, as the dense projection leaves them: each
/// row's key and value move beside each other into the row's token, then only the live rows write.
impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        Slots<'_, R, Chips>,
        (
            &attention::Heads<R, Heads, Single, Head>,
            &attention::Heads<R, Heads, Single, Head>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, (key, value)): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            Slots<'_, R, Chips>,
            (
                &attention::Heads<R, Heads, Single, Head>,
                &attention::Heads<R, Heads, Single, Head>,
            ),
        ),
    ) {
        let mut token: DmTensor<
            bf16,
            Chips,
            m![1 # 2],
            m![Heads, 1 # (256 / Heads)],
            m![R, KeyValue, Head],
        > = DmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![R, KeyValue = 1 #{!} 2, Head]>(0),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![R, KeyValue = 1 #{!} 2, Head]>(1),
            ),
        );
        self.forward(device, (layer, slots, &token))
    }
}

/// A launch's keys and values as attention projects them: only the live rows write, each into the
/// slot the write operand names for it, in the layer's blocks.
impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        (
            &Live<attention::Heads<R, Heads, Single, Head>, R>,
            &Live<attention::Heads<R, Heads, Single, Head>, R>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slot, (key, value)): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            &HbmTensor<i32, Chips, m![R]>,
            (
                &Live<attention::Heads<R, Heads, Single, Head>, R>,
                &Live<attention::Heads<R, Heads, Single, Head>, R>,
            ),
        ),
    ) {
        self.forward(
            device,
            (layer, (slot, key.with(())), (key.value(), value.value())),
        )
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut RowStorage<W, D, Chips>,
        &HbmTensor<i32, Chips, m![Q]>,
        &Length<Chips>,
        &HbmTensor<D, Chips, m![Q, W]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &mut RowStorage<W, D, Chips>,
            &HbmTensor<i32, Chips, m![Q]>,
            &Length<Chips>,
            &HbmTensor<D, Chips, m![Q, W]>,
        ),
    ) {
        todo!("NPU scatter of only the first count rows to distinct physical byte offsets")
    }
}

impl<W: AxisName, Q: AxisName, D: MaterializableScalar, Chips: M + 'static>
    Module<(
        &mut RowStorage<W, D, Chips>,
        &(Offsets<Q, Chips>, Length<Chips>),
        (
            &HbmTensor<D, Chips, m![Q, W]>,
            &HbmTensor<D, Chips, m![Q, W]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (storage, (offsets, count), (keys, values)): (
            &mut RowStorage<W, D, Chips>,
            &(Offsets<Q, Chips>, Length<Chips>),
            (
                &HbmTensor<D, Chips, m![Q, W]>,
                &HbmTensor<D, Chips, m![Q, W]>,
            ),
        ),
    ) {
        self.forward(&mut *device, (&mut *storage, &offsets.0, count, keys));
        self.forward(device, (storage, &offsets.1, count, values));
    }
}

impl<Reach: AxisName, Heads: AxisName, Head: AxisName, R: AxisName, Chips: M + 'static>
    Module<Rows<'_, Reach, Heads, Head, R, Chips>> for Scatter
{
    type Output = ();

    fn forward(&self, device: &mut Device, rows: Rows<'_, Reach, Heads, Head, R, Chips>) {
        scatter::scatter_rows(device, rows)
    }
}

impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        usize,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, count, rows): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            &HbmTensor<i32, Chips, m![R]>,
            usize,
            (
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
        ),
    ) {
        scatter::scatter_tile(device, layer, slots, count, rows)
    }
}

impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        &HbmTensor<i32, Chips, m![1]>,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, prefix, (keys, values)): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            &HbmTensor<i32, Chips, m![R]>,
            &HbmTensor<i32, Chips, m![1]>,
            (
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
        ),
    ) {
        let raw = contramap::<i32, { Transport::Tdma }, (), _>(device, prefix.view());
        let count = if raw > 0 { raw as usize } else { 0 };
        self.forward(device, (layer, slots, count, (keys, values)));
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
