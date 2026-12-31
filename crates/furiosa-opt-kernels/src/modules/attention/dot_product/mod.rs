//! Scaled dot-product attention as one layer; a submodule for each kind of history it attends.

use crate::Module;
use crate::functional::attention::full::{Text, copy_tokens};
use crate::functional::attention::table::{KeyValue, Read};
use crate::functional::attention::{Flash, Rows, Scale, Strategy, flash};
use crate::functional::embedding::gather::RowStorage;
use crate::functional::shape::packed;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

mod paged;
mod single;
mod single_pass;
pub(crate) mod windowed;

/// Scaled dot-product attention `softmax(scale * QK^T) V` over the keys each query sees, query
/// heads grouped over key/value heads, a decode's history attended as `STRATEGY` says.
/// Bidirectional flash calls select their mass channels and maximum update with `FLASH`.
#[derive(DeviceSend, Transfer)]
pub struct Attention<
    Heads = usize,
    Scale = f64,
    const STRATEGY: Strategy = { Strategy::Items },
    const FLASH: Flash = { Flash::Standard },
> {
    /// Query-head geometry.
    pub heads: Heads,
    /// Multiplier applied to query/key scores before additive bias.
    pub scale: Scale,
}

/// The attention a kernel compiles whole: its heads a type and its scale a compile-time FP32.
impl<Heads, const BITS: usize, const STRATEGY: Strategy, const FLASH: Flash> Default
    for Attention<PhantomData<Heads>, F32<BITS>, STRATEGY, FLASH>
{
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
    )> for Attention<PhantomData<Heads>, Scale>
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
    )> for Attention<PhantomData<Heads>, Scale>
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

/// Bidirectional attention of one span's rows over any visible keys: copies of the rows fill a
/// query tile and `K` key spans, so every row read is finite; the tile's first rows are the output.
/// `live` bounds the keys read, independently of how many keys the visibility marks present.
impl<
    const LIVE: usize,
    const ROWS: usize,
    W: AxisName,
    Heads: AxisName,
    K: AxisName,
    Chips: M,
    const BITS: usize,
    const FLASH: Flash,
>
    Module<(
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        (&flash::Visible<K, Chips>, &flash::KeyCount<K, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, FLASH>
where
    Self: for<'a> Module<
            (
                &'a flash::Queries<flash::Rows, flash::HeadPairs<W>, Chips>,
                &'a flash::Tokens<K, flash::HeadPairs<W>, Chips>,
                &'a flash::Tokens<K, flash::HeadPairs<W>, Chips>,
                (
                    &'a flash::Scattered<'a, K, Chips>,
                    &'a flash::KeyCount<K, Chips>,
                ),
            ),
            Output = flash::Queries<flash::Rows, flash::HeadPairs<W>, Chips>,
        >,
{
    type Output = Rows<bf16, Text<LIVE, ROWS>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (visible, live)): (
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            (&flash::Visible<K, Chips>, &flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        use crate::functional::attention::flash::{HeadPairs, Rows as TileRows};
        const {
            assert!(
                Heads::SIZE == 2 * HeadPairs::<W>::SIZE,
                "a chip attends its heads in pairs"
            );
            assert!(TileRows::SIZE.is_multiple_of(ROWS));
            assert!((K::SIZE * flash::Span::SIZE).is_multiple_of(ROWS));
        };
        let mut tile: Rows<bf16, TileRows, W, Chips> = HbmTensor::new();
        for copy in 0..TileRows::SIZE / ROWS {
            packed::Span::write(device, query, &mut tile, copy * ROWS);
        }
        // A row is its heads in order, two a pair.
        let tile: flash::Queries<TileRows, HeadPairs<W>, Chips> = tile.relabel();
        let tokens = |device: &mut Device, rows: &Rows<bf16, Text<LIVE, ROWS>, W, Chips>| {
            let mut tokens = HbmTensor::new();
            for copy in 0..K::SIZE * flash::Span::SIZE / ROWS {
                copy_tokens::<K, ROWS, _, _, _>(device, (rows, 0), (&mut tokens, copy * ROWS));
            }
            tokens
        };
        let (keys, values) = (tokens(device, key), tokens(device, value));
        let output = self.forward(
            &mut *device,
            (&tile, &keys, &values, (&flash::Scattered(visible), live)),
        );
        // A row is its heads in order, two a pair.
        let output: Rows<bf16, TileRows, W, Chips> = output.relabel();
        packed::Span::read(device, &output, 0)
    }
}

/// The same attention with the context a layer of a collection lends it.
impl<
    'c,
    'v,
    'n,
    const LIVE: usize,
    const ROWS: usize,
    W: AxisName,
    Heads: AxisName,
    K: AxisName,
    Chips: M,
    const BITS: usize,
    const FLASH: Flash,
>
    Module<(
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &'c mut (&'v flash::Visible<K, Chips>, &'n flash::KeyCount<K, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, FLASH>
where
    Self: for<'a> Module<
            (
                &'a Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
                &'a Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
                &'a Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
                (&'a flash::Visible<K, Chips>, &'a flash::KeyCount<K, Chips>),
            ),
            Output = Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        >,
{
    type Output = Rows<bf16, Text<LIVE, ROWS>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, context): (
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &'c mut (&'v flash::Visible<K, Chips>, &'n flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        self.forward(device, (query, key, value, *context))
    }
}

impl<D: Scalar, W: AxisName, R: AxisName, H: AxisName>
    Module<&(Rows<D, R, W>, Rows<D, R, W>, Rows<D, R, W>)> for Attention<PhantomData<H>, Scale>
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
    )> for Attention<PhantomData<H>, Scale>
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
    for Attention<PhantomData<H>, Scale>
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
