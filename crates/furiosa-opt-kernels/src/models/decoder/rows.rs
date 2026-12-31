//! Up to eight rows of a launch through a decoder tree, each leaf taking the rows its own way.
//!
//! - Values between leaves are contiguous rows in HBM; heads are rows of one head each.
//! - [`Together`] runs a leaf on every row of the envelope, since its cost is its weight's.
//! - [`Each`] runs a one-row leaf on each live row; a row past them costs nothing.
//! - Every live row's key and value is stored before any row attends, so the rows of one prompt
//!   read each other.

use crate::Module;
use crate::functional::attention::gqa::{Cache, Read};
use crate::functional::attention::table::BlockIndex;
use crate::functional::embedding::Ids;
use crate::functional::normalization::Spread;
use crate::functional::rotary::Rotation;
use crate::modules::attention;
use crate::modules::indexing::{ByteOffset, Gather, Scatter, Store};
use crate::modules::language::{Argmax, Embedding, Greedy};
use crate::modules::linear::Linear;
use crate::modules::rotary::Rotary;
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::Weight;
use crate::tensor::cache::Blocks;
use crate::tensor::layout::{Eight, Single};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::scalar::Index;
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The rows of a launch.
pub type Capacity = Eight;

/// Keys a window of cached positions holds.
pub const KEYS: usize = Cache::SIZE;

/// A launch's rows of `W` features.
pub type Rows<W> = HbmTensor<bf16, Chip, m![Capacity, W]>;

/// The heads of a launch's rows, row by row.
#[derive(Clone, Debug)]
pub struct Every<Heads>(PhantomData<Heads>);

impl<Heads: AxisName> AxisName for Every<Heads> {
    const NAME: Ident = Ident::new("Every");
    const SIZE: usize = Capacity::SIZE * Heads::SIZE;
}

/// A launch's rows of `Heads` heads.
pub type HeadRows<Heads, Head> = HbmTensor<bf16, Chip, m![{ Symbol<Every<Heads>> }, Head]>;

/// One row's heads.
type Row<Heads, Head> = HbmTensor<bf16, Chip, m![Heads, Head]>;

/// A leaf that takes every row of the envelope at once.
#[derive(DeviceSend, Transfer)]
pub struct Together<Leaf>(pub Leaf);

/// A leaf that takes one row, run on each live row.
#[derive(DeviceSend, Transfer)]
pub struct Each<Leaf>(pub Leaf);

/// A launch's rows: requests' appended tokens, each request's in position order.
#[derive(DeviceSend)]
pub struct Input<Rotations, Sliding: AxisName, Full: AxisName, R: AxisName = Capacity> {
    pub tokens: Ids<R>,
    /// The live rows.
    pub live: Index,
    pub rotation: Rotations,
    pub sliding: Reads<Sliding, R>,
    pub full: Reads<Full, R>,
}

/// Where each row of a launch stands in one attention group's cache: the slot it writes and the
/// blocks it attends over.
#[derive(DeviceSend)]
pub struct Reads<Windows: AxisName, R: AxisName = Capacity> {
    /// The byte offset of the row's own key and value.
    pub slots: HbmTensor<i32, Chip, m![R]>,
    /// Block byte offsets in logical window order.
    pub blocks: HbmTensor<i32, Chip, m![R, Windows, BlockIndex]>,
    /// Blocks each window reads.
    pub lengths: HbmTensor<i32, Chip, m![R, Windows]>,
    /// Additive mask of each token of each window.
    pub bias: HbmTensor<f32, Chip, m![R, Windows, Cache]>,
    /// Windows after a row's first.
    pub rest: HbmTensor<i32, Chip, m![R]>,
}

/// What a launch's layers of one attention group read, each part with the live rows.
pub type Context<'a, Positions, Windows> = attention::Context<
    (Positions, Live<(), Capacity>),
    (&'a HbmTensor<i32, Chip, m![Capacity]>, Live<(), Capacity>),
    (&'a Reads<Windows>, Live<(), Capacity>),
>;

impl<Windows: AxisName> Reads<Windows> {
    /// The context of this group's layers, whose `live` rows turn by `positions`.
    pub(crate) fn context<P>(
        &self,
        positions: P,
        live: Live<(), Capacity>,
    ) -> Context<'_, P, Windows> {
        attention::Context {
            positions: (positions, live),
            write: (&self.slots, live),
            read: (self, live),
        }
    }
}

impl<Windows: AxisName, R: AxisName> Reads<Windows, R> {
    /// Rows `8 * tile..`, as the leaves that take a launch of eight read them.
    pub(crate) fn tile(&self, tile: usize) -> Reads<Windows> {
        Reads {
            slots: eight_values(&self.slots, tile),
            blocks: eight::<_, R, m![Windows, BlockIndex]>(&self.blocks, tile),
            lengths: eight::<_, R, m![Windows]>(&self.lengths, tile),
            bias: eight::<_, R, m![Windows, Cache]>(&self.bias, tile),
            rest: eight_values(&self.rest, tile),
        }
    }
}

/// Each row's token features, a row a gather lane, so any width of features is one gather.
impl<V: AxisName, H: AxisName, W> Module<&Ids<Capacity>> for Together<Embedding<V, H, Chip, W>>
where
    W: Borrow<HbmTensor<bf16, Chip, m![V, H]>>,
{
    type Output = Rows<H>;

    fn forward(&self, device: &mut Device, ids: &Ids<Capacity>) -> Rows<H> {
        let offsets = ByteOffset::<bf16, m![H], m![Capacity]>::default().forward(&mut *device, ids);
        Gather.forward(device, (self.0.weight.borrow(), &offsets))
    }
}

/// Each row's projection.
impl<I, O, Codes, Scales, const Q: Quantization, Extra> Module<&Rows<I>>
    for Together<Scaled<Codes, Scales, Q, Extra>>
where
    I: AxisName,
    O: AxisName,
    Scaled<Codes, Scales, Q, Extra>: for<'x> Module<Live<&'x Rows<I>, Capacity>, Output = Rows<O>>,
{
    type Output = Rows<O>;

    fn forward(&self, device: &mut Device, rows: &Rows<I>) -> Rows<O> {
        self.0.forward(device, Live::all().with(rows))
    }
}

/// Each row's BF16 projection.
impl<I: AxisName, O: AxisName> Module<&Rows<I>> for Together<Linear<Weight<I, O>>> {
    type Output = Rows<O>;

    fn forward(&self, device: &mut Device, rows: &Rows<I>) -> Rows<O> {
        let rows = contramap::<Spread<I, Capacity>, { Transport::Tdma }, (), _>(device, rows);
        let projected = self.0.forward(&mut *device, &rows);
        contramap::<Rows<O>, { Transport::Tdma }, (), _>(device, &projected)
    }
}

/// Each row's BF16 projection of its heads, read as one row of features.
impl<Heads: AxisName, Head: AxisName, I: AxisName, O: AxisName> Module<&HeadRows<Heads, Head>>
    for Together<Linear<Weight<I, O>>>
{
    type Output = Rows<O>;

    fn forward(&self, device: &mut Device, rows: &HeadRows<Heads, Head>) -> Rows<O> {
        const { assert!(Heads::SIZE * Head::SIZE == I::SIZE) };
        // SAFETY: a row's heads are its features in order.
        let rows = unsafe { rows.view().reshape::<Chip, m![Capacity, I]>() };
        let rows = contramap::<Spread<I, Capacity>, { Transport::Tdma }, (), _>(device, rows);
        let projected = self.0.forward(&mut *device, &rows);
        contramap::<Rows<O>, { Transport::Tdma }, (), _>(device, &projected)
    }
}

/// Each row's token: every row is projected, since the head's cost is its vocabulary weight's.
impl<H: AxisName, V: AxisName, W, B, I> Module<&Rows<H>>
    for Together<Greedy<H, V, Linear<W, B>, Argmax<V, Chip, I>>>
where
    W: Borrow<HbmTensor<bf16, Chip, m![V, H]>>,
    B: Borrow<HbmTensor<f32, Chip, m![V]>>,
    I: Borrow<HbmTensor<i32, Chip, m![V]>>,
{
    type Output = HbmTensor<i32, Chip, m![Capacity]>;

    fn forward(&self, device: &mut Device, rows: &Rows<H>) -> Self::Output {
        let rows = contramap::<Spread<H, Capacity>, { Transport::Tdma }, (), _>(device, rows);
        let tokens = self.0.stage(&mut *device).forward(&mut *device, &rows);
        Store.forward(device, &tokens)
    }
}

/// Each live row's queries and keys turned by its own rotation.
impl<Q: AxisName, K: AxisName, Head: AxisName, Rotated: AxisName>
    Module<(
        (HeadRows<Q, Head>, HeadRows<K, Head>),
        &(&Rotation<Rotated, Chip, Capacity>, Live<(), Capacity>),
    )> for Each<Rotary<Head, Rotated>>
{
    type Output = (HeadRows<Q, Head>, HeadRows<K, Head>);

    fn forward(
        &self,
        device: &mut Device,
        ((queries, keys), &(rotation, live)): (
            (HeadRows<Q, Head>, HeadRows<K, Head>),
            &(&Rotation<Rotated, Chip, Capacity>, Live<(), Capacity>),
        ),
    ) -> Self::Output {
        let (mut turned, mut stored) = (HbmTensor::new(), HbmTensor::new());
        for at in 0..live.rows() {
            let half =
                |device: &mut Device, rows: &HbmTensor<bf16, Chip, m![Capacity, Rotated]>| {
                    let mut row: HbmTensor<bf16, Chip, m![Single, Rotated]> = HbmTensor::new();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            rows.view()
                                .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity, Rotated]>(at),
                            row.view_mut(),
                        ),
                    );
                    row
                };
            let rotation = Rotation {
                low: half(&mut *device, &rotation.low),
                high: half(&mut *device, &rotation.high),
            };
            let pair = (
                row(&mut *device, &queries, at),
                row(&mut *device, &keys, at),
            );
            let (query, key) = self.0.forward(&mut *device, (pair, &rotation));
            place(&mut *device, &query, &mut turned, at);
            place(&mut *device, &key, &mut stored, at);
        }
        // SAFETY: a launch's heads are its rows' heads in order.
        (unsafe { turned.reshape() }, unsafe { stored.reshape() })
    }
}

/// Each live row's key and value written in its slot.
impl<K: AxisName, Head: AxisName>
    Module<(
        &mut Blocks<K, Head>,
        &(&HbmTensor<i32, Chip, m![Capacity]>, Live<(), Capacity>),
        (&HeadRows<K, Head>, &HeadRows<K, Head>),
    )> for Each<Scatter>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (cache, &(slots, live), (keys, values)): (
            &mut Blocks<K, Head>,
            &(&HbmTensor<i32, Chip, m![Capacity]>, Live<(), Capacity>),
            (&HeadRows<K, Head>, &HeadRows<K, Head>),
        ),
    ) {
        for at in 0..live.rows() {
            let mut slot: HbmTensor<i32, Chip, m![1]> = HbmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    slots
                        .view()
                        .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity]>(at),
                    slot.view_mut(),
                ),
            );
            let (key, value) = (row(&mut *device, keys, at), row(&mut *device, values, at));
            self.0
                .forward(&mut *device, (&mut *cache, &slot, (&key, &value)));
        }
    }
}

/// Each live row's queries over its own history.
impl<Q: AxisName, C, Head: AxisName, Windows: AxisName, Leaf>
    Module<(
        &HeadRows<Q, Head>,
        &C,
        &(&Reads<Windows>, Live<(), Capacity>),
    )> for Each<Leaf>
where
    Leaf: for<'x> Module<(&'x Row<Q, Head>, &'x C, &'x Read<Windows>), Output = Row<Q, Head>>,
{
    type Output = HeadRows<Q, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (queries, cache, &(reads, live)): (
            &HeadRows<Q, Head>,
            &C,
            &(&Reads<Windows>, Live<(), Capacity>),
        ),
    ) -> Self::Output {
        let mut attended = HbmTensor::new();
        for at in 0..live.rows() {
            let mut read = Read::<Windows> {
                blocks: HbmTensor::new(),
                lengths: HbmTensor::new(),
                bias: HbmTensor::new(),
                rest: HbmTensor::new(),
            };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    reads
                        .blocks
                        .view()
                        .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity, Windows, BlockIndex]>(
                            at,
                        ),
                    read.blocks.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    reads
                        .lengths
                        .view()
                        .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity, Windows]>(at),
                    read.lengths.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    reads
                        .bias
                        .view()
                        .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity, Windows, Cache]>(at),
                    read.bias.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    reads
                        .rest
                        .view()
                        .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity]>(at),
                    read.rest.view_mut(),
                ),
            );
            let query = row(&mut *device, queries, at);
            let output = self.0.forward(&mut *device, (&query, cache, &read));
            place(&mut *device, &output, &mut attended, at);
        }
        // SAFETY: a launch's heads are its rows' heads in order.
        unsafe { attended.reshape() }
    }
}

/// Rows `8 * tile..` of a wider launch's operand, sharing its storage.
fn eight<D: MaterializableScalar, R: AxisName, E: M>(
    operand: &HbmTensor<D, Chip, m![R, { E }]>,
    tile: usize,
) -> HbmTensor<D, Chip, m![Capacity, { E }]> {
    // SAFETY: a launch only reads its operands, and a tile is eight consecutive rows.
    unsafe {
        operand
            .view()
            .tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, { E }]>(tile)
            .alias::<Chip, m![R % 8, { E }]>()
            .reshape()
    }
}

/// [`eight`] of an operand that holds one value a row.
fn eight_values<R: AxisName>(
    operand: &HbmTensor<i32, Chip, m![R]>,
    tile: usize,
) -> HbmTensor<i32, Chip, m![Capacity]> {
    // SAFETY: as `eight`.
    unsafe {
        operand
            .view()
            .tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8]>(tile)
            .alias::<Chip, m![R % 8]>()
            .reshape()
    }
}

/// The ids of rows `8 * tile..` of a wider launch.
pub(crate) fn ids<R: AxisName>(tokens: &Ids<R>, tile: usize) -> Ids<Capacity> {
    const { assert!(R::SIZE.is_multiple_of(Capacity::SIZE)) };
    // SAFETY: whole packets of eight ids are the ids in order, and a launch only reads them.
    unsafe {
        let tokens = tokens
            .view()
            .reshape::<Chip, m![R]>()
            .alias::<Chip, m![R]>();
        eight_values(&tokens, tile).reshape()
    }
}

/// Rows `8 * tile..` of a wider launch's rotation.
pub(crate) fn turns<Rotated: AxisName, R: AxisName>(
    rotation: &Rotation<Rotated, Chip, R>,
    tile: usize,
) -> Rotation<Rotated, Chip, Capacity> {
    Rotation {
        low: eight::<_, R, m![Rotated]>(&rotation.low, tile),
        high: eight::<_, R, m![Rotated]>(&rotation.high, tile),
    }
}

/// Row `at` of `rows`, a launch's heads.
fn row<Heads: AxisName, Head: AxisName>(
    device: &mut Device,
    rows: &HeadRows<Heads, Head>,
    at: usize,
) -> Row<Heads, Head> {
    let mut row = Row::new();
    // SAFETY: a launch's heads are its rows' heads in order.
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            unsafe { rows.view().reshape::<Chip, m![Capacity, Heads, Head]>() }
                .tile::<m![Capacity], 1, m![Capacity = 1 # Capacity, Heads, Head]>(at),
            row.view_mut(),
        ),
    );
    row
}

/// Writes `row` as row `at` of `rows`.
fn place<Heads: AxisName, Head: AxisName>(
    device: &mut Device,
    row: &Row<Heads, Head>,
    rows: &mut HbmTensor<bf16, Chip, m![Capacity, Heads, Head]>,
    at: usize,
) {
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            row.view(),
            rows.view_mut()
                .tile::<m![Capacity], 1, m![Capacity = 1 #{!} Capacity, Heads, Head]>(at),
        ),
    );
}
