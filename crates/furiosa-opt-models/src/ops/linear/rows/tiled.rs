//! Row contractions over independently arriving collective tiles.
//!
//! Each pass lands its coefficient slab once. The head supplies one block per part,
//! followed by whole tiles of each part's blocks. A tile's first TDMA landing depends
//! on that tile's transfer. Its final result stays pending until the next tile's first
//! contraction is issued; the final tile's result is stored explicitly. The contraction
//! is shared with ordinary row projections.

use core::marker::PhantomData;

use super::live::{Projection, Slab};
use super::{
    B, Blocked, Bs, Cluster, Hr, InDm, Ks, Lines, Np, Offset, Parts, Passes, Register, Result,
    Rounding, RowBlock, Rows, Sink, Source,
};
use crate::ops::attention::flash::{Duo, Head, HeadPairs, Tokens};
use crate::ops::attention::full::KeyRows;
use crate::ops::collective::{Owners, Pieces, TileRows, Tiled};
use furiosa_opt_std::prelude::*;

/// A whole HBM write unit, in bytes.
const UNIT: usize = 256;

/// A cluster's block rows, one row per slice.
type RowSlices<R> = m![{ B<R> } % 4, { B<R> } % ({ Hr<R> }) / 4 # 64];
/// Whole pass rows staged before splitting query, key and value columns.
type Staged<D, I, O, R, Chips> =
    DmTensor<D, Chips, Cluster<R>, RowSlices<R>, m![O % ({ Np<I, O, R> })]>;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias: Offset<I, O, R, Chips>, Out, W>
    Projection<'_, I, O, R, Chips, Bias, Out, W>
where
    W: Slab<I, O, R, Chips>,
{
    /// Every pass over rows that arrive [`InTiles`](crate::ops::collective::InTiles), the
    /// pass's slab landed once: the first tile's `HEAD` rows of each part, one block a part's slot,
    /// then each whole tile's blocks, each block into its own rows of `output`. A tile's first
    /// landing waits for its transfer alone, under the last contraction of the tile before it.
    pub(crate) fn tiled<
        'r,
        D,
        RE,
        X,
        Y,
        const P: usize,
        const T: usize,
        const K: usize,
        const HEAD: usize,
    >(
        &self,
        device: &mut Device,
        (rows, output): (&'r Tiled<X, R, P, T, K, HEAD>, &mut Y),
    ) where
        D: Rounding,
        RE: M,
        Strided<'r, X>: Source<I, O, R, Chips, Order = Lines<I, O, R>>,
        Y: Sink<D, I, O, R, Chips, Order = RE>,
    {
        const {
            let block = <RowBlock<R> as AxisName>::SIZE;
            assert!(K >= 2, "a whole tile follows the first");
            assert!(HEAD == block, "the first tile is a block a part");
            assert!(
                T.is_multiple_of(block) && (R::SIZE / P).is_multiple_of(block),
                "a tile holds whole blocks of each part"
            );
        };
        let (tile_blocks, part_blocks) = (
            T / <RowBlock<R> as AxisName>::SIZE,
            R::SIZE / P / <RowBlock<R> as AxisName>::SIZE,
        );
        // Whole tile `t` holds blocks `1 + t * tile_blocks..` of every part, part after part.
        let at = |t: usize, b: usize| {
            b / tile_blocks * part_blocks + 1 + t * tile_blocks + b % tile_blocks
        };
        // Unrolled: a device loop's captured tensors are published at its entry, so every tile
        // would wait ahead of the first.
        #[unroll]
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            let slab = self.weight.slab(device, pass);
            let offsets = self.bias.pass(device, pass);
            let source = Strided {
                rows: &rows.0[0].0,
                slot: tile_blocks,
            };
            let mut first: InDm<I, O, R, Chips, Lines<I, O, R>> = DmTensor::new();
            let mut second: InDm<I, O, R, Chips, Lines<I, O, R>> = DmTensor::new();
            source.to_dm(device, 0, &mut first);
            if const { P > 1 } {
                source.to_dm(device, 1, &mut second);
            }
            let mut store = |device: &mut Device, kept: &Result<D, I, O, R, Chips, RE>, block| {
                output.store(device, kept, (block, pass))
            };
            let following = Strided {
                rows: &rows.0[1].0,
                slot: 1,
            };
            let (mut landed, mut pending) = trips(
                device,
                (
                    &source,
                    |b| b * part_blocks,
                    PhantomData::<m![{ Symbol<Owners<P>> }]>,
                ),
                (first, second),
                (),
                |device: &mut Device, b, landed: &mut InDm<I, O, R, Chips, Lines<I, O, R>>| {
                    following.to_dm(device, b, landed)
                },
                |device, register, kept| Bias::contract(device, (&slab, &offsets), register, kept),
                &mut store,
            );
            #[unroll]
            for t in 0..K - 2 {
                let (source, following) = (
                    Strided {
                        rows: &rows.0[t + 1].0,
                        slot: 1,
                    },
                    Strided {
                        rows: &rows.0[t + 2].0,
                        slot: 1,
                    },
                );
                (landed, pending) = trips(
                    device,
                    (
                        &source,
                        |b| at(t, b),
                        PhantomData::<Bs<Pieces<TileRows<T>, P>>>,
                    ),
                    landed,
                    pending,
                    |device: &mut Device, b, landed: &mut InDm<I, O, R, Chips, Lines<I, O, R>>| {
                        following.to_dm(device, b, landed)
                    },
                    |device, register, kept| {
                        Bias::contract(device, (&slab, &offsets), register, kept)
                    },
                    &mut store,
                );
            }
            let source = Strided {
                rows: &rows.0[K - 1].0,
                slot: 1,
            };
            let (_, (last, block)) = trips(
                device,
                (
                    &source,
                    |b| at(K - 2, b),
                    PhantomData::<Bs<Pieces<TileRows<T>, P>>>,
                ),
                landed,
                pending,
                |_: &mut Device, _, _: &mut InDm<I, O, R, Chips, Lines<I, O, R>>| {},
                |device, register, kept| Bias::contract(device, (&slab, &offsets), register, kept),
                &mut store,
            );
            store(device, &last, block);
        }
    }
}

/// A tile's rows as blocks of the rows `R` they are part of, one block in every `slot` holding:
/// block `b` lands from the tile's block `slot * b`.
pub(crate) struct Strided<'a, X> {
    rows: &'a X,
    slot: usize,
}

impl<'a, X> Strided<'a, X> {
    pub(super) fn contiguous(rows: &'a X) -> Self {
        Self { rows, slot: 1 }
    }

    /// Logical block `b` is physical block `slot * b`, as in the first gathered tile.
    pub(super) fn with_stride(rows: &'a X, slot: usize) -> Self {
        Self { rows, slot }
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, L: AxisName, Chips: M> Source<I, O, R, Chips>
    for Strided<'_, HbmTensor<bf16, Chips, m![L, I]>>
{
    type Envelope = L;
    type Order = Lines<I, O, R>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        landed: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        const {
            assert!(
                <RowBlock<L> as AxisName>::SIZE == <RowBlock<R> as AxisName>::SIZE,
                "a tile's blocks are not the rows' blocks"
            )
        };
        // SAFETY: the blocks split the tile's rows in order; every cell keeps its address.
        unsafe {
            self.rows
                .view()
                .reshape::<Chips, m![{ Bs<L> }, { B<R> }, I]>()
        }
        .tile::<m![{ Bs<L> }], 1, m![{ Bs<L> } = 1 # ({ Bs<L> }), { B<R> }, I]>(self.slot * block)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    }
}

/// Where a block's rows of one of three parts go.
pub(crate) trait Part<D: Scalar, R: AxisName, W: AxisName, Chips: M> {
    /// `rows`, a row a slice, as block `block`.
    fn put(
        &mut self,
        device: &mut Device,
        rows: DmTensorView<'_, D, Chips, Cluster<R>, RowSlices<R>, m![W]>,
        block: usize,
    );
}

/// The part as rows of its own.
impl<D: MaterializableScalar, R: AxisName, W: AxisName, Chips: M> Part<D, R, W, Chips>
    for &mut HbmTensor<D, Chips, m![R, W]>
{
    fn put(
        &mut self,
        device: &mut Device,
        rows: DmTensorView<'_, D, Chips, Cluster<R>, RowSlices<R>, m![W]>,
        block: usize,
    ) {
        // SAFETY: the blocks split the rows in order.
        let tile = unsafe { self.view_mut().reshape::<Chips, Blocked<R, W>>() }
            .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, W]>(block);
        rows.to_hbm_view(&mut device.tdma, tile);
    }
}

/// The part as the tokens of an attention's keys, head by head: keys `FIRST..END`, the rows
/// repeating to the end.
pub(crate) struct ByHead<'a, Spans, W, Chips, const FIRST: usize, const END: usize>(
    pub &'a mut Tokens<Spans, HeadPairs<W>, Chips>,
)
where
    Spans: AxisName,
    W: AxisName,
    Chips: M;

/// The blocks of `R`'s size among the keys of `Spans`.
#[derive(Clone, Debug)]
struct KeyBlocks<Spans, R>(PhantomData<(Spans, R)>);

impl<Spans: AxisName, R: AxisName> AxisName for KeyBlocks<Spans, R> {
    const NAME: Ident = Ident::new("KeyBlocks");
    const SIZE: usize = {
        let (keys, block) = (KeyRows::<Spans>::SIZE, <RowBlock<R> as AxisName>::SIZE);
        assert!(keys.is_multiple_of(block), "the keys are whole blocks");
        keys / block
    };
}

impl<R, W, Spans, Chips, const FIRST: usize, const END: usize> Part<bf16, R, W, Chips>
    for ByHead<'_, Spans, W, Chips, FIRST, END>
where
    R: AxisName,
    W: AxisName,
    Spans: AxisName,
    Chips: M,
{
    fn put(
        &mut self,
        device: &mut Device,
        rows: DmTensorView<'_, bf16, Chips, Cluster<R>, RowSlices<R>, m![W]>,
        block: usize,
    ) {
        type P<W> = Symbol<HeadPairs<W>>;
        type Ks<Spans, R> = Symbol<KeyBlocks<Spans, R>>;
        const {
            assert!(
                FIRST.is_multiple_of(<RowBlock<R> as AxisName>::SIZE),
                "the first key starts a block"
            );
            assert!(
                (END - FIRST).is_multiple_of(R::SIZE),
                "the keys are whole copies of the rows"
            )
        };
        let first = FIRST / <RowBlock<R> as AxisName>::SIZE;
        #[unroll]
        for copy in 0..(END - FIRST) / R::SIZE {
            // SAFETY: a row is its heads in order, two a pair.
            let rows = unsafe {
                rows.clone()
                    .reshape::<Chips, Cluster<R>, RowSlices<R>, m![{ P<W> }, Duo, Head]>()
            };
            // SAFETY: a head's keys of every span are its keys in order, split into blocks.
            let tokens = unsafe {
                self.0
                    .view_mut()
                    .reshape::<Chips, m![{ P<W> }, Duo, { Ks<Spans, R> }, { B<R> }, Head]>()
            }
            .tile::<m![{ Ks<Spans, R> }], 1, m![
                { P<W> },
                Duo,
                { Ks<Spans, R> } = 1 #{!} ({ Ks<Spans, R> }),
                { B<R> },
                Head
            ]>(first + copy * <Bs<R> as M>::SIZE + block);
            rows.to_hbm_view(&mut device.tdma, tokens);
        }
    }
}

/// Rows whose outputs are three parts of `W` columns in order, each going to its own [`Part`]: a
/// block's rows gather into a pass row a slice, and each part of it leaves for its place.
impl<D, I, O, R, Chips, W, X, Y, Z> Sink<D, I, O, R, Chips> for Thirds<W, X, Y, Z>
where
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    W: AxisName,
    X: Part<D, R, W, Chips>,
    Y: Part<D, R, W, Chips>,
    Z: Part<D, R, W, Chips>,
{
    type Envelope = R;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, _): (usize, usize),
    ) {
        const {
            assert!(
                O::SIZE == 3 * W::SIZE && <Passes<I, O, R> as AxisName>::SIZE == 1,
                "one pass holds the three parts"
            );
            assert!(
                (W::SIZE * D::BITS / 8).is_multiple_of(UNIT),
                "a part's row ends inside an HBM unit"
            );
        };
        let mut rows: Staged<D, I, O, R, Chips> = DmTensor::new();
        kept.view().to_dm_view(&mut device.tdma, rows.view_mut());
        // SAFETY: a row's outputs are its three parts in order.
        let part = |at: usize| unsafe {
            rows.view()
                .reshape::<Chips, Cluster<R>, RowSlices<R>, m![Parts, W]>()
                .tile::<m![Parts], 1, m![Parts = 1 # 3, W]>(at)
                .reshape::<Chips, Cluster<R>, RowSlices<R>, m![W]>()
        };
        self.0.put(device, part(0), block);
        self.1.put(device, part(1), block);
        self.2.put(device, part(2), block);
    }
}

/// Three parts of `W` columns each.
pub(crate) struct Thirds<W, X, Y, Z>(pub X, pub Y, pub Z, pub PhantomData<W>);

/// Three parts, each rows of its own.
impl<'a, D, I, O, R, Chips, W> Sink<D, I, O, R, Chips>
    for (
        &'a mut HbmTensor<D, Chips, m![R, W]>,
        &'a mut HbmTensor<D, Chips, m![R, W]>,
        &'a mut HbmTensor<D, Chips, m![R, W]>,
    )
where
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    W: AxisName,
{
    type Envelope = R;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        at: (usize, usize),
    ) {
        let (first, second, third) = (&mut *self.0, &mut *self.1, &mut *self.2);
        let mut parts = Thirds::<W, _, _, _>(first, second, third, PhantomData);
        Sink::<D, I, O, R, Chips>::store(&mut parts, device, kept, at);
    }
}

/// A result a trips stores once its first contraction is issued: nothing, or the last result of
/// the trips before it and its block of the rows, so the tensor unit runs on from one to the next.
pub(super) trait Pending<D: Scalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M> {
    fn store<Store>(self, device: &mut Device, store: &mut Store)
    where
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, E>, usize);
}

impl<D: Scalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M> Pending<D, I, O, R, Chips, E>
    for ()
{
    fn store<Store>(self, _: &mut Device, _: &mut Store)
    where
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, E>, usize),
    {
    }
}

impl<D: Scalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M> Pending<D, I, O, R, Chips, E>
    for (Result<D, I, O, R, Chips, E>, usize)
{
    fn store<Store>(self, device: &mut Device, store: &mut Store)
    where
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, E>, usize),
    {
        let (result, block) = self;
        store(device, &result, block);
    }
}

/// A block's landed rows in the register file.
pub(super) fn fill<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
    device: &mut Device,
    landed: &InDm<I, O, R, Chips, E>,
) -> Register<I, O, R, Chips> {
    device.sub.begin(landed.view())
        .fetch::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
        .collect::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
        .to_trf()
}

/// Blocks `0..Blocks` of `rows`, blocks 0 and 1 landed in `first` and `second`: each block fills
/// while the one before it contracts, and is stored at its block of the rows (`place`) while the
/// one after it contracts. `pending` is stored once the first contraction is issued, and once the
/// last is issued `next` lands blocks 0 and 1 of the rows that follow. Returns those two landings
/// and the last result, not yet stored, with its block of the rows.
pub(super) fn trips<Blocks, I, O, R, Chips, D, LE, RE, S, Place, P, Next, Contract, Store>(
    device: &mut Device,
    (rows, place, _): (&S, Place, PhantomData<Blocks>),
    (mut first, mut second): (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    pending: P,
    mut next: Next,
    mut contract: Contract,
    store: &mut Store,
) -> (
    (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    (Result<D, I, O, R, Chips, RE>, usize),
)
where
    Blocks: M,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    D: Scalar,
    LE: M,
    RE: M,
    S: Source<I, O, R, Chips, Order = LE>,
    Place: Fn(usize) -> usize,
    P: Pending<D, I, O, R, Chips, RE>,
    Next: FnMut(&mut Device, usize, &mut InDm<I, O, R, Chips, LE>),
    Contract: FnMut(&mut Device, &Register<I, O, R, Chips>, &mut Result<D, I, O, R, Chips, RE>),
    Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, RE>, usize),
{
    let last = Blocks::SIZE - 1;
    // Two results, so that a block contracts while the block before it is stored.
    let mut kept: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let mut held: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let register = fill::<I, O, R, Chips, LE>(device, &first);
    contract(device, &register, &mut kept);
    pending.store(device, store);
    rows.to_dm(device, 2.min(last), &mut first);
    for pair in 0..last / 2 {
        let block = 2 * pair + 1;
        let next = fill::<I, O, R, Chips, LE>(device, &second);
        contract(device, &next, &mut held);
        rows.to_dm(device, (block + 2).min(last), &mut second);
        store(device, &kept, place(block - 1));
        let register = fill::<I, O, R, Chips, LE>(device, &first);
        contract(device, &register, &mut kept);
        rows.to_dm(device, (block + 3).min(last), &mut first);
        store(device, &held, place(block));
    }
    if const { Blocks::SIZE % 2 == 0 } {
        let register = fill::<I, O, R, Chips, LE>(device, &second);
        contract(device, &register, &mut held);
        store(device, &kept, place(last - 1));
        next(device, 0, &mut first);
        next(device, 1, &mut second);
        ((first, second), (held, place(last)))
    } else {
        next(device, 0, &mut first);
        next(device, 1, &mut second);
        ((first, second), (kept, place(last)))
    }
}

/// [`trips`] whose every block also enters the register file while the one before it contracts: the
/// register file holds two blocks, and the tensor unit does not wait for a fill. The next rows land
/// ahead of a store, which may wait for the contraction it follows.
pub(super) fn trips_ahead<Blocks, I, O, R, Chips, D, LE, RE, S, Place, P, Next, Contract, Store>(
    device: &mut Device,
    (rows, place, _): (&S, Place, PhantomData<Blocks>),
    (mut first, mut second): (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    pending: P,
    mut next: Next,
    mut contract: Contract,
    store: &mut Store,
) -> (
    (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    (Result<D, I, O, R, Chips, RE>, usize),
)
where
    Blocks: M,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    D: Scalar,
    LE: M,
    RE: M,
    S: Source<I, O, R, Chips, Order = LE>,
    Place: Fn(usize) -> usize,
    P: Pending<D, I, O, R, Chips, RE>,
    Next: FnMut(&mut Device, usize, &mut InDm<I, O, R, Chips, LE>),
    Contract: FnMut(&mut Device, &Register<I, O, R, Chips>, &mut Result<D, I, O, R, Chips, RE>),
    Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, RE>, usize),
{
    const {
        assert!(
            2 * <Hr<R> as M>::SIZE * <Ks<I, O, R> as M>::SIZE * 2 <= 64 * 1024,
            "the register file holds two blocks"
        )
    };
    let last = Blocks::SIZE - 1;
    let mut kept: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let mut held: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let register = fill::<I, O, R, Chips, LE>(device, &first);
    contract(device, &register, &mut kept);
    if const { Blocks::SIZE == 1 } {
        pending.store(device, store);
        next(device, 0, &mut first);
        next(device, 1, &mut second);
        return ((first, second), (kept, place(last)));
    }
    let mut ahead = fill::<I, O, R, Chips, LE>(device, &second);
    pending.store(device, store);
    if const { Blocks::SIZE > 2 } {
        rows.to_dm(device, 2, &mut first);
        for pair in 0..const { ((Blocks::SIZE - 1) / 2).saturating_sub(1) } {
            let block = 2 * pair + 1;
            contract(device, &ahead, &mut held);
            let register = fill::<I, O, R, Chips, LE>(device, &first);
            rows.to_dm(device, block + 2, &mut second);
            store(device, &kept, place(block - 1));
            contract(device, &register, &mut kept);
            ahead = fill::<I, O, R, Chips, LE>(device, &second);
            rows.to_dm(device, block + 3, &mut first);
            store(device, &held, place(block));
        }
        let block = 2 * (last / 2) - 1;
        contract(device, &ahead, &mut held);
        let register = fill::<I, O, R, Chips, LE>(device, &first);
        if const { Blocks::SIZE % 2 == 0 } {
            rows.to_dm(device, last, &mut second);
        } else {
            next(device, 1, &mut second);
        }
        store(device, &kept, place(block - 1));
        contract(device, &register, &mut kept);
        if const { Blocks::SIZE % 2 == 1 } {
            next(device, 0, &mut first);
            store(device, &held, place(block));
            return ((first, second), (kept, place(last)));
        }
        let register = fill::<I, O, R, Chips, LE>(device, &second);
        next(device, 0, &mut first);
        store(device, &held, place(block));
        contract(device, &register, &mut held);
    } else {
        next(device, 0, &mut first);
        contract(device, &ahead, &mut held);
    }
    next(device, 1, &mut second);
    store(device, &kept, place(last - 1));
    ((first, second), (held, place(last)))
}
