//! Row contractions over independently arriving collective tiles.
//!
//! Each pass lands its coefficient slab once. The head supplies one block per part,
//! followed by whole tiles of each part's blocks. A tile's first TDMA landing depends
//! on that tile's transfer. Its final result stays pending until the next tile's first
//! contraction is issued; the final tile's result is stored explicitly. The contraction
//! is shared with ordinary row projections.

use core::marker::PhantomData;

use super::{
    B, Blocked, Bs, Cluster, Hr, InDm, Lines, Np, Offset, Parts, Passes, Projection, Register,
    Result, Rounding, RowBlock, Rows, Sink, Slab, Source, Weight,
};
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
    W: Slab<I, O, R, Chips, Loaded = Weight<I, O, R, Chips>>,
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

/// Rows whose outputs are three parts of `W` columns in order, each part rows of its own: a block's
/// rows gather into a pass row a slice, and each part of it leaves for its own rows.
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
        let leave = |device: &mut Device,
                     part: usize,
                     output: &mut HbmTensor<D, Chips, m![R, W]>| {
            // SAFETY: a row's outputs are its three parts in order.
            let parts = unsafe {
                rows.view()
                    .reshape::<Chips, Cluster<R>, RowSlices<R>, m![Parts, W]>()
            };
            // SAFETY: as for the input.
            let tile = unsafe { output.view_mut().reshape::<Chips, Blocked<R, W>>() }
                .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, W]>(block);
            parts
                .tile::<m![Parts], 1, m![Parts = 1 # 3, W]>(part)
                .to_hbm_view(&mut device.tdma, tile);
        };
        leave(device, 0, &mut *self.0);
        leave(device, 1, &mut *self.1);
        leave(device, 2, &mut *self.2);
    }
}

/// Branchless QKV sink: writes Q, K, and full scratch V row-major while simultaneously scattering
/// interior 256-row V blocks directly into head-major `flash::Tokens` (boundary blocks land in a
/// trailing scratch slot cleared by `PackKeys::clear_trailing`).
pub(crate) struct QkvPackedSink<'a, Chips: M, R: AxisName, W: AxisName, S: AxisName> {
    pub query: &'a mut HbmTensor<bf16, Chips, m![R, W]>,
    pub key: &'a mut HbmTensor<bf16, Chips, m![R, W]>,
    pub boundary_value: &'a mut HbmTensor<bf16, Chips, m![R, W]>,
    pub values: &'a mut crate::ops::attention::flash::Tokens<
        S,
        crate::ops::attention::flash::HeadPairs<W>,
        Chips,
    >,
    pub direct: [(usize, usize, usize); 4],
}

impl<I, O, R, Chips, W, S> Sink<bf16, I, O, R, Chips> for QkvPackedSink<'_, Chips, R, W, S>
where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    W: AxisName,
    S: AxisName,
{
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<bf16, I, O, R, Chips, Self::Order>,
        (block, _): (usize, usize),
    ) {
        use crate::ops::attention::flash::{Duo, Head, HeadPairs, Span};
        use crate::ops::attention::full::KeyRows;
        type P<W> = Symbol<HeadPairs<W>>;
        type K<S> = Symbol<KeyRows<S>>;
        const {
            assert!(
                O::SIZE == 3 * W::SIZE && <Passes<I, O, R> as AxisName>::SIZE == 1,
                "one pass holds the three parts"
            );
            assert!(
                (W::SIZE * 2).is_multiple_of(UNIT),
                "a part's row ends inside an HBM unit"
            );
            assert!(<RowBlock<R> as AxisName>::SIZE == 256);
            assert!(KeyRows::<S>::SIZE >= 256);
            assert!(W::SIZE.is_multiple_of(Duo::SIZE * Head::SIZE));
            assert!(Span::SIZE == 2048);
        };
        let mut rows: Staged<bf16, I, O, R, Chips> = DmTensor::new();
        kept.view().to_dm_view(&mut device.tdma, rows.view_mut());
        let leave = |device: &mut Device,
                     part: usize,
                     output: &mut HbmTensor<bf16, Chips, m![R, W]>| {
            // SAFETY: a row's outputs are its three parts in order.
            let parts = unsafe {
                rows.view()
                    .reshape::<Chips, Cluster<R>, RowSlices<R>, m![Parts, W]>()
            };
            // SAFETY: blocks split `R` in row order.
            let tile = unsafe { output.view_mut().reshape::<Chips, Blocked<R, W>>() }
                .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, W]>(block);
            parts
                .tile::<m![Parts], 1, m![Parts = 1 # 3, W]>(part)
                .to_hbm_view(&mut device.tdma, tile);
        };
        leave(device, 0, &mut *self.query);
        leave(device, 1, &mut *self.key);
        leave(device, 2, &mut *self.boundary_value);

        let scratch = const { KeyRows::<S>::SIZE - 256 };
        let [(a0, b0, d0), (a1, b1, d1), (a2, b2, d2), (a3, b3, d3)] = self.direct;
        let dest_row = if block >= a0 && block < b0 {
            d0 + (block - a0) * 256
        } else if block >= a1 && block < b1 {
            d1 + (block - a1) * 256
        } else if block >= a2 && block < b2 {
            d2 + (block - a2) * 256
        } else if block >= a3 && block < b3 {
            d3 + (block - a3) * 256
        } else {
            scratch
        };
        let to = dest_row.min(scratch);
        // SAFETY: a row's outputs are its three parts in order, and `W` splits into `(HeadPairs, Duo, Head)`.
        let v_parts = unsafe {
            rows.view()
                .reshape::<Chips, Cluster<R>, RowSlices<R>, m![Parts, { P<W> }, Duo, Head]>()
        }
        .tile::<m![Parts], 1, m![Parts = 1 # 3, { P<W> }, Duo, Head]>(2);
        // SAFETY: a head's keys across all spans are its keys in order.
        let target = unsafe {
            self.values
                .view_mut()
                .reshape::<Chips, m![{ P<W> }, Duo, { K<S> }, Head]>()
        }
        .tile::<m![{ K<S> }], 256, m![
            { P<W> },
            Duo,
            { K<S> } = ({ B<R> }) #{!} ({ K<S> }),
            Head
        ]>(to);
        // SAFETY: `RowBlock::SIZE == 256`, so renaming the tiled axis to `B<R>` preserves coordinates.
        let target = unsafe {
            target.reshape::<Chips, m![{ P<W> }, Duo, { B<R> } #{!} ({ K<S> }), Head]>()
        };
        v_parts.to_hbm_view(&mut device.tdma, target);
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

/// Blocks `0..Blocks` of `rows`, blocks 0 and 1 landed in `first` and `second`, writing the
/// final result into caller-owned `last` so runtime tile selection does not merge tensor ownership.
pub(super) fn trips_into<Blocks, I, O, R, Chips, D, LE, RE, S, Place, P, Next, Contract, Store>(
    device: &mut Device,
    (rows, place, _): (&S, Place, PhantomData<Blocks>),
    (first, second): (&mut InDm<I, O, R, Chips, LE>, &mut InDm<I, O, R, Chips, LE>),
    last: &mut Result<D, I, O, R, Chips, RE>,
    pending: P,
    mut next: Next,
    mut contract: Contract,
    store: &mut Store,
) where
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
    let end = Blocks::SIZE - 1;
    // Two results, so that a block contracts while the block before it is stored.
    let mut other: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let (kept, held) = if const { Blocks::SIZE % 2 == 1 } {
        (last, &mut other)
    } else {
        (&mut other, last)
    };
    let register = super::fill(device, first);
    contract(device, &register, kept);
    drop(register);
    pending.store(device, store);
    if const { Blocks::SIZE > 1 } {
        let mut next_register = super::fill(device, second);
        if const { Blocks::SIZE > 2 } {
            rows.to_dm(device, 2, first);
        }
        for pair in 0..end / 2 {
            let block = 2 * pair + 1;
            contract(device, &next_register, held);
            drop(next_register);
            rows.to_dm(device, (block + 2).min(end), second);
            store(device, kept, place(block - 1));
            let register = super::fill(device, first);
            contract(device, &register, kept);
            drop(register);
            rows.to_dm(device, (block + 3).min(end), first);
            store(device, held, place(block));
            next_register = super::fill(device, second);
        }
        if const { Blocks::SIZE % 2 == 0 } {
            contract(device, &next_register, held);
            drop(next_register);
            store(device, kept, place(end - 1));
        } else {
            drop(next_register);
        }
    }
    next(device, 0, first);
    next(device, 1, second);
}

/// Blocks `0..Blocks` of `rows`, blocks 0 and 1 landed in `first` and `second`: each block fills
/// while the one before it contracts, and is stored at its block of the rows (`place`) while the
/// one after it contracts. `pending` is stored once the first contraction is issued, and once the
/// last is issued `next` lands blocks 0 and 1 of the rows that follow. Returns those two landings
/// and the last result, not yet stored, with its block of the rows.
pub(super) fn trips<Blocks, I, O, R, Chips, D, LE, RE, S, Place, P, Next, Contract, Store>(
    device: &mut Device,
    (rows, place, blocks): (&S, Place, PhantomData<Blocks>),
    (mut first, mut second): (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    pending: P,
    next: Next,
    contract: Contract,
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
    let mut last: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    trips_into(
        device,
        (rows, &place, blocks),
        (&mut first, &mut second),
        &mut last,
        pending,
        next,
        contract,
        store,
    );
    ((first, second), (last, place(Blocks::SIZE - 1)))
}
