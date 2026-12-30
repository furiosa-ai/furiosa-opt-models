//! Rows in HBM projected by a register-resident row tile.
//!
//! - Each cluster holds its half of a block of rows in the register file, one K group a slice,
//!   while the pass's weight, resident in data memory, streams past it in 64-byte packets of
//!   eight outputs by four features, each packet over every row group of the tile.
//! - Slices are output groups by K groups; the K groups' FP32 partials sum in the inter-slice
//!   reduction of the same command, and each output rounds to BF16 once.
//! - A block's rows are written in every output group's slices; the next block arrives, and the
//!   register of the next fills, while the current block contracts.
//! - A bias adds `bias / parts` to every K group's partial sums before the reduction, so each
//!   output still rounds once; FP32 outputs hold the reduced sums unrounded.

use super::kernel::Tiling;
use super::{Matrix, tiling};
use crate::primitives::contract::Nest;
use crate::primitives::hardware::layout::Hbm;
use crate::primitives::hardware::ve;
use crate::primitives::hardware::ve::{Packets, Stored, Turned};
use crate::primitives::{Contract, Map, Monoid, Transport, contramap, map};
use crate::{Module, primitives};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
pub(crate) use live::Projection as LiveProjection;

pub(crate) mod grouped;
mod live;
pub(crate) mod panels;
mod swiglu;

/// Rows projected by `weight` plus `bias`, block by block, into `Out` rows.
pub(crate) struct Projection<'a, I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias, Out = bf16>
{
    weight: &'a HbmTensor<bf16, Chips, m![O, I]>,
    bias: &'a Bias,
    rows: PhantomData<(R, Out)>,
}

impl<'a, I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias, Out>
    Projection<'a, I, O, R, Chips, Bias, Out>
{
    pub(crate) const fn new(weight: &'a HbmTensor<bf16, Chips, m![O, I]>, bias: &'a Bias) -> Self {
        Self {
            weight,
            bias,
            rows: PhantomData,
        }
    }
}

/// BF16 elements one register fill holds a slice: one bank, so the next fill takes the other.
const REGISTER: usize = 16_384;

#[derive(Clone, Copy)]
struct Config {
    /// K groups: the slices whose partials one inter-slice reduction sums.
    parts: usize,
    /// Outputs one slice holds after the reduction, for each of its rows.
    kept: usize,
    passes: usize,
}

/// The row tile of `(input, output)` at a cluster's rows of `rows`, checked against the register,
/// slab and slice geometry so a tile that cannot hold fails to compile.
impl Config {
    const fn new(input: usize, output: usize, rows: usize) -> Self {
        let (parts, kept, passes) = tiling::row_tile(input, output, tiling::half(rows));
        let tiling = Config {
            parts,
            kept,
            passes,
        };
        let chunk = input / parts;
        let outputs = tiling.outputs(rows);
        assert!(input.is_multiple_of(parts) && chunk.is_multiple_of(4));
        assert!(tiling::half(rows) * chunk <= REGISTER);
        assert!(kept.is_multiple_of(8) && outputs * chunk * 2 <= tiling::SLAB);
        assert!(256 / parts * outputs * passes == output);
        tiling
    }

    /// Outputs a slice computes in a pass: the reduction spreads them over its K groups, kept a
    /// slice.
    const fn outputs(self, rows: usize) -> usize {
        self.parts / (tiling::half(rows) / 8) * self.kept
    }
}

/// Features of one K group.
#[derive(Clone, Debug)]
pub(crate) struct Chunked<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Chunked<I, O, R> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize = I::SIZE / Config::new(I::SIZE, O::SIZE, R::SIZE).parts;
}

/// Each slice keeps its output group's outputs over one K group; tile `at` is pass `at`.
impl<I: AxisName, O: AxisName, R: AxisName> Tiling<I, O> for Chunked<I, O, R> {
    type Cluster = Cluster<R>;
    type Slices = Slices<I, O, R>;
    type Rows = m![O % ({ Ns<I, O, R> })];
    type Inputs = m![I % ({ Ks<I, O, R> })];
    type Restorations = m![O % ({ Ns<I, O, R> }) / ({ Ns<I, O, R> })];
    type Restored = m![O % ({ Ns<I, O, R> })];

    fn to_dm<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![O, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Cluster<R>, Slices<I, O, R>, E> {
        contramap::<DmTensor<D, X, Cluster<R>, Slices<I, O, R>, E>, { Transport::Tdma }, (), _>(
            device,
            tensor
                .view()
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O, { K }]>(at),
        )
    }
}

/// Outputs a slice computes in a pass.
#[derive(Clone, Debug)]
pub(crate) struct SliceOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for SliceOutputs<I, O, R> {
    const NAME: Ident = Ident::new("RowSliceOutputs");
    const SIZE: usize = Config::new(I::SIZE, O::SIZE, R::SIZE).outputs(R::SIZE);
}

/// Outputs a pass computes.
#[derive(Clone, Debug)]
pub(crate) struct PassOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PassOutputs<I, O, R> {
    const NAME: Ident = Ident::new("RowPassOutputs");
    const SIZE: usize = {
        let tiling = Config::new(I::SIZE, O::SIZE, R::SIZE);
        256 / tiling.parts * tiling.outputs(R::SIZE)
    };
}

/// Outputs a slice keeps of each row after the reduction.
#[derive(Clone, Debug)]
pub(crate) struct KeptOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for KeptOutputs<I, O, R> {
    const NAME: Ident = Ident::new("RowKeptOutputs");
    const SIZE: usize = Config::new(I::SIZE, O::SIZE, R::SIZE).kept;
}

/// Weight passes.
#[derive(Clone, Debug)]
pub(crate) struct Passes<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Passes<I, O, R> {
    const NAME: Ident = Ident::new("RowPasses");
    const SIZE: usize = Config::new(I::SIZE, O::SIZE, R::SIZE).passes;
}

/// Rows a cluster holds of a block.
#[derive(Clone, Debug)]
pub(crate) struct Half<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for Half<R> {
    const NAME: Ident = Ident::new("RowHalf");
    const SIZE: usize = tiling::half(R::SIZE);
}

/// The rows of one block, both clusters'.
#[derive(Clone, Debug)]
pub(crate) struct RowBlock<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for RowBlock<R> {
    const NAME: Ident = Ident::new("RowBlock");
    const SIZE: usize = 2 * Half::<R>::SIZE;
}

/// The blocks of the rows, in row order.
#[derive(Clone, Debug)]
pub(crate) struct RowBlocks<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for RowBlocks<R> {
    const NAME: Ident = Ident::new("RowBlocks");
    const SIZE: usize = R::SIZE / (2 * Half::<R>::SIZE);
}

type Ks<I, O, R> = Symbol<Chunked<I, O, R>>;
type Ns<I, O, R> = Symbol<SliceOutputs<I, O, R>>;
type Np<I, O, R> = Symbol<PassOutputs<I, O, R>>;
type Nr<I, O, R> = Symbol<KeptOutputs<I, O, R>>;
type Hr<R> = Symbol<Half<R>>;
type B<R> = Symbol<RowBlock<R>>;
type Bs<R> = Symbol<RowBlocks<R>>;

/// The rows as blocks.
type Blocked<R, W> = m![{ Bs<R> }, { B<R> }, W];

type Cluster<R> = m![{ B<R> } / ({ Hr<R> })];
/// Output groups by K groups.
type Slices<I, O, R> = m![O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }), I / ({ Ks<I, O, R> })];
/// After the reduction: output groups, the outputs the K groups spread over, row groups.
type Kept<I, O, R> = m![
    O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    { B<R> } % ({ Hr<R> }) / 8
];

type Weight<I, O, R, Chips> = DmTensor<
    bf16,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![O % ({ Ns<I, O, R> }), I % ({ Ks<I, O, R> })],
>;
/// A block's rows, a copy in every output group, in the order `E` the rows arrive in.
pub(crate) type InDm<I, O, R, Chips, E> = DmTensor<bf16, Chips, Cluster<R>, Slices<I, O, R>, E>;
/// A cluster's rows of a block, row-major.
type Lines<I, O, R> = m![{ B<R> } % ({ Hr<R> }), I % ({ Ks<I, O, R> })];
/// A cluster's rows of a block, head-major as heads of `H` features.
type Columns<I, O, R, H> = m![
    I % ({ Ks<I, O, R> }) / ({ Symbol<H> }),
    { B<R> } % ({ Hr<R> }),
    I % ({ Symbol<H> })
];
/// A cluster's rows of a block, eight a lane: K quads outermost, then row groups.
type Register<I, O, R, Chips> = TrfTensor<
    bf16,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![{ B<R> } % 8],
    m![I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32, { B<R> } % 32 / 8, I % 4],
>;
/// Eight rows of a slice and their kept outputs, in the order `E` the rows leave in.
pub(crate) type Result<D, I, O, R, Chips, E> = DmTensor<D, Chips, Cluster<R>, Kept<I, O, R>, E>;
/// Eight rows of a slice, each with its kept outputs in order.
pub(crate) type Rows<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> })];
/// The kept outputs of eight rows head by head, each head's rows in order.
type Heads<I, O, R, H> = m![
    O % ({ Nr<I, O, R> }) / ({ Symbol<H> }),
    { B<R> } % 8,
    O % ({ Symbol<H> })
];

impl<'s, 't, I, O, R, Chips, Bias, Out, SourceOrder, SinkOrder, S, T> Module<(&'s S, &'t mut T)>
    for Projection<'_, I, O, R, Chips, Bias, Out>
where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Out: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    T: Sink<Out, I, O, R, Chips, Order = SinkOrder>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, (rows, output): (&'s S, &'t mut T)) {
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            Pass::<_, Out, SinkOrder>(self, PhantomData).forward(
                device,
                (
                    pass,
                    rows,
                    |device: &mut Device, kept: &Result<Out, I, O, R, Chips, SinkOrder>, block| {
                        output.store(device, kept, (block, pass))
                    },
                ),
            );
        }
    }
}

axes![Parts = 3];

impl<'i, 'o, I: AxisName, O: AxisName, R: AxisName, Chips: M, W: AxisName>
    Module<(
        &'i HbmTensor<bf16, Chips, m![R, I]>,
        (
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
        ),
    )> for Projection<'_, I, O, R, Chips, ()>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (first, second, third)): (
            &'i HbmTensor<bf16, Chips, m![R, I]>,
            (
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            ),
        ),
    ) {
        const { assert!(O::SIZE == 3 * W::SIZE) };
        if const {
            <Passes<I, O, R> as AxisName>::SIZE == 3
                && <PassOutputs<I, O, R> as AxisName>::SIZE == W::SIZE
        } {
            let store_part = |device: &mut Device,
                              kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                              output: &mut HbmTensor<bf16, Chips, m![R, W]>,
                              block: usize| {
                // SAFETY: the blocks split the rows in order, and a part's columns are its pass's
                // outputs.
                let blocked = unsafe {
                    output
                        .view_mut()
                        .reshape::<Chips, m![{ Bs<R> }, { B<R> }, O % ({ Np<I, O, R> })]>()
                };
                let tile = blocked.tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O % ({ Np<I, O, R> })
                ]>(block);
                contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), tile));
            };
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    0,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, first, block),
                ),
            );
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    1,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, second, block),
                ),
            );
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    2,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, third, block),
                ),
            );
        } else {
            let mut joint: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
            self.forward(&mut *device, (input, &mut joint));
            // SAFETY: a row's outputs are its three parts in order.
            let parts = unsafe { joint.view().reshape::<Chips, m![R, Parts, W]>() };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    parts.tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(0),
                    first.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    parts.tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(1),
                    second.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    parts.tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(2),
                    third.view_mut(),
                ),
            );
        }
    }
}

/// Weight pass `pass` over every block of `rows`, each block's result through `store`.
struct Pass<'a, P, D, E>(&'a P, PhantomData<(D, E)>);

impl<
    's,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Scalar,
    D,
    SourceOrder,
    SinkOrder,
    S,
    Store,
> Module<(usize, &'s S, Store)>
    for Pass<'_, Projection<'_, I, O, R, Chips, Bias, Scalar>, D, SinkOrder>
where
    D: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, SinkOrder>, usize),
{
    type Output = ();

    fn forward(&self, device: &mut Device, (pass, rows, mut store): (usize, &'s S, Store)) {
        let fill = |device: &mut Device, in_dm: &InDm<I, O, R, Chips, SourceOrder>| {
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                in_dm.view(),
            )
        };
        let blocks = <Bs<R> as M>::SIZE;
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        // Two results, so that a block contracts while the block before it is stored.
        let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        // The first rows are written ahead of the weight, which the first contraction waits for
        // anyway.
        rows.to_dm(device, 0, &mut first);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let slab: Weight<I, O, R, Chips> = self.0.weight.tile::<Chunked<I, O, R>>(device, pass);
        let offsets = self.0.bias.pass(device, pass);
        // Block b contracts while block b + 1 fills and block b + 2 arrives.
        for pair in 0..blocks / 2 {
            let block = 2 * pair;
            let register = fill(device, &first);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &register, &mut kept);
            let next = fill(device, &second);
            rows.to_dm(device, (block + 2).min(blocks - 1), &mut first);
            store(device, &kept, block);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &next, &mut held);
            rows.to_dm(device, (block + 3).min(blocks - 1), &mut second);
            store(device, &held, block + 1);
        }
        if const { <Bs<R> as M>::SIZE % 2 == 1 } {
            let register = fill(device, &first);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &register, &mut kept);
            store(device, &kept, blocks - 1);
        }
    }
}

/// Rows a projection reads: row-major, or head-major as heads of `H` features.
pub(crate) trait Source<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// Capacity in rows of the backing storage.
    type Envelope: AxisName;

    /// The order a block's rows are written in: the order they arrive in.
    type Order: M;

    /// Block `block`'s rows into `in_dm`.
    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    );
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Source<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![R, I]>
{
    type Envelope = R;
    type Order = Lines<I, O, R>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        // SAFETY: the blocks split the rows in order; every cell keeps its address.
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                unsafe { self.view().reshape::<Chips, Blocked<R, I>>() }
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> }, I]>(block),
                in_dm.view_mut(),
            ),
        );
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, H: AxisName> Source<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>
{
    type Envelope = R;
    type Order = Columns<I, O, R, H>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        // SAFETY: within each head, the blocks split the rows in order; every cell keeps its
        // address.
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                unsafe {
                    self.view().reshape::<Chips, m![
                        I / ({ Symbol<H> }),
                        { Bs<R> },
                        { B<R> },
                        I % ({ Symbol<H> })
                    ]>()
                }
                .tile::<m![{ Bs<R> }], 1, m![
                    I / ({ Symbol<H> }),
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> },
                    I % ({ Symbol<H> })
                ]>(block),
                in_dm.view_mut(),
            ),
        );
    }
}

/// What a pass adds to its FP32 sums before they round: nothing, or every output's bias.
pub(crate) trait Offset<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// The operand a pass reads.
    type Pass;

    /// The operand of pass `pass`.
    fn pass(&self, device: &mut Device, pass: usize) -> Self::Pass;

    /// One block's rows by the pass's weight: every output of the pass for the cluster's rows.
    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        pass: (&Weight<I, O, R, Chips>, &Self::Pass),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    );
}

/// How a block's FP32 sums are stored: rounded once to BF16, or as they are.
pub(crate) trait Rounding: Stored<Lane = f32> {
    /// The outputs of a stored packet.
    type Packet<O: AxisName>: M;

    /// A slice's stored packets of eight rows.
    type Grouped<I: AxisName, O: AxisName, R: AxisName>: M;
}

impl Rounding for bf16 {
    type Packet<O: AxisName> = m![O % 4];
    type Grouped<I: AxisName, O: AxisName, R: AxisName> =
        m![O % ({ Nr<I, O, R> }) / 4, { B<R> } % 8];
}

impl Rounding for f32 {
    type Packet<O: AxisName> = m![O % 2];
    type Grouped<I: AxisName, O: AxisName, R: AxisName> =
        m![O % ({ Nr<I, O, R> }) / 2, { B<R> } % 8];
}

// The outputs stay one stream digit until the lane fold: the accumulator check reads a split
// digit outside the reduced one as reduced, and counts every output as a slot.
type Folded<I, O, R> = m![
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    O % ({ Nr<I, O, R> }) / 8,
    { B<R> } % ({ Hr<R> }) / 8,
    O % 8
];

/// A pass's outputs' bias divided by the K groups, which is exact, in every K group's slices: the
/// groups' sums carry the whole bias once they are reduced.
type Offsets<I, O, R, Chips> = VrfTensor<
    f32,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }), O % ({ Nr<I, O, R> }) / 8, O % 8],
>;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips> for () {
    type Pass = ();

    fn pass(&self, _: &mut Device, _: usize) {}

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, ()): (&Weight<I, O, R, Chips>, &()),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        contract(
            device,
            (weight, register),
            |x| x.reduce_slices::<{ Monoid::Sum }, _, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(),
            kept,
        );
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips>
    for HbmTensor<f32, Chips, m![O]>
{
    type Pass = Offsets<I, O, R, Chips>;

    fn pass(&self, device: &mut Device, pass: usize) -> Offsets<I, O, R, Chips> {
        type Group<I, O, R> =
            m![O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }), O % ({ Nr<I, O, R> }) / 8];
        let in_dm = contramap::<
            DmTensor<f32, Chips, Cluster<R>, Slices<I, O, R>, m![O % ({ Ns<I, O, R> })]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            self.view()
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O]>(pass),
        );
        map(
            device,
            Map::<VrfTensor<f32, _, _, _, _>, Packets<Group<I, O, R>, m![O % 8]>>::on(|x| {
                x.narrow()
                    .mul(const { 1.0 / Config::new(I::SIZE, O::SIZE, R::SIZE).parts as f32 })
                    .widen()
            }),
            in_dm.view(),
        )
    }

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, offsets): (&Weight<I, O, R, Chips>, &Offsets<I, O, R, Chips>),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        contract(
            device,
            (weight, register),
            |x| {
                x.plain()
                    .plus(offsets)
                    .reduce_slices::<{ Monoid::Sum }, _, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>()
            },
            kept,
        );
    }
}

/// Rows a projection writes: row-major, or head-major as heads of `H` features.
pub(crate) trait Sink<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// Capacity in rows of the backing storage.
    type Envelope: AxisName;

    /// The order a block's projected rows wait in: the order they leave in.
    type Order: M;

    /// A block's projected rows into their pass's columns.
    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        at: (usize, usize),
    );
}

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Sink<D, I, O, R, Chips> for HbmTensor<D, Chips, m![R, O]>
{
    type Envelope = R;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        // SAFETY: the blocks split the rows in order; every cell keeps its address.
        let blocked = unsafe { self.view_mut().reshape::<Chips, Blocked<R, O>>() };
        let tile = blocked
            .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O]>(block)
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> },
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> })
            ]>(pass);
        contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), tile));
    }
}

impl<D, I, O, R, Chips, H> Sink<D, I, O, R, Chips>
    for HbmTensor<D, Chips, m![O / ({ Symbol<H> }), R, O % ({ Symbol<H> })]>
where
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    H: AxisName,
{
    type Envelope = R;
    type Order = Heads<I, O, R, H>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        let blocked = Hbm::<
            Chips,
            m![
                O / ({ Np<I, O, R> }),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> },
                { B<R> },
                O % ({ Symbol<H> })
            ],
        >::regroup_view_mut(self.view_mut());
        let tile = blocked
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> },
                { B<R> },
                O % ({ Symbol<H> })
            ]>(pass)
            .tile::<m![{ Bs<R> }], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> },
                O % ({ Symbol<H> })
            ]>(block);
        contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), tile));
    }
}

/// A pass's weight against one block's register into `kept`: every output of each slice for the
/// cluster's rows, eight outputs by four features a packet, the K groups met as `f` says.
fn contract<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    D: Rounding,
    E: M,
    F,
    Reduced: M,
    Stage: stage::Stage,
    Stashed: StashState,
    const ORDER: stage::VeOrder,
>(
    device: &mut Device,
    (weight, register): (&Weight<I, O, R, Chips>, &Register<I, O, R, Chips>),
    f: F,
    kept: &mut Result<D, I, O, R, Chips, E>,
) where
    F: for<'l> Fn(
        ve::Fetched<
            'l,
            { Tu::Main },
            Chips,
            Cluster<R>,
            Slices<I, O, R>,
            Folded<I, O, R>,
            m![{ B<R> } % 8],
        >,
    ) -> ve::Past8<
        'l,
        { Tu::Main },
        Stage,
        Chips,
        Cluster<R>,
        Kept<I, O, R>,
        Reduced,
        m![{ B<R> } % 8],
        f32,
        Stashed,
        ORDER,
    >,
{
    type Reads<I, O, R> = m![O % ({ Ns<I, O, R> }) / 8, I % ({ Ks<I, O, R> }) / 4];
    type Groups<R> = m![{ B<R> } % ({ Hr<R> }) / 8];
    primitives::contract(
        device,
        Contract::<
            DmTensor<D, Chips, Cluster<R>, Kept<I, O, R>, m![1]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<
                    m![{ Reads<I, O, R> }, O % 8 / 4],
                    m![O % 4, I % 4],
                    m![O % 4, I % 4],
                    Reads<I, O, R>,
                    m![O % 8, I % 4],
                >,
                Packets<m![{ Reads<I, O, R> }, { Groups<R> }], m![O % 8, I % 4]>,
                Packets<m![O % ({ Ns<I, O, R> }) / 8, { Groups<R> }], m![O % 8]>,
                Packets<
                    Folded<I, O, R>,
                    m![{ B<R> } % 8],
                    Turned<D::Grouped<I, O, R>, D::Packet<O>>,
                >,
            >,
        >::then(LaneMode::Interleaved, f),
        (weight.view(), register, kept.view_mut()),
    );
}
