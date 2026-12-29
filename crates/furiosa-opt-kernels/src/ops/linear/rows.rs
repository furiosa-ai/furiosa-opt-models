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

use core::marker::PhantomData;

use super::Matrix;
use super::kernel::{Contraction, Rounded, Tiling, Unrounded};
use crate::Module;
use crate::ops::linear::tiling;
use crate::ops::pointwise::activation::Silu;
use crate::ops::vector::Silu as _;
use furiosa_opt_std::prelude::*;

pub(crate) use live::Projection as LiveProjection;

pub(crate) mod grouped;
mod live;
pub(crate) mod panels;
mod swiglu;
mod tiled;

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
        tensor
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O, { K }]>(at)
            .to_dm(&mut device.tdma)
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

pub(crate) type Weight<I, O, R, Chips> = DmTensor<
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
        const {
            assert!(S::BLOCKS == T::BLOCKS);
        }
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
                kept.view().to_hbm_view(&mut device.tdma, tile);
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
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(0)
                .to_hbm_view(&mut device.tdma, first.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(1)
                .to_hbm_view(&mut device.tdma, second.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(2)
                .to_hbm_view(&mut device.tdma, third.view_mut());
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
            fill::<I, O, R, Chips, _>(device, in_dm.view())
        };
        let blocks = S::BLOCKS;
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        // Two results, so that a block contracts while the block before it is stored.
        let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        // The first rows are written ahead of the weight, which the first contraction waits for
        // anyway.
        rows.to_dm(device, 0, &mut first);
        if const { S::BLOCKS > 1 } {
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
            if const { S::BLOCKS > 2 } {
                rows.to_dm(device, (block + 2).min(blocks - 1), &mut first);
            }
            store(device, &kept, block);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &next, &mut held);
            if const { S::BLOCKS > 3 } {
                rows.to_dm(device, (block + 3).min(blocks - 1), &mut second);
            }
            store(device, &held, block + 1);
        }
        if const { S::BLOCKS % 2 == 1 } {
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

    /// Count the live blocks independently of the chosen projection tile.
    const BLOCKS: usize = <Bs<R> as M>::SIZE;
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

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Total: AxisName> Source<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![Total, I]>
{
    type Envelope = Total;
    const BLOCKS: usize = {
        assert!(Total::SIZE.is_multiple_of(RowBlock::<R>::SIZE));
        Total::SIZE / RowBlock::<R>::SIZE
    };
    type Order = Lines<I, O, R>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        // SAFETY: the blocks split the rows in order; every cell keeps its address.
        unsafe { self.view().reshape::<Chips, m![Total / ({B<R>}),{B<R>},I]>() }
            .tile::<m![Total / ({B<R>})], 1, m![Total / ({B<R>}) = 1 # (Total / ({B<R>})), { B<R> }, I]>(block)
            .to_dm_view(&mut device.tdma, in_dm.view_mut());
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
        ]>(block)
        .to_dm_view(&mut device.tdma, in_dm.view_mut());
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

/// The reduced FP32 sums of a block, one stream a slice of eight rows by its kept outputs.
type Reduced<'l, I, O, R, C> = VectorFinalTensor<
    'l,
    { Tu::Main },
    f32,
    C,
    Cluster<R>,
    Kept<I, O, R>,
    m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    m![{ B<R> } % 8],
>;

/// How a block's FP32 sums are stored: rounded once to BF16, or as they are.
pub(crate) trait Rounding: MaterializableScalar {
    fn to_dm<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: &mut Result<Self, I, O, R, Chips, E>,
    );
}

impl Rounding for bf16 {
    fn to_dm<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: &mut Result<bf16, I, O, R, Chips, E>,
    ) {
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![{ B<R> } % 8],
            m![O % ({ Nr<I, O, R> }) / 4, { B<R> } % 8],
            m![O % 4],
            _,
            _,
        >(sums, kept.view_mut());
    }
}

impl Rounding for f32 {
    fn to_dm<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: &mut Result<f32, I, O, R, Chips, E>,
    ) {
        Unrounded::tail::<_, _, _, _, m![O % ({ Nr<I, O, R> }) / 2, { B<R> } % 8], m![O % 2], _>(
            sums,
        )
        .commit_view(kept.view_mut());
    }
}

// The outputs stay one stream digit until the lane fold: the accumulator check reads a split
// digit outside the reduced one as reduced, and counts every output as a slot.
type Folded<I, O, R> = m![
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    O % ({ Nr<I, O, R> }) / 8,
    { B<R> } % ({ Hr<R> }) / 8,
    O % 8
];

impl<I: AxisName, O: AxisName, R: AxisName> Chunked<I, O, R> {
    /// A pass's weight against one block's register: every output of each slice for the
    /// cluster's rows, eight outputs by four features a packet, before the K groups meet.
    fn packets<'l, Chips: M>(
        device: &'l mut Device,
        weight: &'l Weight<I, O, R, Chips>,
        register: &'l Register<I, O, R, Chips>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        Folded<I, O, R>,
        m![{ B<R> } % 8],
    > {
        Contraction::<I, O>::packets::<
            m![O % ({ Ns<I, O, R> }) / 8],
            m![I % ({ Ks<I, O, R> }) / 4],
            m![O % 8],
            m![{ B<R> } % ({ Hr<R> }) / 8],
            Folded<I, O, R>,
            m![{ B<R> } % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, weight, register)
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips> for () {
    type Pass = ();

    fn pass(&self, _: &mut Device, _: usize) {}

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, ()): (&Weight<I, O, R, Chips>, &()),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        let sums = Chunked::<I, O, R>::packets(device, weight, register)
            .vector_init()
            .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final();
        D::to_dm(sums, kept);
    }
}

/// SiLU of the full FP32 gate projection, before conversion to the result type.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips> for Silu {
    type Pass = ();

    fn pass(&self, _: &mut Device, _: usize) {}

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, ()): (&Weight<I, O, R, Chips>, &()),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        let gate = Chunked::<I, O, R>::packets(device, weight, register)
            .vector_init()
            .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![O % ({ Nr<I, O, R> }) / 8, O % 8, { B<R> } % 8 / 4],
                m![{ B<R> } % 4],
            >()
            .vector_silu()
            .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8],m![{ B<R> } % 8]>()
            .vector_final();
        D::to_dm(gate, kept);
    }
}

/// A pass's outputs' bias divided by the K groups, which is exact, in every K group's slices: the
/// groups' sums carry the whole bias once they are reduced.
type Offsets<I, O, R, Chips> = VrfTensor<
    f32,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }), O % ({ Nr<I, O, R> }) / 8, O % 8],
>;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips>
    for HbmTensor<f32, Chips, m![O]>
{
    type Pass = Offsets<I, O, R, Chips>;

    fn pass(&self, device: &mut Device, pass: usize) -> Offsets<I, O, R, Chips> {
        type Group<I, O, R> =
            m![O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }), O % ({ Nr<I, O, R> }) / 8];
        let in_dm: DmTensor<f32, Chips, Cluster<R>, Slices<I, O, R>, m![O % ({ Ns<I, O, R> })]> =
            self.view()
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O]>(pass)
                .to_dm(&mut device.tdma);
        device
            .main
            .begin(in_dm.view())
            .fetch::<Group<I, O, R>, m![O % 8]>()
            .collect::<Group<I, O, R>, m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Group<I, O, R> }, O % 8 / 4 % 2], m![O % 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0 / Config::new(I::SIZE, O::SIZE, R::SIZE).parts as f32 },
            )
            .vector_widen_concat::<Group<I, O, R>, m![O % 8]>()
            .vector_final()
            .to_vrf(&mut device.sub)
    }

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, offsets): (&Weight<I, O, R, Chips>, &Offsets<I, O, R, Chips>),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        let sums = Chunked::<I, O, R>::packets(device, weight, register)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, offsets)
            .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final();
        D::to_dm(sums, kept);
    }
}

/// Rows a projection writes: row-major, or head-major as heads of `H` features.
pub(crate) trait Sink<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// Capacity in rows of the backing storage.
    type Envelope: AxisName;
    /// Number of output blocks carried by this sink.
    const BLOCKS: usize = <Bs<R> as M>::SIZE;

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

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, Total: AxisName>
    Sink<D, I, O, R, Chips> for HbmTensor<D, Chips, m![Total, O]>
{
    type Envelope = Total;
    const BLOCKS: usize = {
        assert!(Total::SIZE.is_multiple_of(RowBlock::<R>::SIZE));
        Total::SIZE / RowBlock::<R>::SIZE
    };
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        // SAFETY: the blocks split the rows in order; every cell keeps its address.
        let blocked = unsafe {
            self.view_mut()
                .reshape::<Chips, m![Total / ({B<R>}),{B<R>},O]>()
        };
        let tile = blocked
            .tile::<m![Total / ({B<R>})], 1, m![Total / ({B<R>}) = 1 #{!} (Total / ({B<R>})), { B<R> }, O]>(block)
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                Total / ({B<R>}) = 1 #{!} (Total / ({B<R>})),
                { B<R> },
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> })
            ]>(pass);
        if const {
            Chips::SIZE == 4
                && size_of::<D>() == 2
                && R::SIZE == 128
                && O::SIZE == 6144
                && (I::SIZE == 2048 || I::SIZE == 512)
        } {
            // Put the eight row groups next to each other in each 384-column
            // strip. Both the shared down and O projections use this sink.
            let packed: DmTensor<
                D,
                Chips,
                Cluster<R>,
                m![O % ({Np<I,O,R>}) /384,{B<R>} % ({Hr<R>}) / 8,1 # 2],
                m![{B<R>}%8,O%384],
            > = kept.to_dm(&mut device.tdma);
            packed.view().to_hbm_view(&mut device.tdma, tile);
        } else if const {
            Chips::SIZE == 4
                && size_of::<D>() == 2
                && R::SIZE == 128
                && I::SIZE == 6144
                && O::SIZE == 2048
        } {
            let packed: DmTensor<
                D,
                Chips,
                Cluster<R>,
                m![O % ({Np<I,O,R>}) /128,{B<R>} % ({Hr<R>}) / 8,1 # 2],
                m![{B<R>}%8,O%128],
            > = kept.to_dm(&mut device.tdma);
            packed.view().to_hbm_view(&mut device.tdma, tile);
        } else if const {
            Chips::SIZE == 4
                && size_of::<D>() == 2
                && R::SIZE == 128
                && I::SIZE == 6144
                && (O::SIZE == 256 || O::SIZE == 512)
        } {
            let packed: DmTensor<
                D,
                Chips,
                Cluster<R>,
                m![{B<R>} % ({Hr<R>}) / 8,O % ({Np<I,O,R>}) /128 # 32],
                m![{B<R>}%8,O%128],
            > = kept.to_dm(&mut device.tdma);
            packed.view().to_hbm_view(&mut device.tdma, tile);
        } else {
            kept.view().to_hbm_view(&mut device.tdma, tile);
        }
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
        // SAFETY: within each head, the blocks split the rows in order, and a pass computes whole
        // heads.
        let blocked = unsafe {
            self.view_mut().reshape::<Chips, m![
                O / ({ Np<I, O, R> }),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> },
                { B<R> },
                O % ({ Symbol<H> })
            ]>()
        };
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
        kept.view().to_hbm_view(&mut device.tdma, tile);
    }
}

type PairedInput<I, O, R, Chips> = DmTensor<
    bf16,
    Chips,
    Cluster<R>,
    m![
        O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }) / 2,
        { B<R> } % ({ Hr<R> }) / 32,
        I / ({ Ks<I, O, R> })
    ],
    m![{ B<R> } % 32, I % ({ Ks<I, O, R> })],
>;

/// A 128-row input tile held once across the eight output groups.
/// Load the four even tiles in this compact layout before the odd gather.
/// Expand them only as their contractions start, while the transfer runs.
type Compact<I, O, R, Chips> = DmTensor<
    bf16,
    Chips,
    Cluster<R>,
    m![{B<R>}%({Hr<R>})/8,I/({Ks<I,O,R>})],
    m![{B<R>}%8,I%({Ks<I,O,R>})],
>;

fn fill<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
    device: &mut Device,
    rows: DmTensorView<'_, bf16, Chips, Cluster<R>, Slices<I, O, R>, E>,
) -> Register<I, O, R, Chips> {
    device.sub.begin(rows)
                .fetch::<
                    m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32],
                    m![{ B<R> } % 32 / 8, I % 4],
                >()
                .collect::<
                    m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32],
                    m![{ B<R> } % 32 / 8, I % 4],
                >()
                .to_trf()
}

fn compact<I: AxisName, O: AxisName, R: AxisName, Chips: M, Band: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![Band, I]>,
    block: usize,
) -> Compact<I, O, R, Chips> {
    const {
        assert!(
            Band::SIZE.is_multiple_of(128) && RowBlock::<R>::SIZE == 128 && Half::<R>::SIZE == 64
        );
        assert!(I::SIZE / Chunked::<I, O, R>::SIZE == 32);
    }
    // SAFETY: consecutive 128-row tiles partition the band in physical order.
    unsafe { input.view().reshape::<Chips, m![Band/({B<R>}),{B<R>},I]>() }
        .tile::<m![Band/({B<R>})], 1, m![Band/({B<R>})=1 # (Band/({B<R>})),{B<R>},I]>(block)
        .to_dm(&mut device.tdma)
}

fn expand<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    rows: Compact<I, O, R, Chips>,
) -> InDm<I, O, R, Chips, Lines<I, O, R>> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![{B<R>}%8,I%({Ks<I,O,R>})/32], m![I % 32]>()
        .switch::<Slices<I, O, R>, m![{B<R>}%8,I%({Ks<I,O,R>})/32,{B<R>}%({Hr<R>})/8]>(
            SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 32,
            },
        )
        .collect::<m![{B<R>}%8,I%({Ks<I,O,R>})/32,{B<R>}%({Hr<R>})/8,I%32/16], m![I % 16]>()
        .commit_trim::<m![I % 16]>()
        .commit()
}

/// Keep one staged tile of 128 rows for all three projections. Query and
/// KV have the same K groups but different output widths. The value and key
/// projections also share the same register fill. Stage the next input
/// separately so its transfer can overlap both register fills.
pub(crate) fn qkv<I: AxisName, O: AxisName, Q: AxisName, R: AxisName, Chips: M, Total: AxisName>(
    device: &mut Device,
    query_weight: &Weight<I, Q, R, Chips>,
    key_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    value_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &HbmTensor<bf16, Chips, m![Total, I]>,
) -> (
    HbmTensor<bf16, Chips, m![Total, Q]>,
    HbmTensor<bf16, Chips, m![Total, O]>,
    HbmTensor<bf16, Chips, m![Total, O]>,
) {
    qkv_bands::<I, O, Q, R, Chips, Total, Total>(
        device,
        query_weight,
        key_weight,
        value_weight,
        input,
        |_| unreachable!(),
    )
}

/// A full input arrives as consecutive rows. In the two-band case each chip
/// contributes one tile to each band. The second gather can then run during
/// the first four projections. Store tiles even then odd to restore row order.
pub(crate) fn qkv_bands<
    I: AxisName,
    O: AxisName,
    Q: AxisName,
    R: AxisName,
    Chips: M,
    Total: AxisName,
    Band: AxisName,
>(
    device: &mut Device,
    query_weight: &Weight<I, Q, R, Chips>,
    key_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    value_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    first: &HbmTensor<bf16, Chips, m![Band, I]>,
    second: impl FnOnce(&mut Device) -> HbmTensor<bf16, Chips, m![Band, I]>,
) -> (
    HbmTensor<bf16, Chips, m![Total, Q]>,
    HbmTensor<bf16, Chips, m![Total, O]>,
    HbmTensor<bf16, Chips, m![Total, O]>,
) {
    const {
        assert!(Passes::<I, O, R>::SIZE == 1 && Passes::<I, Q, R>::SIZE == 1);
        assert!(Chunked::<I, O, R>::SIZE == Chunked::<I, Q, R>::SIZE);
    }
    let mut queries = HbmTensor::new();
    let mut keys = HbmTensor::new();
    let mut values = HbmTensor::new();
    let mut staged = InDm::<I, O, R, Chips, Lines<I, O, R>>::new();
    if const { Band::SIZE == Total::SIZE } {
        <_ as Source<I, O, R, Chips>>::to_dm(first, device, 0, &mut staged);
    }
    // Alternate eight-output strips of K and V within each slice. The
    // feature groups and register fill are identical for both streams.
    const {
        assert!(KeptOutputs::<I, O, R>::SIZE == 8 && O::SIZE == 256);
    }
    axes![Stream = 2];
    let mut coefficients: DmTensor<
        bf16,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        m![O%({Ns<I,O,R>})/8,Stream,O%8,I%({Ks<I,O,R>})],
    > = DmTensor::new();
    #[unroll]
    for stream in 0..2 {
        let weight = if stream == 0 {
            key_weight
        } else {
            value_weight
        };
        weight.view().to_dm_view(
            &mut device.tdma,
            coefficients
                .view_mut()
                .tile::<m![Stream], 1, m![O%({Ns<I,O,R>})/8,Stream=1#{!}2,O%8,I%({Ks<I,O,R>})]>(
                    stream,
                ),
        );
    }
    let project = |device: &mut Device, staged: InDm<I, O, R, Chips, Lines<I, O, R>>| {
        // SAFETY: one register copy per output group, same groups and K order.
        let query =
            fill::<I, Q, R, Chips, Lines<I, Q, R>>(device, unsafe { staged.view().reshape() });
        let mut query_rows = Result::<bf16, I, Q, R, Chips, Rows<I, Q, R>>::new();
        <() as Offset<I, Q, R, Chips>>::contract(
            device,
            (query_weight, &()),
            &query,
            &mut query_rows,
        );
        let register = fill::<I, O, R, Chips, _>(device, staged.view());

        // Fold the same feature groups independently for each stream.
        // This produces the interleaved order directly, before packing
        // 128-feature transfers for the separate K and V tensors.
        let mut pair = Result::<bf16, I, O, R, Chips, m![{B<R>}%8,Stream,O%8]>::new();
        let sums = Contraction::<I, O>::packets::<
            m![O % ({ Ns<I,O,R> }) / 8,Stream],
            m![I % ({ Ks<I,O,R> }) / 4],
            m![O % 8],
            m![{B<R>} % ({Hr<R>}) / 8],
            m![O % ({ Ns<I,O,R> }) / 8,Stream,{B<R>} % ({Hr<R>}) / 8,O%8],
            m![{B<R>}%8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &coefficients, &register)
        .vector_init()
        .vector_inter_slice_reduce::<Kept<I, O, R>, m![Stream, O % 8]>(InterSliceReduceOpF32::Add)
        .vector_final();
        Rounded::tail::<_, _, _, _, m![{ B<R> } % 8], m![Stream,O%8/4,{ B<R> } % 8], m![O % 4], _, _>(
            sums,
            pair.view_mut(),
        );

        (query_rows, pair)
    };
    let mut store = |device: &mut Device,
                     block: usize,
                     (query_rows, pair): (
        Result<bf16, I, Q, R, Chips, Rows<I, Q, R>>,
        Result<bf16, I, O, R, Chips, m![{B<R>}%8,Stream,O%8]>,
    )| {
        <_ as Sink<bf16, I, Q, R, Chips>>::store(&mut queries, device, &query_rows, (block, 0));
        let packed: DmTensor<
            bf16,
            Chips,
            Cluster<R>,
            m![O%({Np<I,O,R>})/128,{B<R>}%({Hr<R>})/8,1 #16],
            m![{B<R>}%8,Stream,O%128],
        > = pair.to_dm(&mut device.tdma);
        #[unroll]
        for stream in 0..2 {
            let output = if stream == 0 { &mut keys } else { &mut values };
            // SAFETY: each iteration writes the next disjoint block of rows.
            let blocked = unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![Total/({B<R>}),{B<R>},O]>()
            };
            let target = blocked
                .tile::<m![Total/({B<R>})], 1, m![Total/({B<R>})=1#{!}(Total/({B<R>})),{B<R>},O]>(
                    block,
                );
            packed
                .view()
                .tile::<m![Stream], 1, m![{B<R>}%8,Stream=1 # 2,O%128]>(stream)
                .to_hbm_view(&mut device.tdma, target);
        }
    };
    let later = if const { Band::SIZE != Total::SIZE } {
        const {
            assert!(Chips::SIZE == 4 && Total::SIZE == 1024 && Band::SIZE == 512);
            assert!(RowBlock::<R>::SIZE == 128 && Half::<R>::SIZE == 64);
            assert!(I::SIZE / Chunked::<I, O, R>::SIZE == 32);
        }
        let load = |device: &mut Device, i: usize| compact::<I, O, R, Chips, _>(device, first, i);
        let project_even = |device: &mut Device, rows| {
            let tile = expand::<I, O, R, Chips>(device, rows);
            project(device, tile)
        };
        let even0 = load(device, 0);
        let even1 = load(device, 1);
        let even2 = load(device, 2);
        let even3 = load(device, 3);
        let input = second(device);
        let even0 = project_even(device, even0);
        let even1 = project_even(device, even1);
        let even2 = project_even(device, even2);
        let tile = expand::<I, O, R, Chips>(device, even3);
        // Stage the first odd input while the final even tile projects.
        <_ as Source<I, O, R, Chips>>::to_dm(&input, device, 0, &mut staged);
        let even3 = project(device, tile);
        store(device, 0, even0);
        store(device, 2, even1);
        store(device, 4, even2);
        store(device, 6, even3);
        Some(input)
    } else {
        None
    };
    let input = later.as_ref().unwrap_or(first);
    #[unroll]
    for block in 0..Band::SIZE / RowBlock::<R>::SIZE {
        let mut next = InDm::<I, O, R, Chips, Lines<I, O, R>>::new();
        if block + 1 < Band::SIZE / RowBlock::<R>::SIZE {
            <_ as Source<I, O, R, Chips>>::to_dm(input, device, block + 1, &mut next);
        }
        let result = project(device, staged);
        let target = if const { Band::SIZE == Total::SIZE } {
            block
        } else {
            1 + 2 * block
        };
        store(device, target, result);
        staged = next;
    }
    (queries, keys, values)
}

const fn packed_down<O: AxisName, Total: AxisName>() -> bool {
    O::SIZE == 512 && Total::SIZE >= 512
}

/// Keep the dense or shared activation in the same register tile for both
/// projections. Multiply the two rounded outputs directly in their slices.
/// For long shared-expert prompts, overlap the down weight read with the
/// last gate tile, then feed the product to paired down in 32-by-64 strips.
pub(crate) fn gated_down<I: AxisName, O: AxisName, R: AxisName, Chips: M, Total: AxisName>(
    device: &mut Device,
    gate_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    up_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    down_weight: &HbmTensor<bf16, Chips, m![I, O]>,
    input: &HbmTensor<bf16, Chips, m![Total, I]>,
) -> HbmTensor<bf16, Chips, m![Total, I]> {
    gated_bands::<I, O, R, Chips, Total, Total>(device, gate_weight, up_weight, down_weight, input)
        .1
}

/// Project the shared or dense expert. With a sharded input, return
/// the gathered normalized rows for routing along with the projection.
/// Replicated inputs need no gather and return `None` in the first slot.
pub(crate) fn gated_bands<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Total: AxisName,
    Band: AxisName,
>(
    device: &mut Device,
    gate_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    up_weight: &HbmTensor<bf16, Chips, m![O, I]>,
    down_weight: &HbmTensor<bf16, Chips, m![I, O]>,
    input: &HbmTensor<bf16, Chips, m![Band, I]>,
) -> (
    Option<HbmTensor<bf16, Chips, m![Total, I]>>,
    HbmTensor<bf16, Chips, m![Total, I]>,
) {
    const {
        assert!(Passes::<I, O, R>::SIZE == 1 && matches!(KeptOutputs::<I, O, R>::SIZE, 16 | 144));
        assert!(
            Total::SIZE >= RowBlock::<R>::SIZE && Total::SIZE.is_multiple_of(RowBlock::<R>::SIZE)
        );
        if packed_down::<O, Total>() {
            assert!(Chunked::<O, I, R>::SIZE == 64);
        }
    }
    let mut output = HbmTensor::new();
    let mut packed = HbmTensor::<
        bf16,
        Chips,
        m![Total / ({B<R>}), {B<R>} / 32, O / 64, {B<R>} % 32, O % 64],
    >::new();
    let mut staged = InDm::<I, O, R, Chips, Lines<I, O, R>>::new();

    let mut normalized = HbmTensor::<bf16, Chips, m![Total, I]>::new();
    let gather =
        |device: &mut Device, y: &mut HbmTensor<bf16, Chips, m![Total, I]>, half: usize| {
            if const { Band::SIZE != Total::SIZE } {
                const {
                    assert!(
                        Chips::SIZE == 4
                            && Band::SIZE == 256
                            && Total::SIZE == 1024
                            && O::SIZE == 512
                            && R::SIZE == 128
                    );
                }
                axes![TileParity = 2];
                // SAFETY: two 128-row tiles per owner, with the owner axis outermost.
                let local = unsafe { input.view().reshape::<Chips, m![TileParity, R, I]>() }
                    .tile::<m![TileParity], 1, m![TileParity=1 # 2,R,I]>(half);
                // SAFETY: the two transfers fill disjoint halves in original row order.
                let dest = unsafe {
                    y.view_mut()
                        .reshape::<m![4], m![{ Chips }, TileParity, R, I]>()
                }
                .tile::<m![TileParity], 1, m![{Chips},TileParity=1 #{!} 2,R,I]>(half);
                local.to_hbm_view(&mut device.tdma, dest);
            }
        };
    if const { Band::SIZE == Total::SIZE } {
        <_ as Source<I, O, R, Chips>>::to_dm(input, device, 0, &mut staged);
    } else {
        gather(device, &mut normalized, 0);
    }
    let gate = gate_weight.tile::<Chunked<I, O, R>>(device, 0);
    let up = up_weight.tile::<Chunked<I, O, R>>(device, 0);
    let project = |device: &mut Device,
                   register: &Register<I, O, R, Chips>|
     -> Result<bf16, I, O, R, Chips, Rows<I, O, R>> {
        let mut gate_rows = Result::<bf16, I, O, R, Chips, Rows<I, O, R>>::new();
        let mut up_rows = Result::<bf16, I, O, R, Chips, Rows<I, O, R>>::new();
        <Silu as Offset<I, O, R, Chips>>::contract(device, (&gate, &()), register, &mut gate_rows);
        <() as Offset<I, O, R, Chips>>::contract(device, (&up, &()), register, &mut up_rows);
        let up_values = device
            .sub
            .begin(up_rows.view())
            .fetch::<m![{B<R>}%8,O%({Nr<I,O,R>})/16], m![O % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{B<R>}%8,O%({Nr<I,O,R>})/8], m![O % 8]>()
            .to_vrf::<m![{B<R>}%8,O%({Nr<I,O,R>})/8,O%8]>();
        device
            .main
            .begin(gate_rows.view())
            .fetch::<m![{B<R>}%8,O%({Nr<I,O,R>})/16], m![O % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{B<R>}%8,O%({Nr<I,O,R>})/8], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{B<R>}%8,O%({Nr<I,O,R>})/4], m![O % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up_values)
            .vector_widen_concat::<m![{B<R>}%8,O%({Nr<I,O,R>})/8], m![O % 8]>()
            .vector_final()
            .cast::<bf16, m![O%8 # 16]>()
            .commit_trim::<m![O % 8]>()
            .commit()
    };
    let mut store = |device: &mut Device,
                     block: usize,
                     product: Result<bf16, I, O, R, Chips, Rows<I, O, R>>| {
        if const { packed_down::<O, Total>() } {
            // Each down-projection slice consumes 64 features at a time.
            // Write 32 rows together to match the following paired read.
            let strip: DmTensor<
                bf16,
                Chips,
                Cluster<R>,
                m![O / 64,1 # 4,{B<R>} % ({Hr<R>}) / 8],
                m![{B<R>}%8, O%64],
            > = product.to_dm(&mut device.tdma);
            let target = packed.view_mut().tile::<
                m![Total / ({B<R>})], 1,
                m![Total / ({B<R>}) = 1 #{!} (Total / ({B<R>})), {B<R>} / 32, O / 64, {B<R>} % 32, O % 64],
            >(block);
            strip.view().to_hbm_view(&mut device.tdma, target);
        } else {
            <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &product, (block, 0));
        }
    };
    if const { Band::SIZE != Total::SIZE } {
        // Each chip owns two consecutive tiles. Read only the first
        // tile from each chip until the second gather is complete.
        let e0 = compact::<I, O, R, Chips, _>(device, &normalized, 0);
        let e1 = compact::<I, O, R, Chips, _>(device, &normalized, 2);
        let e2 = compact::<I, O, R, Chips, _>(device, &normalized, 4);
        let e3 = compact::<I, O, R, Chips, _>(device, &normalized, 6);
        gather(device, &mut normalized, 1);
        // Expand the next tile on the sub context while the current
        // register is used for both main-context contractions.
        let expand = |device: &mut Device, rows| expand::<I, O, R, Chips>(device, rows);
        let stage = |device: &mut Device, rows: InDm<I, O, R, Chips, Lines<I, O, R>>| {
            fill::<I, O, R, Chips, _>(device, rows.view())
        };
        let e0 = expand(device, e0);
        let reg = stage(device, e0);
        let e1 = expand(device, e1);
        let e0 = project(device, &reg);
        let reg = stage(device, e1);
        let e2 = expand(device, e2);
        let e1 = project(device, &reg);
        let reg = stage(device, e2);
        let e3 = expand(device, e3);
        let e2 = project(device, &reg);
        let reg = stage(device, e3);
        let e3 = project(device, &reg);
        <_ as Source<I, O, R, Chips>>::to_dm(&normalized, device, 1, &mut staged);
        store(device, 0, e0);
        store(device, 2, e1);
        store(device, 4, e2);
        store(device, 6, e3);
    }
    let mut down = Weight::<O, I, R, Chips>::new();
    // Replicated inputs visit all blocks. Split inputs still need the
    // odd block from each chip, starting with the prefetched block 1.
    #[unroll]
    for i in 0..(if Band::SIZE == Total::SIZE {
        Total::SIZE / RowBlock::<R>::SIZE
    } else {
        4
    }) {
        let mut next = InDm::<I, O, R, Chips, Lines<I, O, R>>::new();
        let block = if const { Band::SIZE == Total::SIZE } {
            i
        } else {
            2 * i + 1
        };
        if block + 1 < Total::SIZE / RowBlock::<R>::SIZE {
            if const { Band::SIZE == Total::SIZE } {
                <_ as Source<I, O, R, Chips>>::to_dm(input, device, block + 1, &mut next);
            } else {
                <_ as Source<I, O, R, Chips>>::to_dm(&normalized, device, block + 2, &mut next);
            }
        } else if const { packed_down::<O, Total>() } {
            down = down_weight.tile::<Chunked<O, I, R>>(device, 0);
        }
        let register = fill::<I, O, R, Chips, _>(device, staged.view());
        let product = project(device, &register);
        staged = next;
        store(device, block, product);
    }
    let result = if const { packed_down::<O, Total>() } {
        paired_down::<O, I, R, Chips, Total>(device, &down, |device, block| {
            packed.view().tile::<
                m![Total / ({B<R>})], 1,
                m![Total / ({B<R>}) = 1 # (Total / ({B<R>})), {B<R>} / 32, O / 64, {B<R>} % 32, O % 64],
            >(block).to_dm(&mut device.tdma)
        })
    } else {
        let down = down_weight.tile::<Chunked<O, I, R>>(device, 0);
        prefetched::<O, I, R, Chips, Total>(device, &down, &output)
    };
    let gathered = if const { Band::SIZE == Total::SIZE } {
        None
    } else {
        Some(normalized)
    };
    (gathered, result)
}

/// Reuse a single slab of prefetched coefficients for every row block.
/// Stage the next activation block while the current block enters the TRF.
pub(crate) fn prefetched<I: AxisName, O: AxisName, R: AxisName, Chips: M, Total: AxisName>(
    device: &mut Device,
    weight: &Weight<I, O, R, Chips>,
    rows: &HbmTensor<bf16, Chips, m![Total, I]>,
) -> HbmTensor<bf16, Chips, m![Total, O]> {
    const {
        assert!(Passes::<I, O, R>::SIZE == 1);
        assert!(Total::SIZE.is_multiple_of(RowBlock::<R>::SIZE));
    }
    // For TP4 attention output and shared down, pair the groups that
    // would otherwise read identical activations from HBM.
    if const { Chips::SIZE == 4 && R::SIZE == 128 && O::SIZE == 6144 && matches!(I::SIZE, 512 | 2048) }
    {
        let load = |device: &mut Device, block: usize| {
            paired_load::<I, O, R, Chips, Total>(device, rows, block)
        };
        return paired_down::<I, O, R, Chips, Total>(device, weight, load);
    }
    let mut output = HbmTensor::new();
    let mut staged = InDm::<I, O, R, Chips, Lines<I, O, R>>::new();
    <_ as Source<I, O, R, Chips>>::to_dm(rows, device, 0, &mut staged);
    #[unroll]
    for block in 0..Total::SIZE / RowBlock::<R>::SIZE {
        let mut next = InDm::<I, O, R, Chips, Lines<I, O, R>>::new();
        if block + 1 < Total::SIZE / RowBlock::<R>::SIZE {
            <_ as Source<I, O, R, Chips>>::to_dm(rows, device, block + 1, &mut next);
        }
        let register = fill::<I, O, R, Chips, _>(device, staged.view());
        staged = next;
        let mut kept = Result::<bf16, I, O, R, Chips, Rows<I, O, R>>::new();
        <() as Offset<I, O, R, Chips>>::contract(device, (weight, &()), &register, &mut kept);
        <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (block, 0));
    }
    output
}

/// The output and shared down projections have eight feature groups.
/// Read one copy of each activation for two output groups. Each group
/// receives 32 rows per cluster. The switch broadcasts the other half
/// into the same register lanes as a full 64-row read.
fn paired_down<I: AxisName, O: AxisName, R: AxisName, Chips: M, Total: AxisName>(
    device: &mut Device,
    weight: &Weight<I, O, R, Chips>,
    load: impl Fn(&mut Device, usize) -> PairedInput<I, O, R, Chips>,
) -> HbmTensor<bf16, Chips, m![Total, O]> {
    const {
        assert!(Half::<R>::SIZE == 64 && I::SIZE / Chunked::<I, O, R>::SIZE == 8);
        assert!(Total::SIZE >= RowBlock::<R>::SIZE);
    }
    let fill = |device: &mut Device, input: &PairedInput<I, O, R, Chips>| {
        paired_fill::<I, O, R, Chips>(device, input)
    };
    let project = |device: &mut Device, register: &Register<I, O, R, Chips>| {
        paired_project::<I, O, R, Chips>(device, weight, register)
    };
    let mut output = HbmTensor::new();
    let first = load(device, 0);
    let last = Total::SIZE / RowBlock::<R>::SIZE - 1;
    let mut register = fill(device, &first);
    if const { Total::SIZE > RowBlock::<R>::SIZE } {
        // Keep one block in DM while the current block contracts.
        // Peel the final two blocks so neither prefetch nor register
        // fill needs a conditional in the unrolled loop.
        let mut staged = load(device, 1);
        #[unroll]
        for block in 0..last - 1 {
            let ahead = load(device, block + 2);
            let kept = project(device, &register);
            register = fill(device, &staged);
            staged = ahead;
            <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (block, 0));
        }
        let kept = project(device, &register);
        register = fill(device, &staged);
        <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (last - 1, 0));
    }
    let kept = project(device, &register);
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (last, 0));
    output
}

fn paired_load<I: AxisName, O: AxisName, R: AxisName, Chips: M, Total: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chips, m![Total, I]>,
    block: usize,
) -> PairedInput<I, O, R, Chips> {
    // SAFETY: each block names consecutive rows in the same order.
    let blocked = unsafe {
        rows.view()
            .reshape::<Chips, m![Total / ({ B<R> }), { B<R> }, I]>()
    };
    blocked.tile::<
            m![Total / ({ B<R> })],
            1,
            m![Total / ({ B<R> }) = 1 # (Total / ({ B<R> })), { B<R> }, I],
        >(block)
        .to_dm(&mut device.tdma)
}

fn paired_fill<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    input: &PairedInput<I, O, R, Chips>,
) -> Register<I, O, R, Chips> {
    device
        .sub
        .begin(input.view())
        .fetch::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4], m![{ B<R> } % 32 / 8, I % 4]>()
        .switch::<
            Slices<I, O, R>,
            m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32],
        >(
            SwitchConfig::Broadcast1 {
                slice1: 2,
                slice0: 8,
            },
        )
        .collect::<
            m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32],
            m![{ B<R> } % 32 / 8, I % 4],
        >()
        .to_trf()
}

fn paired_project<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    weight: &Weight<I, O, R, Chips>,
    register: &Register<I, O, R, Chips>,
) -> Result<bf16, I, O, R, Chips, Rows<I, O, R>> {
    let mut kept = Result::<bf16, I, O, R, Chips, Rows<I, O, R>>::new();
    <() as Offset<I, O, R, Chips>>::contract(device, (weight, &()), register, &mut kept);
    kept
}

/// Process even tiles first so each chip receives one 128-row tile.
/// Stage the odd tiles before issuing the exchange to keep their
/// contractions independent of the transfer.
pub(crate) fn project_bands<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Total: AxisName,
    Band: AxisName,
    T,
>(
    device: &mut Device,
    weight: &Weight<I, O, R, Chips>,
    rows: &HbmTensor<bf16, Chips, m![Total, I]>,
    send: impl FnOnce(&mut Device, HbmTensor<bf16, Chips, m![Band, O]>) -> T,
) -> (T, HbmTensor<bf16, Chips, m![Band, O]>) {
    const {
        assert!(Chips::SIZE == 4 && Total::SIZE == 1024 && Band::SIZE == 512);
        assert!(RowBlock::<R>::SIZE == 128 && I::SIZE == 2048 && O::SIZE == 6144);
        assert!(Passes::<I, O, R>::SIZE == 1 && I::SIZE / Chunked::<I, O, R>::SIZE == 8);
    }
    let load = |device: &mut Device, block: usize| {
        paired_load::<I, O, R, Chips, Total>(device, rows, block)
    };
    let fill = |device: &mut Device, input: &PairedInput<I, O, R, Chips>| {
        paired_fill::<I, O, R, Chips>(device, input)
    };
    let project = |device: &mut Device, register: &Register<I, O, R, Chips>| {
        paired_project::<I, O, R, Chips>(device, weight, register)
    };

    let mut output = HbmTensor::<bf16, Chips, m![Band, O]>::new();
    let first = load(device, 0);
    let mut staged = load(device, 2);
    let mut register = fill(device, &first);
    #[unroll]
    for block in 0..2 {
        let ahead = load(device, 4 + block * 2);
        let kept = project(device, &register);
        register = fill(device, &staged);
        staged = ahead;
        <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (block, 0));
    }
    let odd0 = load(device, 1);
    let kept = project(device, &register);
    register = fill(device, &staged);
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (2, 0));
    let odd1 = load(device, 3);
    let kept = project(device, &register);
    register = fill(device, &odd0);
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut output, device, &kept, (3, 0));
    let odd2 = load(device, 5);
    let odd3 = load(device, 7);
    // No activation DMA is needed until all four projections are done.
    let first = send(device, output);
    let projected0 = project(device, &register);
    register = fill(device, &odd1);
    let projected1 = project(device, &register);
    register = fill(device, &odd2);
    let projected2 = project(device, &register);
    register = fill(device, &odd3);
    let projected3 = project(device, &register);
    let mut rest = HbmTensor::<bf16, Chips, m![Band, O]>::new();
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut rest, device, &projected0, (0, 0));
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut rest, device, &projected1, (1, 0));
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut rest, device, &projected2, (2, 0));
    <_ as Sink<bf16, I, O, R, Chips>>::store(&mut rest, device, &projected3, (3, 0));
    (first, rest)
}
