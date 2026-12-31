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

use core::borrow::Borrow;
use core::marker::PhantomData;

use std::marker::ConstParamTy;

use super::kernel::Tiling;
use super::panels::Count;
use super::tiling::RowConfig;
use super::{Linear, linear};
use crate::primitives;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::hardware::ve;
use crate::primitives::order::{Packets, Turned};
use crate::primitives::stage;
use crate::primitives::stage::{StashState, VectorInitTensor};
use crate::primitives::{Contract, Map, Transport, contramap, map};
use crate::tensor::{Parameter, hbm, layout, prelude::*, scalar::Float, view};
pub(crate) use live::Projection;

pub(crate) mod grouped;
mod live;
pub(crate) mod panels;
mod swiglu;

/// Features of one K group.
#[derive(Clone, Debug)]
pub(crate) struct Chunked<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Chunked<I, O, R> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize = I::SIZE / RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts;
}

/// Each slice keeps its output group's outputs over one K group; tile `at` is pass `at`.
impl<I: AxisName, O: AxisName, R: AxisName> Tiling<I, O> for Chunked<I, O, R> {
    type Cluster = Cluster<R>;
    type Slices = Slices<I, O, R>;
    type Rows = m![O % ({ Ns<I, O, R> })];
    type Inputs = m![I % ({ Ks<I, O, R> })];
    type Restorations = m![O % ({ Ns<I, O, R> }) / ({ Ns<I, O, R> })];
    type Restored = m![O % ({ Ns<I, O, R> })];

    fn stage<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![O, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Cluster<R>, Slices<I, O, R>, E> {
        contramap::<DmTensor<D, X, Cluster<R>, Slices<I, O, R>, E>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O, { K }], _>(
                tensor.view(),
                at,
            ),
        )
    }
}

/// A count of outputs, or of weight passes, that the row tile fixes.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub enum SliceDim {
    /// Outputs a slice computes in a pass.
    Slice,
    /// Outputs a pass computes.
    Pass,
    /// Outputs a slice keeps of each row after the reduction.
    Kept,
    /// Weight passes.
    Passes,
}

/// The [`SliceDim`] of the row tile of `I` to `O` over the rows `R`.
#[derive(Clone, Debug)]
pub struct Tiled<I, O, R, const CHOICE: SliceDim>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const CHOICE: SliceDim> AxisName
    for Tiled<I, O, R, CHOICE>
{
    const NAME: Ident = Ident::new("RowTiled");
    const SIZE: usize = {
        let tiling = RowConfig::new(I::SIZE, O::SIZE, R::SIZE);
        match CHOICE {
            SliceDim::Slice => tiling.outputs(R::SIZE),
            SliceDim::Pass => 256 / tiling.parts * tiling.outputs(R::SIZE),
            SliceDim::Kept => tiling.kept,
            SliceDim::Passes => tiling.passes,
        }
    };
}

type SliceOutputs<I, O, R> = Tiled<I, O, R, { SliceDim::Slice }>;
pub(crate) type PassOutputs<I, O, R> = Tiled<I, O, R, { SliceDim::Pass }>;
pub(crate) type KeptOutputs<I, O, R> = Tiled<I, O, R, { SliceDim::Kept }>;
pub(crate) type Passes<I, O, R> = Tiled<I, O, R, { SliceDim::Passes }>;

/// The rows of one block, both clusters'.
#[derive(Clone, Debug)]
pub(crate) struct RowBlock<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for RowBlock<R> {
    const NAME: Ident = Ident::new("RowBlock");
    const SIZE: usize = 2 * RowConfig::half(R::SIZE);
}

type Ks<I, O, R> = Symbol<Chunked<I, O, R>>;
type Ns<I, O, R> = Symbol<SliceOutputs<I, O, R>>;
type Np<I, O, R> = Symbol<PassOutputs<I, O, R>>;
type Nr<I, O, R> = Symbol<KeptOutputs<I, O, R>>;
type B<R> = Symbol<RowBlock<R>>;
/// Rows a cluster holds of a block.
type Hr<R> = m![{ B<R> } / 2];
/// The blocks of the rows, in row order.
type Bs<R> = Symbol<Count<R, RowBlock<R>>>;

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

axes![Parts = 3];

/// Rows a projection reads: row-major, or head-major as heads of `H` features.
pub(crate) trait Load<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// Capacity in rows of the backing storage.
    type Envelope: AxisName;

    /// The order a block's rows are written in: the order they arrive in.
    type Order: M;

    /// Block `block`'s rows into `in_dm`.
    fn stage(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    );
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Load<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![R, I]>
{
    type Envelope = R;
    type Order = Lines<I, O, R>;

    fn stage(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> }, I], _>(
                    view::relabel::<HbmTensorView<_, Chips, Blocked<R, I>>, _>(self.view()),
                    block,
                ),
                in_dm.view_mut(),
            ),
        );
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, H: AxisName> Load<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>
{
    type Envelope = R;
    type Order = Columns<I, O, R, H>;

    fn stage(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![{ Bs<R> }],
                    1,
                    m![ I / ({ Symbol<H> }), { Bs<R> } = 1 # ({ Bs<R> }), { B<R> }, I % ({ Symbol<H> }) ],
                    _,
                >(
                    view::relabel::<
                        HbmTensorView<
                            _,
                            Chips,
                            m![ I / ({ Symbol<H> }), { Bs<R> }, { B<R> }, I % ({ Symbol<H> }) ],
                        >,
                        _,
                    >(self.view()),
                    block,
                ),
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
    fn contract<D: Float, E: M>(
        device: &mut Device,
        pass: (&Weight<I, O, R, Chips>, &Self::Pass),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    );
}

/// The outputs of a stored packet, eight bytes of `D`: sums rounded once to BF16, or as they are.
type Packed<D> = m![{ Symbol<layout::Packet<D>> } / 4];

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

    fn contract<D: Float, E: M>(
        device: &mut Device,
        (weight, ()): (&Weight<I, O, R, Chips>, &()),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        Chunked::<I, O, R>::contract(
            device,
            (weight, register),
            |x| x.reduce_slices::<{ ReduceOp::Sum }, _, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(),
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
            view::tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O], _>(
                self.view(),
                pass,
            ),
        );
        map(
            device,
            Map::<VrfTensor<f32, _, _, _, _>, Packets<Group<I, O, R>, m![O % 8]>>::fours(|x| {
                x.mul(const { 1.0 / RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts as f32 })
            }),
            in_dm.view(),
        )
    }

    fn contract<D: Float, E: M>(
        device: &mut Device,
        (weight, offsets): (&Weight<I, O, R, Chips>, &Offsets<I, O, R, Chips>),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        Chunked::<I, O, R>::contract(
            device,
            (weight, register),
            |x| {
                x.plain()
                    .plus(offsets)
                    .reduce_slices::<{ ReduceOp::Sum }, _, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>()
            },
            kept,
        );
    }
}

/// Rows a projection writes: row-major, or head-major as heads of `H` features.
pub(crate) trait Store<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M> {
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
    Store<D, I, O, R, Chips> for HbmTensor<D, Chips, m![R, O]>
{
    type Envelope = R;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        let blocked =
            view::relabel::<HbmTensorViewMut<_, Chips, Blocked<R, O>>, _>(self.view_mut());
        let tile = view::tile::<
            m![O / ({ Np<I, O, R> })],
            1,
            m![ { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })), O % ({ Np<I, O, R> }) ],
            _,
        >(
            view::tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O], _>(
                blocked, block,
            ),
            pass,
        );
        contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), tile));
    }
}

impl<D, I, O, R, Chips, H> Store<D, I, O, R, Chips>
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
        let blocked = view::relabel::<
            HbmTensorViewMut<
                _,
                Chips,
                m![ O / ({ Np<I, O, R> }), O % ({ Np<I, O, R> }) / ({ Symbol<H> }), { Bs<R> }, { B<R> }, O % ({ Symbol<H> }) ],
            >,
            _,
        >(self.view_mut());
        let tile = view::tile::<
            m![{ Bs<R> }],
            1,
            m![ O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })), O % ({ Np<I, O, R> }) / ({ Symbol<H> }), { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O % ({ Symbol<H> }) ],
            _,
        >(
            view::tile::<
                m![O / ({ Np<I, O, R> })],
                1,
                m![ O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })), O % ({ Np<I, O, R> }) / ({ Symbol<H> }), { Bs<R> }, { B<R> }, O % ({ Symbol<H> }) ],
                _,
            >(blocked, pass),
            block,
        );
        contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), tile));
    }
}

/// Rows in HBM into rows, block by block; the bias joins each sum before its one rounding.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, D: Float> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, I]>,
        &HbmTensor<bf16, Chips, m![O, I]>,
        &HbmTensor<f32, Chips, m![O]>,
        &mut HbmTensor<D, Chips, m![R, O]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, output) = self;
        Projection::<I, O, R, Chips, _, D>::new(weight, bias).whole(device, input, output)
    }
}

/// Rows in HBM into head-major rows, block by block.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, H: AxisName, W, B> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, I]>,
        &W,
        &B,
        &mut HbmTensor<bf16, Chips, m![O / ({ Symbol<H> }), R, O % ({ Symbol<H> })]>,
    )
where
    W: Borrow<HbmTensor<bf16, Chips, m![O, I]>>,
    B: Borrow<HbmTensor<f32, Chips, m![O]>>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, output) = self;
        Projection::<I, O, R, Chips, _, bf16>::new(weight.borrow(), bias.borrow())
            .whole(device, input, output)
    }
}

/// Head-major rows in HBM into rows, block by block.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, H: AxisName> Linear
    for (
        &HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>,
        &HbmTensor<bf16, Chips, m![O, I]>,
        &HbmTensor<f32, Chips, m![O]>,
        &mut HbmTensor<bf16, Chips, m![R, O]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, output) = self;
        Projection::<I, O, R, Chips, _, bf16>::new(weight, bias).whole(device, input, output)
    }
}

/// Rows in HBM into new rows.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, I]>,
        &HbmTensor<bf16, Chips, m![O, I]>,
        &HbmTensor<f32, Chips, m![O]>,
    )
{
    type Output = HbmTensor<bf16, Chips, m![R, O]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output: Self::Output = hbm();
        linear(device, (input, weight, bias, &mut output));
        output
    }
}

/// Head-major rows in HBM into new rows.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, H: AxisName> Linear
    for (
        &HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>,
        &HbmTensor<bf16, Chips, m![O, I]>,
        &HbmTensor<f32, Chips, m![O]>,
    )
{
    type Output = HbmTensor<bf16, Chips, m![R, O]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output: Self::Output = hbm();
        linear(device, (input, weight, bias, &mut output));
        output
    }
}

/// Rows in HBM into new rows by a matrix that names its axes, without a bias.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, T> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, I]>,
        &Parameter<m![O, I], Chips, T>,
        &(),
    )
where
    T: Borrow<HbmTensor<bf16, Chips, m![O, I]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, O]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output: Self::Output = hbm();
        linear(device, (input, weight.tensor(), bias, &mut output));
        output
    }
}

/// Rows in HBM into rows without a bias, block by block.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, W> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, I]>,
        &W,
        &(),
        &mut HbmTensor<bf16, Chips, m![R, O]>,
    )
where
    W: Borrow<HbmTensor<bf16, Chips, m![O, I]>>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, output) = self;
        Projection::<I, O, R, Chips, _, bf16>::new(weight.borrow(), bias)
            .whole(device, input, output)
    }
}

/// Rows in HBM through a `weight` whose output columns are three equal parts, each part of a row
/// into its own output; a pass that computes one part's columns stores them there directly.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, W: AxisName> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, I]>,
        &HbmTensor<bf16, Chips, m![O, I]>,
        &(),
        &mut [HbmTensor<bf16, Chips, m![R, W]>; 3],
    )
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, [first, second, third]) = self;
        let projection = Projection::<I, O, R, Chips, (), bf16>::new(weight, bias);
        const { assert!(O::SIZE == 3 * W::SIZE) };
        if const {
            <Passes<I, O, R> as AxisName>::SIZE == 3
                && <PassOutputs<I, O, R> as AxisName>::SIZE == W::SIZE
        } {
            let part = |device: &mut Device,
                        pass: usize,
                        output: &mut HbmTensor<bf16, Chips, m![R, W]>| {
                projection.pass(
                    device,
                    input,
                    pass,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| {
                        let blocked: HbmTensorViewMut<
                            bf16,
                            Chips,
                            m![{ Bs<R> }, { B<R> }, O % ({ Np<I, O, R> })],
                        > = view::relabel(output.view_mut());
                        let tile = view::tile::<
                            m![{ Bs<R> }],
                            1,
                            m![ { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O % ({ Np<I, O, R> }) ],
                            _,
                        >(blocked, block);
                        contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), tile));
                    },
                );
            };
            part(device, 0, first);
            part(device, 1, second);
            part(device, 2, third);
        } else {
            let mut joint: HbmTensor<bf16, Chips, m![R, O]> = hbm();
            linear(&mut *device, (input, weight, bias, &mut joint));
            let parts = view::relabel::<HbmTensorView<_, Chips, m![R, Parts, W]>, _>(joint.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![Parts], 1, m![R, Parts = 1 # 3, W], _>(parts.clone(), 0),
                    first.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![Parts], 1, m![R, Parts = 1 # 3, W], _>(parts.clone(), 1),
                    second.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![Parts], 1, m![R, Parts = 1 # 3, W], _>(parts.clone(), 2),
                    third.view_mut(),
                ),
            );
        }
    }
}

impl<I: AxisName, O: AxisName, R: AxisName> Chunked<I, O, R> {
    /// A pass's weight against one block's register into `kept`: every output of each slice for the
    /// cluster's rows, eight outputs by four features a packet, the K groups met as `f` says.
    #[inline(always)]
    fn contract<
        Chips: M,
        D: Float,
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
            VectorInitTensor<
                'l,
                { Tu::Main },
                f32,
                Chips,
                Cluster<R>,
                Slices<I, O, R>,
                Folded<I, O, R>,
                m![{ B<R> } % 8],
            >,
        ) -> ve::Eight<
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
            stage::Standalone,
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
                        Turned<
                            m![O % ({ Nr<I, O, R> }) / ({ Packed<D> }), { B<R> } % 8],
                            m![O % ({ Packed<D> })],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, f),
            (weight.view(), register, kept.view_mut()),
        );
    }
}
