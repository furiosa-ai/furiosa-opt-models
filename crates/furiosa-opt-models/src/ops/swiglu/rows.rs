//! SwiGLU of gate/up rows held in HBM, a tile of rows at a time.
//!
//! - A tile puts half of its rows on each cluster, and a row on the slices that leaves it, each
//!   slice one contiguous part of the row's features.
//! - Every row, and a prefix of row blocks, go in tiles of 256 rows (128 for a 128-row envelope):
//!   a row is a slice pair, so every transfer moves kilobyte runs.
//! - Live rows go in bands of 64 rows, the rows a projection writes at a time: a row is on eight
//!   slices, and only the bands that hold live rows move.
//! - The gate's SiLU rounds to BF16 before it multiplies the up half, as for rows on chip.
//! - The next tile arrives while the current one computes, and a tile's product is stored while the
//!   next tile computes.

use crate::ops::linear::GroupedOut;
use crate::ops::linear::rows::{
    Bs, BurstDm, Chunked, Half, KChunk, KeptDm, KeptOutputs, PassOutputs, Passes, Quantized,
    QuantizedRows, RowBlock, RowBlocks, RowDm, SliceOutputs, Slices as LinearSlices,
    grouped::{
        C0InDm, C0KeptDm, C0RowGroupsPad, C0Rows, DpCluster, DpPad8, PairedKeptDm, PeOutGroups,
        PeOutGroupsPad, PeOutputs, SmallDpKept,
    },
};
use crate::specialize::contraction::BAND;
use crate::tensor::scalar::Value;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{GateUp, Term};
use crate::ops::vector::Silu as _;
use crate::ops::vector::Zip;
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, Live, Small};
use crate::tensor::parallel::Chip;
use crate::{Op, ops::pointwise::SwiGlu};

/// The slices a row's features spread over: the slices of a cluster over its half of the rows.
impl<R: AxisName, U: AxisName> GateTile<R, U> {
    const PARTS: usize = 256 / (Self::SIZE / 2);

    const fn parts(features: usize) -> usize {
        assert!(features > 0 && features.is_multiple_of(64));
        let unit = if features.is_multiple_of(128) {
            128
        } else {
            64
        };
        let chunks = features / unit;
        let mut parts = Self::PARTS;
        while parts > 1 && !chunks.is_multiple_of(parts) {
            parts /= 2;
        }
        parts
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GateParts<R, U>(PhantomData<(R, U)>);

impl<R: AxisName, U: AxisName> AxisName for GateParts<R, U> {
    const NAME: Ident = Ident::new("GateParts");
    const SIZE: usize = GateTile::<R, U>::PARTS;
}

/// The rows of one tile, both clusters': the rows of `U`.
#[derive(Clone, Debug)]
pub(crate) struct GateTile<R, U>(PhantomData<(R, U)>);

impl<R: AxisName, U: AxisName> AxisName for GateTile<R, U> {
    const NAME: Ident = Ident::new("GateTile");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(U::SIZE), "rows come in whole tiles");
        U::SIZE
    };
}

/// The tiles of the rows, in row order.
#[derive(Clone, Debug)]
pub(crate) struct GateTiles<R, U>(PhantomData<(R, U)>);

impl<R: AxisName, U: AxisName> AxisName for GateTiles<R, U> {
    const NAME: Ident = Ident::new("GateTiles");
    const SIZE: usize = R::SIZE / GateTile::<R, U>::SIZE;
}

/// Rows a cluster holds of a tile.
#[derive(Clone, Debug)]
pub(crate) struct GateHalf<R, U>(PhantomData<(R, U)>);

impl<R: AxisName, U: AxisName> AxisName for GateHalf<R, U> {
    const NAME: Ident = Ident::new("GateHalf");
    const SIZE: usize = GateTile::<R, U>::SIZE / 2;
}

/// Features of a row one slice holds.
#[derive(Clone, Debug)]
pub(crate) struct GatePart<I, R, U>(PhantomData<(I, R, U)>);

impl<I: AxisName, R: AxisName, U: AxisName> AxisName for GatePart<I, R, U> {
    const NAME: Ident = Ident::new("GatePart");
    const SIZE: usize = I::SIZE / GateTile::<R, U>::parts(I::SIZE);
}

type T<R, U> = Symbol<GateTile<R, U>>;
type Ts<R, U> = Symbol<GateTiles<R, U>>;
type H<R, U> = Symbol<GateHalf<R, U>>;
type P<R, U> = Symbol<GateParts<R, U>>;
type F<I, R, U> = Symbol<GatePart<I, R, U>>;

type Cluster<R, U> = m![{ T<R, U> } / ({ H<R, U> })];
type Slices<I, R, U> = m![{ T<R, U> } % ({ H<R, U> }), I / ({ F<I, R, U> }) # ({ P<R, U> })];
/// One part of one row's features.
type Part<I, R, U, Chips = Chip> =
    DmTensor<bf16, Chips, Cluster<R, U>, Slices<I, R, U>, m![I % ({ F<I, R, U> })]>;

/// Packed gate/up rows as their tiles.
type Tiled<'a, I, R, U, Chips> =
    HbmTensorView<'a, bf16, Chips, m![{ Ts<R, U> }, { T<R, U> }, Term, I]>;

#[derive(Clone, Debug)]
pub(crate) struct SmallDpStep<In, I>(PhantomData<(In, I)>);

impl<In: AxisName, I: AxisName> AxisName for SmallDpStep<In, I> {
    const NAME: Ident = Ident::new("SmallDpStep");
    const SIZE: usize =
        2 * PassOutputs::<In, GateUp<I>, crate::tensor::form::grouped::DefaultTile>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct SmallDpNp<In, I>(PhantomData<(In, I)>);

impl<In: AxisName, I: AxisName> AxisName for SmallDpNp<In, I> {
    const NAME: Ident = Ident::new("SmallDpNp");
    const SIZE: usize =
        PassOutputs::<In, GateUp<I>, crate::tensor::form::grouped::DefaultTile>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct SmallDpNs<In, I>(PhantomData<(In, I)>);

impl<In: AxisName, I: AxisName> AxisName for SmallDpNs<In, I> {
    const NAME: Ident = Ident::new("SmallDpNs");
    const SIZE: usize =
        SliceOutputs::<In, GateUp<I>, crate::tensor::form::grouped::DefaultTile>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct SmallDpNr<In, I>(PhantomData<(In, I)>);

impl<In: AxisName, I: AxisName> AxisName for SmallDpNr<In, I> {
    const NAME: Ident = Ident::new("SmallDpNr");
    const SIZE: usize =
        KeptOutputs::<In, GateUp<I>, crate::tensor::form::grouped::DefaultTile>::SIZE;
}

pub(crate) type SmallSwiGluTensor<In, I, Chips> = DmTensor<
    bf16,
    Chips,
    m![I % ({ Symbol<SmallDpStep<In, I>> }) / ({ Symbol<SmallDpNp<In, I>> })],
    m![
        I % ({ Symbol<SmallDpNp<In, I>> }) / ({ Symbol<SmallDpNs<In, I>> }),
        I % ({ Symbol<SmallDpNs<In, I>> }) / ({ Symbol<SmallDpNr<In, I>> }),
        DpPad8 / 8 # 16
    ],
    m![I / ({ Symbol<SmallDpStep<In, I>> }), DpPad8 % 8, I % ({ Symbol<SmallDpNr<In, I>> })],
>;

pub struct SmallSwiGluDm<In: AxisName, I: AxisName, P: AxisName, Chips: M>(
    pub(crate) SmallSwiGluTensor<In, I, Chips>,
    pub(crate) PhantomData<P>,
);

impl<In: AxisName, I: AxisName, P: AxisName, Chips: M> SmallSwiGluDm<In, I, P, Chips> {
    pub(crate) fn copy_to_dp_in_dm<O: AxisName>(
        &self,
        device: &mut Device,
        dst: &mut crate::ops::linear::rows::grouped::SmallDpInDm<I, O, P, Chips>,
    ) {
        // SAFETY: `DpPad8 # DpPad<I, O, P>` fills the live 8-row prefix; trailing padded rows are unused.
        let dst_live = unsafe {
            dst.view_mut().reshape::<
                Chips,
                DpCluster,
                LinearSlices<I, O, crate::tensor::form::grouped::DefaultTile>,
                m![
                    DpPad8 # ({ Symbol<crate::ops::linear::rows::grouped::DpPad<I, O, P>> }),
                    I % ({ Symbol<Chunked<I, O, crate::tensor::form::grouped::DefaultTile>> })
                ],
            >()
        };
        self.0.view().to_dm_view(&mut device.tdma, dst_live);
    }
}

impl<'x, In: AxisName, I: AxisName, P: AxisName, Chips: M>
    Op<&'x SmallDpKept<In, GateUp<I>, P, Chips>> for SwiGlu
{
    type Output = SmallSwiGluDm<In, I, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x SmallDpKept<In, GateUp<I>, P, Chips>,
    ) -> Self::Output {
        type Dt = crate::tensor::form::grouped::DefaultTile;
        type Step<In, I> = Symbol<SmallDpStep<In, I>>;
        type Np<In, I> = Symbol<SmallDpNp<In, I>>;
        type Ns<In, I> = Symbol<SmallDpNs<In, I>>;
        type Nr<In, I> = Symbol<SmallDpNr<In, I>>;
        type Fg<In, I> = Symbol<GateFetch<In, I, Dt>>;
        type Mc<In, I> = Symbol<GateMulChunk<In, I, Dt>>;
        const {
            assert!(P::SIZE == 8);
            assert!(Passes::<In, GateUp<I>, Dt>::SIZE >= 4);
            assert!(Passes::<In, GateUp<I>, Dt>::SIZE.is_multiple_of(4));
            assert!(I::SIZE.is_multiple_of(SmallDpStep::<In, I>::SIZE));
        }
        // SAFETY: `HalfPasses = 2 * (I / (2 * Np))` splits `GateUp<I>` into `[Term, I / Step]` on matching clusters/slices.
        let paired = unsafe {
            input
                .0
                .view()
                .reshape::<Chips, m![I % ({ Step<In, I> }) / ({ Np<In, I> })], m![
                    I % ({ Np<In, I> }) / ({ Ns<In, I> }),
                    I % ({ Ns<In, I> }) / ({ Nr<In, I> }),
                    DpPad8 / 8 # 16
                ], m![Term, I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> })]>(
                )
        };
        let gate = paired.tile::<m![Term], 1, m![
            Term = 1 # 2,
            I / ({ Step<In, I> }),
            DpPad8 % 8,
            I % ({ Nr<In, I> })
        ]>(0);
        let up = paired.tile::<m![Term], 1, m![
            Term = 1 # 2,
            I / ({ Step<In, I> }),
            DpPad8 % 8,
            I % ({ Nr<In, I> })
        ]>(1);
        let mut up_buf: SmallSwiGluTensor<In, I, Chips> = DmTensor::new();
        up.to_dm_view(&mut device.tdma, up_buf.view_mut());
        let activated: SmallSwiGluTensor<In, I, Chips> = device
            .main
            .begin(gate)
            .fetch::<m![I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> }) / ({ Fg<In, I> })], m![I % ({ Fg<In, I> })]>()
            .fetch_cast::<f32>()
            .collect::<m![I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> }) / 4],
                m![I % 4],
            >()
            .vector_silu()
            .vector_widen_concat::<
                m![I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> }) / 8],
                m![I % 8],
            >()
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        let prod: SmallSwiGluTensor<In, I, Chips> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
            .fetch::<
                m![
                    I / ({ Step<In, I> }),
                    DpPad8 % 8,
                    I % ({ Nr<In, I> }) / ({ Mc<In, I> }),
                    Term,
                    I % ({ Mc<In, I> }) / 8
                ],
                m![I % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![
                    I / ({ Step<In, I> }),
                    DpPad8 % 8,
                    I % ({ Nr<In, I> }) / ({ Mc<In, I> }),
                    Term,
                    I % ({ Mc<In, I> }) / 8
                ],
                m![I % 8],
            >()
            .vector_init()
            .vector_zip::<
                Term,
                m![I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> }) / 8],
                m![I / ({ Step<In, I> }), DpPad8 % 8, I % ({ Nr<In, I> }) / 4],
                m![I % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        SmallSwiGluDm(prod, PhantomData)
    }
}

impl<'x, I: AxisName, R: AxisName, Chips: M>
    Op<&'x Small<HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>>> for SwiGlu
{
    type Output = Small<HbmTensor<bf16, Chips, m![R, I]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>>,
    ) -> Self::Output {
        #[derive(Clone, Debug)]
        struct SmallBurstPart<I, R>(PhantomData<(I, R)>);
        impl<I: AxisName, R: AxisName> AxisName for SmallBurstPart<I, R> {
            const NAME: Ident = Ident::new("SmallBurstPart");
            const SIZE: usize = {
                let max_parts = GateTile::<R, R>::PARTS;
                let chunks = if I::SIZE.is_multiple_of(128) {
                    I::SIZE / 128
                } else {
                    I::SIZE / 64
                };
                let mut parts = max_parts;
                while parts > 1 && !chunks.is_multiple_of(parts) {
                    parts /= 2;
                }
                I::SIZE / parts
            };
        }
        type Sf<I, R> = Symbol<SmallBurstPart<I, R>>;
        type SmallSlices<I, R> =
            m![{ T<R, R> } % ({ H<R, R> }), I / ({ Sf<I, R> }) # ({ P<R, R> })];
        type SmallPart<I, R, Chips> =
            DmTensor<bf16, Chips, Cluster<R, R>, SmallSlices<I, R>, m![I % ({ Sf<I, R> })]>;

        let rows = tiled::<I, R, R, Chips>(&input.0);
        let tile = rows
            .tile::<m![{ Ts<R, R> }], 1, m![{ Ts<R, R> } = 1 # ({ Ts<R, R> }), { T<R, R> }, Term, I]>(
                0,
            );
        let (mut gate, mut up): (SmallPart<I, R, Chips>, SmallPart<I, R, Chips>) =
            (DmTensor::new(), DmTensor::new());
        tile.tile::<m![Term], 1, m![{ Ts<R, R> } = 1 # ({ Ts<R, R> }), { T<R, R> }, Term = 1 # 2, I]>(
            0,
        )
        .to_dm_view(&mut device.tdma, gate.view_mut());
        tile.tile::<m![Term], 1, m![{ Ts<R, R> } = 1 # ({ Ts<R, R> }), { T<R, R> }, Term = 1 # 2, I]>(
            1,
        )
        .to_dm_view(&mut device.tdma, up.view_mut());
        let activated: SmallPart<I, R, Chips> = device
            .main
            .begin(gate.view())
            .fetch::<m![I % ({ Sf<I, R> }) / 8], m![I % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![I % ({ Sf<I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![I % ({ Sf<I, R> }) / 8, I % 8 / 4], m![I % 4]>()
            .vector_silu()
            .vector_widen_concat::<m![I % ({ Sf<I, R> }) / 8], m![I % 8]>()
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        let mut kept: SmallPart<I, R, Chips> = DmTensor::new();
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up.view())
            .fetch::<m![I % ({ Sf<I, R> }) / 64, Term, I % 64 / 8], m![I % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![I % ({ Sf<I, R> }) / 64, Term, I % 64 / 8], m![I % 8]>()
            .vector_init()
            .vector_zip::<
                Term,
                m![I % ({ Sf<I, R> }) / 64, I % 64 / 8],
                m![I % ({ Sf<I, R> }) / 64, I % 64 / 4],
                m![I % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit_view(kept.view_mut());
        let mut output: HbmTensor<bf16, Chips, m![R, I]> = HbmTensor::new();
        let dst = unsafe {
            output
                .view_mut()
                .reshape::<Chips, m![{ Ts<R, R> }, { T<R, R> }, I]>()
        };
        kept.view().to_hbm_view(
            &mut device.tdma,
            dst.tile::<m![{ Ts<R, R> }], 1, m![{ Ts<R, R> } = 1 #{!} ({ Ts<R, R> }), { T<R, R> }, I]>(
                0,
            ),
        );
        Small(output)
    }
}

#[derive(Default, DeviceSend)]
pub struct SmallSwiGlu;

impl<'x, I: AxisName, R: AxisName, Chips: M>
    Op<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>> for SmallSwiGlu
{
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
    ) -> Self::Output {
        let mut output: HbmTensor<bf16, Chips, m![R, I]> = HbmTensor::new();
        let rows = tiled::<I, R, R, Chips>(input);
        let (mut gate, mut up): (Part<I, R, R, Chips>, Part<I, R, R, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let mut kept: Part<I, R, R, Chips> = DmTensor::new();
        load(device, &rows, 0, (&mut gate, &mut up));
        multiply(device, (&gate, &up), &mut kept);
        store(device, &kept, &mut output, 0);
        output
    }
}

impl<
    'x,
    I: AxisName,
    R: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Time: AxisName,
    Chips: M + 'static,
    D: crate::ops::attention::full::paged::Records,
>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &crate::ops::attention::full::paged::Items<KvHeads, G, Head, Waves, Chips, Time, D>,
    )> for SmallSwiGlu
{
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, items): (
            &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
            &crate::ops::attention::full::paged::Items<KvHeads, G, Head, Waves, Chips, Time, D>,
        ),
    ) -> Self::Output {
        type Eight = crate::tensor::axis::Eight;
        let live = items.rows().extent::<m![R]>();
        if const { R::SIZE > 8 && R::SIZE.is_multiple_of(8) } && live <= 8 {
            let src_pad: HbmTensor<bf16, Chips, m![Eight # R, { Symbol<GateUp<I>> }]> =
                unsafe { input.view().alias() };
            let slice: HbmTensor<bf16, Chips, m![Eight, { Symbol<GateUp<I>> }]> =
                unsafe { src_pad.view().alias() };
            let sub = self.forward(device, &slice);
            let mut out: HbmTensor<bf16, Chips, m![R, I]> = HbmTensor::new();
            let dst = unsafe { out.view_mut().reshape::<Chips, m![Eight #{!} R, I]>() };
            sub.view().to_hbm_view(&mut device.tdma, dst);
            out
        } else {
            self.forward(device, input)
        }
    }
}
/// `bf16(bf16(silu(gate)) * up)` of every row of `input` into `output`.
impl<'x, 'y, I: AxisName, R: AxisName, Chips: M>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &'y mut HbmTensor<bf16, Chips, m![R, I]>,
    )> for SwiGlu
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
            &'y mut HbmTensor<bf16, Chips, m![R, I]>,
        ),
    ) {
        if const { R::SIZE < 128 } {
            let rows = tiled::<I, R, R, Chips>(input);
            let (mut gate, mut up): (Part<I, R, R, Chips>, Part<I, R, R, Chips>) =
                (DmTensor::new(), DmTensor::new());
            let mut kept: Part<I, R, R, Chips> = DmTensor::new();
            load(device, &rows, 0, (&mut gate, &mut up));
            multiply(device, (&gate, &up), &mut kept);
            store(device, &kept, output, 0);
            return;
        }
        let tiles = <Ts<R, RowBlock<R>> as M>::SIZE;
        let rows = tiled::<I, R, RowBlock<R>, Chips>(input);
        // Gate and up halves of the two tiles in flight.
        let (mut gate, mut up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut next_gate, mut next_up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let mut kept: Part<I, R, RowBlock<R>, Chips> = DmTensor::new();
        let mut held: Part<I, R, RowBlock<R>, Chips> = DmTensor::new();
        load(device, &rows, 0, (&mut gate, &mut up));
        if const { <Ts<R, RowBlock<R>> as M>::SIZE > 1 } {
            load(device, &rows, 1, (&mut next_gate, &mut next_up));
        }
        if const { <Ts<R, RowBlock<R>> as M>::SIZE == 2 } {
            multiply(device, (&gate, &up), &mut kept);
            store(device, &kept, output, 0);
            multiply(device, (&next_gate, &next_up), &mut held);
            store(device, &held, output, 1);
            return;
        }
        // Tile t computes while tile t + 1 is written and tile t - 1 is stored.
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            multiply(device, (&gate, &up), &mut kept);
            load(device, &rows, (at + 2).min(tiles - 1), (&mut gate, &mut up));
            store(device, &kept, output, at);
            multiply(device, (&next_gate, &next_up), &mut held);
            load(
                device,
                &rows,
                (at + 3).min(tiles - 1),
                (&mut next_gate, &mut next_up),
            );
            store(device, &held, output, at + 1);
        }
        if const { <Ts<R, RowBlock<R>> as M>::SIZE % 2 == 1 } {
            multiply(device, (&gate, &up), &mut kept);
            store(device, &kept, output, tiles - 1);
        }
    }
}

/// `bf16(bf16(silu(gate)) * up)` of the tiles of `input` that hold the live rows `live`, into the
/// same tiles of `output`; the later tiles are left as they were.
impl<'x, 'y, I: AxisName, R: AxisName, Chips: M, Capacity: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &'y mut HbmTensor<bf16, Chips, m![R, I]>,
        Live<(), Capacity>,
    )> for SwiGlu
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output, live): (
            &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
            &'y mut HbmTensor<bf16, Chips, m![R, I]>,
            Live<(), Capacity>,
        ),
    ) {
        const {
            assert!(
                R::SIZE.is_multiple_of(2 * BAND),
                "rows come in pairs of bands"
            );
        }
        let tiles = live.rows().div_ceil(<T<R, Rows<BAND>> as M>::SIZE);
        let rows = tiled::<I, R, Rows<BAND>, Chips>(input);
        let (mut gate, mut up): (Part<I, R, Rows<BAND>, Chips>, Part<I, R, Rows<BAND>, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let mut kept: Part<I, R, Rows<BAND>, Chips> = DmTensor::new();
        // Tile t computes while tile t + 1 is written.
        load(device, &rows, 0, (&mut gate, &mut up));
        for at in 0..tiles {
            multiply(device, (&gate, &up), &mut kept);
            load(device, &rows, (at + 1).min(tiles - 1), (&mut gate, &mut up));
            store(device, &kept, output, at);
        }
    }
}

/// `bf16(bf16(silu(gate)) * up)` over a checked 256-row-block prefix. The allocation's
/// tile geometry stays fixed, and the destination outside the returned interval is untouched.
impl<'x, 'r, 'y, I: AxisName, R: AxisName, B: AxisName, Chips: M>
    Op<(
        &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
        &'y mut HbmTensor<bf16, Chips, m![R, I]>,
    )> for SwiGlu
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
            &'y mut HbmTensor<bf16, Chips, m![R, I]>,
        ),
    ) -> Self::Output {
        const {
            assert!(B::SIZE == 256, "HBM SwiGLU prefixes use 256-row blocks");
            assert!(GateTile::<R, RowBlock<R>>::SIZE == B::SIZE);
        }
        let tiles = input.blocks();
        if tiles == 0 {
            return input.interval();
        }
        // SAFETY: the allocation is gate features then up features in each row; the typed
        // prefix contains whole tiles inside this unchanged allocation mapping.
        let rows = unsafe {
            input
                .value()
                .view()
                .reshape::<Chips, m![{ Ts<R, RowBlock<R>> }, { T<R, RowBlock<R>> }, Term, I]>()
        };
        let (mut gate, mut up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut next_gate, mut next_up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let mut kept: Part<I, R, RowBlock<R>, Chips> = DmTensor::new();
        let mut held: Part<I, R, RowBlock<R>, Chips> = DmTensor::new();
        load::<I, R, RowBlock<R>, Chips>(device, &rows, 0, (&mut gate, &mut up));
        if tiles > 1 {
            load::<I, R, RowBlock<R>, Chips>(device, &rows, 1, (&mut next_gate, &mut next_up));
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            multiply::<I, R, RowBlock<R>, Chips>(device, (&gate, &up), &mut kept);
            if at + 2 < tiles {
                load::<I, R, RowBlock<R>, Chips>(device, &rows, at + 2, (&mut gate, &mut up));
            }
            store::<I, R, RowBlock<R>, Chips>(device, &kept, output, at);
            multiply::<I, R, RowBlock<R>, Chips>(device, (&next_gate, &next_up), &mut held);
            if at + 3 < tiles {
                load::<I, R, RowBlock<R>, Chips>(
                    device,
                    &rows,
                    at + 3,
                    (&mut next_gate, &mut next_up),
                );
            }
            store::<I, R, RowBlock<R>, Chips>(device, &held, output, at + 1);
        }
        if tiles % 2 == 1 {
            multiply::<I, R, RowBlock<R>, Chips>(device, (&gate, &up), &mut kept);
            store::<I, R, RowBlock<R>, Chips>(device, &kept, output, tiles - 1);
        }
        input.interval()
    }
}

/// The owned result carries only the work initialized by the checked prefix.
impl<'x, 'r, I: AxisName, R: AxisName, B: AxisName, Chips: M>
    Op<&'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>> for SwiGlu
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, I]>, R>;
    fn forward(
        &self,
        device: &mut Device,
        input: &'r BlockPrefix<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        Op::forward(self, device, (input, &mut output)).with(output)
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, Chips: M>
    Op<&'x KeptDm<bf16, In, GateUp<I>, R, Chips>> for SwiGlu
{
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x KeptDm<bf16, In, GateUp<I>, R, Chips>,
    ) -> Self::Output {
        if const {
            R::SIZE == RowBlock::<R>::SIZE
                && Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2)
                && I::SIZE.is_multiple_of(PassOutputs::<In, GateUp<I>, R>::SIZE)
        } {
            type B<R> = Symbol<RowBlock<R>>;
            let product = kept_product(device, input);
            let mut staged: BurstDm<bf16, R, I, I, Chips> = DmTensor::new();
            product
                .view()
                .to_dm_view(&mut device.tdma, staged.view_mut());
            let mut output = HbmTensor::new();
            // SAFETY: `R == RowBlock<R>` for a single row block; axis rename preserves every cell.
            let out_b = unsafe { output.view_mut().reshape::<Chips, m![{ B<R> }, I]>() };
            staged.view().to_hbm_view(&mut device.tdma, out_b);
            output
        } else if const {
            R::SIZE == RowBlock::<R>::SIZE
                && Passes::<In, GateUp<I>, R>::SIZE == 1
                && PassOutputs::<In, GateUp<I>, R>::SIZE == 2 * I::SIZE
                && I::SIZE.is_multiple_of(SliceOutputs::<In, GateUp<I>, R>::SIZE)
        } {
            type B<R> = Symbol<RowBlock<R>>;
            type Hr<R> = Symbol<Half<R>>;
            type Spt<In, I, R> = Symbol<SinglePassTerm<In, I, R>>;
            type Spk<In, I, R> = Symbol<SinglePassKept<In, I, R>>;
            let product = single_pass_product(device, input);
            // SAFETY: single-pass `HalfDm` (`SwiGluSinglePassHalf`, `GateUp`) aligns with `I` slices.
            let product_i: DmTensorView<
                '_,
                bf16,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                m![
                    { Spt<In, I, R> } = 1 # ({ Spt<In, I, R> }),
                    I / ({ Spk<In, I, R> }),
                    { B<R> } % ({ Hr<R> }) / 8
                ],
                m![{ B<R> } % 8, I % ({ Spk<In, I, R> })],
            > = unsafe {
                product
                    .view()
                    .tile::<m![{ Symbol<RowBlocks<R>> }], 1, m![
                        { Symbol<RowBlocks<R>> } = 1 # ({ Symbol<RowBlocks<R>> }),
                        { Symbol<Passes<In, GateUp<I>, R>> },
                        { B<R> } % 8,
                        { Symbol<GateUp<I>> } % ({ Symbol<KeptOutputs<In, GateUp<I>, R>> })
                    ]>(0)
                    .reshape()
            };
            let mut staged: BurstDm<bf16, R, I, I, Chips> = DmTensor::new();
            product_i.to_dm_view(&mut device.tdma, staged.view_mut());
            let mut output = HbmTensor::new();
            // SAFETY: `R == RowBlock<R>` for a single row block; axis rename preserves every cell.
            let out_b = unsafe { output.view_mut().reshape::<Chips, m![{ B<R> }, I]>() };
            staged.view().to_hbm_view(&mut device.tdma, out_b);
            output
        } else {
            let mut hbm: HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]> = HbmTensor::new();
            // SAFETY: `RowBlocks<R> * RowBlock<R> == R`; axis split preserves every cell.
            let hbm_b = unsafe {
                hbm.view_mut().reshape::<
                    Chips,
                    m![{ Symbol<RowBlocks<R>> }, { Symbol<RowBlock<R>> }, { Symbol<GateUp<I>> }],
                >()
            };
            input.view().to_hbm_view(&mut device.tdma, hbm_b);
            crate::Module::forward(self, device, (), &mut (), &hbm)
        }
    }
}

impl<'x, I: AxisName, R: AxisName, Chips: M> Op<&'x RowDm<bf16, R, GateUp<I>, Chips>> for SwiGlu {
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x RowDm<bf16, R, GateUp<I>, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                R::SIZE == RowBlock::<R>::SIZE,
                "DM SwiGLU operates on one row block"
            );
            assert!(
                GateTile::<R, RowBlock<R>>::parts(I::SIZE) == 2,
                "DM SwiGLU requires two feature halves per row"
            );
        }
        // SAFETY: `GateUp<I>` holds `Term = 2` halves of `I` features across identical cluster/row slices.
        let paired = unsafe {
            input.view().reshape::<
                Chips,
                Cluster<R, RowBlock<R>>,
                m![{ T<R, RowBlock<R>> } % ({ H<R, RowBlock<R>> }), Term],
                m![I],
            >()
        };
        let (mut gate, mut up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        paired
            .slice_tile::<m![Term], 1, m![
                { T<R, RowBlock<R>> } % ({ H<R, RowBlock<R>> }),
                Term = 1 # 2
            ]>(0)
            .to_dm_view(&mut device.tdma, gate.view_mut());
        paired
            .slice_tile::<m![Term], 1, m![
                { T<R, RowBlock<R>> } % ({ H<R, RowBlock<R>> }),
                Term = 1 # 2
            ]>(1)
            .to_dm_view(&mut device.tdma, up.view_mut());
        let mut product: Part<I, R, RowBlock<R>, Chips> = DmTensor::new();
        multiply::<I, R, RowBlock<R>, Chips>(device, (&gate, &up), &mut product);
        let mut output = HbmTensor::new();
        store::<I, R, RowBlock<R>, Chips>(device, &product, &mut output, 0);
        output
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, Chips: M>
    Op<&'x KeptDm<bf16, In, GateUp<I>, R, Chips>> for GroupedOut<SwiGlu>
{
    type Output = HbmTensor<
        bf16,
        Chips,
        m![
            I / ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }),
            R,
            I % ({ Symbol<SliceOutputs<In, GateUp<I>, R>> })
        ],
    >;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x KeptDm<bf16, In, GateUp<I>, R, Chips>,
    ) -> Self::Output {
        type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
        type B<R> = Symbol<RowBlock<R>>;
        type Hr<R> = Symbol<Half<R>>;

        assert!(
            R::SIZE == RowBlock::<R>::SIZE,
            "DM SwiGLU operates on one row block"
        );
        const {
            assert!(
                Passes::<In, GateUp<I>, R>::SIZE == 1
                    && PassOutputs::<In, GateUp<I>, R>::SIZE == 2 * I::SIZE,
                "single-pass GateUp covers full 2*I width"
            );
            assert!(
                I::SIZE.is_multiple_of(SliceOutputs::<In, GateUp<I>, R>::SIZE),
                "slice outputs must divide intermediate width"
            );
        }

        let product = single_pass_product(device, input);
        type Spt<In, I, R> = Symbol<SinglePassTerm<In, I, R>>;
        type Spk<In, I, R> = Symbol<SinglePassKept<In, I, R>>;
        // SAFETY: single-pass `HalfDm` (`SwiGluSinglePassHalf`, `GateUp`) aligns with `I` slices.
        let product_i: DmTensorView<
            '_,
            bf16,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            m![
                { Spt<In, I, R> } = 1 # ({ Spt<In, I, R> }),
                I / ({ Spk<In, I, R> }),
                { B<R> } % ({ Hr<R> }) / 8
            ],
            m![{ B<R> } % 8, I % ({ Spk<In, I, R> })],
        > = unsafe {
            product
                .view()
                .tile::<m![{ Symbol<RowBlocks<R>> }], 1, m![
                    { Symbol<RowBlocks<R>> } = 1 # ({ Symbol<RowBlocks<R>> }),
                    { Symbol<Passes<In, GateUp<I>, R>> },
                    { B<R> } % 8,
                    { Symbol<GateUp<I>> } % ({ Symbol<KeptOutputs<In, GateUp<I>, R>> })
                ]>(0)
                .reshape()
        };
        #[derive(Clone, Debug)]
        struct RowGroupPad<In, I, R>(PhantomData<(In, I, R)>);

        impl<In: AxisName, I: AxisName, R: AxisName> AxisName for RowGroupPad<In, I, R> {
            const NAME: Ident = Ident::new("RowGroupPad");
            const SIZE: usize = 256 / (I::SIZE / SliceOutputs::<In, GateUp<I>, R>::SIZE);
        }

        let mut staged: DmTensor<
            bf16,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            m![
                I / ({ Ns<In, I, R> }),
                { B<R> } % ({ Hr<R> }) / 8 # ({ Symbol<RowGroupPad<In, I, R>> })
            ],
            m![{ B<R> } % 8, I % ({ Ns<In, I, R> })],
        > = DmTensor::new();
        product_i.to_dm_view(&mut device.tdma, staged.view_mut());
        let mut output: Self::Output = HbmTensor::new();
        // SAFETY: single block `R == B<R>`; axis rename preserves every cell.
        let dst = unsafe {
            output
                .view_mut()
                .reshape::<Chips, m![I / ({ Ns<In, I, R> }), { B<R> }, I % ({ Ns<In, I, R> })]>()
        };
        staged.view().to_hbm_view(&mut device.tdma, dst);
        output
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>
    Op<&'x C0KeptDm<In, GateUp<I>, R, Chips, C0>> for SwiGlu
{
    type Output = HbmTensor<
        bf16,
        Chips,
        m![
            I / ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }),
            R,
            I % ({ Symbol<SliceOutputs<In, GateUp<I>, R>> })
        ],
    >;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x C0KeptDm<In, GateUp<I>, R, Chips, C0>,
    ) -> Self::Output {
        type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
        type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
        type Peo<In, I, R> = Symbol<PeOutputs<In, GateUp<I>, R>>;
        type Pgp<In, I, R> = Symbol<PeOutGroupsPad<In, GateUp<I>, R>>;
        type Rpad<R> = Symbol<C0RowGroupsPad<R>>;
        type HalfSlice<In, I, R, const C0: usize> = m![
            I / ({ Peo<In, I, R> }),
            I % ({ Peo<In, I, R> }) / ({ Ns<In, I, R> }) # ({ Pgp<In, I, R> }),
            I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
            { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> })
        ];
        type HalfDm<In, I, R, Chips, const C0: usize> = DmTensor<
            bf16,
            Chips,
            m![Term = 1 # 2],
            HalfSlice<In, I, R, C0>,
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> })],
        >;

        const {
            assert!(
                Passes::<In, GateUp<I>, R>::SIZE == 1
                    && PassOutputs::<In, GateUp<I>, R>::SIZE == 2 * I::SIZE,
                "single-pass GateUp covers full 2*I width"
            );
            assert!(
                I::SIZE.is_multiple_of(SliceOutputs::<In, GateUp<I>, R>::SIZE),
                "slice outputs must divide intermediate width"
            );
        }

        // SAFETY: 2-cluster output-sharded `GateUp<I>` places Gate on Cluster 0 and Up on Cluster 1.
        let paired = unsafe {
            input.view().reshape::<
                Chips,
                m![Term],
                HalfSlice<In, I, R, C0>,
                m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> })],
            >()
        };
        let gate = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(0);
        let up = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(1);
        let mut up_buf: HalfDm<In, I, R, Chips, C0> = DmTensor::new();
        up.to_dm_view(&mut device.tdma, up_buf.view_mut());
        let activated: HalfDm<In, I, R, Chips, C0> = device
            .main
            .begin(gate)
            .fetch::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >()
            .vector_silu()
            .vector_widen_concat::<
                m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
                m![I % 8],
            >()
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        let product: HalfDm<In, I, R, Chips, C0> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
            .fetch::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, Term, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, Term, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_zip::<
                Term,
                m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
                m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();

        #[derive(Clone, Debug)]
        struct C0RowGroupPad<In, I, R>(PhantomData<(In, I, R)>);

        impl<In: AxisName, I: AxisName, R: AxisName> AxisName for C0RowGroupPad<In, I, R> {
            const NAME: Ident = Ident::new("C0RowGroupPad");
            const SIZE: usize = 256 / (I::SIZE / SliceOutputs::<In, GateUp<I>, R>::SIZE);
        }

        let mut staged: DmTensor<
            bf16,
            Chips,
            m![Term = 1 # 2],
            m![
                I / ({ Ns<In, I, R> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Symbol<C0RowGroupPad<In, I, R>> })
            ],
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Ns<In, I, R> })],
        > = DmTensor::new();
        product
            .view()
            .to_dm_view(&mut device.tdma, staged.view_mut());
        let mut output: Self::Output = HbmTensor::new();
        // SAFETY: padded `C0 # R` targets each K-group's first `C0` contiguous rows.
        let dst = unsafe {
            output.view_mut().reshape::<Chips, m![
                I / ({ Ns<In, I, R> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } # R,
                I % ({ Ns<In, I, R> })
            ]>()
        };
        staged.view().to_hbm_view(&mut device.tdma, dst);
        output
    }
}

pub(crate) fn swiglu_c0_to_down_dm<
    In: AxisName,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    input: &C0KeptDm<In, GateUp<I>, R, Chips, C0>,
) -> C0InDm<I, O, R, Chips, C0> {
    type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
    type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
    type Peo<In, I, R> = Symbol<PeOutputs<In, GateUp<I>, R>>;
    type Pgp<In, I, R> = Symbol<PeOutGroupsPad<In, GateUp<I>, R>>;
    type Rpad<R> = Symbol<C0RowGroupsPad<R>>;
    type KsDown<I, O, R> = Symbol<Chunked<I, O, R>>;
    type PogDown<I, O, R> = Symbol<PeOutGroups<I, O, R>>;
    type PgpDown<I, O, R> = Symbol<PeOutGroupsPad<I, O, R>>;
    type CrGu<In, I, R, const C0: usize> = Symbol<C0Rows<In, GateUp<I>, R, C0>>;
    type HalfSlice<In, I, R, const C0: usize> = m![
        I / ({ Peo<In, I, R> }),
        I % ({ Peo<In, I, R> }) / ({ Ns<In, I, R> }) # ({ Pgp<In, I, R> }),
        I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
        { CrGu<In, I, R, C0> } / 8 # ({ Rpad<R> })
    ];

    #[derive(Clone, Debug)]
    struct RowRepeat<In, I, O, R, const C0: usize>(PhantomData<(In, I, O, R)>);

    impl<In: AxisName, I: AxisName, O: AxisName, R: AxisName, const C0: usize> AxisName
        for RowRepeat<In, I, O, R, C0>
    {
        const NAME: Ident = Ident::new("SwiGluC0RowRepeat");
        const SIZE: usize = {
            let gu = C0Rows::<In, GateUp<I>, R, C0>::SIZE;
            let dn = C0Rows::<I, O, R, C0>::SIZE;
            assert!(dn >= gu && dn.is_multiple_of(gu));
            dn / gu
        };
    }

    type Rrep<In, I, O, R, const C0: usize> = Symbol<RowRepeat<In, I, O, R, C0>>;

    const {
        assert!(
            Passes::<In, GateUp<I>, R>::SIZE == 1
                && PassOutputs::<In, GateUp<I>, R>::SIZE == 2 * I::SIZE,
            "single-pass GateUp covers full 2*I width"
        );
        assert!(
            I::SIZE.is_multiple_of(SliceOutputs::<In, GateUp<I>, R>::SIZE),
            "slice outputs must divide intermediate width"
        );
        assert!(8 * KeptOutputs::<In, GateUp<I>, R>::SIZE * 4 + 256 <= crate::specialize::VRF);
    }

    // SAFETY: 2-cluster output-sharded `GateUp<I>` places Gate on Cluster 0 and Up on Cluster 1.
    let paired = unsafe {
        input.view().reshape::<
            Chips,
            m![Term],
            HalfSlice<In, I, R, C0>,
            m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> })],
        >()
    };
    let gate = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(0);
    let up = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(1);
    let mut up_buf: DmTensor<
        bf16,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> })],
    > = DmTensor::new();
    up.to_dm_view(&mut device.tdma, up_buf.view_mut());

    let up_vrf: VrfTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> })],
    > = device
        .sub
        .begin(up_buf.view())
        .fetch::<m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .to_vrf();
    let product: DmTensor<
        bf16,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> })],
    > = device
        .main
        .begin(gate)
        .fetch::<m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_silu()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
        .vector_widen_concat::<
            m![{ CrGu<In, I, R, C0> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();

    let mut staged: DmTensor<
        bf16,
        Chips,
        m![Term = 1 # 2],
        m![{ CrGu<In, I, R, C0> } # 256],
        m![I],
    > = DmTensor::new();
    product
        .view()
        .to_dm_view(&mut device.tdma, staged.view_mut());
    let mid_hbm: HbmTensor<bf16, Chips, m![{ CrGu<In, I, R, C0> }, I]> =
        staged.to_hbm(&mut device.tdma);

    let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
    // SAFETY: `mid_hbm` holds `[CrGu, I]`; anonymous `[2, 4, PogDown # PgpDown]` and `{ Rrep }`
    // multicast it via HBM3 without `StoS` read-port serialization.
    unsafe {
        let dst = in_dm.view_mut().reshape::<
            Chips,
            m![2],
            m![4, { PogDown<I, O, R> } # ({ PgpDown<I, O, R> }), I / ({ KsDown<I, O, R> })],
            m![{ Rrep<In, I, O, R, C0> }, { CrGu<In, I, R, C0> }, I % ({ KsDown<I, O, R> })],
        >();
        mid_hbm.view().to_dm_view(&mut device.tdma, dst);
    }
    in_dm
}

impl<'x, I: AxisName, R: AxisName, Chips: M>
    Op<(
        &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &Value<Chips>,
    )> for SwiGlu
{
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (
            &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let live = count.extent::<m![R]>();
        if const {
            R::SIZE > 8
                && R::SIZE.is_multiple_of(8)
                && I::SIZE.is_multiple_of(16)
                && (I::SIZE / 2) * 4 <= crate::specialize::VRF
        } && live <= 8
        {
            prefix_swiglu::<I, R, Chips, 8>(device, input)
        } else if const {
            R::SIZE > 16
                && R::SIZE.is_multiple_of(16)
                && I::SIZE.is_multiple_of(16)
                && (I::SIZE / 2) * 4 <= crate::specialize::VRF
        } && live <= 16
        {
            prefix_swiglu::<I, R, Chips, 16>(device, input)
        } else if const {
            R::SIZE > 64
                && R::SIZE.is_multiple_of(64)
                && I::SIZE.is_multiple_of(16)
                && (I::SIZE / 2) * 4 <= crate::specialize::VRF
        } && live <= 64
        {
            prefix_swiglu::<I, R, Chips, 64>(device, input)
        } else {
            crate::Module::forward(self, device, (), &mut (), input)
        }
    }
}

#[derive(Clone, Debug)]
struct GateFeatCopy<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for GateFeatCopy<In, I, R> {
    const NAME: Ident = Ident::new("GateFeatCopy");
    const SIZE: usize =
        PassOutputs::<In, GateUp<I>, R>::SIZE / KeptOutputs::<In, GateUp<I>, R>::SIZE;
}

#[derive(Clone, Debug)]
struct KeptStageRows<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for KeptStageRows<In, I, R> {
    const NAME: Ident = Ident::new("KeptStageRows");
    const SIZE: usize = 8 * (I::SIZE / PassOutputs::<In, GateUp<I>, R>::SIZE);
}

#[derive(Clone, Debug)]
struct HbmStageRows<R, U, const K: usize>(PhantomData<(R, U)>);

impl<R: AxisName, U: AxisName, const K: usize> AxisName for HbmStageRows<R, U, K> {
    const NAME: Ident = Ident::new("SwiGluStageRows");
    const SIZE: usize = GateHalf::<R, U>::SIZE / (256 / K);
}

#[derive(Clone, Debug)]
struct GateFetch<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for GateFetch<In, I, R> {
    const NAME: Ident = Ident::new("GateFetch");
    const SIZE: usize = if KeptOutputs::<In, GateUp<I>, R>::SIZE.is_multiple_of(16) {
        16
    } else {
        8
    };
}

#[derive(Clone, Debug)]
struct GateMulChunk<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for GateMulChunk<In, I, R> {
    const NAME: Ident = Ident::new("GateMulChunk");
    const SIZE: usize = if KeptOutputs::<In, GateUp<I>, R>::SIZE.is_multiple_of(64) {
        64
    } else {
        KeptOutputs::<In, GateUp<I>, R>::SIZE
    };
}

#[derive(Clone, Debug)]
struct KeptChunkStageRows<const K: usize>;

impl<const K: usize> AxisName for KeptChunkStageRows<K> {
    const NAME: Ident = Ident::new("KeptChunkStageRows");
    const SIZE: usize = if K < 2 { 1 } else { 128 / (256 / K) };
}

#[derive(Clone, Debug)]
struct StageRowPad<const K: usize>;

impl<const K: usize> AxisName for StageRowPad<K> {
    const NAME: Ident = Ident::new("SwiGluStageRowPad");
    const SIZE: usize = 256 / K;
}

pub(super) fn quantize_kept_blocks<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const K: usize,
    Chips: M,
>(
    device: &mut Device,
    input: &KeptDm<bf16, In, GateUp<I>, R, Chips>,
    live_blocks: Option<usize>,
) -> QuantizedRows<R, I, K, Chips> {
    quantize_kept_blocks_impl::<In, I, R, K, Chips, false>(device, input, live_blocks)
}

fn quantize_kept_blocks_impl<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const K: usize,
    Chips: M,
    const PAIRED_256: bool,
>(
    device: &mut Device,
    input: &KeptDm<bf16, In, GateUp<I>, R, Chips>,
    live_blocks: Option<usize>,
) -> QuantizedRows<R, I, K, Chips> {
    type Np<In, I, R> =
        Symbol<crate::ops::linear::rows::grouped::PairedPassOutputs<In, GateUp<I>, R>>;
    type RawNp<In, I, R> = Symbol<PassOutputs<In, GateUp<I>, R>>;
    type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
    type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
    type B<R> = Symbol<RowBlock<R>>;
    type Hr<R> = Symbol<Half<R>>;
    type Fc<In, I, R> = Symbol<GateFeatCopy<In, I, R>>;
    type Fg<In, I, R> = Symbol<GateFetch<In, I, R>>;
    type Mc<In, I, R> = Symbol<GateMulChunk<In, I, R>>;
    type Sr<const K: usize> = Symbol<KeptChunkStageRows<K>>;
    type Kc<I, const K: usize> = Symbol<KChunk<I, K>>;
    #[derive(Clone, Debug)]
    struct KeptBlkTerm<In, I, R>(PhantomData<(In, I, R)>);
    impl<In: AxisName, I: AxisName, R: AxisName> AxisName for KeptBlkTerm<In, I, R> {
        const NAME: Ident = Ident::new("SwiGluKeptBlkTerm");
        const SIZE: usize = if Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2) {
            2
        } else {
            1
        };
    }
    type Kbt<In, I, R> = Symbol<KeptBlkTerm<In, I, R>>;
    #[derive(Clone, Debug)]
    struct HalfOutGroups<In, I, R>(PhantomData<(In, I, R)>);
    impl<In: AxisName, I: AxisName, R: AxisName> AxisName for HalfOutGroups<In, I, R> {
        const NAME: Ident = Ident::new("SwiGluHalfOutGroups");
        const SIZE: usize =
            PassOutputs::<In, GateUp<I>, R>::SIZE / SliceOutputs::<In, GateUp<I>, R>::SIZE;
    }
    type Hog<In, I, R> = Symbol<HalfOutGroups<In, I, R>>;
    type HalfKept<In, I, R> = m![
        I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }) # ({ Hog<In, I, R> }),
        I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
        { B<R> } % ({ Hr<R> }) / 8
    ];
    type HalfElem<In, I, R> = m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> })];

    assert!(Half::<R>::SIZE == 128);
    assert!(Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2));
    assert!(I::SIZE.is_multiple_of(PassOutputs::<In, GateUp<I>, R>::SIZE));
    assert!(I::SIZE.is_multiple_of(K));
    assert!(256usize.is_multiple_of(K));
    assert!(KChunk::<I, K>::SIZE.is_multiple_of(8));
    assert!(128usize.is_multiple_of(KeptChunkStageRows::<K>::SIZE));

    let blocks = <Bs<R> as M>::SIZE;
    let mut codes: HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, I / ({ Kc<I, K> }), R % 128, I % ({ Kc<I, K> })],
    > = HbmTensor::new();
    let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

    let start_block = |device: &mut Device, block: usize| {
        if const { PAIRED_256 } {
            // SAFETY: `GatheredKeptDm` at `S=128, Passes=8` holds paired-cluster `[Term, HalfKept, [Bs, B/Hr, I/Np, B%8, I%Nr]]`.
            let paired = unsafe {
                input
                    .view()
                    .reshape::<Chips, m![Term], HalfKept<In, I, R>, m![
                        { Bs<R> },
                        { B<R> } / ({ Hr<R> }),
                        I / ({ Np<In, I, R> }),
                        { B<R> } % 8,
                        I % ({ Nr<In, I, R> })
                    ]>()
            }
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                I / ({ Np<In, I, R> }),
                { B<R> } % 8,
                I % ({ Nr<In, I, R> })
            ]>(block);
            let gate_paired = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(0);
            let up_paired = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(1);
            let mut gate_buf: DmTensor<
                bf16,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                HalfKept<In, I, R>,
                HalfElem<In, I, R>,
            > = DmTensor::new();
            gate_paired.to_dm_view(&mut device.tdma, gate_buf.view_mut());
            let activated: DmTensor<
                bf16,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                HalfKept<In, I, R>,
                HalfElem<In, I, R>,
            > = device
                .main
                .begin(gate_buf.view())
                .fetch::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / ({ Fg<In, I, R> })], m![I % ({ Fg<In, I, R> })]>()
                .fetch_cast::<f32>()
                .collect::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                    m![I % 4],
                >()
                .vector_silu()
                .vector_widen_concat::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .vector_final()
                .cast::<bf16, m![I % 8 # 16]>()
                .commit_trim::<m![I % 8]>()
                .commit();
            let mut up_buf: DmTensor<
                bf16,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                HalfKept<In, I, R>,
                HalfElem<In, I, R>,
            > = DmTensor::new();
            up_paired.to_dm_view(&mut device.tdma, up_buf.view_mut());
            return (activated, up_buf);
        }
        let blk = input.view().tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { Symbol<GateUp<I>> } / ({ RawNp<In, I, R> }),
            { B<R> } % 8,
            { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
        ]>(block);
        // SAFETY: each block's `GateUp<I>` passes split evenly into `Term = 2` halves of `I`.
        let paired = unsafe {
            blk.reshape::<Chips, m![{ B<R> } / ({ Hr<R> })], HalfKept<In, I, R>, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { Kbt<In, I, R> },
                I / ({ Np<In, I, R> }),
                { B<R> } % 8,
                I % ({ Nr<In, I, R> })
            ]>()
        };
        let gate = paired.tile::<m![{ Kbt<In, I, R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { Kbt<In, I, R> } = 1 # ({ Kbt<In, I, R> }),
            I / ({ Np<In, I, R> }),
            { B<R> } % 8,
            I % ({ Nr<In, I, R> })
        ]>(0);
        let up = paired.tile::<m![{ Kbt<In, I, R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { Kbt<In, I, R> } = 1 # ({ Kbt<In, I, R> }),
            I / ({ Np<In, I, R> }),
            { B<R> } % 8,
            I % ({ Nr<In, I, R> })
        ]>(1);
        let mut up_buf: DmTensor<
            bf16,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            HalfElem<In, I, R>,
        > = DmTensor::new();
        up.to_dm_view(&mut device.tdma, up_buf.view_mut());
        let activated: DmTensor<
            bf16,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            HalfElem<In, I, R>,
        > = device
            .main
            .begin(gate)
            .fetch::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / ({ Fg<In, I, R> })], m![I % ({ Fg<In, I, R> })]>()
            .fetch_cast::<f32>()
            .collect::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >()
            .vector_silu()
            .vector_widen_concat::<
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                m![I % 8],
            >()
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        (activated, up_buf)
    };

    let mut finish_block = |device: &mut Device,
                            activated: DmTensor<
        bf16,
        Chips,
        m![{ B<R> } / ({ Hr<R> })],
        HalfKept<In, I, R>,
        HalfElem<In, I, R>,
    >,
                            up_buf: DmTensor<
        bf16,
        Chips,
        m![{ B<R> } / ({ Hr<R> })],
        HalfKept<In, I, R>,
        HalfElem<In, I, R>,
    >,
                            block: usize| {
        let prod_f32: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            HalfElem<In, I, R>,
        > = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
            .fetch::<
                m![
                    I / ({ Np<In, I, R> }),
                    { B<R> } % 8,
                    I % ({ Nr<In, I, R> }) / ({ Mc<In, I, R> }),
                    Term,
                    I % ({ Mc<In, I, R> }) / 8
                ],
                m![I % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![
                    I / ({ Np<In, I, R> }),
                    { B<R> } % 8,
                    I % ({ Nr<In, I, R> }) / ({ Mc<In, I, R> }),
                    Term,
                    I % ({ Mc<In, I, R> }) / 8
                ],
                m![I % 8],
            >()
            .vector_init()
            .vector_zip::<
                Term,
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .commit_trim::<m![I % 8]>()
            .commit();
        let local_max: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            m![{ B<R> } % 8],
        > = device
            .main
            .begin(prod_f32.view())
            .fetch::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .collect::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
            .vector_narrow_split::<
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >()
            .vector_intra_slice_reduce::<I, m![{ B<R> } % 8], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_fp_div(448.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
            .vector_final()
            .transpose::<m![{ B<R> } % 8 / 2], m![{ B<R> } % 2 # 8]>()
            .commit_trim::<m![{ B<R> } % 2]>()
            .commit();
        let mut local_max_inner: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            m![
                { B<R> } % ({ Hr<R> }) / 8,
                I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }) # ({ Hog<In, I, R> }),
                I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
            ],
            m![{ B<R> } % 8],
        > = DmTensor::new();
        local_max
            .view()
            .to_dm_view(&mut device.tdma, local_max_inner.view_mut());
        let reduced_inner: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            m![{ B<R> } % ({ Hr<R> }) / 8, { Fc<In, I, R> }],
            m![{ B<R> } % 8],
        > = device
            .main
            .begin(local_max_inner.view())
            .fetch::<m![1], m![{ B<R> } % 8]>()
            .collect::<m![1], m![{ B<R> } % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<m![{ B<R> } % ({ Hr<R> }) / 8, { Fc<In, I, R> }], m![1]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .commit_trim::<m![{ B<R> } % 8]>()
            .commit();
        let mut scales_dm: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            m![{ B<R> } % 8],
        > = DmTensor::new();
        // SAFETY: every feature slice of a row group holds the same reduced FP8 row scales.
        unsafe {
            reduced_inner
                .view()
                .reshape::<Chips, m![{ B<R> } / ({ Hr<R> })], m![
                    { B<R> } % ({ Hr<R> }) / 8,
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }) # ({ Hog<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
                ], m![{ B<R> } % 8]>()
        }
        .to_dm_view(&mut device.tdma, scales_dm.view_mut());
        let inv_scales_vrf: VrfTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            m![{ B<R> } % 8],
        > = device
            .sub
            .begin(scales_dm.view())
            .fetch::<m![1], m![{ B<R> } % 8]>()
            .collect::<m![1], m![{ B<R> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ B<R> } % 8 / 4], m![{ B<R> } % 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_concat::<m![1], m![{ B<R> } % 8]>()
            .vector_final()
            .to_vrf();
        let prod_f8: DmTensor<
            f8e4m3,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            HalfElem<In, I, R>,
        > = device
            .main
            .begin(prod_f32.view())
            .fetch::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .collect::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_scales_vrf)
            .vector_widen_concat::<
                m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                m![I % 8],
            >()
            .vector_final()
            .cast::<f8e4m3, m![I % 8 # 32]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        if const { K == 1 } {
            // SAFETY: when `K == 1`, `codes` is row-major `[R, I]` and `prod_f8` writes `Nr`-byte bursts directly.
            let codes_dst = unsafe {
                codes.view_mut().reshape::<Chips, m![
                    { Bs<R> },
                    { B<R> } / ({ Hr<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I / ({ Np<In, I, R> }),
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    I % ({ Nr<In, I, R> })
                ]>()
            };
            prod_f8.view().to_hbm_view(
                &mut device.tdma,
                codes_dst.tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> } / ({ Hr<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I / ({ Np<In, I, R> }),
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    I % ({ Nr<In, I, R> })
                ]>(block),
            );
        } else if const {
            KChunk::<I, K>::SIZE == KeptOutputs::<In, GateUp<I>, R>::SIZE
                && KeptOutputs::<In, GateUp<I>, R>::SIZE.is_multiple_of(256)
        } {
            // SAFETY: when `Kc == Nr`, `prod_f8`'s `(8, Nr)` slice runs map 1-to-1 to `[R/128, I/Kc, R%128, I%Kc]` with zero `StoS`.
            let codes_dst = unsafe {
                codes.view_mut().reshape::<Chips, m![
                    { Bs<R> },
                    { B<R> } / ({ Hr<R> }),
                    I / ({ Np<In, I, R> }),
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Nr<In, I, R> })
                ]>()
            };
            prod_f8.view().to_hbm_view(
                &mut device.tdma,
                codes_dst.tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> } / ({ Hr<R> }),
                    I / ({ Np<In, I, R> }),
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Nr<In, I, R> })
                ]>(block),
            );
        } else {
            let mut staged: DmTensor<
                f8e4m3,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                m![
                    I / ({ Kc<I, K> }),
                    { B<R> } % ({ Hr<R> }) / ({ Sr<K> }) # ({ Symbol<StageRowPad<K>> })
                ],
                m![{ B<R> } % ({ Sr<K> }), I % ({ Kc<I, K> })],
            > = DmTensor::new();
            prod_f8
                .view()
                .to_dm_view(&mut device.tdma, staged.view_mut());
            // SAFETY: `R / 128 == Bs<R> * (B<R> / Hr<R>)` with `Hr == 128`.
            let codes_dst = unsafe {
                codes.view_mut().reshape::<Chips, m![
                    { Bs<R> },
                    { B<R> } / ({ Hr<R> }),
                    I / ({ Kc<I, K> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Kc<I, K> })
                ]>()
            };
            staged.view().to_hbm_view(
                &mut device.tdma,
                codes_dst.tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> } / ({ Hr<R> }),
                    I / ({ Kc<I, K> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Kc<I, K> })
                ]>(block),
            );
        }
        // SAFETY: `R == Bs<R> * B<R>`.
        let scales_dst = unsafe {
            scales
                .view_mut()
                .reshape::<Chips, m![{ Bs<R> }, { B<R> }]>()
        };
        let mut scales_burst: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            m![{ B<R> } % ({ Hr<R> }) / 64 # 256],
            m![{ B<R> } % 64],
        > = DmTensor::new();
        reduced_inner
            .view()
            .slice_tile::<m![{ Fc<In, I, R> }], 1, m![
                { B<R> } % ({ Hr<R> }) / 8,
                { Fc<In, I, R> } = 1 # ({ Fc<In, I, R> })
            ]>(0)
            .to_dm_view(&mut device.tdma, scales_burst.view_mut());
        scales_burst.view().to_hbm_view(
            &mut device.tdma,
            scales_dst
                .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }]>(block),
        );
    };

    let mut store_block =
        |device: &mut Device, input: &KeptDm<bf16, In, GateUp<I>, R, Chips>, block: usize| {
            let (act, up) = start_block(device, block);
            finish_block(device, act, up, block);
            let _ = input;
        };
    let _ = &mut store_block;
    if let Some(active) = live_blocks {
        if active <= 1 {
            let (act, up) = start_block(device, 0);
            finish_block(device, act, up, 0);
        } else if active == blocks {
            let mut cur = start_block(device, 0);
            #[unroll]
            for block in 0..blocks - 1 {
                let next = start_block(device, block + 1);
                finish_block(device, cur.0, cur.1, block);
                cur = next;
            }
            finish_block(device, cur.0, cur.1, blocks - 1);
        } else {
            for block in 0..active {
                let (act, up) = start_block(device, block);
                finish_block(device, act, up, block);
            }
        }
    } else if const { <Bs<R> as M>::SIZE == 1 } {
        let (act, up) = start_block(device, 0);
        finish_block(device, act, up, 0);
    } else {
        let mut cur = start_block(device, 0);
        #[unroll]
        for block in 0..blocks - 1 {
            let next = start_block(device, block + 1);
            finish_block(device, cur.0, cur.1, block);
            cur = next;
        }
        finish_block(device, cur.0, cur.1, blocks - 1);
    }
    QuantizedRows { codes, scales }
}

#[derive(Clone, Debug)]
struct PairedQuantStageRows<const C0: usize, const K: usize>;

impl<const C0: usize, const K: usize> AxisName for PairedQuantStageRows<C0, K> {
    const NAME: Ident = Ident::new("PairedQuantStageRows");
    const SIZE: usize = {
        let row_slices = 256 / K;
        if C0 >= row_slices { C0 / row_slices } else { 1 }
    };
}

pub(super) fn quantize_paired_c0_kept<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const K: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    input: &PairedKeptDm<In, GateUp<I>, R, Chips, C0>,
) -> QuantizedRows<R, I, K, Chips> {
    type Np<In, I, R> = Symbol<PassOutputs<In, GateUp<I>, R>>;
    type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
    type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
    type Rpad<R> = Symbol<C0RowGroupsPad<R>>;
    type Fc<In, I, R> = Symbol<GateFeatCopy<In, I, R>>;
    type Sr<const C0: usize, const K: usize> = Symbol<PairedQuantStageRows<C0, K>>;
    type Kc<I, const K: usize> = Symbol<KChunk<I, K>>;
    type HalfSlice<In, I, R, const C0: usize> = m![
        I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
        I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
        { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> })
    ];
    type HalfElem<In, I, R, const C0: usize> = m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> })];
    type HalfDm<D, In, I, R, Chips, const C0: usize> =
        DmTensor<D, Chips, m![Term = 1 # 2], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>;

    const {
        assert!(Half::<R>::SIZE == 128);
        assert!(Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2));
        assert!(I::SIZE.is_multiple_of(PassOutputs::<In, GateUp<I>, R>::SIZE));
        assert!(I::SIZE.is_multiple_of(K));
        assert!(256usize.is_multiple_of(K));
        assert!(KChunk::<I, K>::SIZE.is_multiple_of(8));
        assert!(C0 <= 128 && C0.is_multiple_of(8));
        assert!(C0.is_multiple_of(PairedQuantStageRows::<C0, K>::SIZE));
    }

    // SAFETY: `GateUp<I>` splits evenly into `Term = 2` cluster halves (Cluster 0 = Gate, Cluster 1 = Up).
    let paired = unsafe {
        input
            .view()
            .reshape::<Chips, m![Term], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>()
    };
    let gate = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(0);
    let up = paired.cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(1);
    let mut up_buf: HalfDm<bf16, In, I, R, Chips, C0> = DmTensor::new();
    up.to_dm_view(&mut device.tdma, up_buf.view_mut());
    let activated: HalfDm<bf16, In, I, R, Chips, C0> = device
        .main
        .begin(gate)
        .fetch::<m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / ({ Symbol<GateFetch<In, I, R>> })], m![I % ({ Symbol<GateFetch<In, I, R>> })]>()
        .fetch_cast::<f32>()
        .collect::<m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_silu()
        .vector_widen_concat::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    let prod_f32: HalfDm<f32, In, I, R, Chips, C0> = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
        .fetch::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_init()
        .vector_zip::<
            Term,
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .commit_trim::<m![I % 8]>()
        .commit();
    let local_max: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = device
        .main
        .begin(prod_f32.view())
        .fetch::<m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .collect::<m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_intra_slice_reduce::<I, m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_final()
        .transpose::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8 / 2], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 2 # 8]>()
        .commit_trim::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 2]>()
        .commit();
    let mut local_max_inner: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        m![
            { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> }),
            I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
            I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
        ],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = DmTensor::new();
    local_max
        .view()
        .to_dm_view(&mut device.tdma, local_max_inner.view_mut());
    let reduced_inner: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> }), { Fc<In, I, R> }],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = device
        .main
        .begin(local_max_inner.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> }), { Fc<In, I, R> }],
            m![1],
        >(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .commit();
    let mut scales_dm: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = DmTensor::new();
    // SAFETY: every feature slice of a row group holds the same reduced FP8 row scales.
    unsafe {
        reduced_inner.view().reshape::<Chips, m![Term = 1 # 2], m![
            { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> }),
            I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
            I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
        ], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
    }
    .to_dm_view(&mut device.tdma, scales_dm.view_mut());
    let inv_scales_vrf: VrfTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = device
        .sub
        .begin(scales_dm.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8 / 4], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_concat::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .vector_final()
        .to_vrf();
    let prod_f8: HalfDm<f8e4m3, In, I, R, Chips, C0> = device
        .main
        .begin(prod_f32.view())
        .fetch::<m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .collect::<m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_scales_vrf)
        .vector_widen_concat::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![I % 8 # 32]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    let mut codes: HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, I / ({ Kc<I, K> }), R % 128, I % ({ Kc<I, K> })],
    > = HbmTensor::new();
    if const { K == 1 } {
        // SAFETY: when `K == 1`, tile 0 is row-major `[128, I]` and `prod_f8` writes `Nr`-byte bursts directly.
        let codes_dst = unsafe {
            codes
                .view_mut()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    I / ({ Kc<I, K> }),
                    R % 128,
                    I % ({ Kc<I, K> })
                ]>(0)
                .reshape::<Chips, m![
                    R / 128 = 1 #{!} (R / 128),
                    { Symbol<C0Rows<In, GateUp<I>, R, C0>> } # 128,
                    I / ({ Np<In, I, R> }),
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    I % ({ Nr<In, I, R> })
                ]>()
        };
        prod_f8.view().to_hbm_view(&mut device.tdma, codes_dst);
    } else {
        let mut staged: DmTensor<
            f8e4m3,
            Chips,
            m![Term = 1 # 2],
            m![
                I / ({ Kc<I, K> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / ({ Sr<C0, K> }) # ({ Symbol<StageRowPad<K>> })
            ],
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % ({ Sr<C0, K> }), I % ({ Kc<I, K> })],
        > = DmTensor::new();
        prod_f8
            .view()
            .to_dm_view(&mut device.tdma, staged.view_mut());
        // SAFETY: tile 0 holds rows `0..128` per K chunk; `C0 # 128` writes rows `0..C0`.
        let codes_dst = unsafe {
            codes
                .view_mut()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    I / ({ Kc<I, K> }),
                    R % 128,
                    I % ({ Kc<I, K> })
                ]>(0)
                .reshape::<Chips, m![
                    R / 128 = 1 #{!} (R / 128),
                    I / ({ Kc<I, K> }),
                    { Symbol<C0Rows<In, GateUp<I>, R, C0>> } # 128,
                    I % ({ Kc<I, K> })
                ]>()
        };
        staged.view().to_hbm_view(&mut device.tdma, codes_dst);
    }
    let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
    // SAFETY: `C0 # R` writes scales for rows `0..C0`.
    let scales_dst = unsafe {
        scales
            .view_mut()
            .reshape::<Chips, m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } # R]>()
    };
    let mut scales_burst: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        m![1 # 256],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> }],
    > = DmTensor::new();
    reduced_inner
        .view()
        .slice_tile::<m![{ Fc<In, I, R> }], 1, m![
            { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Rpad<R> }),
            { Fc<In, I, R> } = 1 # ({ Fc<In, I, R> })
        ]>(0)
        .to_dm_view(&mut device.tdma, scales_burst.view_mut());
    scales_burst
        .view()
        .to_hbm_view(&mut device.tdma, scales_dst);
    QuantizedRows { codes, scales }
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P_IN: usize,
    const K: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
> Op<(&'x QuantizedRows<R, In, P_IN, Chips>, &Value<Chips>)>
    for Quantized<
        crate::tensor::memory::Dm<
            crate::ops::linear::Linear<
                In,
                GateUp<I>,
                Chips,
                crate::tensor::form::fp8::Rows<
                    m![In],
                    m![{ Symbol<GateUp<I>> }],
                    W,
                    S,
                    crate::ops::linear::PackedTile<Tile>,
                >,
            >,
        >,
        K,
    >
where
    W: core::borrow::Borrow<
            HbmTensor<f8e4m3, Chips, crate::tensor::form::grouped::Packets<In, GateUp<I>, Tile>>,
        >,
    S: core::borrow::Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = QuantizedRows<R, I, K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x QuantizedRows<R, In, P_IN, Chips>, &Value<Chips>),
    ) -> Self::Output {
        let raw_live = count.extent::<m![R]>();
        let fallback = |device: &mut Device| {
            let blk = RowBlock::<R>::SIZE;
            let active = if raw_live == 0 {
                1
            } else {
                (raw_live + blk - 1) / blk
            };
            if active <= 1 {
                let gu = self.0.0.forward_quantized_kept_dm_single(device, input);
                quantize_kept_blocks::<In, I, R, K, Chips>(device, &gu, Some(1))
            } else {
                let gu = self.0.0.forward_quantized_kept_dm_full(device, input);
                quantize_kept_blocks::<In, I, R, K, Chips>(device, &gu, None)
            }
        };
        if const {
            Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2)
                && Half::<R>::SIZE == 128
                && <Bs<R> as M>::SIZE >= 2
        } {
            if raw_live <= 8 {
                let gu = self
                    .0
                    .0
                    .forward_quantized_paired_c0_kept_dm::<R, P_IN, 8>(device, input);
                quantize_paired_c0_kept::<In, I, R, K, Chips, 8>(device, &gu)
            } else if raw_live <= 32 {
                let gu = self
                    .0
                    .0
                    .forward_quantized_paired_c0_kept_dm::<R, P_IN, 32>(device, input);
                quantize_paired_c0_kept::<In, I, R, K, Chips, 32>(device, &gu)
            } else if raw_live <= 64 {
                let gu = self
                    .0
                    .0
                    .forward_quantized_paired_c0_kept_dm::<R, P_IN, 64>(device, input);
                quantize_paired_c0_kept::<In, I, R, K, Chips, 64>(device, &gu)
            } else if raw_live <= 128 {
                let gu = self
                    .0
                    .0
                    .forward_quantized_paired_c0_kept_dm::<R, P_IN, 128>(device, input);
                quantize_paired_c0_kept::<In, I, R, K, Chips, 128>(device, &gu)
            } else {
                fallback(device)
            }
        } else {
            fallback(device)
        }
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, const K: usize, Chips: M>
    Op<&'x KeptDm<bf16, In, GateUp<I>, R, Chips>> for Quantized<SwiGlu, K>
{
    type Output = QuantizedRows<R, I, K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x KeptDm<bf16, In, GateUp<I>, R, Chips>,
    ) -> Self::Output {
        quantize_kept_blocks(device, input, None)
    }
}

impl<'x, In: AxisName, I: AxisName, S: AxisName, const K: usize>
    Op<
        &'x crate::ops::collective::GatheredKeptDm<
            In,
            GateUp<I>,
            S,
            m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        >,
    > for Quantized<SwiGlu, K>
{
    type Output = QuantizedRows<
        crate::ops::collective::Pieces<S, 2>,
        I,
        K,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
    >;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x crate::ops::collective::GatheredKeptDm<
            In,
            GateUp<I>,
            S,
            m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        >,
    ) -> Self::Output {
        type R<S> = crate::ops::collective::Pieces<S, 2>;
        type TwoChips = m![{ Symbol<crate::tensor::parallel::Shard<2>> }];
        if const { S::SIZE == 128 && Passes::<In, GateUp<I>, R<S>>::SIZE == 8 } {
            quantize_kept_blocks_impl::<In, I, R<S>, K, TwoChips, true>(device, &input.0, None)
        } else {
            quantize_kept_blocks_impl::<In, I, R<S>, K, TwoChips, false>(device, &input.0, None)
        }
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, const K: usize, Chips: M>
    Op<(&'x KeptDm<bf16, In, GateUp<I>, R, Chips>, &Value<Chips>)> for Quantized<SwiGlu, K>
{
    type Output = QuantizedRows<R, I, K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (&'x KeptDm<bf16, In, GateUp<I>, R, Chips>, &Value<Chips>),
    ) -> Self::Output {
        let raw_live = count.extent::<m![R]>();
        let blk = RowBlock::<R>::SIZE;
        let active = if raw_live == 0 {
            1
        } else {
            (raw_live + blk - 1) / blk
        };
        quantize_kept_blocks(device, input, Some(active))
    }
}

impl<'x, I: AxisName, R: AxisName, const K: usize, Chips: M>
    Op<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>> for Quantized<SwiGlu, K>
{
    type Output = QuantizedRows<R, I, K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
    ) -> Self::Output {
        type U<R> = RowBlock<R>;
        type Kc<I, const K: usize> = Symbol<KChunk<I, K>>;
        type Sr<R, const K: usize> = Symbol<HbmStageRows<R, U<R>, K>>;
        type StagedDm<I, R, const K: usize, Chips> = DmTensor<
            f8e4m3,
            Chips,
            Cluster<R, U<R>>,
            m![{ T<R, U<R>> } % ({ H<R, U<R>> }) / ({ Sr<R, K> }), I / ({ Kc<I, K> })],
            m![{ T<R, U<R>> } % ({ Sr<R, K> }), I % ({ Kc<I, K> })],
        >;
        type PackedScales<R, Chips> = DmTensor<
            f32,
            Chips,
            Cluster<R, U<R>>,
            m![{ T<R, U<R>> } % ({ H<R, U<R>> }) / 8 # 256],
            m![{ T<R, U<R>> } % 8],
        >;

        const {
            assert!(GateHalf::<R, U<R>>::SIZE == 128);
            assert!(I::SIZE.is_multiple_of(K));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<I, K>::SIZE.is_multiple_of(8));
            assert!(GateTile::<R, U<R>>::parts(I::SIZE) == 2);
        }

        let tiles = <Ts<R, U<R>> as M>::SIZE;
        let rows = tiled::<I, R, U<R>, Chips>(input);
        let mut codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, I / ({ Kc<I, K> }), R % 128, I % ({ Kc<I, K> })],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

        let quantize_tile =
            |device: &mut Device,
             gate: &Part<I, R, U<R>, Chips>,
             up: &Part<I, R, U<R>, Chips>,
             staged: &mut StagedDm<I, R, K, Chips>,
             packed_scales: &mut PackedScales<R, Chips>| {
                let activated: Part<I, R, U<R>, Chips> = device
                    .main
                    .begin(gate.view())
                    .fetch::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![I % ({ F<I, R, U<R>> }) / 8, I % 8 / 4], m![I % 4]>()
                    .vector_silu()
                    .vector_widen_concat::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                    .vector_final()
                    .cast::<bf16, m![I % 8 # 16]>()
                    .commit_trim::<m![I % 8]>()
                    .commit();
                let prod_f32: DmTensor<
                f32,
                Chips,
                Cluster<R, U<R>>,
                Slices<I, R, U<R>>,
                m![I % ({ F<I, R, U<R>> })],
            > = device
                .main
                .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up.view())
                .fetch::<m![I % ({ F<I, R, U<R>> }) / 64, Term, I % 64 / 8], m![I % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![I % ({ F<I, R, U<R>> }) / 64, Term, I % 64 / 8], m![I % 8]>()
                .vector_init()
                .vector_zip::<
                    Term,
                    m![I % ({ F<I, R, U<R>> }) / 64, I % 64 / 8],
                    m![I % ({ F<I, R, U<R>> }) / 64, I % 64 / 4],
                    m![I % 4],
                >(FpBinaryOp::MulF(FpMulAlu::Mul0))
                .vector_final()
                .commit_trim::<m![I % 8]>()
                .commit();
                let row_scale: DmTensor<
                f32,
                Chips,
                Cluster<R, U<R>>,
                m![{ T<R, U<R>> } % ({ H<R, U<R>> }), { P<R, U<R>> }],
                m![1 # 8],
            > = device
                .main
                .begin(prod_f32.view())
                .fetch::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                .collect::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                .vector_narrow_split::<m![I % ({ F<I, R, U<R>> }) / 8, I % 8 / 4], m![I % 4]>()
                .vector_intra_slice_reduce::<I, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                .vector_fp_div(448.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                .vector_inter_slice_reduce::<
                    m![{ T<R, U<R>> } % ({ H<R, U<R>> }), { P<R, U<R>> }],
                    m![1],
                >(InterSliceReduceOpF32::Max)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
                // SAFETY: both feature halves of a row hold the same reduced FP8 row scale.
                let scale_tile: DmTensor<
                    f32,
                    Chips,
                    Cluster<R, U<R>>,
                    Slices<I, R, U<R>>,
                    m![1 # 8],
                > = unsafe { row_scale.reshape() };
                let scale_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cluster<R, U<R>>,
                    Slices<I, R, U<R>>,
                    m![1 # 8],
                > = device
                    .sub
                    .begin(scale_tile.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let prod_f8: DmTensor<
                    f8e4m3,
                    Chips,
                    Cluster<R, U<R>>,
                    Slices<I, R, U<R>>,
                    m![I % ({ F<I, R, U<R>> })],
                > = device
                    .main
                    .begin(prod_f32.view())
                    .fetch::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                    .collect::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![I % ({ F<I, R, U<R>> }) / 8, I % 8 / 4], m![I % 4]>()
                    .vector_fp_div(&scale_vrf)
                    .vector_widen_concat::<m![I % ({ F<I, R, U<R>> }) / 8], m![I % 8]>()
                    .vector_final()
                    .cast::<f8e4m3, m![I % 8 # 32]>()
                    .commit_trim::<m![I % 8]>()
                    .commit();
                prod_f8
                    .view()
                    .to_dm_view(&mut device.tdma, staged.view_mut());
                let mut gathered: DmTensor<
                    f32,
                    Chips,
                    Cluster<R, U<R>>,
                    m![{ T<R, U<R>> } % ({ H<R, U<R>> }) / 8 # 256],
                    m![{ T<R, U<R>> } % 8, 1 # 8],
                > = DmTensor::new();
                scale_tile
                    .view()
                    .slice_tile::<m![I / ({ F<I, R, U<R>> })], 1, m![
                        { T<R, U<R>> } % ({ H<R, U<R>> }),
                        I / ({ F<I, R, U<R>> }) = 1 # (I / ({ F<I, R, U<R>> }))
                    ]>(0)
                    .to_dm_view(&mut device.tdma, gathered.view_mut());
                device
                    .main
                    .begin(gathered.view())
                    .fetch::<m![{ T<R, U<R>> } % 8], m![1 # 8]>()
                    .collect::<m![{ T<R, U<R>> } % 8], m![1 # 8]>()
                    .transpose::<m![{ T<R, U<R>> } % 8 / 2], m![{ T<R, U<R>> } % 2 # 8]>()
                    .commit_trim::<m![{ T<R, U<R>> } % 2]>()
                    .commit_view(packed_scales.view_mut());
            };

        let mut store_tile = |device: &mut Device,
                              staged: &StagedDm<I, R, K, Chips>,
                              packed_scales: &PackedScales<R, Chips>,
                              at: usize| {
            // SAFETY: `R / 128 == Ts * 2` where `2 == T / H`.
            let c_dst = unsafe {
                codes.view_mut().reshape::<Chips, m![
                    { Ts<R, U<R>> },
                    { T<R, U<R>> } / ({ H<R, U<R>> }),
                    I / ({ Kc<I, K> }),
                    { T<R, U<R>> } % ({ H<R, U<R>> }),
                    I % ({ Kc<I, K> })
                ]>()
            };
            staged.view().to_hbm_view(
                &mut device.tdma,
                c_dst.tile::<m![{ Ts<R, U<R>> }], 1, m![
                    { Ts<R, U<R>> } = 1 #{!} ({ Ts<R, U<R>> }),
                    { T<R, U<R>> } / ({ H<R, U<R>> }),
                    I / ({ Kc<I, K> }),
                    { T<R, U<R>> } % ({ H<R, U<R>> }),
                    I % ({ Kc<I, K> })
                ]>(at),
            );
            // SAFETY: `R == Ts * T`.
            let s_dst = unsafe {
                scales
                    .view_mut()
                    .reshape::<Chips, m![{ Ts<R, U<R>> }, { T<R, U<R>> }]>()
            };
            packed_scales.view().to_hbm_view(
                &mut device.tdma,
                s_dst.tile::<m![{ Ts<R, U<R>> }], 1, m![
                    { Ts<R, U<R>> } = 1 #{!} ({ Ts<R, U<R>> }),
                    { T<R, U<R>> }
                ]>(at),
            );
        };

        let (mut gate, mut up): (Part<I, R, U<R>, Chips>, Part<I, R, U<R>, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let (mut next_gate, mut next_up): (Part<I, R, U<R>, Chips>, Part<I, R, U<R>, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let (mut staged_a, mut staged_b): (StagedDm<I, R, K, Chips>, StagedDm<I, R, K, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let (mut scales_a, mut scales_b): (PackedScales<R, Chips>, PackedScales<R, Chips>) =
            (DmTensor::new(), DmTensor::new());

        load(device, &rows, 0, (&mut gate, &mut up));
        if const { <Ts<R, U<R>> as M>::SIZE == 1 } {
            quantize_tile(device, &gate, &up, &mut staged_a, &mut scales_a);
            store_tile(device, &staged_a, &scales_a, 0);
        } else if const { <Ts<R, U<R>> as M>::SIZE == 2 } {
            load(device, &rows, 1, (&mut next_gate, &mut next_up));
            quantize_tile(device, &gate, &up, &mut staged_a, &mut scales_a);
            store_tile(device, &staged_a, &scales_a, 0);
            quantize_tile(device, &next_gate, &next_up, &mut staged_b, &mut scales_b);
            store_tile(device, &staged_b, &scales_b, 1);
        } else {
            load(device, &rows, 1, (&mut next_gate, &mut next_up));
            for pair in 0..tiles / 2 {
                let at = 2 * pair;
                quantize_tile(device, &gate, &up, &mut staged_a, &mut scales_a);
                load(device, &rows, (at + 2).min(tiles - 1), (&mut gate, &mut up));
                store_tile(device, &staged_a, &scales_a, at);
                quantize_tile(device, &next_gate, &next_up, &mut staged_b, &mut scales_b);
                load(
                    device,
                    &rows,
                    (at + 3).min(tiles - 1),
                    (&mut next_gate, &mut next_up),
                );
                store_tile(device, &staged_b, &scales_b, at + 1);
            }
            if const { <Ts<R, U<R>> as M>::SIZE % 2 == 1 } {
                quantize_tile(device, &gate, &up, &mut staged_a, &mut scales_a);
                store_tile(device, &staged_a, &scales_a, tiles - 1);
            }
        }
        QuantizedRows { codes, scales }
    }
}

/// The packed gate/up rows of `input` as their tiles.
fn tiled<I: AxisName, R: AxisName, U: AxisName, Chips: M>(
    input: &HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
) -> Tiled<'_, I, R, U, Chips> {
    // SAFETY: a packed row is its gate features followed by its up features, and the tiles split
    // the rows in order.
    unsafe {
        input
            .view()
            .reshape::<Chips, m![{ Ts<R, U> }, { T<R, U> }, Term, I]>()
    }
}

/// Writes the gate and up halves of tile `at` of `rows` to `gate` and `up`.
fn load<I: AxisName, R: AxisName, U: AxisName, Chips: M>(
    device: &mut Device,
    rows: &Tiled<'_, I, R, U, Chips>,
    at: usize,
    (gate, up): (&mut Part<I, R, U, Chips>, &mut Part<I, R, U, Chips>),
) {
    let tile = rows
        .tile::<m![{ Ts<R, U> }], 1, m![{ Ts<R, U> } = 1 # ({ Ts<R, U> }), { T<R, U> }, Term, I]>(
            at,
        );
    tile.tile::<m![Term], 1, m![{ Ts<R, U> } = 1 # ({ Ts<R, U> }), { T<R, U> }, Term = 1 # 2, I]>(
        0,
    )
    .to_dm_view(&mut device.tdma, gate.view_mut());
    tile.tile::<m![Term], 1, m![{ Ts<R, U> } = 1 # ({ Ts<R, U> }), { T<R, U> }, Term = 1 # 2, I]>(
        1,
    )
    .to_dm_view(&mut device.tdma, up.view_mut());
}

/// `bf16(bf16(silu(gate)) * up)` of one tile's halves into `product`.
fn multiply<I: AxisName, R: AxisName, U: AxisName, Chips: M>(
    device: &mut Device,
    (gate, up): (&Part<I, R, U, Chips>, &Part<I, R, U, Chips>),
    product: &mut Part<I, R, U, Chips>,
) {
    let activated: Part<I, R, U, Chips> = device
        .main
        .begin(gate.view())
        .fetch::<m![I % ({ F<I, R, U> }) / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![I % ({ F<I, R, U> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![I % ({ F<I, R, U> }) / 8, I % 8 / 4], m![I % 4]>()
        .vector_silu()
        .vector_widen_concat::<m![I % ({ F<I, R, U> }) / 8], m![I % 8]>()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    device.main.begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up.view())
        .fetch::<m![I % ({ F<I, R, U> }) / 64, Term, I % 64 / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![I % ({ F<I, R, U> }) / 64, Term, I % 64 / 8], m![I % 8]>()
        .vector_init()
        .vector_zip::<
            Term,
            m![I % ({ F<I, R, U> }) / 64, I % 64 / 8],
            m![I % ({ F<I, R, U> }) / 64, I % 64 / 4],
            m![I % 4],
        >(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit_view(product.view_mut());
}

/// Stores `product` as tile `at` of `output`.
fn store<I: AxisName, R: AxisName, U: AxisName, Chips: M>(
    device: &mut Device,
    product: &Part<I, R, U, Chips>,
    output: &mut HbmTensor<bf16, Chips, m![R, I]>,
    at: usize,
) {
    // SAFETY: the tiles split the rows in order.
    let rows = unsafe {
        output
            .view_mut()
            .reshape::<Chips, m![{ Ts<R, U> }, { T<R, U> }, I]>()
    };
    product.view().to_hbm_view(
        &mut device.tdma,
        rows.tile::<m![{ Ts<R, U> }], 1, m![{ Ts<R, U> } = 1 #{!} ({ Ts<R, U> }), { T<R, U> }, I]>(
            at,
        ),
    );
}

#[derive(Clone, Debug)]
struct KeptHalfPass<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for KeptHalfPass<In, I, R> {
    const NAME: Ident = Ident::new("SwiGluKeptHalfPass");
    const SIZE: usize = if Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2) {
        Passes::<In, GateUp<I>, R>::SIZE / 2
    } else {
        Passes::<In, GateUp<I>, R>::SIZE
    };
}

fn kept_product<In: AxisName, I: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    input: &KeptDm<bf16, In, GateUp<I>, R, Chips>,
) -> DmTensor<
    bf16,
    Chips,
    m![{ Symbol<RowBlock<R>> } / ({ Symbol<Half<R>> })],
    m![
        { Symbol<GateUp<I>> } % ({ Symbol<PassOutputs<In, GateUp<I>, R>> }) / ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }),
        { Symbol<GateUp<I>> } % ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }) / ({ Symbol<KeptOutputs<In, GateUp<I>, R>> }),
        { Symbol<RowBlock<R>> } % ({ Symbol<Half<R>> }) / 8
    ],
    m![
        { Symbol<KeptHalfPass<In, I, R>> },
        { Symbol<RowBlock<R>> } % 8,
        I % ({ Symbol<KeptOutputs<In, GateUp<I>, R>> })
    ],
> {
    type Np<In, I, R> = Symbol<PassOutputs<In, GateUp<I>, R>>;
    type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
    type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
    type B<R> = Symbol<RowBlock<R>>;
    type Hr<R> = Symbol<Half<R>>;
    type HalfKept<In, I, R> = m![
        { Symbol<GateUp<I>> } % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
        { Symbol<GateUp<I>> } % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
        { B<R> } % ({ Hr<R> }) / 8
    ];
    #[derive(Clone, Debug)]
    struct KeptTerm<In, I, R>(PhantomData<(In, I, R)>);
    impl<In: AxisName, I: AxisName, R: AxisName> AxisName for KeptTerm<In, I, R> {
        const NAME: Ident = Ident::new("SwiGluKeptTerm");
        const SIZE: usize = if Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2) {
            2
        } else {
            1
        };
    }
    type Kt<In, I, R> = Symbol<KeptTerm<In, I, R>>;
    type Khp<In, I, R> = Symbol<KeptHalfPass<In, I, R>>;
    type HalfElem<In, I, R> = m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> })];
    type HalfDm<In, I, R, Chips> =
        DmTensor<bf16, Chips, m![{ B<R> } / ({ Hr<R> })], HalfKept<In, I, R>, HalfElem<In, I, R>>;

    assert!(
        R::SIZE == RowBlock::<R>::SIZE,
        "DM SwiGLU operates on one row block"
    );
    assert!(
        Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2),
        "gate and up must split across equal whole passes"
    );
    assert!(
        I::SIZE.is_multiple_of(PassOutputs::<In, GateUp<I>, R>::SIZE),
        "pass outputs must divide intermediate width"
    );
    // SAFETY: `GateUp<I>` passes split evenly into `Term = 2` halves of `I` on identical slices.
    let paired = unsafe {
        input.view().reshape::<
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            m![{ Kt<In, I, R> }, { Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> })],
        >()
    };
    let gate = paired.tile::<m![{ Kt<In, I, R> }], 1, m![
        { Kt<In, I, R> } = 1 # ({ Kt<In, I, R> }),
        { Khp<In, I, R> },
        { B<R> } % 8,
        I % ({ Nr<In, I, R> })
    ]>(0);
    let up = paired.tile::<m![{ Kt<In, I, R> }], 1, m![
        { Kt<In, I, R> } = 1 # ({ Kt<In, I, R> }),
        { Khp<In, I, R> },
        { B<R> } % 8,
        I % ({ Nr<In, I, R> })
    ]>(1);
    type SafeHalfDm<In, I, R, Chips> = DmTensor<
        bf16,
        Chips,
        m![{ B<R> } / ({ Hr<R> })],
        HalfKept<In, I, R>,
        m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> })],
    >;
    let mut up_buf: SafeHalfDm<In, I, R, Chips> = DmTensor::new();
    up.to_dm_view(&mut device.tdma, up_buf.view_mut());
    let activated: SafeHalfDm<In, I, R, Chips> = device
        .main
        .begin(gate)
        .fetch::<m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_silu()
        .vector_widen_concat::<
            m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    let product: SafeHalfDm<In, I, R, Chips> = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
        .fetch::<
            m![{ Khp<In, I, R> }, { B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Khp<In, I, R> }, { B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_init()
        .vector_zip::<
            Term,
            m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![{ Khp<In, I, R> }, { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    // SAFETY: `Passes` is even when `kept_product` is called, so `Khp == I / Np`.
    unsafe { product.reshape() }
}

#[derive(Clone, Debug)]
struct SinglePassTerm<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for SinglePassTerm<In, I, R> {
    const NAME: Ident = Ident::new("SwiGluSinglePassTerm");
    const SIZE: usize = {
        let groups = PassOutputs::<In, GateUp<I>, R>::SIZE / SliceOutputs::<In, GateUp<I>, R>::SIZE;
        if groups.is_multiple_of(2) { 2 } else { 1 }
    };
}

#[derive(Clone, Debug)]
struct SinglePassHalf<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for SinglePassHalf<In, I, R> {
    const NAME: Ident = Ident::new("SwiGluSinglePassHalf");
    const SIZE: usize = {
        let groups = PassOutputs::<In, GateUp<I>, R>::SIZE / SliceOutputs::<In, GateUp<I>, R>::SIZE;
        groups / SinglePassTerm::<In, I, R>::SIZE
    };
}

#[derive(Clone, Debug)]
struct SinglePassKept<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for SinglePassKept<In, I, R> {
    const NAME: Ident = Ident::new("SwiGluSinglePassKept");
    const SIZE: usize = {
        let slots = SinglePassHalf::<In, I, R>::SIZE
            * (SliceOutputs::<In, GateUp<I>, R>::SIZE / KeptOutputs::<In, GateUp<I>, R>::SIZE);
        if I::SIZE.is_multiple_of(slots) {
            I::SIZE / slots
        } else {
            1
        }
    };
}

fn single_pass_product<In: AxisName, I: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    input: &KeptDm<bf16, In, GateUp<I>, R, Chips>,
) -> DmTensor<
    bf16,
    Chips,
    m![{ Symbol<RowBlock<R>> } / ({ Symbol<Half<R>> })],
    m![
        { Symbol<SinglePassTerm<In, I, R>> } = 1 # ({ Symbol<SinglePassTerm<In, I, R>> }),
        { Symbol<SinglePassHalf<In, I, R>> },
        { Symbol<GateUp<I>> } % ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }) / ({ Symbol<KeptOutputs<In, GateUp<I>, R>> }),
        { Symbol<RowBlock<R>> } % ({ Symbol<Half<R>> }) / 8
    ],
    m![
        { Symbol<RowBlocks<R>> },
        { Symbol<Passes<In, GateUp<I>, R>> },
        { Symbol<RowBlock<R>> } % 8,
        { Symbol<GateUp<I>> } % ({ Symbol<KeptOutputs<In, GateUp<I>, R>> })
    ],
> {
    type Spt<In, I, R> = Symbol<SinglePassTerm<In, I, R>>;
    type Sph<In, I, R> = Symbol<SinglePassHalf<In, I, R>>;
    type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
    type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
    type Ps<In, I, R> = Symbol<Passes<In, GateUp<I>, R>>;
    type Rbs<R> = Symbol<RowBlocks<R>>;
    type B<R> = Symbol<RowBlock<R>>;
    type Hr<R> = Symbol<Half<R>>;
    type HalfSlice<In, I, R> = m![
        { Spt<In, I, R> } = 1 # ({ Spt<In, I, R> }),
        { Sph<In, I, R> },
        { Symbol<GateUp<I>> } % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
        { B<R> } % ({ Hr<R> }) / 8
    ];
    type HalfElem<In, I, R> = m![
        { Rbs<R> },
        { Ps<In, I, R> },
        { B<R> } % 8,
        { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
    ];
    type HalfDm<In, I, R, Chips> =
        DmTensor<bf16, Chips, m![{ B<R> } / ({ Hr<R> })], HalfSlice<In, I, R>, HalfElem<In, I, R>>;

    assert!(
        R::SIZE == RowBlock::<R>::SIZE,
        "DM SwiGLU operates on one row block"
    );
    assert!(
        Passes::<In, GateUp<I>, R>::SIZE == 1
            && PassOutputs::<In, GateUp<I>, R>::SIZE == 2 * I::SIZE
            && I::SIZE.is_multiple_of(SliceOutputs::<In, GateUp<I>, R>::SIZE),
        "single-pass GateUp must split evenly into two slice halves of I"
    );
    // SAFETY: single-pass `GateUp<I>` splits output groups into `Term = 2` halves of `I`.
    let paired = unsafe {
        input
            .view()
            .reshape::<Chips, m![{ B<R> } / ({ Hr<R> })], m![
                { Spt<In, I, R> },
                { Sph<In, I, R> },
                { Symbol<GateUp<I>> } % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                { B<R> } % ({ Hr<R> }) / 8
            ], HalfElem<In, I, R>>()
    };
    let gate = paired.slice_tile::<m![{ Spt<In, I, R> }], 1, HalfSlice<In, I, R>>(0);
    let up = paired.slice_tile::<m![{ Spt<In, I, R> }], 1, HalfSlice<In, I, R>>(1);
    let mut up_buf: HalfDm<In, I, R, Chips> = DmTensor::new();
    up.to_dm_view(&mut device.tdma, up_buf.view_mut());
    let activated: HalfDm<In, I, R, Chips> = device
        .main
        .begin(gate)
        .fetch::<
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 8],
            m![{ Symbol<GateUp<I>> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 8],
            m![{ Symbol<GateUp<I>> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 4],
            m![{ Symbol<GateUp<I>> } % 4],
        >()
        .vector_silu()
        .vector_widen_concat::<
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 8],
            m![{ Symbol<GateUp<I>> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ Symbol<GateUp<I>> } % 8 # 16]>()
        .commit_trim::<m![{ Symbol<GateUp<I>> } % 8]>()
        .commit();
    device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
        .fetch::<
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, Term, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 8],
            m![{ Symbol<GateUp<I>> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, Term, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 8],
            m![{ Symbol<GateUp<I>> } % 8],
        >()
        .vector_init()
        .vector_zip::<
            Term,
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 8],
            m![{ Rbs<R> }, { Ps<In, I, R> }, { B<R> } % 8, { Symbol<GateUp<I>> } % ({ Nr<In, I, R> }) / 4],
            m![{ Symbol<GateUp<I>> } % 4],
        >(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .cast::<bf16, m![{ Symbol<GateUp<I>> } % 8 # 16]>()
        .commit_trim::<m![{ Symbol<GateUp<I>> } % 8]>()
        .commit()
}

fn prefix_swiglu<I: AxisName, R: AxisName, Chips: M, const N: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
) -> HbmTensor<bf16, Chips, m![R, I]> {
    #[derive(Clone, Debug)]
    struct SwiGluPrefix<const K: usize>;
    impl<const K: usize> AxisName for SwiGluPrefix<K> {
        const NAME: Ident = Ident::new("SwiGluPrefix");
        const SIZE: usize = K;
    }
    type Pr<const K: usize> = Symbol<SwiGluPrefix<K>>;
    type PartDm<I, Chips, const K: usize> =
        DmTensor<bf16, Chips, m![1 # 2], m![{ Pr<K> } # 64, I / (I / 2) # 4], m![I % (I / 2)]>;

    // SAFETY: `GateUp<I>` holds `Term = 2` halves of `I`; `Pr # R` selects the first `N` rows.
    let paired = unsafe { input.view().reshape::<Chips, m![{ Pr<N> } # R, Term, I]>() };
    let mut gate: PartDm<I, Chips, N> = DmTensor::new();
    let mut up: PartDm<I, Chips, N> = DmTensor::new();
    paired
        .tile::<m![Term], 1, m![{ Pr<N> } # R, Term = 1 # 2, I]>(0)
        .to_dm_view(&mut device.tdma, gate.view_mut());
    paired
        .tile::<m![Term], 1, m![{ Pr<N> } # R, Term = 1 # 2, I]>(1)
        .to_dm_view(&mut device.tdma, up.view_mut());
    let activated: PartDm<I, Chips, N> = device
        .main
        .begin(gate.view())
        .fetch::<m![I % (I / 2) / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![I % (I / 2) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![I % (I / 2) / 4], m![I % 4]>()
        .vector_silu()
        .vector_widen_concat::<m![I % (I / 2) / 8], m![I % 8]>()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    let product: PartDm<I, Chips, N> = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up.view())
        .fetch::<m![I % (I / 2) / 8, Term], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![I % (I / 2) / 8, Term], m![I % 8]>()
        .vector_init()
        .vector_zip::<Term, m![I % (I / 2) / 8], m![I % (I / 2) / 4], m![I % 4]>(FpBinaryOp::MulF(
            FpMulAlu::Mul0,
        ))
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    let mut output: HbmTensor<bf16, Chips, m![R, I]> = HbmTensor::new();
    // SAFETY: padded outer `R` targets the first `N` contiguous output rows.
    let dst = unsafe { output.view_mut().reshape::<Chips, m![{ Pr<N> } # R, I]>() };
    product.view().to_hbm_view(&mut device.tdma, dst);
    output
}
