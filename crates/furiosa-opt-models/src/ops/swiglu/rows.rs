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
    QuantizedRows, RowBlock, RowBlocks, RowDm, SliceOutputs,
    grouped::{C0InDm, C0KeptDm, C0RowGroupsPad, C0Rows, PeOutGroups, PeOutGroupsPad, PeOutputs},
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
        let unit = if features.is_multiple_of(128) { 128 } else { 64 };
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
        type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
        type B<R> = Symbol<RowBlock<R>>;
        type Hr<R> = Symbol<Half<R>>;
        type HalfSlice<In, I, R> = m![
            Term = 1 # 2,
            I / ({ Ns<In, I, R> }),
            I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
            { B<R> } % ({ Hr<R> }) / 8
        ];
        type HalfDm<In, I, R, Chips> = DmTensor<
            bf16,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfSlice<In, I, R>,
            m![{ B<R> } % 8, I % ({ Nr<In, I, R> })],
        >;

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

        // SAFETY: single-pass `GateUp<I>` splits output groups into `Term = 2` halves of `I`.
        let paired = unsafe {
            input
                .view()
                .reshape::<Chips, m![{ B<R> } / ({ Hr<R> })], m![
                    Term,
                    I / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    { B<R> } % ({ Hr<R> }) / 8
                ], m![{ B<R> } % 8, I % ({ Nr<In, I, R> })]>()
        };
        let gate = paired.slice_tile::<m![Term], 1, HalfSlice<In, I, R>>(0);
        let up = paired.slice_tile::<m![Term], 1, HalfSlice<In, I, R>>(1);
        let mut up_buf: HalfDm<In, I, R, Chips> = DmTensor::new();
        up.to_dm_view(&mut device.tdma, up_buf.view_mut());
        let activated: HalfDm<In, I, R, Chips> = device
            .main
            .begin(gate)
            .fetch::<m![{ B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ B<R> } % 8, I % ({ Nr<In, I, R> }) / 4], m![I % 4]>()
            .vector_silu()
            .vector_widen_concat::<m![{ B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        let product: HalfDm<In, I, R, Chips> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
            .fetch::<m![{ B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
            .vector_init()
            .vector_zip::<
                Term,
                m![{ B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                m![{ B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                m![I % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit();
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
        product
            .view()
            .to_dm_view(&mut device.tdma, staged.view_mut());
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
            self.forward(device, input)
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

impl<'x, In: AxisName, I: AxisName, R: AxisName, const K: usize, Chips: M>
    Op<&'x KeptDm<bf16, In, GateUp<I>, R, Chips>> for Quantized<SwiGlu, K>
{
    type Output = QuantizedRows<R, I, K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x KeptDm<bf16, In, GateUp<I>, R, Chips>,
    ) -> Self::Output {
        type Np<In, I, R> = Symbol<PassOutputs<In, GateUp<I>, R>>;
        type Ns<In, I, R> = Symbol<SliceOutputs<In, GateUp<I>, R>>;
        type Nr<In, I, R> = Symbol<KeptOutputs<In, GateUp<I>, R>>;
        type Bs<R> = Symbol<RowBlocks<R>>;
        type B<R> = Symbol<RowBlock<R>>;
        type Hr<R> = Symbol<Half<R>>;
        type Fc<In, I, R> = Symbol<GateFeatCopy<In, I, R>>;
        type Sr<In, I, R> = Symbol<KeptStageRows<In, I, R>>;
        type Kc<I, const K: usize> = Symbol<KChunk<I, K>>;
        type HalfKept<In, I, R> = m![
            I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
            I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
            { B<R> } % ({ Hr<R> }) / 8
        ];
        type HalfElem<In, I, R> = m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> })];

        const {
            assert!(Half::<R>::SIZE == 128);
            assert!(R::SIZE.is_multiple_of(RowBlock::<R>::SIZE));
            assert!(Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2));
            assert!(I::SIZE.is_multiple_of(PassOutputs::<In, GateUp<I>, R>::SIZE));
            assert!(KChunk::<I, K>::SIZE == KeptOutputs::<In, GateUp<I>, R>::SIZE);
            assert!(Half::<R>::SIZE.is_multiple_of(KeptStageRows::<In, I, R>::SIZE));
        }

        let blocks = <Bs<R> as M>::SIZE;
        let mut codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, I / ({ Kc<I, K> }), R % 128, I % ({ Kc<I, K> })],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

        let start_block = |device: &mut Device, block: usize| {
            // SAFETY: each block's `GateUp<I>` passes split evenly into `Term = 2` halves of `I`.
            let paired = unsafe {
                input
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![
                        { Bs<R> } = 1 # ({ Bs<R> }),
                        { Symbol<GateUp<I>> } / ({ Np<In, I, R> }),
                        { B<R> } % 8,
                        { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                    ]>(block)
                    .reshape::<Chips, m![{ B<R> } / ({ Hr<R> })], HalfKept<In, I, R>, m![
                        { Bs<R> } = 1 # ({ Bs<R> }),
                        Term,
                        I / ({ Np<In, I, R> }),
                        { B<R> } % 8,
                        I % ({ Nr<In, I, R> })
                    ]>()
            };
            let gate = paired.tile::<m![Term], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                Term = 1 # 2,
                I / ({ Np<In, I, R> }),
                { B<R> } % 8,
                I % ({ Nr<In, I, R> })
            ]>(0);
            let up = paired.tile::<m![Term], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                Term = 1 # 2,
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
                .fetch::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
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

        let finish_block = |device: &mut Device,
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
        >| {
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
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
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
                .fetch::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .collect::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                .vector_narrow_split::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                    m![I % 4],
                >()
                .vector_intra_slice_reduce::<I, m![{ B<R> } % 8], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_fp_div(448.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                .vector_final()
                .transpose::<m![{ B<R> } % 8 / 2], m![{ B<R> } % 2 # 8]>()
                .commit_trim::<m![{ B<R> } % 2]>()
                .commit();
            let local_max_inner: DmTensor<
                f32,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                m![
                    { B<R> } % ({ Hr<R> }) / 8,
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
                ],
                m![{ B<R> } % 8],
            > = local_max.to_dm(&mut device.tdma);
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
                .vector_inter_slice_reduce::<
                    m![{ B<R> } % ({ Hr<R> }) / 8, { Fc<In, I, R> }],
                    m![1],
                >(InterSliceReduceOpF32::Max)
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
                        I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                        I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
                    ], m![{ B<R> } % 8]>()
            }
            .to_dm_view(&mut device.tdma, scales_dm.view_mut());
            let scales_vrf: VrfTensor<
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
                .fetch::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .collect::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 4],
                    m![I % 4],
                >()
                .vector_fp_div(&scales_vrf)
                .vector_widen_concat::<
                    m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8],
                    m![I % 8],
                >()
                .vector_final()
                .cast::<f8e4m3, m![I % 8 # 32]>()
                .commit_trim::<m![I % 8]>()
                .commit();
            (prod_f8, reduced_inner)
        };

        let mut store_block = |device: &mut Device,
                               block: usize,
                               prod_f8: DmTensor<
            f8e4m3,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            HalfElem<In, I, R>,
        >,
                               reduced_inner: DmTensor<
            f32,
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            m![{ B<R> } % ({ Hr<R> }) / 8, { Fc<In, I, R> }],
            m![{ B<R> } % 8],
        >| {
            let staged: DmTensor<
                f8e4m3,
                Chips,
                m![{ B<R> } / ({ Hr<R> })],
                m![
                    I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                    I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                    I / ({ Np<In, I, R> }),
                    { B<R> } % ({ Hr<R> }) / ({ Sr<In, I, R> })
                ],
                m![{ B<R> } % ({ Sr<In, I, R> }), I % ({ Nr<In, I, R> })],
            > = prod_f8.to_dm(&mut device.tdma);
            // SAFETY: `R / 128 == [Bs, B / Hr]` and `I / KChunk == [I / Np, I % Np / Ns, I % Ns / Nr]`.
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
            }
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                I / ({ Np<In, I, R> }),
                I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Nr<In, I, R> })
            ]>(block);
            staged.view().to_hbm_view(&mut device.tdma, codes_dst);
            // SAFETY: `R == [Bs, B]`.
            let scales_dst = unsafe {
                scales
                    .view_mut()
                    .reshape::<Chips, m![{ Bs<R> }, { B<R> }]>()
            }
            .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }]>(block);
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
            scales_burst
                .view()
                .to_hbm_view(&mut device.tdma, scales_dst);
        };

        let (act0, up0) = start_block(device, 0);
        let (mut prev_f8, mut prev_sc) = finish_block(device, act0, up0);
        #[unroll]
        for block in 1..blocks {
            let (act_b, up_b) = start_block(device, block);
            store_block(device, block - 1, prev_f8, prev_sc);
            (prev_f8, prev_sc) = finish_block(device, act_b, up_b);
        }
        store_block(device, blocks - 1, prev_f8, prev_sc);
        QuantizedRows { codes, scales }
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

fn kept_product<In: AxisName, I: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    input: &KeptDm<bf16, In, GateUp<I>, R, Chips>,
) -> DmTensor<
    bf16,
    Chips,
    m![{ Symbol<RowBlock<R>> } / ({ Symbol<Half<R>> })],
    m![
        I % ({ Symbol<PassOutputs<In, GateUp<I>, R>> }) / ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }),
        I % ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }) / ({ Symbol<KeptOutputs<In, GateUp<I>, R>> }),
        { Symbol<RowBlock<R>> } % ({ Symbol<Half<R>> }) / 8
    ],
    m![
        I / ({ Symbol<PassOutputs<In, GateUp<I>, R>> }),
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
        I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
        I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
        { B<R> } % ({ Hr<R> }) / 8
    ];
    type HalfElem<In, I, R> = m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> })];
    type HalfDm<In, I, R, Chips> =
        DmTensor<bf16, Chips, m![{ B<R> } / ({ Hr<R> })], HalfKept<In, I, R>, HalfElem<In, I, R>>;

    const {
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
    }
    // SAFETY: `GateUp<I>` passes split evenly into `Term = 2` halves of `I` on identical slices.
    let paired = unsafe {
        input.view().reshape::<
            Chips,
            m![{ B<R> } / ({ Hr<R> })],
            HalfKept<In, I, R>,
            m![Term, I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> })],
        >()
    };
    let gate = paired.tile::<
        m![Term],
        1,
        m![Term = 1 # 2, I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> })],
    >(0);
    let up = paired.tile::<
        m![Term],
        1,
        m![Term = 1 # 2, I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> })],
    >(1);
    let mut up_buf: HalfDm<In, I, R, Chips> = DmTensor::new();
    up.to_dm_view(&mut device.tdma, up_buf.view_mut());
    let activated: HalfDm<In, I, R, Chips> = device
        .main
        .begin(gate)
        .fetch::<m![I / ({ Np<In, I, R> }), { B<R> } % 8, I % ({ Nr<In, I, R> }) / 8], m![I % 8]>()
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
    device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_buf.view())
        .fetch::<
            m![I / ({ Np<In, I, R> }), { B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![I / ({ Np<In, I, R> }), { B<R> } % 8, Term, I % ({ Nr<In, I, R> }) / 8],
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
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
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
