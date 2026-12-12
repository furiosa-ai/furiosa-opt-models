//! Key-stationary multi-chip causal chunk attention over paged FP8 KV blocks (`1024`-row query
//! blocks over `2048`-key spans, emitting static FP8 `LocalHeadSpill`).

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::attention::full::paged::causal_chunk::{CausalChunkPages, ChunkTiles};
use crate::ops::attention::full::paged::gqa::items::{Items, ItemsShape, PagedItems, Records};
use crate::ops::linear::stationary::halves::LocalHeadSpill;
use crate::ops::linear::stationary::{
    NARROW16_LIMIT, NARROW32_LIMIT, NARROW64_LIMIT, NARROW128_LIMIT, Narrow16, Narrow32, Narrow64,
    Narrow128, PartInputs, Wide,
};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::{Module, Op};

axes![Keys = 2048, Queries = 1024, Term = 2];

const TILE_ROWS: usize = 128;
const SLICE_KEYS: usize = 64;
const KEY_SLICE_LEVELS: usize = 5;
const SPAN_BLOCKS: usize = Keys::SIZE / Queries::SIZE;
const CEILING: f32 = 2.5e30;
const LOWEST: u32 = 0xff7f_0000;

const ABSENT: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const CLEARED: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const SECOND_CLEARED: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);

#[derive(Clone, Debug)]
struct Channel<Head>(PhantomData<Head>);

impl<Head: AxisName> AxisName for Channel<Head> {
    const NAME: Ident = Ident::new("KeyStatChannel");
    const SIZE: usize = Head::SIZE + 16;
}

#[derive(Clone, Debug)]
struct QueryBlocks<All>(PhantomData<All>);

impl<All: AxisName> AxisName for QueryBlocks<All> {
    const NAME: Ident = Ident::new("KeyStatQueryBlocks");
    const SIZE: usize = {
        assert!(All::SIZE.is_multiple_of(Queries::SIZE));
        All::SIZE / Queries::SIZE
    };
}

#[derive(Clone, Debug)]
struct Spans2k<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Spans2k<W> {
    const NAME: Ident = Ident::new("KeyStatSpans");
    const SIZE: usize = {
        let keys = ChunkTiles::<W>::KEYS;
        assert!(keys.is_multiple_of(Keys::SIZE));
        keys / Keys::SIZE
    };
}

#[derive(Clone, Debug)]
struct AllSlots<W>(PhantomData<W>);

impl<W: AxisName> AxisName for AllSlots<W> {
    const NAME: Ident = Ident::new("KeyStatSlots");
    const SIZE: usize = ChunkTiles::<W>::KEYS;
}

type Cluster<KvHeads> = m![KvHeads / 2];
type Slices = m![Queries / { TILE_ROWS }, Keys / { SLICE_KEYS }];
type Row = m![Queries % 16];
type RowPair = m![Queries % 16 / 2];
type RowGroup = m![Queries % { TILE_ROWS } / 16];
type QuerySlices<Groups> = m![Queries / { TILE_ROWS }, { RowGroup }, Groups];
type Ch<Head> = m![{ Symbol<Channel<Head>> }];
type QB<All> = m![{ Symbol<QueryBlocks<All>> }];
type RawElement<KvHeads, Head> = m![
    Keys % { SLICE_KEYS } / Block,
    Block,
    KeyValue,
    KvHeads % 2,
    Head
];

type Landed<Chips, KvHeads, Head> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    m![8, Keys / { SLICE_KEYS }],
    RawElement<KvHeads, Head>,
>;
type Key<Chips, KvHeads, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Slices, m![KvHeads % 2, Keys % { SLICE_KEYS }, Head]>;
type Transposed<Chips, KvHeads, Head> =
    DmTensor<f8e4m3, Chips, Cluster<KvHeads>, Slices, m![KvHeads % 2, Head, Keys % { SLICE_KEYS }]>;
type Value<Chips, KvHeads, Head> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![KvHeads % 2, { Ch<Head> }, Keys % { SLICE_KEYS }],
>;
type KeyRegister<Chips, KvHeads, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Keys % 8],
    m![
        Keys % { SLICE_KEYS } / 16,
        Head / 16,
        Keys % 16 / 8,
        Head % 16
    ],
>;
type ValueRegister<Chips, KvHeads, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![{ Ch<Head> } % 8],
    m![{ Ch<Head> } / 16, Keys % { SLICE_KEYS } / 16, { Ch<Head> } % 16 / 8, Keys % 16],
>;
type SampleRegister<Chips, KvHeads, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Keys % 8],
    m![Head / 16, Keys % 16 / 8, Head % 16],
>;
type Sample<Chips, KvHeads, Groups> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Slices, m![Groups, Queries % { TILE_ROWS }, Keys % 16]>;
type Query<Chips, KvHeads, Groups, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![{ Row }, Head]>;
type Scores<Chips, KvHeads, Groups> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Groups, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
>;
type ExcessI32<Chips, KvHeads> = DmTensor<
    i32,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
>;
type Tags<Chips, KvHeads> = VrfTensor<
    i4,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
>;
type Peak<Chips, KvHeads, Groups> =
    DmTensor<f32, Chips, Cluster<KvHeads>, Slices, m![Groups, Queries % { TILE_ROWS }, 1 # 2]>;
type Top<Chips, KvHeads> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 2]>;
type Base<Chips, KvHeads, Groups> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, Slices, m![Groups, Queries % { TILE_ROWS }, 1 # 2]>;
type KeyPos<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>;
type RowPos<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }]>;
type Weights<Chips, KvHeads, Groups> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![
        KvHeads % 2,
        Groups,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ],
>;
type Operand<Chips, KvHeads, Groups> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![KvHeads % 2, { Row }, 1 # 8]>;
type Output<Chips, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    QuerySlices<Groups>,
    m![KvHeads % 2, { Row }, { Ch<Head> }],
>;
type Products<Chips, All, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    QuerySlices<Groups>,
    m![{ QB<All> }, KvHeads % 2, { Row }, { Ch<Head> }],
>;
type Bases<Chips, All, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![{ QB<All> }, KvHeads % 2, Groups, Queries % { TILE_ROWS }, 1 # 2],
>;

type Masked<'l, Chips, KvHeads> = VectorTensor<
    'l,
    { Tu::Main },
    stage::Narrow,
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 4],
    m![Keys % 4],
    Fresh,
    { stage::VeOrder::IntraFirst },
    stage::Standalone,
    { stage::Way::Way4 },
>;

/// Key-stationary static FP8 causal chunk attention emitting contiguous `LocalHeadSpill`.
#[derive(DeviceSend)]
pub struct KeyStationaryCausalSpill<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
>(PhantomData<fn() -> (KvHeads, Groups, Head, Q, Out)>);

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
> Default for KeyStationaryCausalSpill<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![All, QueriesW]>,
        &Blocks<KvHeads, Head, f8e4m3, Chips>,
        &CausalChunkPages<W, Chips>,
    )> for KeyStationaryCausalSpill<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
}

impl<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &CausalChunkPages<W, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for KeyStationaryCausalSpill<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
    type Output = LocalHeadSpill<Q, QueriesW, Out, All, Chips>;

    fn forward(
        &self,
        context: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, pool, pages): (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &CausalChunkPages<W, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Pdma),
                "KeyStationaryCausalSpill executes on Main or Pdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Pdma),
                "KeyStationaryCausalSpill requires Transfer::Noop, Transfer::Tdma, or Transfer::Pdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "KeyStationaryCausalSpill requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut out: LocalHeadSpill<Q, QueriesW, Out, All, Chips> = HbmTensor::new();
        attend_key_stationary_into::<
            Chips,
            All,
            QueriesW,
            KvHeads,
            Groups,
            Head,
            Q,
            Out,
            W,
            SCALE,
            INV_SCALE,
        >(context, (query, pool, pages), &mut out);
        out
    }
}

impl<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &CausalChunkPages<W, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for KeyStationaryCausalSpill<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
    type Output = LocalHeadSpill<Q, QueriesW, Out, All, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        context: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &CausalChunkPages<W, Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            context,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(DeviceSend)]
pub struct HybridPagedAttend<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
> {
    pub items: PagedItems<KvHeads, Groups, Head, SCALE>,
    marker: PhantomData<fn() -> (Q, Out)>,
}

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
> Default for HybridPagedAttend<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
    fn default() -> Self {
        Self {
            items: PagedItems::default(),
            marker: PhantomData,
        }
    }
}

impl<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    Waves: AxisName,
    Time: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![All, QueriesW]>,
        &Blocks<KvHeads, Head, f8e4m3, Chips>,
        &Items<KvHeads, Groups, Head, Waves, Chips, Time, f8e4m3>,
        &ItemsShape<<f8e4m3 as Records>::Shape>,
        &CausalChunkPages<W, Chips>,
        usize,
    )> for HybridPagedAttend<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
}

impl<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    Waves: AxisName,
    Time: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, f8e4m3>,
            &ItemsShape<<f8e4m3 as Records>::Shape>,
            &CausalChunkPages<W, Chips>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for HybridPagedAttend<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
    type Output = LocalHeadSpill<Q, QueriesW, Out, All, Chips>;

    fn forward(
        &self,
        context: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, pool, items, shape, pages, live): (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, f8e4m3>,
            &ItemsShape<<f8e4m3 as Records>::Shape>,
            &CausalChunkPages<W, Chips>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Pdma),
                "HybridPagedAttend executes on Main or Pdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Pdma),
                "HybridPagedAttend requires Transfer::Noop, Transfer::Tdma, or Transfer::Pdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HybridPagedAttend requires Quant::Inherit or Quant::Fp8"
            );
            assert!(All::SIZE.is_multiple_of(Wide::SIZE));
            assert!(QueriesW::SIZE.is_multiple_of(PartInputs::<Q, Out>::SIZE));
            assert!((QueriesW::SIZE / PartInputs::<Q, Out>::SIZE) * 8 == crate::specialize::SLICES);
        }
        let inv_scale = const { f32::from_bits(INV_SCALE as u32) };
        let mut out: LocalHeadSpill<Q, QueriesW, Out, All, Chips> = HbmTensor::new();
        let causal_rows = pages.rows.extent::<m![All]>();
        if causal_rows > 0 {
            attend_key_stationary_into::<
                Chips,
                All,
                QueriesW,
                KvHeads,
                Groups,
                Head,
                Q,
                Out,
                W,
                SCALE,
                INV_SCALE,
            >(context, (query, pool, pages), &mut out);
        } else {
            // SAFETY: leading `Wide` rows of `All` share identical row-major `[Wide, QueriesW]` layout.
            let q_pad: HbmTensor<bf16, Chips, m![Wide # All, QueriesW]> = unsafe {
                query
                    .view()
                    .reshape::<Chips, m![Wide # All, QueriesW]>()
                    .alias()
            };
            // SAFETY: drops only rows beyond `Wide` (`live <= Wide` for paged decode items).
            let q_narrow: HbmTensor<bf16, Chips, m![Wide, QueriesW]> =
                unsafe { q_pad.view().alias() };
            let attended = Op::forward(&self.items, context, (&q_narrow, pool, items, shape));
            if live <= NARROW16_LIMIT {
                quantize_narrow_to_head_spill::<Chips, All, QueriesW, Q, Out, Narrow16>(
                    context, &attended, inv_scale, &mut out,
                );
            } else if live <= NARROW64_LIMIT {
                if live <= NARROW32_LIMIT {
                    quantize_narrow_to_head_spill::<Chips, All, QueriesW, Q, Out, Narrow32>(
                        context, &attended, inv_scale, &mut out,
                    );
                } else {
                    quantize_tile_to_head_spill::<Chips, All, QueriesW, Q, Out, Narrow64>(
                        context, &attended, inv_scale, &mut out,
                    );
                }
            } else if live <= NARROW128_LIMIT {
                quantize_tile_to_head_spill::<Chips, All, QueriesW, Q, Out, Narrow128>(
                    context, &attended, inv_scale, &mut out,
                );
            } else {
                quantize_tile_to_head_spill::<Chips, All, QueriesW, Q, Out, Wide>(
                    context, &attended, inv_scale, &mut out,
                );
            }
        }
        out
    }
}

impl<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    Waves: AxisName,
    Time: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, f8e4m3>,
            &ItemsShape<<f8e4m3 as Records>::Shape>,
            &CausalChunkPages<W, Chips>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for HybridPagedAttend<KvHeads, Groups, Head, Q, Out, SCALE, INV_SCALE>
{
    type Output = LocalHeadSpill<Q, QueriesW, Out, All, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        context: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, f8e4m3, Chips>,
            &Items<KvHeads, Groups, Head, Waves, Chips, Time, f8e4m3>,
            &ItemsShape<<f8e4m3 as Records>::Shape>,
            &CausalChunkPages<W, Chips>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            context,
            <Method<{ Context::Pdma }, { Transfer::Pdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

fn quantize_narrow_to_head_spill<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    Q: AxisName,
    Out: AxisName,
    Tile: AxisName,
>(
    context: &mut Device,
    attended: &HbmTensor<bf16, Chips, m![Wide, QueriesW]>,
    inv_scale: f32,
    out: &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
) {
    type Ch<Q, Out> = Symbol<PartInputs<Q, Out>>;
    type QParts<QueriesW, Q, Out> = m![QueriesW / ({ Ch<Q, Out> })];
    // SAFETY: `Wide == (Wide / Tile) * Tile`, preserving row-major order.
    let src = unsafe {
        attended
            .view()
            .reshape::<Chips, m![Wide / Tile, Tile, QueriesW]>()
    }
    .tile::<m![Wide / Tile], 1, m![Wide / Tile = 1 # (Wide / Tile), Tile, QueriesW]>(0);
    let dm_in: DmTensor<
        bf16,
        Chips,
        m![Tile / (Tile / 2)],
        m![Tile % (Tile / 2) / 4 # 8, { QParts<QueriesW, Q, Out> }],
        m![Tile % 4, QueriesW % ({ Ch<Q, Out> })],
    > = src.to_dm(&mut context.tdma);
    let dm_out: DmTensor<
        f8e4m3,
        Chips,
        m![Tile / (Tile / 2)],
        m![Tile % (Tile / 2) / 4 # 8, { QParts<QueriesW, Q, Out> }],
        m![Tile % 4, QueriesW % ({ Ch<Q, Out> })],
    > = context
        .main
        .begin(dm_in.view())
        .fetch::<m![Tile % 4, QueriesW % ({ Ch<Q, Out> }) / 8], m![QueriesW % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Tile % 4, QueriesW % ({ Ch<Q, Out> }) / 8], m![QueriesW % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tile % 4, QueriesW % ({ Ch<Q, Out> }) / 4], m![QueriesW % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_scale)
        .vector_widen_concat::<m![Tile % 4, QueriesW % ({ Ch<Q, Out> }) / 8], m![QueriesW % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![QueriesW % 8 # 32]>()
        .commit_trim::<m![QueriesW % 8]>()
        .commit();
    // SAFETY: leading `Tile` rows of fill 0 match `[All/Wide, QParts, Wide/Tile, Tile, Ch]`.
    let dst = unsafe {
        out.view_mut().reshape::<Chips, m![
            All / Wide,
            { QParts<QueriesW, Q, Out> },
            Wide / Tile,
            Tile,
            QueriesW % ({ Ch<Q, Out> })
        ]>()
    }
    .tile::<m![All / Wide], 1, m![
        All / Wide = 1 #{!} (All / Wide),
        { QParts<QueriesW, Q, Out> },
        Wide / Tile,
        Tile,
        QueriesW % ({ Ch<Q, Out> })
    ]>(0)
    .tile::<m![Wide / Tile], 1, m![
        All / Wide = 1 #{!} (All / Wide),
        { QParts<QueriesW, Q, Out> },
        Wide / Tile = 1 #{!} (Wide / Tile),
        Tile,
        QueriesW % ({ Ch<Q, Out> })
    ]>(0);
    dm_out.view().to_hbm_view(&mut context.tdma, dst);
}

fn quantize_tile_to_head_spill<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    Q: AxisName,
    Out: AxisName,
    Tile: AxisName,
>(
    context: &mut Device,
    attended: &HbmTensor<bf16, Chips, m![Wide, QueriesW]>,
    inv_scale: f32,
    out: &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
) {
    type Ch<Q, Out> = Symbol<PartInputs<Q, Out>>;
    type QParts<QueriesW, Q, Out> = m![QueriesW / ({ Ch<Q, Out> })];
    // SAFETY: `Wide == (Wide / Tile) * Tile`, preserving row-major order.
    let src = unsafe {
        attended
            .view()
            .reshape::<Chips, m![Wide / Tile, Tile, QueriesW]>()
    }
    .tile::<m![Wide / Tile], 1, m![Wide / Tile = 1 # (Wide / Tile), Tile, QueriesW]>(0);
    let dm_in: DmTensor<
        bf16,
        Chips,
        m![Tile / (Tile / 2)],
        m![Tile % (Tile / 2) / (Tile / 16), { QParts<QueriesW, Q, Out> }],
        m![Tile % (Tile / 16), QueriesW % ({ Ch<Q, Out> })],
    > = src.to_dm(&mut context.tdma);
    let dm_out: DmTensor<
        f8e4m3,
        Chips,
        m![Tile / (Tile / 2)],
        m![Tile % (Tile / 2) / (Tile / 16), { QParts<QueriesW, Q, Out> }],
        m![Tile % (Tile / 16), QueriesW % ({ Ch<Q, Out> })],
    > = context
        .main
        .begin(dm_in.view())
        .fetch::<m![Tile % (Tile / 16), QueriesW % ({ Ch<Q, Out> }) / 8], m![QueriesW % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Tile % (Tile / 16), QueriesW % ({ Ch<Q, Out> }) / 8], m![QueriesW % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Tile % (Tile / 16), QueriesW % ({ Ch<Q, Out> }) / 4],
            m![QueriesW % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_scale)
        .vector_widen_concat::<
            m![Tile % (Tile / 16), QueriesW % ({ Ch<Q, Out> }) / 8],
            m![QueriesW % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![QueriesW % 8 # 32]>()
        .commit_trim::<m![QueriesW % 8]>()
        .commit();
    // SAFETY: leading `Tile` rows of fill 0 match `[All/Wide, QParts, Wide/Tile, Tile, Ch]`.
    let dst = unsafe {
        out.view_mut().reshape::<Chips, m![
            All / Wide,
            { QParts<QueriesW, Q, Out> },
            Wide / Tile,
            Tile,
            QueriesW % ({ Ch<Q, Out> })
        ]>()
    }
    .tile::<m![All / Wide], 1, m![
        All / Wide = 1 #{!} (All / Wide),
        { QParts<QueriesW, Q, Out> },
        Wide / Tile,
        Tile,
        QueriesW % ({ Ch<Q, Out> })
    ]>(0)
    .tile::<m![Wide / Tile], 1, m![
        All / Wide = 1 #{!} (All / Wide),
        { QParts<QueriesW, Q, Out> },
        Wide / Tile = 1 #{!} (Wide / Tile),
        Tile,
        QueriesW % ({ Ch<Q, Out> })
    ]>(0);
    dm_out.view().to_hbm_view(&mut context.tdma, dst);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_key_stationary_into<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    W: AxisName,
    const SCALE: usize,
    const INV_SCALE: usize,
>(
    context: &mut Device,
    (query, pool, pages): (
        &HbmTensor<bf16, Chips, m![All, QueriesW]>,
        &Blocks<KvHeads, Head, f8e4m3, Chips>,
        &CausalChunkPages<W, Chips>,
    ),
    out: &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
) {
    const { assert!(KvHeads::SIZE.is_multiple_of(2)) };
    const { assert!(Groups::SIZE == 4) };
    const { assert!(Head::SIZE == 128) };
    const { assert!(All::SIZE.is_multiple_of(Queries::SIZE)) };
    const { assert!(QueriesW::SIZE == KvHeads::SIZE * Groups::SIZE * Head::SIZE) };
    let scale = f32::from_bits(SCALE as u32);
    let inv_scale = f32::from_bits(INV_SCALE as u32);

    // SAFETY: `QueriesW == KvHeads * Groups * Head`.
    let q_heads: HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]> = unsafe {
        query
            .view()
            .reshape::<Chips, m![All, KvHeads, Groups, Head]>()
            .alias()
    };

    let rows = pages.rows.extent::<m![All]>();
    let history = pages.history.extent::<m![{ Symbol<AllSlots<W>> }]>();

    for _ in 0..(1 - history.min(1)).min(1) {
        crate::ops::attention::full::paged::causal_chunk::attend_spill_into::<
            Chips,
            All,
            QueriesW,
            KvHeads,
            Groups,
            Head,
            Q,
            Out,
            W,
            f8e4m3,
            SCALE,
            INV_SCALE,
        >(context, (query, pool, pages), out);
    }

    for _ in 0..history.min(1) {
        let blocks = rows.div_ceil(Queries::SIZE).min(QueryBlocks::<All>::SIZE);
        let spans = (history + rows)
            .div_ceil(Keys::SIZE)
            .min(Spans2k::<W>::SIZE);
        let ahead = history.div_ceil(Queries::SIZE);

        let mut landed: Landed<Chips, KvHeads, Head> = DmTensor::new();
        land(context, (&pages.table, pool), 0, &mut landed);

        let mut keys_dm: Key<Chips, KvHeads, Head> = DmTensor::new();
        let mut values_dm: Value<Chips, KvHeads, Head> = DmTensor::new();
        values_dm
            .view_mut()
            .tile::<m![{ Ch<Head> }], 16, m![
                KvHeads % 2,
                { Ch<Head> } = 16 #{!} ({ Ch<Head> }),
                Keys % { SLICE_KEYS }
            ]>(Head::SIZE)
            .memset(const { bf16::from_f32(1.0) }, &mut context.sub);

        let mut bases: Bases<Chips, All, KvHeads, Groups> = DmTensor::new();
        let mut sums: Products<Chips, All, KvHeads, Groups, Head> = DmTensor::new();

        for span in 0..spans {
            let reach = span * SPAN_BLOCKS;
            let from = reach - reach.min(ahead);
            for at in 0..(blocks - from).min(QueryBlocks::<All>::SIZE) {
                let block = from + at;
                for _ in 0..(1 - at.min(1)).min(1) {
                    let transposed = transpose(context, &landed);
                    decode_keys(context, &landed, &mut keys_dm);
                    decode_values(context, &transposed, &mut values_dm);
                }
                let block_queries = [
                    load_query::<Chips, All, KvHeads, Groups, Head>(context, &q_heads, block, 0),
                    load_query::<Chips, All, KvHeads, Groups, Head>(context, &q_heads, block, 1),
                ];
                let next = ((1 - at.min(1)) * (spans - 1 - span).min(1)).min(1);
                for _ in 0..next {
                    land(context, (&pages.table, pool), span + 1, &mut landed);
                }

                let block_full = (history + block * Queries::SIZE) / Keys::SIZE;
                let whole = (block_full - span.min(block_full)).min(1);
                let later = span.min(1);
                let after = ((block + ahead) / SPAN_BLOCKS).min(spans - 1) - span;
                let base_pos = history + block * Queries::SIZE;
                let span_pos = span * Keys::SIZE;
                let row_off = base_pos - base_pos.min(span_pos);
                let key_off = span_pos - span_pos.min(base_pos);

                for _ in 0..((1 - later) * (1 - whole)).min(1) {
                    let key_pos: KeyPos<Chips, KvHeads> =
                        slot_window::<W, Chips, Keys>(&pages.slots, key_off - key_off % 2)
                            .to_dm(&mut context.tdma);
                    let row_pos: RowPos<Chips, KvHeads> =
                        slot_window::<W, Chips, Queries>(&pages.slots, row_off - row_off % 2)
                            .to_dm(&mut context.tdma);
                    attend_block::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out, false, false>(
                        context,
                        (scale, inv_scale),
                        (&keys_dm, &values_dm, &block_queries),
                        Some((&key_pos, &row_pos, key_off % 2, row_off % 2)),
                        (after, block),
                        (&mut bases, &mut sums, out),
                    );
                }
                for _ in 0..((1 - later) * whole).min(1) {
                    attend_sampled::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out>(
                        context,
                        (scale, inv_scale),
                        (&keys_dm, &values_dm, &block_queries),
                        (after, block),
                        (&mut bases, &mut sums, out),
                    );
                }
                for _ in 0..(later * (1 - whole)).min(1) {
                    let key_pos: KeyPos<Chips, KvHeads> =
                        slot_window::<W, Chips, Keys>(&pages.slots, key_off - key_off % 2)
                            .to_dm(&mut context.tdma);
                    let row_pos: RowPos<Chips, KvHeads> =
                        slot_window::<W, Chips, Queries>(&pages.slots, row_off - row_off % 2)
                            .to_dm(&mut context.tdma);
                    attend_block::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out, true, false>(
                        context,
                        (scale, inv_scale),
                        (&keys_dm, &values_dm, &block_queries),
                        Some((&key_pos, &row_pos, key_off % 2, row_off % 2)),
                        (after, block),
                        (&mut bases, &mut sums, out),
                    );
                }
                for _ in 0..(later * whole).min(1) {
                    attend_block::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out, true, true>(
                        context,
                        (scale, inv_scale),
                        (&keys_dm, &values_dm, &block_queries),
                        None,
                        (after, block),
                        (&mut bases, &mut sums, out),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_block<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    QueriesW: AxisName,
    Out: AxisName,
    const LATER: bool,
    const WHOLE: bool,
>(
    context: &mut Device,
    (scale, inv_scale): (f32, f32),
    (keys, values, queries): (
        &Key<Chips, KvHeads, Head>,
        &Value<Chips, KvHeads, Head>,
        &[Query<Chips, KvHeads, Groups, Head>; 2],
    ),
    masking: Option<(
        &KeyPos<Chips, KvHeads>,
        &RowPos<Chips, KvHeads>,
        usize,
        usize,
    )>,
    (after, block): (usize, usize),
    (bases, sums, out): (
        &mut Bases<Chips, All, KvHeads, Groups>,
        &mut Products<Chips, All, KvHeads, Groups, Head>,
        &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
    ),
) {
    let mut weights: Weights<Chips, KvHeads, Groups> = DmTensor::new();
    let mut product: Output<Chips, KvHeads, Groups, Head> = DmTensor::new();

    let key = key_register(context, (keys, 0));
    let base = if LATER {
        Some(first_peaks(context, bases, (block, 0)))
    } else {
        None
    };
    let value = value_register(context, (values, 0));
    let mut raw: Scores<Chips, KvHeads, Groups> = DmTensor::new();
    let mut zeros_opt = masking.as_ref().map(|_| {
        let mut z: ExcessI32<Chips, KvHeads> = DmTensor::new();
        z.view_mut().memset(0, &mut context.sub);
        z
    });
    if WHOLE {
        scores(
            context,
            scale,
            (&queries[0], &key),
            &base,
            head_mut(&mut weights, 0),
        );
    } else {
        scores(context, scale, (&queries[0], &key), &base, raw.view_mut());
    }
    drop(base);
    drop(key);

    let tags = masking.map(|(kp, rp, kp_par, rp_par)| {
        build_tags(context, kp, rp, kp_par, rp_par, zeros_opt.take().unwrap())
    });
    let key = key_register(context, (keys, 1));
    if !WHOLE {
        weigh_head::<Chips, All, KvHeads, Groups, LATER>(
            context,
            (&raw, &tags),
            (after, block, 0),
            bases,
            &mut weights,
        );
    }
    drop(raw);
    weighted(context, (&weights, 0), value, &mut product);

    let base = if LATER {
        Some(first_peaks(context, bases, (block, 1)))
    } else {
        None
    };
    let value = value_register(context, (values, 1));
    let mut raw: Scores<Chips, KvHeads, Groups> = DmTensor::new();
    if WHOLE {
        scores(
            context,
            scale,
            (&queries[1], &key),
            &base,
            head_mut(&mut weights, 1),
        );
    } else {
        scores(context, scale, (&queries[1], &key), &base, raw.view_mut());
    }
    drop(base);
    drop(key);
    if !WHOLE {
        weigh_head::<Chips, All, KvHeads, Groups, LATER>(
            context,
            (&raw, &tags),
            (after, block, 1),
            bases,
            &mut weights,
        );
    }
    drop(raw);
    drop(tags);
    weighted(context, (&weights, 1), value, &mut product);

    if LATER {
        add_or_finish::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out>(
            context,
            inv_scale,
            &product,
            (block, after),
            sums,
            out,
        );
    } else {
        first_or_finish::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out>(
            context,
            inv_scale,
            &product,
            (block, after),
            sums,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_sampled<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    QueriesW: AxisName,
    Out: AxisName,
>(
    context: &mut Device,
    (scale, inv_scale): (f32, f32),
    (keys, values, queries): (
        &Key<Chips, KvHeads, Head>,
        &Value<Chips, KvHeads, Head>,
        &[Query<Chips, KvHeads, Groups, Head>; 2],
    ),
    (after, block): (usize, usize),
    (bases, sums, out): (
        &mut Bases<Chips, All, KvHeads, Groups>,
        &mut Products<Chips, All, KvHeads, Groups, Head>,
        &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
    ),
) {
    let mut weights: Weights<Chips, KvHeads, Groups> = DmTensor::new();
    let mut product: Output<Chips, KvHeads, Groups, Head> = DmTensor::new();

    let (key, value, base) = sample_head(
        context,
        scale,
        (keys, values, &queries[0], 0),
        (after, block),
        bases,
    );
    scores(
        context,
        scale,
        (&queries[0], &key),
        &base,
        head_mut(&mut weights, 0),
    );
    drop(base);
    drop(key);
    weighted(context, (&weights, 0), value, &mut product);

    let (key, value, base) = sample_head(
        context,
        scale,
        (keys, values, &queries[1], 1),
        (after, block),
        bases,
    );
    scores(
        context,
        scale,
        (&queries[1], &key),
        &base,
        head_mut(&mut weights, 1),
    );
    drop(base);
    drop(key);
    weighted(context, (&weights, 1), value, &mut product);

    first_or_finish::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out>(
        context,
        inv_scale,
        &product,
        (block, after),
        sums,
        out,
    );
}

#[allow(clippy::type_complexity)]
fn sample_head<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    context: &mut Device,
    scale: f32,
    (keys, values, query, head): (
        &Key<Chips, KvHeads, Head>,
        &Value<Chips, KvHeads, Head>,
        &Query<Chips, KvHeads, Groups, Head>,
        usize,
    ),
    (after, block): (usize, usize),
    bases: &mut Bases<Chips, All, KvHeads, Groups>,
) -> (
    KeyRegister<Chips, KvHeads, Head>,
    ValueRegister<Chips, KvHeads, Head>,
    Option<Base<Chips, KvHeads, Groups>>,
) {
    let sample: SampleRegister<Chips, KvHeads, Head> = context
        .sub
        .begin(
            keys.view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(
                    head,
                )
                .tile::<m![Keys % { SLICE_KEYS } / 16], 1, m![
                    KvHeads % 2 = 1 # 2,
                    Keys % { SLICE_KEYS } / 16 = 1 # { SLICE_KEYS / 16 },
                    Keys % 16,
                    Head
                ]>(0),
        )
        .fetch::<m![Keys % 8, Head / 16, Keys % 16 / 8], m![Head % 16]>()
        .collect::<m![Keys % 8, Head / 16, Keys % 16 / 8], m![Head % 16]>()
        .to_trf();
    let raw = sample_scores(context, scale, (query, &sample));
    drop(sample);
    let value = value_register(context, (values, head));
    let key = key_register(context, (keys, head));
    let peak = peaks(context, raw.view());
    for _ in 0..after.min(1) {
        record_base(context, &peak, bases, (block, head));
    }
    let base: Base<Chips, KvHeads, Groups> = context
        .sub
        .begin(peak.view())
        .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .to_vrf();
    (key, value, Some(base))
}

fn weigh_head<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    const LATER: bool,
>(
    context: &mut Device,
    (raw, tags): (
        &Scores<Chips, KvHeads, Groups>,
        &Option<Tags<Chips, KvHeads>>,
    ),
    (after, block, head): (usize, usize, usize),
    bases: &mut Bases<Chips, All, KvHeads, Groups>,
    weights: &mut Weights<Chips, KvHeads, Groups>,
) {
    if LATER {
        if let Some(tags) = tags {
            clear(context, (raw, tags), (weights, head));
        }
    } else {
        let peak = visible_peaks(context, (raw, tags));
        exponents(context, (raw, tags, &peak), (weights, head));
        for _ in 0..after.min(1) {
            record_base(context, &peak, bases, (block, head));
        }
    }
}

fn first_or_finish<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    QueriesW: AxisName,
    Out: AxisName,
>(
    context: &mut Device,
    inv_scale: f32,
    product: &Output<Chips, KvHeads, Groups, Head>,
    (block, after): (usize, usize),
    sums: &mut Products<Chips, All, KvHeads, Groups, Head>,
    out: &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
) {
    for _ in 0..(1 - after.min(1)).min(1) {
        normalize_spill::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out>(
            context,
            inv_scale,
            product,
            (out, block),
        );
    }
    for _ in 0..after.min(1) {
        record_rows(context, product, sums, block);
    }
}

fn add_or_finish<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    QueriesW: AxisName,
    Out: AxisName,
>(
    context: &mut Device,
    inv_scale: f32,
    product: &Output<Chips, KvHeads, Groups, Head>,
    (block, after): (usize, usize),
    sums: &mut Products<Chips, All, KvHeads, Groups, Head>,
    out: &mut LocalHeadSpill<Q, QueriesW, Out, All, Chips>,
) {
    let earlier = earlier_rows(context, sums, block);
    let sum: Output<Chips, KvHeads, Groups, Head> = context
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(earlier.view(), product.view())
        .fetch::<m![KvHeads % 2, { Row }, Term, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
        .collect::<m![KvHeads % 2, { Row }, Term, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![KvHeads % 2, { Row }, { Ch<Head> } / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![{ Ch<Head> } % 8]>()
        .commit();
    for _ in 0..(1 - after.min(1)).min(1) {
        normalize_spill::<Chips, All, KvHeads, Groups, Head, Q, QueriesW, Out>(
            context,
            inv_scale,
            &sum,
            (out, block),
        );
    }
    for _ in 0..after.min(1) {
        record_rows(context, &sum, sums, block);
    }
}

fn slot_window<W: AxisName, Chips: M + 'static, X: AxisName>(
    slots: &HbmTensor<
        i32,
        Chips,
        m![{ Symbol<ChunkTiles<W>> }, { Symbol<crate::ops::attention::full::paged::causal_chunk::ChunkCacheAxis> }],
    >,
    at: usize,
) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<X> } # ({ Symbol<AllSlots<W>> })]> {
    const { assert!(matches!(X::SIZE, 1024 | 2048)) };
    if const { X::SIZE == 1024 } {
        slot_fixed::<W, Chips, X, 1024>(slots, at)
    } else {
        slot_fixed::<W, Chips, X, 2048>(slots, at)
    }
}

fn slot_fixed<W: AxisName, Chips: M + 'static, X: AxisName, const N: usize>(
    slots: &HbmTensor<
        i32,
        Chips,
        m![{ Symbol<ChunkTiles<W>> }, { Symbol<crate::ops::attention::full::paged::causal_chunk::ChunkCacheAxis> }],
    >,
    at: usize,
) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<X> } # ({ Symbol<AllSlots<W>> })]> {
    type P<W> = m![{ Symbol<AllSlots<W>> }];
    // SAFETY: identity slot table is contiguous `[0..ChunkTiles<W>::KEYS)`.
    unsafe {
        slots
            .view()
            .reshape::<Chips, P<W>>()
            .tile::<P<W>, N, m![{ P<W> } = { N } # ({ P<W> })]>(at)
            .reshape::<Chips, m![{ Symbol<X> } # ({ P<W> })]>()
    }
}

fn span_entries<Chips: M + 'static, W: AxisName>(
    table: &HbmTensor<
        i32,
        Chips,
        m![{ Symbol<ChunkTiles<W>> }, { Symbol<crate::ops::attention::full::paged::causal_chunk::ChunkCacheAxis> } / Block],
    >,
    span: usize,
) -> HbmTensor<i32, Chips, m![Keys / Block]> {
    type Sp<W> = m![{ Symbol<Spans2k<W>> }];
    // SAFETY: consecutive `Keys / Block` block entries form one 2048-key span.
    unsafe {
        table
            .view()
            .reshape::<Chips, m![{ Sp<W> }, Keys / Block]>()
            .tile::<Sp<W>, 1, m![{ Sp<W> } = 1 # ({ Sp<W> }), Keys / Block]>(span)
            .alias()
    }
}

fn land<Chips: M + 'static, KvHeads: AxisName, Head: AxisName, W: AxisName>(
    context: &mut Device,
    (table, pool): (
        &HbmTensor<
            i32,
            Chips,
            m![{ Symbol<ChunkTiles<W>> }, { Symbol<crate::ops::attention::full::paged::causal_chunk::ChunkCacheAxis> } / Block],
        >,
        &Blocks<KvHeads, Head, f8e4m3, Chips>,
    ),
    span: usize,
    landed: &mut Landed<Chips, KvHeads, Head>,
) {
    let entries = span_entries(table, span);
    // SAFETY: host table bounds every page within this layer's pool.
    unsafe {
        pool.tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries)
            .unchecked()
            .to_dm_view(&mut context.tdma, landed.view_mut());
    }
}

fn tokens<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    landed: &Landed<Chips, KvHeads, Head>,
    kv: usize,
) -> DmTensorView<
    '_,
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Keys % { SLICE_KEYS }, KeyValue = 1 # 2, KvHeads % 2, Head],
> {
    // SAFETY: `Keys % SLICE_KEYS / Block * Block == Keys % SLICE_KEYS`.
    unsafe {
        landed
            .view()
            .reshape::<Chips, Cluster<KvHeads>, Slices, m![
                Keys % { SLICE_KEYS },
                KeyValue,
                KvHeads % 2,
                Head
            ]>()
    }
    .tile::<m![KeyValue], 1, m![Keys % { SLICE_KEYS }, KeyValue = 1 # 2, KvHeads % 2, Head]>(kv)
}

fn decode_keys<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    context: &mut Device,
    landed: &Landed<Chips, KvHeads, Head>,
    key: &mut Key<Chips, KvHeads, Head>,
) {
    context
        .main
        .begin(tokens(landed, 0))
        .fetch::<m![KvHeads % 2, Keys % { SLICE_KEYS }, Head / 8], m![Head % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![KvHeads % 2, Keys % { SLICE_KEYS }, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(f32::INFINITY),
            Cmp::Greater(f32::NEG_INFINITY),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(
            LogicBinaryOpF32::BitAnd,
            Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32),
        )
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(key.view_mut());
}

fn transpose<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    context: &mut Device,
    landed: &Landed<Chips, KvHeads, Head>,
) -> Transposed<Chips, KvHeads, Head> {
    context
        .main
        .begin(tokens(landed, 1))
        .fetch::<m![KvHeads % 2, Head / 16, Keys % { SLICE_KEYS }], m![Head % 16]>()
        .collect::<m![KvHeads % 2, Head / 16, Keys % { SLICE_KEYS }], m![Head % 16 # 32]>()
        .transpose::<
            m![KvHeads % 2, Head / 16, Keys % { SLICE_KEYS } / 8, Head % 16],
            m![Keys % 8 # 32],
        >()
        .commit_trim::<m![Keys % 8]>()
        .commit()
}

fn decode_values<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    context: &mut Device,
    transposed: &Transposed<Chips, KvHeads, Head>,
    value: &mut Value<Chips, KvHeads, Head>,
) {
    // SAFETY: value channels precede the 16 ones channels.
    let channels = unsafe {
        value
            .view_mut()
            .reshape::<Chips, Cluster<KvHeads>, Slices, m![
                KvHeads % 2,
                Head #{!} ({ Ch<Head> }),
                Keys % { SLICE_KEYS }
            ]>()
    };
    context
        .main
        .begin(transposed.view())
        .fetch::<m![KvHeads % 2, Head, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![KvHeads % 2, Head, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(f32::INFINITY),
            Cmp::Greater(f32::NEG_INFINITY),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(
            LogicBinaryOpF32::BitAnd,
            Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32),
        )
        .vector_final()
        .cast::<bf16, m![Keys % 8 # 16]>()
        .commit_trim::<m![Keys % 8]>()
        .commit_view(channels);
}

fn load_query<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    context: &mut Device,
    queries: &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
    block: usize,
    head: usize,
) -> Query<Chips, KvHeads, Groups, Head> {
    let rows = queries
        .view()
        .tile::<m![All], { Queries::SIZE }, m![All = 1024 # All, KvHeads, Groups, Head]>(
            block * Queries::SIZE,
        );
    // SAFETY: relabels tiled 1024 rows to `Queries # All`.
    unsafe { rows.reshape::<Chips, m![Queries # All, KvHeads, Groups, Head]>() }
        .tile::<m![KvHeads % 2], 1, m![Queries # All, KvHeads / 2, KvHeads % 2 = 1 # 2, Groups, Head]>(
            head,
        )
        .to_dm(&mut context.tdma)
}

fn build_tags<Chips: M + 'static, KvHeads: AxisName>(
    context: &mut Device,
    key_pos: &KeyPos<Chips, KvHeads>,
    row_pos: &RowPos<Chips, KvHeads>,
    key_parity: usize,
    row_parity: usize,
    zeros: ExcessI32<Chips, KvHeads>,
) -> Tags<Chips, KvHeads> {
    let mut kp_adj: KeyPos<Chips, KvHeads> = DmTensor::new();
    for _ in 0..(1 - key_parity.min(1)).min(1) {
        context
            .main
            .begin(key_pos.view())
            .fetch::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .collect::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .commit_trim::<m![Keys % 8]>()
            .commit_view(kp_adj.view_mut());
    }
    for _ in 0..key_parity.min(1) {
        context
            .main
            .begin(key_pos.view())
            .fetch::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .collect::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, 1i32)
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_view(kp_adj.view_mut());
    }
    let k_vrf: VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]> = context
        .sub
        .begin(kp_adj.view())
        .fetch::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .collect::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .to_vrf();
    let mut rp_adj: RowPos<Chips, KvHeads> = DmTensor::new();
    for _ in 0..(1 - row_parity.min(1)).min(1) {
        context
            .main
            .begin(row_pos.view())
            .fetch::<m![Queries % { TILE_ROWS } / 8], m![Queries % 8]>()
            .collect::<m![Queries % { TILE_ROWS } / 8], m![Queries % 8]>()
            .commit_trim::<m![Queries % 8]>()
            .commit_view(rp_adj.view_mut());
    }
    for _ in 0..row_parity.min(1) {
        context
            .main
            .begin(row_pos.view())
            .fetch::<m![Queries % { TILE_ROWS } / 8], m![Queries % 8]>()
            .collect::<m![Queries % { TILE_ROWS } / 8], m![Queries % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, 1i32)
            .vector_final()
            .commit_trim::<m![Queries % 8]>()
            .commit_view(rp_adj.view_mut());
    }
    let lim_vrf: VrfTensor<
        i32,
        Chips,
        Cluster<KvHeads>,
        Slices,
        m![Queries % { TILE_ROWS }, 1 # 8],
    > = context
        .sub
        .begin(rp_adj.view())
        .fetch::<m![Queries % { TILE_ROWS }], m![1 # 8]>()
        .collect::<m![Queries % { TILE_ROWS }], m![1 # 8]>()
        .to_vrf();
    let key_grid: ExcessI32<Chips, KvHeads> = context
        .main
        .begin(zeros.view())
        .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &k_vrf)
        .vector_final()
        .commit_trim::<m![Keys % 8]>()
        .commit();
    let excess: ExcessI32<Chips, KvHeads> = context
        .main
        .begin(key_grid.view())
        .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &lim_vrf)
        .vector_final()
        .commit_trim::<m![Keys % 8]>()
        .commit();
    context
        .main
        .begin(excess.view())
        .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut context.sub)
}

fn key_register<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    context: &mut Device,
    (key, head): (&Key<Chips, KvHeads, Head>, usize),
) -> KeyRegister<Chips, KvHeads, Head> {
    context
        .sub
        .begin(
            key.view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(
                    head,
                ),
        )
        .fetch::<m![
            Keys % 8,
            Keys % { SLICE_KEYS } / 16,
            Head / 16,
            Keys % 16 / 8
        ], m![Head % 16]>()
        .collect::<m![
            Keys % 8,
            Keys % { SLICE_KEYS } / 16,
            Head / 16,
            Keys % 16 / 8
        ], m![Head % 16]>()
        .to_trf()
}

fn value_register<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    context: &mut Device,
    (value, head): (&Value<Chips, KvHeads, Head>, usize),
) -> ValueRegister<Chips, KvHeads, Head> {
    context
        .sub
        .begin(
            value
                .view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, { Ch<Head> }, Keys % { SLICE_KEYS }]>(
                    head,
                ),
        )
        .fetch::<
            m![{ Ch<Head> } % 8, { Ch<Head> } / 16, Keys % { SLICE_KEYS } / 16, { Ch<Head> } % 16 / 8],
            m![Keys % 16],
        >()
        .collect::<
            m![{ Ch<Head> } % 8, { Ch<Head> } / 16, Keys % { SLICE_KEYS } / 16, { Ch<Head> } % 16 / 8],
            m![Keys % 16],
        >()
        .to_trf()
}

fn scores<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName, E: M>(
    context: &mut Device,
    scale: f32,
    (query, key): (
        &Query<Chips, KvHeads, Groups, Head>,
        &KeyRegister<Chips, KvHeads, Head>,
    ),
    base: &Option<Base<Chips, KvHeads, Groups>>,
    out: DmTensorViewMut<'_, bf16, Chips, Cluster<KvHeads>, Slices, E>,
) {
    type Stream<Groups, Head> = m![
        { RowPair },
        Keys % { SLICE_KEYS } / 16,
        { RowGroup },
        Groups,
        Head / 16
    ];
    type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
    type Sums<Groups> = m![
        { RowPair },
        Keys % { SLICE_KEYS } / 16,
        { RowGroup },
        Groups,
        Keys % 16 / 8
    ];
    let products = context
        .main
        .begin(query.view())
        .fetch::<m![{ RowPair }, Keys % { SLICE_KEYS } / 16, Head / 16], m![Queries % 2, Head % 16]>()
        .switch::<Slices, Stream<Groups, Head>>(SwitchConfig::Broadcast01 {
            slice1: Keys::SIZE / SLICE_KEYS,
            slice0: 1,
            time0: 8,
        })
        .collect::<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>()
        .contract_outer::<Steps<Groups, Head>, m![Queries % 2, Head % 16], _, _, _>(key)
        .contract_packet::<m![Queries % 2]>()
        .contract_time::<Sums<Groups>>()
        .contract_lane::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Sums<Groups> }, Queries % 2, Keys % 8 / 4], m![Keys % 4]>();
    match base {
        None => products
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_cast::<bf16>()
            .commit_view(out),
        Some(base) => products
            .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (base, -scale))
            .vector_fp_unary(FpUnaryOp::NegExp)
            .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
            .vector_clip(ClipBinaryOpF32::Min, CEILING)
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_cast::<bf16>()
            .commit_view(out),
    }
}

fn sample_scores<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    scale: f32,
    (query, sample): (
        &Query<Chips, KvHeads, Groups, Head>,
        &SampleRegister<Chips, KvHeads, Head>,
    ),
) -> Sample<Chips, KvHeads, Groups> {
    type Stream<Groups, Head> = m![{ RowPair }, { RowGroup }, Groups, Head / 16];
    type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
    type Sums<Groups> = m![{ RowPair }, { RowGroup }, Groups, Keys % 16 / 8];
    context
        .main
        .begin(query.view())
        .fetch::<m![{ RowPair }, Head / 16], m![Queries % 2, Head % 16]>()
        .switch::<Slices, Stream<Groups, Head>>(SwitchConfig::Broadcast01 {
            slice1: Keys::SIZE / SLICE_KEYS,
            slice0: 1,
            time0: 8,
        })
        .collect::<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>()
        .contract_outer::<Steps<Groups, Head>, m![Queries % 2, Head % 16], _, _, _>(sample)
        .contract_packet::<m![Queries % 2]>()
        .contract_time::<Sums<Groups>>()
        .contract_lane::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Sums<Groups> }, Queries % 2, Keys % 8 / 4], m![Keys % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
        .vector_final()
        .commit_trim::<m![Keys % 8]>()
        .commit_cast::<bf16>()
        .commit()
}

fn head_mut<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    weights: &mut Weights<Chips, KvHeads, Groups>,
    head: usize,
) -> DmTensorViewMut<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![KvHeads % 2 = 1 #{!} 2, Groups, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
> {
    weights.view_mut().tile::<m![KvHeads % 2], 1, m![
        KvHeads % 2 = 1 #{!} 2,
        Groups,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(head)
}

fn head_group<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    weights: &mut Weights<Chips, KvHeads, Groups>,
    (head, group): (usize, usize),
) -> DmTensorViewMut<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![KvHeads % 2 = 1 #{!} 2, Groups = 1 #{!} 4, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
> {
    head_mut(weights, head).tile::<m![Groups], 1, m![
        KvHeads % 2 = 1 #{!} 2,
        Groups = 1 #{!} 4,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(group)
}

fn group<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    scores: &Scores<Chips, KvHeads, Groups>,
    at: usize,
) -> DmTensorView<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Groups = 1 # 4, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
> {
    scores.view().tile::<m![Groups], 1, m![
        Groups = 1 # 4,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(at)
}

fn masked<'l, Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &'l mut Device,
    (scores, tags): (
        &'l Scores<Chips, KvHeads, Groups>,
        &Option<Tags<Chips, KvHeads>>,
    ),
    at: usize,
) -> Masked<'l, Chips, KvHeads> {
    let collected = context
        .main
        .begin(group(scores, at))
        .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
        .vector_init();
    match tags {
        None => collected
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 4],
                m![Keys % 4],
            >(),
        Some(tags) => VectorTensor::<_, _, f32, _, _, _, _, _, _, _, _, _>::vector_logic_with_mode(
            collected.vector_tagged(tags),
            LogicBinaryOpF32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(ABSENT, f32::from_bits(LOWEST)),
        )
        .vector_narrow_split::<
            m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 4],
            m![Keys % 4],
        >(),
    }
}

fn clear<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    (raw, tags): (&Scores<Chips, KvHeads, Groups>, &Tags<Chips, KvHeads>),
    (weights, head): (&mut Weights<Chips, KvHeads, Groups>, usize),
) {
    #[unroll]
    for at in 0..4 {
        let tagged = context
            .main
            .begin(group(raw, at))
            .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .vector_init()
            .vector_tagged(tags);
        VectorTensor::<_, _, f32, _, _, _, _, _, _, _, _, _>::vector_logic_with_mode(
            tagged,
            LogicBinaryOpF32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(ABSENT, 0.0f32),
        )
        .vector_final()
        .cast::<bf16, m![Keys % 8 # 16]>()
        .commit_trim::<m![Keys % 8]>()
        .commit_view(head_group(weights, (head, at)));
    }
}

fn peaks<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, E: M>(
    context: &mut Device,
    sampled: DmTensorView<'_, bf16, Chips, Cluster<KvHeads>, Slices, E>,
) -> Peak<Chips, KvHeads, Groups> {
    let local: Peak<Chips, KvHeads, Groups> = context
        .main
        .begin(sampled)
        .fetch::<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 8], m![Keys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 4], m![Keys % 4]>()
        .vector_intra_slice_reduce::<Keys, m![Groups, Queries % { TILE_ROWS }], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    context
        .main
        .begin(local.view())
        .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .vector_init()
        .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Max, KEY_SLICE_LEVELS)
        .vector_final()
        .commit_trim::<m![Queries % 4, 1 # 2]>()
        .commit()
}

fn visible_peaks<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    (scores, tags): (
        &Scores<Chips, KvHeads, Groups>,
        &Option<Tags<Chips, KvHeads>>,
    ),
) -> Peak<Chips, KvHeads, Groups> {
    let mut local: Peak<Chips, KvHeads, Groups> = DmTensor::new();
    #[unroll]
    for at in 0..4 {
        let cells = local.view_mut().tile::<m![Groups], 1, m![
            Groups = 1 #{!} 4,
            Queries % { TILE_ROWS },
            1 # 2
        ]>(at);
        masked(context, (scores, tags), at)
            .vector_intra_slice_reduce::<Keys, m![Queries % { TILE_ROWS }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(cells);
    }
    context
        .main
        .begin(local.view())
        .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .vector_init()
        .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Max, KEY_SLICE_LEVELS)
        .vector_final()
        .commit_trim::<m![Queries % 4, 1 # 2]>()
        .commit()
}

fn exponents<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    (scores, tags, peak): (
        &Scores<Chips, KvHeads, Groups>,
        &Option<Tags<Chips, KvHeads>>,
        &Peak<Chips, KvHeads, Groups>,
    ),
    (weights, head): (&mut Weights<Chips, KvHeads, Groups>, usize),
) {
    let top_of = |context: &mut Device, at: usize| -> Top<Chips, KvHeads> {
        context
            .sub
            .begin(peak.view().tile::<m![Groups], 1, m![
                Groups = 1 # 4,
                Queries % { TILE_ROWS },
                1 # 2
            ]>(at))
            .fetch::<m![Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .collect::<m![Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
            .to_vrf()
    };
    let tops = [
        top_of(context, 0),
        top_of(context, 1),
        top_of(context, 2),
        top_of(context, 3),
    ];
    #[unroll]
    for at in 0..4 {
        masked(context, (scores, tags), at)
            .vector_fp_binary(FpBinaryOp::SubF, &tops[at])
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<
                m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8],
                m![Keys % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Min, CEILING)
            .vector_final()
            .cast::<bf16, m![Keys % 8 # 16]>()
            .commit_trim::<m![Keys % 8]>()
            .commit_view(head_group(weights, (head, at)));
    }
}

fn weighted<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    (weights, head): (&Weights<Chips, KvHeads, Groups>, usize),
    value: ValueRegister<Chips, KvHeads, Head>,
    product: &mut Output<Chips, KvHeads, Groups, Head>,
) {
    type Fetch<Groups, Head> =
        m![{ Row }, { Ch<Head> } / 16, { RowGroup }, Groups / 2, Keys % { SLICE_KEYS } / 16];
    type Steps<Groups, Head> = m![{ Fetch<Groups, Head> }, { Ch<Head> } % 16 / 8];
    type Sums<Groups, Head> =
        m![{ Row }, { Ch<Head> } / 16, { RowGroup }, Groups / 2, { Ch<Head> } % 16 / 8];
    context
        .main
        .begin(weights.view().tile::<m![KvHeads % 2], 1, m![
            KvHeads % 2 = 1 # 2,
            Groups,
            Queries % { TILE_ROWS },
            Keys % { SLICE_KEYS }
        ]>(head))
        .fetch::<Fetch<Groups, Head>, m![Groups % 2, Keys % 16]>()
        .collect::<m![{ Fetch<Groups, Head> }, Groups % 2], m![Keys % 16]>()
        .contract_outer::<Steps<Groups, Head>, m![Groups % 2, Keys % 16], _, _, _>(&value)
        .contract_packet::<m![Groups % 2]>()
        .contract_time::<Sums<Groups, Head>>()
        .contract_lane::<m![{ Sums<Groups, Head> }, Groups % 2], m![{ Ch<Head> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<QuerySlices<Groups>, m![{ Row }, { Ch<Head> } / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![{ Ch<Head> } % 8]>()
        .commit_view(product.view_mut().tile::<m![KvHeads % 2], 1, m![
            KvHeads % 2 = 1 #{!} 2,
            { Row },
            { Ch<Head> }
        ]>(head));
}

fn record_base<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    peak: &Peak<Chips, KvHeads, Groups>,
    bases: &mut Bases<Chips, All, KvHeads, Groups>,
    (block, head): (usize, usize),
) {
    let cells = bases
        .view_mut()
        .tile::<QB<All>, 1, m![
            { QB<All> } = 1 #{!} ({ QB<All> }),
            KvHeads % 2,
            Groups,
            Queries % { TILE_ROWS },
            1 # 2
        ]>(block)
        .tile::<m![KvHeads % 2], 1, m![
            { QB<All> } = 1 #{!} ({ QB<All> }),
            KvHeads % 2 = 1 #{!} 2,
            Groups,
            Queries % { TILE_ROWS },
            1 # 2
        ]>(head);
    context
        .main
        .begin(peak.view())
        .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .commit_trim::<m![Queries % 4, 1 # 2]>()
        .commit_view(cells);
}

fn first_peaks<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    bases: &Bases<Chips, All, KvHeads, Groups>,
    (block, head): (usize, usize),
) -> Base<Chips, KvHeads, Groups> {
    let cells = bases
        .view()
        .tile::<QB<All>, 1, m![
            { QB<All> } = 1 # ({ QB<All> }),
            KvHeads % 2,
            Groups,
            Queries % { TILE_ROWS },
            1 # 2
        ]>(block)
        .tile::<m![KvHeads % 2], 1, m![
            { QB<All> } = 1 # ({ QB<All> }),
            KvHeads % 2 = 1 # 2,
            Groups,
            Queries % { TILE_ROWS },
            1 # 2
        ]>(head);
    context
        .sub
        .begin(cells)
        .fetch::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .collect::<m![Groups, Queries % { TILE_ROWS } / 4], m![Queries % 4, 1 # 2]>()
        .to_vrf()
}

fn earlier_rows<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    context: &mut Device,
    sums: &Products<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) -> Output<Chips, KvHeads, Groups, Head> {
    let cells = sums.view().tile::<QB<All>, 1, m![
        { QB<All> } = 1 # ({ QB<All> }),
        KvHeads % 2,
        { Row },
        { Ch<Head> }
    ]>(block);
    context
        .main
        .begin(cells)
        .fetch::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
        .collect::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
        .commit_trim::<m![{ Ch<Head> } % 8]>()
        .commit()
}

fn record_rows<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    context: &mut Device,
    product: &Output<Chips, KvHeads, Groups, Head>,
    sums: &mut Products<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) {
    let cells = sums.view_mut().tile::<QB<All>, 1, m![
        { QB<All> } = 1 #{!} ({ QB<All> }),
        KvHeads % 2,
        { Row },
        { Ch<Head> }
    ]>(block);
    context
        .main
        .begin(product.view())
        .fetch::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
        .collect::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
        .commit_trim::<m![{ Ch<Head> } % 8]>()
        .commit_view(cells);
}

#[allow(clippy::too_many_arguments)]
fn normalize_spill<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    QAxis: AxisName,
    QueriesW: AxisName,
    Out: AxisName,
>(
    context: &mut Device,
    inv_scale: f32,
    product: &Output<Chips, KvHeads, Groups, Head>,
    (codes, block): (&mut LocalHeadSpill<QAxis, QueriesW, Out, All, Chips>, usize),
) {
    type PartCh<QAxis, Out> = Symbol<PartInputs<QAxis, Out>>;
    let ones = product.view().tile::<m![{ Ch<Head> }], 8, m![
        KvHeads % 2,
        { Row },
        { Ch<Head> } = 8 # ({ Ch<Head> })
    ]>(Head::SIZE);
    // SAFETY: every ones channel carries the row's softmax mass.
    let mass = unsafe {
        ones.reshape::<Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![
            KvHeads % 2,
            { Row },
            [1 # 8] # ({ Ch<Head> })
        ]>()
    };
    let total: Operand<Chips, KvHeads, Groups> = context
        .sub
        .begin(mass)
        .fetch::<m![KvHeads % 2, { Row }], m![1 # 8]>()
        .collect::<m![KvHeads % 2, { Row }], m![1 # 8]>()
        .to_vrf();
    // SAFETY: value channels precede the 16 ones channels.
    let values = unsafe {
        product
            .view()
            .reshape::<Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![
                KvHeads % 2,
                { Row },
                Head # ({ Ch<Head> })
            ]>()
    };
    let attended: DmTensor<
        f8e4m3,
        Chips,
        Cluster<KvHeads>,
        QuerySlices<Groups>,
        m![KvHeads % 2, Head / ({ PartCh<QAxis, Out> }), { Row }, Head % ({ PartCh<QAxis, Out> })],
    > = context
        .main
        .begin(values)
        .fetch::<
            m![KvHeads % 2, Head / ({ PartCh<QAxis, Out> }), { Row }, Head % ({ PartCh<QAxis, Out> }) / 8],
            m![Head % 8],
        >()
        .collect::<
            m![KvHeads % 2, Head / ({ PartCh<QAxis, Out> }), { Row }, Head % ({ PartCh<QAxis, Out> }) / 8],
            m![Head % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![KvHeads % 2, Head / ({ PartCh<QAxis, Out> }), { Row }, Head % ({ PartCh<QAxis, Out> }) / 4],
            m![Head % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_scale)
        .vector_fp_div(&total)
        .vector_widen_concat::<
            m![KvHeads % 2, Head / ({ PartCh<QAxis, Out> }), { Row }, Head % ({ PartCh<QAxis, Out> }) / 8],
            m![Head % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![Head % 8 # 32]>()
        .commit_trim::<m![Head % 8]>()
        .commit();
    // SAFETY: `All / Wide == QB * (Queries / Wide)` and `QueriesW / Ch == KvHeads * Groups * (Head / Ch)`.
    let dst = unsafe {
        codes.view_mut().reshape::<Chips, m![
            { QB<All> },
            Queries / Wide,
            KvHeads,
            Groups,
            Head / ({ PartCh<QAxis, Out> }),
            Queries % Wide,
            Head % ({ PartCh<QAxis, Out> })
        ]>()
    }
    .tile::<QB<All>, 1, m![
        { QB<All> } = 1 #{!} ({ QB<All> }),
        Queries / Wide,
        KvHeads,
        Groups,
        Head / ({ PartCh<QAxis, Out> }),
        Queries % Wide,
        Head % ({ PartCh<QAxis, Out> })
    ]>(block);
    attended.view().to_hbm_view(&mut context.tdma, dst);
}
