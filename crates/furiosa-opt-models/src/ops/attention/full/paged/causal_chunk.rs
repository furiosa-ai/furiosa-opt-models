//! Multi-chip causal chunk attention over paged KV blocks (BF16 or FP8).
//!
//! - Divides a `Query` chunk into blocks of `4 * HeadSlices<KvHeads>` rows (`512` rows for
//!   `KvHeads = 4`) and attends against `Keys = 4 * HeadSlices<KvHeads>` spans in key order.
//! - Each block only visits spans up to its causal diagonal, skipping the upper triangle.
//! - A span lands once in DM across all slices of its KV heads and streams via `Broadcast01`
//!   past every block that reads it, keeping running peaks and unnormalized products in DM.

use std::io;
use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice};

use crate::Op;
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::memory::alias;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

axes![ChunkCache = 128, Limits = 3, Term = 2];

pub(crate) type ChunkCacheAxis = ChunkCache;

const NONE: usize = 0;
const DIAGONAL: usize = 1;
const NEXT: usize = 2;

const HIDDEN: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const LOWEST: u32 = 0xff7f_0000;

#[derive(Clone, Debug)]
struct ClusterHeads<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for ClusterHeads<KvHeads> {
    const NAME: Ident = Ident::new("ChunkClusterHeads");
    const SIZE: usize = {
        let half = KvHeads::SIZE.div_ceil(2);
        if half < 4 { half } else { 4 }
    };
}

type PerCluster<KvHeads> = Symbol<ClusterHeads<KvHeads>>;

#[derive(Clone, Debug)]
struct HeadSlices<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for HeadSlices<KvHeads> {
    const NAME: Ident = Ident::new("ChunkHeadSlices");
    const SIZE: usize = 256 / ClusterHeads::<KvHeads>::SIZE;
}

#[derive(Clone, Debug)]
pub struct ChunkTiles<W>(PhantomData<fn() -> W>);

impl<W: AxisName> AxisName for ChunkTiles<W> {
    const NAME: Ident = Ident::new("ChunkTiles");
    const SIZE: usize = W::SIZE * 512 / ChunkCache::SIZE;
}

impl<W: AxisName> ChunkTiles<W> {
    pub const TABLE: usize = Self::SIZE * ChunkCache::SIZE / Block::SIZE;
    pub const KEYS: usize = Self::SIZE * ChunkCache::SIZE;
}

#[derive(Clone, Debug)]
struct Queries<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for Queries<KvHeads> {
    const NAME: Ident = Ident::new("ChunkBlockRows");
    const SIZE: usize = 4 * HeadSlices::<KvHeads>::SIZE;
}

#[derive(Clone, Debug)]
struct Keys<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for Keys<KvHeads> {
    const NAME: Ident = Ident::new("ChunkSpanKeys");
    const SIZE: usize = Queries::<KvHeads>::SIZE;
}

#[derive(Clone, Debug)]
struct QueryBlocks<Q, KvHeads>(PhantomData<(Q, KvHeads)>);

impl<Q: AxisName, KvHeads: AxisName> AxisName for QueryBlocks<Q, KvHeads> {
    const NAME: Ident = Ident::new("ChunkQueryBlocks");
    const SIZE: usize = {
        assert!(Q::SIZE.is_multiple_of(Queries::<KvHeads>::SIZE));
        Q::SIZE / Queries::<KvHeads>::SIZE
    };
}

#[derive(Clone, Debug)]
struct Spans<KvHeads, W>(PhantomData<(KvHeads, W)>);

impl<KvHeads: AxisName, W: AxisName> AxisName for Spans<KvHeads, W> {
    const NAME: Ident = Ident::new("ChunkSpans");
    const SIZE: usize = {
        let keys = ChunkTiles::<W>::KEYS;
        assert!(keys.is_multiple_of(Keys::<KvHeads>::SIZE));
        keys / Keys::<KvHeads>::SIZE
    };
}

#[derive(Clone, Debug)]
struct Channels<Head>(PhantomData<Head>);

impl<Head: AxisName> AxisName for Channels<Head> {
    const NAME: Ident = Ident::new("ChunkChannels");
    const SIZE: usize = Head::SIZE + 32;
}

#[derive(Clone, Debug)]
struct Slots<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Slots<W> {
    const NAME: Ident = Ident::new("ChunkSlots");
    const SIZE: usize = ChunkTiles::<W>::KEYS;
}

type Cluster<KvHeads> = m![KvHeads / ({ PerCluster<KvHeads> })];
type Q<KvHeads> = m![{ Symbol<Queries<KvHeads>> }];
type K<KvHeads> = m![{ Symbol<Keys<KvHeads>> }];
type C<Head> = m![{ Symbol<Channels<Head>> }];
type B<QAxis, KvHeads> = m![{ Symbol<QueryBlocks<QAxis, KvHeads>> }];
type L = m![{ Symbol<Limits> }];
type Home<KvHeads> = m![KvHeads % ({ PerCluster<KvHeads> })];
type Slices<KvHeads> = m![{ Home<KvHeads> }, { Q<KvHeads> } / 4];
type Spread<KvHeads> = m![{ Home<KvHeads> }, { K<KvHeads> } / 4];
type Landing<KvHeads> = m![{ Home<KvHeads> }, { K<KvHeads> } / 16, Block / 4];

type Table<W, Chips> = HbmTensor<i32, Chips, m![{ Symbol<ChunkTiles<W>> }, ChunkCache / Block]>;
type SlotTable<W, Chips> = HbmTensor<i32, Chips, m![{ Symbol<ChunkTiles<W>> }, ChunkCache]>;

type Landed<R, Chips, KvHeads, Head> =
    DmTensor<R, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, KeyValue, Head]>;
type Key<Chips, KvHeads, Head> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Spread<KvHeads>,
    m![Head / 8, { K<KvHeads> } % 4, Head % 8],
>;
type Values<Chips, KvHeads, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, { C<Head> }]>;
type Queried<Chips, QAxis, KvHeads, Groups, Head> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ B<QAxis, KvHeads> }, { Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, Head],
>;
type BlockRows<QAxis, KvHeads, Groups, Head> = m![
    { B<QAxis, KvHeads> } = 1 # ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    Head
];
type BlockRowsSlot<QAxis, KvHeads, Groups, Head> = m![
    { B<QAxis, KvHeads> } = 1 #{!} ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    Head
];
type QueryRegister<Chips, KvHeads, Groups, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups],
    m![{ Q<KvHeads> } % 4 / 2, Head],
>;
type Scores<Chips, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
type Excess<Chips, KvHeads> = DmTensor<
    i32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ L }, { Q<KvHeads> } % 4, { K<KvHeads> }],
>;
type Hidden<Chips, KvHeads, Groups> = VrfTensor<
    i4,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
type Masked<'l, Chips, KvHeads, Groups> = VectorTensor<
    'l,
    { Tu::Main },
    stage::Narrow,
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 4],
    m![{ K<KvHeads> } % 4],
    Fresh,
    { stage::VeOrder::IntraFirst },
    stage::Standalone,
    { stage::Way::Way4 },
>;
type Peak<Chips, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2],
>;
type Top<Chips, KvHeads, Groups> = VrfTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2],
>;
type Peaks<Chips, QAxis, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ B<QAxis, KvHeads> }, { Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2],
>;
type BlockPeak<QAxis, KvHeads, Groups> = m![
    { B<QAxis, KvHeads> } = 1 # ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    1 # 2
];
type BlockPeakSlot<QAxis, KvHeads, Groups> = m![
    { B<QAxis, KvHeads> } = 1 #{!} ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    1 # 2
];
type Bound<Chips, KvHeads> =
    VrfTensor<i32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4, 1 # 8]>;
type Positions<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ K<KvHeads> }]>;
type Spaced<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4]>;
type Placed<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4]>;
type Channelled<Chips, KvHeads, Head> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, Head]>;
type Dead<Chips, KvHeads, Head> =
    VrfTensor<i4, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, Head]>;
type Weights<Chips, KvHeads, Groups> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
type WeightRegister<Chips, KvHeads, Groups> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups],
    m![{ Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
type Product<Chips, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 4, Groups, { C<Head> }],
>;
type Products<Chips, QAxis, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ B<QAxis, KvHeads> }, { Q<KvHeads> } % 4, Groups, { C<Head> }],
>;
type BlockProduct<QAxis, KvHeads, Groups, Head> = m![{ B<QAxis, KvHeads> } = 1 # ({ B<QAxis, KvHeads> }), { Q<KvHeads> } % 4, Groups, { C<Head> }];
type BlockProductSlot<QAxis, KvHeads, Groups, Head> = m![
    { B<QAxis, KvHeads> } = 1 #{!} ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 4,
    Groups,
    { C<Head> }
];
type Share<Chips, KvHeads, Groups> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4, Groups, 1 # 8]>;
type Normalized<Chips, KvHeads, Groups, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4, Groups, Head]>;

/// Host-staged metadata for one causal prompt chunk over at most `W` 512-key windows.
#[derive(DeviceSend)]
pub struct CausalChunkPages<W: AxisName, Chips: M + 'static = Chip> {
    pub rows: Value<Chips>,
    pub history: Value<Chips>,
    pub table: Table<W, Chips>,
    pub slots: SlotTable<W, Chips>,
}

/// Read-only identity slot table shared across launches for `W` 512-key windows.
pub struct CausalChunkMasks<W> {
    slots: HbmBuffer,
    history: PhantomData<fn() -> W>,
}

impl<W: AxisName> CausalChunkMasks<W> {
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let chips = usize::from(device.topology().chips);
        let slots: Vec<u8> = (0..ChunkTiles::<W>::KEYS)
            .flat_map(|at| i32::try_from(at).expect("slot fits i32").to_le_bytes())
            .collect();
        let slots = HostBufferSlice::from(&slots.repeat(chips)[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Ok(Self {
            slots,
            history: PhantomData,
        })
    }
}

async fn upload_i32(
    device: &mut Device,
    chips: usize,
    data: &[i32],
    words: usize,
) -> io::Result<HbmBuffer> {
    let mut full = vec![0i32; words];
    full[..data.len()].copy_from_slice(data);
    let bytes: Vec<u8> = full.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut buf =
        HbmBuffer::alloc_shared(device, words * size_of::<i32>()).map_err(io::Error::other)?;
    for chip in 0..chips {
        let target = buf
            .slice_mut(chip..chip + 1, ..bytes.len())
            .map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&bytes[..]), target)])
            .await
            .map_err(io::Error::other)?;
    }
    Ok(buf)
}

impl<W: AxisName, Chips: M + 'static> CausalChunkPages<W, Chips> {
    pub async fn upload(
        device: &mut Device,
        masks: &CausalChunkMasks<W>,
        rows: usize,
        history: usize,
        table_offsets: &[i32],
    ) -> io::Result<Self> {
        let chips = usize::from(device.topology().chips);
        let rows_buf = upload_i32(device, chips, &[rows as i32], 1).await?;
        let history_buf = upload_i32(device, chips, &[history as i32], 1).await?;
        let table_buf = upload_i32(device, chips, table_offsets, ChunkTiles::<W>::TABLE).await?;
        Ok(Self {
            rows: alias(&rows_buf, ..)?,
            history: alias(&history_buf, ..)?,
            table: alias(&table_buf, ..)?,
            slots: alias(&masks.slots, ..)?,
        })
    }

    pub async fn empty(device: &mut Device, masks: &CausalChunkMasks<W>) -> io::Result<Self> {
        Self::upload(device, masks, 0, 0, &[]).await
    }
}

/// Multi-chip causal paged chunk attention over `QAxis` query rows (`1024` or `2048`).
#[derive(DeviceSend)]
pub struct CausalChunkAttend<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> {
    geometry: PhantomData<(KvHeads, Groups, Head)>,
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, const SCALE: usize> Default
    for CausalChunkAttend<KvHeads, Groups, Head, SCALE>
{
    fn default() -> Self {
        Self {
            geometry: PhantomData,
        }
    }
}

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    QueriesW: AxisName,
    W: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    Chips: M + 'static,
    const SCALE: usize,
>
    Op<(
        &HbmTensor<bf16, Chips, m![All, QueriesW]>,
        &Blocks<KvHeads, Head, D, Chips>,
        &CausalChunkPages<W, Chips>,
    )> for CausalChunkAttend<KvHeads, Groups, Head, SCALE>
{
    type Output = HbmTensor<bf16, Chips, m![All, QueriesW]>;

    fn forward(
        &self,
        context: &mut Device,
        (query, pool, pages): (
            &HbmTensor<bf16, Chips, m![All, QueriesW]>,
            &Blocks<KvHeads, Head, D, Chips>,
            &CausalChunkPages<W, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(QueriesW::SIZE == KvHeads::SIZE * Groups::SIZE * Head::SIZE);
            assert!(All::SIZE.is_multiple_of(Queries::<KvHeads>::SIZE));
        }
        let scale = f32::from_bits(SCALE as u32);
        // SAFETY: `QueriesW == KvHeads * Groups * Head`.
        let q_heads: HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]> = unsafe {
            query
                .view()
                .reshape::<Chips, m![All, KvHeads, Groups, Head]>()
                .alias()
        };
        let mut out_heads: HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]> =
            HbmTensor::new();
        let rows = pages.rows.extent::<m![All]>();
        let history = pages
            .history
            .extent::<m![{ Symbol<ChunkTiles<W>> }, ChunkCache]>();
        attend_chunk::<Chips, All, KvHeads, Groups, Head, D, W>(
            context,
            scale,
            (&q_heads, &pages.table, &pages.slots, pool),
            (rows, history),
            &mut |ctx, product, block| normalize(ctx, product, (&mut out_heads, block)),
        );
        // SAFETY: inverse of `QueriesW == KvHeads * Groups * Head`.
        unsafe { out_heads.reshape() }
    }
}

struct Sequence<
    Chips: M + 'static,
    QAxis: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
> {
    queries: Queried<Chips, QAxis, KvHeads, Groups, Head>,
    positions: Positions<Chips, KvHeads>,
    excess: Excess<Chips, KvHeads>,
    keys: Key<Chips, KvHeads, Head>,
    values: Values<Chips, KvHeads, Head>,
    peaks: Peaks<Chips, QAxis, KvHeads, Groups>,
    products: Products<Chips, QAxis, KvHeads, Groups, Head>,
}

pub(crate) fn attend_spill_into<
    Chips: M + 'static,
    All: AxisName,
    QueriesW: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: AxisName,
    Out: AxisName,
    W: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    const SCALE: usize,
    const INV_SCALE: usize,
>(
    context: &mut Device,
    (query, pool, pages): (
        &HbmTensor<bf16, Chips, m![All, QueriesW]>,
        &Blocks<KvHeads, Head, D, Chips>,
        &CausalChunkPages<W, Chips>,
    ),
    codes: &mut crate::ops::linear::stationary::halves::LocalHeadSpill<
        Q,
        QueriesW,
        Out,
        All,
        Chips,
    >,
) {
    use crate::ops::linear::stationary::{PartInputs, Wide};
    const {
        assert!(QueriesW::SIZE == KvHeads::SIZE * Groups::SIZE * Head::SIZE);
        assert!(Head::SIZE.is_multiple_of(PartInputs::<Q, Out>::SIZE));
        assert!(All::SIZE.is_multiple_of(Queries::<KvHeads>::SIZE));
        assert!(Queries::<KvHeads>::SIZE.is_multiple_of(Wide::SIZE));
    }
    let scale = f32::from_bits(SCALE as u32);
    let inv_scale = const { f32::from_bits(INV_SCALE as u32) };
    // SAFETY: `QueriesW == KvHeads * Groups * Head`.
    let q_heads: HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]> = unsafe {
        query
            .view()
            .reshape::<Chips, m![All, KvHeads, Groups, Head]>()
            .alias()
    };
    let rows = pages.rows.extent::<m![All]>();
    let history = pages
        .history
        .extent::<m![{ Symbol<ChunkTiles<W>> }, ChunkCache]>();
    attend_chunk::<Chips, All, KvHeads, Groups, Head, D, W>(
        context,
        scale,
        (&q_heads, &pages.table, &pages.slots, pool),
        (rows, history),
        &mut |ctx, product, block| {
            normalize_static_spill::<Chips, KvHeads, Groups, Head, All, QueriesW, Q, Out>(
                ctx,
                product,
                inv_scale,
                (&mut *codes, block),
            );
        },
    );
}

fn attend_chunk<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    W: AxisName,
>(
    context: &mut Device,
    scale: f32,
    (query, table, slots, pool): (
        &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
        &Table<W, Chips>,
        &SlotTable<W, Chips>,
        &Blocks<KvHeads, Head, D, Chips>,
    ),
    (rows, history): (usize, usize),
    emit: &mut impl FnMut(&mut Device, &Product<Chips, KvHeads, Groups, Head>, usize),
) {
    let width = Keys::<KvHeads>::SIZE;
    let blocks = rows.div_ceil(width).min(QueryBlocks::<All, KvHeads>::SIZE);
    let spans = (history + rows)
        .div_ceil(width)
        .min(Spans::<KvHeads, W>::SIZE);
    let reach = history.div_ceil(width);
    let skew = history / width;
    let end = (history + rows) % width;
    let cut = below(0, end);
    let (mut sequence, mut landed) = begin::<Chips, All, KvHeads, Groups, Head, D, W>(
        context,
        (query, table, slots, pool),
        history % width,
    );
    for span in 0..spans {
        let opening = below(span, 1);
        let closing = 1 - below(span + 1, spans);
        for _ in 0..(1 - closing * cut).min(1) {
            let spanned = (tokens(&landed, 0), tokens(&landed, 1));
            decode(context, spanned, (&mut sequence.keys, &mut sequence.values));
        }
        for _ in 0..(closing * cut).min(1) {
            let dead = dead::<Chips, KvHeads, Head, W>(context, (slots, end));
            let spanned = (tokens(&landed, 0), tokens(&landed, 1));
            decode_live(
                context,
                spanned,
                (&mut sequence.keys, &mut sequence.values),
                &dead,
            );
        }
        let next = gathered::<Chips, KvHeads, Head, D, W>(
            context,
            (table, pool),
            (span + 1).min(spans - 1),
        );
        let from = span - span.min(reach);
        for at in 0..(blocks - from).min(QueryBlocks::<All, KvHeads>::SIZE) {
            let block = from + at;
            for _ in 0..(opening * below(0, block)).min(1) {
                land(context, query, &mut sequence.queries, block);
            }
            let diagonal = block + skew;
            let limit = (span + 1 - (span + 1).min(diagonal)).min(NEXT);
            let last = 1 - below(span + 1, (block + reach + 1).min(spans));
            pair(
                context,
                scale,
                &mut sequence,
                (block, limit),
                (opening, last),
                &mut *emit,
            );
        }
        landed = next;
    }
}

fn begin<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    W: AxisName,
>(
    context: &mut Device,
    (query, table, slots, pool): (
        &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
        &Table<W, Chips>,
        &SlotTable<W, Chips>,
        &Blocks<KvHeads, Head, D, Chips>,
    ),
    offset: usize,
) -> (
    Sequence<Chips, All, KvHeads, Groups, Head>,
    Landed<D, Chips, KvHeads, Head>,
) {
    let mut ones = Values::<Chips, KvHeads, Head>::new();
    ones.view_mut()
        .memset(const { bf16::from_f32(1.0) }, &mut context.sub);
    let spaced: Spaced<Chips, KvHeads> =
        slot_window::<W, Chips, Keys<KvHeads>>(slots, 0).to_dm(&mut context.tdma);
    let parity = offset % 2;
    let placed: Placed<Chips, KvHeads> =
        slot_window::<W, Chips, Queries<KvHeads>>(slots, offset - parity).to_dm(&mut context.tdma);
    let first = gathered::<Chips, KvHeads, Head, D, W>(context, (table, pool), 0);
    let mut sequence = Sequence {
        queries: Queried::new(),
        positions: Positions::new(),
        excess: Excess::new(),
        keys: Key::new(),
        values: ones,
        peaks: Peaks::new(),
        products: Products::new(),
    };
    land(context, query, &mut sequence.queries, 0);
    positions(context, &spaced, &mut sequence.positions);
    mask_none(context, &sequence.positions, &mut sequence.excess);
    for _ in 0..1 - parity {
        diagonal::<Chips, KvHeads, 0>(context, &sequence.positions, &mut sequence.excess, &placed);
    }
    for _ in 0..parity {
        diagonal::<Chips, KvHeads, 1>(context, &sequence.positions, &mut sequence.excess, &placed);
    }
    (sequence, first)
}

fn land<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    query: &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
    queries: &mut Queried<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) {
    let row = block * Queries::<KvHeads>::SIZE;
    window::<bf16, Chips, All, m![KvHeads, Groups, Head], Queries<KvHeads>>(query, row).to_dm_view(
        &mut context.tdma,
        queries
            .view_mut()
            .tile::<m![{ B<All, KvHeads> }], 1, BlockRowsSlot<All, KvHeads, Groups, Head>>(block),
    );
}

fn mask_none<Chips: M + 'static, KvHeads: AxisName>(
    context: &mut Device,
    positions: &Positions<Chips, KvHeads>,
    excess: &mut Excess<Chips, KvHeads>,
) {
    type Of<KvHeads> = m![{ L } = 1 #{!} ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }];
    let width = Keys::<KvHeads>::SIZE as i32;
    context
        .main
        .begin(positions.view())
        .fetch::<m![{ Q<KvHeads> } % 4, { K<KvHeads> } / 8], m![{ K<KvHeads> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, { K<KvHeads> } / 8], m![{ K<KvHeads> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, width - 1)
        .vector_final()
        .commit_trim::<m![{ K<KvHeads> } % 8]>()
        .commit_view(excess.view_mut().tile::<m![{ L }], 1, Of<KvHeads>>(NONE));
}

fn diagonal<Chips: M + 'static, KvHeads: AxisName, const P: i32>(
    context: &mut Device,
    positions: &Positions<Chips, KvHeads>,
    excess: &mut Excess<Chips, KvHeads>,
    placed: &Placed<Chips, KvHeads>,
) {
    let width = Keys::<KvHeads>::SIZE as i32;
    set_limit(context, positions, excess, placed, (DIAGONAL, P));
    set_limit(context, positions, excess, placed, (NEXT, P - width));
}

fn set_limit<Chips: M + 'static, KvHeads: AxisName>(
    context: &mut Device,
    positions: &Positions<Chips, KvHeads>,
    excess: &mut Excess<Chips, KvHeads>,
    placed: &Placed<Chips, KvHeads>,
    (plane, by): (usize, i32),
) {
    type Of<KvHeads> = m![{ L } = 1 #{!} ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }];
    let rows: Bound<Chips, KvHeads> = context
        .main
        .begin(placed.view())
        .fetch::<m![{ Q<KvHeads> } % 4], m![1 # 8]>()
        .collect::<m![{ Q<KvHeads> } % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, by)
        .vector_final()
        .to_vrf(&mut context.sub);
    context
        .main
        .begin(positions.view())
        .fetch::<m![{ Q<KvHeads> } % 4, { K<KvHeads> } / 8], m![{ K<KvHeads> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, { K<KvHeads> } / 8], m![{ K<KvHeads> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &rows)
        .vector_final()
        .commit_trim::<m![{ K<KvHeads> } % 8]>()
        .commit_view(excess.view_mut().tile::<m![{ L }], 1, Of<KvHeads>>(plane));
}

fn gathered<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    W: AxisName,
>(
    context: &mut Device,
    (table, pool): (&Table<W, Chips>, &Blocks<KvHeads, Head, D, Chips>),
    span: usize,
) -> Landed<D, Chips, KvHeads, Head> {
    // SAFETY: table offsets address whole blocks of this layer's cache.
    let landed: DmTensor<
        D,
        Chips,
        Cluster<KvHeads>,
        Landing<KvHeads>,
        m![Block % 4, KeyValue, Head],
    > = unsafe {
        pool.tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries::<Chips, KvHeads, W>(table, span))
            .unchecked()
            .to_dm(&mut context.tdma)
    };
    // SAFETY: a block's 16 tokens are 4 slices x 4 tokens in `Spread`.
    unsafe { landed.reshape() }
}

fn pair<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    scale: f32,
    sequence: &mut Sequence<Chips, All, KvHeads, Groups, Head>,
    (block, limit): (usize, usize),
    (first, last): (usize, usize),
    emit: &mut impl FnMut(&mut Device, &Product<Chips, KvHeads, Groups, Head>, usize),
) {
    let hidden = hidden::<Chips, KvHeads, Groups>(context, &sequence.excess, limit);
    let register: QueryRegister<Chips, KvHeads, Groups, Head> = context
        .sub
        .begin(
            sequence
                .queries
                .view()
                .tile::<m![{ B<All, KvHeads> }], 1, BlockRows<All, KvHeads, Groups, Head>>(block),
        )
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, Head / 16],
            m![Head % 16],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, Head / 16],
            m![Head % 16],
        >()
        .to_trf();
    let mut raw = Scores::<Chips, KvHeads, Groups>::new();
    scores(context, (&sequence.keys, &register), &mut raw);
    let peak = peaks(context, scale, (&raw, &hidden));
    for _ in 0..first {
        let top = operand::<Chips, KvHeads, Groups, _>(context, peak.view());
        for _ in 0..1 - last {
            record(context, &peak, &mut sequence.peaks, block);
        }
        let product = weighted(context, scale, &sequence.values, (&raw, &hidden, &top));
        for _ in 0..last {
            emit(context, &product, block);
        }
        for _ in 0..1 - last {
            keep(context, &product, &mut sequence.products, block);
        }
    }
    for _ in 0..1 - first {
        let (top, share) = raise(context, &peak, &mut sequence.peaks, block);
        let product = weighted(context, scale, &sequence.values, (&raw, &hidden, &top));
        let merged = merge(context, (&sequence.products, block), (&product, &share));
        for _ in 0..last {
            emit(context, &merged, block);
        }
        for _ in 0..1 - last {
            keep(context, &merged, &mut sequence.products, block);
        }
    }
}

fn raise<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    peak: &Peak<Chips, KvHeads, Groups>,
    peaks: &mut Peaks<Chips, QAxis, KvHeads, Groups>,
    block: usize,
) -> (Top<Chips, KvHeads, Groups>, Share<Chips, KvHeads, Groups>) {
    let held = operand::<Chips, KvHeads, Groups, _>(
        context,
        peaks
            .view()
            .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
    );
    let raised: Peak<Chips, KvHeads, Groups> = context
        .main
        .begin(peak.view())
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &held)
        .vector_final()
        .commit_trim::<m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit();
    let top = operand::<Chips, KvHeads, Groups, _>(context, raised.view());
    let kept: Peak<Chips, KvHeads, Groups> = context
        .main
        .begin(
            peaks
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
        )
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Q<KvHeads> } % 2, Groups / 2, Groups % 2],
            m![{ Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_fp_binary(FpBinaryOp::SubF, &top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<
            m![{ Q<KvHeads> } % 2, Groups / 2],
            m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2],
        >()
        .vector_final()
        .commit_trim::<m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit();
    record(context, &raised, peaks, block);
    let share = context
        .sub
        .begin(kept.view())
        .fetch::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
        .to_vrf();
    (top, share)
}

fn weighted<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    scale: f32,
    values: &Values<Chips, KvHeads, Head>,
    (raw, hidden, top): (
        &Scores<Chips, KvHeads, Groups>,
        &Hidden<Chips, KvHeads, Groups>,
        &Top<Chips, KvHeads, Groups>,
    ),
) -> Product<Chips, KvHeads, Groups, Head> {
    let mut weights = Weights::<Chips, KvHeads, Groups>::new();
    masked(context, (raw, hidden))
        .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (top, -scale))
        .vector_fp_unary(FpUnaryOp::NegExp)
        .vector_widen_concat::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ K<KvHeads> } % 8 # 16]>()
        .commit_trim::<m![{ K<KvHeads> } % 8]>()
        .commit_view(weights.view_mut());
    let register: WeightRegister<Chips, KvHeads, Groups> = context
        .sub
        .begin(weights.view())
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 16],
            m![{ K<KvHeads> } % 16],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 16],
            m![{ K<KvHeads> } % 16],
        >()
        .to_trf();
    let mut product = Product::<Chips, KvHeads, Groups, Head>::new();
    weigh(context, (values, &register), &mut product);
    product
}

fn below(value: usize, bound: usize) -> usize {
    (bound - value.min(bound)).min(1)
}

fn decode<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
    E: M,
    F: M,
>(
    context: &mut Device,
    (key, value): (
        DmTensorView<'_, R, Chips, Cluster<KvHeads>, Spread<KvHeads>, E>,
        DmTensorView<'_, R, Chips, Cluster<KvHeads>, Spread<KvHeads>, F>,
    ),
    (keys, values): (
        &mut Key<Chips, KvHeads, Head>,
        &mut Values<Chips, KvHeads, Head>,
    ),
) {
    decode_keys(context, key, keys);
    context
        .main
        .begin(value)
        .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(channels(values));
}

fn decode_live<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
    E: M,
    F: M,
>(
    context: &mut Device,
    (key, value): (
        DmTensorView<'_, R, Chips, Cluster<KvHeads>, Spread<KvHeads>, E>,
        DmTensorView<'_, R, Chips, Cluster<KvHeads>, Spread<KvHeads>, F>,
    ),
    (keys, values): (
        &mut Key<Chips, KvHeads, Head>,
        &mut Values<Chips, KvHeads, Head>,
    ),
    dead: &Dead<Chips, KvHeads, Head>,
) {
    decode_keys(context, key, keys);
    context
        .main
        .begin(value)
        .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_tagged(dead)
        .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(HIDDEN, 0.0f32))
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(channels(values));
}

fn decode_keys<
    Chips: M + 'static,
    KvHeads: AxisName,
    Head: AxisName,
    R: MaterializableScalar + FetchCast<f32>,
    E: M,
>(
    context: &mut Device,
    key: DmTensorView<'_, R, Chips, Cluster<KvHeads>, Spread<KvHeads>, E>,
    keys: &mut Key<Chips, KvHeads, Head>,
) {
    context
        .main
        .begin(key)
        .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(keys.view_mut());
}

fn channels<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    values: &mut Values<Chips, KvHeads, Head>,
) -> DmTensorViewMut<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Spread<KvHeads>,
    m![{ K<KvHeads> } % 4, Head #{!} ({ C<Head> })],
> {
    // SAFETY: value channels precede the 32 ones channels in `C<Head>`.
    unsafe {
        values
            .view_mut()
            .reshape::<Chips, Cluster<KvHeads>, Spread<KvHeads>, m![
                { K<KvHeads> } % 4,
                Head #{!} ({ C<Head> })
            ]>()
    }
}

fn entries<Chips: M + 'static, KvHeads: AxisName, W: AxisName>(
    table: &Table<W, Chips>,
    span: usize,
) -> HbmTensor<i32, Chips, m![{ K<KvHeads> } / Block]> {
    type Span<KvHeads, W> = m![{ Symbol<Spans<KvHeads, W>> }];
    // SAFETY: span entries are contiguous in `table`.
    unsafe {
        table
            .view()
            .reshape::<Chips, m![{ Span<KvHeads, W> }, { K<KvHeads> } / Block]>()
            .tile::<
                Span<KvHeads, W>,
                1,
                m![{ Span<KvHeads, W> } = 1 # ({ Span<KvHeads, W> }), { K<KvHeads> } / Block],
            >(span)
            .alias()
    }
}

fn tokens<R: Scalar, Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    landed: &Landed<R, Chips, KvHeads, Head>,
    kv: usize,
) -> DmTensorView<
    '_,
    R,
    Chips,
    Cluster<KvHeads>,
    Spread<KvHeads>,
    m![{ K<KvHeads> } % 4, KeyValue = 1 # 2, Head],
> {
    landed
        .view()
        .tile::<m![KeyValue], 1, m![{ K<KvHeads> } % 4, KeyValue = 1 # 2, Head]>(kv)
}

fn window<D: MaterializableScalar, Chips: M + 'static, All: AxisName, E: M, X: AxisName>(
    rows: &HbmTensor<D, Chips, m![All, { E }]>,
    row: usize,
) -> HbmTensorView<'_, D, Chips, m![{ Symbol<X> } # All, { E }]> {
    const { assert!(matches!(X::SIZE, 256 | 512 | 1024)) };
    if const { X::SIZE == 256 } {
        fixed::<D, Chips, All, E, X, 256>(rows, row)
    } else if const { X::SIZE == 512 } {
        fixed::<D, Chips, All, E, X, 512>(rows, row)
    } else {
        fixed::<D, Chips, All, E, X, 1024>(rows, row)
    }
}

fn fixed<
    D: MaterializableScalar,
    Chips: M + 'static,
    All: AxisName,
    E: M,
    X: AxisName,
    const N: usize,
>(
    rows: &HbmTensor<D, Chips, m![All, { E }]>,
    row: usize,
) -> HbmTensorView<'_, D, Chips, m![{ Symbol<X> } # All, { E }]> {
    // SAFETY: relabels tiled rows to `X # All`.
    unsafe {
        rows.view()
            .tile::<m![All], N, m![All = { N } # All, { E }]>(row)
            .reshape::<Chips, m![{ Symbol<X> } # All, { E }]>()
    }
}

fn window_mut<D: MaterializableScalar, Chips: M + 'static, All: AxisName, E: M, X: AxisName>(
    rows: &mut HbmTensor<D, Chips, m![All, { E }]>,
    row: usize,
) -> HbmTensorViewMut<'_, D, Chips, m![{ Symbol<X> } #{!} All, { E }]> {
    const { assert!(matches!(X::SIZE, 256 | 512 | 1024)) };
    if const { X::SIZE == 256 } {
        fixed_mut::<D, Chips, All, E, X, 256>(rows, row)
    } else if const { X::SIZE == 512 } {
        fixed_mut::<D, Chips, All, E, X, 512>(rows, row)
    } else {
        fixed_mut::<D, Chips, All, E, X, 1024>(rows, row)
    }
}

fn fixed_mut<
    D: MaterializableScalar,
    Chips: M + 'static,
    All: AxisName,
    E: M,
    X: AxisName,
    const N: usize,
>(
    rows: &mut HbmTensor<D, Chips, m![All, { E }]>,
    row: usize,
) -> HbmTensorViewMut<'_, D, Chips, m![{ Symbol<X> } #{!} All, { E }]> {
    // SAFETY: relabels tiled mutable rows to `X #{!} All`.
    unsafe {
        rows.view_mut()
            .tile::<m![All], N, m![All = { N } #{!} All, { E }]>(row)
            .reshape::<Chips, m![{ Symbol<X> } #{!} All, { E }]>()
    }
}

fn slot_window<W: AxisName, Chips: M + 'static, X: AxisName>(
    slots: &SlotTable<W, Chips>,
    at: usize,
) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<X> } # ({ Symbol<Slots<W>> })]> {
    const { assert!(matches!(X::SIZE, 256 | 512 | 1024)) };
    if const { X::SIZE == 256 } {
        slot_fixed::<W, Chips, X, 256>(slots, at)
    } else if const { X::SIZE == 512 } {
        slot_fixed::<W, Chips, X, 512>(slots, at)
    } else {
        slot_fixed::<W, Chips, X, 1024>(slots, at)
    }
}

fn slot_fixed<W: AxisName, Chips: M + 'static, X: AxisName, const N: usize>(
    slots: &SlotTable<W, Chips>,
    at: usize,
) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<X> } # ({ Symbol<Slots<W>> })]> {
    type P<W> = m![{ Symbol<Slots<W>> }];
    // SAFETY: identity positions read in order.
    unsafe {
        slots
            .view()
            .reshape::<Chips, P<W>>()
            .tile::<P<W>, N, m![{ P<W> } = { N } # ({ P<W> })]>(at)
            .reshape::<Chips, m![{ Symbol<X> } # ({ P<W> })]>()
    }
}

fn positions<Chips: M + 'static, KvHeads: AxisName>(
    context: &mut Device,
    spaced: &Spaced<Chips, KvHeads>,
    positions: &mut Positions<Chips, KvHeads>,
) {
    context
        .main
        .begin(spaced.view())
        .fetch::<m![1], m![{ K<KvHeads> } % 4]>()
        .switch::<Slices<KvHeads>, m![{ K<KvHeads> } / 4]>(SwitchConfig::Broadcast01 {
            slice1: HeadSlices::<KvHeads>::SIZE,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![{ K<KvHeads> } / 4], m![{ K<KvHeads> } % 4 # 8]>()
        .commit_trim::<m![{ K<KvHeads> } % 4]>()
        .commit_view(positions.view_mut());
}

fn dead<Chips: M + 'static, KvHeads: AxisName, Head: AxisName, W: AxisName>(
    context: &mut Device,
    (slots, end): (&SlotTable<W, Chips>, usize),
) -> Dead<Chips, KvHeads, Head> {
    let at = Keys::<KvHeads>::SIZE - end;
    let parity = at % 2;
    let shifted: Spaced<Chips, KvHeads> =
        slot_window::<W, Chips, Keys<KvHeads>>(slots, at - parity).to_dm(&mut context.tdma);
    let mut expanded = Channelled::<Chips, KvHeads, Head>::new();
    for _ in 0..1 - parity {
        expand::<Chips, KvHeads, Head, 0>(context, &shifted, &mut expanded);
    }
    for _ in 0..parity {
        expand::<Chips, KvHeads, Head, 1>(context, &shifted, &mut expanded);
    }
    context
        .main
        .begin(expanded.view())
        .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut context.sub)
}

fn expand<Chips: M + 'static, KvHeads: AxisName, Head: AxisName, const P: i32>(
    context: &mut Device,
    shifted: &Spaced<Chips, KvHeads>,
    expanded: &mut Channelled<Chips, KvHeads, Head>,
) {
    let width = Keys::<KvHeads>::SIZE as i32;
    let distance: VrfTensor<
        i32,
        Chips,
        Cluster<KvHeads>,
        Spread<KvHeads>,
        m![{ K<KvHeads> } % 4, 1 # 8],
    > = context
        .main
        .begin(shifted.view())
        .fetch::<m![{ K<KvHeads> } % 4], m![1 # 8]>()
        .collect::<m![{ K<KvHeads> } % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, width - 1 - P)
        .vector_final()
        .to_vrf(&mut context.sub);
    let mut zeros = Channelled::<Chips, KvHeads, Head>::new();
    zeros.view_mut().memset(0, &mut context.sub);
    context
        .main
        .begin(zeros.view())
        .fetch::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .collect::<m![{ K<KvHeads> } % 4, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxpSat, &distance)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit_view(expanded.view_mut());
}

fn hidden<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    excess: &Excess<Chips, KvHeads>,
    limit: usize,
) -> Hidden<Chips, KvHeads, Groups> {
    context
        .main
        .begin(excess.view().tile::<m![{ L }], 1, m![
            { L } = 1 # ({ L }),
            { Q<KvHeads> } % 4,
            { K<KvHeads> }
        ]>(limit))
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut context.sub)
}

fn scores<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    (key, queries): (
        &Key<Chips, KvHeads, Head>,
        &QueryRegister<Chips, KvHeads, Groups, Head>,
    ),
    scores: &mut Scores<Chips, KvHeads, Groups>,
) {
    context
        .main
        .begin(key.view())
        .fetch::<m![Head / 8], m![{ K<KvHeads> } % 4, Head % 8]>()
        .switch::<Slices<KvHeads>, m![{ K<KvHeads> } / 4, Head / 8]>(SwitchConfig::Broadcast01 {
            slice1: Keys::<KvHeads>::SIZE / 4,
            slice0: 1,
            time0: Head::SIZE / 8,
        })
        .collect::<
            m![{ K<KvHeads> } / 4, Head / 8, { K<KvHeads> } % 4 / 2],
            m![{ K<KvHeads> } % 2, Head % 8],
        >()
        .contract_outer::<
            m![{ K<KvHeads> } / 4, Head / 8, { Q<KvHeads> } % 4 / 2],
            m![{ K<KvHeads> } % 4, Head % 8],
            _,
            _,
            _,
        >(queries)
        .contract_packet::<m![{ K<KvHeads> } % 4]>()
        .contract_time::<m![{ K<KvHeads> } / 4, { Q<KvHeads> } % 4 / 2]>()
        .contract_lane::<
            m![{ K<KvHeads> } / 4, { Q<KvHeads> } % 4 / 2, { Q<KvHeads> } % 2, Groups],
            m![{ K<KvHeads> } % 4 # 8],
        >(LaneMode::Sequential)
        .commit_trim::<m![{ K<KvHeads> } % 4]>()
        .commit_view(scores.view_mut());
}

fn masked<'l, Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &'l mut Device,
    (scores, hidden): (
        &'l Scores<Chips, KvHeads, Groups>,
        &Hidden<Chips, KvHeads, Groups>,
    ),
) -> Masked<'l, Chips, KvHeads, Groups> {
    let tagged = context
        .main
        .begin(scores.view())
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .vector_init()
        .vector_tagged(hidden);
    VectorTensor::<_, _, f32, _, _, _, _, _, _, _, _, _>::vector_logic_with_mode(
        tagged,
        LogicBinaryOpF32::BitAnd,
        BinaryArgMode::Mode11,
        Branched::imm(HIDDEN, f32::from_bits(LOWEST)),
    )
    .vector_narrow_split::<
        m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 4],
        m![{ K<KvHeads> } % 4],
    >()
}

fn peaks<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    scale: f32,
    (scores, hidden): (
        &Scores<Chips, KvHeads, Groups>,
        &Hidden<Chips, KvHeads, Groups>,
    ),
) -> Peak<Chips, KvHeads, Groups> {
    masked(context, (scores, hidden))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_intra_slice_reduce::<
            Keys<KvHeads>,
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit()
}

fn operand<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, E: M>(
    context: &mut Device,
    peak: DmTensorView<'_, f32, Chips, Cluster<KvHeads>, Slices<KvHeads>, E>,
) -> Top<Chips, KvHeads, Groups> {
    context
        .sub
        .begin(peak)
        .fetch::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .collect::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .to_vrf()
}

fn record<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>(
    context: &mut Device,
    peak: &Peak<Chips, KvHeads, Groups>,
    peaks: &mut Peaks<Chips, QAxis, KvHeads, Groups>,
    block: usize,
) {
    context
        .main
        .begin(peak.view())
        .fetch::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .collect::<m![{ Q<KvHeads> } % 2, Groups / 2], m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit_trim::<m![Groups % 2, { Q<KvHeads> } % 4 / 2, 1 # 2]>()
        .commit_view(
            peaks
                .view_mut()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeakSlot<QAxis, KvHeads, Groups>>(block),
        );
}

fn weigh<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    (value, weights): (
        &Values<Chips, KvHeads, Head>,
        &WeightRegister<Chips, KvHeads, Groups>,
    ),
    product: &mut Product<Chips, KvHeads, Groups, Head>,
) {
    context
        .main
        .begin(value.view())
        .fetch::<m![{ C<Head> } / 32, { K<KvHeads> } % 4], m![{ C<Head> } % 32]>()
        .switch::<Slices<KvHeads>, m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4]>(
            SwitchConfig::Broadcast01 {
                slice1: Keys::<KvHeads>::SIZE / 4,
                slice0: 1,
                time0: 4,
            },
        )
        .collect::<
            m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4, { C<Head> } % 32 / 16],
            m![{ C<Head> } % 16],
        >()
        .contract_outer::<
            m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4, { Q<KvHeads> } % 4 / 2],
            m![{ C<Head> } % 32],
            _,
            _,
            _,
        >(weights)
        .contract_packet::<m![{ C<Head> } % 32]>()
        .contract_time::<m![{ C<Head> } / 32, { Q<KvHeads> } % 4 / 2]>()
        .contract_lane::<
            m![
                { C<Head> } / 32,
                { Q<KvHeads> } % 4 / 2,
                { Q<KvHeads> } % 2,
                Groups,
                { C<Head> } % 32 / 8
            ],
            m![{ C<Head> } % 8],
        >(LaneMode::Sequential)
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit_view(product.view_mut());
}

fn keep<
    Chips: M + 'static,
    QAxis: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    context: &mut Device,
    product: &Product<Chips, KvHeads, Groups, Head>,
    products: &mut Products<Chips, QAxis, KvHeads, Groups, Head>,
    block: usize,
) {
    context
        .main
        .begin(product.view())
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit_view(
            products
                .view_mut()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockProductSlot<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
        );
}

fn merge<
    Chips: M + 'static,
    QAxis: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    context: &mut Device,
    (products, block): (&Products<Chips, QAxis, KvHeads, Groups, Head>, usize),
    (product, share): (
        &Product<Chips, KvHeads, Groups, Head>,
        &Share<Chips, KvHeads, Groups>,
    ),
) -> Product<Chips, KvHeads, Groups, Head> {
    let scaled: Product<Chips, KvHeads, Groups, Head> = context
        .main
        .begin(
            products
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockProduct<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
        )
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 4], m![{ C<Head> } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), share)
        .vector_widen_concat::<m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit();
    context
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(scaled.view(), product.view())
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, Term, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, Term, { C<Head> } / 8], m![{ C<Head> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Q<KvHeads> } % 4, Groups, { C<Head> } / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit()
}

fn normalize<
    Chips: M + 'static,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
>(
    context: &mut Device,
    product: &Product<Chips, KvHeads, Groups, Head>,
    (output, block): (
        &mut HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
        usize,
    ),
) {
    let ones = product
        .view()
        .tile::<m![{ C<Head> }], 8, m![{ Q<KvHeads> } % 4, Groups, { C<Head> } = 8 # ({ C<Head> })]>(
            Head::SIZE,
        );
    // SAFETY: every ones channel carries the row's mass.
    let mass = unsafe {
        ones.reshape::<Chips, Cluster<KvHeads>, Slices<KvHeads>, m![
            { Q<KvHeads> } % 4,
            Groups,
            [1 # 8] # ({ C<Head> })
        ]>()
    };
    let total: Share<Chips, KvHeads, Groups> = context
        .sub
        .begin(mass)
        .fetch::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
        .to_vrf();
    // SAFETY: value channels precede the ones channels.
    let values = unsafe {
        product
            .view()
            .reshape::<Chips, Cluster<KvHeads>, Slices<KvHeads>, m![
                { Q<KvHeads> } % 4,
                Groups,
                Head # ({ C<Head> })
            ]>()
    };
    let attended: Normalized<Chips, KvHeads, Groups, Head> = context
        .main
        .begin(values)
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Q<KvHeads> } % 4, Groups, Head / 4], m![Head % 4]>()
        .vector_fp_div(&total)
        .vector_widen_concat::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();
    let row = block * Queries::<KvHeads>::SIZE;
    attended.view().to_hbm_view(
        &mut context.tdma,
        window_mut::<bf16, Chips, All, m![KvHeads, Groups, Head], Queries<KvHeads>>(output, row),
    );
}

#[allow(clippy::too_many_arguments)]
fn normalize_static_spill<
    Chips: M + 'static,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    QueriesW: AxisName,
    QAxis: AxisName,
    Out: AxisName,
>(
    context: &mut Device,
    product: &Product<Chips, KvHeads, Groups, Head>,
    inv_scale: f32,
    (codes, block): (
        &mut crate::ops::linear::stationary::halves::LocalHeadSpill<
            QAxis,
            QueriesW,
            Out,
            All,
            Chips,
        >,
        usize,
    ),
) {
    use crate::ops::linear::stationary::{PartInputs, Wide};
    type Ch<QAxis, Out> = Symbol<PartInputs<QAxis, Out>>;
    let ones = product
        .view()
        .tile::<m![{ C<Head> }], 8, m![{ Q<KvHeads> } % 4, Groups, { C<Head> } = 8 # ({ C<Head> })]>(
            Head::SIZE,
        );
    // SAFETY: every ones channel carries the row's mass.
    let mass = unsafe {
        ones.reshape::<Chips, Cluster<KvHeads>, Slices<KvHeads>, m![
            { Q<KvHeads> } % 4,
            Groups,
            [1 # 8] # ({ C<Head> })
        ]>()
    };
    let total: Share<Chips, KvHeads, Groups> = context
        .sub
        .begin(mass)
        .fetch::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
        .to_vrf();
    // SAFETY: value channels precede the ones channels.
    let values = unsafe {
        product
            .view()
            .reshape::<Chips, Cluster<KvHeads>, Slices<KvHeads>, m![
                { Q<KvHeads> } % 4,
                Groups,
                Head # ({ C<Head> })
            ]>()
    };
    let attended: DmTensor<
        f8e4m3,
        Chips,
        Cluster<KvHeads>,
        Slices<KvHeads>,
        m![{ Q<KvHeads> } % 4, Groups, Head],
    > = context
        .main
        .begin(values)
        .fetch::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
        .collect::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Q<KvHeads> } % 4, Groups, Head / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_scale)
        .vector_fp_div(&total)
        .vector_widen_concat::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![Head % 8 # 32]>()
        .commit_trim::<m![Head % 8]>()
        .commit();
    let grouped: DmTensor<
        f8e4m3,
        Chips,
        Cluster<KvHeads>,
        Slices<KvHeads>,
        m![Groups, Head / ({ Ch<QAxis, Out> }), { Q<KvHeads> } % 4, Head % ({ Ch<QAxis, Out> })],
    > = context
        .main
        .begin(attended.view())
        .fetch::<
            m![Groups, Head / ({ Ch<QAxis, Out> }), { Q<KvHeads> } % 4, Head % ({ Ch<QAxis, Out> }) / 32],
            m![Head % 32],
        >()
        .collect::<
            m![Groups, Head / ({ Ch<QAxis, Out> }), { Q<KvHeads> } % 4, Head % ({ Ch<QAxis, Out> }) / 32],
            m![Head % 32],
        >()
        .commit_trim::<m![Head % 32]>()
        .commit();
    // SAFETY: `All / Wide == B * (Q / Wide)` and `QueriesW / Ch == KvHeads * Groups * (Head / Ch)`.
    let dst = unsafe {
        codes.view_mut().reshape::<Chips, m![
            { B<All, KvHeads> },
            { Q<KvHeads> } / Wide,
            KvHeads,
            Groups,
            Head / ({ Ch<QAxis, Out> }),
            { Q<KvHeads> } % Wide,
            Head % ({ Ch<QAxis, Out> })
        ]>()
    }
    .tile::<m![{ B<All, KvHeads> }], 1, m![
        { B<All, KvHeads> } = 1 #{!} ({ B<All, KvHeads> }),
        { Q<KvHeads> } / Wide,
        KvHeads,
        Groups,
        Head / ({ Ch<QAxis, Out> }),
        { Q<KvHeads> } % Wide,
        Head % ({ Ch<QAxis, Out> })
    ]>(block);
    grouped.view().to_hbm_view(&mut context.tdma, dst);
}
