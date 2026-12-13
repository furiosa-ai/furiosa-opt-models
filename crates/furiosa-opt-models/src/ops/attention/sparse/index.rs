//! Per-query Top-K history entry selection over paged index keys.
//!
//! - Scores each candidate entry with `sum_h w[r, h] * ReLU(q[r, h] · k[e])` over `IndexHeads`
//!   heads of width `IndexDim`.
//! - Encodes each score into a strictly distinct monotone `i32` key breaking equal scores toward
//!   earlier entries, finds the exact `TOP_K`-th key by bit bisection, and compacts the selected
//!   entry indices and visibility masks.

use crate::load::Load;
use crate::schedule::algebra::{Method, Quant, Transfer};
use crate::tensor::mapping::{BroadcastClusters as Cluster, BroadcastSlices as Slices};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};
use furiosa_opt_core::{Context, Mapping};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

const _: () = {
    assert!(rank_bits(8) == 3);
    assert!(key_bits(8) == 19);
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Five-level DM hardware placement for per-row Top-K index selection across `Chips`.
pub struct IndexMap<Rows, IndexHeads, IndexDim, Chips = Chip>(
    PhantomData<(Rows, IndexHeads, IndexDim, Chips)>,
);

impl<Rows: AxisName, IndexHeads: AxisName, IndexDim: AxisName, Chips: M> Mapping
    for IndexMap<Rows, IndexHeads, IndexDim, Chips>
{
    type Sequence = m![Rows];
    type Chip = Chips;
    type Cluster = Cluster;
    type Slice = Slices;
    type InSlice = m![IndexHeads, IndexDim];
}

#[derive(Clone, Debug)]
struct IndexHeadsPad<H>(PhantomData<H>);

impl<H: AxisName> AxisName for IndexHeadsPad<H> {
    const NAME: Ident = Ident::new("IndexHeadsPad");
    const SIZE: usize = H::SIZE.div_ceil(8) * 8;
}

#[derive(Clone, Debug)]
struct EntryChunk<Entries>(PhantomData<Entries>);

impl<Entries: AxisName> AxisName for EntryChunk<Entries> {
    const NAME: Ident = Ident::new("IndexEntryChunk");
    const SIZE: usize = {
        assert!(Entries::SIZE > 0 && Entries::SIZE.is_multiple_of(8));
        let mut c = if Entries::SIZE < 512 {
            Entries::SIZE
        } else {
            512
        };
        while c > 8 && !Entries::SIZE.is_multiple_of(c) {
            c -= 8;
        }
        c
    };
}

#[derive(Clone, Debug)]
struct EntryChunks<Entries>(PhantomData<Entries>);

impl<Entries: AxisName> AxisName for EntryChunks<Entries> {
    const NAME: Ident = Ident::new("IndexEntryChunks");
    const SIZE: usize = Entries::SIZE / EntryChunk::<Entries>::SIZE;
}

#[derive(Clone, Debug)]
struct RowWave<Rows, Entries>(PhantomData<(Rows, Entries)>);

impl<Rows: AxisName, Entries: AxisName> AxisName for RowWave<Rows, Entries> {
    const NAME: Ident = Ident::new("IndexRowWave");
    const SIZE: usize = {
        let chunks = EntryChunks::<Entries>::SIZE;
        assert!(chunks > 0 && chunks <= 256);
        let max_half = 256 / chunks;
        let max_wave = max_half * 2;
        let mut w = if Rows::SIZE < max_wave {
            Rows::SIZE
        } else {
            max_wave
        };
        while w > 1 && !Rows::SIZE.is_multiple_of(w) {
            w -= 1;
        }
        w
    };
}

#[derive(Clone, Debug)]
struct WaveHalf<W>(PhantomData<W>);

impl<W: AxisName> AxisName for WaveHalf<W> {
    const NAME: Ident = Ident::new("IndexWaveHalf");
    const SIZE: usize = {
        if W::SIZE >= 2 && W::SIZE.is_multiple_of(2) {
            W::SIZE / 2
        } else {
            W::SIZE
        }
    };
}

#[derive(Clone, Debug)]
struct ChunkPad<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ChunkPad<W> {
    const NAME: Ident = Ident::new("IndexChunkPad");
    const SIZE: usize = 256 / WaveHalf::<W>::SIZE;
}

#[derive(Clone, Debug)]
struct WaveClusters<W>(PhantomData<W>);

impl<W: AxisName> AxisName for WaveClusters<W> {
    const NAME: Ident = Ident::new("IndexWaveClusters");
    const SIZE: usize = W::SIZE / WaveHalf::<W>::SIZE;
}

#[derive(Clone, Debug)]
struct PrefixWave<const W: usize>;

impl<const W: usize> AxisName for PrefixWave<W> {
    const NAME: Ident = Ident::new("IndexPrefixWave");
    const SIZE: usize = W;
}

#[derive(Clone, Debug)]
struct SelectRatio<Entries, const TOP_K: usize>(PhantomData<Entries>);

impl<Entries: AxisName, const TOP_K: usize> AxisName for SelectRatio<Entries, TOP_K> {
    const NAME: Ident = Ident::new("IndexSelectRatio");
    const SIZE: usize = {
        assert!(Entries::SIZE >= TOP_K && Entries::SIZE.is_multiple_of(TOP_K));
        Entries::SIZE / TOP_K
    };
}

#[derive(Clone, Debug)]
struct PickedChunk<Entries, const TOP_K: usize>(PhantomData<Entries>);

impl<Entries: AxisName, const TOP_K: usize> AxisName for PickedChunk<Entries, TOP_K> {
    const NAME: Ident = Ident::new("IndexPickedChunk");
    const SIZE: usize = {
        let ratio = SelectRatio::<Entries, TOP_K>::SIZE;
        let chunk = EntryChunk::<Entries>::SIZE;
        assert!(chunk.is_multiple_of(ratio) && (chunk / ratio).is_multiple_of(8));
        chunk / ratio
    };
}

type WaveCl<W> = m![W / ({ Symbol<WaveHalf<W>> }) # 2];
type ChunkSl<W, Entries> = m![
    W % ({ Symbol<WaveHalf<W>> }),
    Entries / ({ Symbol<EntryChunk<Entries>> }) # ({ Symbol<ChunkPad<W>> })
];
type PickedSl<W, Entries, const TOP_K: usize> = m![
    W % ({ Symbol<WaveHalf<W>> }),
    { Symbol<TopK<TOP_K>> } / ({ Symbol<PickedChunk<Entries, TOP_K>> }) # ({ Symbol<ChunkPad<W>> })
];
type RowSl<W> = m![W % ({ Symbol<WaveHalf<W>> }), 1 # ({ Symbol<ChunkPad<W>> })];
type ChunkDm<D, Chips, W, Entries, E> = DmTensor<D, Chips, WaveCl<W>, ChunkSl<W, Entries>, E>;
type ChunkVrf<D, Chips, W, Entries, E> = VrfTensor<D, Chips, WaveCl<W>, ChunkSl<W, Entries>, E>;
type RowDm<D, Chips, W, E> = DmTensor<D, Chips, WaveCl<W>, RowSl<W>, E>;
type TrfTile<Chips, W, Entries, Outer, Inner> =
    TrfTensor<bf16, Chips, WaveCl<W>, ChunkSl<W, Entries>, m![Outer % 8], m![Outer / 8, Inner]>;
type QueryRows<Rows, IndexHeads, IndexDim, Chips> =
    HbmTensor<bf16, Chips, m![Rows, IndexHeads, IndexDim]>;
type PickedDm<D, Chips, W, Entries, const TOP_K: usize> = DmTensor<
    D,
    Chips,
    WaveCl<W>,
    PickedSl<W, Entries, TOP_K>,
    m![{ Symbol<TopK<TOP_K>> } % ({ Symbol<PickedChunk<Entries, TOP_K>> })],
>;

/// Axis carrying the `K` selected history entries per query row.
#[derive(Clone, Debug)]
pub struct TopK<const K: usize>;

impl<const K: usize> AxisName for TopK<K> {
    const NAME: Ident = Ident::new("TopK");
    const SIZE: usize = K;
}

/// Axis carrying the `TOP_K / Block` selected physical page blocks per query row.
#[derive(Clone, Debug)]
pub struct TopKBlocks<const TOP_K: usize, Block>(PhantomData<Block>);

impl<const TOP_K: usize, Block: AxisName> AxisName for TopKBlocks<TOP_K, Block> {
    const NAME: Ident = Ident::new("TopKBlocks");
    const SIZE: usize = {
        assert!(
            Block::SIZE > 0 && TOP_K > 0 && TOP_K.is_multiple_of(Block::SIZE),
            "TOP_K must be a positive multiple of Block"
        );
        TOP_K / Block::SIZE
    };
}

/// Contiguous block-paged index key pool storing `Block` consecutive tokens per physical page.
#[derive(DeviceSend)]
pub struct PagedKeyBlocks<Pages: AxisName, Block: AxisName, IndexDim: AxisName, Chips: M = Chip> {
    pub blocks: HbmTensor<bf16, Chips, m![Pages, Block, IndexDim]>,
}

/// Candidate physical block page indices, ordinal block positions, and valid block counts per row.
#[derive(DeviceSend)]
pub struct BlockIndexTable<Rows: AxisName, RowBlocks: AxisName, Chips: M = Chip> {
    /// Physical page indices (`0..Pages::SIZE`) per query row and candidate block slot.
    pub pages: HbmTensor<i32, Chips, m![Rows, RowBlocks]>,
    /// Ordinal candidate block positions `0, 1, ..., RowBlocks::SIZE - 1` for visibility and tie-breaking.
    pub positions: HbmTensor<i32, Chips, m![RowBlocks]>,
    /// Number of visible candidate blocks per query row (`<= RowBlocks::SIZE`).
    pub lengths: HbmTensor<i32, Chips, m![Rows]>,
}

/// Selected Top-K physical block page indices and per-block additive visibility masks (`0.0` / `-inf`).
#[derive(DeviceSend)]
pub struct BlockSelection<Rows: AxisName, const TOP_K: usize, Block: AxisName, Chips: M = Chip> {
    pub pages: HbmTensor<i32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    pub mask: HbmTensor<f32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
}

/// Paged index key storage, one contiguous `IndexDim` vector per physical entry slot.
#[derive(DeviceSend)]
pub struct PagedKeys<IndexDim: AxisName, Chips: M = Chip> {
    pub entries: Slice<HbmTensor<bf16, Chips, m![IndexDim]>>,
}

/// Per-row index queries and head aggregation weights.
#[derive(DeviceSend)]
pub struct IndexQuery<Rows: AxisName, IndexHeads: AxisName, IndexDim: AxisName, Chips: M = Chip> {
    pub queries: QueryRows<Rows, IndexHeads, IndexDim, Chips>,
    pub weights: HbmTensor<f32, Chips, m![Rows, IndexHeads]>,
}

/// Candidate physical entry indices, ordinal positions `0..Entries`, and valid counts per row.
#[derive(DeviceSend)]
pub struct IndexTable<Rows: AxisName, Entries: AxisName, Chips: M = Chip> {
    /// Physical entry indices in paged storage, per query row and candidate slot.
    pub entries: HbmTensor<i32, Chips, m![Rows, Entries]>,
    /// Ordinal candidate positions `0, 1, ..., Entries::SIZE - 1` for visibility and tie-breaking.
    pub positions: HbmTensor<i32, Chips, m![Entries]>,
    /// Number of visible candidate entries per query row (`<= Entries::SIZE`).
    pub lengths: HbmTensor<i32, Chips, m![Rows]>,
}

/// Selected Top-K entry indices and additive visibility masks (`0.0` visible, `-inf` masked).
#[derive(DeviceSend)]
pub struct Selection<Rows: AxisName, const TOP_K: usize, Chips: M = Chip> {
    pub indices: HbmTensor<i32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]>,
    pub mask: HbmTensor<f32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]>,
}

/// Generic Top-K index selector computing weighted ReLU head scores over paged index keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct IndexSelect<const TOP_K: usize, IndexHeads, IndexDim> {
    shape: PhantomData<(IndexHeads, IndexDim)>,
}

impl<const TOP_K: usize, IndexHeads, IndexDim> IndexSelect<TOP_K, IndexHeads, IndexDim> {
    /// Constructs a Top-K index selector for `IndexHeads` heads of width `IndexDim`.
    pub const fn new() -> Self {
        Self { shape: PhantomData }
    }
}

impl<const TOP_K: usize, IndexHeads, IndexDim> Default
    for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const TOP_K: usize, IndexHeads: AxisName, IndexDim: AxisName>
    IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    fn run_live<Rows: AxisName, Entries: AxisName, Chips: M + 'static>(
        device: &mut Device,
        query: &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
        keys: &PagedKeys<IndexDim, Chips>,
        table: &IndexTable<Rows, Entries, Chips>,
        live: usize,
    ) -> Selection<Rows, TOP_K, Chips> {
        const {
            assert!(
                TOP_K > 0 && TOP_K.is_multiple_of(8),
                "TOP_K must be a positive multiple of 8"
            );
            assert!(
                Entries::SIZE >= TOP_K
                    && Entries::SIZE.is_multiple_of(8)
                    && Entries::SIZE <= (1 << 14),
                "Entries must be a multiple of 8 in TOP_K..=16384"
            );
            assert!(IndexHeads::SIZE > 0, "IndexHeads must be positive");
            assert!(
                IndexDim::SIZE > 0 && IndexDim::SIZE.is_multiple_of(32),
                "IndexDim must be a positive multiple of 32"
            );
        }

        let mut indices: HbmTensor<i32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]> =
            HbmTensor::new();
        let mut mask: HbmTensor<f32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]> = HbmTensor::new();

        if const { Rows::SIZE > 1 } && live <= 1 {
            type W = PrefixWave<1>;
            select_prefix::<TOP_K, IndexHeads, IndexDim, Rows, Entries, W, Chips>(
                device,
                query,
                keys,
                table,
                &mut indices,
                &mut mask,
            );
        } else if const {
            Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) && 16 <= RowWave::<Rows, Entries>::SIZE
        } && live <= 16
        {
            type W = PrefixWave<16>;
            select_prefix::<TOP_K, IndexHeads, IndexDim, Rows, Entries, W, Chips>(
                device,
                query,
                keys,
                table,
                &mut indices,
                &mut mask,
            );
        } else if const {
            Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) && 8 <= RowWave::<Rows, Entries>::SIZE
        } && live <= 8
        {
            type W = PrefixWave<8>;
            select_prefix::<TOP_K, IndexHeads, IndexDim, Rows, Entries, W, Chips>(
                device,
                query,
                keys,
                table,
                &mut indices,
                &mut mask,
            );
        } else if const {
            Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) && 16 <= RowWave::<Rows, Entries>::SIZE
        } && live <= 16
        {
            type W = PrefixWave<16>;
            select_prefix::<TOP_K, IndexHeads, IndexDim, Rows, Entries, W, Chips>(
                device,
                query,
                keys,
                table,
                &mut indices,
                &mut mask,
            );
        } else {
            type W<Rows, Entries> = RowWave<Rows, Entries>;
            type Ws<Rows, Entries> = Symbol<W<Rows, Entries>>;
            let waves = live.div_ceil(W::<Rows, Entries>::SIZE);
            for wave in 0..waves {
                let mut q_buf: HbmTensor<
                    bf16,
                    Chips,
                    m![Rows % ({ Ws<Rows, Entries> }), IndexHeads, IndexDim],
                > = HbmTensor::new();
                query
                    .queries
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, Entries> })], 1, m![
                        Rows / ({ Ws<Rows, Entries> }) = 1 # (Rows / ({ Ws<Rows, Entries> })),
                        Rows % ({ Ws<Rows, Entries> }),
                        IndexHeads,
                        IndexDim
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, q_buf.view_mut());
                let mut w_buf: HbmTensor<
                    f32,
                    Chips,
                    m![Rows % ({ Ws<Rows, Entries> }), IndexHeads],
                > = HbmTensor::new();
                query
                    .weights
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, Entries> })], 1, m![
                        Rows / ({ Ws<Rows, Entries> }) = 1 # (Rows / ({ Ws<Rows, Entries> })),
                        Rows % ({ Ws<Rows, Entries> }),
                        IndexHeads
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, w_buf.view_mut());
                let mut e_buf: HbmTensor<i32, Chips, m![Rows % ({ Ws<Rows, Entries> }), Entries]> =
                    HbmTensor::new();
                table
                    .entries
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, Entries> })], 1, m![
                        Rows / ({ Ws<Rows, Entries> }) = 1 # (Rows / ({ Ws<Rows, Entries> })),
                        Rows % ({ Ws<Rows, Entries> }),
                        Entries
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, e_buf.view_mut());
                let mut l_buf: HbmTensor<i32, Chips, m![Rows % ({ Ws<Rows, Entries> })]> =
                    HbmTensor::new();
                table
                    .lengths
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, Entries> })], 1, m![
                        Rows / ({ Ws<Rows, Entries> }) = 1 # (Rows / ({ Ws<Rows, Entries> })),
                        Rows % ({ Ws<Rows, Entries> })
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, l_buf.view_mut());
                let (picked_idx, picked_mask) =
                    select_wave::<TOP_K, IndexHeads, IndexDim, Entries, W<Rows, Entries>, Chips>(
                        device,
                        // SAFETY: `Rows % W` and `W` have identical contiguous row count `W::SIZE`.
                        unsafe {
                            q_buf
                                .view()
                                .reshape::<Chips, m![{ Ws<Rows, Entries> }, IndexHeads, IndexDim]>()
                        },
                        unsafe {
                            w_buf
                                .view()
                                .reshape::<Chips, m![{ Ws<Rows, Entries> }, IndexHeads]>()
                        },
                        keys,
                        unsafe {
                            e_buf
                                .view()
                                .reshape::<Chips, m![{ Ws<Rows, Entries> }, Entries]>()
                        },
                        &table.positions,
                        unsafe { l_buf.view().reshape::<Chips, m![{ Ws<Rows, Entries> }]>() },
                    );
                let idx_hbm: HbmTensor<
                    i32,
                    Chips,
                    m![{ Ws<Rows, Entries> }, { Symbol<TopK<TOP_K>> }],
                > = picked_idx.to_hbm(&mut device.tdma);
                let mask_hbm: HbmTensor<
                    f32,
                    Chips,
                    m![{ Ws<Rows, Entries> }, { Symbol<TopK<TOP_K>> }],
                > = picked_mask.to_hbm(&mut device.tdma);
                // SAFETY: `W` and `Rows % W` have identical contiguous row count `W::SIZE`.
                unsafe {
                    idx_hbm
                        .view()
                        .reshape::<Chips, m![Rows % ({ Ws<Rows, Entries> }), { Symbol<TopK<TOP_K>> }]>()
                }
                .to_hbm_view(
                    &mut device.tdma,
                    indices
                        .view_mut()
                        .tile::<m![Rows / ({ Ws<Rows, Entries> })], 1, m![
                            Rows / ({ Ws<Rows, Entries> }) = 1
                                #{!} (Rows / ({ Ws<Rows, Entries> })),
                            Rows % ({ Ws<Rows, Entries> }),
                            { Symbol<TopK<TOP_K>> }
                        ]>(wave),
                );
                unsafe {
                    mask_hbm
                        .view()
                        .reshape::<Chips, m![Rows % ({ Ws<Rows, Entries> }), { Symbol<TopK<TOP_K>> }]>()
                }
                .to_hbm_view(
                    &mut device.tdma,
                    mask.view_mut()
                        .tile::<m![Rows / ({ Ws<Rows, Entries> })], 1, m![
                            Rows / ({ Ws<Rows, Entries> }) = 1
                                #{!} (Rows / ({ Ws<Rows, Entries> })),
                            Rows % ({ Ws<Rows, Entries> }),
                            { Symbol<TopK<TOP_K>> }
                        ]>(wave),
                );
            }
        }

        Selection { indices, mask }
    }
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
>
    !Op<(
        &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
        &PagedKeys<IndexDim, Chips>,
        &IndexTable<Rows, Entries, Chips>,
    )> for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = Selection<Rows, TOP_K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, keys, table): (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "IndexSelect executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "IndexSelect requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "IndexSelect requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        Self::run_live(device, query, keys, table, Rows::SIZE)
    }
}

impl<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
>
    crate::Module<
        (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = Selection<Rows, TOP_K, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
        ),
    ) -> Selection<Rows, TOP_K, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
>
    !Op<(
        &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
        &PagedKeys<IndexDim, Chips>,
        &IndexTable<Rows, Entries, Chips>,
        &Value<Chips>,
    )> for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = Selection<Rows, TOP_K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, keys, table, live): (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "IndexSelect executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "IndexSelect requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "IndexSelect requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let count = live.extent::<m![Rows]>();
        Self::run_live(device, query, keys, table, count)
    }
}

impl<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
>
    crate::Module<
        (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = Selection<Rows, TOP_K, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
            &Value<Chips>,
        ),
    ) -> Selection<Rows, TOP_K, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

/// Number of low bits reserved to distinguish `entries` positions (`1..=14`).
#[derive(Clone, Debug)]
struct BlockChunk<RowBlocks, Block>(PhantomData<(RowBlocks, Block)>);

impl<RowBlocks: AxisName, Block: AxisName> AxisName for BlockChunk<RowBlocks, Block> {
    const NAME: Ident = Ident::new("IndexBlockChunk");
    const SIZE: usize = {
        assert!(RowBlocks::SIZE > 0 && Block::SIZE > 0);
        let target = 512 / Block::SIZE;
        let mut c = if RowBlocks::SIZE < target {
            RowBlocks::SIZE
        } else if target < 8 {
            8
        } else {
            target
        };
        while c > 8 && !RowBlocks::SIZE.is_multiple_of(c) {
            c -= 8;
        }
        assert!(
            c > 0 && RowBlocks::SIZE.is_multiple_of(c) && c.is_multiple_of(8),
            "BlockChunk must divide RowBlocks and be a multiple of 8"
        );
        c
    };
}

#[derive(Clone, Debug)]
struct BlockChunks<RowBlocks, Block>(PhantomData<(RowBlocks, Block)>);

impl<RowBlocks: AxisName, Block: AxisName> AxisName for BlockChunks<RowBlocks, Block> {
    const NAME: Ident = Ident::new("IndexBlockChunks");
    const SIZE: usize = RowBlocks::SIZE / BlockChunk::<RowBlocks, Block>::SIZE;
}

#[derive(Clone, Debug)]
struct BlockChunkTokens<RowBlocks, Block>(PhantomData<(RowBlocks, Block)>);

impl<RowBlocks: AxisName, Block: AxisName> AxisName for BlockChunkTokens<RowBlocks, Block> {
    const NAME: Ident = Ident::new("IndexBlockChunkTokens");
    const SIZE: usize = BlockChunk::<RowBlocks, Block>::SIZE * Block::SIZE;
}

#[derive(Clone, Debug)]
struct BlockRowWave<Rows, RowBlocks, Block>(PhantomData<(Rows, RowBlocks, Block)>);

impl<Rows: AxisName, RowBlocks: AxisName, Block: AxisName> AxisName
    for BlockRowWave<Rows, RowBlocks, Block>
{
    const NAME: Ident = Ident::new("IndexBlockRowWave");
    const SIZE: usize = {
        let chunks = BlockChunks::<RowBlocks, Block>::SIZE;
        assert!(chunks > 0 && chunks <= 256);
        let max_wave = (256 / chunks) * 2;
        let mut w = if Rows::SIZE < max_wave {
            Rows::SIZE
        } else {
            max_wave
        };
        while w > 1 && !Rows::SIZE.is_multiple_of(w) {
            w -= 1;
        }
        w
    };
}

#[derive(Clone, Debug)]
struct SharedBlockChunk<RowBlocks, Block>(PhantomData<(RowBlocks, Block)>);

impl<RowBlocks: AxisName, Block: AxisName> AxisName for SharedBlockChunk<RowBlocks, Block> {
    const NAME: Ident = Ident::new("IndexSharedBlockChunk");
    const SIZE: usize = {
        let base = BlockChunk::<RowBlocks, Block>::SIZE;
        if base < 16 && RowBlocks::SIZE.is_multiple_of(16) {
            16
        } else {
            base
        }
    };
}

#[derive(Clone, Debug)]
struct ChunkCount<RowBlocks, Chunk>(PhantomData<(RowBlocks, Chunk)>);

impl<RowBlocks: AxisName, Chunk: AxisName> AxisName for ChunkCount<RowBlocks, Chunk> {
    const NAME: Ident = Ident::new("IndexChunkCount");
    const SIZE: usize = RowBlocks::SIZE / Chunk::SIZE;
}

#[derive(Clone, Debug)]
struct SharedBlockRowWave<Rows, RowBlocks, Block>(PhantomData<(Rows, RowBlocks, Block)>);

impl<Rows: AxisName, RowBlocks: AxisName, Block: AxisName> AxisName
    for SharedBlockRowWave<Rows, RowBlocks, Block>
{
    const NAME: Ident = Ident::new("IndexSharedBlockRowWave");
    const SIZE: usize = {
        let chunks = RowBlocks::SIZE / SharedBlockChunk::<RowBlocks, Block>::SIZE;
        assert!(chunks > 0 && chunks <= 256);
        let max_wave = (256 / chunks) * 2;
        let mut w = if Rows::SIZE < max_wave {
            Rows::SIZE
        } else {
            max_wave
        };
        while w > 1 && !Rows::SIZE.is_multiple_of(w) {
            w -= 1;
        }
        w
    };
}

#[derive(Clone, Debug)]
struct BlockSelectRatio<RowBlocks, Block, const TOP_K: usize>(PhantomData<(RowBlocks, Block)>);

impl<RowBlocks: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for BlockSelectRatio<RowBlocks, Block, TOP_K>
{
    const NAME: Ident = Ident::new("IndexBlockSelectRatio");
    const SIZE: usize = {
        let top_blocks = TopKBlocks::<TOP_K, Block>::SIZE;
        assert!(
            RowBlocks::SIZE >= top_blocks && RowBlocks::SIZE.is_multiple_of(top_blocks),
            "RowBlocks must be a multiple of TopKBlocks"
        );
        RowBlocks::SIZE / top_blocks
    };
}

#[derive(Clone, Debug)]
struct PickedBlockChunkBy<RowBlocks, Block, Chunk, const TOP_K: usize>(
    PhantomData<(RowBlocks, Block, Chunk)>,
);

impl<RowBlocks: AxisName, Block: AxisName, Chunk: AxisName, const TOP_K: usize> AxisName
    for PickedBlockChunkBy<RowBlocks, Block, Chunk, TOP_K>
{
    const NAME: Ident = Ident::new("IndexPickedBlockChunk");
    const SIZE: usize = {
        let chunk = Chunk::SIZE;
        let ratio = BlockSelectRatio::<RowBlocks, Block, TOP_K>::SIZE;
        assert!(chunk.is_multiple_of(ratio) && (chunk / ratio).is_multiple_of(4));
        chunk / ratio
    };
}

type BChunkSlBy<W, RowBlocks, Chunk> = m![
    W % ({ Symbol<WaveHalf<W>> }),
    RowBlocks / Chunk # ({ Symbol<ChunkPad<W>> })
];
type BChunkDmBy<D, Chips, W, RowBlocks, Chunk, E> =
    DmTensor<D, Chips, WaveCl<W>, BChunkSlBy<W, RowBlocks, Chunk>, E>;
type BChunkVrfBy<D, Chips, W, RowBlocks, Chunk, E> =
    VrfTensor<D, Chips, WaveCl<W>, BChunkSlBy<W, RowBlocks, Chunk>, E>;
type BChunkSl<W, RowBlocks, Block> = BChunkSlBy<W, RowBlocks, BlockChunk<RowBlocks, Block>>;
type BChunkDm<D, Chips, W, RowBlocks, Block, E> =
    BChunkDmBy<D, Chips, W, RowBlocks, BlockChunk<RowBlocks, Block>, E>;
type BChunkVrf<D, Chips, W, RowBlocks, Block, E> =
    BChunkVrfBy<D, Chips, W, RowBlocks, BlockChunk<RowBlocks, Block>, E>;
type BTrfTile<Chips, W, RowBlocks, Block, Outer, Inner> = TrfTensor<
    bf16,
    Chips,
    WaveCl<W>,
    BChunkSl<W, RowBlocks, Block>,
    m![Outer % 8],
    m![Outer / 8, Inner],
>;
type BPickedSlBy<W, RowBlocks, Block, Chunk, const TOP_K: usize> = m![
    W % ({ Symbol<WaveHalf<W>> }),
    { Symbol<TopKBlocks<TOP_K, Block>> }
        / ({ Symbol<PickedBlockChunkBy<RowBlocks, Block, Chunk, TOP_K>> })
        # ({ Symbol<ChunkPad<W>> })
];
type BPickedDmBy<D, Chips, W, RowBlocks, Block, Chunk, const TOP_K: usize> = DmTensor<
    D,
    Chips,
    WaveCl<W>,
    BPickedSlBy<W, RowBlocks, Block, Chunk, TOP_K>,
    m![
        { Symbol<TopKBlocks<TOP_K, Block>> }
            % ({ Symbol<PickedBlockChunkBy<RowBlocks, Block, Chunk, TOP_K>> })
    ],
>;
type BPickedDm<D, Chips, W, RowBlocks, Block, const TOP_K: usize> =
    BPickedDmBy<D, Chips, W, RowBlocks, Block, BlockChunk<RowBlocks, Block>, TOP_K>;

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    Chips: M + 'static,
>
    !Op<(
        &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
        &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
        &BlockIndexTable<Rows, RowBlocks, Chips>,
        &Value<Chips>,
    )> for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
            &BlockIndexTable<Rows, RowBlocks, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = BlockSelection<Rows, TOP_K, Block, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, keys, table, live): (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
            &BlockIndexTable<Rows, RowBlocks, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "IndexSelect executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "IndexSelect requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "IndexSelect requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
            assert!(
                Block::SIZE >= 16 && Block::SIZE.is_multiple_of(16),
                "Block must be a positive multiple of 16"
            );
            assert!(
                TOP_K > 0 && TOP_K.is_multiple_of(Block::SIZE),
                "TOP_K must be a positive multiple of Block"
            );
            assert!(
                RowBlocks::SIZE >= TopKBlocks::<TOP_K, Block>::SIZE
                    && RowBlocks::SIZE.is_multiple_of(8)
                    && RowBlocks::SIZE <= (1 << 14),
                "RowBlocks must be a multiple of 8 in TopKBlocks..=16384"
            );
            assert!(IndexHeads::SIZE > 0, "IndexHeads must be positive");
            assert!(
                IndexDim::SIZE > 0 && IndexDim::SIZE.is_multiple_of(32),
                "IndexDim must be a positive multiple of 32"
            );
        }

        let count = live.extent::<m![Rows]>();
        let mut pages: HbmTensor<i32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
            HbmTensor::new();
        let mut mask: HbmTensor<f32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
            HbmTensor::new();

        if const { Rows::SIZE > 1 } && count <= 1 {
            select_block_prefix::<
                TOP_K,
                IndexHeads,
                IndexDim,
                Rows,
                Pages,
                RowBlocks,
                Block,
                PrefixWave<1>,
                Chips,
                false,
            >(device, query, keys, table, &mut pages, &mut mask);
        } else if const {
            Rows::SIZE > 8
                && Rows::SIZE.is_multiple_of(8)
                && 8 <= BlockRowWave::<Rows, RowBlocks, Block>::SIZE
        } && count <= 8
        {
            select_block_prefix::<
                TOP_K,
                IndexHeads,
                IndexDim,
                Rows,
                Pages,
                RowBlocks,
                Block,
                PrefixWave<8>,
                Chips,
                true,
            >(device, query, keys, table, &mut pages, &mut mask);
        } else if const {
            Rows::SIZE > 16
                && Rows::SIZE.is_multiple_of(16)
                && 16 <= BlockRowWave::<Rows, RowBlocks, Block>::SIZE
        } && count <= 16
        {
            select_block_prefix::<
                TOP_K,
                IndexHeads,
                IndexDim,
                Rows,
                Pages,
                RowBlocks,
                Block,
                PrefixWave<16>,
                Chips,
                true,
            >(device, query, keys, table, &mut pages, &mut mask);
        } else {
            type W<Rows, Rb, Bk> = BlockRowWave<Rows, Rb, Bk>;
            type Ws<Rows, Rb, Bk> = Symbol<W<Rows, Rb, Bk>>;
            type Sw<Rows, Rb, Bk> = SharedBlockRowWave<Rows, Rb, Bk>;
            let wide_shared = if const {
                SharedBlockChunk::<RowBlocks, Block>::SIZE > BlockChunk::<RowBlocks, Block>::SIZE
                    && Sw::<Rows, RowBlocks, Block>::SIZE > W::<Rows, RowBlocks, Block>::SIZE
                    && Rows::SIZE.is_multiple_of(Sw::<Rows, RowBlocks, Block>::SIZE)
                    && can_shared_index_trf::<
                        IndexHeads,
                        Sw<Rows, RowBlocks, Block>,
                        RowBlocks,
                        Block,
                        IndexDim,
                    >()
            } && count > W::<Rows, RowBlocks, Block>::SIZE
            {
                let shared_waves = count.div_ceil(Sw::<Rows, RowBlocks, Block>::SIZE);
                are_waves_shared_block_pages::<Rows, RowBlocks, Sw<Rows, RowBlocks, Block>, Chips>(
                    device,
                    &table.pages,
                    shared_waves,
                )
            } else {
                false
            };
            if wide_shared {
                let shared_waves = count.div_ceil(Sw::<Rows, RowBlocks, Block>::SIZE);
                run_shared_block_waves::<
                    TOP_K,
                    IndexHeads,
                    IndexDim,
                    Rows,
                    Pages,
                    RowBlocks,
                    Block,
                    Sw<Rows, RowBlocks, Block>,
                    Chips,
                    SharedBlockChunk<RowBlocks, Block>,
                >(
                    device,
                    query,
                    keys,
                    table,
                    shared_waves,
                    &mut pages,
                    &mut mask,
                );
            } else {
                let waves = count.div_ceil(W::<Rows, RowBlocks, Block>::SIZE);
                let hoisted_shared = if const {
                    !(SharedBlockChunk::<RowBlocks, Block>::SIZE
                        > BlockChunk::<RowBlocks, Block>::SIZE
                        && Sw::<Rows, RowBlocks, Block>::SIZE > W::<Rows, RowBlocks, Block>::SIZE
                        && Rows::SIZE.is_multiple_of(Sw::<Rows, RowBlocks, Block>::SIZE)
                        && can_shared_index_trf::<
                            IndexHeads,
                            Sw<Rows, RowBlocks, Block>,
                            RowBlocks,
                            Block,
                            IndexDim,
                        >())
                        && can_shared_index_trf::<
                            IndexHeads,
                            W<Rows, RowBlocks, Block>,
                            RowBlocks,
                            Block,
                            IndexDim,
                        >()
                        && Rows::SIZE > W::<Rows, RowBlocks, Block>::SIZE
                } && waves > 1
                {
                    are_waves_shared_block_pages::<Rows, RowBlocks, W<Rows, RowBlocks, Block>, Chips>(
                        device,
                        &table.pages,
                        waves,
                    )
                } else {
                    false
                };
                if hoisted_shared {
                    run_shared_block_waves::<
                        TOP_K,
                        IndexHeads,
                        IndexDim,
                        Rows,
                        Pages,
                        RowBlocks,
                        Block,
                        W<Rows, RowBlocks, Block>,
                        Chips,
                        BlockChunk<RowBlocks, Block>,
                    >(device, query, keys, table, waves, &mut pages, &mut mask);
                } else {
                    for wave in 0..waves {
                        let mut q_buf: HbmTensor<
                            bf16,
                            Chips,
                            m![Rows % ({ Ws<Rows, RowBlocks, Block> }), IndexHeads, IndexDim],
                        > = HbmTensor::new();
                        query
                            .queries
                            .view()
                            .tile::<m![Rows / ({ Ws<Rows, RowBlocks, Block> })], 1, m![
                                Rows / ({ Ws<Rows, RowBlocks, Block> }) = 1
                                    # (Rows / ({ Ws<Rows, RowBlocks, Block> })),
                                Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                IndexHeads,
                                IndexDim
                            ]>(wave)
                            .to_hbm_view(&mut device.tdma, q_buf.view_mut());
                        let mut w_buf: HbmTensor<
                            f32,
                            Chips,
                            m![Rows % ({ Ws<Rows, RowBlocks, Block> }), IndexHeads],
                        > = HbmTensor::new();
                        query
                            .weights
                            .view()
                            .tile::<m![Rows / ({ Ws<Rows, RowBlocks, Block> })], 1, m![
                                Rows / ({ Ws<Rows, RowBlocks, Block> }) = 1
                                    # (Rows / ({ Ws<Rows, RowBlocks, Block> })),
                                Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                IndexHeads
                            ]>(wave)
                            .to_hbm_view(&mut device.tdma, w_buf.view_mut());
                        let mut p_buf: HbmTensor<
                            i32,
                            Chips,
                            m![Rows % ({ Ws<Rows, RowBlocks, Block> }), RowBlocks],
                        > = HbmTensor::new();
                        table
                            .pages
                            .view()
                            .tile::<m![Rows / ({ Ws<Rows, RowBlocks, Block> })], 1, m![
                                Rows / ({ Ws<Rows, RowBlocks, Block> }) = 1
                                    # (Rows / ({ Ws<Rows, RowBlocks, Block> })),
                                Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                RowBlocks
                            ]>(wave)
                            .to_hbm_view(&mut device.tdma, p_buf.view_mut());
                        let mut l_buf: HbmTensor<
                            i32,
                            Chips,
                            m![Rows % ({ Ws<Rows, RowBlocks, Block> })],
                        > = HbmTensor::new();
                        table
                            .lengths
                            .view()
                            .tile::<m![Rows / ({ Ws<Rows, RowBlocks, Block> })], 1, m![
                                Rows / ({ Ws<Rows, RowBlocks, Block> }) = 1
                                    # (Rows / ({ Ws<Rows, RowBlocks, Block> })),
                                Rows % ({ Ws<Rows, RowBlocks, Block> })
                            ]>(wave)
                            .to_hbm_view(&mut device.tdma, l_buf.view_mut());
                        let (picked_pages, picked_mask) = select_block_wave::<
                            TOP_K,
                            IndexHeads,
                            IndexDim,
                            Pages,
                            RowBlocks,
                            Block,
                            W<Rows, RowBlocks, Block>,
                            Chips,
                            true,
                        >(
                            device,
                            // SAFETY: contiguous `Rows % W` buffer carries `W::SIZE` rows.
                            unsafe {
                                q_buf.view().reshape::<
                                Chips,
                                m![{ Ws<Rows, RowBlocks, Block> }, IndexHeads, IndexDim],
                            >()
                            },
                            unsafe {
                                w_buf
                                .view()
                                .reshape::<Chips, m![{ Ws<Rows, RowBlocks, Block> }, IndexHeads]>()
                            },
                            keys,
                            unsafe {
                                p_buf
                                .view()
                                .reshape::<Chips, m![{ Ws<Rows, RowBlocks, Block> }, RowBlocks]>()
                            },
                            &table.positions,
                            unsafe {
                                l_buf
                                    .view()
                                    .reshape::<Chips, m![{ Ws<Rows, RowBlocks, Block> }]>()
                            },
                        );
                        let mut pages_buf: HbmTensor<
                            i32,
                            Chips,
                            m![{ Ws<Rows, RowBlocks, Block> }, { Symbol<TopKBlocks<TOP_K, Block>> }],
                        > = HbmTensor::new();
                        let mut mask_buf: HbmTensor<
                            f32,
                            Chips,
                            m![{ Ws<Rows, RowBlocks, Block> }, { Symbol<TopKBlocks<TOP_K, Block>> }],
                        > = HbmTensor::new();
                        store_block_selection_wave::<
                            TOP_K,
                            RowBlocks,
                            Block,
                            W<Rows, RowBlocks, Block>,
                            Chips,
                        >(
                            device,
                            &picked_pages,
                            &picked_mask,
                            pages_buf.view_mut(),
                            mask_buf.view_mut(),
                        );
                        // SAFETY: `W` and `Rows % W` have identical contiguous row count `W::SIZE`.
                        unsafe {
                            pages_buf.view().reshape::<Chips, m![
                                Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                { Symbol<TopKBlocks<TOP_K, Block>> }
                            ]>()
                        }
                        .to_hbm_view(
                            &mut device.tdma,
                            pages
                                .view_mut()
                                .tile::<m![Rows / ({ Ws<Rows, RowBlocks, Block> })], 1, m![
                                    Rows / ({ Ws<Rows, RowBlocks, Block> }) = 1
                                        #{!} (Rows / ({ Ws<Rows, RowBlocks, Block> })),
                                    Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                    { Symbol<TopKBlocks<TOP_K, Block>> }
                                ]>(wave),
                        );
                        unsafe {
                            mask_buf.view().reshape::<Chips, m![
                                Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                { Symbol<TopKBlocks<TOP_K, Block>> }
                            ]>()
                        }
                        .to_hbm_view(
                            &mut device.tdma,
                            mask.view_mut()
                                .tile::<m![Rows / ({ Ws<Rows, RowBlocks, Block> })], 1, m![
                                    Rows / ({ Ws<Rows, RowBlocks, Block> }) = 1
                                        #{!} (Rows / ({ Ws<Rows, RowBlocks, Block> })),
                                    Rows % ({ Ws<Rows, RowBlocks, Block> }),
                                    { Symbol<TopKBlocks<TOP_K, Block>> }
                                ]>(wave),
                        );
                    }
                }
            }
        }

        BlockSelection { pages, mask }
    }
}

impl<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
>
    crate::Module<
        (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
            &BlockIndexTable<Rows, RowBlocks, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = BlockSelection<Rows, TOP_K, Block, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
            &BlockIndexTable<Rows, RowBlocks, Chips>,
            &Value<Chips>,
        ),
    ) -> BlockSelection<Rows, TOP_K, Block, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    P: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    Chips: M + 'static,
>
    Op<(
        &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
        &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
        &BlockIndexTable<Rows, RowBlocks, Chips>,
        &Value<Chips>,
        PhantomData<P>,
    )> for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = BlockSelection<P, TOP_K, Block, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, keys, table, live, _): (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
            &BlockIndexTable<Rows, RowBlocks, Chips>,
            &Value<Chips>,
            PhantomData<P>,
        ),
    ) -> Self::Output {
        const {
            assert!(P::SIZE <= Rows::SIZE);
        }
        let q_small: IndexQuery<P, IndexHeads, IndexDim, Chips> = IndexQuery {
            queries: unsafe {
                let pad: HbmTensor<bf16, Chips, m![P # Rows, IndexHeads, IndexDim]> =
                    query.queries.view().alias();
                pad.view().alias()
            },
            weights: unsafe {
                let pad: HbmTensor<f32, Chips, m![P # Rows, IndexHeads]> =
                    query.weights.view().alias();
                pad.view().alias()
            },
        };
        let t_small: BlockIndexTable<P, RowBlocks, Chips> = BlockIndexTable {
            pages: unsafe {
                let pad: HbmTensor<i32, Chips, m![P # Rows, RowBlocks]> =
                    table.pages.view().alias();
                pad.view().alias()
            },
            positions: unsafe { table.positions.view().alias() },
            lengths: unsafe {
                let pad: HbmTensor<i32, Chips, m![P # Rows]> = table.lengths.view().alias();
                pad.view().alias()
            },
        };
        crate::Module::forward(self, device, (), &mut (), (&q_small, keys, &t_small, live))
    }
}

pub const fn rank_bits(entries: usize) -> u32 {
    assert!(
        entries > 0 && entries <= (1 << 14),
        "entries must fit 14 rank bits"
    );
    let bits = entries.next_power_of_two().trailing_zeros();
    if bits == 0 { 1 } else { bits }
}

/// Total monotone key bit width (`16` BF16 order bits plus tie-break rank bits).
pub const fn key_bits(entries: usize) -> u32 {
    16 + rank_bits(entries)
}

/// Validates execution context for Top-K index selection on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "index selection executes on Main or Sub"
    );
    context
}

fn select_prefix<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    query: &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
    keys: &PagedKeys<IndexDim, Chips>,
    table: &IndexTable<Rows, Entries, Chips>,
    indices: &mut HbmTensor<i32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]>,
    mask: &mut HbmTensor<f32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]>,
) {
    // SAFETY: padded outer `W # Rows` views the first `W::SIZE` contiguous rows without copying.
    let q_pad: HbmTensor<bf16, Chips, m![W # Rows, IndexHeads, IndexDim]> =
        unsafe { query.queries.view().alias() };
    let q_view: HbmTensor<bf16, Chips, m![W, IndexHeads, IndexDim]> =
        unsafe { q_pad.view().alias() };
    let w_pad: HbmTensor<f32, Chips, m![W # Rows, IndexHeads]> =
        unsafe { query.weights.view().alias() };
    let w_view: HbmTensor<f32, Chips, m![W, IndexHeads]> = unsafe { w_pad.view().alias() };
    let e_pad: HbmTensor<i32, Chips, m![W # Rows, Entries]> =
        unsafe { table.entries.view().alias() };
    let e_view: HbmTensor<i32, Chips, m![W, Entries]> = unsafe { e_pad.view().alias() };
    let l_pad: HbmTensor<i32, Chips, m![W # Rows]> = unsafe { table.lengths.view().alias() };
    let l_view: HbmTensor<i32, Chips, m![W]> = unsafe { l_pad.view().alias() };

    let (picked_idx, picked_mask) = select_wave::<TOP_K, IndexHeads, IndexDim, Entries, W, Chips>(
        device,
        q_view.view(),
        w_view.view(),
        keys,
        e_view.view(),
        &table.positions,
        l_view.view(),
    );
    // SAFETY: padded outer `W # Rows` targets the first `W::SIZE` contiguous output rows.
    let idx_dst = unsafe {
        indices
            .view_mut()
            .reshape::<Chips, m![W # Rows, { Symbol<TopK<TOP_K>> }]>()
    };
    let mask_dst = unsafe {
        mask.view_mut()
            .reshape::<Chips, m![W # Rows, { Symbol<TopK<TOP_K>> }]>()
    };
    picked_idx.view().to_hbm_view(&mut device.tdma, idx_dst);
    picked_mask.view().to_hbm_view(&mut device.tdma, mask_dst);
}

fn select_wave<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Entries: AxisName,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
    w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
    keys: &PagedKeys<IndexDim, Chips>,
    entries_wave: HbmTensorView<'_, i32, Chips, m![W, Entries]>,
    positions: &HbmTensor<i32, Chips, m![Entries]>,
    lengths_wave: HbmTensorView<'_, i32, Chips, m![W]>,
) -> (
    PickedDm<i32, Chips, W, Entries, TOP_K>,
    PickedDm<f32, Chips, W, Entries, TOP_K>,
) {
    type Hp<H> = Symbol<IndexHeadsPad<H>>;
    type Ec<E> = Symbol<EntryChunk<E>>;
    type Ecs<E> = Symbol<EntryChunks<E>>;
    type Wh<W> = Symbol<WaveHalf<W>>;
    type Wc<W> = Symbol<WaveClusters<W>>;
    type Cp<W> = Symbol<ChunkPad<W>>;

    let entries_dm: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> =
        entries_wave.clone().to_dm(&mut device.tdma);
    let offsets_dm: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> = device
        .main
        .begin(entries_dm.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            const { (IndexDim::SIZE * bf16::BITS / 8) as i32 },
        )
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();
    let offsets_hbm: HbmTensor<i32, Chips, m![W, Entries]> = offsets_dm.to_hbm(&mut device.tdma);

    let k_dm: ChunkDm<bf16, Chips, W, Entries, m![Entries % ({ Ec<Entries> }), IndexDim]> = keys
        .entries
        .gather::<m![1], m![IndexDim]>()
        .by_byte_offsets(&offsets_hbm)
        .to_dm(&mut device.tdma);

    let mut q_bc: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
        m![{ Hp<IndexHeads> }, IndexDim],
    > = DmTensor::new();
    let mut w_bc: DmTensor<
        f32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
        m![{ Hp<IndexHeads> }],
    > = DmTensor::new();
    if const { IndexHeads::SIZE < IndexHeadsPad::<IndexHeads>::SIZE } {
        q_bc.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        w_bc.view_mut().memset(0.0f32, &mut device.sub);
    }
    q_wave.to_dm_view(&mut device.tdma, unsafe {
        q_bc.view_mut().reshape::<
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
            m![IndexHeads # ({ Hp<IndexHeads> }), IndexDim],
        >()
    });
    w_wave.to_dm_view(&mut device.tdma, unsafe {
        w_bc.view_mut().reshape::<
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
            m![IndexHeads # ({ Hp<IndexHeads> })],
        >()
    });
    // SAFETY: replicated copies across entry-chunk slices share identical per-row query and weights.
    let q_dm: ChunkDm<bf16, Chips, W, Entries, m![{ Hp<IndexHeads> }, IndexDim]> =
        unsafe { q_bc.reshape() };
    let w_dm: ChunkDm<f32, Chips, W, Entries, m![{ Hp<IndexHeads> }]> = unsafe { w_bc.reshape() };

    let scores = score_keys::<IndexHeadsPad<IndexHeads>, IndexDim, Entries, W, Chips>(
        device, &q_dm, &w_dm, &k_dm,
    );

    let pos_bc: DmTensor<
        i32,
        Chips,
        m![{ Wc<W> } # 2],
        m![{ Wh<W> }, Entries / ({ Ec<Entries> }) # ({ Cp<W> })],
        m![Entries % ({ Ec<Entries> })],
    > = positions.to_dm(&mut device.tdma);
    // SAFETY: replicated ordinal positions match across all rows in the wave.
    let pos_dm: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> =
        unsafe { pos_bc.reshape() };
    let rank_vrf = build_ranks::<Entries, W, Chips>(device, &pos_dm);

    let len_bc: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
        m![1 # 8],
    > = lengths_wave.to_dm(&mut device.tdma);
    let len_dm: ChunkDm<i32, Chips, W, Entries, m![1 # 8]> = unsafe { len_bc.reshape() };
    let len_vrf: ChunkVrf<i32, Chips, W, Entries, m![1 # 8]> = device
        .sub
        .begin(len_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    let valid_tag = visible_tags::<Entries, W, Chips>(device, &pos_dm, &len_vrf);
    let order_keys = pack_keys::<Entries, W, Chips>(device, &scores, &valid_tag, &rank_vrf);
    let fallback_bc: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
        m![1 # 8],
    > = entries_wave
        .tile::<m![Entries], 1, m![W, Entries = 1 # Entries]>(0)
        .to_dm(&mut device.tdma);
    let fallback_dm: ChunkDm<i32, Chips, W, Entries, m![1 # 8]> = unsafe { fallback_bc.reshape() };
    let fallback_vrf: ChunkVrf<i32, Chips, W, Entries, m![1 # 8]> = device
        .sub
        .begin(fallback_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    let (safe_chunks, mask_chunks) =
        prepare_candidates::<Entries, W, Chips>(device, &entries_dm, &valid_tag, &fallback_vrf);

    filter_selected::<TOP_K, Entries, W, Chips>(device, &order_keys, &safe_chunks, &mask_chunks)
}

fn build_ranks<Entries: AxisName, W: AxisName, Chips: M>(
    device: &mut Device,
    positions: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
) -> ChunkVrf<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]> {
    type Ec<E> = Symbol<EntryChunk<E>>;
    device
        .main
        .begin(positions.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, -1i32)
        .vector_clip(
            ClipBinaryOpI32::AddFxp,
            const { (Entries::SIZE - 1) as i32 },
        )
        .vector_final()
        .to_vrf(&mut device.sub)
}

fn visible_tags<Entries: AxisName, W: AxisName, Chips: M>(
    device: &mut Device,
    positions: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    length: &ChunkVrf<i32, Chips, W, Entries, m![1 # 8]>,
) -> ChunkVrf<i4, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]> {
    type Ec<E> = Symbol<EntryChunk<E>>;
    let diff: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> = device
        .main
        .begin(positions.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, length)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();
    device
        .main
        .begin(diff.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub)
}

fn score_keys<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Entries: AxisName,
    W: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &ChunkDm<bf16, Chips, W, Entries, m![IndexHeads, IndexDim]>,
    w_dm: &ChunkDm<f32, Chips, W, Entries, m![IndexHeads]>,
    k_dm: &ChunkDm<
        bf16,
        Chips,
        W,
        Entries,
        m![Entries % ({ Symbol<EntryChunk<Entries>> }), IndexDim],
    >,
) -> ChunkDm<bf16, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]> {
    type Ec<E> = Symbol<EntryChunk<E>>;
    let q_trf: TrfTile<Chips, W, Entries, IndexHeads, IndexDim> = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 16], m![IndexDim % 16]>()
        .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 16], m![IndexDim % 16]>()
        .to_trf();
    let w_vrf: ChunkVrf<f32, Chips, W, Entries, m![IndexHeads]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![IndexHeads / 8], m![IndexHeads % 8]>()
        .collect::<m![IndexHeads / 8], m![IndexHeads % 8]>()
        .to_vrf();
    device
        .main
        .begin(k_dm.view())
        .fetch::<m![Entries % ({ Ec<Entries> }), IndexDim / 16], m![IndexDim % 16]>()
        .collect::<m![Entries % ({ Ec<Entries> }), IndexDim / 16], m![IndexDim % 16]>()
        .contract_outer::<
            m![Entries % ({ Ec<Entries> }), IndexDim / 32, IndexHeads / 8],
            m![IndexDim % 32],
            _,
            _,
            _,
        >(&q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Entries % ({ Ec<Entries> }), IndexHeads / 8]>()
        .contract_lane::<m![Entries % ({ Ec<Entries> }), IndexHeads / 8], m![IndexHeads % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_narrow_split::<
            m![Entries % ({ Ec<Entries> }), IndexHeads / 8, IndexHeads % 8 / 4],
            m![IndexHeads % 4],
        >()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            Branched::imm(BIT0_ONE, 0.0f32).rf(BIT0_ZERO, &w_vrf),
        )
        .vector_intra_slice_reduce::<IndexHeads, m![Entries % ({ Ec<Entries> })], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Entries % ({ Ec<Entries> }) / 4], m![Entries % 4 # 16]>()
        .commit_trim::<m![Entries % 4]>()
        .commit()
}

fn pack_keys<Entries: AxisName, W: AxisName, Chips: M>(
    device: &mut Device,
    scores: &ChunkDm<bf16, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    valid_tag: &ChunkVrf<i4, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    rank: &ChunkVrf<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
) -> ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]> {
    type Ec<E> = Symbol<EntryChunk<E>>;
    let shift = const { rank_bits(Entries::SIZE) as i32 };
    let ordered: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(
            LogicBinaryOpI32::BitXor,
            Branched::imm(BIT0_ONE, 0xffff_0000u32 as i32),
        )
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, i32::MIN))
        .vector_fxp(FxpBinaryOp::LogicRightShift, 16)
        .vector_fxp(FxpBinaryOp::LeftShift, shift)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    // Invisible entries keep order bits 0x0000 so every valid entry ranks above them.
    device
        .main
        .begin(ordered.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_tagged(valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_clip(ClipBinaryOpI32::AddFxp, rank)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit()
}

#[allow(dead_code)]
fn find_threshold<const TOP_K: usize, Entries: AxisName, W: AxisName, Chips: M>(
    device: &mut Device,
    keys: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
) -> RowDm<i32, Chips, W, m![1 # 8]> {
    type Ec<E> = Symbol<EntryChunk<E>>;
    type Ecs<E> = Symbol<EntryChunks<E>>;
    type Wh<W> = Symbol<WaveHalf<W>>;
    type Cp<W> = Symbol<ChunkPad<W>>;

    let top_bit = const { 1i32 << (key_bits(Entries::SIZE) - 1) };
    let mut init: ChunkDm<i32, Chips, W, Entries, m![1 # 8]> = DmTensor::new();
    init.view_mut().memset(top_bit, &mut device.sub);
    let mut cand: ChunkVrf<i32, Chips, W, Entries, m![1 # 8]> = device
        .sub
        .begin(init.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let mut step = top_bit as usize;
    let cutoff = const { TOP_K as i32 - Entries::SIZE as i32 };

    #[unroll]
    for _ in 0..const { key_bits(Entries::SIZE) } {
        let below_dm: ChunkDm<i32, Chips, W, Entries, m![1 # 8]> =
            if const { EntryChunks::<Entries>::SIZE > 1 } {
                let reduced: DmTensor<
                    i32,
                    Chips,
                    WaveCl<W>,
                    m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
                    m![1 # 8],
                > = device
                    .main
                    .begin(keys.view())
                    .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
                    .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &cand)
                    .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
                    .vector_narrow_split::<m![Entries % ({ Ec<Entries> }) / 4], m![Entries % 4]>()
                    .vector_intra_slice_reduce::<Entries, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::AddSat,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<
                        m![W % ({ Wh<W> }), { Ecs<Entries> } # ({ Cp<W> })],
                        m![1],
                    >(InterSliceReduceOpI32::AddSat)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                // SAFETY: inter-slice add leaves every chunk slice of a row holding the full sum.
                unsafe { reduced.reshape() }
            } else {
                device
                    .main
                    .begin(keys.view())
                    .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
                    .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &cand)
                    .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
                    .vector_narrow_split::<m![Entries % ({ Ec<Entries> }) / 4], m![Entries % 4]>()
                    .vector_intra_slice_reduce::<Entries, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::AddSat,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            };

        let half = (step / 2) as i32;
        let down = half - step as i32;
        cand = device
            .main
            .begin(below_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(cutoff),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(BIT0_ONE, down).imm(BIT0_ZERO, half),
            )
            .vector_clip(ClipBinaryOpI32::AddFxp, &cand)
            .vector_final()
            .to_vrf(&mut device.sub);
        step /= 2;
    }

    let final_dm: ChunkDm<i32, Chips, W, Entries, m![1 # 8]> = device
        .main
        .begin(init.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_clip(ClipBinaryOpI32::AddFxp, &cand)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let mut row_threshold: RowDm<i32, Chips, W, m![1 # 8]> = DmTensor::new();
    final_dm
        .view()
        .slice_tile::<m![Entries / ({ Ec<Entries> })], 1, m![
            W % ({ Wh<W> }),
            Entries / ({ Ec<Entries> }) = 1 # ({ Cp<W> })
        ]>(0)
        .to_dm_view(&mut device.tdma, row_threshold.view_mut());
    row_threshold
}

fn prepare_candidates<Entries: AxisName, W: AxisName, Chips: M>(
    device: &mut Device,
    entries: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    valid_tag: &ChunkVrf<i4, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    fallback: &ChunkVrf<i32, Chips, W, Entries, m![1 # 8]>,
) -> (
    ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
) {
    type Ec<E> = Symbol<EntryChunk<E>>;

    // Replace invalid candidate indices with a safe readable fallback so downstream gather stays valid.
    let safe_entries: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> = device
        .main
        .begin(entries.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_tagged(valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(BIT0_ZERO, fallback))
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    let mask_bits: ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Ec<Entries> })]> = device
        .main
        .begin(entries.view())
        .fetch::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .collect::<m![Entries % ({ Ec<Entries> }) / 8], m![Entries % 8]>()
        .vector_init()
        .vector_tagged(valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(BIT0_ZERO, f32::NEG_INFINITY.to_bits() as i32),
        )
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    (safe_entries, mask_bits)
}

fn filter_selected<const TOP_K: usize, Entries: AxisName, W: AxisName, Chips: M>(
    device: &mut Device,
    keys: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    safe_entries: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
    mask_bits: &ChunkDm<i32, Chips, W, Entries, m![Entries % ({ Symbol<EntryChunk<Entries>> })]>,
) -> (
    PickedDm<i32, Chips, W, Entries, TOP_K>,
    PickedDm<f32, Chips, W, Entries, TOP_K>,
) {
    type Sr<E, const K: usize> = Symbol<SelectRatio<E, K>>;
    type Pc<E, const K: usize> = Symbol<PickedChunk<E, K>>;

    // ponytail: pinned compiler lacks `vector_filter`; group-max compaction over `Entries / TOP_K` stays slice-local.
    // SAFETY: `SelectRatio * PickedChunk == EntryChunk` in contiguous entry order.
    let keys_grp = unsafe {
        keys.view().reshape::<
            Chips,
            WaveCl<W>,
            ChunkSl<W, Entries>,
            m![{ Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> }],
        >()
    };
    let safe_grp = unsafe {
        safe_entries.view().reshape::<
            Chips,
            WaveCl<W>,
            ChunkSl<W, Entries>,
            m![{ Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> }],
        >()
    };
    let mask_grp = unsafe {
        mask_bits.view().reshape::<
            Chips,
            WaveCl<W>,
            ChunkSl<W, Entries>,
            m![{ Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> }],
        >()
    };

    let best_key: ChunkVrf<i32, Chips, W, Entries, m![{ Pc<Entries, TOP_K> }]> = device
        .main
        .begin(keys_grp.clone())
        .fetch::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .collect::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> } % 8 / 4],
            m![{ Pc<Entries, TOP_K> } % 4],
        >()
        .vector_intra_slice_reduce::<
            SelectRatio<Entries, TOP_K>,
            m![{ Pc<Entries, TOP_K> } / 8, { Pc<Entries, TOP_K> } % 8 / 4],
            m![{ Pc<Entries, TOP_K> } % 4],
        >(IntraSliceReduceOpI32::Max)
        .vector_widen_concat::<m![{ Pc<Entries, TOP_K> } / 8], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let diff: ChunkDm<i32, Chips, W, Entries, m![{ Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> }]> =
        device
            .main
            .begin(keys_grp)
            .fetch::<m![{ Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> } / 8], m![{ Pc<Entries, TOP_K> } % 8]>()
            .collect::<m![{ Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> } / 8], m![{ Pc<Entries, TOP_K> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key)
            .vector_final()
            .commit_trim::<m![{ Pc<Entries, TOP_K> } % 8]>()
            .commit();

    let win_tag: ChunkVrf<
        i4,
        Chips,
        W,
        Entries,
        m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> } % 8],
    > = device
        .main
        .begin(diff.view())
        .fetch::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .collect::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub);

    let picked_idx_chunk: ChunkDm<i32, Chips, W, Entries, m![{ Pc<Entries, TOP_K> }]> = device
        .main
        .begin(safe_grp)
        .fetch::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .collect::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_init()
        .vector_tagged(&win_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_narrow_split::<
            m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> } % 8 / 4],
            m![{ Pc<Entries, TOP_K> } % 4],
        >()
        .vector_intra_slice_reduce::<
            SelectRatio<Entries, TOP_K>,
            m![{ Pc<Entries, TOP_K> } / 8, { Pc<Entries, TOP_K> } % 8 / 4],
            m![{ Pc<Entries, TOP_K> } % 4],
        >(IntraSliceReduceOpI32::AddSat)
        .vector_widen_concat::<m![{ Pc<Entries, TOP_K> } / 8], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Pc<Entries, TOP_K> } % 8]>()
        .commit();

    let picked_mask_chunk: ChunkDm<f32, Chips, W, Entries, m![{ Pc<Entries, TOP_K> }]> = device
        .main
        .begin(mask_grp)
        .fetch::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .collect::<m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_init()
        .vector_tagged(&win_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_narrow_split::<
            m![{ Pc<Entries, TOP_K> } / 8, { Sr<Entries, TOP_K> }, { Pc<Entries, TOP_K> } % 8 / 4],
            m![{ Pc<Entries, TOP_K> } % 4],
        >()
        .vector_intra_slice_reduce::<
            SelectRatio<Entries, TOP_K>,
            m![{ Pc<Entries, TOP_K> } / 8, { Pc<Entries, TOP_K> } % 8 / 4],
            m![{ Pc<Entries, TOP_K> } % 4],
        >(IntraSliceReduceOpI32::AddSat)
        .vector_widen_concat::<m![{ Pc<Entries, TOP_K> } / 8], m![{ Pc<Entries, TOP_K> } % 8]>()
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![{ Pc<Entries, TOP_K> } % 8]>()
        .commit();

    // SAFETY: `EntryChunks == TopK / PickedChunk` and `PickedChunk == TopK % PickedChunk`.
    (unsafe { picked_idx_chunk.reshape() }, unsafe {
        picked_mask_chunk.reshape()
    })
}

fn select_block_prefix<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
    const ALLOW_SHARED: bool,
>(
    device: &mut Device,
    query: &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
    keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
    table: &BlockIndexTable<Rows, RowBlocks, Chips>,
    pages: &mut HbmTensor<i32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    mask: &mut HbmTensor<f32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
) where
    BlockScoreDispatch<ALLOW_SHARED>:
        BlockKeyScorer<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>,
{
    // SAFETY: padded outer `W # Rows` views the first `W::SIZE` contiguous rows without copying.
    let q_pad: HbmTensor<bf16, Chips, m![W # Rows, IndexHeads, IndexDim]> =
        unsafe { query.queries.view().alias() };
    let q_view: HbmTensor<bf16, Chips, m![W, IndexHeads, IndexDim]> =
        unsafe { q_pad.view().alias() };
    let w_pad: HbmTensor<f32, Chips, m![W # Rows, IndexHeads]> =
        unsafe { query.weights.view().alias() };
    let w_view: HbmTensor<f32, Chips, m![W, IndexHeads]> = unsafe { w_pad.view().alias() };
    let p_pad: HbmTensor<i32, Chips, m![W # Rows, RowBlocks]> =
        unsafe { table.pages.view().alias() };
    let p_view: HbmTensor<i32, Chips, m![W, RowBlocks]> = unsafe { p_pad.view().alias() };
    let l_pad: HbmTensor<i32, Chips, m![W # Rows]> = unsafe { table.lengths.view().alias() };
    let l_view: HbmTensor<i32, Chips, m![W]> = unsafe { l_pad.view().alias() };

    let (picked_pages, picked_mask) = select_block_wave::<
        TOP_K,
        IndexHeads,
        IndexDim,
        Pages,
        RowBlocks,
        Block,
        W,
        Chips,
        ALLOW_SHARED,
    >(
        device,
        q_view.view(),
        w_view.view(),
        keys,
        p_view.view(),
        &table.positions,
        l_view.view(),
    );
    // SAFETY: padded outer `W # Rows` targets the first `W::SIZE` contiguous output rows.
    let pages_dst = unsafe {
        pages
            .view_mut()
            .reshape::<Chips, m![W # Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
    };
    let mask_dst = unsafe {
        mask.view_mut()
            .reshape::<Chips, m![W # Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
    };
    // Stage into one slice per cluster before HBM store so each write is a contiguous burst.
    let pages_staged: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![1 # 256],
        m![W % ({ Symbol<WaveHalf<W>> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
    > = picked_pages.to_dm(&mut device.tdma);
    let mask_staged: DmTensor<
        f32,
        Chips,
        WaveCl<W>,
        m![1 # 256],
        m![W % ({ Symbol<WaveHalf<W>> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
    > = picked_mask.to_dm(&mut device.tdma);
    pages_staged.view().to_hbm_view(&mut device.tdma, pages_dst);
    mask_staged.view().to_hbm_view(&mut device.tdma, mask_dst);
}

fn store_block_selection_wave<
    const TOP_K: usize,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M,
>(
    device: &mut Device,
    picked_pages: &BPickedDm<i32, Chips, W, RowBlocks, Block, TOP_K>,
    picked_mask: &BPickedDm<f32, Chips, W, RowBlocks, Block, TOP_K>,
    pages_dst: HbmTensorViewMut<'_, i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    mask_dst: HbmTensorViewMut<'_, f32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
) {
    let pages_staged: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![1 # 256],
        m![W % ({ Symbol<WaveHalf<W>> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
    > = picked_pages.to_dm(&mut device.tdma);
    let mask_staged: DmTensor<
        f32,
        Chips,
        WaveCl<W>,
        m![1 # 256],
        m![W % ({ Symbol<WaveHalf<W>> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
    > = picked_mask.to_dm(&mut device.tdma);
    pages_staged.view().to_hbm_view(&mut device.tdma, pages_dst);
    mask_staged.view().to_hbm_view(&mut device.tdma, mask_dst);
}

#[allow(clippy::too_many_arguments)]
struct BlockScoreDispatch<const ALLOW_SHARED: bool>;

trait BlockKeyScorer<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
>
{
    fn score(
        device: &mut Device,
        q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
        w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
        keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
        pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
        pages_dm: &BChunkDm<
            i32,
            Chips,
            W,
            RowBlocks,
            Block,
            m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
        >,
    ) -> BChunkDm<
        bf16,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
    >;
}

impl<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
> BlockKeyScorer<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>
    for BlockScoreDispatch<false>
{
    fn score(
        device: &mut Device,
        q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
        w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
        keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
        _pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
        pages_dm: &BChunkDm<
            i32,
            Chips,
            W,
            RowBlocks,
            Block,
            m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
        >,
    ) -> BChunkDm<
        bf16,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
    > {
        score_block_keys_gathered::<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>(
            device, q_wave, w_wave, keys, pages_dm,
        )
    }
}

impl<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
> BlockKeyScorer<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>
    for BlockScoreDispatch<true>
{
    fn score(
        device: &mut Device,
        q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
        w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
        keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
        pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
        pages_dm: &BChunkDm<
            i32,
            Chips,
            W,
            RowBlocks,
            Block,
            m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
        >,
    ) -> BChunkDm<
        bf16,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
    > {
        if const { can_shared_index_trf::<IndexHeads, W, RowBlocks, Block, IndexDim>() }
            && is_shared_block_pages::<W, RowBlocks, Chips>(device, pages_wave.clone())
        {
            score_block_keys_shared_trf::<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>(
                device, q_wave, w_wave, keys, pages_wave,
            )
        } else {
            score_block_keys_gathered::<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>(
                device, q_wave, w_wave, keys, pages_dm,
            )
        }
    }
}

fn score_block_keys_gathered<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
    w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
    keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
    pages_dm: &BChunkDm<
        i32,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
    >,
) -> BChunkDm<
    bf16,
    Chips,
    W,
    RowBlocks,
    Block,
    m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
> {
    type Hp<H> = Symbol<IndexHeadsPad<H>>;
    type Bc<Rb, Bk> = Symbol<BlockChunk<Rb, Bk>>;
    type Bcs<Rb, Bk> = Symbol<BlockChunks<Rb, Bk>>;
    type Bct<Rb, Bk> = Symbol<BlockChunkTokens<Rb, Bk>>;
    type Wh<W> = Symbol<WaveHalf<W>>;
    type Cp<W> = Symbol<ChunkPad<W>>;

    let mut k_blocks: BChunkDm<
        bf16,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Bc<RowBlocks, Block> }), Block, IndexDim],
    > = DmTensor::new();
    let offsets_dm: BChunkDm<
        i32,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Bc<RowBlocks, Block> })],
    > = device
        .main
        .begin(pages_dm.view())
        .fetch::<m![RowBlocks % ({ Bc<RowBlocks, Block> }) / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % ({ Bc<RowBlocks, Block> }) / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            const { (Block::SIZE * IndexDim::SIZE * bf16::BITS / 8) as i32 },
        )
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let offsets_staged: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![1 # 256],
        m![W % ({ Wh<W> }), RowBlocks],
    > = offsets_dm.to_dm(&mut device.tdma);
    let offsets_hbm: HbmTensor<i32, Chips, m![W, RowBlocks]> =
        offsets_staged.to_hbm(&mut device.tdma);
    keys.blocks
        .view()
        .gather::<m![Pages], m![Block, IndexDim]>()
        .by_byte_offsets(&offsets_hbm)
        .to_dm_view(&mut device.tdma, k_blocks.view_mut());
    // SAFETY: `(RowBlocks % Bc) * Block == BlockChunkTokens` in contiguous token order.
    let k_dm: BChunkDm<bf16, Chips, W, RowBlocks, Block, m![{ Bct<RowBlocks, Block> }, IndexDim]> =
        unsafe { k_blocks.reshape() };

    let mut q_bc: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Bcs<RowBlocks, Block> } # ({ Cp<W> })],
        m![{ Hp<IndexHeads> }, IndexDim],
    > = DmTensor::new();
    let mut w_bc: DmTensor<
        f32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Bcs<RowBlocks, Block> } # ({ Cp<W> })],
        m![{ Hp<IndexHeads> }],
    > = DmTensor::new();
    if const { IndexHeads::SIZE < IndexHeadsPad::<IndexHeads>::SIZE } {
        q_bc.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        w_bc.view_mut().memset(0.0f32, &mut device.sub);
    }
    q_wave.clone().to_dm_view(&mut device.tdma, unsafe {
        q_bc.view_mut().reshape::<
                Chips,
                WaveCl<W>,
                m![W % ({ Wh<W> }), { Bcs<RowBlocks, Block> } # ({ Cp<W> })],
                m![IndexHeads # ({ Hp<IndexHeads> }), IndexDim],
            >()
    });
    w_wave.clone().to_dm_view(&mut device.tdma, unsafe {
        w_bc.view_mut().reshape::<
                Chips,
                WaveCl<W>,
                m![W % ({ Wh<W> }), { Bcs<RowBlocks, Block> } # ({ Cp<W> })],
                m![IndexHeads # ({ Hp<IndexHeads> })],
            >()
    });
    // SAFETY: replicated copies across block-chunk slices share identical per-row query and weights.
    let q_dm: BChunkDm<bf16, Chips, W, RowBlocks, Block, m![{ Hp<IndexHeads> }, IndexDim]> =
        unsafe { q_bc.reshape() };
    let w_dm: BChunkDm<f32, Chips, W, RowBlocks, Block, m![{ Hp<IndexHeads> }]> =
        unsafe { w_bc.reshape() };

    score_block_keys::<IndexHeadsPad<IndexHeads>, IndexDim, RowBlocks, Block, W, Chips>(
        device, &q_dm, &w_dm, &k_dm,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_block_wave<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
    const ALLOW_SHARED: bool,
>(
    device: &mut Device,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
    w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
    keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
    pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
    positions: &HbmTensor<i32, Chips, m![RowBlocks]>,
    lengths_wave: HbmTensorView<'_, i32, Chips, m![W]>,
) -> (
    BPickedDm<i32, Chips, W, RowBlocks, Block, TOP_K>,
    BPickedDm<f32, Chips, W, RowBlocks, Block, TOP_K>,
)
where
    BlockScoreDispatch<ALLOW_SHARED>:
        BlockKeyScorer<IndexHeads, IndexDim, Pages, RowBlocks, Block, W, Chips>,
{
    type Bc<Rb, Bk> = Symbol<BlockChunk<Rb, Bk>>;
    type Bcs<Rb, Bk> = Symbol<BlockChunks<Rb, Bk>>;
    type Wh<W> = Symbol<WaveHalf<W>>;
    type Wc<W> = Symbol<WaveClusters<W>>;
    type Cp<W> = Symbol<ChunkPad<W>>;

    let pages_dm: BChunkDm<
        i32,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Bc<RowBlocks, Block> })],
    > = pages_wave.clone().to_dm(&mut device.tdma);

    let block_scores = BlockScoreDispatch::<ALLOW_SHARED>::score(
        device,
        q_wave,
        w_wave,
        keys,
        pages_wave.clone(),
        &pages_dm,
    );

    let pos_bc: DmTensor<
        i32,
        Chips,
        m![{ Wc<W> } # 2],
        m![{ Wh<W> }, RowBlocks / ({ Bc<RowBlocks, Block> }) # ({ Cp<W> })],
        m![RowBlocks % ({ Bc<RowBlocks, Block> })],
    > = positions.to_dm(&mut device.tdma);
    // SAFETY: replicated ordinal block positions match across all rows in the wave.
    let pos_dm: BChunkDm<
        i32,
        Chips,
        W,
        RowBlocks,
        Block,
        m![RowBlocks % ({ Bc<RowBlocks, Block> })],
    > = unsafe { pos_bc.reshape() };
    let fallback_bc: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Bcs<RowBlocks, Block> } # ({ Cp<W> })],
        m![1 # 8],
    > = pages_wave
        .tile::<m![RowBlocks], 1, m![W, RowBlocks = 1 # RowBlocks]>(0)
        .to_dm(&mut device.tdma);
    let fallback_dm: BChunkDm<i32, Chips, W, RowBlocks, Block, m![1 # 8]> =
        unsafe { fallback_bc.reshape() };
    let len_bc: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Bcs<RowBlocks, Block> } # ({ Cp<W> })],
        m![1 # 8],
    > = lengths_wave.to_dm(&mut device.tdma);
    let len_dm: BChunkDm<i32, Chips, W, RowBlocks, Block, m![1 # 8]> = unsafe { len_bc.reshape() };

    finish_block_wave_dm::<TOP_K, RowBlocks, Block, W, Chips, BlockChunk<RowBlocks, Block>>(
        device,
        &pages_dm,
        &pos_dm,
        &fallback_dm,
        &block_scores,
        &len_dm,
    )
}

fn finish_block_wave_dm<
    const TOP_K: usize,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
    Chunk: AxisName,
>(
    device: &mut Device,
    pages_dm: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]>,
    pos_dm: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]>,
    fallback_dm: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![1 # 8]>,
    block_scores: &BChunkDmBy<bf16, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]>,
    len_dm: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![1 # 8]>,
) -> (
    BPickedDmBy<i32, Chips, W, RowBlocks, Block, Chunk, TOP_K>,
    BPickedDmBy<f32, Chips, W, RowBlocks, Block, Chunk, TOP_K>,
) {
    let rank_vrf: BChunkVrfBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(pos_dm.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, -1i32)
        .vector_clip(
            ClipBinaryOpI32::AddFxp,
            const { (RowBlocks::SIZE - 1) as i32 },
        )
        .vector_final()
        .to_vrf(&mut device.sub);

    let len_vrf: BChunkVrfBy<i32, Chips, W, RowBlocks, Chunk, m![1 # 8]> = device
        .sub
        .begin(len_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    let pos_diff: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(pos_dm.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &len_vrf)
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let valid_tag: BChunkVrfBy<i4, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(pos_diff.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub);

    let shift = const { rank_bits(RowBlocks::SIZE) as i32 };
    let ordered: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(block_scores.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(
            LogicBinaryOpI32::BitXor,
            Branched::imm(BIT0_ONE, 0xffff_0000u32 as i32),
        )
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, i32::MIN))
        .vector_fxp(FxpBinaryOp::LogicRightShift, 16)
        .vector_fxp(FxpBinaryOp::LeftShift, shift)
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let order_keys: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(ordered.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_tagged(&valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_clip(ClipBinaryOpI32::AddFxp, &rank_vrf)
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();

    let fallback_vrf: BChunkVrfBy<i32, Chips, W, RowBlocks, Chunk, m![1 # 8]> = device
        .sub
        .begin(fallback_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    let safe_pages: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(pages_dm.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_tagged(&valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::rf(BIT0_ZERO, &fallback_vrf),
        )
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let mask_bits: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> = device
        .main
        .begin(pages_dm.view())
        .fetch::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks % Chunk / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_tagged(&valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(BIT0_ZERO, f32::NEG_INFINITY.to_bits() as i32),
        )
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();

    filter_selected_blocks::<TOP_K, RowBlocks, Block, W, Chips, Chunk>(
        device,
        &order_keys,
        &safe_pages,
        &mask_bits,
    )
}

const fn can_shared_index_trf<
    IndexHeads: AxisName,
    W: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    IndexDim: AxisName,
>() -> bool {
    IndexHeads::SIZE.is_multiple_of(4)
        && W::SIZE >= 8
        && W::SIZE.is_multiple_of(8)
        && RowBlocks::SIZE <= 256
        && Block::SIZE.is_multiple_of(16)
        && IndexDim::SIZE.is_multiple_of(32)
        && Block::SIZE * IndexDim::SIZE * 2 <= crate::specialize::TRF / 2
}

#[derive(Clone, Debug)]
struct SharedIdxRowParts<W, RowBlocks>(PhantomData<(W, RowBlocks)>);

impl<W: AxisName, RowBlocks: AxisName> AxisName for SharedIdxRowParts<W, RowBlocks> {
    const NAME: Ident = Ident::new("SharedIdxRowParts");
    const SIZE: usize = {
        let wh = WaveHalf::<W>::SIZE;
        if wh <= 4 || RowBlocks::SIZE == 0 || RowBlocks::SIZE > 256 {
            1
        } else {
            let cap_by_slices = 256 / RowBlocks::SIZE;
            let cap = if cap_by_slices < 4 { cap_by_slices } else { 4 };
            let mut rp = 1;
            while rp * 2 <= cap && wh.is_multiple_of(rp * 2) && (wh / (rp * 2)).is_multiple_of(4) {
                rp *= 2;
            }
            rp
        }
    };
}

#[derive(Clone, Debug)]
struct SharedIdxGatherRows<W>(PhantomData<W>);

impl<W: AxisName> AxisName for SharedIdxGatherRows<W> {
    const NAME: Ident = Ident::new("SharedIdxGatherRows");
    const SIZE: usize = {
        let wh = WaveHalf::<W>::SIZE;
        if wh >= 16 && wh.is_multiple_of(16) {
            16
        } else {
            wh
        }
    };
}

#[derive(Clone, Debug)]
struct SharedIdxGatherPad<W>(PhantomData<W>);

impl<W: AxisName> AxisName for SharedIdxGatherPad<W> {
    const NAME: Ident = Ident::new("SharedIdxGatherPad");
    const SIZE: usize = {
        let g = WaveHalf::<W>::SIZE / SharedIdxGatherRows::<W>::SIZE;
        if g > 0 && g <= 256 && 256usize.is_multiple_of(g) {
            256 / g
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct SharedIdxHeadsPad<H>(PhantomData<H>);

impl<H: AxisName> AxisName for SharedIdxHeadsPad<H> {
    const NAME: Ident = Ident::new("SharedIdxHeadsPad");
    const SIZE: usize = H::SIZE.div_ceil(4) * 4;
}

#[derive(Clone, Debug)]
struct SharedIdxLocalRows<W, RowBlocks>(PhantomData<(W, RowBlocks)>);

impl<W: AxisName, RowBlocks: AxisName> AxisName for SharedIdxLocalRows<W, RowBlocks> {
    const NAME: Ident = Ident::new("SharedIdxLocalRows");
    const SIZE: usize = WaveHalf::<W>::SIZE / SharedIdxRowParts::<W, RowBlocks>::SIZE;
}

#[derive(Clone, Debug)]
struct SharedIdxRowPad<RowBlocks>(PhantomData<RowBlocks>);

impl<RowBlocks: AxisName> AxisName for SharedIdxRowPad<RowBlocks> {
    const NAME: Ident = Ident::new("SharedIdxRowPad");
    const SIZE: usize = if RowBlocks::SIZE > 0 && RowBlocks::SIZE <= 256 {
        256 / RowBlocks::SIZE
    } else {
        1
    };
}

fn is_shared_block_pages<W: AxisName, RowBlocks: AxisName, Chips: M + 'static>(
    device: &mut Device,
    pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
) -> bool {
    if const { W::SIZE <= 1 } {
        return false;
    }
    let dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![W, RowBlocks]> =
        pages_wave.to_dm(&mut device.tdma);
    let max_b: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
        .main
        .begin(dm.view())
        .fetch::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![RowBlocks / 8, W, RowBlocks % 8 / 4], m![RowBlocks % 4]>()
        .vector_intra_slice_reduce::<W, m![RowBlocks / 8, RowBlocks % 8 / 4], m![RowBlocks % 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_concat::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let min_b: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
        .main
        .begin(dm.view())
        .fetch::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![RowBlocks / 8, W, RowBlocks % 8 / 4], m![RowBlocks % 4]>()
        .vector_intra_slice_reduce::<W, m![RowBlocks / 8, RowBlocks % 8 / 4], m![RowBlocks % 4]>(
            IntraSliceReduceOpI32::Min,
        )
        .vector_widen_concat::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let min_vrf: VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
        .sub
        .begin(min_b.view())
        .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![1 # 2]> = device
        .main
        .begin(max_b.view())
        .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &min_vrf)
        .vector_narrow_split::<m![RowBlocks / 4], m![RowBlocks % 4]>()
        .vector_intra_slice_reduce::<RowBlocks, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut diff_hbm: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
    diff_dm
        .view()
        .to_hbm_view(&mut device.tdma, diff_hbm.view_mut());
    diff_hbm.view().to_spm(&mut device.tdma) == 0
}

type SharedIdxSl<W, Rb> = m![
    W % ({ Symbol<WaveHalf<W>> }) / ({ Symbol<SharedIdxLocalRows<W, Rb>> })
        # ({ Symbol<SharedIdxRowPad<Rb>> }),
    Rb
];

fn are_waves_shared_block_pages<
    Rows: AxisName,
    RowBlocks: AxisName,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    pages: &HbmTensor<i32, Chips, m![Rows, RowBlocks]>,
    waves: usize,
) -> bool {
    let reduce_wave = |device: &mut Device,
                       wave: usize|
     -> (
        DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]>,
        DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]>,
    ) {
        let dm_raw: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![Rows % W, RowBlocks]> = pages
            .view()
            .tile::<m![Rows / W], 1, m![Rows / W = 1 # (Rows / W), Rows % W, RowBlocks]>(wave)
            .to_dm(&mut device.tdma);
        // SAFETY: `Rows % W` matches `W` identically across every wave tile.
        let dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![W, RowBlocks]> =
            unsafe { dm_raw.reshape() };
        let max_b = device
            .main
            .begin(dm.view())
            .fetch::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
            .collect::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![RowBlocks / 8, W, RowBlocks % 8 / 4], m![RowBlocks % 4]>()
            .vector_intra_slice_reduce::<W, m![RowBlocks / 8, RowBlocks % 8 / 4], m![RowBlocks % 4]>(
                IntraSliceReduceOpI32::Max,
            )
            .vector_widen_concat::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .vector_final()
            .commit_trim::<m![RowBlocks % 8]>()
            .commit();
        let min_b = device
            .main
            .begin(dm.view())
            .fetch::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
            .collect::<m![RowBlocks / 8, W], m![RowBlocks % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![RowBlocks / 8, W, RowBlocks % 8 / 4], m![RowBlocks % 4]>()
            .vector_intra_slice_reduce::<W, m![RowBlocks / 8, RowBlocks % 8 / 4], m![RowBlocks % 4]>(
                IntraSliceReduceOpI32::Min,
            )
            .vector_widen_concat::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .vector_final()
            .commit_trim::<m![RowBlocks % 8]>()
            .commit();
        (max_b, min_b)
    };

    let (mut all_max, mut all_min) = reduce_wave(device, 0);
    for wave in 1..waves {
        let (w_max, w_min) = reduce_wave(device, wave);
        let w_max_vrf: VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
            .sub
            .begin(w_max.view())
            .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .to_vrf();
        all_max = device
            .main
            .begin(all_max.view())
            .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Max, &w_max_vrf)
            .vector_final()
            .commit_trim::<m![RowBlocks % 8]>()
            .commit();
        let w_min_vrf: VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
            .sub
            .begin(w_min.view())
            .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .to_vrf();
        all_min = device
            .main
            .begin(all_min.view())
            .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Min, &w_min_vrf)
            .vector_final()
            .commit_trim::<m![RowBlocks % 8]>()
            .commit();
    }
    let min_vrf: VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
        .sub
        .begin(all_min.view())
        .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![1 # 2]> = device
        .main
        .begin(all_max.view())
        .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &min_vrf)
        .vector_narrow_split::<m![RowBlocks / 4], m![RowBlocks % 4]>()
        .vector_intra_slice_reduce::<RowBlocks, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut diff_hbm: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
    diff_dm
        .view()
        .to_hbm_view(&mut device.tdma, diff_hbm.view_mut());
    diff_hbm.view().to_spm(&mut device.tdma) == 0
}

fn preload_shared_index_k<
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
    pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
) -> DmTensor<bf16, Chips, WaveCl<W>, SharedIdxSl<W, RowBlocks>, m![Block, IndexDim]> {
    type Rpad<Rb> = Symbol<SharedIdxRowPad<Rb>>;

    let mut row0_pages: HbmTensor<i32, Chips, m![RowBlocks]> = HbmTensor::new();
    pages_wave
        .tile::<m![W], 1, m![W = 1 # W, RowBlocks]>(0)
        .to_hbm_view(&mut device.tdma, row0_pages.view_mut());
    let row0_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> =
        row0_pages.to_dm(&mut device.tdma);
    let page_bytes = const { (Block::SIZE * IndexDim::SIZE * bf16::BITS / 8) as i32 };
    let row0_off_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![RowBlocks]> = device
        .main
        .begin(row0_dm.view())
        .fetch::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .collect::<m![RowBlocks / 8], m![RowBlocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, page_bytes)
        .vector_final()
        .commit_trim::<m![RowBlocks % 8]>()
        .commit();
    let row0_offsets: HbmTensor<i32, Chips, m![RowBlocks]> = row0_off_dm.to_hbm(&mut device.tdma);

    let k_once: DmTensor<
        bf16,
        Chips,
        m![1 # 2],
        m![1 # ({ Rpad<RowBlocks> }), RowBlocks],
        m![Block, IndexDim],
    > = keys
        .blocks
        .view()
        .gather::<m![Pages], m![Block, IndexDim]>()
        .by_byte_offsets(&row0_offsets)
        .to_dm(&mut device.tdma);
    let k_hbm: HbmTensor<bf16, Chips, m![RowBlocks, Block, IndexDim]> =
        k_once.to_hbm(&mut device.tdma);
    k_hbm.to_dm(&mut device.tdma)
}

#[allow(clippy::too_many_arguments)]
fn run_shared_block_waves<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
    Chunk: AxisName,
>(
    device: &mut Device,
    query: &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
    keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
    table: &BlockIndexTable<Rows, RowBlocks, Chips>,
    waves: usize,
    pages: &mut HbmTensor<i32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    mask: &mut HbmTensor<f32, Chips, m![Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
) {
    type Bcs<Rb, C> = Symbol<ChunkCount<Rb, C>>;
    type Wh<W> = Symbol<WaveHalf<W>>;
    type Wc<W> = Symbol<WaveClusters<W>>;
    type Cp<W> = Symbol<ChunkPad<W>>;

    let mut p0_buf: HbmTensor<i32, Chips, m![Rows % W, RowBlocks]> = HbmTensor::new();
    table
        .pages
        .view()
        .tile::<m![Rows / W], 1, m![Rows / W = 1 # (Rows / W), Rows % W, RowBlocks]>(0)
        .to_hbm_view(&mut device.tdma, p0_buf.view_mut());
    // SAFETY: contiguous `Rows % W` buffer carries `W::SIZE` rows shared across all active waves.
    let p0_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]> =
        unsafe { p0_buf.view().reshape() };
    let k_dm = preload_shared_index_k::<IndexDim, Pages, RowBlocks, Block, W, Chips>(
        device,
        keys,
        p0_wave.clone(),
    );
    let pages_dm: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> =
        p0_wave.clone().to_dm(&mut device.tdma);
    let pos_bc: DmTensor<
        i32,
        Chips,
        m![{ Wc<W> } # 2],
        m![{ Wh<W> }, RowBlocks / Chunk # ({ Cp<W> })],
        m![RowBlocks % Chunk],
    > = table.positions.to_dm(&mut device.tdma);
    // SAFETY: replicated ordinal block positions match across all rows in every wave.
    let pos_dm: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> =
        unsafe { pos_bc.reshape() };
    let fallback_bc: DmTensor<
        i32,
        Chips,
        WaveCl<W>,
        m![W % ({ Wh<W> }), { Bcs<RowBlocks, Chunk> } # ({ Cp<W> })],
        m![1 # 8],
    > = p0_wave
        .tile::<m![RowBlocks], 1, m![W, RowBlocks = 1 # RowBlocks]>(0)
        .to_dm(&mut device.tdma);
    let fallback_dm: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![1 # 8]> =
        unsafe { fallback_bc.reshape() };

    for wave in 0..waves {
        type Hp<H> = Symbol<SharedIdxHeadsPad<H>>;
        type Lr<W, Rb> = Symbol<SharedIdxLocalRows<W, Rb>>;
        let mut q_dm: DmTensor<
            bf16,
            Chips,
            WaveCl<W>,
            SharedIdxSl<W, RowBlocks>,
            m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, IndexDim],
        > = DmTensor::new();
        let mut w_dm: DmTensor<
            f32,
            Chips,
            WaveCl<W>,
            SharedIdxSl<W, RowBlocks>,
            m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> } / 4, { Hp<IndexHeads> } % 4 # 8],
        > = DmTensor::new();
        if const { IndexHeads::SIZE < SharedIdxHeadsPad::<IndexHeads>::SIZE } {
            q_dm.view_mut()
                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
            w_dm.view_mut().memset(0.0f32, &mut device.sub);
        }
        // SAFETY: `Rows == (Rows / W) * W`; wave tile loads directly without HBM staging.
        unsafe {
            query
                .queries
                .view()
                .reshape::<Chips, m![Rows / W, W, IndexHeads, IndexDim]>()
        }
        .tile::<m![Rows / W], 1, m![Rows / W = 1 # (Rows / W), W, IndexHeads, IndexDim]>(wave)
        .to_dm_view(&mut device.tdma, unsafe {
            q_dm.view_mut().reshape::<
                Chips,
                WaveCl<W>,
                SharedIdxSl<W, RowBlocks>,
                m![W % ({ Lr<W, RowBlocks> }), IndexHeads # ({ Hp<IndexHeads> }), IndexDim],
            >()
        });
        unsafe {
            query
                .weights
                .view()
                .reshape::<Chips, m![Rows / W, W, IndexHeads]>()
        }
        .tile::<m![Rows / W], 1, m![Rows / W = 1 # (Rows / W), W, IndexHeads]>(wave)
        .to_dm_view(&mut device.tdma, unsafe {
            w_dm.view_mut().reshape::<
                Chips,
                WaveCl<W>,
                SharedIdxSl<W, RowBlocks>,
                m![W % ({ Lr<W, RowBlocks> }), IndexHeads / 4, IndexHeads % 4 # 8],
            >()
        });
        let len_bc: DmTensor<
            i32,
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }), { Bcs<RowBlocks, Chunk> } # ({ Cp<W> })],
            m![1 # 8],
        > = unsafe { table.lengths.view().reshape::<Chips, m![Rows / W, W]>() }
            .tile::<m![Rows / W], 1, m![Rows / W = 1 # (Rows / W), W]>(wave)
            .to_dm(&mut device.tdma);
        let len_dm: BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![1 # 8]> =
            unsafe { len_bc.reshape() };

        let block_scores =
            score_block_keys_shared_dm::<IndexHeads, IndexDim, RowBlocks, Block, W, Chips, Chunk>(
                device, &q_dm, &w_dm, &k_dm,
            );
        let (picked_pages, picked_mask) =
            finish_block_wave_dm::<TOP_K, RowBlocks, Block, W, Chips, Chunk>(
                device,
                &pages_dm,
                &pos_dm,
                &fallback_dm,
                &block_scores,
                &len_dm,
            );
        if const { WaveHalf::<W>::SIZE.is_multiple_of(2) && WaveHalf::<W>::SIZE / 2 <= 256 } {
            let pages_staged: DmTensor<
                i32,
                Chips,
                WaveCl<W>,
                m![W % ({ Wh<W> }) / 2 # 256],
                m![W % 2, { Symbol<TopKBlocks<TOP_K, Block>> }],
            > = picked_pages.to_dm(&mut device.tdma);
            let mask_staged: DmTensor<
                f32,
                Chips,
                WaveCl<W>,
                m![W % ({ Wh<W> }) / 2 # 256],
                m![W % 2, { Symbol<TopKBlocks<TOP_K, Block>> }],
            > = picked_mask.to_dm(&mut device.tdma);
            pages_staged.view().to_hbm_view(
                &mut device.tdma,
                // SAFETY: `Rows == (Rows / W) * W`; wave tile stores directly without HBM staging.
                unsafe {
                    pages
                        .view_mut()
                        .reshape::<Chips, m![Rows / W, W, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
                }
                .tile::<m![Rows / W], 1, m![
                    Rows / W = 1 #{!} (Rows / W),
                    W,
                    { Symbol<TopKBlocks<TOP_K, Block>> }
                ]>(wave),
            );
            mask_staged.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    mask.view_mut()
                        .reshape::<Chips, m![Rows / W, W, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
                }
                .tile::<m![Rows / W], 1, m![
                    Rows / W = 1 #{!} (Rows / W),
                    W,
                    { Symbol<TopKBlocks<TOP_K, Block>> }
                ]>(wave),
            );
        } else {
            let pages_staged: DmTensor<
                i32,
                Chips,
                WaveCl<W>,
                m![1 # 256],
                m![W % ({ Wh<W> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
            > = picked_pages.to_dm(&mut device.tdma);
            let mask_staged: DmTensor<
                f32,
                Chips,
                WaveCl<W>,
                m![1 # 256],
                m![W % ({ Wh<W> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
            > = picked_mask.to_dm(&mut device.tdma);
            pages_staged.view().to_hbm_view(
                &mut device.tdma,
                // SAFETY: `Rows == (Rows / W) * W`; wave tile stores directly without HBM staging.
                unsafe {
                    pages
                        .view_mut()
                        .reshape::<Chips, m![Rows / W, W, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
                }
                .tile::<m![Rows / W], 1, m![
                    Rows / W = 1 #{!} (Rows / W),
                    W,
                    { Symbol<TopKBlocks<TOP_K, Block>> }
                ]>(wave),
            );
            mask_staged.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    mask.view_mut()
                        .reshape::<Chips, m![Rows / W, W, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
                }
                .tile::<m![Rows / W], 1, m![
                    Rows / W = 1 #{!} (Rows / W),
                    W,
                    { Symbol<TopKBlocks<TOP_K, Block>> }
                ]>(wave),
            );
        }
    }
}

fn score_block_keys_shared_trf<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Pages: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, IndexHeads, IndexDim]>,
    w_wave: HbmTensorView<'_, f32, Chips, m![W, IndexHeads]>,
    keys: &PagedKeyBlocks<Pages, Block, IndexDim, Chips>,
    pages_wave: HbmTensorView<'_, i32, Chips, m![W, RowBlocks]>,
) -> BChunkDm<
    bf16,
    Chips,
    W,
    RowBlocks,
    Block,
    m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
> {
    type Hp<H> = Symbol<SharedIdxHeadsPad<H>>;
    type Lr<W, Rb> = Symbol<SharedIdxLocalRows<W, Rb>>;

    let k_dm = preload_shared_index_k::<IndexDim, Pages, RowBlocks, Block, W, Chips>(
        device, keys, pages_wave,
    );
    let mut q_dm: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedIdxSl<W, RowBlocks>,
        m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, IndexDim],
    > = DmTensor::new();
    let mut w_dm: DmTensor<
        f32,
        Chips,
        WaveCl<W>,
        SharedIdxSl<W, RowBlocks>,
        m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> } / 4, { Hp<IndexHeads> } % 4 # 8],
    > = DmTensor::new();
    if const { IndexHeads::SIZE < SharedIdxHeadsPad::<IndexHeads>::SIZE } {
        q_dm.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        w_dm.view_mut().memset(0.0f32, &mut device.sub);
    }
    q_wave.to_dm_view(&mut device.tdma, unsafe {
        q_dm.view_mut().reshape::<
            Chips,
            WaveCl<W>,
            SharedIdxSl<W, RowBlocks>,
            m![W % ({ Lr<W, RowBlocks> }), IndexHeads # ({ Hp<IndexHeads> }), IndexDim],
        >()
    });
    w_wave.to_dm_view(&mut device.tdma, unsafe {
        w_dm.view_mut().reshape::<
            Chips,
            WaveCl<W>,
            SharedIdxSl<W, RowBlocks>,
            m![W % ({ Lr<W, RowBlocks> }), IndexHeads / 4, IndexHeads % 4 # 8],
        >()
    });
    score_block_keys_shared_dm::<
        IndexHeads,
        IndexDim,
        RowBlocks,
        Block,
        W,
        Chips,
        BlockChunk<RowBlocks, Block>,
    >(device, &q_dm, &w_dm, &k_dm)
}

fn score_block_keys_shared_dm<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M + 'static,
    Chunk: AxisName,
>(
    device: &mut Device,
    q_dm: &DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedIdxSl<W, RowBlocks>,
        m![
            W % ({ Symbol<SharedIdxLocalRows<W, RowBlocks>> }),
            { Symbol<SharedIdxHeadsPad<IndexHeads>> },
            IndexDim
        ],
    >,
    w_dm: &DmTensor<
        f32,
        Chips,
        WaveCl<W>,
        SharedIdxSl<W, RowBlocks>,
        m![
            W % ({ Symbol<SharedIdxLocalRows<W, RowBlocks>> }),
            { Symbol<SharedIdxHeadsPad<IndexHeads>> } / 4,
            { Symbol<SharedIdxHeadsPad<IndexHeads>> } % 4 # 8
        ],
    >,
    k_dm: &DmTensor<bf16, Chips, WaveCl<W>, SharedIdxSl<W, RowBlocks>, m![Block, IndexDim]>,
) -> BChunkDmBy<bf16, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]> {
    type Hp<H> = Symbol<SharedIdxHeadsPad<H>>;
    type Wh<W> = Symbol<WaveHalf<W>>;
    type Lr<W, Rb> = Symbol<SharedIdxLocalRows<W, Rb>>;
    type Gr<W> = Symbol<SharedIdxGatherRows<W>>;
    type Gp<W> = Symbol<SharedIdxGatherPad<W>>;
    type SharedSl<W, Rb> = SharedIdxSl<W, Rb>;

    let k_trf: TrfTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedSl<W, RowBlocks>,
        m![Block % 8],
        m![Block / 8, IndexDim],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![Block % 8, Block / 8, IndexDim / 16], m![IndexDim % 16]>()
        .collect::<m![Block % 8, Block / 8, IndexDim / 16], m![IndexDim % 16]>()
        .to_trf();

    let head_scores: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedSl<W, RowBlocks>,
        m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, Block],
    > = device
        .main
        .begin(q_dm.view())
        .fetch::<m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, IndexDim / 16], m![
            IndexDim % 16
        ]>()
        .collect::<m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, IndexDim / 16], m![
            IndexDim % 16
        ]>()
        .contract_outer::<
            m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, IndexDim / 32, Block / 8],
            m![IndexDim % 32],
            _,
            _,
            _,
        >(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, Block / 8]>()
        .contract_lane::<m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> }, Block / 8], m![
            Block % 8
        ]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .cast::<bf16, m![Block % 8 # 16]>()
        .commit_trim::<m![Block % 8]>()
        .commit();

    let head_scores_t: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedSl<W, RowBlocks>,
        m![
            W % ({ Lr<W, RowBlocks> }),
            Block / 8,
            { Hp<IndexHeads> } / 4,
            Block % 8,
            { Hp<IndexHeads> } % 4 # 8
        ],
    > = device
        .main
        .begin(head_scores.view())
        .fetch::<m![W % ({ Lr<W, RowBlocks> }), Block / 8, { Hp<IndexHeads> }], m![Block % 8 # 16]>()
        .collect::<m![W % ({ Lr<W, RowBlocks> }), Block / 8, { Hp<IndexHeads> }], m![
            Block % 8 # 16
        ]>()
        .transpose::<
            m![W % ({ Lr<W, RowBlocks> }), Block / 8, { Hp<IndexHeads> } / 4, Block % 8],
            m![{ Hp<IndexHeads> } % 4 # 16],
        >()
        .commit_trim::<m![{ Hp<IndexHeads> } % 4 # 8]>()
        .commit();

    let w_vrf: VrfTensor<
        f32,
        Chips,
        WaveCl<W>,
        SharedSl<W, RowBlocks>,
        m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> } / 4, { Hp<IndexHeads> } % 4 # 8],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> } / 4], m![
            { Hp<IndexHeads> } % 4 # 8
        ]>()
        .collect::<m![W % ({ Lr<W, RowBlocks> }), { Hp<IndexHeads> } / 4], m![
            { Hp<IndexHeads> } % 4 # 8
        ]>()
        .to_vrf();

    let token_scores: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedSl<W, RowBlocks>,
        m![W % ({ Lr<W, RowBlocks> }), Block],
    > = device
        .main
        .begin(head_scores_t.view())
        .fetch::<m![W % ({ Lr<W, RowBlocks> }), Block / 8, { Hp<IndexHeads> } / 4, Block % 8], m![
            { Hp<IndexHeads> } % 4 # 8
        ]>()
        .fetch_cast::<f32>()
        .collect::<m![W % ({ Lr<W, RowBlocks> }), Block / 8, { Hp<IndexHeads> } / 4, Block % 8], m![
            { Hp<IndexHeads> } % 4 # 8
        ]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![{ Hp<IndexHeads> } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
        .vector_intra_slice_reduce::<
            SharedIdxHeadsPad<IndexHeads>,
            m![W % ({ Lr<W, RowBlocks> }), Block / 8, Block % 8],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![W % ({ Lr<W, RowBlocks> }), Block / 4], m![Block % 4 # 16]>()
        .commit_trim::<m![Block % 4]>()
        .commit();

    let per_page: DmTensor<
        bf16,
        Chips,
        WaveCl<W>,
        SharedSl<W, RowBlocks>,
        m![W % ({ Lr<W, RowBlocks> })],
    > = device
        .main
        .begin(token_scores.view())
        .fetch::<m![W % ({ Lr<W, RowBlocks> }), Block / 16], m![Block % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![W % ({ Lr<W, RowBlocks> }), Block / 8], m![Block % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![W % ({ Lr<W, RowBlocks> }), Block / 4], m![Block % 4]>()
        .vector_intra_slice_reduce::<Block, m![W % ({ Lr<W, RowBlocks> })], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![W % ({ Lr<W, RowBlocks> }) / 4], m![W % 4 # 16]>()
        .commit_trim::<m![W % 4]>()
        .commit();

    if const {
        SharedIdxGatherRows::<W>::SIZE.is_multiple_of(4)
            && Chunk::SIZE.is_multiple_of(4)
            && ChunkCount::<RowBlocks, Chunk>::SIZE <= SharedIdxGatherPad::<W>::SIZE
    } {
        let gathered_rb: DmTensor<
            bf16,
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }) / ({ Gr<W> }), RowBlocks / Chunk # ({ Gp<W> })],
            m![RowBlocks % Chunk, W % ({ Gr<W> })],
        > = per_page.to_dm(&mut device.tdma);
        let transposed_rb: DmTensor<
            bf16,
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }) / ({ Gr<W> }), RowBlocks / Chunk # ({ Gp<W> })],
            m![RowBlocks % Chunk / 4, W % ({ Gr<W> }), RowBlocks % 4],
        > = device
            .main
            .begin(gathered_rb.view())
            .fetch::<
                m![
                    RowBlocks % Chunk / 4,
                    W % ({ Gr<W> }) / 4,
                    RowBlocks % 4
                ],
                m![W % 4],
            >()
            .collect::<
                m![
                    RowBlocks % Chunk / 4,
                    W % ({ Gr<W> }) / 4,
                    RowBlocks % 4
                ],
                m![W % 4 # 16],
            >()
            .transpose::<
                m![RowBlocks % Chunk / 4, W % ({ Gr<W> }) / 4, W % 4],
                m![RowBlocks % 4 # 16],
            >()
            .commit_trim::<m![RowBlocks % 4]>()
            .commit();
        transposed_rb.to_dm(&mut device.tdma)
    } else {
        let gathered_rb: DmTensor<
            bf16,
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }) / ({ Lr<W, RowBlocks> }) # 256],
            m![RowBlocks, W % ({ Lr<W, RowBlocks> })],
        > = per_page.to_dm(&mut device.tdma);
        let transposed_rb: DmTensor<
            bf16,
            Chips,
            WaveCl<W>,
            m![W % ({ Wh<W> }) / ({ Lr<W, RowBlocks> }) # 256],
            m![RowBlocks / 4, W % ({ Lr<W, RowBlocks> }), RowBlocks % 4],
        > = device
            .main
            .begin(gathered_rb.view())
            .fetch::<m![RowBlocks / 4, W % ({ Lr<W, RowBlocks> }) / 4, RowBlocks % 4], m![W % 4]>()
            .collect::<
                m![RowBlocks / 4, W % ({ Lr<W, RowBlocks> }) / 4, RowBlocks % 4],
                m![W % 4 # 16],
            >()
            .transpose::<m![RowBlocks / 4, W % ({ Lr<W, RowBlocks> }) / 4, W % 4], m![
                RowBlocks % 4 # 16
            ]>()
            .commit_trim::<m![RowBlocks % 4]>()
            .commit();
        transposed_rb.to_dm(&mut device.tdma)
    }
}

fn score_block_keys<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &BChunkDm<bf16, Chips, W, RowBlocks, Block, m![IndexHeads, IndexDim]>,
    w_dm: &BChunkDm<f32, Chips, W, RowBlocks, Block, m![IndexHeads]>,
    k_dm: &BChunkDm<
        bf16,
        Chips,
        W,
        RowBlocks,
        Block,
        m![{ Symbol<BlockChunkTokens<RowBlocks, Block>> }, IndexDim],
    >,
) -> BChunkDm<
    bf16,
    Chips,
    W,
    RowBlocks,
    Block,
    m![RowBlocks % ({ Symbol<BlockChunk<RowBlocks, Block>> })],
> {
    type Bc<Rb, Bk> = Symbol<BlockChunk<Rb, Bk>>;
    type Bct<Rb, Bk> = Symbol<BlockChunkTokens<Rb, Bk>>;

    let q_trf: BTrfTile<Chips, W, RowBlocks, Block, IndexHeads, IndexDim> = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 16], m![IndexDim % 16]>()
        .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 16], m![IndexDim % 16]>()
        .to_trf();
    let w_vrf: BChunkVrf<f32, Chips, W, RowBlocks, Block, m![IndexHeads]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![IndexHeads / 8], m![IndexHeads % 8]>()
        .collect::<m![IndexHeads / 8], m![IndexHeads % 8]>()
        .to_vrf();
    let token_scores: BChunkDm<bf16, Chips, W, RowBlocks, Block, m![{ Bct<RowBlocks, Block> }]> =
        device
            .main
            .begin(k_dm.view())
            .fetch::<m![{ Bct<RowBlocks, Block> }, IndexDim / 16], m![IndexDim % 16]>()
            .collect::<m![{ Bct<RowBlocks, Block> }, IndexDim / 16], m![IndexDim % 16]>()
            .contract_outer::<
                m![{ Bct<RowBlocks, Block> }, IndexDim / 32, IndexHeads / 8],
                m![IndexDim % 32],
                _,
                _,
                _,
            >(&q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Bct<RowBlocks, Block> }, IndexHeads / 8]>()
            .contract_lane::<m![{ Bct<RowBlocks, Block> }, IndexHeads / 8], m![IndexHeads % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0f32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_narrow_split::<
                m![{ Bct<RowBlocks, Block> }, IndexHeads / 8, IndexHeads % 8 / 4],
                m![IndexHeads % 4],
            >()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                Branched::imm(BIT0_ONE, 0.0f32).rf(BIT0_ZERO, &w_vrf),
            )
            .vector_intra_slice_reduce::<IndexHeads, m![{ Bct<RowBlocks, Block> }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .cast::<bf16, m![1 # 16]>()
            .transpose::<m![{ Bct<RowBlocks, Block> } / 4], m![{ Bct<RowBlocks, Block> } % 4 # 16]>()
            .commit_trim::<m![{ Bct<RowBlocks, Block> } % 4]>()
            .commit();

    // SAFETY: `BlockChunkTokens == (RowBlocks % BlockChunk) * Block` in contiguous token order.
    let by_block = unsafe {
        token_scores.view().reshape::<
            Chips,
            WaveCl<W>,
            BChunkSl<W, RowBlocks, Block>,
            m![RowBlocks % ({ Bc<RowBlocks, Block> }), Block],
        >()
    };
    device
        .main
        .begin(by_block)
        .fetch::<m![RowBlocks % ({ Bc<RowBlocks, Block> }), Block / 16], m![Block % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![RowBlocks % ({ Bc<RowBlocks, Block> }), Block / 8], m![Block % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![RowBlocks % ({ Bc<RowBlocks, Block> }), Block / 4], m![Block % 4]>()
        .vector_intra_slice_reduce::<Block, m![RowBlocks % ({ Bc<RowBlocks, Block> })], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![RowBlocks % ({ Bc<RowBlocks, Block> }) / 4], m![RowBlocks % 4 # 16]>()
        .commit_trim::<m![RowBlocks % 4]>()
        .commit()
}

fn filter_selected_blocks<
    const TOP_K: usize,
    RowBlocks: AxisName,
    Block: AxisName,
    W: AxisName,
    Chips: M,
    Chunk: AxisName,
>(
    device: &mut Device,
    keys: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]>,
    safe_pages: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]>,
    mask_bits: &BChunkDmBy<i32, Chips, W, RowBlocks, Chunk, m![RowBlocks % Chunk]>,
) -> (
    BPickedDmBy<i32, Chips, W, RowBlocks, Block, Chunk, TOP_K>,
    BPickedDmBy<f32, Chips, W, RowBlocks, Block, Chunk, TOP_K>,
) {
    type Sr<Rb, Bk, const K: usize> = Symbol<BlockSelectRatio<Rb, Bk, K>>;
    type Pc<Rb, Bk, C, const K: usize> = Symbol<PickedBlockChunkBy<Rb, Bk, C, K>>;

    // SAFETY: `BlockSelectRatio * PickedBlockChunkBy == Chunk` in contiguous block order.
    let keys_grp = unsafe {
        keys.view().reshape::<
            Chips,
            WaveCl<W>,
            BChunkSlBy<W, RowBlocks, Chunk>,
            m![{ Sr<RowBlocks, Block, TOP_K> }, { Pc<RowBlocks, Block, Chunk, TOP_K> }],
        >()
    };
    let safe_grp = unsafe {
        safe_pages.view().reshape::<
            Chips,
            WaveCl<W>,
            BChunkSlBy<W, RowBlocks, Chunk>,
            m![{ Sr<RowBlocks, Block, TOP_K> }, { Pc<RowBlocks, Block, Chunk, TOP_K> }],
        >()
    };
    let mask_grp = unsafe {
        mask_bits.view().reshape::<
            Chips,
            WaveCl<W>,
            BChunkSlBy<W, RowBlocks, Chunk>,
            m![{ Sr<RowBlocks, Block, TOP_K> }, { Pc<RowBlocks, Block, Chunk, TOP_K> }],
        >()
    };

    let best_key: BChunkVrfBy<
        i32,
        Chips,
        W,
        RowBlocks,
        Chunk,
        m![
            { Pc<RowBlocks, Block, Chunk, TOP_K> } / 4,
            { Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8
        ],
    > = device
        .main
        .begin(keys_grp.clone())
        .fetch::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .collect::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 4]>()
        .vector_intra_slice_reduce::<
            BlockSelectRatio<RowBlocks, Block, TOP_K>,
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 4],
        >(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let diff: BChunkDmBy<
        i32,
        Chips,
        W,
        RowBlocks,
        Chunk,
        m![{ Sr<RowBlocks, Block, TOP_K> }, { Pc<RowBlocks, Block, Chunk, TOP_K> }],
    > = device
        .main
        .begin(keys_grp)
        .fetch::<
            m![{ Sr<RowBlocks, Block, TOP_K> }, { Pc<RowBlocks, Block, Chunk, TOP_K> } / 4],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .collect::<
            m![{ Sr<RowBlocks, Block, TOP_K> }, { Pc<RowBlocks, Block, Chunk, TOP_K> } / 4],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key)
        .vector_final()
        .commit_trim::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4]>()
        .commit();

    let win_tag: BChunkVrfBy<
        i4,
        Chips,
        W,
        RowBlocks,
        Chunk,
        m![
            { Pc<RowBlocks, Block, Chunk, TOP_K> } / 4,
            { Sr<RowBlocks, Block, TOP_K> },
            { Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8
        ],
    > = device
        .main
        .begin(diff.view())
        .fetch::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .collect::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub);

    let picked_idx_chunk: BChunkDmBy<
        i32,
        Chips,
        W,
        RowBlocks,
        Chunk,
        m![{ Pc<RowBlocks, Block, Chunk, TOP_K> }],
    > = device
        .main
        .begin(safe_grp)
        .fetch::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .collect::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .vector_init()
        .vector_tagged(&win_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_narrow_trim::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 4]>()
        .vector_intra_slice_reduce::<
            BlockSelectRatio<RowBlocks, Block, TOP_K>,
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 4],
        >(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8]>()
        .vector_final()
        .commit_trim::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4]>()
        .commit();

    let picked_mask_chunk: BChunkDmBy<
        f32,
        Chips,
        W,
        RowBlocks,
        Chunk,
        m![{ Pc<RowBlocks, Block, Chunk, TOP_K> }],
    > = device
        .main
        .begin(mask_grp)
        .fetch::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .collect::<
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4, { Sr<RowBlocks, Block, TOP_K> }],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8],
        >()
        .vector_init()
        .vector_tagged(&win_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_narrow_trim::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 4]>()
        .vector_intra_slice_reduce::<
            BlockSelectRatio<RowBlocks, Block, TOP_K>,
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } / 4],
            m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 4],
        >(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4 # 8]>()
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![{ Pc<RowBlocks, Block, Chunk, TOP_K> } % 4]>()
        .commit();

    // SAFETY: `ChunkCount == TopKBlocks / PickedBlockChunkBy` and `PickedBlockChunkBy == TopKBlocks % PickedBlockChunkBy`.
    (unsafe { picked_idx_chunk.reshape() }, unsafe {
        picked_mask_chunk.reshape()
    })
}

#[cfg(test)]
mod tests {
    use super::{IndexMap, IndexSelect, context, key_bits, rank_bits};
    use crate::tensor::parallel::Chip;
    use furiosa_opt_core::{Context, Transfer, fits_sram, is_legal_convert, is_legal_mapping};
    use furiosa_opt_std::prelude::*;

    fn select_device_math(
        queries: &[Vec<Vec<f32>>],
        weights: &[Vec<f32>],
        keys: &[Vec<f32>],
        entries: &[i32],
        valid_len: usize,
        top_k: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let count = entries.len();
        let shift = rank_bits(count);
        let bits = key_bits(count);
        let packed: Vec<i32> = (0..count)
            .map(|pos| {
                let rank = (count - 1 - pos) as i32;
                if pos >= valid_len {
                    return rank;
                }
                let key = &keys[entries[pos] as usize];
                let mut sum = 0.0f32;
                for (q_head, &w) in queries[0].iter().zip(weights[0].iter()) {
                    let dot: f32 = q_head.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
                    if dot > 0.0 {
                        sum += w * dot;
                    }
                }
                let rounded = bf16::from_f32(sum).to_f32();
                let raw = rounded.to_bits() as i32;
                let flipped = if rounded < 0.0 {
                    raw ^ (0xffff_0000u32 as i32)
                } else {
                    raw | i32::MIN
                };
                let order = ((flipped as u32) >> 16) as i32;
                (order << shift) + rank
            })
            .collect();

        let mut cand = 1i32 << (bits - 1);
        let mut step = cand as usize;
        let cutoff = top_k as i32 - count as i32;
        for _ in 0..bits {
            let neg_below: i32 = packed.iter().map(|&k| k.saturating_sub(cand) >> 31).sum();
            let half = (step / 2) as i32;
            cand = cand.wrapping_add(if neg_below < cutoff {
                half - step as i32
            } else {
                half
            });
            step /= 2;
        }

        let mut picked_idx = Vec::with_capacity(top_k);
        let mut picked_mask = Vec::with_capacity(top_k);
        for (pos, &k) in packed.iter().enumerate() {
            if k >= cand {
                if pos < valid_len {
                    picked_idx.push(entries[pos]);
                    picked_mask.push(0.0);
                } else {
                    picked_idx.push(entries[0]);
                    picked_mask.push(f32::NEG_INFINITY);
                }
            }
        }
        (picked_idx, picked_mask)
    }

    fn select_reference(
        queries: &[Vec<Vec<f32>>],
        weights: &[Vec<f32>],
        keys: &[Vec<f32>],
        entries: &[i32],
        valid_len: usize,
        top_k: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut scored: Vec<(usize, bool, f32)> = (0..entries.len())
            .map(|pos| {
                if pos >= valid_len {
                    return (pos, false, f32::NEG_INFINITY);
                }
                let key = &keys[entries[pos] as usize];
                let mut sum = 0.0f32;
                for (q_head, &w) in queries[0].iter().zip(weights[0].iter()) {
                    let dot: f32 = q_head.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
                    if dot > 0.0 {
                        sum += w * dot;
                    }
                }
                (pos, true, bf16::from_f32(sum).to_f32())
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut chosen: Vec<(usize, bool)> =
            scored[..top_k].iter().map(|&(p, v, _)| (p, v)).collect();
        chosen.sort_by_key(|&(p, _)| p);
        let idx = chosen
            .iter()
            .map(|&(p, v)| if v { entries[p] } else { entries[0] })
            .collect();
        let mask = chosen
            .iter()
            .map(|&(_, v)| if v { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        (idx, mask)
    }

    /// Weighted ReLU index scoring and bit-bisection Top-K match CPU reference on mixed signs and ties.
    #[test]
    fn selects_exact_top_k_with_earlier_tie_break() {
        let queries = vec![vec![
            vec![1.0, 0.5, -0.25, 0.75],
            vec![-0.5, 1.0, 0.5, 0.25],
        ]];
        let weights = vec![vec![1.5, -0.75]];
        let keys = vec![
            vec![0.2, 0.1, 0.0, 0.1],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![-2.0, -2.0, -2.0, -2.0],
            vec![0.0, 2.0, 0.0, 0.0],
            vec![2.0, 0.5, 0.0, 0.5],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![-1.0, -3.0, -1.0, -1.0],
            vec![0.5, 0.5, 0.5, 0.5],
        ];
        let entries: Vec<i32> = (0..8).collect();
        for top_k in [1, 3, 4, 8] {
            let (got_idx, got_mask) =
                select_device_math(&queries, &weights, &keys, &entries, 8, top_k);
            let (ref_idx, ref_mask) =
                select_reference(&queries, &weights, &keys, &entries, 8, top_k);
            assert_eq!(got_idx, ref_idx, "top_k={top_k} index mismatch");
            assert_eq!(got_mask, ref_mask, "top_k={top_k} mask mismatch");
        }
        let (got_idx, _) = select_device_math(&queries, &weights, &keys, &entries, 8, 2);
        assert_eq!(got_idx, vec![1, 4]);
    }

    /// When visible length is smaller than TOP_K, all visible entries survive and trailing slots are masked.
    #[test]
    fn masks_slots_past_visible_length() {
        let queries = vec![vec![vec![1.0, 0.0], vec![0.0, 1.0]]];
        let weights = vec![vec![-1.0, -1.0]];
        let keys = vec![
            vec![2.0, 0.0],
            vec![0.5, 0.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
        ];
        let entries = vec![7, 6, 5, 4, 3, 2, 1, 0];
        let (got_idx, got_mask) = select_device_math(&queries, &weights, &keys, &entries, 2, 4);
        let (ref_idx, ref_mask) = select_reference(&queries, &weights, &keys, &entries, 2, 4);
        assert_eq!(got_idx, ref_idx);
        assert_eq!(got_mask, ref_mask);
        assert_eq!(got_mask.iter().filter(|m| **m == 0.0).count(), 2);
        assert_eq!(got_mask.iter().filter(|m| m.is_infinite()).count(), 2);
    }

    /// `IndexMap` satisfies five-level DM legality and `context` accepts `Main` or `Sub`.
    #[test]
    fn mapping_and_context_are_legal() {
        axes![R = 64, H = 8, D = 32];
        type Map1 = IndexMap<R, H, D, Chip>;
        type Map4 = IndexMap<R, H, D, m![4]>;
        assert!(is_legal_mapping::<Map1>());
        assert!(fits_sram::<bf16, Map1>());
        assert!(fits_sram::<bf16, Map4>());
        assert!(is_legal_convert::<Map1, Map4>(Transfer::Pdma));
        assert!(!is_legal_convert::<Map1, Map4>(Transfer::Tdma));
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
        let _selector = IndexSelect::<8, (), ()>::default();
    }
}
