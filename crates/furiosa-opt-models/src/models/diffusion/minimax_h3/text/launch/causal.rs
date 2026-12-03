//! Four-chip causal grouped-query attention over one H3 prefill chunk.

use super::super::{Groups, SCALE};
use super::{
    Cache, Chips as Placement, Chunk, ChunkRows as Query, Head, LocalKv, Panels, WriteSlots,
};
use crate::Op;
use crate::ops::attention::full::paged::chunks::Cache as Panel;
use crate::ops::attention::gqa::shard::{Local, Partial, Partition};
use crate::ops::index::gather::{Gather, Read};
use crate::ops::index::scatter::Scatter;
use crate::tensor::axis::{Eight, Rows};
use crate::tensor::cache::{Block, KeyValue};
use crate::tensor::live::Live;
use crate::tensor::mapping::BroadcastClusters;
use furiosa_opt_std::prelude::*;
use std::io;
use std::marker::PhantomData;

/// Query or attention output in token, local KV head, query group and channel order.
pub(super) type QueryRows = HbmTensor<bf16, Placement, m![Query, LocalKv, Groups, Head]>;
/// Key or value in token, local KV head and channel order.
pub(super) type KvRows = HbmTensor<bf16, Placement, m![Query, LocalKv, Head]>;

type QueryTiles = m![Query / Eight];
type QueryTile = m![Query / Eight = 1 # (Query / Eight), Query % Eight, LocalKv, Groups, Head];
type QueryTileMut =
    m![Query / Eight = 1 #{!} (Query / Eight), Query % Eight, LocalKv, Groups, Head];
type MaskTiles = Rows<{ Query::SIZE / Eight::SIZE }>;
type Mask = m![MaskTiles, Query % Eight, Panel];
type FreshBlocks = Rows<{ Query::SIZE / Block::SIZE }>;

type Clusters = m![Query % Eight / 4];
type Slices = m![LocalKv, Query % Eight % 4, 1 # (16 / LocalKv), Panel / 32];
type ShardKeys = m![Panel % 32];
type DmQuery = DmTensor<bf16, Placement, Clusters, Slices, m![1, Groups, Head]>;
type DmKv = DmTensor<bf16, Placement, Clusters, Slices, m![1, KeyValue, { ShardKeys }, Head]>;
type DmBias = DmTensor<f32, Placement, Clusters, Slices, m![1, Groups, { ShardKeys }]>;
type Half = m![1, KeyValue = 1 # 2, { ShardKeys }, Head];
type HalfMut = m![1, KeyValue = 1 #{!} 2, { ShardKeys }, Head];

/// Four 32-key shards per query and local KV head. Each cluster handles four query lanes.
struct Shards;

impl Partition for Shards {
    type Chip = Placement;
    type Cluster = Clusters;
    type Slices = Slices;
    type Agreed = m![LocalKv, Query % Eight % 4, 1 # (16 / LocalKv), 4];
    type Merged = m![LocalKv, Query % Eight % 4, 1 # (16 / LocalKv), 1 # 4];
    type Rows = m![1];
    type Groups = m![Groups];
    type Head = m![Head];
    type Keys = ShardKeys;
    type Key = Panel;

    const SHARDS: usize = {
        assert!(Panel::SIZE == 4 * 32);
        4
    };
    const DIVISOR: f32 = {
        let scale = f32::from_bits(SCALE as u32);
        let divisor = 1.0 / scale;
        assert!((1.0 / divisor).to_bits() == scale.to_bits());
        divisor
    };
}

/// Scaled dot-product attention for post-normalization, post-rotary Q/K and projected V.
/// All panel rows must be initialized. Only live K/V rows are published to the layer cache.
#[derive(DeviceSend)]
pub struct Causal {
    diagonal: HbmTensor<f32, Placement, Mask>,
}

impl Causal {
    /// Place the diagonal panel's additive mask once for reuse by every chunk and layer.
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let bias = (0..Query::SIZE * Panel::SIZE).map(|at| {
            if at % Panel::SIZE <= at / Panel::SIZE {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        });
        let diagonal = HostTensor::<f32, Mask>::from_vec(bias)
            .to_hbm::<Placement, Mask>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Ok(Self { diagonal })
    }
}

impl Causal {
    pub(super) fn forward(
        &self,
        device: &mut Device,
        chunk: &Chunk,
        pool: &mut Cache,
        (query, key, value): (&QueryRows, &KvRows, &KvRows),
    ) -> QueryRows {
        let live = Live::<(), Query>::read(&chunk.tokens.count);
        let committed = chunk.history.extent::<m![Panels]>();
        let mut output = QueryRows::new();
        // The dense projections operate on a whole panel. Write its padding rows too
        // so the next layer never reads uninitialized features.
        for tile in 0..<QueryTiles as M>::SIZE {
            let query: DmQuery = query
                .view()
                .tile::<QueryTiles, 1, QueryTile>(tile)
                .to_dm(&mut device.tdma);
            // Every earlier panel is fully visible. The final panel is the query tile's own and
            // receives the triangular mask. `windows` folds every panel into one softmax.
            let last = committed;
            let attended = Shards::windows(device, last, |device, panel| {
                let mut kv = DmKv::new();
                if panel < committed {
                    let history = history(device, pool, chunk, panel);
                    // SAFETY: the panel's blocks are contiguous in logical token order.
                    unsafe {
                        history
                            .view()
                            .reshape::<Placement, m![Panel, KeyValue, LocalKv, Head]>()
                    }
                    .to_dm_view(&mut device.tdma, kv.view_mut());
                } else {
                    fresh(device, (key, value), &mut kv);
                }
                let mut bias = DmBias::new();
                if panel == last {
                    self.diagonal
                        .view()
                        .tile::<m![MaskTiles], 1, m![MaskTiles = 1 # MaskTiles, Query % Eight, Panel]>(
                            tile,
                        )
                        .to_dm_view(&mut device.tdma, bias.view_mut());
                } else {
                    bias.view_mut().memset(0.0, &mut device.sub);
                }
                let mut partial = Partial::<Shards>::new();
                let mut lse = Local::<Shards>::new();
                Shards::attend_precise::<m![1], _, _, _, _, _>(
                    device,
                    query.view(),
                    kv.view().tile::<m![KeyValue], 1, Half>(0),
                    kv.view().tile::<m![KeyValue], 1, Half>(1),
                    bias.view(),
                    partial.view_mut(),
                    lse.view_mut(),
                );
                (partial, lse)
            });
            attended.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<QueryTiles, 1, QueryTileMut>(tile),
            );
        }
        publish(device, pool, &chunk.slots, live, (key, value));
        output
    }
}

fn history(
    device: &mut Device,
    pool: &Cache,
    chunk: &Chunk,
    panel: usize,
) -> HbmTensor<bf16, Placement, m![{ super::PanelBlocks }, Block, KeyValue, LocalKv, Head]> {
    type Entries = super::PanelBlocks;
    type Slices = m![LocalKv, Panel / Block # (256 / LocalKv)];
    // SAFETY: panel is within the committed history of this checked chunk.
    let entries: HbmTensor<i32, Placement, Entries> = unsafe {
        chunk
            .table
            .view()
            .tile::<m![Panels], 1, m![Panels = 1 # Panels, { Entries }]>(panel)
            .alias()
    };
    let rows: DmTensor<bf16, Placement, BroadcastClusters, Slices, m![Block, KeyValue, Head]> =
        Op::forward(
            &Gather,
            device,
            Read {
                pool: crate::tensor::cache::Layer {
                    blocks: pool,
                    entry: 0,
                },
                indices: &entries,
                output: PhantomData,
            },
        );
    rows.to_hbm(&mut device.tdma)
}

fn fresh(device: &mut Device, (key, value): (&KvRows, &KvRows), kv: &mut DmKv) {
    // SAFETY: the complete projected chunk provides one attention panel in the same row order.
    let key = unsafe { key.view().reshape::<Placement, m![Panel, LocalKv, Head]>() };
    let value = unsafe {
        value
            .view()
            .reshape::<Placement, m![Panel, LocalKv, Head]>()
    };
    key.to_dm_view(
        &mut device.tdma,
        kv.view_mut().tile::<m![KeyValue], 1, HalfMut>(0),
    );
    value.to_dm_view(
        &mut device.tdma,
        kv.view_mut().tile::<m![KeyValue], 1, HalfMut>(1),
    );
}

fn publish(
    device: &mut Device,
    pool: &mut Cache,
    slots: &WriteSlots,
    live: Live<(), Query>,
    (key, value): (&KvRows, &KvRows),
) {
    type Rows = m![FreshBlocks = 1 # FreshBlocks, Block];
    type Token = DmTensor<
        bf16,
        Placement,
        BroadcastClusters,
        m![LocalKv, 1 # (256 / LocalKv)],
        m![Block, KeyValue, Head],
    >;
    type BlockHalf = m![Block, KeyValue = 1 #{!} 2, Head];
    let complete = live.rows() / Block::SIZE;
    for block in 0..complete {
        let mut token = Token::new();
        #[unroll]
        for which in 0..KeyValue::SIZE {
            let rows = [key, value][which];
            // SAFETY: the contiguous query axis is read as consecutive blocks.
            unsafe {
                rows.view()
                    .reshape::<Placement, m![FreshBlocks, Block, LocalKv, Head]>()
            }
            .tile::<m![FreshBlocks], 1, m![{ Rows }, LocalKv, Head]>(block)
            .to_dm_view(
                &mut device.tdma,
                token.view_mut().tile::<m![KeyValue], 1, BlockHalf>(which),
            );
        }
        // SAFETY: the immutable slot window is aligned and has one distinct entry per live row.
        let slots: HbmTensor<i32, Placement, m![Block]> = unsafe {
            slots
                .view()
                .reshape::<Placement, m![FreshBlocks, Block]>()
                .tile::<m![FreshBlocks], 1, Rows>(block)
                .alias()
        };
        Op::forward(&Scatter, device, (&mut *pool, &slots, &token));
    }
    // The final partial block writes only its live slots. These rows start on a block
    // boundary, so the general scatter's leading partial-tile loop would be statically empty.
    for lane in 0..live.rows() % Block::SIZE {
        let row = complete * Block::SIZE + lane;
        let mut slot: HbmTensor<i32, Placement, m![1]> = HbmTensor::new();
        slots
            .view()
            .tile::<m![Query], 1, m![Query = 1 # Query]>(row)
            .to_hbm_view(&mut device.tdma, slot.view_mut());
        let take_row = |device: &mut Device, rows: &KvRows| {
            let mut token: HbmTensor<bf16, Placement, m![LocalKv, Head]> = HbmTensor::new();
            rows.view()
                .tile::<m![Query], 1, m![Query = 1 # Query, LocalKv, Head]>(row)
                .to_hbm_view(&mut device.tdma, token.view_mut());
            token
        };
        let key = take_row(device, key);
        let value = take_row(device, value);
        Op::forward(&Scatter, device, (&mut *pool, &slot, (&key, &value)));
    }
}
