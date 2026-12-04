//! Four-chip causal grouped-query attention over one H3 prefill chunk.

use super::super::{Groups, SCALE};
use super::{Chips as Placement, ChunkRows as Query, Head, LocalKv, PanelCount, Panels};
use crate::ops::attention::full::paged::chunks::Cache as Panel;
use crate::ops::attention::gqa::shard::{Local, Partial, Partition};
use crate::tensor::axis::Rows;
use crate::tensor::cache::KeyValue;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// Query or attention output in token, local KV head, query group and channel order.
pub(super) type QueryRows = HbmTensor<bf16, Placement, m![Query, LocalKv, Groups, Head]>;
/// Key or value in token, local KV head and channel order.
type KvRows = HbmTensor<bf16, Placement, m![Query, LocalKv, Head]>;

type Tile = Rows<64>;
type QueryTiles = m![Query / Tile];
type QueryTile = m![Query / Tile = 1 # (Query / Tile), Query % Tile, LocalKv, Groups, Head];
type QueryTileMut = m![Query / Tile = 1 #{!} (Query / Tile), Query % Tile, LocalKv, Groups, Head];
type MaskTiles = Rows<{ Panel::SIZE / Tile::SIZE }>;
type Mask = m![MaskTiles, Query % Tile, Panel];

type Clusters = m![Query % Tile / 32];
type QueryLanes = m![LocalKv, Query % Tile % 32];
type Slices = m![{ QueryLanes }, Panel / 32];
type ShardKeys = m![Panel % 32];
type DmQuery = DmTensor<bf16, Placement, Clusters, Slices, m![1, Groups, Head]>;
type DmKv = DmTensor<bf16, Placement, Clusters, Slices, m![1, KeyValue, { ShardKeys }, Head]>;
type DmBias = DmTensor<f32, Placement, Clusters, Slices, m![1, Groups, { ShardKeys }]>;
type Half = m![1, KeyValue = 1 # 2, { ShardKeys }, Head];
type HalfMut = m![1, KeyValue = 1 #{!} 2, { ShardKeys }, Head];
type Window = (Partial<Shards>, Local<Shards>);

/// Four 32-key shards per query and local KV head. Each cluster handles 32 query lanes.
struct Shards;

impl Partition for Shards {
    type Chip = Placement;
    type Cluster = Clusters;
    type Slices = Slices;
    type Agreed = m![{ QueryLanes }, 4];
    type Merged = m![{ QueryLanes }, 1 # 4];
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
/// The projected K/V panels are contiguous and initialized through the padded final block.
#[derive(DeviceSend)]
pub struct Causal {
    diagonal: HbmTensor<f32, Placement, Mask>,
}

impl Causal {
    /// Build the common additive mask for the diagonal key panel.
    pub fn mask() -> HostTensor<f32, Mask> {
        let bias = (0..Panel::SIZE * Panel::SIZE).map(|at| {
            if at % Panel::SIZE <= at / Panel::SIZE {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        });
        HostTensor::from_vec(bias)
    }

    /// Bind the diagonal mask prepared during encoder placement.
    pub fn new(diagonal: HbmTensor<f32, Placement, Mask>) -> Self {
        Self { diagonal }
    }

    pub(super) fn forward(
        &self,
        device: &mut Device,
        work: &Live<(), Query>,
        qkv: (&QueryRows, &KvRows, &KvRows),
    ) -> QueryRows {
        let (query, key, value) = qkv;
        let mut output = QueryRows::new();
        const { assert!(Panel::SIZE.is_multiple_of(Tile::SIZE)) };
        for tile in 0..work.count::<Tile>() {
            let diagonal = tile / MaskTiles::SIZE;
            let queries: DmQuery = query
                .view()
                .tile::<QueryTiles, 1, QueryTile>(tile)
                .to_dm(&mut device.tdma);
            let window = |device: &mut Device, panel| {
                let mut kv = DmKv::new();
                let mut bias = DmBias::new();
                load_panel(device, (key, value), panel, &mut kv);
                if panel == diagonal {
                    self.load_bias(device, tile % MaskTiles::SIZE, &mut bias);
                } else {
                    bias.view_mut().memset(0.0, &mut device.sub);
                }
                attend_window(device, &queries, &kv, &bias)
            };
            Shards::windows(device, diagonal, window)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    output.view_mut().tile::<QueryTiles, 1, QueryTileMut>(tile),
                );
        }
        output
    }

    fn load_bias(&self, device: &mut Device, tile: usize, bias: &mut DmBias) {
        self.diagonal
            .view()
            .tile::<m![MaskTiles], 1, m![MaskTiles = 1 # MaskTiles, Query % Tile, Panel]>(tile)
            .to_dm_view(&mut device.tdma, bias.view_mut());
    }
}

fn attend_window(device: &mut Device, query: &DmQuery, kv: &DmKv, bias: &DmBias) -> Window {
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
}

fn load_panel(device: &mut Device, (key, value): (&KvRows, &KvRows), panel: usize, kv: &mut DmKv) {
    type PanelRows = m![PanelCount = 1 # PanelCount, Panel, LocalKv, Head];
    #[unroll]
    for half in 0..2 {
        let source = [key, value][half];
        // SAFETY: the tokens are laid out in contiguous key panels.
        let source = unsafe {
            source
                .view()
                .reshape::<Placement, m![PanelCount, Panel, LocalKv, Head]>()
        };
        source.tile::<Panels, 1, PanelRows>(panel).to_dm_view(
            &mut device.tdma,
            kv.view_mut().tile::<m![KeyValue], 1, HalfMut>(half),
        );
    }
}
