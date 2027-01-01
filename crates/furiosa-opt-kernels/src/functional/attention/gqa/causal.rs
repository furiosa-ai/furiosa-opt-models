//! Causal grouped-query attention over contiguous prompt panels.

pub(crate) use crate::functional::attention::full::paged::chunks::Cache as Panel;
use crate::functional::attention::gqa::shard::{Local, Partial, Partition};
use crate::functional::linear::panels::Count;
use crate::primitives::contramap::Fill;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::{Live, Rows};
use crate::tensor::{alloc, cache::KeyValue, prelude::*, view};
use std::marker::PhantomData;

/// Additive mask for the diagonal key panel.
pub type DiagonalMask<Placement, Query> = HbmTensor<f32, Placement, Mask<Query>>;

/// The shards of a causal prompt tile's keys.
pub(crate) struct CausalShards<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>(PhantomData<fn() -> (Placement, Query, LocalKv, Groups, Head)>);

/// Query or attention output in token, local KV head, query group and channel order.
pub(crate) type QueryRows<Placement, Query, LocalKv, Groups, Head> =
    HbmTensor<bf16, Placement, m![Query, LocalKv, Groups, Head]>;
/// Key or value in token, local KV head and channel order.
pub(crate) type KvRows<Placement, Query, LocalKv, Head> =
    HbmTensor<bf16, Placement, m![Query, LocalKv, Head]>;

pub(crate) type Tile = Rows<64>;
type QueryTiles<Query> = m![Query / Tile];
type QueryTile<Query, LocalKv, Groups, Head> =
    m![Query / Tile = 1 # (Query / Tile), Query % Tile, LocalKv, Groups, Head];
type QueryTileMut<Query, LocalKv, Groups, Head> =
    m![Query / Tile = 1 #{!} (Query / Tile), Query % Tile, LocalKv, Groups, Head];
type MaskTiles = Rows<{ Panel::SIZE / Tile::SIZE }>;
/// The mask's rows by query tile, each over the panel's keys.
pub type Mask<Query> = m![MaskTiles, Query % Tile, Panel];

type Clusters<Query> = m![Query % Tile / 32];
type QueryLanes<Query, LocalKv> = m![LocalKv, Query % Tile % 32];
type Slices<Query, LocalKv> = m![{ QueryLanes<Query, LocalKv> }, Panel / 32];
type ShardKeys = m![Panel % 32];
type DmQuery<Placement, Query, LocalKv, Groups, Head> =
    DmTensor<bf16, Placement, Clusters<Query>, Slices<Query, LocalKv>, m![1, Groups, Head]>;
type DmKv<Placement, Query, LocalKv, Head> = DmTensor<
    bf16,
    Placement,
    Clusters<Query>,
    Slices<Query, LocalKv>,
    m![1, KeyValue, { ShardKeys }, Head],
>;
type DmBias<Placement, Query, LocalKv, Groups> =
    DmTensor<f32, Placement, Clusters<Query>, Slices<Query, LocalKv>, m![1, Groups, { ShardKeys }]>;
type Half<Head> = m![1, KeyValue = 1 # 2, { ShardKeys }, Head];
type HalfMut<Head> = m![1, KeyValue = 1 #{!} 2, { ShardKeys }, Head];
type Window<P> = (Partial<P>, Local<P>);
type Panels<Query> = Symbol<Count<Query, Panel>>;

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Partition for CausalShards<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Chip = Placement;
    type Cluster = Clusters<Query>;
    type Slices = Slices<Query, LocalKv>;
    type Agreed = m![{ QueryLanes<Query, LocalKv> }, 4];
    type Merged = m![{ QueryLanes<Query, LocalKv> }, 1 # 4];
    type Rows = m![1];
    type Groups = m![Groups];
    type Head = m![Head];
    type Keys = ShardKeys;
    type Key = Panel;

    const SHARDS: usize = {
        assert!(Panel::SIZE == 4 * 32);
        assert!(Panel::SIZE.is_multiple_of(Tile::SIZE));
        assert!(Query::SIZE > 0 && Query::SIZE.is_multiple_of(Panel::SIZE));
        assert!(LocalKv::SIZE > 0 && LocalKv::SIZE * 32 * 4 <= 256);
        assert!(Groups::SIZE > 0 && Head::SIZE > 0);
        4
    };
    const DIVISOR: f32 = {
        let scale = f32::from_bits(SCALE as u32);
        let divisor = 1.0 / scale;
        assert!((1.0 / divisor).to_bits() == scale.to_bits());
        divisor
    };
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> CausalShards<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn load_bias(
        device: &mut Device,
        diagonal: &DiagonalMask<Placement, Query>,
        tile: usize,
        bias: &mut DmBias<Placement, Query, LocalKv, Groups>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![MaskTiles], 1, m![MaskTiles = 1 # MaskTiles, Query % Tile, Panel], _>(
                    diagonal.view(),
                    tile,
                ),
                bias.view_mut(),
            ),
        );
    }

    fn attend_pair(
        device: &mut Device,
        query: &DmQuery<Placement, Query, LocalKv, Groups, Head>,
        kv: &DmKv<Placement, Query, LocalKv, Head>,
        bias: &DmBias<Placement, Query, LocalKv, Groups>,
    ) -> Window<Self> {
        let mut partial = alloc::<Partial<Self>>();
        let mut lse = alloc::<Local<Self>>();
        Self::attend_precise::<m![1], _, _, _, _, _>(
            device,
            query.view(),
            view::tile::<m![KeyValue], 1, Half<Head>, _>(kv.view(), 0),
            view::tile::<m![KeyValue], 1, Half<Head>, _>(kv.view(), 1),
            bias.view(),
            partial.view_mut(),
            lse.view_mut(),
        );
        (partial, lse)
    }

    fn load(
        device: &mut Device,
        (key, value): (
            &KvRows<Placement, Query, LocalKv, Head>,
            &KvRows<Placement, Query, LocalKv, Head>,
        ),
        panel: usize,
        kv: &mut DmKv<Placement, Query, LocalKv, Head>,
    ) {
        type PanelRows<Query, LocalKv, Head> =
            m![{ Panels<Query> } = 1 # ({ Panels<Query> }), Panel, LocalKv, Head];
        #[unroll]
        for half in 0..2 {
            let source = [key, value][half];
            let source = view::relabel::<
                HbmTensorView<_, Placement, m![{ Panels<Query> }, Panel, LocalKv, Head]>,
                _,
            >(source.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![{ Panels<Query> }], 1, PanelRows<Query, LocalKv, Head>, _>(
                        source, panel,
                    ),
                    view::tile::<m![KeyValue], 1, HalfMut<Head>, _>(kv.view_mut(), half),
                ),
            );
        }
    }

    /// Each live query panel attended over the key panels up to its own, `mask` over the last.
    pub(crate) fn attend(
        device: &mut Device,
        query: HbmTensorView<'_, bf16, Placement, m![Query, LocalKv, Groups, Head]>,
        key: &KvRows<Placement, Query, LocalKv, Head>,
        value: &KvRows<Placement, Query, LocalKv, Head>,
        mask: &DiagonalMask<Placement, Query>,
        work: &Live<(), Query, Panel>,
    ) -> QueryRows<Placement, Query, LocalKv, Groups, Head> {
        let mut output = alloc::<QueryRows<Placement, Query, LocalKv, Groups, Head>>();
        let mut zero_bias = alloc::<DmBias<Placement, Query, LocalKv, Groups>>();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, zero_bias.view_mut()),
        );
        for tile in 0..work.interval().count::<Tile>() {
            let diagonal = tile / MaskTiles::SIZE;
            let queries = contramap::<
                DmQuery<Placement, Query, LocalKv, Groups, Head>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<QueryTiles<Query>, 1, QueryTile<Query, LocalKv, Groups, Head>, _>(
                    query.clone(),
                    tile,
                ),
            );
            let window = |device: &mut Device, panel| {
                let mut kv = alloc::<DmKv<_, _, _, _>>();
                Self::load(device, (key, value), panel, &mut kv);
                if panel == diagonal {
                    let mut bias = alloc::<DmBias<_, _, _, _>>();
                    Self::load_bias(device, mask, tile % MaskTiles::SIZE, &mut bias);
                    Self::attend_pair(device, &queries, &kv, &bias)
                } else {
                    Self::attend_pair(device, &queries, &kv, &zero_bias)
                }
            };
            let mask = Self::windows(device, diagonal, window);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    mask.view(),
                    view::tile::<QueryTiles<Query>, 1, QueryTileMut<Query, LocalKv, Groups, Head>, _>(
                        output.view_mut(),
                        tile,
                    ),
                ),
            );
        }
        output
    }
}
