//! Causal grouped-query attention over contiguous prompt panels.

use crate::Op;
use crate::ops::attention::full::paged::chunks::Cache as Panel;
use crate::ops::attention::gqa::shard::{Local, Partial, Partition};
use crate::ops::index::panels::Count;
use crate::tensor::axis::Rows;
use crate::tensor::cache::KeyValue;
use crate::tensor::live::BlockPrefix;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Query or attention output in token, local KV head, query group and channel order.
type QueryRows<Placement, Query, LocalKv, Groups, Head> =
    HbmTensor<bf16, Placement, m![Query, LocalKv, Groups, Head]>;
/// Key or value in token, local KV head and channel order.
type KvRows<Placement, Query, LocalKv, Head> = HbmTensor<bf16, Placement, m![Query, LocalKv, Head]>;

type Tile = Rows<64>;
type QueryTiles<Query> = m![Query / Tile];
type QueryTile<Query, LocalKv, Groups, Head> =
    m![Query / Tile = 1 # (Query / Tile), Query % Tile, LocalKv, Groups, Head];
type QueryTileMut<Query, LocalKv, Groups, Head> =
    m![Query / Tile = 1 #{!} (Query / Tile), Query % Tile, LocalKv, Groups, Head];
type MaskTiles = Rows<{ Panel::SIZE / Tile::SIZE }>;
type Mask<Query> = m![MaskTiles, Query % Tile, Panel];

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
> Partition for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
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
/// Each panel uses `attend_precise` with FP32 logits, softmax statistics, and partial sums.
/// The value contraction uses BF16 weights plus a second BF16 contraction for their rounding residual.
/// The projected K/V panels are contiguous and initialized through the padded final block.
#[derive(DeviceSend)]
pub struct Causal<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> {
    diagonal: HbmTensor<f32, Placement, Mask<Query>>,
    geometry: PhantomData<(LocalKv, Groups, Head)>,
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    /// Build the common additive mask for the diagonal key panel.
    pub fn mask() -> HostTensor<f32, Mask<Query>> {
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
    pub fn new(diagonal: HbmTensor<f32, Placement, Mask<Query>>) -> Self {
        Self {
            diagonal,
            geometry: PhantomData,
        }
    }

    fn load_bias(
        &self,
        device: &mut Device,
        tile: usize,
        bias: &mut DmBias<Placement, Query, LocalKv, Groups>,
    ) {
        self.diagonal
            .view()
            .tile::<m![MaskTiles], 1, m![MaskTiles = 1 # MaskTiles, Query % Tile, Panel]>(tile)
            .to_dm_view(&mut device.tdma, bias.view_mut());
    }

    fn attend_window(
        device: &mut Device,
        query: &DmQuery<Placement, Query, LocalKv, Groups, Head>,
        kv: &DmKv<Placement, Query, LocalKv, Head>,
        bias: &DmBias<Placement, Query, LocalKv, Groups>,
    ) -> Window<Self> {
        let mut partial = Partial::<Self>::new();
        let mut lse = Local::<Self>::new();
        Self::attend_precise::<m![1], _, _, _, _, _>(
            device,
            query.view(),
            kv.view().tile::<m![KeyValue], 1, Half<Head>>(0),
            kv.view().tile::<m![KeyValue], 1, Half<Head>>(1),
            bias.view(),
            partial.view_mut(),
            lse.view_mut(),
        );
        (partial, lse)
    }

    fn load_panel(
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
            // SAFETY: the tokens are laid out in contiguous key panels.
            let source = unsafe {
                source
                    .view()
                    .reshape::<Placement, m![{ Panels<Query> }, Panel, LocalKv, Head]>()
            };
            source
                .tile::<m![{ Panels<Query> }], 1, PanelRows<Query, LocalKv, Head>>(panel)
                .to_dm_view(
                    &mut device.tdma,
                    kv.view_mut().tile::<m![KeyValue], 1, HalfMut<Head>>(half),
                );
        }
    }
}

type Qkv<'a, Placement, Query, LocalKv, Groups, Head> = (
    &'a QueryRows<Placement, Query, LocalKv, Groups, Head>,
    &'a KvRows<Placement, Query, LocalKv, Head>,
    &'a KvRows<Placement, Query, LocalKv, Head>,
);

impl<
    'a,
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Op<&BlockPrefix<Qkv<'a, Placement, Query, LocalKv, Groups, Head>, Query, Panel>>
    for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = QueryRows<Placement, Query, LocalKv, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        work: &BlockPrefix<Qkv<'a, Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
    ) -> Self::Output {
        let &(query, key, value) = work.value();
        let mut output = Self::Output::new();
        const { assert!(Panel::SIZE.is_multiple_of(Tile::SIZE)) };
        for tile in 0..work.interval().count::<Tile>() {
            let diagonal = tile / MaskTiles::SIZE;
            let queries: DmQuery<Placement, Query, LocalKv, Groups, Head> = query
                .view()
                .tile::<QueryTiles<Query>, 1, QueryTile<Query, LocalKv, Groups, Head>>(tile)
                .to_dm(&mut device.tdma);
            let window = |device: &mut Device, panel| {
                let mut kv = DmKv::new();
                let mut bias = DmBias::new();
                Self::load_panel(device, (key, value), panel, &mut kv);
                if panel == diagonal {
                    self.load_bias(device, tile % MaskTiles::SIZE, &mut bias);
                } else {
                    bias.view_mut().memset(0.0, &mut device.sub);
                }
                Self::attend_window(device, &queries, &kv, &bias)
            };
            Self::windows(device, diagonal, window).view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<QueryTiles<Query>, 1, QueryTileMut<Query, LocalKv, Groups, Head>>(tile),
            );
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::runtime::launch;

    axes![Capacity = 256, KvHeads = 2, Groups = 8, Head = 128];
    type Chip = m![1];
    type Queries = QueryRows<Chip, Capacity, KvHeads, Groups, Head>;
    type Keys = KvRows<Chip, Capacity, KvHeads, Head>;
    const SCALE: usize = crate::ops::attention::geometry::scale(Head::SIZE);
    type Attention = Causal<Chip, Capacity, KvHeads, Groups, Head, SCALE>;

    #[device(chip = 1)]
    fn attend(
        device: &mut Device,
        attention: &Attention,
        queries: &Queries,
        keys: &Keys,
        values: &Keys,
        count: &Value<Chip>,
    ) -> Queries {
        let work = BlockPrefix::read(count);
        attention.forward(device, &work.with((queries, keys, values)))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn agrees_with_causal_softmax_across_key_panels() {
        const VALID: usize = 141;
        let key = |row: usize, head: usize| {
            if row >= VALID {
                2.0
            } else {
                ((row * 7 + head * 3) % 23) as f32 / 32.0 - 0.375
            }
        };
        let value = |row: usize, head: usize, dim: usize| {
            if row >= VALID {
                32.0
            } else {
                ((row * 13 + head * 7 + dim * 3) % 31) as f32 / 32.0
            }
        };
        let query = |group: usize| (group as f32 + 1.0) / 16.0;

        let mut device = crate::tests::open(attend.topology());
        let mask = Attention::mask().to_hbm(&mut device.pdma).await.unwrap();
        let attention = Attention::new(mask);
        let queries = HostTensor::<bf16, m![Capacity, KvHeads, Groups, Head]>::from_vec(
            (0..Capacity::SIZE * KvHeads::SIZE * Groups::SIZE * Head::SIZE)
                .map(|at| bf16::from_f32(query(at / Head::SIZE % Groups::SIZE))),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let keys_or_values = |sample: &dyn Fn(usize, usize, usize) -> f32| {
            HostTensor::<bf16, m![Capacity, KvHeads, Head]>::from_vec(
                (0..Capacity::SIZE * KvHeads::SIZE * Head::SIZE).map(|at| {
                    bf16::from_f32(sample(
                        at / (Head::SIZE * KvHeads::SIZE),
                        at / Head::SIZE % KvHeads::SIZE,
                        at % Head::SIZE,
                    ))
                }),
            )
        };
        let keys = keys_or_values(&|row, head, _| key(row, head))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let values = keys_or_values(&value)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let count = HostTensor::<i32, m![1]>::from_vec(vec![2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let actual = launch(
            attend,
            (&mut device, &attention, &queries, &keys, &values, &count),
        )
        .await
        .unwrap()
        .to_host::<m![Capacity, KvHeads, Groups, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

        let scale = f64::from(f32::from_bits(SCALE as u32));
        for row in [0, 63, 64, 127, 128, VALID - 1] {
            for head in 0..KvHeads::SIZE {
                for group in 0..Groups::SIZE {
                    let weights: Vec<_> = (0..=row)
                        .map(|at| {
                            (f64::from(query(group) * key(at, head)) * Head::SIZE as f64 * scale)
                                .exp()
                        })
                        .collect();
                    let total: f64 = weights.iter().sum();
                    for dim in 0..Head::SIZE {
                        let want = weights
                            .iter()
                            .enumerate()
                            .map(|(at, weight)| weight * f64::from(value(at, head, dim)))
                            .sum::<f64>()
                            / total;
                        let index = ((row * KvHeads::SIZE + head) * Groups::SIZE + group)
                            * Head::SIZE
                            + dim;
                        let got = f64::from(actual[index].to_f32());
                        assert!(
                            (got - want).abs() <= 1.0 / 128.0,
                            "row {row}, head {head}, group {group}, feature {dim}: {got:?} != {want:?}"
                        );
                    }
                }
            }
        }
    }
}
