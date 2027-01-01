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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::models::diffusion::minimax_h3::text_encoder::Causal;
    use crate::tensor::scalar::Index;
    use furiosa_opt_std::runtime::launch;

    axes![Capacity = 256, KvHeads = 2, Groups = 8, Head = 128];
    type Chip = m![1];
    type Queries = QueryRows<Chip, Capacity, KvHeads, Groups, Head>;
    type Keys = KvRows<Chip, Capacity, KvHeads, Head>;
    const SCALE: usize = crate::functional::attention::geometry::scale(Head::SIZE);
    type Attention = Causal<Chip, Capacity, KvHeads, Groups, Head, SCALE>;

    #[device(chip = 1)]
    fn attend(
        device: &mut Device,
        mask: &DiagonalMask<Chip, Capacity>,
        queries: &Queries,
        keys: &Keys,
        values: &Keys,
        count: &Index<Chip>,
    ) -> Queries {
        let work = Live::<(), Capacity, Panel>::read_blocks(count);
        // SAFETY: read-only aliases pass the three operands under the same runtime prefix.
        let (q, k, v): (
            Live<Queries, Capacity, Panel>,
            Live<Keys, Capacity, Panel>,
            Live<Keys, Capacity, Panel>,
        ) = unsafe {
            (
                work.with(queries.view().alias()),
                work.with(keys.view().alias()),
                work.with(values.view().alias()),
            )
        };
        Attention::default()
            .forward(device, (&q, &k, &v, mask))
            .into_value()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn agrees_with_causal_softmax_across_key_panels() {
        const VALID: usize = 141;
        let query = |row: usize, head: usize, group: usize, dim: usize| {
            ((row * 5 + head * 11 + group * 7 + dim * 3) % 29) as f32 / 32.0 - 0.4375
        };
        let key = |row: usize, head: usize, dim: usize| {
            if row >= VALID {
                2.0
            } else {
                ((row * 7 + head * 3 + dim * 5) % 23) as f32 / 32.0 - 0.375
            }
        };
        let value = |row: usize, head: usize, dim: usize| {
            if row >= VALID {
                32.0
            } else {
                ((row * 13 + head * 7 + dim * 3) % 31) as f32 / 32.0
            }
        };

        let mut device = crate::tests::open(attend.topology());
        let mask =
            HostTensor::<f32, Mask<Capacity>>::from_vec((0..Panel::SIZE * Panel::SIZE).map(|at| {
                match at % Panel::SIZE <= at / Panel::SIZE {
                    true => 0.0,
                    false => f32::NEG_INFINITY,
                }
            }))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let make_queries = |poison_second: bool| {
            HostTensor::<bf16, m![Capacity, KvHeads, Groups, Head]>::from_vec(
                (0..Capacity::SIZE * KvHeads::SIZE * Groups::SIZE * Head::SIZE).map(|at| {
                    let row = at / (KvHeads::SIZE * Groups::SIZE * Head::SIZE);
                    if poison_second && row >= Panel::SIZE {
                        bf16::from_f32(f32::NAN)
                    } else {
                        let head = at / (Groups::SIZE * Head::SIZE) % KvHeads::SIZE;
                        let group = at / Head::SIZE % Groups::SIZE;
                        let dim = at % Head::SIZE;
                        bf16::from_f32(query(row, head, group, dim))
                    }
                }),
            )
        };
        let make_kv = |sample: &dyn Fn(usize, usize, usize) -> f32, poison_second: bool| {
            HostTensor::<bf16, m![Capacity, KvHeads, Head]>::from_vec(
                (0..Capacity::SIZE * KvHeads::SIZE * Head::SIZE).map(|at| {
                    let row = at / (Head::SIZE * KvHeads::SIZE);
                    if poison_second && row >= Panel::SIZE {
                        bf16::from_f32(f32::NAN)
                    } else {
                        bf16::from_f32(sample(
                            row,
                            at / Head::SIZE % KvHeads::SIZE,
                            at % Head::SIZE,
                        ))
                    }
                }),
            )
        };

        let scale = f64::from(f32::from_bits(SCALE as u32));
        let check = |actual: &[bf16], rows: &[usize]| {
            for &row in rows {
                for head in 0..KvHeads::SIZE {
                    for group in 0..Groups::SIZE {
                        let logits: Vec<f64> = (0..=row)
                            .map(|at| {
                                (0..Head::SIZE)
                                    .map(|dim| {
                                        f64::from(
                                            bf16::from_f32(query(row, head, group, dim)).to_f32(),
                                        ) * f64::from(bf16::from_f32(key(at, head, dim)).to_f32())
                                    })
                                    .sum::<f64>()
                                    * scale
                            })
                            .collect();
                        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<_> = logits.iter().map(|&x| (x - max).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for dim in 0..Head::SIZE {
                            let want = weights
                                .iter()
                                .enumerate()
                                .map(|(at, weight)| {
                                    weight
                                        * f64::from(bf16::from_f32(value(at, head, dim)).to_f32())
                                })
                                .sum::<f64>()
                                / total;
                            let index = ((row * KvHeads::SIZE + head) * Groups::SIZE + group)
                                * Head::SIZE
                                + dim;
                            let got = f64::from(actual[index].to_f32());
                            assert!(
                                got.is_finite() && (got - want).abs() <= 1.0 / 128.0,
                                "row {row}, head {head}, group {group}, feature {dim}: {got:?} != {want:?}"
                            );
                        }
                    }
                }
            }
        };

        // Two panels: exercises both off-diagonal zero_bias and diagonal causal mask.
        let queries = make_queries(false).to_hbm(&mut device.pdma).await.unwrap();
        let keys = make_kv(&key, false).to_hbm(&mut device.pdma).await.unwrap();
        let values = make_kv(&value, false)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let two = HostTensor::<i32, m![1]>::from_vec(vec![2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let actual = launch(attend, (&mut device, &mask, &queries, &keys, &values, &two))
            .await
            .unwrap()
            .to_host::<m![Capacity, KvHeads, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check(&actual, &[0, 63, 64, 127, 128, VALID - 1]);

        // Single panel: NaN poison in unvisited panel 1 must not contaminate panel 0.
        let queries = make_queries(true).to_hbm(&mut device.pdma).await.unwrap();
        let keys = make_kv(&key, true).to_hbm(&mut device.pdma).await.unwrap();
        let values = make_kv(&value, true)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let one = HostTensor::<i32, m![1]>::from_vec(vec![1])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let actual = launch(attend, (&mut device, &mask, &queries, &keys, &values, &one))
            .await
            .unwrap()
            .to_host::<m![Capacity, KvHeads, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check(&actual, &[0, 63, 64, 127]);
    }
}
