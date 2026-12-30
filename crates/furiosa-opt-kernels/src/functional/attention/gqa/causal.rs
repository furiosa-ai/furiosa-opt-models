//! Causal grouped-query attention over contiguous prompt panels.

use crate::Module;
use crate::functional::attention::full::paged::chunks::Cache as Panel;
use crate::functional::attention::gqa::shard::{Local, Partial, Partition};
use crate::functional::linear::panels::Count;
use crate::primitives::hardware::layout::Hbm;

use crate::primitives::{Transport, contramap};
use crate::tensor::cache::KeyValue;
use crate::tensor::live::{Live, Rows};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Additive mask for the diagonal key panel.
pub type DiagonalMask<Placement, Query> = HbmTensor<f32, Placement, Mask<Query>>;

/// Scaled dot-product attention for post-normalization, post-rotary Q/K and projected V.
/// Each panel uses `attend_precise` with FP32 logits, softmax statistics, and partial sums.
#[derive(DeviceSend, Transfer)]
pub struct Causal<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>(pub PhantomData<fn() -> (Placement, Query, LocalKv, Groups, Head)>);

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Clone for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Copy for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Default for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// All operands must share the same prefix block count; `query` supplies it.
impl<
    'a,
    'm,
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'m DiagonalMask<Placement, Query>,
    )> for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): (
            &'a Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'m DiagonalMask<Placement, Query>,
        ),
    ) -> Self::Output {
        query.with(Self::attend(
            device,
            query.value().view(),
            key.value(),
            value.value(),
            mask,
            &query.with(()),
        ))
    }
}

/// All operands must share the same prefix block count; `query` supplies it.
impl<
    'a,
    'm,
    Placement: M,
    Query: AxisName,
    QHeads: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'m DiagonalMask<Placement, Query>,
    )> for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): (
            &'a Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'m DiagonalMask<Placement, Query>,
        ),
    ) -> Self::Output {
        const { assert!(QHeads::SIZE == LocalKv::SIZE * Groups::SIZE) };
        let grouped =
            Hbm::<Placement, m![Query, LocalKv, Groups, Head]>::regroup_view(query.value().view());
        let attended = Self::attend(
            device,
            grouped,
            key.value(),
            value.value(),
            mask,
            &query.with(()),
        );
        query.with(Hbm::<_, _>::regroup(attended))
    }
}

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
> Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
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
                diagonal
                    .view()
                    .tile::<m![MaskTiles], 1, m![MaskTiles = 1 # MaskTiles, Query % Tile, Panel]>(
                        tile,
                    ),
                bias.view_mut(),
            ),
        );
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
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    source.tile::<m![{ Panels<Query> }], 1, PanelRows<Query, LocalKv, Head>>(panel),
                    kv.view_mut().tile::<m![KeyValue], 1, HalfMut<Head>>(half),
                ),
            );
        }
    }

    fn attend(
        device: &mut Device,
        query: HbmTensorView<'_, bf16, Placement, m![Query, LocalKv, Groups, Head]>,
        key: &KvRows<Placement, Query, LocalKv, Head>,
        value: &KvRows<Placement, Query, LocalKv, Head>,
        mask: &DiagonalMask<Placement, Query>,
        work: &Live<(), Query, Panel>,
    ) -> QueryRows<Placement, Query, LocalKv, Groups, Head> {
        let mut output = QueryRows::<Placement, Query, LocalKv, Groups, Head>::new();
        let mut zero_bias = DmBias::<Placement, Query, LocalKv, Groups>::new();
        zero_bias.view_mut().memset(0.0, &mut device.sub);
        for tile in 0..work.interval().count::<Tile>() {
            let diagonal = tile / MaskTiles::SIZE;
            let queries = contramap::<
                DmQuery<Placement, Query, LocalKv, Groups, Head>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                query.tile::<QueryTiles<Query>, 1, QueryTile<Query, LocalKv, Groups, Head>>(tile),
            );
            let window = |device: &mut Device, panel| {
                let mut kv = DmKv::new();
                Self::load_panel(device, (key, value), panel, &mut kv);
                if panel == diagonal {
                    let mut bias = DmBias::new();
                    Self::load_bias(device, mask, tile % MaskTiles::SIZE, &mut bias);
                    Self::attend_window(device, &queries, &kv, &bias)
                } else {
                    Self::attend_window(device, &queries, &kv, &zero_bias)
                }
            };
            let mask = Self::windows(device, diagonal, window);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    mask.view(),
                    output
                        .view_mut()
                        .tile::<QueryTiles<Query>, 1, QueryTileMut<Query, LocalKv, Groups, Head>>(
                            tile,
                        ),
                ),
            );
        }
        output
    }
}

/// Build the common additive mask for the diagonal key panel.
pub fn diagonal_mask<Query: AxisName>() -> HostTensor<f32, Mask<Query>> {
    const {
        assert!(Query::SIZE > 0 && Query::SIZE.is_multiple_of(Panel::SIZE));
        assert!(Panel::SIZE.is_multiple_of(Tile::SIZE));
    }
    let bias = (0..Panel::SIZE * Panel::SIZE).map(|at| {
        if at % Panel::SIZE <= at / Panel::SIZE {
            0.0
        } else {
            f32::NEG_INFINITY
        }
    });
    HostTensor::from_vec(bias)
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
    const SCALE: usize = crate::functional::attention::geometry::scale(Head::SIZE);
    type Attention = Causal<Chip, Capacity, KvHeads, Groups, Head, SCALE>;

    #[device(chip = 1)]
    fn attend(
        device: &mut Device,
        mask: &DiagonalMask<Chip, Capacity>,
        queries: &Queries,
        keys: &Keys,
        values: &Keys,
        count: &Value<Chip>,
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
        let mask = diagonal_mask::<Capacity>()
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
