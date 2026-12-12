use super::partition::Geometry;
use super::{Attended, Cache, Paged, Windowed, shard};
use crate::ops::index::table::{BlockCounts, BlockIndex};
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::live::Live;
use crate::tensor::scalar::Value;
use crate::{Module, Op, ops::pointwise::cast::Convert};
use furiosa_opt_std::prelude::*;

use crate::tensor::{mapping::BroadcastClusters as Cluster, parallel::Chip};

axes![PeChunks2 = 2, PeTiles4 = 4, PeChunks8 = 8, PeTiles1 = 1];

type Slices<Heads> = m![Heads, 1 # (16 / Heads), Cache / 32];
type Merged<Heads> = m![Heads, 1 # (16 / Heads), 1 # 16];
type Query<Queries, Head, Chips = Chip> = HbmTensor<bf16, Chips, m![Queries, Head]>;

/// Cache blocks as the sparse DMA writes them, before element conversion.
type CacheTile<Heads, Head, D = bf16, Chips = Chip> = DmTensor<
    D,
    Chips,
    Cluster,
    m![Heads, 1 # (16 / Heads), BlockIndex / 2],
    m![1, KeyValue, BlockIndex % 2, Block, Head],
>;

/// Block-table byte offsets, per-window visibility and the count of windows after the first.
#[derive(DeviceSend)]
pub struct Read<Windows: AxisName, Chips: M = Chip> {
    /// Physical block byte offsets in logical window order.
    pub blocks: HbmTensor<i32, Chips, m![Windows, BlockIndex]>,
    /// Number of blocks read by each attention window.
    pub lengths: HbmTensor<i32, Chips, m![Windows, 1]>,
    /// Additive attention mask for each token in each window.
    pub bias: HbmTensor<f32, Chips, m![Windows, Cache]>,
    /// Number of windows after the first; zero still attends to window zero.
    pub rest: HbmTensor<i32, Chips, m![1]>,
}

/// The pool blocks each row of an envelope attends over, as the block-indexed history of a step.
#[derive(DeviceSend)]
pub struct Pages<Rows: AxisName, Windows: AxisName, Chips: M = Chip> {
    /// Byte offsets of pool blocks, per row and window. Every entry must be readable, including
    /// rounded overfetch.
    pub table: HbmTensor<i32, Chips, m![Rows, Windows, BlockIndex]>,
    /// Blocks read per row and window, including the block of the row's own token.
    pub lengths: BlockCounts<Rows, Windows, Chips>,
    /// Additive mask of each token: 0 for the visible prefix, padding past it.
    pub bias: HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    /// Windows after the first, which every row attends over at least.
    pub rest: Value<Chips>,
}

type Partition<Heads, Groups, Head, const SCALE: usize, Chips> = Geometry<
    Chips,
    Cluster,
    Slices<Heads>,
    m![Heads, 1 # (16 / Heads), 16],
    Merged<Heads>,
    m![1],
    m![Groups],
    m![Head],
    m![Cache % 32],
    Cache,
    16,
    SCALE,
>;

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Queries: AxisName,
    const SCALE: usize,
    D: MaterializableScalar + FetchCast<f32>,
    Chip: M,
>
    !Op<(
        &Query<Queries, Head, Chip>,
        &Blocks<Heads, Head, D, Chip>,
        &Read<Windows, Chip>,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Queries: AxisName,
    const SCALE: usize,
    D: MaterializableScalar + FetchCast<f32>,
    Chip: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &Query<Queries, Head, Chip>,
            &Blocks<Heads, Head, D, Chip>,
            &Read<Windows, Chip>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Windowed<Heads, Groups, Head, SCALE>
where
    Convert<bf16>: for<'s> crate::Module<
            CacheTile<Heads, Head, D, Chip>,
            (),
            &'s mut (),
            Output = CacheTile<Heads, Head, bf16, Chip>,
        >,
{
    type Output = Query<Queries, Head, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, cache, read): (
            &Query<Queries, Head, Chip>,
            &Blocks<Heads, Head, D, Chip>,
            &Read<Windows, Chip>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "gqa::Windowed executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "gqa::Windowed requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "gqa::Windowed requires Quant::Inherit or Quant::Bf16"
            );
            assert!(Queries::SIZE == Heads::SIZE * Groups::SIZE);
            assert!(Heads::SIZE > 0 && 16 % Heads::SIZE == 0);
            assert!(Windows::SIZE > 0);
        }
        let query: DmTensor<
            bf16,
            Chip,
            Cluster,
            m![Heads, 1 # (16 / Heads), 16],
            m![1, Groups, Head],
        > = unsafe { query.view().reshape::<Chip, m![Heads, Groups, Head]>() }
            .to_dm(&mut device.tdma);
        // The broadcast copies become the shards that consume the same query.
        let query: DmTensor<bf16, Chip, Cluster, Slices<Heads>, m![1, Groups, Head]> =
            unsafe { query.reshape() };
        let attended = <Partition<Heads, Groups, Head, SCALE, Chip> as shard::Partition>::windows(
            device,
            read.rest.extent::<m![Windows]>(),
            |device, at| {
                let mut blocks: HbmTensor<i32, Chip, m![BlockIndex]> = HbmTensor::new();
                read.blocks
                    .view()
                    .tile::<m![Windows], 1, m![Windows = 1 # Windows, BlockIndex]>(at)
                    .to_hbm_view(&mut device.tdma, blocks.view_mut());
                let mut lengths: HbmTensor<i32, Chip, m![1]> = HbmTensor::new();
                read.lengths
                    .view()
                    .tile::<m![Windows], 1, m![Windows = 1 # Windows, 1]>(at)
                    .to_hbm_view(&mut device.tdma, lengths.view_mut());
                let in_dm: CacheTile<Heads, Head, D, Chip> = cache
                    .tokens
                    .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                    .by_byte_offsets(&blocks)
                    .prefix::<m![BlockIndex], _>(&lengths, 0)
                    .to_dm(&mut device.tdma);
                let in_dm =
                    crate::Module::forward(&Convert::<bf16>::default(), device, (), &mut (), in_dm);
                // Two consecutive blocks fill each shard's 32 token slots.
                let in_dm: DmTensor<
                    bf16,
                    Chip,
                    Cluster,
                    Slices<Heads>,
                    m![1, KeyValue, Cache % 32, Head],
                > = unsafe { in_dm.reshape() };
                let mut bias: DmTensor<
                    f32,
                    Chip,
                    Cluster,
                    Slices<Heads>,
                    m![1, Groups, Cache % 32],
                > = DmTensor::new();
                read.bias
                    .view()
                    .tile::<m![Windows], 1, m![Windows = 1 # Windows, Cache]>(at)
                    .to_dm_view(&mut device.tdma, bias.view_mut());
                let mut partial =
                    shard::Partial::<Partition<Heads, Groups, Head, SCALE, Chip>>::new();
                let mut lse = shard::Local::<Partition<Heads, Groups, Head, SCALE, Chip>>::new();
                <Partition<Heads, Groups, Head, SCALE, Chip> as shard::Partition>::attend_precise::<
                    m![1],
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    query.view(),
                    in_dm
                        .view()
                        .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, Cache % 32, Head]>(0),
                    in_dm
                        .view()
                        .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, Cache % 32, Head]>(1),
                    bias.view(),
                    partial.view_mut(),
                    lse.view_mut(),
                );
                (partial, lse)
            },
        );
        let output: HbmTensor<bf16, Chip, m![Heads, Groups, Head]> =
            attended.to_hbm(&mut device.tdma);
        unsafe { output.reshape() }
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Queries: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    Chip: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const SCALE: usize,
>
    crate::Module<
        (
            &Query<Queries, Head, Chip>,
            &Blocks<Heads, Head, D, Chip>,
            &Read<Windows, Chip>,
        ),
        PlainEnvArg,
        &mut (),
    > for Windowed<Heads, Groups, Head, SCALE>
where
    Convert<bf16>: for<'s> crate::Module<
            CacheTile<Heads, Head, D, Chip>,
            (),
            &'s mut (),
            Output = CacheTile<Heads, Head, bf16, Chip>,
        >,
{
    type Output = Query<Queries, Head, Chip>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &Query<Queries, Head, Chip>,
            &Blocks<Heads, Head, D, Chip>,
            &Read<Windows, Chip>,
        ),
    ) -> Query<Queries, Head, Chip> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::memory;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![
        Heads = 8,
        Groups = 2,
        Head = 256,
        FullHeads = 1,
        FullGroups = 16,
        FullHead = 512,
        Queries = 16,
        Windows = 3,
        Tokens = 1536
    ];

    const UNIT: usize = 1.0_f32.to_bits() as usize;

    #[device(chip = 1)]
    fn forward<H: AxisName, G: AxisName, D: AxisName, const SCALE: usize>(
        device: &mut Device,
        attention: &Windowed<H, G, D, SCALE>,
        query: &Query<Queries, D>,
        cache: &Blocks<H, D>,
        read: &Read<Windows>,
    ) -> Query<Queries, D> {
        Module::forward(
            attention,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            &mut (),
            (query, cache, read),
        )
    }

    /// Each length's attention, checked against an oracle that applies `SCALE` to the scores.
    async fn check<H: AxisName, G: AxisName, D: AxisName, const SCALE: usize>(
        device: &mut Device,
    ) -> Vec<Vec<bf16>> {
        let scale = f32::from_bits(SCALE as u32) as f64;
        let mut attended = Vec::new();
        let values = (0..Tokens::SIZE * 2 * H::SIZE * D::SIZE)
            .map(|at| {
                let token = at / (2 * H::SIZE * D::SIZE);
                let channel = at % D::SIZE;
                bf16::from_f32(if token >= 1100 {
                    f32::NAN
                } else if at / (H::SIZE * D::SIZE) % 2 == 1 {
                    ((token * 7 + channel * 3) % 19) as f32 / 16.0 - 0.5
                } else {
                    match channel {
                        0 => 32.0 + (token / 512) as f32 / 2.0,
                        1 => (token % 17) as f32 / 4.0 - 2.0,
                        _ => 0.0,
                    }
                })
            })
            .collect::<Vec<_>>();
        let storage = HostBufferSlice::from(&bf16::to_buf(&values))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let stride = Block::SIZE * 2 * H::SIZE * D::SIZE * 2;
        let cache = Blocks {
            tokens: memory::blocks(storage, stride).unwrap().into(),
        };
        let query =
            HostTensor::<bf16, m![Queries, D]>::from_vec((0..Queries::SIZE * D::SIZE).map(|at| {
                bf16::from_f32(match at % D::SIZE {
                    0 => 1.0,
                    1 => (at / D::SIZE % 4 + 1) as f32 / 32.0,
                    _ => 0.0,
                })
            }))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        for length in [31usize, 513, 1100] {
            let read = Read {
                blocks: HostTensor::<i32, m![Windows, BlockIndex]>::from_vec(
                    (0..Tokens::SIZE / Block::SIZE).map(|i| (i * stride) as i32),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),

                lengths: HostTensor::<i32, m![Windows, 1]>::from_vec(
                    (0..Windows::SIZE)
                        .map(|i| length.saturating_sub(i * 512).min(512).div_ceil(16) as i32),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                bias: HostTensor::<f32, m![Windows, Cache]>::from_vec(
                    (0..Tokens::SIZE).map(|i| if i < length { 0.0 } else { f32::NEG_INFINITY }),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                rest: HostTensor::<i32, m![1]>::from_vec([((length - 1) / 512) as i32])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap()
                    .into(),
            };
            let actual = launch(
                forward,
                (
                    &mut *device,
                    &Windowed::<H, G, D, SCALE>::default(),
                    &query,
                    &cache,
                    &read,
                ),
            )
            .await
            .unwrap()
            .to_host::<m![Queries, D]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            for head in 0..Queries::SIZE {
                let weights = (0..length)
                    .map(|token| {
                        let base = token * 2 * H::SIZE * D::SIZE + head / G::SIZE * D::SIZE;
                        (scale
                            * ((values[base].to_f32() as f64 - 33.0)
                                + (head % 4 + 1) as f64 / 32.0 * values[base + 1].to_f32() as f64))
                            .exp()
                    })
                    .collect::<Vec<_>>();
                let sum = weights.iter().sum::<f64>();
                for channel in 0..D::SIZE {
                    let expected = weights
                        .iter()
                        .enumerate()
                        .map(|(token, weight)| {
                            let at = (token * 2 + 1) * H::SIZE * D::SIZE
                                + head / G::SIZE * D::SIZE
                                + channel;
                            weight * values[at].to_f32() as f64 / sum
                        })
                        .sum::<f64>();
                    let expected = bf16::from_f32(expected as f32).to_f32();
                    let actual = actual[head * D::SIZE + channel].to_f32();
                    assert!(
                        (actual - expected).abs() < 0.001,
                        "length {length}, head {head}, channel {channel}: {actual} vs {expected}"
                    );
                }
            }
            attended.push(actual);
        }
        attended
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_score_differences_across_blocks() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(forward.topology());
        check::<Heads, Groups, Head, UNIT>(&mut device).await;
        check::<FullHeads, FullGroups, FullHead, UNIT>(&mut device).await;
    }

    /// Two leaves that differ only in their scale attend differently, each as an oracle that
    /// applies its own scale says.
    #[tokio::test(flavor = "current_thread")]
    async fn scores_scale_by_the_leaf_scale() {
        const HALF: usize = 0.5_f32.to_bits() as usize;
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(forward.topology());
        let unit = check::<Heads, Groups, Head, UNIT>(&mut device).await;
        let half = check::<Heads, Groups, Head, HALF>(&mut device).await;
        assert_ne!(unit, half, "the scale did not change the attention");
    }

    /// `gqa::Windowed` honors `Method<{ Context::Main }, { Transfer::Noop|Tdma }, { Quant::Bf16|Inherit }>` and plain env.
    #[test]
    fn windowed_honors_method_and_plain_env() {
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type MainTdma = Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>;
        let _witness: fn(
            &mut Device,
            &Windowed<Heads, Groups, Head, { 1.0_f32.to_bits() as usize }>,
            &Query<Queries, Head>,
            &Blocks<Heads, Head>,
            &Read<Windows>,
        ) -> Query<Queries, Head> = |device, attn, q, blocks, read| {
            let _a = Module::forward(
                attn,
                &mut *device,
                MainBf16::default(),
                &mut (),
                (q, blocks, read),
            );
            let _b = Module::forward(
                attn,
                &mut *device,
                MainTdma::default(),
                &mut (),
                (q, blocks, read),
            );
            Module::forward(attn, device, (), &mut (), (q, blocks, read))
        };
        let _ = _witness;
    }
}

/// Each live row's queries, as attention projects them, attend over the pages its row of the
/// read operand names in the layer's blocks; a row group past the live rows reads nothing.
impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    const SCALE: usize,
>
    !Op<(
        &Live<super::super::Heads<Rows, Heads, Groups, Head>, Rows>,
        &Blocks<Heads, Head>,
        &Pages<Rows, Windows>,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    const SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &Live<super::super::Heads<Rows, Heads, Groups, Head>, Rows>,
            &Blocks<Heads, Head>,
            &Pages<Rows, Windows>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = Live<Attended<Rows, Heads, Groups, Head>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, blocks, read): (
            &Live<super::super::Heads<Rows, Heads, Groups, Head>, Rows>,
            &Blocks<Heads, Head>,
            &Pages<Rows, Windows>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "gqa::Windowed executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "gqa::Windowed requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "gqa::Windowed requires Quant::Inherit or Quant::Bf16"
            );
        }
        let mut heads = DmTensor::new();
        query
            .value()
            .view()
            .to_dm_view(&mut device.tdma, heads.view_mut());
        let history = Paged {
            blocks,
            table: &read.table,
            lengths: &read.lengths,
        };
        query.with(Op::forward(
            self,
            device,
            (&heads, &history, &read.bias, &read.rest, query.with(())),
        ))
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const SCALE: usize,
>
    crate::Module<
        (
            &Live<super::super::Heads<Rows, Heads, Groups, Head>, Rows>,
            &Blocks<Heads, Head>,
            &Pages<Rows, Windows>,
        ),
        PlainEnvArg,
        &mut (),
    > for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = Live<Attended<Rows, Heads, Groups, Head>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &Live<super::super::Heads<Rows, Heads, Groups, Head>, Rows>,
            &Blocks<Heads, Head>,
            &Pages<Rows, Windows>,
        ),
    ) -> Live<Attended<Rows, Heads, Groups, Head>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

/// Full-envelope HBM row-major queries attended over paged multi-chip KV blocks.
impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    D: super::shard::KvScalar,
    Chips: M,
    const SCALE: usize,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<Heads, Head, D, Chips>,
        &Pages<Rows, Windows, Chips>,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    D: super::shard::KvScalar,
    Chips: M,
    const SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, D, Chips>,
            &Pages<Rows, Windows, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, blocks, read): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, D, Chips>,
            &Pages<Rows, Windows, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "gqa::Windowed executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "gqa::Windowed requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "gqa::Windowed requires Quant::Inherit or Quant::Bf16"
            );
            assert!(Queries::SIZE == Heads::SIZE * Groups::SIZE * Head::SIZE);
        }
        let history = Paged {
            blocks,
            table: &read.table,
            lengths: &read.lengths,
        };
        let mut out: HbmTensor<bf16, Chips, m![Rows, Heads, Groups, Head]> = HbmTensor::new();
        // SAFETY: `Queries == Heads * Groups * Head`, so reshaping preserves row-major cell order.
        let q_heads = unsafe {
            query
                .view()
                .reshape::<Chips, m![Rows, Heads, Groups, Head]>()
        };
        let rest = read.rest.extent::<m![{ Symbol<super::Rest<Windows>> }]>();
        if const { Head::SIZE <= 128 } {
            if const { <super::PackedTiles<Rows, Heads, 32> as M>::SIZE == 1 } {
                self.packed_single_hbm::<Rows, Windows, _, Chips, 32>(
                    device,
                    (q_heads, &history, &read.bias, rest),
                    &mut out,
                );
            } else {
                assert!(super::Pack::<Rows, Heads, 32>::SIZE > 1);
                assert!(
                    <super::PackedTiles<Rows, Heads, 32> as M>::SIZE >= 2
                        && <super::PackedTiles<Rows, Heads, 32> as M>::SIZE.is_multiple_of(2)
                );
                self.packed_pairs_hbm::<Rows, Windows, _, Chips, 32>(
                    device,
                    (q_heads, &history, &read.bias, rest),
                    &mut out,
                );
            }
        } else {
            assert!(super::Pack::<Rows, Heads, 16>::SIZE > 1);
            assert!(
                <super::PackedTiles<Rows, Heads, 16> as M>::SIZE >= 2
                    && <super::PackedTiles<Rows, Heads, 16> as M>::SIZE.is_multiple_of(2)
            );
            self.packed_pairs_hbm::<Rows, Windows, _, Chips, 16>(
                device,
                (q_heads, &history, &read.bias, rest),
                &mut out,
            );
        }
        // SAFETY: inverse of the row-major head reshaping above.
        unsafe { out.reshape() }
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    D: super::shard::KvScalar,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const SCALE: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, D, Chips>,
            &Pages<Rows, Windows, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, D, Chips>,
            &Pages<Rows, Windows, Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Queries]> {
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
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    PageRows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
>
    Op<(
        &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Queries]>>,
        &Blocks<Heads, Head, bf16, Chips>,
        &Pages<PageRows, Windows, Chips>,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Queries]>>;

    fn forward(
        &self,
        device: &mut Device,
        (query, blocks, read): (
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Queries]>>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<PageRows, Windows, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(Queries::SIZE == Heads::SIZE * Groups::SIZE * Head::SIZE);
            assert!(Head::SIZE > 128);
            assert!(Rows::SIZE == 8 || PageRows::SIZE.is_multiple_of(Rows::SIZE));
        }
        let mut out: HbmTensor<bf16, Chips, m![Rows, Heads, Groups, Head]> = HbmTensor::new();
        // SAFETY: `Queries == Heads * Groups * Head`, so reshaping preserves row-major cell order.
        let q_heads = unsafe {
            query
                .0
                .view()
                .reshape::<Chips, m![Rows, Heads, Groups, Head]>()
        };
        let rest = read.rest.extent::<m![{ Symbol<super::Rest<Windows>> }]>();
        if const { Rows::SIZE == 8 } {
            let history = Paged {
                blocks,
                table: &read.table,
                lengths: &read.lengths,
            };
            self.narrow_splitk_tile0_hbm::<Rows, PageRows, Windows, Chips>(
                device,
                (q_heads, &history, &read.bias, rest),
                &mut out,
            );
        } else {
            let history = super::PagedPrefix {
                blocks,
                table: &read.table,
                lengths: &read.lengths,
                small: core::marker::PhantomData::<Rows>,
            };
            self.packed_small_hbm::<Rows, PageRows, Windows, _, Chips, 8>(
                device,
                (q_heads, &history, &read.bias, rest),
                &mut out,
            );
        }
        // SAFETY: inverse of the row-major head reshaping above.
        crate::tensor::live::Small(unsafe { out.reshape() })
    }
}

/// Bucket-free runtime-`live` HBM row-major queries attended over paged KV blocks (`Head <= 128`).
impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
>
    Op<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<Heads, Head, bf16, Chips>,
        &Pages<Rows, Windows, Chips>,
        &Value<Chips>,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    fn forward(
        &self,
        device: &mut Device,
        (query, blocks, read, count): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let raw_live = count.extent::<m![Rows]>();
        Op::forward(self, device, (query, blocks, read, raw_live))
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
>
    Op<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<Heads, Head, bf16, Chips>,
        &Pages<Rows, Windows, Chips>,
        usize,
    )> for Windowed<Heads, Groups, Head, SCALE>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Queries]>;

    fn forward(
        &self,
        device: &mut Device,
        (query, blocks, read, raw_live): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(Queries::SIZE == Heads::SIZE * Groups::SIZE * Head::SIZE);
            assert!(Head::SIZE <= 128);
            assert!(Heads::SIZE > 0 && 16 % Heads::SIZE == 0 && Heads::SIZE <= 8);
            assert!(Rows::SIZE.is_multiple_of(32));
        }
        let live = if raw_live > 0 { raw_live } else { 1 };
        let rest = read.rest.extent::<m![{ Symbol<super::Rest<Windows>> }]>();
        let mut out: HbmTensor<bf16, Chips, m![Rows, Heads, Groups, Head]> = HbmTensor::new();
        // SAFETY: `Queries == Heads * Groups * Head`, preserving row-major cell order.
        let q_heads = unsafe {
            query
                .view()
                .reshape::<Chips, m![Rows, Heads, Groups, Head]>()
        };

        if live == 1 {
            if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(16) } && rest >= 15 {
                axes![WideCl2 = 2, WideCache4k = 4096, WideBlocks4k = 256];
                type WideSlices4k<H> = m![H, WideCache4k / 128];
                type WideMerged4k<H> = m![H, 1 # 32];
                type SingleCl = m![1 # 2];
                type DualPart8k<H, G, D, const S: usize, C> = Geometry<
                    C,
                    m![WideCl2],
                    WideSlices4k<H>,
                    m![H, 32],
                    WideMerged4k<H>,
                    m![1],
                    m![G],
                    m![D],
                    m![WideCache4k % 128],
                    WideCache4k,
                    32,
                    S,
                >;
                type SinglePart4k<H, G, D, const S: usize, C> = Geometry<
                    C,
                    SingleCl,
                    WideSlices4k<H>,
                    m![H, 32],
                    WideMerged4k<H>,
                    m![1],
                    m![G],
                    m![D],
                    m![WideCache4k % 128],
                    WideCache4k,
                    32,
                    S,
                >;
                let q0: DmTensor<bf16, Chips, m![2], m![Heads, 32], m![1, Groups, Head]> = q_heads
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
                    .to_dm(&mut device.tdma);
                // SAFETY: broadcast clusters `2` and slices `32` match `WideCl2` and `WideSlices4k`.
                let q_dm: DmTensor<
                    bf16,
                    Chips,
                    m![WideCl2],
                    WideSlices4k<Heads>,
                    m![1, Groups, Head],
                > = unsafe { q0.reshape() };

                let load_8k = |device: &mut Device, at: usize| {
                    // SAFETY: row 0 groups 16 consecutive 32-block windows contiguously into 2 clusters x 256 blocks.
                    let entries: HbmTensor<i32, Chips, m![WideCl2, WideBlocks4k]> = unsafe {
                        read.table
                            .view()
                            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                            .reshape::<Chips, m![
                                Rows = 1 # Rows,
                                Windows / 16,
                                WideCl2,
                                WideBlocks4k
                            ]>()
                            .tile::<m![Windows / 16], 1, m![
                                Rows = 1 # Rows,
                                Windows / 16 = 1 # (Windows / 16),
                                WideCl2,
                                WideBlocks4k
                            ]>(at)
                            .alias()
                    };
                    let raw: DmTensor<
                        bf16,
                        Chips,
                        m![WideCl2],
                        m![Heads, WideBlocks4k / 8],
                        m![1, KeyValue, WideBlocks4k % 8, Block, Head],
                    > = blocks
                        .tokens
                        .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                        .by_byte_offsets(&entries)
                        .to_dm(&mut device.tdma);
                    // SAFETY: eight 16-token blocks fill each shard's 128 token slots.
                    let kv: DmTensor<
                        bf16,
                        Chips,
                        m![WideCl2],
                        WideSlices4k<Heads>,
                        m![1, KeyValue, WideCache4k % 128, Head],
                    > = unsafe { raw.reshape() };
                    let mut bias: DmTensor<
                        f32,
                        Chips,
                        m![WideCl2],
                        WideSlices4k<Heads>,
                        m![1, Groups, WideCache4k % 128],
                    > = DmTensor::new();
                    // SAFETY: row 0 groups 16 consecutive 512-token windows into 2 clusters x 4096 slots.
                    unsafe {
                        read.bias
                            .view()
                            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                            .reshape::<Chips, m![
                                Rows = 1 # Rows,
                                Windows / 16,
                                WideCl2,
                                WideCache4k
                            ]>()
                    }
                    .tile::<m![Windows / 16], 1, m![
                        Rows = 1 # Rows,
                        Windows / 16 = 1 # (Windows / 16),
                        WideCl2,
                        WideCache4k
                    ]>(at)
                    .to_dm_view(&mut device.tdma, bias.view_mut());
                    (kv, bias)
                };

                let attend_8k_first = |device: &mut Device,
                                       kv: DmTensor<
                    bf16,
                    Chips,
                    m![WideCl2],
                    WideSlices4k<Heads>,
                    m![1, KeyValue, WideCache4k % 128, Head],
                >,
                                       bias: DmTensor<
                    f32,
                    Chips,
                    m![WideCl2],
                    WideSlices4k<Heads>,
                    m![1, Groups, WideCache4k % 128],
                >| {
                    <DualPart8k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                        m![1],
                        _,
                        _,
                        _,
                    >(
                        device,
                        q_dm.view(),
                        kv.view().tile::<m![KeyValue], 1, m![
                            1,
                            KeyValue = 1 # 2,
                            WideCache4k % 128,
                            Head
                        ]>(0),
                        kv.view().tile::<m![KeyValue], 1, m![
                            1,
                            KeyValue = 1 # 2,
                            WideCache4k % 128,
                            Head
                        ]>(1),
                        bias.view(),
                    )
                };

                let attend_8k_next = |device: &mut Device,
                                      kv: DmTensor<
                    bf16,
                    Chips,
                    m![WideCl2],
                    WideSlices4k<Heads>,
                    m![1, KeyValue, WideCache4k % 128, Head],
                >,
                                      bias: DmTensor<
                    f32,
                    Chips,
                    m![WideCl2],
                    WideSlices4k<Heads>,
                    m![1, Groups, WideCache4k % 128],
                >,
                                      o: shard::Partial<
                    DualPart8k<Heads, Groups, Head, SCALE, Chips>,
                >,
                                      m: shard::Local<
                    DualPart8k<Heads, Groups, Head, SCALE, Chips>,
                >,
                                      l: shard::Local<
                    DualPart8k<Heads, Groups, Head, SCALE, Chips>,
                >| {
                    <DualPart8k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_next::<
                        m![1],
                        _,
                        _,
                        _,
                    >(
                        device,
                        q_dm.view(),
                        kv.view().tile::<m![KeyValue], 1, m![
                            1,
                            KeyValue = 1 # 2,
                            WideCache4k % 128,
                            Head
                        ]>(0),
                        kv.view().tile::<m![KeyValue], 1, m![
                            1,
                            KeyValue = 1 # 2,
                            WideCache4k % 128,
                            Head
                        ]>(1),
                        bias.view(),
                        o,
                        m,
                        l,
                    )
                };

                let mut finish_8k = |device: &mut Device,
                                     o: shard::Partial<
                    DualPart8k<Heads, Groups, Head, SCALE, Chips>,
                >,
                                     m: shard::Local<
                    DualPart8k<Heads, Groups, Head, SCALE, Chips>,
                >,
                                     l: shard::Local<
                    DualPart8k<Heads, Groups, Head, SCALE, Chips>,
                >| {
                    let mut c0_o =
                        shard::Partial::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                    let mut c0_m =
                        shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                    let mut c0_l =
                        shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                    let mut c1_o =
                        shard::Partial::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                    let mut c1_m =
                        shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                    let mut c1_l =
                        shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                    o.view()
                        .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
                        .to_dm_view(&mut device.tdma, c0_o.view_mut());
                    m.view()
                        .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
                        .to_dm_view(&mut device.tdma, c0_m.view_mut());
                    l.view()
                        .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
                        .to_dm_view(&mut device.tdma, c0_l.view_mut());
                    o.view()
                        .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
                        .to_dm_view(&mut device.tdma, c1_o.view_mut());
                    m.view()
                        .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
                        .to_dm_view(&mut device.tdma, c1_m.view_mut());
                    l.view()
                        .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
                        .to_dm_view(&mut device.tdma, c1_l.view_mut());
                    let (fo, fm, fl) =
                            <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::fold_online(
                                device,
                                (c0_o, c0_m, c0_l),
                                (c1_o, c1_m, c1_l),
                            );
                    let merged =
                            <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                                device, fo, fm, fl,
                            );
                    merged.view().to_hbm_view(
                        &mut device.tdma,
                        out.view_mut().tile::<m![Rows], 1, m![
                            Rows = 1 #{!} Rows,
                            Heads,
                            Groups,
                            Head
                        ]>(0),
                    );
                };

                let wide_rest = rest / 16;
                if wide_rest == 1 {
                    let (kv0, bias0) = load_8k(device, 0);
                    let (kv1, bias1) = load_8k(device, 1);
                    let (o, m, l) = attend_8k_first(device, kv0, bias0);
                    let (o, m, l) = attend_8k_next(device, kv1, bias1, o, m, l);
                    finish_8k(device, o, m, l);
                } else {
                    let (kv0, bias0) = load_8k(device, 0);
                    let (mut o, mut m, mut l) = attend_8k_first(device, kv0, bias0);
                    for at in 0..wide_rest {
                        let (kv_w, bias_w) = load_8k(device, at + 1);
                        (o, m, l) = attend_8k_next(device, kv_w, bias_w, o, m, l);
                    }
                    finish_8k(device, o, m, l);
                }
            } else if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(8) } && rest >= 4 {
                axes![WideCache4k = 4096, WideBlocks4k = 256];
                type WideSlices4k<H> = m![H, WideCache4k / 128];
                type WideMerged4k<H> = m![H, 1 # 32];
                type SingleCl = m![1 # 2];
                type WidePart4k<H, G, D, const S: usize, C> = Geometry<
                    C,
                    SingleCl,
                    WideSlices4k<H>,
                    m![H, 32],
                    WideMerged4k<H>,
                    m![1],
                    m![G],
                    m![D],
                    m![WideCache4k % 128],
                    WideCache4k,
                    32,
                    S,
                >;
                let q0: DmTensor<bf16, Chips, SingleCl, m![Heads, 32], m![1, Groups, Head]> =
                    q_heads
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
                        .to_dm(&mut device.tdma);
                // SAFETY: broadcast slices match the 32 shards per KV head across Cluster 0's 256 slices.
                let q_dm: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    WideSlices4k<Heads>,
                    m![1, Groups, Head],
                > = unsafe { q0.reshape() };
                let wide_rest = rest / 8;
                let load_4k = |device: &mut Device, at: usize| {
                    // SAFETY: row 0 groups 8 consecutive 32-block windows contiguously into 256 blocks.
                    let entries: HbmTensor<i32, Chips, m![WideBlocks4k]> = unsafe {
                        read.table
                            .view()
                            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                            .reshape::<Chips, m![Rows = 1 # Rows, Windows / 8, WideBlocks4k]>()
                            .tile::<m![Windows / 8], 1, m![
                                Rows = 1 # Rows,
                                Windows / 8 = 1 # (Windows / 8),
                                WideBlocks4k
                            ]>(at)
                            .alias()
                    };
                    let raw: DmTensor<
                        bf16,
                        Chips,
                        SingleCl,
                        m![Heads, WideBlocks4k / 8],
                        m![1, KeyValue, WideBlocks4k % 8, Block, Head],
                    > = blocks
                        .tokens
                        .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                        .by_byte_offsets(&entries)
                        .to_dm(&mut device.tdma);
                    // SAFETY: eight 16-token blocks fill each shard's 128 token slots.
                    let kv: DmTensor<
                        bf16,
                        Chips,
                        SingleCl,
                        WideSlices4k<Heads>,
                        m![1, KeyValue, WideCache4k % 128, Head],
                    > = unsafe { raw.reshape() };
                    let mut bias: DmTensor<
                        f32,
                        Chips,
                        SingleCl,
                        WideSlices4k<Heads>,
                        m![1, Groups, WideCache4k % 128],
                    > = DmTensor::new();
                    // SAFETY: row 0 groups 8 consecutive 512-token windows into 4096 slots.
                    unsafe {
                        read.bias
                            .view()
                            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                            .reshape::<Chips, m![Rows = 1 # Rows, Windows / 8, WideCache4k]>()
                    }
                    .tile::<m![Windows / 8], 1, m![
                        Rows = 1 # Rows,
                        Windows / 8 = 1 # (Windows / 8),
                        WideCache4k
                    ]>(at)
                    .to_dm_view(&mut device.tdma, bias.view_mut());
                    (kv, bias)
                };
                let (kv0, bias0) = load_4k(device, 0);
                let (mut o, mut m, mut l) =
                    <WidePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                        m![1],
                        _,
                        _,
                        _,
                    >(
                        device,
                        q_dm.view(),
                        kv0.view().tile::<m![KeyValue], 1, m![
                            1,
                            KeyValue = 1 # 2,
                            WideCache4k % 128,
                            Head
                        ]>(0),
                        kv0.view().tile::<m![KeyValue], 1, m![
                            1,
                            KeyValue = 1 # 2,
                            WideCache4k % 128,
                            Head
                        ]>(1),
                        bias0.view(),
                    );
                drop(kv0);
                drop(bias0);
                for at in 0..wide_rest {
                    let (kv_w, bias_w) = load_4k(device, at + 1);
                    (o, m, l) =
                        <WidePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_next::<
                            m![1],
                            _,
                            _,
                            _,
                        >(
                            device,
                            q_dm.view(),
                            kv_w.view().tile::<m![KeyValue], 1, m![
                                1,
                                KeyValue = 1 # 2,
                                WideCache4k % 128,
                                Head
                            ]>(0),
                            kv_w.view().tile::<m![KeyValue], 1, m![
                                1,
                                KeyValue = 1 # 2,
                                WideCache4k % 128,
                                Head
                            ]>(1),
                            bias_w.view(),
                            o,
                            m,
                            l,
                        );
                    drop(kv_w);
                    drop(bias_w);
                }
                let merged =
                    <WidePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                        device, o, m, l,
                    );
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Heads, Groups, Head]>(0),
                );
            } else if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(2) } && rest == 1 {
                axes![WideCache1k = 1024, WideBlocks1k = 64];
                type WideSlices1k<H> = m![H, WideCache1k / 32];
                type WideMerged1k<H> = m![H, 1 # 32];
                type SingleCl = m![1 # 2];
                type WidePart1k<H, G, D, const S: usize, C> = Geometry<
                    C,
                    SingleCl,
                    WideSlices1k<H>,
                    m![H, 32],
                    WideMerged1k<H>,
                    m![1],
                    m![G],
                    m![D],
                    m![WideCache1k % 32],
                    WideCache1k,
                    32,
                    S,
                >;
                let q0: DmTensor<bf16, Chips, SingleCl, m![Heads, 32], m![1, Groups, Head]> =
                    q_heads
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
                        .to_dm(&mut device.tdma);
                // SAFETY: broadcast slices match the 32 shards per KV head across Cluster 0's 256 slices.
                let q_dm: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    WideSlices1k<Heads>,
                    m![1, Groups, Head],
                > = unsafe { q0.reshape() };
                // SAFETY: row 0 groups 2 consecutive 32-block windows contiguously into 64 blocks.
                let entries: HbmTensor<i32, Chips, m![WideBlocks1k]> = unsafe {
                    read.table
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                        .reshape::<Chips, m![Rows = 1 # Rows, Windows / 2, WideBlocks1k]>()
                        .tile::<m![Windows / 2], 1, m![
                            Rows = 1 # Rows,
                            Windows / 2 = 1 # (Windows / 2),
                            WideBlocks1k
                        ]>(0)
                        .alias()
                };
                let raw: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    m![Heads, WideBlocks1k / 2],
                    m![1, KeyValue, WideBlocks1k % 2, Block, Head],
                > = blocks
                    .tokens
                    .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                    .by_byte_offsets(&entries)
                    .to_dm(&mut device.tdma);
                // SAFETY: two 16-token blocks fill each shard's 32 token slots.
                let kv: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    WideSlices1k<Heads>,
                    m![1, KeyValue, WideCache1k % 32, Head],
                > = unsafe { raw.reshape() };
                let mut bias: DmTensor<
                    f32,
                    Chips,
                    SingleCl,
                    WideSlices1k<Heads>,
                    m![1, Groups, WideCache1k % 32],
                > = DmTensor::new();
                // SAFETY: row 0 groups 2 consecutive 512-token windows into 1024 slots.
                unsafe {
                    read.bias
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                        .reshape::<Chips, m![Rows = 1 # Rows, Windows / 2, WideCache1k]>()
                }
                .tile::<m![Windows / 2], 1, m![
                    Rows = 1 # Rows,
                    Windows / 2 = 1 # (Windows / 2),
                    WideCache1k
                ]>(0)
                .to_dm_view(&mut device.tdma, bias.view_mut());
                let (o, m, l) =
                    <WidePart1k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                        m![1],
                        _,
                        _,
                        _,
                    >(
                        device,
                        q_dm.view(),
                        kv.view()
                            .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, WideCache1k % 32, Head]>(
                                0,
                            ),
                        kv.view()
                            .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, WideCache1k % 32, Head]>(
                                1,
                            ),
                        bias.view(),
                    );
                let merged =
                    <WidePart1k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                        device, o, m, l,
                    );
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Heads, Groups, Head]>(0),
                );
            } else if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(4) } && rest >= 1 {
                axes![WideCache = 2048, WideBlocks = 128];
                type WideSlices<H> = m![H, WideCache / 64];
                type WideMerged<H> = m![H, 1 # 32];
                type SingleCl = m![1 # 2];
                type WidePart<H, G, D, const S: usize, C> = Geometry<
                    C,
                    SingleCl,
                    WideSlices<H>,
                    m![H, 32],
                    WideMerged<H>,
                    m![1],
                    m![G],
                    m![D],
                    m![WideCache % 64],
                    WideCache,
                    32,
                    S,
                >;
                let q0: DmTensor<bf16, Chips, SingleCl, m![Heads, 32], m![1, Groups, Head]> =
                    q_heads
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
                        .to_dm(&mut device.tdma);
                // SAFETY: broadcast slices match the 32 shards per KV head across Cluster 0's 256 slices.
                let q_dm: DmTensor<bf16, Chips, SingleCl, WideSlices<Heads>, m![1, Groups, Head]> =
                    unsafe { q0.reshape() };
                let mut entries: HbmTensor<i32, Chips, m![WideBlocks]> = HbmTensor::new();
                // SAFETY: row 0 groups 4 consecutive 32-block windows into 128 blocks.
                unsafe {
                    read.table
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                        .reshape::<Chips, m![Rows = 1 # Rows, Windows / 4, WideBlocks]>()
                }
                .tile::<m![Windows / 4], 1, m![
                    Rows = 1 # Rows,
                    Windows / 4 = 1 # (Windows / 4),
                    WideBlocks
                ]>(0)
                .to_hbm_view(&mut device.tdma, entries.view_mut());
                let raw: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    m![Heads, WideBlocks / 4],
                    m![1, KeyValue, WideBlocks % 4, Block, Head],
                > = blocks
                    .tokens
                    .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                    .by_byte_offsets(&entries)
                    .to_dm(&mut device.tdma);
                // SAFETY: four 16-token blocks fill each shard's 64 token slots.
                let kv: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    WideSlices<Heads>,
                    m![1, KeyValue, WideCache % 64, Head],
                > = unsafe { raw.reshape() };
                let mut bias: DmTensor<
                    f32,
                    Chips,
                    SingleCl,
                    WideSlices<Heads>,
                    m![1, Groups, WideCache % 64],
                > = DmTensor::new();
                // SAFETY: row 0 groups 4 consecutive 512-token windows into 2048 slots.
                unsafe {
                    read.bias
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                        .reshape::<Chips, m![Rows = 1 # Rows, Windows / 4, WideCache]>()
                }
                .tile::<m![Windows / 4], 1, m![
                    Rows = 1 # Rows,
                    Windows / 4 = 1 # (Windows / 4),
                    WideCache
                ]>(0)
                .to_dm_view(&mut device.tdma, bias.view_mut());
                let mut partial =
                    shard::Partial::<WidePart<Heads, Groups, Head, SCALE, Chips>>::new();
                let mut lse = shard::Local::<WidePart<Heads, Groups, Head, SCALE, Chips>>::new();
                <WidePart<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend::<
                    m![1],
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    q_dm.view(),
                    kv.view()
                        .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, WideCache % 64, Head]>(0),
                    kv.view()
                        .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, WideCache % 64, Head]>(1),
                    bias.view(),
                    partial.view_mut(),
                    lse.view_mut(),
                );
                let merged =
                    <WidePart<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_window(
                        device,
                        partial.view(),
                        lse.view(),
                    );
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Heads, Groups, Head]>(0),
                );
            } else {
                let q0: DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    m![Heads, 1 # (16 / Heads), 16],
                    m![1, Groups, Head],
                > = q_heads
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
                    .to_dm(&mut device.tdma);
                // SAFETY: broadcast slices match the 16 shards per KV head.
                let q_dm: DmTensor<bf16, Chips, Cluster, Slices<Heads>, m![1, Groups, Head]> =
                    unsafe { q0.reshape() };
                let load_win = |device: &mut Device, at: usize| {
                    let mut entries: HbmTensor<i32, Chips, m![BlockIndex]> = HbmTensor::new();
                    read.table
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                        .tile::<m![Windows], 1, m![
                            Rows = 1 # Rows,
                            Windows = 1 # Windows,
                            BlockIndex
                        ]>(at)
                        .to_hbm_view(&mut device.tdma, entries.view_mut());
                    let mut length: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
                    read.lengths
                        .view()
                        .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
                        .tile::<m![Rows], 1, m![Windows = 1 # Windows, Rows = 1 # Rows]>(0)
                        .to_hbm_view(&mut device.tdma, length.view_mut());
                    let raw: CacheTile<Heads, Head, bf16, Chips> = blocks
                        .tokens
                        .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                        .by_byte_offsets(&entries)
                        .prefix::<m![BlockIndex], _>(&length, 0)
                        .to_dm(&mut device.tdma);
                    // SAFETY: two 16-token blocks fill each shard's 32 token slots.
                    let kv: DmTensor<
                        bf16,
                        Chips,
                        Cluster,
                        Slices<Heads>,
                        m![1, KeyValue, Cache % 32, Head],
                    > = unsafe { raw.reshape() };
                    let mut bias: DmTensor<
                        f32,
                        Chips,
                        Cluster,
                        Slices<Heads>,
                        m![1, Groups, Cache % 32],
                    > = DmTensor::new();
                    read.bias
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                        .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, Cache]>(
                            at,
                        )
                        .to_dm_view(&mut device.tdma, bias.view_mut());
                    (kv, bias)
                };
                let merged =
                    <Partition<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::windows(
                        device,
                        rest,
                        |device, at| {
                            let (kv, bias) = load_win(device, at);
                            let mut partial = shard::Partial::<
                                Partition<Heads, Groups, Head, SCALE, Chips>,
                            >::new();
                            let mut lse =
                                shard::Local::<Partition<Heads, Groups, Head, SCALE, Chips>>::new();
                            <Partition<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend::<
                                m![1],
                                _,
                                _,
                                _,
                                _,
                                _,
                            >(
                                device,
                                q_dm.view(),
                                kv.view().tile::<m![KeyValue], 1, m![
                                    1,
                                    KeyValue = 1 # 2,
                                    Cache % 32,
                                    Head
                                ]>(0),
                                kv.view().tile::<m![KeyValue], 1, m![
                                    1,
                                    KeyValue = 1 # 2,
                                    Cache % 32,
                                    Head
                                ]>(1),
                                bias.view(),
                                partial.view_mut(),
                                lse.view_mut(),
                            );
                            (partial, lse)
                        },
                    );
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Heads, Groups, Head]>(0),
                );
            }
        } else {
            let history = Paged {
                blocks,
                table: &read.table,
                lengths: &read.lengths,
            };
            let shared_hit = if live > 32 && live % 32 == 0 {
                let live_tiles = live / 32;
                if let Some(diff) =
                    <Paged<'_, Rows, Heads, Head, Windows, Chips> as super::PackedSource<
                        Rows,
                        Heads,
                        Head,
                        Chips,
                        32,
                    >>::shared_live_window_diff(
                        &history, device, rest, live_tiles
                    )
                {
                    diff.extent::<m![2]>() == 0
                } else {
                    false
                }
            } else {
                false
            };
            if shared_hit {
                if const {
                    Rows::SIZE == 1024 && Heads::SIZE == 8 && Groups::SIZE == 4 && Head::SIZE == 128
                } && live == Rows::SIZE
                    && (rest == 1 || rest == 3)
                {
                    super::flash_pe_wide::attend_flash_pe_1024::<
                        Rows,
                        Heads,
                        Groups,
                        Head,
                        Windows,
                        Chips,
                        SCALE,
                    >(device, q_heads, &history, &read.bias, rest, &mut out);
                } else if const {
                    Rows::SIZE == 1024 && Heads::SIZE == 8 && Groups::SIZE == 4 && Head::SIZE == 128
                } && live == Rows::SIZE
                {
                    super::flash_pe::attend_flash_pe::<
                        Rows,
                        PeChunks2,
                        PeTiles4,
                        Heads,
                        Groups,
                        Head,
                        Windows,
                        Chips,
                        2,
                        64,
                        64,
                        SCALE,
                    >(device, q_heads, &history, &read.bias, rest, &mut out);
                } else if const {
                    Rows::SIZE == 1024 && Heads::SIZE == 8 && Groups::SIZE == 4 && Head::SIZE == 128
                } && live == 128
                {
                    super::flash_pe::attend_flash_pe::<
                        Rows,
                        PeChunks8,
                        PeTiles1,
                        Heads,
                        Groups,
                        Head,
                        Windows,
                        Chips,
                        1,
                        16,
                        16,
                        SCALE,
                    >(device, q_heads, &history, &read.bias, rest, &mut out);
                } else if const { Rows::SIZE == 1024 && Heads::SIZE == 8 && Head::SIZE == 128 }
                    && live == Rows::SIZE
                {
                    axes![Chunks4 = 4, Strips4 = 4, SubRow8 = 8];
                    super::flash_shared::attend_flash_shared::<
                        Rows,
                        Chunks4,
                        Strips4,
                        SubRow8,
                        Heads,
                        Groups,
                        Head,
                        Windows,
                        Chips,
                        4,
                        32,
                        SCALE,
                    >(device, q_heads, &history, &read.bias, rest, &mut out);
                } else if const { Rows::SIZE == 1024 && Heads::SIZE == 8 && Head::SIZE == 128 }
                    && live == 128
                {
                    axes![Chunks8 = 8, Strips2 = 2, SubRow8 = 8];
                    super::flash_shared::attend_flash_shared::<
                        Rows,
                        Chunks8,
                        Strips2,
                        SubRow8,
                        Heads,
                        Groups,
                        Head,
                        Windows,
                        Chips,
                        1,
                        16,
                        SCALE,
                    >(device, q_heads, &history, &read.bias, rest, &mut out);
                } else {
                    self.shared_kv_hbm::<Rows, Windows, _, Chips, 32>(
                        device,
                        (q_heads, &history, &read.bias, rest, live / 32),
                        &mut out,
                    );
                }
            } else {
                let wide = live / 32;
                let mut handled_short = false;
                if const { Rows::SIZE == 1024 && Heads::SIZE == 8 && Head::SIZE == 128 }
                    && rest == 0
                    && (live == 64 || live == 128)
                {
                    if live == 64 {
                        axes![
                            Active64 = 64,
                            Groups16 = 16,
                            Seqs1 = 1,
                            Blks2 = 2,
                            Keys32 = 32,
                            Blks4 = 4,
                            Keys64 = 64
                        ];
                        let max_b =
                            super::flash_shared::max_win0_blocks::<Rows, Windows, Active64, Chips>(
                                device,
                                &read.lengths,
                            );
                        if max_b <= 2 {
                            super::flash_shared::attend_short_decode::<
                                Rows,
                                Groups16,
                                Seqs1,
                                Blks2,
                                Keys32,
                                Heads,
                                Groups,
                                Head,
                                Windows,
                                Chips,
                                SCALE,
                            >(
                                device, q_heads.clone(), &history, &read.bias, &mut out
                            );
                            handled_short = true;
                        } else if max_b <= 4 {
                            super::flash_shared::attend_short_decode::<
                                Rows,
                                Groups16,
                                Seqs1,
                                Blks4,
                                Keys64,
                                Heads,
                                Groups,
                                Head,
                                Windows,
                                Chips,
                                SCALE,
                            >(
                                device, q_heads.clone(), &history, &read.bias, &mut out
                            );
                            handled_short = true;
                        }
                    } else {
                        axes![
                            Active128 = 128,
                            Groups8 = 8,
                            Seqs2 = 2,
                            Blks2 = 2,
                            Keys32 = 32,
                            Blks4 = 4,
                            Keys64 = 64
                        ];
                        let max_b = super::flash_shared::max_win0_blocks::<
                            Rows,
                            Windows,
                            Active128,
                            Chips,
                        >(device, &read.lengths);
                        if max_b <= 2 {
                            super::flash_shared::attend_short_decode::<
                                Rows,
                                Groups8,
                                Seqs2,
                                Blks2,
                                Keys32,
                                Heads,
                                Groups,
                                Head,
                                Windows,
                                Chips,
                                SCALE,
                            >(
                                device, q_heads.clone(), &history, &read.bias, &mut out
                            );
                            handled_short = true;
                        } else if max_b <= 4 {
                            super::flash_shared::attend_short_decode::<
                                Rows,
                                Groups8,
                                Seqs2,
                                Blks4,
                                Keys64,
                                Heads,
                                Groups,
                                Head,
                                Windows,
                                Chips,
                                SCALE,
                            >(
                                device, q_heads.clone(), &history, &read.bias, &mut out
                            );
                            handled_short = true;
                        }
                    }
                }
                if !handled_short {
                    if rest == 0 {
                        for tile in 0..wide {
                            self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 0>(
                                device,
                                (q_heads.clone(), &history, &read.bias, 0),
                                tile,
                                &mut out,
                            );
                        }
                    } else if wide == 1 && rest == 7 {
                        self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 3>(
                            device,
                            (q_heads.clone(), &history, &read.bias, 7),
                            0,
                            &mut out,
                        );
                    } else if wide == 1 && rest == 1 {
                        self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 1>(
                            device,
                            (q_heads.clone(), &history, &read.bias, 1),
                            0,
                            &mut out,
                        );
                    } else if wide == 1 {
                        self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 2>(
                            device,
                            (q_heads.clone(), &history, &read.bias, rest),
                            0,
                            &mut out,
                        );
                    } else if rest == 1 && wide == 4 {
                        self.pass_hbm_4tiles_2win::<Rows, Windows, _, Chips, 32>(
                            device,
                            (q_heads.clone(), &history, &read.bias),
                            &mut out,
                        );
                    } else if rest == 1 {
                        for tile in 0..wide {
                            self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 1>(
                                device,
                                (q_heads.clone(), &history, &read.bias, 1),
                                tile,
                                &mut out,
                            );
                        }
                    } else {
                        for tile in 0..wide {
                            self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 2>(
                                device,
                                (q_heads.clone(), &history, &read.bias, rest),
                                tile,
                                &mut out,
                            );
                        }
                    }
                    let rem = live % 32;
                    if rem >= 16 {
                        self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 16, 2>(
                            device,
                            (q_heads.clone(), &history, &read.bias, rest),
                            wide * 2,
                            &mut out,
                        );
                    }
                    let tail = rem % 16;
                    if tail > 0 {
                        let start = wide * 4 + (rem / 16) * 2;
                        if rest == 1 {
                            self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 8, 1>(
                                device,
                                (q_heads.clone(), &history, &read.bias, 1),
                                start,
                                &mut out,
                            );
                        } else {
                            self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 8, 2>(
                                device,
                                (q_heads.clone(), &history, &read.bias, rest),
                                start,
                                &mut out,
                            );
                        }
                        if tail > 8 {
                            self.pass_hbm_pipelined::<Rows, Windows, _, Chips, 8, 2>(
                                device,
                                (q_heads.clone(), &history, &read.bias, rest),
                                start + 1,
                                &mut out,
                            );
                        }
                    }
                }
            }
        }
        // SAFETY: inverse of the row-major head reshaping above.
        unsafe { out.reshape() }
    }
}
