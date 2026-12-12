//! Unified online-softmax scaled dot-product latent attention over a sliding local window plus
//! window-only, dense compressed, or sparse Top-K gathered history entries.

use super::index::{BlockSelection, Selection, TopK, TopKBlocks};
use crate::Op;
use crate::load::Load;
use crate::ops::index::gather::Gather;
use crate::schedule::algebra::{Method, Quant, Transfer};
use crate::tensor::mapping::{BroadcastClusters as Cluster, BroadcastSlices as Slices};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{F32, Value};
use furiosa_opt_core::{Context, Mapping};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![Summand = 2];

const ABSENT_GUARD: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Five-level DM hardware placement for sparse latent attention across `Chips`.
pub struct SparseAttendMap<Rows, Heads, Latent, Chips = Chip>(
    PhantomData<(Rows, Heads, Latent, Chips)>,
);

impl<Rows: AxisName, Heads: AxisName, Latent: AxisName, Chips: M> Mapping
    for SparseAttendMap<Rows, Heads, Latent, Chips>
{
    type Sequence = m![Rows];
    type Chip = Chips;
    type Cluster = Cluster;
    type Slice = Slices;
    type InSlice = m![Heads, Latent];
}

type Dm<D, Chips, E> = DmTensor<D, Chips, Cluster, Slices, E>;
type Vrf<D, Chips, E> = VrfTensor<D, Chips, Cluster, Slices, E>;
type TrfTile<Chips, Outer, Inner> =
    TrfTensor<bf16, Chips, Cluster, Slices, m![Outer % 8], m![Outer / 8, Inner]>;
type Stat<Heads, Chips> = Dm<f32, Chips, m![Heads, 1 # 8]>;
type StatV<Heads, Chips> = Vrf<f32, Chips, m![Heads, 1 # 8]>;
type HeadRows<D, Rows, Heads, Width, Chips> = HbmTensor<D, Chips, m![Rows, Heads, Width]>;
type ChunkTable<D, Rows, Chunks, Entries, Chips> = HbmTensor<D, Chips, m![Rows, Chunks, Entries]>;

/// Per-row latent and rotary query tensors for multi-head latent attention.
#[derive(DeviceSend)]
pub struct LatentQuery<
    Rows: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Chips: M = Chip,
> {
    pub latent: HeadRows<bf16, Rows, Heads, Latent, Chips>,
    pub rotary: HeadRows<bf16, Rows, Heads, Rotary, Chips>,
}

/// Paged multi-head latent cache storing shared latent key/value rows and decoupled rotary keys.
#[derive(DeviceSend)]
pub struct PagedLatent<Latent: AxisName, Rotary: AxisName, Chips: M = Chip> {
    pub latent: Slice<HbmTensor<bf16, Chips, m![Latent]>>,
    pub rotary: Slice<HbmTensor<bf16, Chips, m![Rotary]>>,
}

/// Paged grouped-query attention cache storing separate key and value rows per physical slot.
#[derive(DeviceSend)]
pub struct PagedGqa<KvHeads: AxisName, Head: AxisName, Chips: M = Chip> {
    pub k: Slice<HbmTensor<bf16, Chips, m![KvHeads, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chips, m![KvHeads, Head]>>,
}

/// Contiguous block-paged GQA cache storing `Block` consecutive tokens per physical K/V page.
#[derive(DeviceSend)]
pub struct PagedGqaBlocks<
    Pages: AxisName,
    Block: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Chips: M = Chip,
> {
    pub k: HbmTensor<bf16, Chips, m![Pages, Block, KvHeads, Head]>,
    pub v: HbmTensor<bf16, Chips, m![Pages, Block, KvHeads, Head]>,
}

/// Sliding local window entry indices and additive visibility masks per query row.
#[derive(DeviceSend)]
pub struct LocalWindow<Rows: AxisName, Window: AxisName, Chips: M = Chip> {
    pub indices: HbmTensor<i32, Chips, m![Rows, Window]>,
    pub mask: HbmTensor<f32, Chips, m![Rows, Window]>,
}

/// History mode with no distant entries beyond the local sliding window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct WindowOnly;

/// Dense paged compressed history split into `Chunks` chunks of `Entries` entries per row.
#[derive(DeviceSend)]
pub struct DenseHistory<'a, Rows: AxisName, Chunks: AxisName, Entries: AxisName, Chips: M = Chip> {
    pub indices: &'a ChunkTable<i32, Rows, Chunks, Entries, Chips>,
    pub mask: &'a ChunkTable<f32, Rows, Chunks, Entries, Chips>,
    /// Runtime count of active compressed chunks (`0..=Chunks::SIZE`).
    pub active: &'a Value<Chips>,
}

/// Sparse Top-K compressed history selected by [`super::index::IndexSelect`].
#[derive(DeviceSend)]
pub struct SparseHistory<'a, Rows: AxisName, const TOP_K: usize, Chips: M = Chip> {
    pub selection: &'a Selection<Rows, TOP_K, Chips>,
}

/// Single-row latent and rotary queries staged in DM.
pub struct RowQuery<Heads: AxisName, Latent: AxisName, Rotary: AxisName, Chips: M> {
    latent: Dm<bf16, Chips, m![Heads, Latent]>,
    rotary: Dm<bf16, Chips, m![Heads, Rotary]>,
}

/// Online softmax running state: unnormalized numerator, denominator mass, and score maximum.
pub struct OnlineState<Heads: AxisName, Latent: AxisName, Chips: M> {
    num: Dm<f32, Chips, m![Heads, Latent]>,
    sum: Stat<Heads, Chips>,
    max: Stat<Heads, Chips>,
}

/// Distant history source merged with the local sliding window via online softmax.
pub trait HistorySource<
    Rows: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
>
{
    /// Attends this source's distant entries for `row` and merges them into `state`.
    fn merge_row(
        &self,
        device: &mut Device,
        row: usize,
        scale: f32,
        query: &RowQuery<Heads, Latent, Rotary, Chips>,
        cache: &PagedLatent<Latent, Rotary, Chips>,
        state: OnlineState<Heads, Latent, Chips>,
    ) -> OnlineState<Heads, Latent, Chips>;
}

/// Unified paged sparse/compressed multi-head latent attention leaf.
///
/// Attends over a sliding local window and merges any distant [`HistorySource`] (none, dense
/// compressed chunks, or Top-`TOP_K` sparse entries) using online softmax in FP32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Scale))]
pub struct SparseLatentAttend<Heads, Latent, Rotary, const TOP_K: usize, Scale> {
    pub scale: Scale,
    shape: PhantomData<(Heads, Latent, Rotary)>,
}

impl<Heads, Latent, Rotary, const TOP_K: usize, Scale>
    SparseLatentAttend<Heads, Latent, Rotary, TOP_K, Scale>
{
    /// Creates a latent attention leaf with score multiplier `scale`.
    pub const fn new(scale: Scale) -> Self {
        Self {
            scale,
            shape: PhantomData,
        }
    }
}

impl<Heads, Latent, Rotary, const TOP_K: usize, const BITS: usize> Default
    for SparseLatentAttend<Heads, Latent, Rotary, TOP_K, F32<BITS>>
{
    fn default() -> Self {
        Self::new(F32)
    }
}

impl<Rows: AxisName, Heads: AxisName, Latent: AxisName, Rotary: AxisName, Chips: M + 'static>
    HistorySource<Rows, Heads, Latent, Rotary, Chips> for WindowOnly
{
    fn merge_row(
        &self,
        _: &mut Device,
        _: usize,
        _: f32,
        _: &RowQuery<Heads, Latent, Rotary, Chips>,
        _: &PagedLatent<Latent, Rotary, Chips>,
        state: OnlineState<Heads, Latent, Chips>,
    ) -> OnlineState<Heads, Latent, Chips> {
        state
    }
}

impl<
    Rows: AxisName,
    Chunks: AxisName,
    Entries: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
> HistorySource<Rows, Heads, Latent, Rotary, Chips>
    for DenseHistory<'_, Rows, Chunks, Entries, Chips>
{
    fn merge_row(
        &self,
        device: &mut Device,
        row: usize,
        scale: f32,
        query: &RowQuery<Heads, Latent, Rotary, Chips>,
        cache: &PagedLatent<Latent, Rotary, Chips>,
        mut state: OnlineState<Heads, Latent, Chips>,
    ) -> OnlineState<Heads, Latent, Chips> {
        const {
            assert!(
                Entries::SIZE > 0 && Entries::SIZE.is_multiple_of(16),
                "compressed chunk Entries must be a positive multiple of 16"
            );
        }
        let active = self.active.extent::<m![Chunks]>();
        for chunk in 0..active {
            let mut idx: HbmTensor<i32, Chips, m![Entries]> = HbmTensor::new();
            self.indices
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Chunks, Entries]>(row)
                .tile::<m![Chunks], 1, m![Rows = 1 # Rows, Chunks = 1 # Chunks, Entries]>(chunk)
                .to_hbm_view(&mut device.tdma, idx.view_mut());
            let mut msk: Dm<f32, Chips, m![Entries]> = DmTensor::new();
            self.mask
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Chunks, Entries]>(row)
                .tile::<m![Chunks], 1, m![Rows = 1 # Rows, Chunks = 1 # Chunks, Entries]>(chunk)
                .to_dm_view(&mut device.tdma, msk.view_mut());
            let next = attend_chunk::<Entries, Heads, Latent, Rotary, Chips>(
                device, scale, query, cache, &idx, &msk,
            );
            state = merge_state(device, &state, &next);
        }
        state
    }
}

#[derive(Clone, Debug)]
struct SparseBlock<const TOP_K: usize>;

impl<const TOP_K: usize> AxisName for SparseBlock<TOP_K> {
    const NAME: Ident = Ident::new("SparseBlock");
    const SIZE: usize = if TOP_K > 256 && TOP_K.is_multiple_of(256) {
        256
    } else {
        TOP_K
    };
}

#[derive(Clone, Debug)]
struct SparseBlocks<const TOP_K: usize>;

impl<const TOP_K: usize> AxisName for SparseBlocks<TOP_K> {
    const NAME: Ident = Ident::new("SparseBlocks");
    const SIZE: usize = TOP_K / SparseBlock::<TOP_K>::SIZE;
}

impl<
    Rows: AxisName,
    const TOP_K: usize,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
> HistorySource<Rows, Heads, Latent, Rotary, Chips> for SparseHistory<'_, Rows, TOP_K, Chips>
{
    fn merge_row(
        &self,
        device: &mut Device,
        row: usize,
        scale: f32,
        query: &RowQuery<Heads, Latent, Rotary, Chips>,
        cache: &PagedLatent<Latent, Rotary, Chips>,
        mut state: OnlineState<Heads, Latent, Chips>,
    ) -> OnlineState<Heads, Latent, Chips> {
        type Sb<const K: usize> = Symbol<SparseBlock<K>>;
        type Sbs<const K: usize> = Symbol<SparseBlocks<K>>;
        const {
            assert!(
                TOP_K > 0 && TOP_K.is_multiple_of(16),
                "sparse TOP_K must be a positive multiple of 16"
            );
        }
        // SAFETY: `SparseBlocks * SparseBlock == TOP_K` in contiguous entry order.
        let idx_blocks = unsafe {
            self.selection
                .indices
                .view()
                .reshape::<Chips, m![Rows, { Sbs<TOP_K> }, { Sb<TOP_K> }]>()
        };
        let mask_blocks = unsafe {
            self.selection
                .mask
                .view()
                .reshape::<Chips, m![Rows, { Sbs<TOP_K> }, { Sb<TOP_K> }]>()
        };
        for block in 0..SparseBlocks::<TOP_K>::SIZE {
            let mut idx: HbmTensor<i32, Chips, m![{ Sb<TOP_K> }]> = HbmTensor::new();
            idx_blocks
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, { Sbs<TOP_K> }, { Sb<TOP_K> }]>(row)
                .tile::<
                    m![{ Sbs<TOP_K> }],
                    1,
                    m![Rows = 1 # Rows, { Sbs<TOP_K> } = 1 # ({ Sbs<TOP_K> }), { Sb<TOP_K> }],
                >(block)
                .to_hbm_view(&mut device.tdma, idx.view_mut());
            let mut msk: Dm<f32, Chips, m![{ Sb<TOP_K> }]> = DmTensor::new();
            mask_blocks
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, { Sbs<TOP_K> }, { Sb<TOP_K> }]>(row)
                .tile::<
                    m![{ Sbs<TOP_K> }],
                    1,
                    m![Rows = 1 # Rows, { Sbs<TOP_K> } = 1 # ({ Sbs<TOP_K> }), { Sb<TOP_K> }],
                >(block)
                .to_dm_view(&mut device.tdma, msk.view_mut());
            let next = attend_chunk::<SparseBlock<TOP_K>, Heads, Latent, Rotary, Chips>(
                device, scale, query, cache, &idx, &msk,
            );
            state = merge_state(device, &state, &next);
        }
        state
    }
}

impl<
    Rows: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Window: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Source,
    Chips: M + 'static,
>
    !Op<(
        &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
        &PagedLatent<Latent, Rotary, Chips>,
        &LocalWindow<Rows, Window, Chips>,
        Source,
    )> for SparseLatentAttend<Heads, Latent, Rotary, TOP_K, F32<BITS>>
{
}

impl<
    Rows: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Window: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Source,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
            &PagedLatent<Latent, Rotary, Chips>,
            &LocalWindow<Rows, Window, Chips>,
            Source,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SparseLatentAttend<Heads, Latent, Rotary, TOP_K, F32<BITS>>
where
    Source: HistorySource<Rows, Heads, Latent, Rotary, Chips>,
{
    type Output = HeadRows<bf16, Rows, Heads, Latent, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, cache, window, source): (
            &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
            &PagedLatent<Latent, Rotary, Chips>,
            &LocalWindow<Rows, Window, Chips>,
            Source,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "SparseLatentAttend executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "SparseLatentAttend requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "SparseLatentAttend requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
            assert!(
                Heads::SIZE > 0 && Heads::SIZE.is_multiple_of(8),
                "Heads must be a positive multiple of 8"
            );
            assert!(
                Latent::SIZE > 0 && Latent::SIZE.is_multiple_of(32),
                "Latent must be a positive multiple of 32"
            );
            assert!(
                Rotary::SIZE > 0 && Rotary::SIZE.is_multiple_of(32),
                "Rotary must be a positive multiple of 32"
            );
            assert!(
                Window::SIZE > 0 && Window::SIZE.is_multiple_of(16),
                "Window must be a positive multiple of 16"
            );
        }

        let scale = f32::from(self.scale);
        let mut output: HeadRows<bf16, Rows, Heads, Latent, Chips> = HbmTensor::new();

        for row in 0..Rows::SIZE {
            let mut q_lat: Dm<bf16, Chips, m![Heads, Latent]> = DmTensor::new();
            query
                .latent
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Latent]>(row)
                .to_dm_view(&mut device.tdma, q_lat.view_mut());

            let mut q_rot: Dm<bf16, Chips, m![Heads, Rotary]> = DmTensor::new();
            query
                .rotary
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Rotary]>(row)
                .to_dm_view(&mut device.tdma, q_rot.view_mut());

            let row_query = RowQuery {
                latent: q_lat,
                rotary: q_rot,
            };

            let mut win_idx: HbmTensor<i32, Chips, m![Window]> = HbmTensor::new();
            window
                .indices
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Window]>(row)
                .to_hbm_view(&mut device.tdma, win_idx.view_mut());

            let mut win_mask: Dm<f32, Chips, m![Window]> = DmTensor::new();
            window
                .mask
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Window]>(row)
                .to_dm_view(&mut device.tdma, win_mask.view_mut());

            let local = attend_chunk::<Window, Heads, Latent, Rotary, Chips>(
                device, scale, &row_query, cache, &win_idx, &win_mask,
            );
            let merged = source.merge_row(device, row, scale, &row_query, cache, local);
            let attended = finish_state(device, &merged);

            attended.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Heads, Latent]>(row),
            );
        }

        output
    }
}

impl<
    Rows: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Window: AxisName,
    Source,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
    const BITS: usize,
>
    crate::Module<
        (
            &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
            &PagedLatent<Latent, Rotary, Chips>,
            &LocalWindow<Rows, Window, Chips>,
            Source,
        ),
        PlainEnvArg,
        &mut (),
    > for SparseLatentAttend<Heads, Latent, Rotary, TOP_K, F32<BITS>>
where
    Source: HistorySource<Rows, Heads, Latent, Rotary, Chips>,
{
    type Output = HeadRows<bf16, Rows, Heads, Latent, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
            &PagedLatent<Latent, Rotary, Chips>,
            &LocalWindow<Rows, Window, Chips>,
            Source,
        ),
    ) -> HeadRows<bf16, Rows, Heads, Latent, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(Clone, Debug)]
struct GqaGroups<Heads, KvHeads>(PhantomData<(Heads, KvHeads)>);

impl<Heads: AxisName, KvHeads: AxisName> AxisName for GqaGroups<Heads, KvHeads> {
    const NAME: Ident = Ident::new("SparseGqaGroups");
    const SIZE: usize = {
        assert!(Heads::SIZE > 0 && KvHeads::SIZE > 0 && Heads::SIZE.is_multiple_of(KvHeads::SIZE));
        Heads::SIZE / KvHeads::SIZE
    };
}

#[derive(Clone, Debug)]
struct GqaGroupsPad<Heads, KvHeads>(PhantomData<(Heads, KvHeads)>);

impl<Heads: AxisName, KvHeads: AxisName> AxisName for GqaGroupsPad<Heads, KvHeads> {
    const NAME: Ident = Ident::new("SparseGqaGroupsPad");
    const SIZE: usize = GqaGroups::<Heads, KvHeads>::SIZE.div_ceil(8) * 8;
}

#[derive(Clone, Debug)]
struct GqaSubBlock<const TOP_K: usize>;

impl<const TOP_K: usize> AxisName for GqaSubBlock<TOP_K> {
    const NAME: Ident = Ident::new("SparseGqaSubBlock");
    const SIZE: usize = {
        let block = SparseBlock::<TOP_K>::SIZE;
        if block >= 64 && block.is_multiple_of(64) {
            64
        } else {
            block
        }
    };
}

#[derive(Clone, Debug)]
struct GqaSubBlocks<const TOP_K: usize>;

impl<const TOP_K: usize> AxisName for GqaSubBlocks<TOP_K> {
    const NAME: Ident = Ident::new("SparseGqaSubBlocks");
    const SIZE: usize = SparseBlock::<TOP_K>::SIZE / GqaSubBlock::<TOP_K>::SIZE;
}

#[derive(Clone, Debug)]
struct GqaRowWave<Rows, KvHeads, const TOP_K: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const TOP_K: usize> AxisName
    for GqaRowWave<Rows, KvHeads, TOP_K>
{
    const NAME: Ident = Ident::new("SparseGqaRowWave");
    const SIZE: usize = {
        let per_row = KvHeads::SIZE * GqaSubBlocks::<TOP_K>::SIZE;
        assert!(per_row > 0 && per_row <= 256);
        let max_wave = (256 / per_row) * 2;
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
struct GqaWaveHalf<W>(PhantomData<W>);

impl<W: AxisName> AxisName for GqaWaveHalf<W> {
    const NAME: Ident = Ident::new("SparseGqaWaveHalf");
    const SIZE: usize = if W::SIZE >= 2 && W::SIZE.is_multiple_of(2) {
        W::SIZE / 2
    } else {
        W::SIZE
    };
}

#[derive(Clone, Debug)]
struct GqaSubPad<W, KvHeads>(PhantomData<(W, KvHeads)>);

impl<W: AxisName, KvHeads: AxisName> AxisName for GqaSubPad<W, KvHeads> {
    const NAME: Ident = Ident::new("SparseGqaSubPad");
    const SIZE: usize = 256 / (GqaWaveHalf::<W>::SIZE * KvHeads::SIZE);
}

#[derive(Clone, Debug)]
struct GqaPrefix<const W: usize>;

impl<const W: usize> AxisName for GqaPrefix<W> {
    const NAME: Ident = Ident::new("SparseGqaPrefix");
    const SIZE: usize = W;
}

type GqaCl<W> = m![W / ({ Symbol<GqaWaveHalf<W>> }) # 2];
type GqaSl<W, KvHeads, const TOP_K: usize> = m![
    W % ({ Symbol<GqaWaveHalf<W>> }),
    KvHeads,
    { Symbol<SparseBlock<TOP_K>> } / ({ Symbol<GqaSubBlock<TOP_K>> })
        # ({ Symbol<GqaSubPad<W, KvHeads>> })
];
type GqaDm<D, Chips, W, KvHeads, const TOP_K: usize, E> =
    DmTensor<D, Chips, GqaCl<W>, GqaSl<W, KvHeads, TOP_K>, E>;
type GqaVrf<D, Chips, W, KvHeads, const TOP_K: usize, E> =
    VrfTensor<D, Chips, GqaCl<W>, GqaSl<W, KvHeads, TOP_K>, E>;
type GqaTrf<Chips, W, KvHeads, const TOP_K: usize, Outer, Inner> =
    TrfTensor<bf16, Chips, GqaCl<W>, GqaSl<W, KvHeads, TOP_K>, m![Outer % 8], m![Outer / 8, Inner]>;

struct GqaState<Cl: M, Sl: M, Gp: AxisName, Head: AxisName, Chips: M> {
    num: DmTensor<f32, Chips, Cl, Sl, m![Gp, Head]>,
    sum: DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]>,
    max: DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]>,
}

type GqaWaveState<W, KvHeads, Gp, Head, const TOP_K: usize, Chips> =
    GqaState<GqaCl<W>, GqaSl<W, KvHeads, TOP_K>, Gp, Head, Chips>;

impl<
    Rows: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
>
    !Op<(
        &HeadRows<bf16, Rows, Heads, Head, Chips>,
        &PagedGqa<KvHeads, Head, Chips>,
        &Selection<Rows, TOP_K, Chips>,
        &Value<Chips>,
    )> for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
}

impl<
    Rows: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HeadRows<bf16, Rows, Heads, Head, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, cache, selection, live): (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "SparseLatentAttend executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "SparseLatentAttend requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "SparseLatentAttend requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
            assert!(
                Heads::SIZE > 0 && KvHeads::SIZE > 0 && Heads::SIZE.is_multiple_of(KvHeads::SIZE),
                "Heads must be a positive multiple of KvHeads"
            );
            assert!(
                Head::SIZE > 0 && Head::SIZE.is_multiple_of(32),
                "Head must be a positive multiple of 32"
            );
            assert!(
                TOP_K > 0 && TOP_K.is_multiple_of(16),
                "TOP_K must be a positive multiple of 16"
            );
        }

        let scale = f32::from(self.scale);
        let count = live.extent::<m![Rows]>();
        let mut output: HeadRows<bf16, Rows, Heads, Head, Chips> = HbmTensor::new();

        if const { Rows::SIZE > 1 } && count <= 1 {
            attend_gqa_prefix::<Rows, Heads, KvHeads, Head, TOP_K, GqaPrefix<1>, Chips>(
                device,
                scale,
                query,
                cache,
                selection,
                &mut output,
            );
        } else if const {
            Rows::SIZE > 8
                && Rows::SIZE.is_multiple_of(8)
                && 8 <= GqaRowWave::<Rows, KvHeads, TOP_K>::SIZE
        } && count <= 8
        {
            attend_gqa_prefix::<Rows, Heads, KvHeads, Head, TOP_K, GqaPrefix<8>, Chips>(
                device,
                scale,
                query,
                cache,
                selection,
                &mut output,
            );
        } else if const {
            Rows::SIZE > 64
                && Rows::SIZE.is_multiple_of(64)
                && 64 <= GqaRowWave::<Rows, KvHeads, TOP_K>::SIZE
        } && count <= 64
        {
            attend_gqa_prefix::<Rows, Heads, KvHeads, Head, TOP_K, GqaPrefix<64>, Chips>(
                device,
                scale,
                query,
                cache,
                selection,
                &mut output,
            );
        } else {
            type W<Rows, KvHeads, const K: usize> = GqaRowWave<Rows, KvHeads, K>;
            type Ws<Rows, KvHeads, const K: usize> = Symbol<W<Rows, KvHeads, K>>;
            let waves = count.div_ceil(W::<Rows, KvHeads, TOP_K>::SIZE);
            for wave in 0..waves {
                let q_tile = query
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            # (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        Heads,
                        Head
                    ]>(wave);
                let idx_tile = selection
                    .indices
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            # (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        { Symbol<TopK<TOP_K>> }
                    ]>(wave);
                let mask_tile = selection
                    .mask
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            # (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        { Symbol<TopK<TOP_K>> }
                    ]>(wave);
                let out_tile = output
                    .view_mut()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            #{!} (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        Heads,
                        Head
                    ]>(wave);
                attend_gqa_wave::<Heads, KvHeads, Head, TOP_K, W<Rows, KvHeads, TOP_K>, Chips>(
                    device,
                    scale,
                    // SAFETY: contiguous `Rows % W` tile carries `W::SIZE` rows.
                    unsafe {
                        q_tile.reshape::<Chips, m![{ Ws<Rows, KvHeads, TOP_K> }, Heads, Head]>()
                    },
                    cache,
                    unsafe {
                        idx_tile.reshape::<
                            Chips,
                            m![{ Ws<Rows, KvHeads, TOP_K> }, { Symbol<TopK<TOP_K>> }],
                        >()
                    },
                    unsafe {
                        mask_tile.reshape::<
                            Chips,
                            m![{ Ws<Rows, KvHeads, TOP_K> }, { Symbol<TopK<TOP_K>> }],
                        >()
                    },
                    unsafe {
                        out_tile.reshape::<Chips, m![{ Ws<Rows, KvHeads, TOP_K> }, Heads, Head]>()
                    },
                );
            }
        }

        output
    }
}

impl<
    Rows: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
    const BITS: usize,
>
    crate::Module<
        (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HeadRows<bf16, Rows, Heads, Head, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
    ) -> HeadRows<bf16, Rows, Heads, Head, Chips> {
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
    Rows: AxisName,
    QWidth: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
        &PagedGqa<KvHeads, Head, Chips>,
        &Selection<Rows, TOP_K, Chips>,
        &Value<Chips>,
    )> for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
}

impl<
    Rows: AxisName,
    QWidth: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, QWidth]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (query, cache, selection, live): (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                QWidth::SIZE == Heads::SIZE * Head::SIZE,
                "flat GQA width must equal Heads * Head"
            );
        }
        // SAFETY: `QWidth == Heads * Head` in contiguous row-major order.
        let q_heads: HeadRows<bf16, Rows, Heads, Head, Chips> = unsafe { query.view().alias() };
        let attended = crate::Module::forward(
            self,
            device,
            method,
            state,
            (&q_heads, cache, selection, live),
        );
        // SAFETY: `Heads * Head == QWidth` in contiguous row-major order.
        unsafe { attended.reshape() }
    }
}

impl<
    Rows: AxisName,
    QWidth: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
    const BITS: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, QWidth]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqa<KvHeads, Head, Chips>,
            &Selection<Rows, TOP_K, Chips>,
            &Value<Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, QWidth]> {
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
    Rows: AxisName,
    QWidth: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
>
    Op<(
        &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, QWidth]>>,
        &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
        &BlockSelection<Rows, TOP_K, Block, Chips>,
        &Value<Chips>,
    )> for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, QWidth]>>;

    fn forward(
        &self,
        device: &mut Device,
        (query, cache, selection, live): (
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, QWidth]>>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        crate::tensor::live::Small(crate::Module::forward(
            self,
            device,
            (),
            &mut (),
            (&query.0, cache, selection, live),
        ))
    }
}

#[derive(Clone, Debug)]
struct GqaBlockRowWave<Rows, KvHeads, const TOP_K: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const TOP_K: usize> AxisName
    for GqaBlockRowWave<Rows, KvHeads, TOP_K>
{
    const NAME: Ident = Ident::new("SparseGqaBlockRowWave");
    const SIZE: usize = {
        let base = GqaRowWave::<Rows, KvHeads, TOP_K>::SIZE;
        let cap = if base > 64 { 64 } else { base };
        let mut w = cap;
        while w > 1 && !Rows::SIZE.is_multiple_of(w) {
            w -= 1;
        }
        w
    };
}

impl<
    Rows: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
>
    !Op<(
        &HeadRows<bf16, Rows, Heads, Head, Chips>,
        &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
        &BlockSelection<Rows, TOP_K, Block, Chips>,
        &Value<Chips>,
    )> for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
}

impl<
    Rows: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HeadRows<bf16, Rows, Heads, Head, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, cache, selection, live): (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "SparseLatentAttend executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "SparseLatentAttend requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "SparseLatentAttend requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        const {
            assert!(
                Heads::SIZE > 0 && KvHeads::SIZE > 0 && Heads::SIZE.is_multiple_of(KvHeads::SIZE),
                "Heads must be a positive multiple of KvHeads"
            );
            assert!(
                Head::SIZE > 0 && Head::SIZE.is_multiple_of(32),
                "Head must be a positive multiple of 32"
            );
            assert!(
                Block::SIZE >= 16 && Block::SIZE.is_multiple_of(16),
                "Block must be a positive multiple of 16"
            );
            assert!(
                TOP_K > 0
                    && TOP_K.is_multiple_of(Block::SIZE)
                    && TopKBlocks::<TOP_K, Block>::SIZE.is_multiple_of(8),
                "TOP_K / Block must be a positive multiple of 8"
            );
        }

        let scale = f32::from(self.scale);
        let count = live.extent::<m![Rows]>();
        let mut output: HeadRows<bf16, Rows, Heads, Head, Chips> = HbmTensor::new();

        if const { Rows::SIZE > 1 } && count <= 1 {
            attend_gqa_blocks_prefix::<
                Rows,
                Pages,
                Block,
                Heads,
                KvHeads,
                Head,
                TOP_K,
                GqaPrefix<1>,
                Chips,
            >(device, scale, count, query, cache, selection, &mut output);
        } else if const {
            Rows::SIZE > 8
                && Rows::SIZE.is_multiple_of(8)
                && 8 <= GqaBlockRowWave::<Rows, KvHeads, TOP_K>::SIZE
        } && count <= 8
        {
            attend_gqa_blocks_prefix::<
                Rows,
                Pages,
                Block,
                Heads,
                KvHeads,
                Head,
                TOP_K,
                GqaPrefix<8>,
                Chips,
            >(device, scale, count, query, cache, selection, &mut output);
        } else if const {
            Rows::SIZE > 16
                && Rows::SIZE.is_multiple_of(16)
                && 16 <= GqaBlockRowWave::<Rows, KvHeads, TOP_K>::SIZE
        } && count <= 16
        {
            attend_gqa_blocks_prefix_shared::<
                Rows,
                Pages,
                Block,
                Heads,
                KvHeads,
                Head,
                TOP_K,
                GqaPrefix<16>,
                Chips,
            >(device, scale, count, query, cache, selection, &mut output);
        } else if const {
            Rows::SIZE > 64
                && Rows::SIZE.is_multiple_of(64)
                && 64 <= GqaBlockRowWave::<Rows, KvHeads, TOP_K>::SIZE
        } && count <= 64
        {
            attend_gqa_blocks_prefix_shared::<
                Rows,
                Pages,
                Block,
                Heads,
                KvHeads,
                Head,
                TOP_K,
                GqaPrefix<64>,
                Chips,
            >(device, scale, count, query, cache, selection, &mut output);
        } else if const { can_shared_gqa_trf::<Rows, KvHeads, Block, Head, TOP_K>() }
            && is_shared_wave_pages::<Rows, Block, TOP_K, Chips>(device, selection.pages.view())
        {
            attend_gqa_blocks_shared_trf::<Pages, Block, Heads, KvHeads, Head, TOP_K, Rows, Chips>(
                device,
                scale,
                count,
                query.view(),
                cache,
                selection.pages.view(),
                selection.mask.view(),
                &mut output,
            );
        } else {
            type W<Rows, KvHeads, const K: usize> = GqaBlockRowWave<Rows, KvHeads, K>;
            type Ws<Rows, KvHeads, const K: usize> = Symbol<W<Rows, KvHeads, K>>;
            let waves = count.div_ceil(W::<Rows, KvHeads, TOP_K>::SIZE);
            for wave in 0..waves {
                let mut q_buf: HbmTensor<
                    bf16,
                    Chips,
                    m![Rows % ({ Ws<Rows, KvHeads, TOP_K> }), Heads, Head],
                > = HbmTensor::new();
                query
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            # (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        Heads,
                        Head
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, q_buf.view_mut());
                let mut idx_buf: HbmTensor<
                    i32,
                    Chips,
                    m![Rows % ({ Ws<Rows, KvHeads, TOP_K> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
                > = HbmTensor::new();
                selection
                    .pages
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            # (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        { Symbol<TopKBlocks<TOP_K, Block>> }
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, idx_buf.view_mut());
                let mut mask_buf: HbmTensor<
                    f32,
                    Chips,
                    m![Rows % ({ Ws<Rows, KvHeads, TOP_K> }), { Symbol<TopKBlocks<TOP_K, Block>> }],
                > = HbmTensor::new();
                selection
                    .mask
                    .view()
                    .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                        Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                            # (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                        Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                        { Symbol<TopKBlocks<TOP_K, Block>> }
                    ]>(wave)
                    .to_hbm_view(&mut device.tdma, mask_buf.view_mut());
                let mut out_buf: HbmTensor<
                    bf16,
                    Chips,
                    m![{ Ws<Rows, KvHeads, TOP_K> }, Heads, Head],
                > = HbmTensor::new();
                let q_view = unsafe {
                    q_buf
                        .view()
                        .reshape::<Chips, m![{ Ws<Rows, KvHeads, TOP_K> }, Heads, Head]>()
                };
                let idx_view = unsafe {
                    idx_buf.view().reshape::<
                        Chips,
                        m![{ Ws<Rows, KvHeads, TOP_K> }, { Symbol<TopKBlocks<TOP_K, Block>> }],
                    >()
                };
                let mask_view = unsafe {
                    mask_buf.view().reshape::<
                        Chips,
                        m![{ Ws<Rows, KvHeads, TOP_K> }, { Symbol<TopKBlocks<TOP_K, Block>> }],
                    >()
                };
                if const {
                    CanSharedGqaBlocks::<
                        W<Rows, KvHeads, TOP_K>,
                        Heads,
                        KvHeads,
                        Block,
                        Head,
                        TOP_K,
                    >::VALUE
                } && is_shared_page_table::<
                    W<Rows, KvHeads, TOP_K>,
                    TopKBlocks<TOP_K, Block>,
                    Chips,
                >(device, idx_view.clone())
                {
                    attend_gqa_blocks_shared::<
                        Pages,
                        Block,
                        Heads,
                        KvHeads,
                        Head,
                        TOP_K,
                        W<Rows, KvHeads, TOP_K>,
                        Chips,
                    >(
                        device,
                        scale,
                        q_view,
                        cache,
                        idx_view,
                        mask_view,
                        out_buf.view_mut(),
                    );
                } else {
                    attend_gqa_blocks_wave::<
                        Pages,
                        Block,
                        Heads,
                        KvHeads,
                        Head,
                        TOP_K,
                        W<Rows, KvHeads, TOP_K>,
                        Chips,
                    >(
                        device,
                        scale,
                        count,
                        q_view,
                        cache,
                        (idx_view, mask_view),
                        &mut out_buf,
                    );
                }
                // SAFETY: `W` and `Rows % W` have identical contiguous row count `W::SIZE`.
                unsafe {
                    out_buf
                        .view()
                        .reshape::<Chips, m![Rows % ({ Ws<Rows, KvHeads, TOP_K> }), Heads, Head]>()
                }
                .to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<m![Rows / ({ Ws<Rows, KvHeads, TOP_K> })], 1, m![
                            Rows / ({ Ws<Rows, KvHeads, TOP_K> }) = 1
                                #{!} (Rows / ({ Ws<Rows, KvHeads, TOP_K> })),
                            Rows % ({ Ws<Rows, KvHeads, TOP_K> }),
                            Heads,
                            Head
                        ]>(wave),
                );
            }
        }

        output
    }
}

impl<
    Rows: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
    const BITS: usize,
>
    crate::Module<
        (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HeadRows<bf16, Rows, Heads, Head, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HeadRows<bf16, Rows, Heads, Head, Chips>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
    ) -> HeadRows<bf16, Rows, Heads, Head, Chips> {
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
    Rows: AxisName,
    QWidth: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
        &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
        &BlockSelection<Rows, TOP_K, Block, Chips>,
        &Value<Chips>,
    )> for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
}

impl<
    Rows: AxisName,
    QWidth: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    const TOP_K: usize,
    const BITS: usize,
    Chips: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, QWidth]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (query, cache, selection, live): (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                QWidth::SIZE == Heads::SIZE * Head::SIZE,
                "flat GQA width must equal Heads * Head"
            );
        }
        // SAFETY: `QWidth == Heads * Head` in contiguous row-major order.
        let q_heads: HeadRows<bf16, Rows, Heads, Head, Chips> = unsafe { query.view().alias() };
        let attended = crate::Module::forward(
            self,
            device,
            method,
            state,
            (&q_heads, cache, selection, live),
        );
        // SAFETY: `Heads * Head == QWidth` in contiguous row-major order.
        unsafe { attended.reshape() }
    }
}

impl<
    Rows: AxisName,
    QWidth: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const TOP_K: usize,
    const BITS: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<BITS>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, QWidth]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, QWidth]>,
            &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
            &BlockSelection<Rows, TOP_K, Block, Chips>,
            &Value<Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, QWidth]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(Clone, Debug)]
struct GqaStepBlocks<W, KvHeads, Block, const TOP_K: usize>(PhantomData<(W, KvHeads, Block)>);

impl<W: AxisName, KvHeads: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for GqaStepBlocks<W, KvHeads, Block, TOP_K>
{
    const NAME: Ident = Ident::new("SparseGqaStepBlocks");
    const SIZE: usize = {
        let total = TOP_K / Block::SIZE;
        let max_per_row = 256 / (GqaWaveHalf::<W>::SIZE * KvHeads::SIZE);
        let cap = if total < max_per_row {
            total
        } else {
            max_per_row
        };
        let mut s = 1;
        while s * 2 <= cap && total.is_multiple_of(s * 2) {
            s *= 2;
        }
        s
    };
}

#[derive(Clone, Debug)]
struct GqaSteps<W, KvHeads, Block, const TOP_K: usize>(PhantomData<(W, KvHeads, Block)>);

impl<W: AxisName, KvHeads: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for GqaSteps<W, KvHeads, Block, TOP_K>
{
    const NAME: Ident = Ident::new("SparseGqaSteps");
    const SIZE: usize = (TOP_K / Block::SIZE) / GqaStepBlocks::<W, KvHeads, Block, TOP_K>::SIZE;
}

type GqaBlockSl<W, KvHeads, Block, const TOP_K: usize> = m![
    W % ({ Symbol<GqaWaveHalf<W>> }),
    KvHeads,
    { Symbol<TopKBlocks<TOP_K, Block>> } % ({ Symbol<GqaStepBlocks<W, KvHeads, Block, TOP_K>> })
        # ({ Symbol<GqaSubPad<W, KvHeads>> })
];
type GqaBlockDm<D, Chips, W, KvHeads, Block, const TOP_K: usize, E> =
    DmTensor<D, Chips, GqaCl<W>, GqaBlockSl<W, KvHeads, Block, TOP_K>, E>;
type GqaBlockVrf<D, Chips, W, KvHeads, Block, const TOP_K: usize, E> =
    VrfTensor<D, Chips, GqaCl<W>, GqaBlockSl<W, KvHeads, Block, TOP_K>, E>;
type GqaBlockTrf<Chips, W, KvHeads, Block, const TOP_K: usize, Outer, Inner> = TrfTensor<
    bf16,
    Chips,
    GqaCl<W>,
    GqaBlockSl<W, KvHeads, Block, TOP_K>,
    m![Outer % 8],
    m![Outer / 8, Inner],
>;

/// Validates execution context for sparse latent attention on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "sparse latent attention executes on Main or Sub"
    );
    context
}

fn scale_offsets<Entries: AxisName, Width: AxisName, Chips: M>(
    device: &mut Device,
    indices: &HbmTensor<i32, Chips, m![Entries]>,
) -> HbmTensor<i32, Chips, m![Entries]> {
    let indices_dm: Dm<i32, Chips, m![Entries]> = indices.to_dm(&mut device.tdma);
    let offsets: Dm<i32, Chips, m![Entries]> = device
        .main
        .begin(indices_dm.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            const { (Width::SIZE * bf16::BITS / 8) as i32 },
        )
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();
    offsets.to_hbm(&mut device.tdma)
}

fn dot_scores<Entries: AxisName, Heads: AxisName, Width: AxisName, Chips: M>(
    device: &mut Device,
    query: &Dm<bf16, Chips, m![Heads, Width]>,
    keys: &Dm<bf16, Chips, m![Entries, Width]>,
) -> Dm<f32, Chips, m![Heads, Entries]> {
    let key_trf: TrfTile<Chips, Entries, Width> = device
        .sub
        .begin(keys.view())
        .fetch::<m![Entries % 8, Entries / 8, Width / 16], m![Width % 16]>()
        .collect::<m![Entries % 8, Entries / 8, Width / 16], m![Width % 16]>()
        .to_trf();
    device
        .main
        .begin(query.view())
        .fetch::<m![Heads, Width / 16], m![Width % 16]>()
        .collect::<m![Heads, Width / 16], m![Width % 16]>()
        .contract_outer::<m![Heads, Width / 32, Entries / 8], m![Width % 32], _, _, _>(&key_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Heads, Entries / 8]>()
        .contract_lane::<m![Heads, Entries / 8], m![Entries % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit()
}

fn attend_chunk<
    Entries: AxisName,
    Heads: AxisName,
    Latent: AxisName,
    Rotary: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    query: &RowQuery<Heads, Latent, Rotary, Chips>,
    cache: &PagedLatent<Latent, Rotary, Chips>,
    indices: &HbmTensor<i32, Chips, m![Entries]>,
    mask: &Dm<f32, Chips, m![Entries]>,
) -> OnlineState<Heads, Latent, Chips> {
    let lat_off = scale_offsets::<Entries, Latent, Chips>(device, indices);
    let rot_off = scale_offsets::<Entries, Rotary, Chips>(device, indices);
    let c_hbm = Gather.forward(device, (&cache.latent, &lat_off));
    let r_hbm = Gather.forward(device, (&cache.rotary, &rot_off));
    let c_dm: Dm<bf16, Chips, m![Entries, Latent]> = c_hbm.to_dm(&mut device.tdma);
    let r_dm: Dm<bf16, Chips, m![Entries, Rotary]> = r_hbm.to_dm(&mut device.tdma);

    let dot_lat = dot_scores::<Entries, Heads, Latent, Chips>(device, &query.latent, &c_dm);
    let dot_rot = dot_scores::<Entries, Heads, Rotary, Chips>(device, &query.rotary, &r_dm);

    let summed: Dm<f32, Chips, m![Heads, Entries]> = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(dot_lat.view(), dot_rot.view())
        .fetch::<m![Heads, Entries / 8, Summand], m![Entries % 8]>()
        .collect::<m![Heads, Entries / 8, Summand], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Entries / 8, Summand, Entries % 8 / 4], m![Entries % 4]>()
        .vector_intra_slice_reduce::<
            Summand,
            m![Heads, Entries / 8, Entries % 8 / 4],
            m![Entries % 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    let mask_vrf: Vrf<f32, Chips, m![Entries]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .to_vrf();

    let logits: Dm<f32, Chips, m![Heads, Entries]> = device
        .main
        .begin(summed.view())
        .fetch::<m![Heads, Entries / 8], m![Entries % 8]>()
        .collect::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Entries / 4], m![Entries % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    let max: Stat<Heads, Chips> = device
        .main
        .begin(logits.view())
        .fetch::<m![Heads, Entries / 8], m![Entries % 8]>()
        .collect::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Entries / 4], m![Entries % 4]>()
        .vector_intra_slice_reduce::<Entries, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let max_vrf = stat_vrf(device, &max);

    // Guard `-inf - (-inf)` so masked entries produce exact 0.0 probability without NaN.
    let probs: Dm<bf16, Chips, m![Heads, Entries]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Heads, Entries / 8], m![Entries % 8]>()
        .collect::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Heads, Entries / 4], m![Entries % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, &max_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_final()
        .cast::<bf16, m![Entries % 8 # 16]>()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    let sum: Stat<Heads, Chips> = device
        .main
        .begin(probs.view())
        .fetch::<m![Heads, Entries / 16], m![Entries % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads, Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Entries / 4], m![Entries % 4]>()
        .vector_intra_slice_reduce::<Entries, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let v_t: Dm<bf16, Chips, m![Latent, Entries]> = device
        .main
        .begin(c_dm.view())
        .fetch::<m![Latent / 8, Entries], m![Latent % 8 # 16]>()
        .collect::<m![Latent / 8, Entries], m![Latent % 8 # 16]>()
        .transpose::<m![Latent / 8, Entries / 4, Latent % 8], m![Entries % 4 # 16]>()
        .commit_trim::<m![Entries % 4]>()
        .commit();

    let v_trf: TrfTile<Chips, Latent, Entries> = device
        .sub
        .begin(v_t.view())
        .fetch::<m![Latent % 8, Latent / 8, Entries / 16], m![Entries % 16]>()
        .collect::<m![Latent % 8, Latent / 8, Entries / 16], m![Entries % 16]>()
        .to_trf();

    let num: Dm<f32, Chips, m![Heads, Latent]> = device
        .main
        .begin(probs.view())
        .fetch::<m![Heads, Entries / 16], m![Entries % 16]>()
        .collect::<m![Heads, Entries / 16], m![Entries % 16]>()
        .contract_outer::<m![Heads, Entries / 16, Latent / 8], m![Entries % 16], _, _, _>(&v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Heads, Latent / 8]>()
        .contract_lane::<m![Heads, Latent / 8], m![Latent % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();

    OnlineState { num, sum, max }
}

fn stat_vrf<Heads: AxisName, Chips: M>(
    device: &mut Device,
    stat: &Stat<Heads, Chips>,
) -> StatV<Heads, Chips> {
    device
        .sub
        .begin(stat.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf()
}

fn rescale_factor<Heads: AxisName, Chips: M>(
    device: &mut Device,
    stat: &Stat<Heads, Chips>,
    top: &StatV<Heads, Chips>,
) -> StatV<Heads, Chips> {
    device
        .main
        .begin(stat.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, top))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

fn merge_state<Heads: AxisName, Latent: AxisName, Chips: M>(
    device: &mut Device,
    prev: &OnlineState<Heads, Latent, Chips>,
    next: &OnlineState<Heads, Latent, Chips>,
) -> OnlineState<Heads, Latent, Chips> {
    let prev_max = stat_vrf(device, &prev.max);
    let new_max: Stat<Heads, Chips> = device
        .main
        .begin(next.max.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &prev_max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let top = stat_vrf(device, &new_max);

    let alpha = rescale_factor(device, &prev.max, &top);
    let beta = rescale_factor(device, &next.max, &top);

    let prev_sum: Stat<Heads, Chips> = device
        .main
        .begin(prev.sum.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let next_sum_vrf: StatV<Heads, Chips> = device
        .main
        .begin(next.sum.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let new_sum: Stat<Heads, Chips> = device
        .main
        .begin(prev_sum.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &next_sum_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let prev_scaled: Dm<f32, Chips, m![Heads, Latent]> = device
        .main
        .begin(prev.num.view())
        .fetch::<m![Heads, Latent / 8], m![Latent % 8]>()
        .collect::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Latent / 4], m![Latent % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha)
        .vector_widen_concat::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();

    let next_scaled: Dm<f32, Chips, m![Heads, Latent]> = device
        .main
        .begin(next.num.view())
        .fetch::<m![Heads, Latent / 8], m![Latent % 8]>()
        .collect::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Latent / 4], m![Latent % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta)
        .vector_widen_concat::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();

    let new_num: Dm<f32, Chips, m![Heads, Latent]> = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(prev_scaled.view(), next_scaled.view())
        .fetch::<m![Heads, Latent / 8, Summand], m![Latent % 8]>()
        .collect::<m![Heads, Latent / 8, Summand], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Latent / 8, Summand, Latent % 8 / 4], m![Latent % 4]>()
        .vector_intra_slice_reduce::<
            Summand,
            m![Heads, Latent / 8, Latent % 8 / 4],
            m![Latent % 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();

    OnlineState {
        num: new_num,
        sum: new_sum,
        max: new_max,
    }
}

fn finish_state<Heads: AxisName, Latent: AxisName, Chips: M>(
    device: &mut Device,
    state: &OnlineState<Heads, Latent, Chips>,
) -> Dm<bf16, Chips, m![Heads, Latent]> {
    let denom: StatV<Heads, Chips> = device
        .main
        .begin(state.sum.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
        .vector_final()
        .to_vrf(&mut device.sub);

    device
        .main
        .begin(state.num.view())
        .fetch::<m![Heads, Latent / 8], m![Latent % 8]>()
        .collect::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Latent / 4], m![Latent % 4]>()
        .vector_fp_div(&denom)
        .vector_widen_concat::<m![Heads, Latent / 8], m![Latent % 8]>()
        .vector_final()
        .cast::<bf16, m![Latent % 8 # 16]>()
        .commit_trim::<m![Latent % 8]>()
        .commit()
}

fn attend_gqa_prefix<
    Rows: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    query: &HeadRows<bf16, Rows, Heads, Head, Chips>,
    cache: &PagedGqa<KvHeads, Head, Chips>,
    selection: &Selection<Rows, TOP_K, Chips>,
    output: &mut HeadRows<bf16, Rows, Heads, Head, Chips>,
) {
    // SAFETY: padded outer `W # Rows` views the first `W::SIZE` contiguous rows without copying.
    let q_pad: HbmTensor<bf16, Chips, m![W # Rows, Heads, Head]> = unsafe { query.view().alias() };
    let q_view: HbmTensor<bf16, Chips, m![W, Heads, Head]> = unsafe { q_pad.view().alias() };
    let idx_pad: HbmTensor<i32, Chips, m![W # Rows, { Symbol<TopK<TOP_K>> }]> =
        unsafe { selection.indices.view().alias() };
    let idx_view: HbmTensor<i32, Chips, m![W, { Symbol<TopK<TOP_K>> }]> =
        unsafe { idx_pad.view().alias() };
    let mask_pad: HbmTensor<f32, Chips, m![W # Rows, { Symbol<TopK<TOP_K>> }]> =
        unsafe { selection.mask.view().alias() };
    let mask_view: HbmTensor<f32, Chips, m![W, { Symbol<TopK<TOP_K>> }]> =
        unsafe { mask_pad.view().alias() };
    let mut out_view: HbmTensor<bf16, Chips, m![W, Heads, Head]> = HbmTensor::new();

    attend_gqa_wave::<Heads, KvHeads, Head, TOP_K, W, Chips>(
        device,
        scale,
        q_view.view(),
        cache,
        idx_view.view(),
        mask_view.view(),
        out_view.view_mut(),
    );
    // SAFETY: padded outer `W # Rows` targets the first `W::SIZE` contiguous output rows.
    let dst = unsafe {
        output
            .view_mut()
            .reshape::<Chips, m![W # Rows, Heads, Head]>()
    };
    out_view.view().to_hbm_view(&mut device.tdma, dst);
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_wave<
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, Heads, Head]>,
    cache: &PagedGqa<KvHeads, Head, Chips>,
    idx_wave: HbmTensorView<'_, i32, Chips, m![W, { Symbol<TopK<TOP_K>> }]>,
    mask_wave: HbmTensorView<'_, f32, Chips, m![W, { Symbol<TopK<TOP_K>> }]>,
    out_wave: HbmTensorViewMut<'_, bf16, Chips, m![W, Heads, Head]>,
) {
    type G<H, Kv> = Symbol<GqaGroups<H, Kv>>;
    type Gp<H, Kv> = Symbol<GqaGroupsPad<H, Kv>>;
    type Sb<const K: usize> = Symbol<SparseBlock<K>>;
    type Sbs<const K: usize> = Symbol<SparseBlocks<K>>;
    type Gsb<const K: usize> = Symbol<GqaSubBlock<K>>;
    type Gsbs<const K: usize> = Symbol<GqaSubBlocks<K>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Sp<W, Kv> = Symbol<GqaSubPad<W, Kv>>;

    // SAFETY: `Heads == KvHeads * GqaGroups` in contiguous head order.
    let q_grouped =
        unsafe { q_wave.reshape::<Chips, m![W, KvHeads, { G<Heads, KvHeads> }, Head]>() };
    let mut q_bc: DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
        m![{ Gp<Heads, KvHeads> }, Head],
    > = DmTensor::new();
    if const { GqaGroups::<Heads, KvHeads>::SIZE < GqaGroupsPad::<Heads, KvHeads>::SIZE } {
        q_bc.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    }
    q_grouped.to_dm_view(&mut device.tdma, unsafe {
        q_bc.view_mut().reshape::<
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
            m![{ G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }), Head],
        >()
    });
    // SAFETY: replicated copies across sub-block slices hold identical queries for each `(row, kv_head)`.
    let q_dm: GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![{ Gp<Heads, KvHeads> }, Head]> =
        unsafe { q_bc.reshape() };

    // SAFETY: `SparseBlocks * SparseBlock == TOP_K` in contiguous entry order.
    let idx_blocks = unsafe { idx_wave.reshape::<Chips, m![W, { Sbs<TOP_K> }, { Sb<TOP_K> }]>() };
    let mask_blocks = unsafe { mask_wave.reshape::<Chips, m![W, { Sbs<TOP_K> }, { Sb<TOP_K> }]>() };

    let mut state = attend_gqa_block::<W, KvHeads, GqaGroupsPad<Heads, KvHeads>, Head, TOP_K, Chips>(
        device,
        scale,
        &q_dm,
        cache,
        idx_blocks.clone(),
        mask_blocks.clone(),
        0,
    );

    for block in 1..SparseBlocks::<TOP_K>::SIZE {
        let next = attend_gqa_block::<W, KvHeads, GqaGroupsPad<Heads, KvHeads>, Head, TOP_K, Chips>(
            device,
            scale,
            &q_dm,
            cache,
            idx_blocks.clone(),
            mask_blocks.clone(),
            block,
        );
        state = merge_gqa_state(device, &state, &next);
    }

    let denom: GqaVrf<f32, Chips, W, KvHeads, TOP_K, m![{ Gp<Heads, KvHeads> }, 1 # 8]> = device
        .main
        .begin(state.sum.view())
        .fetch::<m![{ Gp<Heads, KvHeads> }], m![1 # 8]>()
        .collect::<m![{ Gp<Heads, KvHeads> }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
        .vector_final()
        .to_vrf(&mut device.sub);

    let attended: GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![{ Gp<Heads, KvHeads> }, Head]> = device
        .main
        .begin(state.num.view())
        .fetch::<m![{ Gp<Heads, KvHeads> }, Head / 8], m![Head % 8]>()
        .collect::<m![{ Gp<Heads, KvHeads> }, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Gp<Heads, KvHeads> }, Head / 4], m![Head % 4]>()
        .vector_fp_div(&denom)
        .vector_widen_concat::<m![{ Gp<Heads, KvHeads> }, Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();

    // SAFETY: sub-block 0 holds the finalized per-`(row, kv_head)` output; `Heads == KvHeads * GqaGroups`.
    let out_grouped =
        unsafe { out_wave.reshape::<Chips, m![W, KvHeads, { G<Heads, KvHeads> }, Head]>() };
    let first_sub = attended
        .view()
        .slice_tile::<m![{ Sb<TOP_K> } / ({ Gsb<TOP_K> })], 1, m![
            W % ({ Wh<W> }),
            KvHeads,
            { Sb<TOP_K> } / ({ Gsb<TOP_K> }) = 1 # ({ Sp<W, KvHeads> })
        ]>(0);
    unsafe {
        first_sub.reshape::<
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, 1 # ({ Sp<W, KvHeads> })],
            m![{ G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }), Head],
        >()
    }
    .to_hbm_view(&mut device.tdma, out_grouped);
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_block<
    W: AxisName,
    KvHeads: AxisName,
    Gp: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    q_dm: &GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![Gp, Head]>,
    cache: &PagedGqa<KvHeads, Head, Chips>,
    idx_blocks: HbmTensorView<
        '_,
        i32,
        Chips,
        m![W, { Symbol<SparseBlocks<TOP_K>> }, { Symbol<SparseBlock<TOP_K>> }],
    >,
    mask_blocks: HbmTensorView<
        '_,
        f32,
        Chips,
        m![W, { Symbol<SparseBlocks<TOP_K>> }, { Symbol<SparseBlock<TOP_K>> }],
    >,
    block: usize,
) -> GqaWaveState<W, KvHeads, Gp, Head, TOP_K, Chips> {
    type Sb<const K: usize> = Symbol<SparseBlock<K>>;
    type Sbs<const K: usize> = Symbol<SparseBlocks<K>>;
    type Gsb<const K: usize> = Symbol<GqaSubBlock<K>>;
    type Gsbs<const K: usize> = Symbol<GqaSubBlocks<K>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Sp<W, Kv> = Symbol<GqaSubPad<W, Kv>>;

    let idx_dm: DmTensor<
        i32,
        Chips,
        GqaCl<W>,
        m![W % ({ Wh<W> }), 1 # KvHeads, { Sb<TOP_K> } / ({ Gsb<TOP_K> }) # ({ Sp<W, KvHeads> })],
        m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> })],
    > = idx_blocks
        .tile::<m![{ Sbs<TOP_K> }], 1, m![W, { Sbs<TOP_K> } = 1 # ({ Sbs<TOP_K> }), { Sb<TOP_K> }]>(
            block,
        )
        .to_dm(&mut device.tdma);
    let offsets_dm: DmTensor<
        i32,
        Chips,
        GqaCl<W>,
        m![W % ({ Wh<W> }), 1 # KvHeads, { Sb<TOP_K> } / ({ Gsb<TOP_K> }) # ({ Sp<W, KvHeads> })],
        m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> })],
    > = device
        .main
        .begin(idx_dm.view())
        .fetch::<m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> }) / 8], m![{ Sb<TOP_K> } % 8]>()
        .collect::<m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> }) / 8], m![{ Sb<TOP_K> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            const { (KvHeads::SIZE * Head::SIZE * bf16::BITS / 8) as i32 },
        )
        .vector_final()
        .commit_trim::<m![{ Sb<TOP_K> } % 8]>()
        .commit();
    let block_offsets: HbmTensor<i32, Chips, m![W, { Sb<TOP_K> }]> =
        offsets_dm.to_hbm(&mut device.tdma);

    let k_dm: GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> }), Head]> =
        cache
            .k
            .gather::<m![1], m![KvHeads, Head]>()
            .by_byte_offsets(&block_offsets)
            .to_dm(&mut device.tdma);
    let k_trf: GqaTrf<Chips, W, KvHeads, TOP_K, GqaSubBlock<TOP_K>, Head> = device
        .sub
        .begin(unsafe {
            k_dm.view()
                .reshape::<Chips, GqaCl<W>, GqaSl<W, KvHeads, TOP_K>, m![{ Gsb<TOP_K> }, Head]>()
        })
        .fetch::<m![{ Gsb<TOP_K> } % 8, { Gsb<TOP_K> } / 8, Head / 16], m![Head % 16]>()
        .collect::<m![{ Gsb<TOP_K> } % 8, { Gsb<TOP_K> } / 8, Head / 16], m![Head % 16]>()
        .to_trf();

    let scores: GqaDm<f32, Chips, W, KvHeads, TOP_K, m![Gp, { Gsb<TOP_K> }]> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![Gp, Head / 16], m![Head % 16]>()
        .collect::<m![Gp, Head / 16], m![Head % 16]>()
        .contract_outer::<m![Gp, Head / 32, { Gsb<TOP_K> } / 8], m![Head % 32], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Gp, { Gsb<TOP_K> } / 8]>()
        .contract_lane::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![{ Gsb<TOP_K> } % 8]>()
        .commit();

    let mask_bc: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        m![W % ({ Wh<W> }), KvHeads, { Sb<TOP_K> } / ({ Gsb<TOP_K> }) # ({ Sp<W, KvHeads> })],
        m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> })],
    > = mask_blocks
        .tile::<m![{ Sbs<TOP_K> }], 1, m![W, { Sbs<TOP_K> } = 1 # ({ Sbs<TOP_K> }), { Sb<TOP_K> }]>(
            block,
        )
        .to_dm(&mut device.tdma);
    // SAFETY: replicated mask copies match across KV heads; `Sb % Gsb == Gsb`.
    let mask_dm: GqaDm<f32, Chips, W, KvHeads, TOP_K, m![{ Gsb<TOP_K> }]> =
        unsafe { mask_bc.reshape() };
    let mask_vrf: GqaVrf<f32, Chips, W, KvHeads, TOP_K, m![{ Gsb<TOP_K> }]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![{ Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .collect::<m![{ Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .to_vrf();

    let logits: GqaDm<f32, Chips, W, KvHeads, TOP_K, m![Gp, { Gsb<TOP_K> }]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .collect::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gp, { Gsb<TOP_K> } / 4], m![{ Gsb<TOP_K> } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        .vector_final()
        .commit_trim::<m![{ Gsb<TOP_K> } % 8]>()
        .commit();

    let max: GqaDm<f32, Chips, W, KvHeads, TOP_K, m![Gp, 1 # 8]> =
        if const { GqaSubBlocks::<TOP_K>::SIZE > 1 } {
            let reduced: DmTensor<
                f32,
                Chips,
                GqaCl<W>,
                m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp, 1 # 8],
            > = device
                .main
                .begin(logits.view())
                .fetch::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
                .collect::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Gp, { Gsb<TOP_K> } / 4], m![{ Gsb<TOP_K> } % 4]>()
                .vector_intra_slice_reduce::<GqaSubBlock<TOP_K>, m![Gp], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<
                    m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
                    m![Gp],
                >(InterSliceReduceOpF32::Max)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: inter-slice max leaves every sub-block slice holding the block maximum.
            unsafe { reduced.reshape() }
        } else {
            device
                .main
                .begin(logits.view())
                .fetch::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
                .collect::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Gp, { Gsb<TOP_K> } / 4], m![{ Gsb<TOP_K> } % 4]>()
                .vector_intra_slice_reduce::<GqaSubBlock<TOP_K>, m![Gp], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };

    let max_vrf = gqa_stat_vrf(device, &max);
    let probs: GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![Gp, { Gsb<TOP_K> }]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .collect::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Gp, { Gsb<TOP_K> } / 4], m![{ Gsb<TOP_K> } % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, &max_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ Gsb<TOP_K> } % 8 # 16]>()
        .commit_trim::<m![{ Gsb<TOP_K> } % 8]>()
        .commit();

    let sum: GqaDm<f32, Chips, W, KvHeads, TOP_K, m![Gp, 1 # 8]> =
        if const { GqaSubBlocks::<TOP_K>::SIZE > 1 } {
            let reduced: DmTensor<
                f32,
                Chips,
                GqaCl<W>,
                m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp, 1 # 8],
            > = device
                .main
                .begin(probs.view())
                .fetch::<m![Gp, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Gp, { Gsb<TOP_K> } / 4], m![{ Gsb<TOP_K> } % 4]>()
                .vector_intra_slice_reduce::<GqaSubBlock<TOP_K>, m![Gp], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<
                    m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
                    m![Gp],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: inter-slice add leaves every sub-block slice holding the block sum.
            unsafe { reduced.reshape() }
        } else {
            device
                .main
                .begin(probs.view())
                .fetch::<m![Gp, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Gp, { Gsb<TOP_K> } / 8], m![{ Gsb<TOP_K> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Gp, { Gsb<TOP_K> } / 4], m![{ Gsb<TOP_K> } % 4]>()
                .vector_intra_slice_reduce::<GqaSubBlock<TOP_K>, m![Gp], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };

    let v_dm: GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![{ Sb<TOP_K> } % ({ Gsb<TOP_K> }), Head]> =
        cache
            .v
            .gather::<m![1], m![KvHeads, Head]>()
            .by_byte_offsets(&block_offsets)
            .to_dm(&mut device.tdma);
    let v_t: GqaDm<bf16, Chips, W, KvHeads, TOP_K, m![Head, { Gsb<TOP_K> }]> = device
        .main
        .begin(unsafe {
            v_dm.view()
                .reshape::<Chips, GqaCl<W>, GqaSl<W, KvHeads, TOP_K>, m![{ Gsb<TOP_K> }, Head]>()
        })
        .fetch::<m![Head / 8, { Gsb<TOP_K> }], m![Head % 8 # 16]>()
        .collect::<m![Head / 8, { Gsb<TOP_K> }], m![Head % 8 # 16]>()
        .transpose::<m![Head / 8, { Gsb<TOP_K> } / 4, Head % 8], m![{ Gsb<TOP_K> } % 4 # 16]>()
        .commit_trim::<m![{ Gsb<TOP_K> } % 4]>()
        .commit();
    let v_trf: GqaTrf<Chips, W, KvHeads, TOP_K, Head, GqaSubBlock<TOP_K>> = device
        .sub
        .begin(v_t.view())
        .fetch::<m![Head % 8, Head / 8, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
        .collect::<m![Head % 8, Head / 8, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
        .to_trf();

    let num: GqaDm<f32, Chips, W, KvHeads, TOP_K, m![Gp, Head]> = if const {
        GqaSubBlocks::<TOP_K>::SIZE > 1
    } {
        let reduced: DmTensor<
                f32,
                Chips,
                GqaCl<W>,
                m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp, Head],
            > = device
                .main
                .begin(probs.view())
                .fetch::<m![Gp, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
                .collect::<m![Gp, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
                .contract_outer::<m![Gp, { Gsb<TOP_K> } / 16, Head / 8], m![{ Gsb<TOP_K> } % 16], _, _, _>(&v_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Gp, Head / 8]>()
                .contract_lane::<m![Gp, Head / 8], m![Head % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    m![W % ({ Wh<W> }), KvHeads, { Gsbs<TOP_K> } # ({ Sp<W, KvHeads> })],
                    m![Gp, Head / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit();
        // SAFETY: inter-slice add leaves every sub-block slice holding the block numerator.
        unsafe { reduced.reshape() }
    } else {
        device
                .main
                .begin(probs.view())
                .fetch::<m![Gp, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
                .collect::<m![Gp, { Gsb<TOP_K> } / 16], m![{ Gsb<TOP_K> } % 16]>()
                .contract_outer::<m![Gp, { Gsb<TOP_K> } / 16, Head / 8], m![{ Gsb<TOP_K> } % 16], _, _, _>(&v_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Gp, Head / 8]>()
                .contract_lane::<m![Gp, Head / 8], m![Head % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit()
    };

    GqaState { num, sum, max }
}

fn gqa_stat_vrf<Cl: M, Sl: M, Gp: AxisName, Chips: M>(
    device: &mut Device,
    stat: &DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]>,
) -> VrfTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]> {
    device
        .sub
        .begin(stat.view())
        .fetch::<m![Gp], m![1 # 8]>()
        .collect::<m![Gp], m![1 # 8]>()
        .to_vrf()
}

fn gqa_rescale<Cl: M, Sl: M, Gp: AxisName, Chips: M>(
    device: &mut Device,
    stat: &DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]>,
    top: &VrfTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]>,
) -> VrfTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]> {
    device
        .main
        .begin(stat.view())
        .fetch::<m![Gp], m![1 # 8]>()
        .collect::<m![Gp], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, top))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

fn merge_gqa_state<Cl: M, Sl: M, Gp: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    prev: &GqaState<Cl, Sl, Gp, Head, Chips>,
    next: &GqaState<Cl, Sl, Gp, Head, Chips>,
) -> GqaState<Cl, Sl, Gp, Head, Chips> {
    let prev_max = gqa_stat_vrf(device, &prev.max);
    let new_max: DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]> = device
        .main
        .begin(next.max.view())
        .fetch::<m![Gp], m![1 # 8]>()
        .collect::<m![Gp], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &prev_max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let top = gqa_stat_vrf(device, &new_max);

    let alpha = gqa_rescale(device, &prev.max, &top);
    let beta = gqa_rescale(device, &next.max, &top);

    let prev_sum: DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]> = device
        .main
        .begin(prev.sum.view())
        .fetch::<m![Gp], m![1 # 8]>()
        .collect::<m![Gp], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let next_sum_vrf: VrfTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]> = device
        .main
        .begin(next.sum.view())
        .fetch::<m![Gp], m![1 # 8]>()
        .collect::<m![Gp], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let new_sum: DmTensor<f32, Chips, Cl, Sl, m![Gp, 1 # 8]> = device
        .main
        .begin(prev_sum.view())
        .fetch::<m![Gp], m![1 # 8]>()
        .collect::<m![Gp], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &next_sum_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let prev_scaled: DmTensor<f32, Chips, Cl, Sl, m![Gp, Head]> = device
        .main
        .begin(prev.num.view())
        .fetch::<m![Gp, Head / 8], m![Head % 8]>()
        .collect::<m![Gp, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gp, Head / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha)
        .vector_widen_concat::<m![Gp, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();

    let next_scaled: DmTensor<f32, Chips, Cl, Sl, m![Gp, Head]> = device
        .main
        .begin(next.num.view())
        .fetch::<m![Gp, Head / 8], m![Head % 8]>()
        .collect::<m![Gp, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gp, Head / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta)
        .vector_widen_concat::<m![Gp, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();

    let new_num: DmTensor<f32, Chips, Cl, Sl, m![Gp, Head]> = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(prev_scaled.view(), next_scaled.view())
        .fetch::<m![Gp, Head / 8, Summand], m![Head % 8]>()
        .collect::<m![Gp, Head / 8, Summand], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gp, Head / 8, Summand, Head % 8 / 4], m![Head % 4]>()
        .vector_intra_slice_reduce::<Summand, m![Gp, Head / 8, Head % 8 / 4], m![Head % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Gp, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();

    GqaState {
        num: new_num,
        sum: new_sum,
        max: new_max,
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_prefix<
    Rows: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    live_count: usize,
    query: &HeadRows<bf16, Rows, Heads, Head, Chips>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    selection: &BlockSelection<Rows, TOP_K, Block, Chips>,
    output: &mut HeadRows<bf16, Rows, Heads, Head, Chips>,
) {
    // SAFETY: padded outer `W # Rows` views the first `W::SIZE` contiguous rows without copying.
    let q_pad: HbmTensor<bf16, Chips, m![W # Rows, Heads, Head]> = unsafe { query.view().alias() };
    let q_view: HbmTensor<bf16, Chips, m![W, Heads, Head]> = unsafe { q_pad.view().alias() };
    let idx_pad: HbmTensor<i32, Chips, m![W # Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { selection.pages.view().alias() };
    let idx_view: HbmTensor<i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { idx_pad.view().alias() };
    let mask_pad: HbmTensor<f32, Chips, m![W # Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { selection.mask.view().alias() };
    let mask_view: HbmTensor<f32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { mask_pad.view().alias() };
    let mut out_view: HbmTensor<bf16, Chips, m![W, Heads, Head]> = HbmTensor::new();

    attend_gqa_blocks_wave::<Pages, Block, Heads, KvHeads, Head, TOP_K, W, Chips>(
        device,
        scale,
        live_count,
        q_view.view(),
        cache,
        (idx_view.view(), mask_view.view()),
        &mut out_view,
    );
    // SAFETY: padded outer `W # Rows` targets the first `W::SIZE` contiguous output rows.
    let dst = unsafe {
        output
            .view_mut()
            .reshape::<Chips, m![W # Rows, Heads, Head]>()
    };
    out_view.view().to_hbm_view(&mut device.tdma, dst);
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_prefix_shared<
    Rows: AxisName,
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    live_count: usize,
    query: &HeadRows<bf16, Rows, Heads, Head, Chips>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    selection: &BlockSelection<Rows, TOP_K, Block, Chips>,
    output: &mut HeadRows<bf16, Rows, Heads, Head, Chips>,
) {
    // SAFETY: padded outer `W # Rows` views the first `W::SIZE` contiguous rows without copying.
    let q_pad: HbmTensor<bf16, Chips, m![W # Rows, Heads, Head]> = unsafe { query.view().alias() };
    let q_view: HbmTensor<bf16, Chips, m![W, Heads, Head]> = unsafe { q_pad.view().alias() };
    let idx_pad: HbmTensor<i32, Chips, m![W # Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { selection.pages.view().alias() };
    let idx_view: HbmTensor<i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { idx_pad.view().alias() };
    let mask_pad: HbmTensor<f32, Chips, m![W # Rows, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { selection.mask.view().alias() };
    let mask_view: HbmTensor<f32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]> =
        unsafe { mask_pad.view().alias() };
    let mut out_view: HbmTensor<bf16, Chips, m![W, Heads, Head]> = HbmTensor::new();

    if const { can_shared_gqa_trf::<W, KvHeads, Block, Head, TOP_K>() }
        && is_shared_wave_pages::<W, Block, TOP_K, Chips>(device, idx_view.view())
    {
        attend_gqa_blocks_shared_trf::<Pages, Block, Heads, KvHeads, Head, TOP_K, W, Chips>(
            device,
            scale,
            live_count,
            q_view.view(),
            cache,
            idx_view.view(),
            mask_view.view(),
            &mut out_view,
        );
    } else {
        attend_gqa_blocks_wave::<Pages, Block, Heads, KvHeads, Head, TOP_K, W, Chips>(
            device,
            scale,
            live_count,
            q_view.view(),
            cache,
            (idx_view.view(), mask_view.view()),
            &mut out_view,
        );
    }
    // SAFETY: padded outer `W # Rows` targets the first `W::SIZE` contiguous output rows.
    let dst = unsafe {
        output
            .view_mut()
            .reshape::<Chips, m![W # Rows, Heads, Head]>()
    };
    out_view.view().to_hbm_view(&mut device.tdma, dst);
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_wave<
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    live_count: usize,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, Heads, Head]>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    (idx_wave, mask_wave): (
        HbmTensorView<'_, i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
        HbmTensorView<'_, f32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    ),
    out_wave: &mut HbmTensor<bf16, Chips, m![W, Heads, Head]>,
) {
    type G<H, Kv> = Symbol<GqaGroups<H, Kv>>;
    type Gp<H, Kv> = Symbol<GqaGroupsPad<H, Kv>>;
    type Tkb<const K: usize, Bk> = Symbol<TopKBlocks<K, Bk>>;
    type Stb<W, Kv, Bk, const K: usize> = Symbol<GqaStepBlocks<W, Kv, Bk, K>>;
    type Sts<W, Kv, Bk, const K: usize> = Symbol<GqaSteps<W, Kv, Bk, K>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Sp<W, Kv> = Symbol<GqaSubPad<W, Kv>>;

    // SAFETY: `Heads == KvHeads * GqaGroups` in contiguous head order.
    let q_grouped =
        unsafe { q_wave.reshape::<Chips, m![W, KvHeads, { G<Heads, KvHeads> }, Head]>() };
    let mut q_bc: DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
        m![{ Gp<Heads, KvHeads> }, Head],
    > = DmTensor::new();
    if const { GqaGroups::<Heads, KvHeads>::SIZE < GqaGroupsPad::<Heads, KvHeads>::SIZE } {
        q_bc.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    }
    q_grouped.to_dm_view(&mut device.tdma, unsafe {
        q_bc.view_mut().reshape::<
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
            m![{ G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }), Head],
        >()
    });
    // SAFETY: replicated copies across step-block slices hold identical queries for each `(row, kv_head)`.
    let q_dm: GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![{ Gp<Heads, KvHeads> }, Head]> =
        unsafe { q_bc.reshape() };
    let q_trf: GqaBlockTrf<
        Chips,
        W,
        KvHeads,
        Block,
        TOP_K,
        GqaGroupsPad<Heads, KvHeads>,
        Head,
    > = device
        .sub
        .begin(q_dm.view())
        .fetch::<
            m![{ Gp<Heads, KvHeads> } % 8, { Gp<Heads, KvHeads> } / 8, Head / 16],
            m![Head % 16],
        >()
        .collect::<
            m![{ Gp<Heads, KvHeads> } % 8, { Gp<Heads, KvHeads> } / 8, Head / 16],
            m![Head % 16],
        >()
        .to_trf();

    let idx_dm: DmTensor<
        i32,
        Chips,
        GqaCl<W>,
        m![1 # 256],
        m![W % ({ Wh<W> }), { Tkb<TOP_K, Block> }],
    > = idx_wave.clone().to_dm(&mut device.tdma);
    let page_bytes = const { (Block::SIZE * KvHeads::SIZE * Head::SIZE * bf16::BITS / 8) as i32 };
    let offsets_dm: DmTensor<
        i32,
        Chips,
        GqaCl<W>,
        m![1 # 256],
        m![W % ({ Wh<W> }), { Tkb<TOP_K, Block> }],
    > = device
        .main
        .begin(idx_dm.view())
        .fetch::<m![W % ({ Wh<W> }), { Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .collect::<m![W % ({ Wh<W> }), { Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, page_bytes)
        .vector_final()
        .commit_trim::<m![{ Tkb<TOP_K, Block> } % 8]>()
        .commit();

    // SAFETY: `GqaSteps * GqaStepBlocks == TopKBlocks` in contiguous page order.
    let offset_steps = unsafe {
        offsets_dm
            .view()
            .reshape::<Chips, GqaCl<W>, m![1 # 256], m![
                W % ({ Wh<W> }),
                { Sts<W, KvHeads, Block, TOP_K> },
                { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })
            ]>()
    };
    let mask_steps = unsafe {
        mask_wave.reshape::<Chips, m![
            W,
            { Sts<W, KvHeads, Block, TOP_K> },
            { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })
        ]>()
    };

    let shared = false;

    let attended: GqaBlockDm<
        bf16,
        Chips,
        W,
        KvHeads,
        Block,
        TOP_K,
        m![{ Gp<Heads, KvHeads> }, Head],
    > = if const { GqaSteps::<W, KvHeads, Block, TOP_K>::SIZE == 1 } {
        let mut step_offsets: HbmTensor<
            i32,
            Chips,
            m![W, { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })],
        > = HbmTensor::new();
        offset_steps
            .tile::<m![{ Sts<W, KvHeads, Block, TOP_K> }], 1, m![
                W % ({ Wh<W> }),
                { Sts<W, KvHeads, Block, TOP_K> } = 1 # ({ Sts<W, KvHeads, Block, TOP_K> }),
                { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })
            ]>(0)
            .to_hbm_view(&mut device.tdma, step_offsets.view_mut());
        let step_mask = mask_steps.tile::<m![{ Sts<W, KvHeads, Block, TOP_K> }], 1, m![
            W,
            { Sts<W, KvHeads, Block, TOP_K> } = 1 # ({ Sts<W, KvHeads, Block, TOP_K> }),
            { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })
        ]>(0);
        attend_gqa_blocks_single::<
            Pages,
            Block,
            W,
            KvHeads,
            GqaGroupsPad<Heads, KvHeads>,
            Head,
            TOP_K,
            _,
            Chips,
        >(
            device,
            scale,
            &q_trf,
            cache,
            &step_offsets,
            step_mask,
            shared,
        )
    } else {
        let mut state = attend_gqa_blocks_step::<
            Pages,
            Block,
            W,
            KvHeads,
            GqaGroupsPad<Heads, KvHeads>,
            Head,
            TOP_K,
            Chips,
        >(
            device,
            scale,
            &q_trf,
            cache,
            offset_steps.clone(),
            mask_steps.clone(),
            0,
            shared,
        );

        // Runtime trip count derived from `live_count` keeps the step loop rolled in firmware.
        let rem_steps = if live_count > 0 {
            GqaSteps::<W, KvHeads, Block, TOP_K>::SIZE - 1
        } else {
            0
        };
        for step in 0..rem_steps {
            let next = attend_gqa_blocks_step::<
                Pages,
                Block,
                W,
                KvHeads,
                GqaGroupsPad<Heads, KvHeads>,
                Head,
                TOP_K,
                Chips,
            >(
                device,
                scale,
                &q_trf,
                cache,
                offset_steps.clone(),
                mask_steps.clone(),
                step + 1,
                shared,
            );
            state = merge_gqa_state(device, &state, &next);
        }

        let denom: GqaBlockVrf<
            f32,
            Chips,
            W,
            KvHeads,
            Block,
            TOP_K,
            m![{ Gp<Heads, KvHeads> }, 1 # 8],
        > = device
            .main
            .begin(state.sum.view())
            .fetch::<m![{ Gp<Heads, KvHeads> }], m![1 # 8]>()
            .collect::<m![{ Gp<Heads, KvHeads> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .to_vrf(&mut device.sub);

        device
            .main
            .begin(state.num.view())
            .fetch::<m![{ Gp<Heads, KvHeads> }, Head / 8], m![Head % 8]>()
            .collect::<m![{ Gp<Heads, KvHeads> }, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Gp<Heads, KvHeads> }, Head / 4], m![Head % 4]>()
            .vector_fp_div(&denom)
            .vector_widen_concat::<m![{ Gp<Heads, KvHeads> }, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit()
    };

    // SAFETY: slice 0 of each `(row, kv_head)` holds the finalized output; `Heads == KvHeads * GqaGroups`.
    let out_grouped = unsafe {
        out_wave
            .view_mut()
            .reshape::<Chips, m![W, KvHeads, { G<Heads, KvHeads> }, Head]>()
    };
    let first_sub = attended
        .view()
        .slice_tile::<m![{ Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })], 1, m![
            W % ({ Wh<W> }),
            KvHeads,
            { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> }) = 1 # ({ Sp<W, KvHeads> })
        ]>(0);
    unsafe {
        first_sub.reshape::<
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, 1 # ({ Sp<W, KvHeads> })],
            m![{ G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }), Head],
        >()
    }
    .to_hbm_view(&mut device.tdma, out_grouped);
}

const fn can_shared_gqa_trf<
    W: AxisName,
    KvHeads: AxisName,
    Block: AxisName,
    Head: AxisName,
    const TOP_K: usize,
>() -> bool {
    let tkb = TopKBlocks::<TOP_K, Block>::SIZE;
    W::SIZE >= 16
        && W::SIZE.is_multiple_of(16)
        && tkb.is_power_of_two()
        && KvHeads::SIZE * tkb <= 256
        && Block::SIZE * Head::SIZE * 2 <= crate::specialize::TRF / 2
}

#[derive(Clone, Debug)]
struct SharedGqaRowParts<W, KvHeads, Block, const TOP_K: usize>(PhantomData<(W, KvHeads, Block)>);

impl<W: AxisName, KvHeads: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for SharedGqaRowParts<W, KvHeads, Block, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaRowParts");
    const SIZE: usize = {
        let wh = GqaWaveHalf::<W>::SIZE;
        let denom = KvHeads::SIZE * TopKBlocks::<TOP_K, Block>::SIZE;
        if wh <= 1 || denom == 0 || denom > 256 {
            1
        } else {
            let cap_by_slices = 256 / denom;
            let cap_by_rows = if wh <= 16 { 1 } else { 4 };
            let cap = if cap_by_slices < cap_by_rows {
                cap_by_slices
            } else {
                cap_by_rows
            };
            let mut rp = 1;
            while rp * 2 <= cap && wh.is_multiple_of(rp * 2) {
                rp *= 2;
            }
            rp
        }
    };
}

#[derive(Clone, Debug)]
struct SharedGqaRowPad<KvHeads, Block, const TOP_K: usize>(PhantomData<(KvHeads, Block)>);

impl<KvHeads: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for SharedGqaRowPad<KvHeads, Block, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaRowPad");
    const SIZE: usize = {
        let denom = KvHeads::SIZE * TopKBlocks::<TOP_K, Block>::SIZE;
        if denom > 0 && denom <= 256 {
            256 / denom
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct SharedGqaTileRows<W, Heads, KvHeads, Block, Head, const TOP_K: usize>(
    PhantomData<(W, Heads, KvHeads, Block, Head)>,
);

impl<
    W: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Block: AxisName,
    Head: AxisName,
    const TOP_K: usize,
> AxisName for SharedGqaTileRows<W, Heads, KvHeads, Block, Head, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaTileRows");
    const SIZE: usize = {
        let local = GqaWaveHalf::<W>::SIZE / SharedGqaRowParts::<W, KvHeads, Block, TOP_K>::SIZE;
        let gp = GqaGroupsPad::<Heads, KvHeads>::SIZE;
        let max_tr = if local < 8 { local } else { 8 };
        let mut tr = max_tr;
        while tr > 1
            && (!local.is_multiple_of(tr)
                || tr * gp * Head::SIZE * 2 > 32_768
                || tr * gp * 32 + 1024 > crate::specialize::VRF)
        {
            tr -= 1;
        }
        if tr == 0 { 1 } else { tr }
    };
}

#[derive(Clone, Debug)]
struct SharedGqaClusterTile<W, Heads, KvHeads, Block, Head, const TOP_K: usize>(
    PhantomData<(W, Heads, KvHeads, Block, Head)>,
);

impl<
    W: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Block: AxisName,
    Head: AxisName,
    const TOP_K: usize,
> AxisName for SharedGqaClusterTile<W, Heads, KvHeads, Block, Head, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaClusterTile");
    const SIZE: usize = SharedGqaRowParts::<W, KvHeads, Block, TOP_K>::SIZE
        * SharedGqaTileRows::<W, Heads, KvHeads, Block, Head, TOP_K>::SIZE;
}

#[derive(Clone, Debug)]
struct SharedGqaWaveTile<W, Heads, KvHeads, Block, Head, const TOP_K: usize>(
    PhantomData<(W, Heads, KvHeads, Block, Head)>,
);

impl<
    W: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Block: AxisName,
    Head: AxisName,
    const TOP_K: usize,
> AxisName for SharedGqaWaveTile<W, Heads, KvHeads, Block, Head, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaWaveTile");
    const SIZE: usize = {
        let ct = SharedGqaClusterTile::<W, Heads, KvHeads, Block, Head, TOP_K>::SIZE;
        if W::SIZE >= 2 && W::SIZE.is_multiple_of(2) {
            ct * 2
        } else {
            ct
        }
    };
}

#[derive(Clone, Debug)]
struct SharedGqaPages<Block, const TOP_K: usize>(PhantomData<Block>);

impl<Block: AxisName, const TOP_K: usize> AxisName for SharedGqaPages<Block, TOP_K> {
    const NAME: Ident = Ident::new("SharedGqaPages");
    const SIZE: usize = TopKBlocks::<TOP_K, Block>::SIZE;
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_shared_trf<
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    live_count: usize,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, Heads, Head]>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    idx_wave: HbmTensorView<'_, i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    mask_wave: HbmTensorView<'_, f32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    out_wave: &mut HbmTensor<bf16, Chips, m![W, Heads, Head]>,
) {
    type G<H, Kv> = Symbol<GqaGroups<H, Kv>>;
    type Gp<H, Kv> = Symbol<GqaGroupsPad<H, Kv>>;
    type Tkb<const K: usize, Bk> = Symbol<TopKBlocks<K, Bk>>;
    type Spg<const K: usize, Bk> = Symbol<SharedGqaPages<Bk, K>>;
    type Rpad<Kv, Bk, const K: usize> = Symbol<SharedGqaRowPad<Kv, Bk, K>>;
    type Tr<W, H, Kv, Bk, Hd, const K: usize> = Symbol<SharedGqaTileRows<W, H, Kv, Bk, Hd, K>>;
    type Ct<W, H, Kv, Bk, Hd, const K: usize> = Symbol<SharedGqaClusterTile<W, H, Kv, Bk, Hd, K>>;
    type Wt<W, H, Kv, Bk, Hd, const K: usize> = Symbol<SharedGqaWaveTile<W, H, Kv, Bk, Hd, K>>;

    type Cl<W, H, Kv, Bk, Hd, const K: usize> =
        m![{ Wt<W, H, Kv, Bk, Hd, K> } / ({ Ct<W, H, Kv, Bk, Hd, K> }) # 2];
    type Sl<W, H, Kv, Bk, Hd, const K: usize> = m![
        { Wt<W, H, Kv, Bk, Hd, K> } % ({ Ct<W, H, Kv, Bk, Hd, K> })
            / ({ Tr<W, H, Kv, Bk, Hd, K> })
            # ({ Rpad<Kv, Bk, K> }),
        Kv,
        { Tkb<K, Bk> }
    ];
    type BcastSl<W, H, Kv, Bk, Hd, const K: usize> = m![
        { Wt<W, H, Kv, Bk, Hd, K> } % ({ Ct<W, H, Kv, Bk, Hd, K> })
            / ({ Tr<W, H, Kv, Bk, Hd, K> })
            # ({ Rpad<Kv, Bk, K> }),
        Kv,
        { Spg<K, Bk> }
    ];
    type OutSl<W, H, Kv, Bk, Hd, const K: usize> = m![
        { Wt<W, H, Kv, Bk, Hd, K> } % ({ Ct<W, H, Kv, Bk, Hd, K> })
            / ({ Tr<W, H, Kv, Bk, Hd, K> })
            # ({ Rpad<Kv, Bk, K> }),
        Kv,
        1 # ({ Tkb<K, Bk> })
    ];

    let mut row0_idx: HbmTensor<i32, Chips, m![{ Tkb<TOP_K, Block> }]> = HbmTensor::new();
    idx_wave
        .tile::<m![W], 1, m![W = 1 # W, { Tkb<TOP_K, Block> }]>(0)
        .to_hbm_view(&mut device.tdma, row0_idx.view_mut());
    let row0_idx_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![{ Tkb<TOP_K, Block> }]> =
        row0_idx.to_dm(&mut device.tdma);
    let page_bytes = const { (Block::SIZE * KvHeads::SIZE * Head::SIZE * bf16::BITS / 8) as i32 };
    let row0_off_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![{ Tkb<TOP_K, Block> }]> =
        device
            .main
            .begin(row0_idx_dm.view())
            .fetch::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
            .collect::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, page_bytes)
            .vector_final()
            .commit_trim::<m![{ Tkb<TOP_K, Block> } % 8]>()
            .commit();
    let row0_offsets: HbmTensor<i32, Chips, m![{ Tkb<TOP_K, Block> }]> =
        row0_off_dm.to_hbm(&mut device.tdma);

    let k_once: DmTensor<
        bf16,
        Chips,
        m![1 # 2],
        m![1 # ({ Rpad<KvHeads, Block, TOP_K> }), KvHeads, { Tkb<TOP_K, Block> }],
        m![Block, Head],
    > = cache
        .k
        .view()
        .gather::<m![Pages], m![Block, KvHeads, Head]>()
        .by_byte_offsets(&row0_offsets)
        .to_dm(&mut device.tdma);
    let k_hbm: HbmTensor<bf16, Chips, m![{ Tkb<TOP_K, Block> }, Block, KvHeads, Head]> =
        k_once.to_hbm(&mut device.tdma);
    let k_dm: DmTensor<
        bf16,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![Block, Head],
    > = k_hbm.to_dm(&mut device.tdma);
    drop(k_hbm);
    let k_trf: TrfTensor<
        bf16,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![Block % 8],
        m![Block / 8, Head],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![Block % 8, Block / 8, Head / 16], m![Head % 16]>()
        .collect::<m![Block % 8, Block / 8, Head / 16], m![Head % 16]>()
        .to_trf();
    drop(k_dm);

    let max_tiles = W::SIZE / SharedGqaWaveTile::<W, Heads, KvHeads, Block, Head, TOP_K>::SIZE;
    let tiles = {
        let n =
            live_count.div_ceil(SharedGqaWaveTile::<W, Heads, KvHeads, Block, Head, TOP_K>::SIZE);
        if n == 0 {
            1
        } else if n > max_tiles {
            max_tiles
        } else {
            n
        }
    };

    // SAFETY: `W == Tiles * WaveTile` and `Heads == KvHeads * GqaGroups` contiguously.
    let q_tiled = unsafe {
        q_wave.reshape::<Chips, m![
            W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }),
            { Wt<W, Heads, KvHeads, Block, Head, TOP_K> },
            KvHeads,
            { G<Heads, KvHeads> },
            Head
        ]>()
    };
    let mask_tiled = unsafe {
        mask_wave.reshape::<Chips, m![
            W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }),
            { Wt<W, Heads, KvHeads, Block, Head, TOP_K> },
            { Tkb<TOP_K, Block> }
        ]>()
    };

    let mut all_probs: DmTensor<
        bf16,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![
            W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }),
            { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
            { Gp<Heads, KvHeads> },
            Block
        ],
    > = DmTensor::new();
    let mut all_inv_sum: DmTensor<
        f32,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        OutSl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![
            W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }),
            { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
            { Gp<Heads, KvHeads> },
            1 # 8
        ],
    > = DmTensor::new();

    for t in 0..tiles {
        let mut q_dm: DmTensor<
            bf16,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head
            ],
        > = DmTensor::new();
        if const { GqaGroups::<Heads, KvHeads>::SIZE < GqaGroupsPad::<Heads, KvHeads>::SIZE } {
            q_dm.view_mut()
                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        }
        q_tiled
            .tile::<m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })], 1, m![
                W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                    # (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> },
                KvHeads,
                { G<Heads, KvHeads> },
                Head
            ]>(t)
            .to_dm_view(&mut device.tdma, unsafe {
                q_dm.view_mut().reshape::<
                    Chips,
                    Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
                    Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
                    m![
                        { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                        { G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }),
                        Head
                    ],
                >()
            });

        let mask_rows: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Ct<W, Heads, KvHeads, Block, Head, TOP_K> }) / ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) # 256
            ],
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Tkb<TOP_K, Block> }
            ],
        > = mask_tiled
            .tile::<m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })], 1, m![
                W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                    # (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> },
                { Tkb<TOP_K, Block> }
            ]>(t)
            .to_dm(&mut device.tdma);
        let mask_t: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Ct<W, Heads, KvHeads, Block, Head, TOP_K> }) / ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) # 256
            ],
            m![
                { Tkb<TOP_K, Block> } / 8,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) / 2,
                { Tkb<TOP_K, Block> } % 8,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % 2
            ],
        > = device
            .main
            .begin(mask_rows.view())
            .fetch::<m![
                { Tkb<TOP_K, Block> } / 8,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) / 2,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % 2
            ], m![{ Tkb<TOP_K, Block> } % 8]>()
            .collect::<m![
                { Tkb<TOP_K, Block> } / 8,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) / 2,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % 2
            ], m![{ Tkb<TOP_K, Block> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![
                { Tkb<TOP_K, Block> } / 8,
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) / 2,
                { Tkb<TOP_K, Block> } % 8
            ], m![{ Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % 2 # 8]>()
            .commit_trim::<m![{ Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % 2]>()
            .commit();
        let mask_dm: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) # 8
            ],
        > = mask_t.to_dm(&mut device.tdma);

        let mask_b16: DmTensor<
            bf16,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                1 # 8
            ],
        > = device
            .main
            .begin(mask_dm.view())
            .fetch::<m![1], m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) # 8
            ]>()
            .collect::<m![1], m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) # 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }) # 16
            ]>()
            .transpose::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> })
            ], m![1 # 16]>()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let mask_vrf: VrfTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                1 # 8
            ],
        > = device
            .sub
            .begin(mask_b16.view())
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> })
            ], m![1 # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> })
            ], m![1 # 8]>()
            .to_vrf();

        let logits: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block
            ],
        > = device
            .main
            .begin(q_dm.view())
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 16
            ], m![Head % 16]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 16
            ], m![Head % 16]>()
            .contract_outer::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 32,
                Block / 8
            ], m![Head % 32], _, _, _>(&k_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ]>()
            .contract_lane::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
            .vector_final()
            .commit_trim::<m![Block % 8]>()
            .commit();

        let max_red: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            BcastSl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                1 # 8
            ],
        > = device
            .main
            .begin(logits.view())
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 4
            ], m![Block % 4]>()
            .vector_intra_slice_reduce::<Block, m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<BcastSl<W, Heads, KvHeads, Block, Head, TOP_K>, m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ]>(InterSliceReduceOpF32::Max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: inter-slice max broadcasts the global row maximum across all `TopKBlocks` slices.
        let max_dm: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                1 # 8
            ],
        > = unsafe { max_red.reshape() };

        let max_vrf: VrfTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                1 # 8
            ],
        > = device
            .sub
            .begin(max_dm.view())
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 8]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 8]>()
            .to_vrf();

        device
            .main
            .begin(logits.view())
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 4
            ], m![Block % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, &max_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>()
            .vector_final()
            .cast::<bf16, m![Block % 8 # 16]>()
            .commit_trim::<m![Block % 8]>()
            .commit_view(all_probs.view_mut().tile::<
                m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })],
                1,
                m![
                    W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                        #{!} (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                    { Gp<Heads, KvHeads> },
                    Block
                ],
            >(t));

        let probs_view = all_probs.view().tile::<
            m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })],
            1,
            m![
                W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                    # (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block
            ],
        >(t);
        let eps_part = const { 1e-6f32 / TopKBlocks::<TOP_K, Block>::SIZE as f32 };
        let sum_dm: DmTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            OutSl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                1 # 8
            ],
        > = device
            .main
            .begin(probs_view)
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 16
            ], m![Block % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 8
            ], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 4
            ], m![Block % 4]>()
            .vector_intra_slice_reduce::<Block, m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps_part)
            .vector_inter_slice_reduce::<OutSl<W, Heads, KvHeads, Block, Head, TOP_K>, m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        device
            .main
            .begin(sum_dm.view())
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 8]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(all_inv_sum.view_mut().tile::<
                m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })],
                1,
                m![
                    W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                        #{!} (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                    { Gp<Heads, KvHeads> },
                    1 # 8
                ],
            >(t));
    }
    drop(k_trf);

    let v_once: DmTensor<
        bf16,
        Chips,
        m![1 # 2],
        m![1 # ({ Rpad<KvHeads, Block, TOP_K> }), KvHeads, { Tkb<TOP_K, Block> }],
        m![Block, Head],
    > = cache
        .v
        .view()
        .gather::<m![Pages], m![Block, KvHeads, Head]>()
        .by_byte_offsets(&row0_offsets)
        .to_dm(&mut device.tdma);
    let v_hbm: HbmTensor<bf16, Chips, m![{ Tkb<TOP_K, Block> }, Block, KvHeads, Head]> =
        v_once.to_hbm(&mut device.tdma);
    let v_dm: DmTensor<
        bf16,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![Block, Head],
    > = v_hbm.to_dm(&mut device.tdma);
    drop(v_hbm);
    let v_t: DmTensor<
        bf16,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![Head, Block],
    > = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Head / 8, Block], m![Head % 8 # 16]>()
        .collect::<m![Head / 8, Block], m![Head % 8 # 16]>()
        .transpose::<m![Head / 8, Block / 4, Head % 8], m![Block % 4 # 16]>()
        .commit_trim::<m![Block % 4]>()
        .commit();
    drop(v_dm);
    let v_trf: TrfTensor<
        bf16,
        Chips,
        Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
        Sl<W, Heads, KvHeads, Block, Head, TOP_K>,
        m![Head % 8],
        m![Head / 8, Block],
    > = device
        .sub
        .begin(v_t.view())
        .fetch::<m![Head % 8, Head / 8, Block / 16], m![Block % 16]>()
        .collect::<m![Head % 8, Head / 8, Block / 16], m![Block % 16]>()
        .to_trf();
    drop(v_t);

    for t in 0..tiles {
        let inv_vrf: VrfTensor<
            f32,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            OutSl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                1 # 8
            ],
        > = device
            .sub
            .begin(all_inv_sum.view().tile::<
                m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })],
                1,
                m![
                    W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                        # (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                    { Gp<Heads, KvHeads> },
                    1 # 8
                ],
            >(t))
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 8]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> }
            ], m![1 # 8]>()
            .to_vrf();

        let out_dm: DmTensor<
            bf16,
            Chips,
            Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
            OutSl<W, Heads, KvHeads, Block, Head, TOP_K>,
            m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head
            ],
        > = device
            .main
            .begin(all_probs.view().tile::<
                m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })],
                1,
                m![
                    W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                        # (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                    { Gp<Heads, KvHeads> },
                    Block
                ],
            >(t))
            .fetch::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 16
            ], m![Block % 16]>()
            .collect::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 16
            ], m![Block % 16]>()
            .contract_outer::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Block / 16,
                Head / 8
            ], m![Block % 16], _, _, _>(&v_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 8
            ]>()
            .contract_lane::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 8
            ], m![Head % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<OutSl<W, Heads, KvHeads, Block, Head, TOP_K>, m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 8
            ]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 8,
                Head % 8 / 4
            ], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
            .vector_widen_concat::<m![
                { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                { Gp<Heads, KvHeads> },
                Head / 8
            ], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();

        unsafe {
            out_dm.view().reshape::<
                Chips,
                Cl<W, Heads, KvHeads, Block, Head, TOP_K>,
                OutSl<W, Heads, KvHeads, Block, Head, TOP_K>,
                m![
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> } % ({ Tr<W, Heads, KvHeads, Block, Head, TOP_K> }),
                    { G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }),
                    Head
                ],
            >()
        }
        .to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_wave.view_mut().reshape::<Chips, m![
                    W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }),
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> },
                    KvHeads,
                    { G<Heads, KvHeads> },
                    Head
                ]>()
            }
            .tile::<
                m![W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })],
                1,
                m![
                    W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> }) = 1
                        #{!} (W / ({ Wt<W, Heads, KvHeads, Block, Head, TOP_K> })),
                    { Wt<W, Heads, KvHeads, Block, Head, TOP_K> },
                    KvHeads,
                    { G<Heads, KvHeads> },
                    Head
                ],
            >(t),
        );
    }
}

fn is_shared_wave_pages<W: AxisName, Block: AxisName, const TOP_K: usize, Chips: M + 'static>(
    device: &mut Device,
    idx_wave: HbmTensorView<'_, i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
) -> bool {
    if const { W::SIZE <= 1 } {
        return false;
    }
    type Tkb<const K: usize, Bk> = Symbol<TopKBlocks<K, Bk>>;
    let dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![W, { Tkb<TOP_K, Block> }]> =
        idx_wave.to_dm(&mut device.tdma);
    let max_b: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![{ Tkb<TOP_K, Block> }]> = device
        .main
        .begin(dm.view())
        .fetch::<m![{ Tkb<TOP_K, Block> } / 8, W], m![{ Tkb<TOP_K, Block> } % 8]>()
        .collect::<m![{ Tkb<TOP_K, Block> } / 8, W], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Tkb<TOP_K, Block> } / 8, W, { Tkb<TOP_K, Block> } % 8 / 4], m![{ Tkb<TOP_K, Block> } % 4]>()
        .vector_intra_slice_reduce::<W, m![{ Tkb<TOP_K, Block> } / 8, { Tkb<TOP_K, Block> } % 8 / 4], m![{ Tkb<TOP_K, Block> } % 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_concat::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Tkb<TOP_K, Block> } % 8]>()
        .commit();
    let min_b: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![{ Tkb<TOP_K, Block> }]> = device
        .main
        .begin(dm.view())
        .fetch::<m![{ Tkb<TOP_K, Block> } / 8, W], m![{ Tkb<TOP_K, Block> } % 8]>()
        .collect::<m![{ Tkb<TOP_K, Block> } / 8, W], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Tkb<TOP_K, Block> } / 8, W, { Tkb<TOP_K, Block> } % 8 / 4], m![{ Tkb<TOP_K, Block> } % 4]>()
        .vector_intra_slice_reduce::<W, m![{ Tkb<TOP_K, Block> } / 8, { Tkb<TOP_K, Block> } % 8 / 4], m![{ Tkb<TOP_K, Block> } % 4]>(IntraSliceReduceOpI32::Min)
        .vector_widen_concat::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Tkb<TOP_K, Block> } % 8]>()
        .commit();
    let min_vrf: VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], m![{ Tkb<TOP_K, Block> }]> = device
        .sub
        .begin(min_b.view())
        .fetch::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .collect::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chips, m![1 # 2], m![1 # 256], m![1 # 2]> = device
        .main
        .begin(max_b.view())
        .fetch::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .collect::<m![{ Tkb<TOP_K, Block> } / 8], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &min_vrf)
        .vector_narrow_split::<m![{ Tkb<TOP_K, Block> } / 4], m![{ Tkb<TOP_K, Block> } % 4]>()
        .vector_intra_slice_reduce::<TopKBlocks<TOP_K, Block>, m![1], m![1 # 4]>(
            IntraSliceReduceOpI32::Max,
        )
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

#[allow(clippy::too_many_arguments)]
fn gather_gqa_step_kv<
    Pages: AxisName,
    Block: AxisName,
    W: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    Chips: M + 'static,
>(
    device: &mut Device,
    pool: &HbmTensor<bf16, Chips, m![Pages, Block, KvHeads, Head]>,
    step_offsets: &HbmTensor<
        i32,
        Chips,
        m![
            W,
            { Symbol<TopKBlocks<TOP_K, Block>> } % ({ Symbol<GqaStepBlocks<W, KvHeads, Block, TOP_K>> })
        ],
    >,
    _shared: bool,
) -> GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Block, Head]> {
    pool.view()
        .gather::<m![Pages], m![Block, KvHeads, Head]>()
        .by_byte_offsets(step_offsets)
        .to_dm(&mut device.tdma)
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_scores<
    Pages: AxisName,
    Block: AxisName,
    W: AxisName,
    KvHeads: AxisName,
    Gp: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    MaskElem: M,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    q_trf: &GqaBlockTrf<Chips, W, KvHeads, Block, TOP_K, Gp, Head>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    step_offsets: &HbmTensor<
        i32,
        Chips,
        m![
            W,
            { Symbol<TopKBlocks<TOP_K, Block>> } % ({ Symbol<GqaStepBlocks<W, KvHeads, Block, TOP_K>> })
        ],
    >,
    step_mask: HbmTensorView<'_, f32, Chips, MaskElem>,
    shared: bool,
) -> (
    GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Gp, Block]>,
    GqaBlockDm<f32, Chips, W, KvHeads, Block, TOP_K, m![Gp, 1 # 8]>,
) {
    type Tkb<const K: usize, Bk> = Symbol<TopKBlocks<K, Bk>>;
    type Stb<W, Kv, Bk, const K: usize> = Symbol<GqaStepBlocks<W, Kv, Bk, K>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Sp<W, Kv> = Symbol<GqaSubPad<W, Kv>>;

    let k_dm: GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Block, Head]> =
        gather_gqa_step_kv::<Pages, Block, W, KvHeads, Head, TOP_K, Chips>(
            device,
            &cache.k,
            step_offsets,
            shared,
        );

    let mask_bc: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        m![
            W % ({ Wh<W> }),
            KvHeads,
            { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> }) # ({ Sp<W, KvHeads> })
        ],
        m![1 # 8],
    > = step_mask.to_dm(&mut device.tdma);
    // SAFETY: replicated scalar page mask broadcasts across all tokens in each page slice.
    let mask_dm: GqaBlockDm<f32, Chips, W, KvHeads, Block, TOP_K, m![1 # 8]> =
        unsafe { mask_bc.reshape() };
    let mask_vrf: GqaBlockVrf<f32, Chips, W, KvHeads, Block, TOP_K, m![1 # 8]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    let logits: GqaBlockDm<f32, Chips, W, KvHeads, Block, TOP_K, m![Block / 8, Gp, Block % 8]> =
        device
            .main
            .begin(k_dm.view())
            .fetch::<m![Block / 8, Block % 8, Head / 16], m![Head % 16]>()
            .collect::<m![Block / 8, Block % 8, Head / 16], m![Head % 16]>()
            .contract_outer::<m![Block / 8, Block % 8, Head / 32, Gp / 8], m![Head % 32], _, _, _>(
                q_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![Block / 8, Block % 8, Gp / 8]>()
            .contract_lane::<m![Block / 8, Block % 8, Gp / 8], m![Gp % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
            .vector_final()
            .transpose::<m![Block / 8, Gp / 8, Block % 8 / 2, Gp % 8], m![Block % 2 # 8]>()
            .commit_trim::<m![Block % 2]>()
            .commit();

    let max: GqaBlockDm<f32, Chips, W, KvHeads, Block, TOP_K, m![Gp, 1 # 8]> = if const {
        GqaStepBlocks::<W, KvHeads, Block, TOP_K>::SIZE > 1
    } {
        let reduced: DmTensor<
                f32,
                Chips,
                GqaCl<W>,
                m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp, 1 # 8],
            > = device
                .main
                .begin(logits.view())
                .fetch::<m![Gp, Block / 8], m![Block % 8]>()
                .collect::<m![Gp, Block / 8], m![Block % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
                .vector_intra_slice_reduce::<Block, m![Gp], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<
                    m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                    m![Gp],
                >(InterSliceReduceOpF32::Max)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        // SAFETY: inter-slice max leaves every step-block slice holding the step maximum.
        unsafe { reduced.reshape() }
    } else {
        device
            .main
            .begin(logits.view())
            .fetch::<m![Gp, Block / 8], m![Block % 8]>()
            .collect::<m![Gp, Block / 8], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
            .vector_intra_slice_reduce::<Block, m![Gp], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };

    let max_vrf = gqa_stat_vrf(device, &max);
    let probs: GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Gp, Block]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Gp, Block / 8], m![Block % 8]>()
        .collect::<m![Gp, Block / 8], m![Block % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, &max_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Gp, Block / 8], m![Block % 8]>()
        .vector_final()
        .cast::<bf16, m![Block % 8 # 16]>()
        .commit_trim::<m![Block % 8]>()
        .commit();

    (probs, max)
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_single<
    Pages: AxisName,
    Block: AxisName,
    W: AxisName,
    KvHeads: AxisName,
    Gp: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    MaskElem: M,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    q_trf: &GqaBlockTrf<Chips, W, KvHeads, Block, TOP_K, Gp, Head>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    step_offsets: &HbmTensor<
        i32,
        Chips,
        m![
            W,
            { Symbol<TopKBlocks<TOP_K, Block>> } % ({ Symbol<GqaStepBlocks<W, KvHeads, Block, TOP_K>> })
        ],
    >,
    step_mask: HbmTensorView<'_, f32, Chips, MaskElem>,
    shared: bool,
) -> GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Gp, Head]> {
    type Stb<W, Kv, Bk, const K: usize> = Symbol<GqaStepBlocks<W, Kv, Bk, K>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Sp<W, Kv> = Symbol<GqaSubPad<W, Kv>>;

    let (probs, _max) =
        attend_gqa_blocks_scores::<Pages, Block, W, KvHeads, Gp, Head, TOP_K, _, Chips>(
            device,
            scale,
            q_trf,
            cache,
            step_offsets,
            step_mask,
            shared,
        );

    let v_dm: GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Block, Head]> =
        gather_gqa_step_kv::<Pages, Block, W, KvHeads, Head, TOP_K, Chips>(
            device,
            &cache.v,
            step_offsets,
            shared,
        );

    let probs_trf: GqaBlockTrf<Chips, W, KvHeads, Block, TOP_K, Gp, Block> = device
        .sub
        .begin(probs.view())
        .fetch::<m![Gp % 8, Gp / 8, Block / 16], m![Block % 16]>()
        .collect::<m![Gp % 8, Gp / 8, Block / 16], m![Block % 16]>()
        .to_trf();

    if const { GqaStepBlocks::<W, KvHeads, Block, TOP_K>::SIZE > 1 } {
        let sum_dm: DmTensor<
            f32,
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
            m![Gp, 1 # 8],
        > = device
            .main
            .begin(probs.view())
            .fetch::<m![Gp, Block / 16], m![Block % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Gp, Block / 8], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
            .vector_intra_slice_reduce::<Block, m![Gp], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<
                m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let denom: VrfTensor<
            f32,
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
            m![Gp, 1 # 8],
        > = device
            .main
            .begin(sum_dm.view())
            .fetch::<m![Gp], m![1 # 8]>()
            .collect::<m![Gp], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .to_vrf(&mut device.sub);
        let reduced: DmTensor<
            bf16,
            Chips,
            GqaCl<W>,
            m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
            m![Gp, Head],
        > = device
            .main
            .begin(v_dm.view())
            .fetch::<m![Head / 32, Block], m![Head % 32]>()
            .collect::<m![Head / 32, Block, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, Block, Gp / 8], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32, Gp / 8]>()
            .contract_lane::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_inter_slice_reduce::<
                m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_div(&denom)
            .vector_widen_concat::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();
        // SAFETY: inter-slice add + divide leaves every slice holding the finalized output.
        unsafe { reduced.reshape() }
    } else {
        let denom: GqaBlockVrf<f32, Chips, W, KvHeads, Block, TOP_K, m![Gp, 1 # 8]> = device
            .main
            .begin(probs.view())
            .fetch::<m![Gp, Block / 16], m![Block % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Gp, Block / 8], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
            .vector_intra_slice_reduce::<Block, m![Gp], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .to_vrf(&mut device.sub);
        device
            .main
            .begin(v_dm.view())
            .fetch::<m![Head / 32, Block], m![Head % 32]>()
            .collect::<m![Head / 32, Block, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, Block, Gp / 8], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32, Gp / 8]>()
            .contract_lane::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_div(&denom)
            .vector_widen_concat::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit()
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_step<
    Pages: AxisName,
    Block: AxisName,
    W: AxisName,
    KvHeads: AxisName,
    Gp: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    q_trf: &GqaBlockTrf<Chips, W, KvHeads, Block, TOP_K, Gp, Head>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    offset_steps: DmTensorView<
        '_,
        i32,
        Chips,
        GqaCl<W>,
        m![1 # 256],
        m![
            W % ({ Symbol<GqaWaveHalf<W>> }),
            { Symbol<GqaSteps<W, KvHeads, Block, TOP_K>> },
            { Symbol<TopKBlocks<TOP_K, Block>> } % ({ Symbol<GqaStepBlocks<W, KvHeads, Block, TOP_K>> })
        ],
    >,
    mask_steps: HbmTensorView<
        '_,
        f32,
        Chips,
        m![
            W,
            { Symbol<GqaSteps<W, KvHeads, Block, TOP_K>> },
            { Symbol<TopKBlocks<TOP_K, Block>> } % ({ Symbol<GqaStepBlocks<W, KvHeads, Block, TOP_K>> })
        ],
    >,
    step: usize,
    shared: bool,
) -> GqaState<GqaCl<W>, GqaBlockSl<W, KvHeads, Block, TOP_K>, Gp, Head, Chips> {
    type Tkb<const K: usize, Bk> = Symbol<TopKBlocks<K, Bk>>;
    type Stb<W, Kv, Bk, const K: usize> = Symbol<GqaStepBlocks<W, Kv, Bk, K>>;
    type Sts<W, Kv, Bk, const K: usize> = Symbol<GqaSteps<W, Kv, Bk, K>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Sp<W, Kv> = Symbol<GqaSubPad<W, Kv>>;

    let mut step_offsets: HbmTensor<
        i32,
        Chips,
        m![W, { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })],
    > = HbmTensor::new();
    offset_steps
        .tile::<m![{ Sts<W, KvHeads, Block, TOP_K> }], 1, m![
            W % ({ Wh<W> }),
            { Sts<W, KvHeads, Block, TOP_K> } = 1 # ({ Sts<W, KvHeads, Block, TOP_K> }),
            { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })
        ]>(step)
        .to_hbm_view(&mut device.tdma, step_offsets.view_mut());
    let step_mask = mask_steps.tile::<m![{ Sts<W, KvHeads, Block, TOP_K> }], 1, m![
        W,
        { Sts<W, KvHeads, Block, TOP_K> } = 1 # ({ Sts<W, KvHeads, Block, TOP_K> }),
        { Tkb<TOP_K, Block> } % ({ Stb<W, KvHeads, Block, TOP_K> })
    ]>(step);

    let (probs, max) =
        attend_gqa_blocks_scores::<Pages, Block, W, KvHeads, Gp, Head, TOP_K, _, Chips>(
            device,
            scale,
            q_trf,
            cache,
            &step_offsets,
            step_mask,
            shared,
        );

    let v_dm: GqaBlockDm<bf16, Chips, W, KvHeads, Block, TOP_K, m![Block, Head]> =
        gather_gqa_step_kv::<Pages, Block, W, KvHeads, Head, TOP_K, Chips>(
            device,
            &cache.v,
            &step_offsets,
            shared,
        );

    let sum: GqaBlockDm<f32, Chips, W, KvHeads, Block, TOP_K, m![Gp, 1 # 8]> = if const {
        GqaStepBlocks::<W, KvHeads, Block, TOP_K>::SIZE > 1
    } {
        let reduced: DmTensor<
                f32,
                Chips,
                GqaCl<W>,
                m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp, 1 # 8],
            > = device
                .main
                .begin(probs.view())
                .fetch::<m![Gp, Block / 16], m![Block % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Gp, Block / 8], m![Block % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
                .vector_intra_slice_reduce::<Block, m![Gp], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<
                    m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                    m![Gp],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        // SAFETY: inter-slice add leaves every step-block slice holding the step denominator.
        unsafe { reduced.reshape() }
    } else {
        device
            .main
            .begin(probs.view())
            .fetch::<m![Gp, Block / 16], m![Block % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Gp, Block / 8], m![Block % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Gp, Block / 4], m![Block % 4]>()
            .vector_intra_slice_reduce::<Block, m![Gp], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };

    let probs_trf: GqaBlockTrf<Chips, W, KvHeads, Block, TOP_K, Gp, Block> = device
        .sub
        .begin(probs.view())
        .fetch::<m![Gp % 8, Gp / 8, Block / 16], m![Block % 16]>()
        .collect::<m![Gp % 8, Gp / 8, Block / 16], m![Block % 16]>()
        .to_trf();

    let num: GqaBlockDm<f32, Chips, W, KvHeads, Block, TOP_K, m![Gp, Head]> = if const {
        GqaStepBlocks::<W, KvHeads, Block, TOP_K>::SIZE > 1
    } {
        let reduced: DmTensor<
                f32,
                Chips,
                GqaCl<W>,
                m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                m![Gp, Head],
            > = device
                .main
                .begin(v_dm.view())
                .fetch::<m![Head / 32, Block], m![Head % 32]>()
                .collect::<m![Head / 32, Block, Head % 32 / 16], m![Head % 16]>()
                .contract_outer::<m![Head / 32, Block, Gp / 8], m![Head % 32], _, _, _>(&probs_trf)
                .contract_packet::<m![Head % 32]>()
                .contract_time::<m![Head / 32, Gp / 8]>()
                .contract_lane::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8], m![Head % 8]>(
                    LaneMode::Sequential,
                )
                .vector_init()
                .vector_inter_slice_reduce::<
                    m![W % ({ Wh<W> }), KvHeads, { Stb<W, KvHeads, Block, TOP_K> } # ({ Sp<W, KvHeads> })],
                    m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit();
        // SAFETY: inter-slice add leaves every step-block slice holding the step numerator.
        unsafe { reduced.reshape() }
    } else {
        device
            .main
            .begin(v_dm.view())
            .fetch::<m![Head / 32, Block], m![Head % 32]>()
            .collect::<m![Head / 32, Block, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, Block, Gp / 8], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32, Gp / 8]>()
            .contract_lane::<m![Head / 32, Gp / 8, Gp % 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit()
    };

    GqaState { num, sum, max }
}

#[derive(Clone, Debug)]
struct ShRowGroups<W, KvHeads, Block, const TOP_K: usize>(PhantomData<(W, KvHeads, Block)>);

impl<W: AxisName, KvHeads: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for ShRowGroups<W, KvHeads, Block, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaRowGroups");
    const SIZE: usize = {
        let tkb = TOP_K / Block::SIZE;
        let kv_tkb = KvHeads::SIZE * tkb;
        let wh = GqaWaveHalf::<W>::SIZE;
        if kv_tkb == 0 || kv_tkb > 256 || !256usize.is_multiple_of(kv_tkb) {
            1
        } else {
            let max_rg = 256 / kv_tkb;
            let mut rg = 1;
            while rg * 2 <= max_rg && wh.is_multiple_of(rg * 2) {
                rg *= 2;
            }
            rg
        }
    };
}

#[derive(Clone, Debug)]
struct ShLocalRows<W, KvHeads, Block, const TOP_K: usize>(PhantomData<(W, KvHeads, Block)>);

impl<W: AxisName, KvHeads: AxisName, Block: AxisName, const TOP_K: usize> AxisName
    for ShLocalRows<W, KvHeads, Block, TOP_K>
{
    const NAME: Ident = Ident::new("SharedGqaLocalRows");
    const SIZE: usize = {
        let rg = ShRowGroups::<W, KvHeads, Block, TOP_K>::SIZE;
        let wh = GqaWaveHalf::<W>::SIZE;
        if rg > 0 && wh.is_multiple_of(rg) {
            wh / rg
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct ShTkbBcast<const TOP_K: usize, Block>(PhantomData<Block>);

impl<const TOP_K: usize, Block: AxisName> AxisName for ShTkbBcast<TOP_K, Block> {
    const NAME: Ident = Ident::new("SharedGqaTkbBcast");
    const SIZE: usize = TOP_K / Block::SIZE;
}

struct CanSharedGqaBlocks<W, Heads, KvHeads, Block, Head, const TOP_K: usize>(
    PhantomData<(W, Heads, KvHeads, Block, Head)>,
);

impl<
    W: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Block: AxisName,
    Head: AxisName,
    const TOP_K: usize,
> CanSharedGqaBlocks<W, Heads, KvHeads, Block, Head, TOP_K>
{
    const VALUE: bool = {
        let tkb = TOP_K / Block::SIZE;
        let rg = ShRowGroups::<W, KvHeads, Block, TOP_K>::SIZE;
        let lr = ShLocalRows::<W, KvHeads, Block, TOP_K>::SIZE;
        let gp = GqaGroupsPad::<Heads, KvHeads>::SIZE;
        let wh = GqaWaveHalf::<W>::SIZE;
        W::SIZE >= 16
            && W::SIZE.is_multiple_of(2)
            && Block::SIZE >= 32
            && Block::SIZE.is_multiple_of(32)
            && tkb >= 8
            && tkb.is_multiple_of(8)
            && rg >= 2
            && rg.is_power_of_two()
            && wh.is_multiple_of(rg)
            && KvHeads::SIZE * tkb * rg == 256
            && lr * gp * Head::SIZE * 2 <= crate::specialize::TRF
            && lr * gp * Block::SIZE * 2 <= crate::specialize::TRF
    };
}

fn is_shared_page_table<W: AxisName, Tkb: AxisName, Chips: M + 'static>(
    device: &mut Device,
    idx_wave: HbmTensorView<'_, i32, Chips, m![W, Tkb]>,
) -> bool {
    let mut tab_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![W, Tkb]> = DmTensor::new();
    idx_wave.to_dm_view(&mut device.tdma, tab_dm.view_mut());
    let tab_hi: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Tkb]> = device
        .main
        .begin(tab_dm.view())
        .fetch::<m![Tkb / 8, W], m![Tkb % 8]>()
        .collect::<m![Tkb / 8, W], m![Tkb % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tkb / 8, W, Tkb % 8 / 4], m![Tkb % 4]>()
        .vector_intra_slice_reduce::<W, m![Tkb / 8, Tkb % 8 / 4], m![Tkb % 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_concat::<m![Tkb / 8], m![Tkb % 8]>()
        .vector_final()
        .commit_trim::<m![Tkb % 8]>()
        .commit();
    let tab_neg_lo: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Tkb]> = device
        .main
        .begin(tab_dm.view())
        .fetch::<m![Tkb / 8, W], m![Tkb % 8]>()
        .collect::<m![Tkb / 8, W], m![Tkb % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, -1)
        .vector_narrow_split::<m![Tkb / 8, W, Tkb % 8 / 4], m![Tkb % 4]>()
        .vector_intra_slice_reduce::<W, m![Tkb / 8, Tkb % 8 / 4], m![Tkb % 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_concat::<m![Tkb / 8], m![Tkb % 8]>()
        .vector_final()
        .commit_trim::<m![Tkb % 8]>()
        .commit();
    let tab_neg_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![Tkb]> = device
        .sub
        .begin(tab_neg_lo.view())
        .fetch::<m![Tkb / 8], m![Tkb % 8]>()
        .collect::<m![Tkb / 8], m![Tkb % 8]>()
        .to_vrf();
    let tab_span: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
        .main
        .begin(tab_hi.view())
        .fetch::<m![Tkb / 8], m![Tkb % 8]>()
        .collect::<m![Tkb / 8], m![Tkb % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &tab_neg_vrf)
        .vector_narrow_split::<m![Tkb / 4], m![Tkb % 4]>()
        .vector_intra_slice_reduce::<Tkb, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mut diff_hbm: Value<Chips> = HbmTensor::new();
    tab_span
        .view()
        .to_hbm_view(&mut device.tdma, diff_hbm.view_mut());
    diff_hbm.view().to_spm(&mut device.tdma) == 0
}

#[allow(clippy::too_many_arguments)]
fn attend_gqa_blocks_shared<
    Pages: AxisName,
    Block: AxisName,
    Heads: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    const TOP_K: usize,
    W: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    scale: f32,
    q_wave: HbmTensorView<'_, bf16, Chips, m![W, Heads, Head]>,
    cache: &PagedGqaBlocks<Pages, Block, KvHeads, Head, Chips>,
    idx_wave: HbmTensorView<'_, i32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    mask_wave: HbmTensorView<'_, f32, Chips, m![W, { Symbol<TopKBlocks<TOP_K, Block>> }]>,
    out_wave: HbmTensorViewMut<'_, bf16, Chips, m![W, Heads, Head]>,
) {
    type G<H, Kv> = Symbol<GqaGroups<H, Kv>>;
    type Gp<H, Kv> = Symbol<GqaGroupsPad<H, Kv>>;
    type Tkb<const K: usize, Bk> = Symbol<TopKBlocks<K, Bk>>;
    type TkbBc<const K: usize, Bk> = Symbol<ShTkbBcast<K, Bk>>;
    type Wh<W> = Symbol<GqaWaveHalf<W>>;
    type Lr<W, Kv, Bk, const K: usize> = Symbol<ShLocalRows<W, Kv, Bk, K>>;
    type SharedSl<W, Kv, Bk, const K: usize> =
        m![W % ({ Wh<W> }) / ({ Lr<W, Kv, Bk, K> }), Kv, { Tkb<K, Bk> }];
    type SharedBcastSl<W, Kv, Bk, const K: usize> =
        m![W % ({ Wh<W> }) / ({ Lr<W, Kv, Bk, K> }), Kv, { TkbBc<K, Bk> }];

    let page_bytes = const { (Block::SIZE * KvHeads::SIZE * Head::SIZE * bf16::BITS / 8) as i32 };
    let row0_idx_dm: DmTensor<
        i32,
        Chips,
        Cluster,
        m![{ Tkb<TOP_K, Block> } / 8 # 256],
        m![{ Tkb<TOP_K, Block> } % 8],
    > = idx_wave
        .tile::<m![W], 1, m![W = 1 # W, { Tkb<TOP_K, Block> }]>(0)
        .to_dm(&mut device.tdma);
    let row0_off_dm: DmTensor<
        i32,
        Chips,
        Cluster,
        m![{ Tkb<TOP_K, Block> } / 8 # 256],
        m![{ Tkb<TOP_K, Block> } % 8],
    > = device
        .main
        .begin(row0_idx_dm.view())
        .fetch::<m![1], m![{ Tkb<TOP_K, Block> } % 8]>()
        .collect::<m![1], m![{ Tkb<TOP_K, Block> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, page_bytes)
        .vector_final()
        .commit_trim::<m![{ Tkb<TOP_K, Block> } % 8]>()
        .commit();
    let row0_offsets: HbmTensor<i32, Chips, m![{ Tkb<TOP_K, Block> }]> =
        row0_off_dm.to_hbm(&mut device.tdma);

    let gather_shared = |dev: &mut Device,
                         src: HbmTensorView<'_, bf16, Chips, m![Pages, Block, KvHeads, Head]>|
     -> DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![Block, Head],
    > {
        let bc: DmTensor<
            bf16,
            Chips,
            m![2],
            m![256 / KvHeads / ({ Tkb<TOP_K, Block> }), KvHeads, { Tkb<TOP_K, Block> }],
            m![Block, Head],
        > = src
            .gather::<m![Pages], m![Block, KvHeads, Head]>()
            .by_byte_offsets(&row0_offsets)
            .to_dm(&mut dev.tdma);
        // SAFETY: multicast cluster factor `2` and slice broadcast `Rg` match `GqaCl` and `SharedSl`.
        unsafe { bc.reshape() }
    };

    let k_dm = gather_shared(device, cache.k.view());

    // SAFETY: `Heads == KvHeads * GqaGroups` in contiguous head order.
    let q_grouped =
        unsafe { q_wave.reshape::<Chips, m![W, KvHeads, { G<Heads, KvHeads> }, Head]>() };
    let mut q_bc: DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedBcastSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Head],
    > = DmTensor::new();
    if const { GqaGroups::<Heads, KvHeads>::SIZE < GqaGroupsPad::<Heads, KvHeads>::SIZE } {
        q_bc.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    }
    q_grouped.to_dm_view(&mut device.tdma, unsafe {
        q_bc.view_mut().reshape::<
            Chips,
            GqaCl<W>,
            SharedBcastSl<W, KvHeads, Block, TOP_K>,
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }), Head],
        >()
    });
    // SAFETY: queries replicated across `ShTkbBcast` match `SharedSl` slice-for-slice.
    let q_dm: DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Head],
    > = unsafe { q_bc.reshape() };
    let q_trf: TrfTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![{ Gp<Heads, KvHeads> } % 8],
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Head],
    > = device
        .sub
        .begin(q_dm.view())
        .fetch::<
            m![{ Gp<Heads, KvHeads> } % 8, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Head / 16],
            m![Head % 16],
        >()
        .collect::<
            m![{ Gp<Heads, KvHeads> } % 8, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Head / 16],
            m![Head % 16],
        >()
        .to_trf();

    // SAFETY: `W == (W / Wh) * (Wh / Lr) * Lr` in contiguous row order; expanding each scalar mask
    // to `1 # 8` (32 B) lets a single aligned DM->DM scatter populate all `Tkb` slices.
    let mask_split = unsafe {
        mask_wave.reshape::<Chips, m![
            W / ({ Wh<W> }),
            W % ({ Wh<W> }) / ({ Lr<W, KvHeads, Block, TOP_K> }),
            W % ({ Lr<W, KvHeads, Block, TOP_K> }),
            { Tkb<TOP_K, Block> }
        ]>()
    };
    let mask_in: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        m![
            W % ({ Wh<W> }) / ({ Lr<W, KvHeads, Block, TOP_K> }),
            KvHeads,
            1 # ({ Tkb<TOP_K, Block> })
        ],
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Tkb<TOP_K, Block> }],
    > = mask_split.to_dm(&mut device.tdma);
    let mask_exp: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        m![
            W % ({ Wh<W> }) / ({ Lr<W, KvHeads, Block, TOP_K> }),
            KvHeads,
            1 # ({ Tkb<TOP_K, Block> })
        ],
        m![
            W % ({ Lr<W, KvHeads, Block, TOP_K> }),
            { Tkb<TOP_K, Block> },
            1 # 8
        ],
    > = device
        .main
        .begin(mask_in.view())
        .fetch::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Tkb<TOP_K, Block> } / 8],
            m![{ Tkb<TOP_K, Block> } % 8],
        >()
        .collect::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Tkb<TOP_K, Block> } / 8],
            m![{ Tkb<TOP_K, Block> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<
            m![
                W % ({ Lr<W, KvHeads, Block, TOP_K> }),
                { Tkb<TOP_K, Block> } / 8,
                { Tkb<TOP_K, Block> } % 8
            ],
            m![1 # 8],
        >()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mask_dm: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), 1 # 8],
    > = mask_exp.to_dm(&mut device.tdma);
    let mask_vrf: VrfTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), 1 # 8],
    > = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> })], m![1 # 8]>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> })], m![1 # 8]>()
        .to_vrf();

    let logits: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![Block, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }],
    > = device
        .main
        .begin(k_dm.view())
        .fetch::<m![Block / 8, Block % 8, Head / 16], m![Head % 16]>()
        .collect::<m![Block / 8, Block % 8, Head / 16], m![Head % 16]>()
        .contract_outer::<
            m![Block / 8, Block % 8, Head / 32, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8],
            m![Head % 32],
            _,
            _,
            _,
        >(&q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<
            m![Block / 8, Block % 8, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8],
        >()
        .contract_lane::<
            m![Block / 8, Block % 8, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8],
            m![{ Gp<Heads, KvHeads> } % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_scale(scale)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        .vector_final()
        .commit_trim::<m![{ Gp<Heads, KvHeads> } % 8]>()
        .commit();

    let max_reduced: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedBcastSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }],
    > = device
        .main
        .begin(logits.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block], m![{ Gp<Heads, KvHeads> } % 8]>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block], m![{ Gp<Heads, KvHeads> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block, { Gp<Heads, KvHeads> } % 8 / 4],
            m![{ Gp<Heads, KvHeads> } % 4],
        >()
        .vector_intra_slice_reduce::<
            Block,
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, { Gp<Heads, KvHeads> } % 8 / 4],
            m![{ Gp<Heads, KvHeads> } % 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_concat::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8],
            m![{ Gp<Heads, KvHeads> } % 8],
        >()
        .vector_inter_slice_reduce::<
            SharedBcastSl<W, KvHeads, Block, TOP_K>,
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8],
        >(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![{ Gp<Heads, KvHeads> } % 8]>()
        .commit();
    // SAFETY: inter-slice max replicated the global row-head max across every `Tkb` slice.
    let max_dm: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }],
    > = unsafe { max_reduced.reshape() };
    let max_vrf: VrfTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }],
    > = device
        .sub
        .begin(max_dm.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8], m![{ Gp<Heads, KvHeads> } % 8]>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8], m![{ Gp<Heads, KvHeads> } % 8]>()
        .to_vrf();

    let probs_f32: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), Block / 8, { Gp<Heads, KvHeads> }, Block % 8],
    > = device
        .main
        .begin(logits.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 8, Block % 8], m![{ Gp<Heads, KvHeads> } % 8]>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 8, Block % 8], m![{ Gp<Heads, KvHeads> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 8, Block % 8, { Gp<Heads, KvHeads> } % 8 / 4],
            m![{ Gp<Heads, KvHeads> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(ABSENT_GUARD, &max_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 8, Block % 8],
            m![{ Gp<Heads, KvHeads> } % 8],
        >()
        .vector_final()
        .transpose::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 8, Block % 8 / 2, { Gp<Heads, KvHeads> } % 8],
            m![Block % 2 # 8],
        >()
        .commit_trim::<m![Block % 2]>()
        .commit();

    let probs: DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Block],
    > = device
        .main
        .begin(probs_f32.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Block / 8], m![Block % 8]>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Block / 8], m![Block % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Block % 8 # 16]>()
        .commit_trim::<m![Block % 8]>()
        .commit();

    let v_dm = gather_shared(device, cache.v.view());

    let probs_trf: TrfTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedSl<W, KvHeads, Block, TOP_K>,
        m![{ Gp<Heads, KvHeads> } % 8],
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<
            m![{ Gp<Heads, KvHeads> } % 8, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 16],
            m![Block % 16],
        >()
        .collect::<
            m![{ Gp<Heads, KvHeads> } % 8, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, Block / 16],
            m![Block % 16],
        >()
        .to_trf();

    let sum_dm: DmTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedBcastSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, 1 # 8],
    > = device
        .main
        .begin(probs.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Block / 16], m![Block % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Block / 8], m![Block % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Block / 4],
            m![Block % 4],
        >()
        .vector_intra_slice_reduce::<
            Block,
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<
            SharedBcastSl<W, KvHeads, Block, TOP_K>,
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }],
        >(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let denom: VrfTensor<
        f32,
        Chips,
        GqaCl<W>,
        SharedBcastSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, 1 # 8],
    > = device
        .main
        .begin(sum_dm.view())
        .fetch::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }], m![1 # 8]>()
        .collect::<m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
        .vector_final()
        .to_vrf(&mut device.sub);

    let attended: DmTensor<
        bf16,
        Chips,
        GqaCl<W>,
        SharedBcastSl<W, KvHeads, Block, TOP_K>,
        m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> }, Head],
    > = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Head / 32, Block], m![Head % 32]>()
        .collect::<m![Head / 32, Block, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<
            m![Head / 32, Block, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8],
            m![Head % 32],
            _,
            _,
            _,
        >(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8]>()
        .contract_lane::<
            m![Head / 32, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, { Gp<Heads, KvHeads> } % 8, Head % 32 / 8],
            m![Head % 8],
        >(LaneMode::Sequential)
        .vector_init()
        .vector_inter_slice_reduce::<
            SharedBcastSl<W, KvHeads, Block, TOP_K>,
            m![Head / 32, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, { Gp<Heads, KvHeads> } % 8, Head % 32 / 8],
        >(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Head / 32, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, { Gp<Heads, KvHeads> } % 8, Head % 32 / 4],
            m![Head % 4],
        >()
        .vector_fp_div(&denom)
        .vector_widen_concat::<
            m![Head / 32, W % ({ Lr<W, KvHeads, Block, TOP_K> }), { Gp<Heads, KvHeads> } / 8, { Gp<Heads, KvHeads> } % 8, Head % 32 / 8],
            m![Head % 8],
        >()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();

    // SAFETY: slice 0 of `ShTkbBcast` holds the finalized output; `Heads == KvHeads * GqaGroups`.
    let out_grouped =
        unsafe { out_wave.reshape::<Chips, m![W, KvHeads, { G<Heads, KvHeads> }, Head]>() };
    let first_tkb = attended
        .view()
        .slice_tile::<m![{ TkbBc<TOP_K, Block> }], 1, m![
            W % ({ Wh<W> }) / ({ Lr<W, KvHeads, Block, TOP_K> }),
            KvHeads,
            { TkbBc<TOP_K, Block> } = 1 # ({ TkbBc<TOP_K, Block> })
        ]>(0);
    unsafe {
        first_tkb.reshape::<
            Chips,
            GqaCl<W>,
            m![
                W % ({ Wh<W> }) / ({ Lr<W, KvHeads, Block, TOP_K> }),
                KvHeads,
                1 # ({ TkbBc<TOP_K, Block> })
            ],
            m![W % ({ Lr<W, KvHeads, Block, TOP_K> }), { G<Heads, KvHeads> } # ({ Gp<Heads, KvHeads> }), Head],
        >()
    }
    .to_hbm_view(&mut device.tdma, out_grouped);
}

#[cfg(test)]
mod tests {
    use super::{SparseAttendMap, SparseLatentAttend, context};
    use crate::tensor::parallel::Chip;
    use crate::tensor::scalar::F32;
    use furiosa_opt_core::{Context, Transfer, fits_sram, is_legal_convert, is_legal_mapping};
    use furiosa_opt_std::prelude::*;

    struct RefState {
        num: Vec<f64>,
        sum: f64,
        max: f64,
    }

    fn attend_chunk_ref(
        scale: f64,
        q_lat: &[f64],
        q_rot: &[f64],
        latent: &[Vec<f64>],
        rotary: &[Vec<f64>],
        indices: &[usize],
        mask: &[f64],
    ) -> RefState {
        let logits: Vec<f64> = indices
            .iter()
            .zip(mask.iter())
            .map(|(&idx, &bias)| {
                if bias.is_infinite() && bias.is_sign_negative() {
                    return f64::NEG_INFINITY;
                }
                let dl: f64 = q_lat
                    .iter()
                    .zip(latent[idx].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let dr: f64 = q_rot
                    .iter()
                    .zip(rotary[idx].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                scale * (dl + dr) + bias
            })
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        let mut num = vec![0.0f64; q_lat.len()];
        for (&idx, &logit) in indices.iter().zip(logits.iter()) {
            let p = if logit == f64::NEG_INFINITY {
                0.0
            } else {
                (logit - max).exp()
            };
            sum += p;
            for (dst, &val) in num.iter_mut().zip(latent[idx].iter()) {
                *dst += p * val;
            }
        }
        RefState { num, sum, max }
    }

    fn merge_ref(prev: &RefState, next: &RefState) -> RefState {
        let max = prev.max.max(next.max);
        let alpha = if prev.max == f64::NEG_INFINITY {
            0.0
        } else {
            (prev.max - max).exp()
        };
        let beta = if next.max == f64::NEG_INFINITY {
            0.0
        } else {
            (next.max - max).exp()
        };
        let sum = alpha * prev.sum + beta * next.sum;
        let num = prev
            .num
            .iter()
            .zip(next.num.iter())
            .map(|(&a, &b)| alpha * a + beta * b)
            .collect();
        RefState { num, sum, max }
    }

    fn finish_ref(state: &RefState) -> Vec<f64> {
        let denom = state.sum.max(1e-6);
        state.num.iter().map(|&v| v / denom).collect()
    }

    /// Merging local sliding window and sparse Top-K compressed chunks equals exact single-pass attention.
    #[test]
    fn online_merge_matches_exact_concatenated_attention() {
        let latent = vec![
            vec![0.4, -0.3, 0.2, 0.8],
            vec![-0.5, 0.7, 0.1, -0.2],
            vec![0.9, 0.1, -0.6, 0.3],
            vec![-0.2, -0.8, 0.5, 0.4],
            vec![0.3, 0.6, -0.4, -0.7],
            vec![0.1, -0.1, 0.9, 0.5],
        ];
        let rotary = vec![
            vec![0.5, -0.5],
            vec![-0.4, 0.6],
            vec![0.8, 0.2],
            vec![-0.7, -0.3],
            vec![0.2, 0.9],
            vec![-0.1, 0.4],
        ];
        let q_lat = vec![0.6, -0.4, 0.5, 0.2];
        let q_rot = vec![0.7, -0.2];
        let scale = 1.0 / ((latent[0].len() + rotary[0].len()) as f64).sqrt();

        let win_idx = [4, 5, 0, 0];
        let win_mask = [0.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let sparse_idx = [0, 2, 3, 0];
        let sparse_mask = [0.0, 0.0, 0.0, f64::NEG_INFINITY];

        let local = attend_chunk_ref(scale, &q_lat, &q_rot, &latent, &rotary, &win_idx, &win_mask);
        let distant = attend_chunk_ref(
            scale,
            &q_lat,
            &q_rot,
            &latent,
            &rotary,
            &sparse_idx,
            &sparse_mask,
        );
        let merged = finish_ref(&merge_ref(&local, &distant));

        let mut all_idx = Vec::new();
        all_idx.extend_from_slice(&win_idx);
        all_idx.extend_from_slice(&sparse_idx);
        let mut all_mask = Vec::new();
        all_mask.extend_from_slice(&win_mask);
        all_mask.extend_from_slice(&sparse_mask);
        let exact = finish_ref(&attend_chunk_ref(
            scale, &q_lat, &q_rot, &latent, &rotary, &all_idx, &all_mask,
        ));

        for (got, want) in merged.iter().zip(exact.iter()) {
            assert!(
                (got - want).abs() < 1e-12,
                "online merge diverged: got={got}, want={want}"
            );
        }
    }

    /// All-masked distant or local chunks merge without NaN and return zero when every entry is masked.
    #[test]
    fn online_merge_handles_all_masked_chunks() {
        let latent = vec![vec![1.0, -2.0, 3.0, -4.0]];
        let rotary = vec![vec![0.5, 0.5]];
        let q_lat = vec![0.2, 0.3, -0.1, 0.4];
        let q_rot = vec![0.1, -0.2];
        let masked = attend_chunk_ref(
            0.5,
            &q_lat,
            &q_rot,
            &latent,
            &rotary,
            &[0, 0],
            &[f64::NEG_INFINITY, f64::NEG_INFINITY],
        );
        let visible = attend_chunk_ref(0.5, &q_lat, &q_rot, &latent, &rotary, &[0], &[0.0]);
        assert_eq!(finish_ref(&merge_ref(&masked, &masked)), vec![0.0; 4]);
        let got = finish_ref(&merge_ref(&masked, &visible));
        for (a, b) in got.iter().zip(latent[0].iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    /// `SparseAttendMap`, `context`, and default scale construction satisfy core invariants.
    #[test]
    fn mapping_and_default_scale_are_valid() {
        axes![R = 32, H = 8, L = 64];
        type Map1 = SparseAttendMap<R, H, L, Chip>;
        type Map4 = SparseAttendMap<R, H, L, m![4]>;
        const SCALE: usize = 0.125f32.to_bits() as usize;
        let leaf = SparseLatentAttend::<(), (), (), 16, F32<SCALE>>::default();
        assert_eq!(f32::from(leaf.scale), 0.125);
        assert!(is_legal_mapping::<Map1>());
        assert!(fits_sram::<bf16, Map1>());
        assert!(fits_sram::<bf16, Map4>());
        assert!(is_legal_convert::<Map1, Map4>(Transfer::Pdma));
        assert!(!is_legal_convert::<Map1, Map4>(Transfer::Tdma));
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    #[device(chip = 1)]
    fn run_shared_gqa<
        Rows: AxisName,
        Pages: AxisName,
        Block: AxisName,
        Heads: AxisName,
        KvHeads: AxisName,
        Head: AxisName,
        Rotary: AxisName,
        const TOP_K: usize,
        const SCALE: usize,
    >(
        device: &mut Device,
        op: &SparseLatentAttend<Heads, Head, Rotary, TOP_K, F32<SCALE>>,
        query: &HbmTensor<bf16, Chip, m![Rows, Heads, Head]>,
        cache: &super::PagedGqaBlocks<Pages, Block, KvHeads, Head, Chip>,
        selection: &super::super::index::BlockSelection<Rows, TOP_K, Block, Chip>,
        live: &crate::tensor::scalar::Value<Chip>,
    ) -> HbmTensor<bf16, Chip, m![Rows, Heads, Head]> {
        crate::Module::forward(op, device, (), &mut (), (query, cache, selection, live))
    }

    /// Shared-KV block-paged GQA fast path matches exact FP64 attention and produces zero NaN
    /// across varying queries, shuffled page indices, and per-row `-inf` masks.
    #[tokio::test(flavor = "current_thread")]
    async fn shared_kv_gqa_blocks_matches_exact_reference() {
        use super::super::index::{BlockSelection, TopKBlocks};
        use super::{CanSharedGqaBlocks, PagedGqaBlocks};
        use crate::tensor::scalar::Value;
        use crate::tests::DEVICE;
        use furiosa_opt_std::runtime::launch;

        axes![
            ShRows = 64,
            ShPages = 40,
            ShBlock = 64,
            ShHeads = 8,
            ShKvHeads = 1,
            ShHead = 256,
            ShRot = 64
        ];
        const TOP_K: usize = 2048;
        const SCALE_BITS: usize = 0.0625_f32.to_bits() as usize;
        const {
            assert!(
                CanSharedGqaBlocks::<ShRows, ShHeads, ShKvHeads, ShBlock, ShHead, TOP_K>::VALUE
            );
        }

        let tkb = TOP_K / ShBlock::SIZE;
        let q_vec: Vec<bf16> = (0..ShRows::SIZE * ShHeads::SIZE * ShHead::SIZE)
            .map(|i| bf16::from_f32((((i * 17 + 3) % 19) as f32 - 9.0) * 0.05))
            .collect();
        let k_vec: Vec<bf16> = (0..ShPages::SIZE * ShBlock::SIZE * ShKvHeads::SIZE * ShHead::SIZE)
            .map(|i| bf16::from_f32((((i * 13 + 7) % 23) as f32 - 11.0) * 0.04))
            .collect();
        let v_vec: Vec<bf16> = (0..ShPages::SIZE * ShBlock::SIZE * ShKvHeads::SIZE * ShHead::SIZE)
            .map(|i| bf16::from_f32((((i * 29 + 5) % 17) as f32 - 8.0) * 0.06))
            .collect();
        let shared_pages: Vec<i32> = (0..tkb)
            .map(|p| ((p * 7 + 3) % ShPages::SIZE) as i32)
            .collect();
        let mut pages_vec = Vec::with_capacity(ShRows::SIZE * tkb);
        let mut mask_vec = Vec::with_capacity(ShRows::SIZE * tkb);
        for r in 0..ShRows::SIZE {
            for (p_idx, &pg) in shared_pages.iter().enumerate() {
                pages_vec.push(pg);
                let visible_pages = (r % 8) + 1;
                mask_vec.push(if p_idx < visible_pages {
                    0.0_f32
                } else {
                    f32::NEG_INFINITY
                });
            }
        }

        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(run_shared_gqa.topology());
        let q = HostTensor::<bf16, m![1, ShRows, ShHeads, ShHead]>::from_vec(q_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let k =
            HostTensor::<bf16, m![1, ShPages, ShBlock, ShKvHeads, ShHead]>::from_vec(k_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let v =
            HostTensor::<bf16, m![1, ShPages, ShBlock, ShKvHeads, ShHead]>::from_vec(v_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let pages =
            HostTensor::<i32, m![1, ShRows, { Symbol<TopKBlocks<TOP_K, ShBlock>> }]>::from_vec(
                pages_vec.clone(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mask =
            HostTensor::<f32, m![1, ShRows, { Symbol<TopKBlocks<TOP_K, ShBlock>> }]>::from_vec(
                mask_vec.clone(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let live: Value<Chip> = HostTensor::<i32, m![1, 1]>::from_vec(vec![ShRows::SIZE as i32])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let op = SparseLatentAttend::<ShHeads, ShHead, ShRot, TOP_K, F32<SCALE_BITS>>::default();
        let cache: PagedGqaBlocks<ShPages, ShBlock, ShKvHeads, ShHead, Chip> =
            PagedGqaBlocks { k, v };
        let sel: BlockSelection<ShRows, TOP_K, ShBlock, Chip> = BlockSelection { pages, mask };
        let out: HbmTensor<bf16, Chip, m![ShRows, ShHeads, ShHead]> =
            launch(run_shared_gqa, (&mut device, &op, &q, &cache, &sel, &live))
                .await
                .unwrap();
        let got = out
            .to_host::<m![1, ShRows, ShHeads, ShHead]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let scale = f32::from_bits(SCALE_BITS as u32) as f64;
        let mut max_err = 0.0_f64;
        for r in [0, 1, 7, 31, 32, 35, 63] {
            for h in 0..ShHeads::SIZE {
                let q_base = (r * ShHeads::SIZE + h) * ShHead::SIZE;
                let mut scores = Vec::with_capacity(TOP_K);
                let mut max_s = f64::NEG_INFINITY;
                for p_idx in 0..tkb {
                    let m = mask_vec[r * tkb + p_idx] as f64;
                    let pg = shared_pages[p_idx] as usize;
                    for t in 0..ShBlock::SIZE {
                        if m.is_infinite() && m.is_sign_negative() {
                            scores.push(f64::NEG_INFINITY);
                            continue;
                        }
                        let kv_base = (pg * ShBlock::SIZE + t) * ShHead::SIZE;
                        let mut dot = 0.0_f64;
                        for d in 0..ShHead::SIZE {
                            dot += (q_vec[q_base + d].to_f32() as f64)
                                * (k_vec[kv_base + d].to_f32() as f64);
                        }
                        let s = dot * scale + m;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                }
                let mut sum = 0.0_f64;
                let mut num = vec![0.0_f64; ShHead::SIZE];
                for p_idx in 0..tkb {
                    let pg = shared_pages[p_idx] as usize;
                    for t in 0..ShBlock::SIZE {
                        let s = scores[p_idx * ShBlock::SIZE + t];
                        let w = if s == f64::NEG_INFINITY {
                            0.0
                        } else {
                            (s - max_s).exp()
                        };
                        sum += w;
                        let kv_base = (pg * ShBlock::SIZE + t) * ShHead::SIZE;
                        for d in 0..ShHead::SIZE {
                            num[d] += w * (v_vec[kv_base + d].to_f32() as f64);
                        }
                    }
                }
                let denom = sum.max(1e-6);
                for d in 0..ShHead::SIZE {
                    let got_v = got[q_base + d].to_f32();
                    assert!(got_v.is_finite(), "non-finite at r={r} h={h} d={d}");
                    let err = (got_v as f64 - num[d] / denom).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
        assert!(
            max_err < 2e-2,
            "shared-KV GQA blocks max_err={max_err} exceeded 2e-2"
        );
    }

    #[device(chip = 1)]
    fn run_r512_handshake<
        Rows: AxisName,
        Pages: AxisName,
        Block: AxisName,
        IdxHeads: AxisName,
        IdxDim: AxisName,
        const TOP_K: usize,
    >(
        device: &mut Device,
        select: &super::super::index::IndexSelect<TOP_K, IdxHeads, IdxDim>,
        iq: &super::super::index::IndexQuery<Rows, IdxHeads, IdxDim, Chip>,
        ik: &super::super::index::PagedKeyBlocks<Pages, Block, IdxDim, Chip>,
        it: &super::super::index::BlockIndexTable<Rows, Pages, Chip>,
        live: &crate::tensor::scalar::Value<Chip>,
    ) -> HbmTensor<i32, Chip, m![Rows / 64]> {
        use super::super::index::TopKBlocks;
        use furiosa_opt_core::{Context, Method, Module, Quant, Transfer};
        axes![Wave64 = 64];
        let sel = select.forward(
            device,
            Method::<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>,
            &mut (),
            (iq, ik, it, live),
        );
        let mut flags: HbmTensor<i32, Chip, m![Rows / 64]> = HbmTensor::new();
        for wave in 0..(Rows::SIZE / 64) {
            let mut idx_buf: HbmTensor<
                i32,
                Chip,
                m![Wave64, { Symbol<TopKBlocks<TOP_K, Block>> }],
            > = HbmTensor::new();
            unsafe {
                sel.pages
                    .view()
                    .reshape::<Chip, m![Rows / 64, Wave64, { Symbol<TopKBlocks<TOP_K, Block>> }]>()
            }
            .tile::<m![Rows / 64], 1, m![
                Rows / 64 = 1 # (Rows / 64),
                Wave64,
                { Symbol<TopKBlocks<TOP_K, Block>> }
            ]>(wave)
            .to_hbm_view(&mut device.tdma, idx_buf.view_mut());
            let shared = super::is_shared_page_table::<Wave64, TopKBlocks<TOP_K, Block>, Chip>(
                device,
                idx_buf.view(),
            );
            let val: i32 = if shared { 1 } else { 0 };
            let mut flag_dm: DmTensor<i32, Chip, super::Cluster, m![1 # 256], m![1 # 8]> =
                DmTensor::new();
            flag_dm.view_mut().memset(val, &mut device.sub);
            flag_dm.view().to_hbm_view(
                &mut device.tdma,
                flags
                    .view_mut()
                    .tile::<m![Rows / 64], 1, m![Rows / 64 = 1 #{!} (Rows / 64)]>(wave),
            );
        }
        flags
    }

    /// `IndexSelect -> is_shared_page_table` reports shared page tables on all 8 waves at R=512.
    #[tokio::test(flavor = "current_thread")]
    async fn r512_index_select_shared_page_handshake() {
        use super::super::index::{BlockIndexTable, IndexQuery, IndexSelect, PagedKeyBlocks};
        use crate::tensor::scalar::Value;
        use crate::tests::DEVICE;
        use furiosa_opt_std::runtime::launch;

        axes![R512 = 512, P64 = 64, B64 = 64, Ih = 4, Id = 128];
        const TOP_K: usize = 2048;

        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(run_r512_handshake.topology());
        let queries =
            HostTensor::<bf16, m![1, R512, Ih, Id]>::from_vec(vec![
                bf16::from_f32(0.125);
                R512::SIZE * Ih::SIZE * Id::SIZE
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let weights =
            HostTensor::<f32, m![1, R512, Ih]>::from_vec(vec![0.25; R512::SIZE * Ih::SIZE])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let blocks =
            HostTensor::<bf16, m![1, P64, B64, Id]>::from_vec(vec![
                bf16::from_f32(0.125);
                P64::SIZE * B64::SIZE * Id::SIZE
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut pages_vec = Vec::with_capacity(R512::SIZE * P64::SIZE);
        for _ in 0..R512::SIZE {
            for p in 0..P64::SIZE {
                pages_vec.push(p as i32);
            }
        }
        let pages = HostTensor::<i32, m![1, R512, P64]>::from_vec(pages_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let positions = HostTensor::<i32, m![1, P64]>::from_vec(0..P64::SIZE as i32)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let lengths = HostTensor::<i32, m![1, R512]>::from_vec(vec![P64::SIZE as i32; R512::SIZE])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let live: Value<Chip> = HostTensor::<i32, m![1, 1]>::from_vec(vec![R512::SIZE as i32])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let select = IndexSelect::<TOP_K, Ih, Id>::new();
        let iq: IndexQuery<R512, Ih, Id, Chip> = IndexQuery { queries, weights };
        let ik: PagedKeyBlocks<P64, B64, Id, Chip> = PagedKeyBlocks { blocks };
        let it: BlockIndexTable<R512, P64, Chip> = BlockIndexTable {
            pages,
            positions,
            lengths,
        };
        let out = launch(
            run_r512_handshake,
            (&mut device, &select, &iq, &ik, &it, &live),
        )
        .await
        .unwrap();
        let flags = out
            .to_host::<m![1, R512 / 64]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(
            flags,
            vec![1; 8],
            "expected shared page table on all 8 waves"
        );
    }
}
