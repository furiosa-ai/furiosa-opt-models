//! Stacked-weight batched SwiGLU mixture-of-experts leaf with DM-resident fusion and FP8 E4M3 weights.
//!
//! - Compacts active tokens per expert across slices in parallel, loads each active expert's packed
//!   FP8 weights once for all its waves, gathers activations directly into `gate_up`'s slice layout,
//!   fuses `gate_up -> SwiGlu -> down` in DM with on-chip switch broadcast, and scatters 256-B bursts.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::load::Load;
use crate::ops::linear::kernel::Rounded;
use crate::ops::routing::Routes;
use crate::ops::swiglu::Term;
use crate::ops::vector::Silu as _;
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

axes![RowChunk = 64, CombineRows = 32, FeatureParts = 16];

#[derive(Clone, Debug)]
struct RowChunks<R>(PhantomData<R>);

impl<R: AxisName> AxisName for RowChunks<R> {
    const NAME: Ident = Ident::new("RowChunks");
    const SIZE: usize = {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(RowChunk::SIZE));
        R::SIZE / RowChunk::SIZE
    };
}

#[derive(Clone, Debug)]
struct PaddedBlocks<R>(PhantomData<R>);

impl<R: AxisName> AxisName for PaddedBlocks<R> {
    const NAME: Ident = Ident::new("PaddedBlocks");
    const SIZE: usize = {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(CombineRows::SIZE));
        R::SIZE / CombineRows::SIZE + 1
    };
}

#[derive(Clone, Debug)]
struct SlotCap<R, K>(PhantomData<(R, K)>);

impl<R: AxisName, K: AxisName> AxisName for SlotCap<R, K> {
    const NAME: Ident = Ident::new("SlotCap");
    const SIZE: usize = PaddedBlocks::<R>::SIZE * CombineRows::SIZE * K::SIZE;
}

#[derive(Clone, Debug)]
struct FeatureChunk<H>(PhantomData<H>);

impl<H: AxisName> AxisName for FeatureChunk<H> {
    const NAME: Ident = Ident::new("FeatureChunk");
    const SIZE: usize = {
        assert!(H::SIZE > 0 && H::SIZE.is_multiple_of(FeatureParts::SIZE * 16));
        H::SIZE / FeatureParts::SIZE
    };
}

#[derive(Clone, Debug)]
struct MaxWaves<R, W>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for MaxWaves<R, W> {
    const NAME: Ident = Ident::new("MaxWaves");
    const SIZE: usize = {
        assert!(W::SIZE > 0 && W::SIZE.is_power_of_two() && R::SIZE.is_multiple_of(W::SIZE));
        R::SIZE / W::SIZE
    };
}

#[derive(Clone, Debug)]
pub struct Half<X>(PhantomData<X>);

impl<X: AxisName> AxisName for Half<X> {
    const NAME: Ident = Ident::new("Half");
    const SIZE: usize = {
        assert!(X::SIZE >= 2 && X::SIZE.is_multiple_of(2));
        X::SIZE / 2
    };
}

#[derive(Clone, Debug)]
pub struct GuBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for GuBlock<H, I> {
    const NAME: Ident = Ident::new("GuBlock");
    const SIZE: usize = {
        let parts = H::SIZE / 16;
        assert!(
            H::SIZE >= 64
                && H::SIZE.is_multiple_of(16)
                && parts <= 256
                && 256usize.is_multiple_of(parts)
        );
        let blocks = 256 / parts;
        let half_i = Half::<I>::SIZE;
        assert!(half_i.is_multiple_of(blocks * 16));
        half_i / blocks
    };
}

#[derive(Clone, Debug)]
pub struct GuReducePad<I>(PhantomData<I>);

impl<I: AxisName> AxisName for GuReducePad<I> {
    const NAME: Ident = Ident::new("GuReducePad");
    const SIZE: usize = {
        let active = Half::<I>::SIZE / 16;
        assert!(active > 0 && 256usize.is_multiple_of(active));
        256 / active
    };
}

#[derive(Clone, Debug)]
pub struct DownBlocks<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownBlocks<I> {
    const NAME: Ident = Ident::new("DownBlocks");
    const SIZE: usize = {
        let parts = I::SIZE / 16;
        assert!(
            I::SIZE >= 32
                && I::SIZE.is_multiple_of(16)
                && parts <= 32
                && 32usize.is_multiple_of(parts)
        );
        8
    };
}

#[derive(Clone, Debug)]
pub struct DownIdle<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownIdle<I> {
    const NAME: Ident = Ident::new("DownIdle");
    const SIZE: usize = {
        let parts = I::SIZE / 16;
        let blocks = DownBlocks::<I>::SIZE;
        assert!(256usize.is_multiple_of(blocks * parts));
        256 / (blocks * parts)
    };
}

#[derive(Clone, Debug)]
pub struct DownBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for DownBlock<H, I> {
    const NAME: Ident = Ident::new("DownBlock");
    const SIZE: usize = {
        let half_h = Half::<H>::SIZE;
        let blocks = DownBlocks::<I>::SIZE;
        assert!(half_h.is_multiple_of(blocks * 16));
        half_h / blocks
    };
}

#[derive(Clone, Debug)]
struct DownReducePad<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for DownReducePad<I, W> {
    const NAME: Ident = Ident::new("DownReducePad");
    const SIZE: usize = {
        let parts = I::SIZE / 16;
        let wg = W::SIZE / 8;
        assert!(W::SIZE >= 8 && W::SIZE.is_multiple_of(8) && parts.is_multiple_of(wg));
        parts / wg
    };
}

type Rc<R> = Symbol<RowChunks<R>>;
type Mw<R, W> = Symbol<MaxWaves<R, W>>;
type Pb<R> = Symbol<PaddedBlocks<R>>;
type Sc<R, K> = Symbol<SlotCap<R, K>>;
type Fc<H> = Symbol<FeatureChunk<H>>;
type Hf<X> = Symbol<Half<X>>;
type Gb<H, I> = Symbol<GuBlock<H, I>>;
type Gp<I> = Symbol<GuReducePad<I>>;
type Di<I> = Symbol<DownIdle<I>>;
type Db<H, I> = Symbol<DownBlock<H, I>>;
type Dp<I, W> = Symbol<DownReducePad<I, W>>;
type BothClusters = m![2];

type GuCluster<I> = m![I / ({ Hf<I> })];
type GuSlices<H, I> = m![I % ({ Hf<I> }) / ({ Gb<H, I> }), H / 16];
type GuKept<H, I> = m![I % ({ Hf<I> }) / ({ Gb<H, I> }), I % ({ Gb<H, I> }) / 16, 1 # ({ Gp<I> })];
type DownCluster<H> = m![H / ({ Hf<H> })];
type DownSlices<H, I> = m![H % ({ Hf<H> }) / ({ Db<H, I> }), 1 # ({ Di<I> }), I / 16];
type DownKept<H, I, W> = m![
    H % ({ Hf<H> }) / ({ Db<H, I> }),
    1 # ({ Di<I> }),
    W / 8,
    1 # ({ Dp<I, W> })
];

/// Stacked FP8 E4M3 `gate_up` layout: `8x4` fetch packets grouped by cluster and slice.
pub type GuPackets<E, H, I> = m![
    E,
    I / ({ Hf<I> }),
    I % ({ Hf<I> }) / ({ Gb<H, I> }),
    H / 16,
    I % ({ Gb<H, I> }) / 16,
    Term,
    I % 16 / 8,
    H % 16 / 4,
    I % 8,
    H % 4
];

/// Stacked FP32 per-row scales for `gate_up`, aligned to `GuKept` slices.
pub type GuScaleLayout<E, I> = m![E, I / ({ Hf<I> }), I % ({ Hf<I> }) / 16, Term, I % 16];

/// Stacked FP8 E4M3 `down` layout: `8x4` fetch packets grouped by cluster and slice.
pub type DownPackets<E, H, I> = m![
    E,
    H / ({ Hf<H> }),
    H % ({ Hf<H> }) / ({ Db<H, I> }),
    I / 16,
    H % ({ Db<H, I> }) / 8,
    I % 16 / 4,
    H % 8,
    I % 4
];

/// Stacked FP32 per-row scales for `down`, aligned to `DownSlices` output blocks.
pub type DownScaleLayout<E, H, I> =
    m![E, H / ({ Hf<H> }), H % ({ Hf<H> }) / ({ Db<H, I> }), H % ({ Db<H, I> })];

type ExpertRow<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![1 # 8]>;
type ExpertRowOp<D, E, C> = VrfTensor<D, C, Cluster, m![E # 256], m![1 # 8]>;
type ExpertPair<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![1 # 2]>;
type ExpertChunk<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![RowChunk, 1 # 2]>;
type ExpertChunkOp<D, E, C> = VrfTensor<D, C, Cluster, m![E # 256], m![RowChunk, 1 # 8]>;
type ExpertKeys<E, R, C> = DmTensor<i32, C, Cluster, m![E # 256], m![{ Rc<R> }, RowChunk, 1 # 2]>;
type ExpertWavePairs<E, W, C> = DmTensor<i32, C, Cluster, m![E # 256], m![W, 1 # 2]>;
type ExpertWavePacked<E, W, C> = DmTensor<i32, C, Cluster, m![E # 256], m![W]>;

type StackedShape<R, H, I, E, K, W, C> = PhantomData<fn() -> (R, H, I, E, K, W, C)>;
type Fp8Shape<E, H, I, C> = PhantomData<fn() -> (E, H, I, C)>;

/// Packed stacked FP8 E4M3 expert weights and per-row FP32 scales.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(GuCodes, GuScales, DownCodes, DownScales))]
pub struct StackedFp8<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M = Chip,
    GuCodes = HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>,
    GuScales = HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>,
    DownCodes = HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>,
    DownScales = HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>,
> {
    pub gate_up_codes: GuCodes,
    pub gate_up_scales: GuScales,
    pub down_codes: DownCodes,
    pub down_scales: DownScales,
    shape: Fp8Shape<Experts, Hidden, Intermediate, Chips>,
}

impl<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
> StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>
{
    pub const fn new(
        gate_up_codes: GuCodes,
        gate_up_scales: GuScales,
        down_codes: DownCodes,
        down_scales: DownScales,
    ) -> Self {
        Self {
            gate_up_codes,
            gate_up_scales,
            down_codes,
            down_scales,
            shape: PhantomData,
        }
    }
}

#[derive(DeviceSend, Load, Residency)]
#[residency(children(Weights, LocalIds, RowRanks))]
pub struct StackedSwiGlu<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M = Chip,
    Weights = StackedFp8<Experts, Hidden, Intermediate, Chips>,
    LocalIds = HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    RowRanks = HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
> {
    pub weights: Weights,
    pub local_ids: LocalIds,
    pub row_ranks: RowRanks,
    shape: StackedShape<Rows, Hidden, Intermediate, Experts, TopK, Wave, Chips>,
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
    Weights,
    LocalIds,
    RowRanks,
>
    StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        Weights,
        LocalIds,
        RowRanks,
    >
{
    pub const fn new(weights: Weights, local_ids: LocalIds, row_ranks: RowRanks) -> Self {
        Self {
            weights,
            local_ids,
            row_ranks,
            shape: PhantomData,
        }
    }
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M + 'static,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Routes<Rows, TopK, Chips>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, routes): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Rows::SIZE > 0 && Rows::SIZE <= 256 && Rows::SIZE.is_multiple_of(RowChunk::SIZE)
            );
            assert!(Experts::SIZE > 0 && Experts::SIZE <= 256);
            assert!(TopK::SIZE > 0 && TopK::SIZE <= 256);
            assert!(Wave::SIZE >= 8 && Wave::SIZE <= 32 && Wave::SIZE.is_multiple_of(8));
            assert!(
                Intermediate::SIZE >= 32
                    && Intermediate::SIZE <= 512
                    && Intermediate::SIZE.is_multiple_of(32)
            );
            assert!(DownBlock::<Hidden, Intermediate>::SIZE >= 128);
        }

        let (mut keys, waves_hbm) = build_keys_and_waves::<Rows, Experts, TopK, Wave, Chips>(
            device,
            &routes.indices,
            self.local_ids.borrow(),
            self.row_ranks.borrow(),
        );
        let max_waves_hbm = max_expert_waves::<Experts, Chips>(device, &waves_hbm);
        let max_waves = max_waves_hbm.extent::<m![{ Mw<Rows, Wave> }]>();

        let mut gather_waves =
            HbmTensor::<i32, Chips, m![{ Mw<Rows, Wave> }, Experts, Wave]>::new();
        let mut scatter_waves =
            HbmTensor::<i32, Chips, m![{ Mw<Rows, Wave> }, Experts, Wave]>::new();

        for w in 0..max_waves {
            extract_wave_offsets::<Rows, Hidden, Experts, TopK, Wave, Chips>(
                device,
                &mut keys,
                gather_waves
                    .view_mut()
                    .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                        { Mw<Rows, Wave> } = 1 #{!} ({ Mw<Rows, Wave> }),
                        Experts,
                        Wave
                    ]>(w),
                scatter_waves
                    .view_mut()
                    .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                        { Mw<Rows, Wave> } = 1 #{!} ({ Mw<Rows, Wave> }),
                        Experts,
                        Wave
                    ]>(w),
            );
        }

        let mut slot_out = HbmTensor::<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>::new();
        let gu_codes_all = self.weights.gate_up_codes.borrow();
        let gu_scales_all = self.weights.gate_up_scales.borrow();
        let down_codes_all = self.weights.down_codes.borrow();
        let down_scales_all = self.weights.down_scales.borrow();

        for e in 0..Experts::SIZE {
            let waves_e = waves_hbm
                .view()
                .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(e)
                .to_spm(&mut device.tdma) as usize;
            if waves_e > 0 {
                // Load expert `e`'s packed FP8 `gate_up` weights and scales once for all its waves.
                let gu_codes: DmTensor<
                    f8e4m3,
                    Chips,
                    GuCluster<Intermediate>,
                    GuSlices<Hidden, Intermediate>,
                    m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 16 / 4,
                        Intermediate % 8,
                        Hidden % 4
                    ],
                > = gu_codes_all
                    .view()
                    .tile::<m![Experts], 1, m![
                        Experts = 1 # Experts,
                        Intermediate / ({ Hf<Intermediate> }),
                        Intermediate % ({ Hf<Intermediate> }) / ({ Gb<Hidden, Intermediate> }),
                        Hidden / 16,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 16 / 4,
                        Intermediate % 8,
                        Hidden % 4
                    ]>(e)
                    .to_dm(&mut device.tdma);

                let gu_scales_raw: DmTensor<
                    f32,
                    Chips,
                    GuCluster<Intermediate>,
                    m![Intermediate % ({ Hf<Intermediate> }) / 16, 1 # ({ Gp<Intermediate> })],
                    m![Term, Intermediate % 16],
                > = gu_scales_all
                    .view()
                    .tile::<m![Experts], 1, m![
                        Experts = 1 # Experts,
                        Intermediate / ({ Hf<Intermediate> }),
                        Intermediate % ({ Hf<Intermediate> }) / 16,
                        Term,
                        Intermediate % 16
                    ]>(e)
                    .to_dm(&mut device.tdma);
                // SAFETY: `I % Half / 16 == (I % Half / GuBlock, I % GuBlock / 16)` preserves slice order.
                let gu_scales: DmTensor<
                    f32,
                    Chips,
                    GuCluster<Intermediate>,
                    GuKept<Hidden, Intermediate>,
                    m![Term, Intermediate % 16],
                > = unsafe { gu_scales_raw.reshape() };

                for w in 0..max_waves {
                    if w < waves_e {
                        let mut g_offs = HbmTensor::<i32, Chips, m![Wave]>::new();
                        gather_waves
                            .view()
                            .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                                Experts,
                                Wave
                            ]>(w)
                            .tile::<m![Experts], 1, m![
                                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                                Experts = 1 # Experts,
                                Wave
                            ]>(e)
                            .to_hbm_view(&mut device.tdma, g_offs.view_mut());

                        // Gather directly into `gate_up`'s 512-slice layout on both clusters.
                        let mut batch_x_raw: DmTensor<
                            bf16,
                            Chips,
                            BothClusters,
                            m![256 / (Hidden / 16), Hidden / 16],
                            m![Wave, Hidden % 16],
                        > = DmTensor::new();
                        x.view()
                            .gather::<m![Rows], m![Hidden]>()
                            .by_byte_offsets::<m![Wave]>(&g_offs)
                            .to_dm_view(&mut device.tdma, batch_x_raw.view_mut());
                        // SAFETY: Both clusters and block replicas hold identical gathered rows.
                        let batch_x: DmTensor<
                            bf16,
                            Chips,
                            GuCluster<Intermediate>,
                            GuSlices<Hidden, Intermediate>,
                            m![Wave, Hidden % 16],
                        > = unsafe { batch_x_raw.reshape() };

                        let x_trf: TrfTensor<
                            bf16,
                            Chips,
                            GuCluster<Intermediate>,
                            GuSlices<Hidden, Intermediate>,
                            m![Wave % 8],
                            m![Wave / 8, Hidden % 16],
                        > = device
                            .sub
                            .begin(batch_x.view())
                            .fetch::<m![Wave % 8, Wave / 8], m![Hidden % 16]>()
                            .collect::<m![Wave % 8, Wave / 8], m![Hidden % 16]>()
                            .to_trf();

                        let gu_scale_vrf: VrfTensor<
                            f32,
                            Chips,
                            GuCluster<Intermediate>,
                            GuKept<Hidden, Intermediate>,
                            m![Term, Intermediate % 16 / 8, Intermediate % 8],
                        > = device
                            .sub
                            .begin(gu_scales.view())
                            .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .to_vrf();

                        // Overlap `down` weight and scale DMA under `gate_up` contraction + SwiGLU.
                        let down_codes: DmTensor<
                            f8e4m3,
                            Chips,
                            DownCluster<Hidden>,
                            DownSlices<Hidden, Intermediate>,
                            m![
                                Hidden % ({ Db<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ],
                        > = down_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Hf<Hidden> }),
                                Hidden % ({ Hf<Hidden> }) / ({ Db<Hidden, Intermediate> }),
                                Intermediate / 16,
                                Hidden % ({ Db<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ]>(e)
                            .to_dm(&mut device.tdma);

                        let down_scales_raw: DmTensor<
                            f32,
                            Chips,
                            DownCluster<Hidden>,
                            m![
                                Hidden % ({ Hf<Hidden> }) / ({ Db<Hidden, Intermediate> }),
                                1 # ({ Di<Intermediate> }),
                                256 / 8 / ({ Di<Intermediate> }) / ({ Dp<Intermediate, Wave> }),
                                1 # ({ Dp<Intermediate, Wave> })
                            ],
                            m![Hidden % ({ Db<Hidden, Intermediate> })],
                        > = down_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Hf<Hidden> }),
                                Hidden % ({ Hf<Hidden> }) / ({ Db<Hidden, Intermediate> }),
                                Hidden % ({ Db<Hidden, Intermediate> })
                            ]>(e)
                            .to_dm(&mut device.tdma);
                        // SAFETY: Every `Wave / 8` slice replica holds identical output-block scales.
                        let down_scales: DmTensor<
                            f32,
                            Chips,
                            DownCluster<Hidden>,
                            DownKept<Hidden, Intermediate, Wave>,
                            m![Hidden % ({ Db<Hidden, Intermediate> })],
                        > = unsafe { down_scales_raw.reshape() };

                        let mut gu_out: DmTensor<
                            bf16,
                            Chips,
                            GuCluster<Intermediate>,
                            GuKept<Hidden, Intermediate>,
                            m![Term, Wave, Intermediate % 16],
                        > = DmTensor::new();
                        let gu_sums = device
                            .main
                            .begin(gu_codes.view())
                            .fetch::<m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 16 / 4,
                                Intermediate % 8 / 4
                            ], m![Intermediate % 4, Hidden % 4]>()
                            .fetch_table_lookup::<bf16>()
                            .collect::<m![
                                (
                                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                    Term,
                                    Intermediate % 16 / 8,
                                    Hidden % 16 / 4
                                ),
                                Intermediate % 8 / 4
                            ], m![Intermediate % 4, Hidden % 4]>()
                            .contract_outer::<m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 16 / 4,
                                Wave / 8
                            ], m![Intermediate % 8, Hidden % 4], _, _, _>(&x_trf)
                            .contract_packet::<m![Intermediate % 8]>()
                            .contract_time::<m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Wave / 8
                            ]>()
                            .contract_lane::<m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>(LaneMode::Interleaved)
                            .vector_init()
                            .vector_inter_slice_reduce::<
                                GuKept<Hidden, Intermediate>,
                                m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8],
                            >(InterSliceReduceOpF32::Add)
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<
                                m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8, Wave % 8 / 4],
                                m![Wave % 4],
                            >()
                            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gu_scale_vrf)
                            .vector_widen_concat::<
                                m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8],
                                m![Wave % 8],
                            >()
                            .vector_final();
                        Rounded::tail::<
                            _,
                            _,
                            _,
                            _,
                            m![Wave % 8],
                            m![
                                Term,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8 / 4,
                                Wave % 8
                            ],
                            m![Intermediate % 4],
                            _,
                            _,
                        >(gu_sums, gu_out.view_mut());

                        // In-slice DM SwiGLU (contiguous commit; zero HBM hop).
                        let up_vrf: VrfTensor<
                            f32,
                            Chips,
                            GuCluster<Intermediate>,
                            GuKept<Hidden, Intermediate>,
                            m![Wave, Intermediate % 16 / 8, Intermediate % 8],
                        > = device
                            .sub
                            .begin(
                                gu_out
                                    .view()
                                    .tile::<m![Term], 1, m![Term = 1 # 2, Wave, Intermediate % 16]>(
                                        1,
                                    ),
                            )
                            .fetch::<m![Wave], m![Intermediate % 16]>()
                            .fetch_cast::<f32>()
                            .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .to_vrf();
                        let mid_kept: DmTensor<
                            bf16,
                            Chips,
                            GuCluster<Intermediate>,
                            GuKept<Hidden, Intermediate>,
                            m![Wave, Intermediate % 16],
                        > = device
                            .main
                            .begin(
                                gu_out
                                    .view()
                                    .tile::<m![Term], 1, m![Term = 1 # 2, Wave, Intermediate % 16]>(0),
                            )
                            .fetch::<m![Wave], m![Intermediate % 16]>()
                            .fetch_cast::<f32>()
                            .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<m![Wave, Intermediate % 16 / 4], m![Intermediate % 4]>()
                            .vector_silu()
                            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                            .vector_widen_concat::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .vector_final()
                            .cast::<bf16, m![Intermediate % 8 # 16]>()
                            .commit_trim::<m![Intermediate % 8]>()
                            .commit();

                        // SAFETY: `GuKept` and `m![I % Half / 16, 1 # Gp]` name the exact same slices.
                        let mid_cl: DmTensor<
                            bf16,
                            Chips,
                            GuCluster<Intermediate>,
                            m![Intermediate % ({ Hf<Intermediate> }) / 16, 1 # ({ Gp<Intermediate> })],
                            m![Wave, Intermediate % 16],
                        > = unsafe { mid_kept.reshape() };

                        // Broadcast `mid` (4 KiB -> 32 KiB/cl) directly into `down`'s slice layout.
                        let mut down_in_raw: DmTensor<
                            bf16,
                            Chips,
                            BothClusters,
                            m![8, 1 # ({ Di<Intermediate> }), Intermediate / 16],
                            m![Wave, Intermediate % 16],
                        > = DmTensor::new();
                        mid_cl
                            .view()
                            .to_dm_view(&mut device.tdma, down_in_raw.view_mut());
                        // SAFETY: Both clusters and block replicas hold identical `mid` tiles.
                        let down_in: DmTensor<
                            bf16,
                            Chips,
                            DownCluster<Hidden>,
                            DownSlices<Hidden, Intermediate>,
                            m![Wave, Intermediate % 16],
                        > = unsafe { down_in_raw.reshape() };

                        let mid_trf: TrfTensor<
                            bf16,
                            Chips,
                            DownCluster<Hidden>,
                            DownSlices<Hidden, Intermediate>,
                            m![Wave % 8],
                            m![Wave / 8, Intermediate % 16],
                        > = device
                            .sub
                            .begin(down_in.view())
                            .fetch::<m![Wave % 8, Wave / 8], m![Intermediate % 16]>()
                            .collect::<m![Wave % 8, Wave / 8], m![Intermediate % 16]>()
                            .to_trf();

                        let down_scale_vrf: VrfTensor<
                            f32,
                            Chips,
                            DownCluster<Hidden>,
                            DownKept<Hidden, Intermediate, Wave>,
                            m![Hidden % ({ Db<Hidden, Intermediate> }) / 8, Hidden % 8],
                        > = device
                            .sub
                            .begin(down_scales.view())
                            .fetch::<m![Hidden % ({ Db<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                            .collect::<m![Hidden % ({ Db<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                            .to_vrf();

                        let mut s_offs = HbmTensor::<i32, Chips, m![Wave]>::new();
                        scatter_waves
                            .view()
                            .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                                Experts,
                                Wave
                            ]>(w)
                            .tile::<m![Experts], 1, m![
                                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                                Experts = 1 # Experts,
                                Wave
                            ]>(e)
                            .to_hbm_view(&mut device.tdma, s_offs.view_mut());

                        let mut down_dm: DmTensor<
                            bf16,
                            Chips,
                            DownCluster<Hidden>,
                            DownKept<Hidden, Intermediate, Wave>,
                            m![Wave % 8, Hidden % ({ Db<Hidden, Intermediate> })],
                        > = DmTensor::new();
                        let down_sums = device
                            .main
                            .begin(down_codes.view())
                            .fetch::<m![
                                Hidden % ({ Db<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8 / 4
                            ], m![Hidden % 4, Intermediate % 4]>()
                            .fetch_table_lookup::<bf16>()
                            .collect::<m![
                                (Hidden % ({ Db<Hidden, Intermediate> }) / 8, Intermediate % 16 / 4),
                                Hidden % 8 / 4
                            ], m![Hidden % 4, Intermediate % 4]>()
                            .contract_outer::<m![
                                Hidden % ({ Db<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Wave / 8
                            ], m![Hidden % 8, Intermediate % 4], _, _, _>(&mid_trf)
                            .contract_packet::<m![Hidden % 8]>()
                            .contract_time::<m![
                                Hidden % ({ Db<Hidden, Intermediate> }) / 8,
                                Wave / 8
                            ]>()
                            .contract_lane::<m![
                                Hidden % ({ Db<Hidden, Intermediate> }) / 8,
                                Wave / 8,
                                Hidden % 8
                            ], m![Wave % 8]>(LaneMode::Interleaved)
                            .vector_init()
                            .vector_inter_slice_reduce::<
                                DownKept<Hidden, Intermediate, Wave>,
                                m![Hidden % ({ Db<Hidden, Intermediate> }) / 8, Hidden % 8],
                            >(InterSliceReduceOpF32::Add)
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<
                                m![Hidden % ({ Db<Hidden, Intermediate> }) / 8, Hidden % 8, Wave % 8 / 4],
                                m![Wave % 4],
                            >()
                            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &down_scale_vrf)
                            .vector_widen_concat::<
                                m![Hidden % ({ Db<Hidden, Intermediate> }) / 8, Hidden % 8],
                                m![Wave % 8],
                            >()
                            .vector_final();
                        Rounded::tail::<
                            _,
                            _,
                            _,
                            _,
                            m![Wave % 8],
                            m![Hidden % ({ Db<Hidden, Intermediate> }) / 4, Wave % 8],
                            m![Hidden % 4],
                            _,
                            _,
                        >(down_sums, down_dm.view_mut());

                        // `down_dm` already holds >=256-B contiguous runs (`Hidden % DownBlock`), ready to scatter.
                        slot_out
                            .view_mut()
                            .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                            .by_byte_offsets::<m![Wave]>(s_offs.view())
                            .from_dm(&mut device.tdma, down_dm);
                    }
                }
            }
        }

        combine_topk::<Rows, Hidden, TopK, Chips>(device, &slot_out, &routes.weights)
    }
}

/// Repack `[Chips, E, Term(2), I, H]` FP8 E4M3 weights into [`GuPackets`] in parallel.
pub fn pack_gate_up_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { GuPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    let half_i = Half::<I>::SIZE;
    let gu_block = GuBlock::<H, I>::SIZE;
    let gu_blocks = half_i / gu_block;
    let h16s = H::SIZE / 16;
    let sub_i16s = gu_block / 16;
    let exp_elems = 2 * I::SIZE * H::SIZE;
    let total_exps = Chips::SIZE * E::SIZE;
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_exp: usize| {
        for (local, exp_dst) in dst_slice.chunks_exact_mut(exp_elems).enumerate() {
            let g_exp = start_exp + local;
            let src_base = g_exp * exp_elems;
            let mut out = 0usize;
            for cl_i in 0..2 {
                for blk_i in 0..gu_blocks {
                    for h16 in 0..h16s {
                        for sub_i16 in 0..sub_i16s {
                            for term in 0..2 {
                                for i16_8 in 0..2 {
                                    for h4 in 0..4 {
                                        for i8 in 0..8 {
                                            let i = cl_i * half_i
                                                + blk_i * gu_block
                                                + sub_i16 * 16
                                                + i16_8 * 8
                                                + i8;
                                            let h = h16 * 16 + h4 * 4;
                                            let s = src_base + (term * I::SIZE + i) * H::SIZE + h;
                                            exp_dst[out..out + 4].copy_from_slice(&src[s..s + 4]);
                                            out += 4;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if total >= (2 << 20) && total_exps >= 16 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_exps.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * exp_elems).enumerate() {
                let start = t * per;
                scope.spawn(move || pack_range(slice, start));
            }
        });
    } else {
        pack_range(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, Term(2), I]` FP32 scales into [`GuScaleLayout`].
pub fn pack_gate_up_scales<E: AxisName, I: AxisName, Chips: M>(
    src: &[f32],
) -> HostTensor<f32, m![{ Chips }, { GuScaleLayout<E, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE;
    assert_eq!(src.len(), total);
    let half_i = Half::<I>::SIZE;
    let blk16s = half_i / 16;
    let mut dst = Vec::with_capacity(total);
    for g_exp in 0..(Chips::SIZE * E::SIZE) {
        let base = g_exp * 2 * I::SIZE;
        for cl_i in 0..2 {
            for blk16 in 0..blk16s {
                for term in 0..2 {
                    let i_base = cl_i * half_i + blk16 * 16;
                    let s = base + term * I::SIZE + i_base;
                    dst.extend_from_slice(&src[s..s + 16]);
                }
            }
        }
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, H, I]` FP8 E4M3 weights into [`DownPackets`] in parallel.
pub fn pack_down_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { DownPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * H::SIZE * I::SIZE;
    assert_eq!(src.len(), total);
    let half_h = Half::<H>::SIZE;
    let d_block = DownBlock::<H, I>::SIZE;
    let d_blocks = half_h / d_block;
    let i16s = I::SIZE / 16;
    let h8_blks = d_block / 8;
    let exp_elems = H::SIZE * I::SIZE;
    let total_exps = Chips::SIZE * E::SIZE;
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_exp: usize| {
        for (local, exp_dst) in dst_slice.chunks_exact_mut(exp_elems).enumerate() {
            let g_exp = start_exp + local;
            let src_base = g_exp * exp_elems;
            let mut out = 0usize;
            for cl_h in 0..2 {
                for blk_h in 0..d_blocks {
                    for i16 in 0..i16s {
                        for h8_blk in 0..h8_blks {
                            for i4 in 0..4 {
                                for h8 in 0..8 {
                                    let h = cl_h * half_h + blk_h * d_block + h8_blk * 8 + h8;
                                    let i = i16 * 16 + i4 * 4;
                                    let s = src_base + h * I::SIZE + i;
                                    exp_dst[out..out + 4].copy_from_slice(&src[s..s + 4]);
                                    out += 4;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if total >= (2 << 20) && total_exps >= 16 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_exps.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * exp_elems).enumerate() {
                let start = t * per;
                scope.spawn(move || pack_range(slice, start));
            }
        });
    } else {
        pack_range(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, H]` FP32 scales into [`DownScaleLayout`].
pub fn pack_down_scales<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f32],
) -> HostTensor<f32, m![{ Chips }, { DownScaleLayout<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    HostTensor::from_vec(src.to_vec())
}

fn build_keys_and_waves<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
>(
    device: &mut Device,
    indices: &HbmTensor<i32, Chips, m![Rows, TopK, 1 # 2]>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
) -> (
    ExpertKeys<Experts, Rows, Chips>,
    HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
) {
    let local_dm: ExpertPair<i32, Experts, Chips> = local_ids.to_dm(&mut device.tdma);
    let target_dm: ExpertRow<i32, Experts, Chips> = device
        .main
        .begin(local_dm.view())
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let target_vrf: ExpertRowOp<i32, Experts, Chips> = device
        .sub
        .begin(target_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    let mut counts: ExpertRow<i32, Experts, Chips> = device
        .main
        .begin(target_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // SAFETY: `RowChunks * RowChunk == Rows::SIZE` partitions rows contiguously.
    let idx_chunks = unsafe {
        indices
            .view()
            .reshape::<Chips, m![{ Rc<Rows> }, RowChunk, TopK, 1 # 2]>()
    };
    let rank_chunks = unsafe {
        row_ranks
            .view()
            .reshape::<Chips, m![{ Rc<Rows> }, RowChunk, 1 # 2]>()
    };
    let mut keys: ExpertKeys<Experts, Rows, Chips> = DmTensor::new();

    for c in 0..RowChunks::<Rows>::SIZE {
        let ids_bcast: DmTensor<i32, Chips, Cluster, m![256], m![RowChunk, TopK, 1 # 2]> =
            idx_chunks
                .tile::<m![{ Rc<Rows> }], 1, m![
                    { Rc<Rows> } = 1 # ({ Rc<Rows> }),
                    RowChunk,
                    TopK,
                    1 # 2
                ]>(c)
                .to_dm(&mut device.tdma);
        // SAFETY: Every slice holds the same chunk of routing indices.
        let ids_c: DmTensor<i32, Chips, Cluster, m![Experts # 256], m![RowChunk, TopK, 1 # 2]> =
            unsafe { ids_bcast.reshape() };

        let ranks_bcast: DmTensor<i32, Chips, Cluster, m![256], m![RowChunk, 1 # 2]> = rank_chunks
            .tile::<m![{ Rc<Rows> }], 1, m![
                { Rc<Rows> } = 1 # ({ Rc<Rows> }),
                RowChunk,
                1 # 2
            ]>(c)
            .to_dm(&mut device.tdma);
        // SAFETY: Every slice holds the same chunk of shifted row ranks.
        let ranks_c: ExpertChunk<i32, Experts, Chips> = unsafe { ranks_bcast.reshape() };
        let ranks_vrf: ExpertChunkOp<i32, Experts, Chips> = device
            .sub
            .begin(ranks_c.view())
            .fetch::<m![RowChunk], m![1 # 2]>()
            .collect::<m![RowChunk], m![1 # 8]>()
            .to_vrf();

        let mut keys_c: ExpertChunk<i32, Experts, Chips> = device
            .main
            .begin(ranks_c.view())
            .fetch::<m![RowChunk], m![1 # 2]>()
            .collect::<m![RowChunk], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, -1)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();

        let mut hits_c: ExpertChunk<i32, Experts, Chips> = device
            .main
            .begin(ranks_c.view())
            .fetch::<m![RowChunk], m![1 # 2]>()
            .collect::<m![RowChunk], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();

        let mut k_val: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(target_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        #[unroll]
        for k in 0..TopK::SIZE {
            let col_k = ids_c
                .view()
                .tile::<m![TopK], 1, m![RowChunk, TopK = 1 # TopK, 1 # 2]>(k);
            let k_vrf: ExpertRowOp<i32, Experts, Chips> = device
                .sub
                .begin(k_val.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let diff: ExpertChunk<i32, Experts, Chips> = device
                .main
                .begin(col_k)
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let cand_hi: ExpertChunk<i32, Experts, Chips> = device
                .main
                .begin(diff.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &ranks_vrf),
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let cand_hi_vrf: ExpertChunkOp<i32, Experts, Chips> = device
                .sub
                .begin(cand_hi.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .to_vrf();
            let cand_lo: ExpertChunk<i32, Experts, Chips> = device
                .main
                .begin(diff.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(NOT_MATCHED, 0).rf(MATCHED, &k_vrf),
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let cand_dm: ExpertChunk<i32, Experts, Chips> = device
                .main
                .begin(cand_lo.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitOr, &cand_hi_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            k_val = device
                .main
                .begin(k_val.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, 1)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let cand_vrf: ExpertChunkOp<i32, Experts, Chips> = device
                .sub
                .begin(cand_dm.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .to_vrf();
            keys_c = device
                .main
                .begin(keys_c.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpI32::Max, &cand_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();

            let hit_k: ExpertChunk<i32, Experts, Chips> = device
                .main
                .begin(diff.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let hit_vrf: ExpertChunkOp<i32, Experts, Chips> = device
                .sub
                .begin(hit_k.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .to_vrf();
            hits_c = device
                .main
                .begin(hits_c.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxpSat, &hit_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        }

        keys_c.view().to_dm_view(
            &mut device.tdma,
            keys.view_mut().tile::<m![{ Rc<Rows> }], 1, m![
                { Rc<Rows> } = 1 #{!} ({ Rc<Rows> }),
                RowChunk,
                1 # 2
            ]>(c),
        );

        let chunk_sum: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(hits_c.view())
            .fetch::<m![RowChunk], m![1 # 2]>()
            .collect::<m![RowChunk], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<RowChunk, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let sum_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(chunk_sum.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        counts = device
            .main
            .begin(counts.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &sum_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    }

    let waves_pair: ExpertPair<i32, Experts, Chips> = device
        .main
        .begin(counts.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, const { (Wave::SIZE - 1) as i32 })
        .vector_fxp(
            FxpBinaryOp::LogicRightShift,
            const { Wave::SIZE.ilog2() as i32 },
        )
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let waves_hbm = waves_pair.to_hbm(&mut device.tdma);
    (keys, waves_hbm)
}

fn max_expert_waves<Experts: AxisName, Chips: M>(
    device: &mut Device,
    waves: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
) -> HbmTensor<i32, Chips, m![1]> {
    let all: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> =
        waves.to_dm(&mut device.tdma);
    let max_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
        .main
        .begin(all.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut waves_hbm = HbmTensor::<i32, Chips, m![1]>::new();
    max_dm
        .view()
        .to_hbm_view(&mut device.tdma, waves_hbm.view_mut());
    waves_hbm
}

fn extract_wave_offsets<
    Rows: AxisName,
    Hidden: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
>(
    device: &mut Device,
    keys: &mut ExpertKeys<Experts, Rows, Chips>,
    gather_out: HbmTensorViewMut<
        '_,
        i32,
        Chips,
        m![{ Mw<Rows, Wave> } = 1 #{!} ({ Mw<Rows, Wave> }), Experts, Wave],
    >,
    scatter_out: HbmTensorViewMut<
        '_,
        i32,
        Chips,
        m![{ Mw<Rows, Wave> } = 1 #{!} ({ Mw<Rows, Wave> }), Experts, Wave],
    >,
) {
    let mut gather_pairs: ExpertWavePairs<Experts, Wave, Chips> = DmTensor::new();
    let mut scatter_pairs: ExpertWavePairs<Experts, Wave, Chips> = DmTensor::new();
    let mut trash_off: ExpertRow<i32, Experts, Chips> = {
        let seed = keys
            .view()
            .tile::<m![{ Rc<Rows> }], 1, m![
                { Rc<Rows> } = 1 # ({ Rc<Rows> }),
                RowChunk,
                1 # 2
            ]>(0)
            .tile::<m![RowChunk], 1, m![
                { Rc<Rows> } = 1 # ({ Rc<Rows> }),
                RowChunk = 1 # RowChunk,
                1 # 2
            ]>(0);
        device
            .main
            .begin(seed)
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                const { ((Rows::SIZE * TopK::SIZE) * (Hidden::SIZE * size_of::<bf16>())) as i32 },
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };

    #[unroll]
    for s in 0..Wave::SIZE {
        // SAFETY: `RowChunks * RowChunk == Rows::SIZE` flattens chunks to `Rows`.
        let flat_keys = unsafe {
            keys.view()
                .reshape::<Chips, Cluster, m![Experts # 256], m![Rows, 1 # 2]>()
        };
        let best_key: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(flat_keys)
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let raw_row: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::LogicRightShift, 8)
            .vector_fxp_with_mode(
                FxpBinaryOp::SubFxp,
                BinaryArgMode::Mode10,
                const { (Rows::SIZE - 1) as i32 },
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let raw_row_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(raw_row.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let src_row: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &raw_row_vrf),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        device
            .main
            .begin(src_row.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(
                FxpBinaryOp::MulInt,
                const { (Hidden::SIZE * size_of::<bf16>()) as i32 },
            )
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                gather_pairs
                    .view_mut()
                    .tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, 1 # 2]>(s),
            );

        let slot_base: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(src_row.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, const { TopK::SIZE as i32 })
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let slot_base_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(slot_base.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let scatter_active: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0xFF)
            .vector_fxp(FxpBinaryOp::AddFxp, &slot_base_vrf)
            .vector_fxp(
                FxpBinaryOp::MulInt,
                const { (Hidden::SIZE * size_of::<bf16>()) as i32 },
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let scatter_active_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(scatter_active.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let kept_active: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &scatter_active_vrf),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let kept_active_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(kept_active.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let trash_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(trash_off.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let kept_trash: ExpertRow<i32, Experts, Chips> = device
            .main
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(NOT_MATCHED, 0).rf(MATCHED, &trash_vrf),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        device
            .main
            .begin(kept_trash.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitOr, &kept_active_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                scatter_pairs
                    .view_mut()
                    .tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, 1 # 2]>(s),
            );
        trash_off = device
            .main
            .begin(trash_off.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(
                FxpBinaryOp::AddFxp,
                const { (Hidden::SIZE * size_of::<bf16>()) as i32 },
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let best_key_vrf: ExpertRowOp<i32, Experts, Chips> = device
            .sub
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        for c in 0..RowChunks::<Rows>::SIZE {
            let prev_vrf: ExpertChunkOp<i32, Experts, Chips> = device
                .sub
                .begin(keys.view().tile::<m![{ Rc<Rows> }], 1, m![
                    { Rc<Rows> } = 1 # ({ Rc<Rows> }),
                    RowChunk,
                    1 # 2
                ]>(c))
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .to_vrf();
            let diff: ExpertChunk<i32, Experts, Chips> = device
                .main
                .begin(keys.view().tile::<m![{ Rc<Rows> }], 1, m![
                    { Rc<Rows> } = 1 # ({ Rc<Rows> }),
                    RowChunk,
                    1 # 2
                ]>(c))
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            device
                .main
                .begin(diff.view())
                .fetch::<m![RowChunk], m![1 # 2]>()
                .collect::<m![RowChunk], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(keys.view_mut().tile::<m![{ Rc<Rows> }], 1, m![
                    { Rc<Rows> } = 1 #{!} ({ Rc<Rows> }),
                    RowChunk,
                    1 # 2
                ]>(c));
        }
    }

    let pack_store = |device: &mut Device,
                      pairs: &ExpertWavePairs<Experts, Wave, Chips>,
                      dst: HbmTensorViewMut<
        '_,
        i32,
        Chips,
        m![{ Mw<Rows, Wave> } = 1 #{!} ({ Mw<Rows, Wave> }), Experts, Wave],
    >| {
        let packed: ExpertWavePacked<Experts, Wave, Chips> = device
            .main
            .begin(pairs.view())
            .fetch::<m![Wave], m![1 # 2]>()
            .collect::<m![Wave], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![Wave / 2], m![Wave % 2 # 8]>()
            .commit_trim::<m![Wave % 2]>()
            .commit();
        packed.view().to_hbm_view(&mut device.tdma, dst);
    };
    pack_store(device, &gather_pairs, gather_out);
    pack_store(device, &scatter_pairs, scatter_out);
}

fn combine_topk<Rows: AxisName, Hidden: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    slot_out: &HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
    weights: &HbmTensor<f32, Chips, m![Rows, TopK, 1 # 2]>,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
    type CombineCluster = m![CombineRows / 16];
    type CombineSlices<H> = m![CombineRows % 16, H / ({ Fc<H> })];
    // SAFETY: `PaddedBlocks * CombineRows * TopK == SlotCap::SIZE`.
    let slots = unsafe {
        slot_out
            .view()
            .reshape::<Chips, m![{ Pb<Rows> }, CombineRows, TopK, Hidden]>()
    };
    let live_blocks = Rows::SIZE / CombineRows::SIZE;
    // SAFETY: `Rows` is a multiple of `CombineRows`.
    let w_blocks = unsafe {
        weights
            .view()
            .reshape::<Chips, m![Rows / CombineRows, CombineRows, TopK, 1 # 2]>()
    };
    let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();

    for blk in 0..live_blocks {
        let s_dm: DmTensor<
            bf16,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![TopK, Hidden % ({ Fc<Hidden> })],
        > = slots
            .tile::<m![{ Pb<Rows> }], 1, m![
                { Pb<Rows> } = 1 # ({ Pb<Rows> }),
                CombineRows,
                TopK,
                Hidden
            ]>(blk)
            .to_dm(&mut device.tdma);

        let w_dm: DmTensor<f32, Chips, CombineCluster, m![CombineRows % 16, 16], m![TopK, 1 # 2]> =
            w_blocks
                .tile::<m![Rows / CombineRows], 1, m![
                    Rows / CombineRows = 1 # (Rows / CombineRows),
                    CombineRows,
                    TopK,
                    1 # 2
                ]>(blk)
                .to_dm(&mut device.tdma);
        // SAFETY: Every feature slice holds the same row weights.
        let w_dm: DmTensor<f32, Chips, CombineCluster, CombineSlices<Hidden>, m![TopK, 1 # 2]> =
            unsafe { w_dm.reshape() };
        let w_vrf: VrfTensor<f32, Chips, CombineCluster, CombineSlices<Hidden>, m![TopK, 1 # 8]> =
            device
                .sub
                .begin(w_dm.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .to_vrf();

        let reduced: DmTensor<
            bf16,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![Hidden % ({ Fc<Hidden> })],
        > = device
            .main
            .begin(s_dm.view())
            .fetch::<m![Hidden % ({ Fc<Hidden> }) / 16, TopK], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Fc<Hidden> }) / 16, TopK, Hidden % 16 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Hidden % ({ Fc<Hidden> }) / 16, TopK, Hidden % 16 / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
            .vector_intra_slice_reduce::<
                TopK,
                m![Hidden % ({ Fc<Hidden> }) / 16, Hidden % 16 / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Hidden % ({ Fc<Hidden> }) / 16, Hidden % 16 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();

        // SAFETY: `Rows` splits into `Rows / CombineRows` contiguous blocks of `CombineRows`.
        let out_blocks = unsafe {
            output
                .view_mut()
                .reshape::<Chips, m![Rows / CombineRows, CombineRows, Hidden]>()
        };
        reduced.view().to_hbm_view(
            &mut device.tdma,
            out_blocks.tile::<m![Rows / CombineRows], 1, m![
                Rows / CombineRows = 1 #{!} (Rows / CombineRows),
                CombineRows,
                Hidden
            ]>(blk),
        );
    }

    output
}
