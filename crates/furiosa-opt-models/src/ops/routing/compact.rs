//! Bucket-free token-to-expert routing compaction (`counts`, `offsets`, `gather_indices`,
//! `combine_weights`).
//!
//! - Small batches (`1..=DIRECT_SMALL_MAX_ROWS`) skip histogram compaction at runtime and execute
//!   directly from the router's `(indices, weights)` buffers.
//! - Larger batches (`> DIRECT_SMALL_MAX_ROWS`) count local-expert assignments on device, compute
//!   exclusive prefix-sum offsets, and pack each expert's active source rows and combine weights.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::{RouteSlots, Routes};
use crate::load::Load;
use crate::ops::linear::grouped_moe::{DIRECT_SMALL_MAX_ROWS, is_direct_small};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{self, Value};
use crate::{Module, Op};

axes![Two = 2, Lane = 2];

type Cluster = m![1 # 2];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

#[derive(Clone, Debug)]
struct Outer<N, const S: usize>(PhantomData<N>);

impl<N: AxisName, const S: usize> AxisName for Outer<N, S> {
    const NAME: Ident = Ident::new("BitonicOuter");
    const SIZE: usize = if N::SIZE >= 2 * S && N::SIZE.is_multiple_of(2 * S) {
        N::SIZE / (2 * S)
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct Inner<N, const S: usize>(PhantomData<N>);

impl<N: AxisName, const S: usize> AxisName for Inner<N, S> {
    const NAME: Ident = Ident::new("BitonicInner");
    const SIZE: usize = if N::SIZE >= 2 * S && N::SIZE.is_multiple_of(2 * S) {
        S
    } else if N::SIZE >= 2 {
        N::SIZE / 2
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct MatchChunk<Rows, TopK>(PhantomData<(Rows, TopK)>);

impl<Rows: AxisName, TopK: AxisName> AxisName for MatchChunk<Rows, TopK> {
    const NAME: Ident = Ident::new("MatchChunk");
    const SIZE: usize = {
        let mut chunk = Rows::SIZE;
        while chunk > 1 && chunk * TopK::SIZE * 32 > crate::specialize::VRF {
            chunk /= 2;
        }
        chunk
    };
}

#[derive(Clone, Debug)]
struct SlicePad<E>(PhantomData<E>);

impl<E: AxisName> AxisName for SlicePad<E> {
    const NAME: Ident = Ident::new("DispatchSlicePad");
    const SIZE: usize = 256;
}

type Sp<E> = Symbol<SlicePad<E>>;
type Mc<R, K> = Symbol<MatchChunk<R, K>>;
type ExpertSlice<D, E, C> = DmTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![1 # 8]>;
type ExpertLane<D, E, C> = DmTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![1 # 2]>;
type ExpertOp<D, E, C> = VrfTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![1 # 8]>;
type RowTable<D, E, R, C> = DmTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![R, 1 # 2]>;
type AllChoices<D, E, R, K, C> = DmTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![R, K, 1 # 2]>;
type ChunkChoices<D, E, R, K, C> =
    DmTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![R % ({ Mc<R, K> }), K, 1 # 2]>;
type ChunkChoiceOp<D, E, R, K, C> =
    VrfTensor<D, C, Cluster, m![E # ({ Sp<E> })], m![R % ({ Mc<R, K> }), K, 1 # 8]>;
type ExpertCounts<D, E, C> = HbmTensor<D, C, m![E, 1 # 2]>;
type ExpertSlots<D, E, R, C> = HbmTensor<D, C, m![E, R, 1 # 2]>;

/// Dispatch strategy chosen from runtime live rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchMode {
    /// Direct small-batch path (`1..=DIRECT_SMALL_MAX_ROWS`), avoiding histogram compaction.
    DirectSmall,
    /// Wave-compacted histogram dispatch path (`> DIRECT_SMALL_MAX_ROWS`).
    WaveCompacted,
}

/// Device-resident routing compaction buffers for `LocalExperts` experts over `Rows` tokens.
#[derive(DeviceSend)]
pub struct Compaction<LocalExperts: AxisName, Rows: AxisName, TopK: AxisName, Chips: M = Chip> {
    /// Active token count routed to each local expert (`[LocalExperts, 1 # 2]`).
    pub counts: ExpertCounts<i32, LocalExperts, Chips>,
    /// Exclusive prefix-sum slot offsets across local experts (`[LocalExperts, 1 # 2]`).
    pub offsets: ExpertCounts<i32, LocalExperts, Chips>,
    /// Source token row index per `(expert, slot)`, densely packed in `0..counts[e]`.
    pub gather_indices: ExpertSlots<i32, LocalExperts, Rows, Chips>,
    /// Combine weight aligned with `gather_indices`.
    pub combine_weights: ExpertSlots<f32, LocalExperts, Rows, Chips>,
    /// Number of local experts with at least one active token (`0..=LocalExperts::SIZE`).
    pub active_count: Value<Chips>,
    /// Compacted local expert IDs with `counts[e] > 0`, densely packed in `0..active_count`.
    pub active_experts: ExpertCounts<i32, LocalExperts, Chips>,
    /// Per-expert combine weight aligned to original row order (`0.0` for non-routed rows).
    pub row_weights: ExpertSlots<f32, LocalExperts, Rows, Chips>,
    /// Original `(row, choice)` expert IDs preserved for direct small-batch execution.
    pub direct_indices: RouteSlots<i32, Rows, TopK, Chips>,
    /// Original `(row, choice)` combine weights preserved for direct small-batch execution.
    pub direct_weights: RouteSlots<f32, Rows, TopK, Chips>,
}

/// Generic bucket-free routing dispatcher and histogram compactor leaf.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(First, LocalIds))]
pub struct RouteDispatch<
    LocalExperts: AxisName,
    Chips: M = Chip,
    const PACK_SLOTS: bool = true,
    First = HbmTensor<i32, Chips, m![1 # 8]>,
    LocalIds = HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
> {
    /// Global expert ID of local expert `0`, in the first lane of an eight-word vector.
    pub first: First,
    /// Local expert ordinals `0..LocalExperts::SIZE`, each in the first word of a pair.
    pub local_ids: LocalIds,
    shape: PhantomData<fn() -> (LocalExperts, Chips)>,
}

#[derive(Clone, Debug)]
struct PrefixRows<const P: usize>;

impl<const P: usize> AxisName for PrefixRows<P> {
    const NAME: Ident = Ident::new("DispatchPrefixRows");
    const SIZE: usize = P;
}

impl<LocalExperts: AxisName, Chips: M, const PACK_SLOTS: bool, First, LocalIds>
    RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
{
    /// Constructs a dispatcher for experts `first..first + LocalExperts::SIZE`.
    pub const fn new(first: First, local_ids: LocalIds) -> Self {
        Self {
            first,
            local_ids,
            shape: PhantomData,
        }
    }

    fn dispatch_prefix_single<Rows: AxisName, TopK: AxisName>(
        &self,
        device: &mut Device,
        routes: &Routes<Rows, TopK, Chips>,
    ) -> Compaction<LocalExperts, Rows, TopK, Chips>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    {
        type Pr1 = Symbol<PrefixRows<1>>;
        type Pr32 = Symbol<PrefixRows<32>>;
        // SAFETY: aliasing outer `Rows` as `1 # Rows` then `1` views row 0 without copying.
        let small_routes: Routes<PrefixRows<1>, TopK, Chips> = unsafe {
            let s_ids_pad: HbmTensor<i32, Chips, m![{ Pr1 } # Rows, TopK, Lane]> =
                routes.indices.view().alias();
            let s_ids: HbmTensor<i32, Chips, m![{ Pr1 }, TopK, Lane]> = s_ids_pad.view().alias();
            let s_wts_pad: HbmTensor<f32, Chips, m![{ Pr1 } # Rows, TopK, Lane]> =
                routes.weights.view().alias();
            let s_wts: HbmTensor<f32, Chips, m![{ Pr1 }, TopK, Lane]> = s_wts_pad.view().alias();
            Routes::new(s_ids.reshape(), s_wts.reshape())
        };
        let mut row_weights = HbmTensor::<f32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();
        let (counts, offsets, active_count, active_experts) = self
            .dispatch_core::<PrefixRows<1>, TopK, _, _, _>(
                device,
                &small_routes,
                |_, hit_raw, wt_raw| (hit_raw, wt_raw),
                |_, hit| {
                    // SAFETY: single-row `hit` (`[1, 1 # 2]`) already holds per-expert counts.
                    unsafe { hit.reshape() }
                },
                |device, wt| {
                    if const { Rows::SIZE >= 32 && Rows::SIZE.is_multiple_of(32) } {
                        let mut padded: DmTensor<
                            f32,
                            Chips,
                            Cluster,
                            m![LocalExperts # ({ Sp<LocalExperts> })],
                            m![{ Pr32 }, Lane],
                        > = DmTensor::new();
                        // SAFETY: pad row 0 to 32 rows (`256 B`) so every expert write is a full HBM write unit.
                        unsafe {
                            wt.view()
                                .reshape::<
                                    Chips,
                                    Cluster,
                                    m![LocalExperts # ({ Sp<LocalExperts> })],
                                    m![{ Pr1 }, Lane],
                                >()
                                .to_dm_view(
                                    &mut device.tdma,
                                    padded.view_mut().reshape::<
                                        Chips,
                                        Cluster,
                                        m![LocalExperts # ({ Sp<LocalExperts> })],
                                        m![{ Pr1 } # ({ Pr32 }), Lane],
                                    >(),
                                );
                            padded.view().to_hbm_view(
                                &mut device.tdma,
                                row_weights
                                    .view_mut()
                                    .reshape::<Chips, m![LocalExperts, { Pr32 } # Rows, Lane]>(),
                            );
                        }
                    } else {
                        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM and HBM.
                        unsafe {
                            wt.view()
                                .reshape::<
                                    Chips,
                                    Cluster,
                                    m![LocalExperts # ({ Sp<LocalExperts> })],
                                    m![{ Pr1 }, Lane],
                                >()
                                .to_hbm_view(
                                    &mut device.tdma,
                                    row_weights
                                        .view_mut()
                                        .reshape::<Chips, m![LocalExperts, { Pr1 } # Rows, Lane]>(),
                                );
                        }
                    }
                },
            );
        Compaction {
            counts,
            offsets,
            gather_indices: HbmTensor::new(),
            combine_weights: HbmTensor::new(),
            active_count,
            active_experts,
            row_weights,
            direct_indices: HbmTensor::new(),
            direct_weights: HbmTensor::new(),
        }
    }

    fn dispatch_prefix<Rows: AxisName, TopK: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        routes: &Routes<Rows, TopK, Chips>,
        live_rows: usize,
        live_hbm: Option<&Value<Chips>>,
    ) -> Compaction<LocalExperts, Rows, TopK, Chips>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    {
        type Pr<const P: usize> = Symbol<PrefixRows<P>>;
        // SAFETY: aliasing outer `R` as `P # R` then `P` views the first `P` contiguous rows without copying.
        let small_routes: Routes<PrefixRows<P>, TopK, Chips> = unsafe {
            let s_ids_pad: HbmTensor<i32, Chips, m![{ Pr<P> } # Rows, TopK, Lane]> =
                routes.indices.view().alias();
            let s_ids: HbmTensor<i32, Chips, m![{ Pr<P> }, TopK, Lane]> = s_ids_pad.view().alias();
            let s_wts_pad: HbmTensor<f32, Chips, m![{ Pr<P> } # Rows, TopK, Lane]> =
                routes.weights.view().alias();
            let s_wts: HbmTensor<f32, Chips, m![{ Pr<P> }, TopK, Lane]> = s_wts_pad.view().alias();
            Routes::new(s_ids.reshape(), s_wts.reshape())
        };
        let mut row_weights = HbmTensor::<f32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();
        let (counts, offsets, active_count, active_experts) = self
            .dispatch_core::<PrefixRows<P>, TopK, _, _, _>(
                device,
                &small_routes,
                |device, hit_raw, wt_raw| {
                    mask_tail_rows(device, hit_raw, wt_raw, live_rows, live_hbm)
                },
                |device, hit| reduce_row_counts(device, hit),
                |device, wt| {
                    if const { P < 32 && Rows::SIZE >= 32 && Rows::SIZE.is_multiple_of(32) } {
                        let mut padded: DmTensor<
                            f32,
                            Chips,
                            Cluster,
                            m![LocalExperts # ({ Sp<LocalExperts> })],
                            m![{ Pr<32> }, Lane],
                        > = DmTensor::new();
                        // SAFETY: pad `P` rows to 32 rows (`256 B`) so every expert write is a full HBM write unit.
                        unsafe {
                            wt.view()
                                .reshape::<
                                    Chips,
                                    Cluster,
                                    m![LocalExperts # ({ Sp<LocalExperts> })],
                                    m![{ Pr<P> }, Lane],
                                >()
                                .to_dm_view(
                                    &mut device.tdma,
                                    padded.view_mut().reshape::<
                                        Chips,
                                        Cluster,
                                        m![LocalExperts # ({ Sp<LocalExperts> })],
                                        m![{ Pr<P> } # ({ Pr<32> }), Lane],
                                    >(),
                                );
                            padded.view().to_hbm_view(
                                &mut device.tdma,
                                row_weights
                                    .view_mut()
                                    .reshape::<Chips, m![LocalExperts, { Pr<32> } # Rows, Lane]>(),
                            );
                        }
                    } else {
                        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM and HBM.
                        unsafe {
                            wt.view()
                                .reshape::<
                                    Chips,
                                    Cluster,
                                    m![LocalExperts # ({ Sp<LocalExperts> })],
                                    m![{ Pr<P> }, Lane],
                                >()
                                .to_hbm_view(
                                    &mut device.tdma,
                                    row_weights
                                        .view_mut()
                                        .reshape::<Chips, m![LocalExperts, { Pr<P> } # Rows, Lane]>(),
                                );
                        }
                    }
                },
            );
        Compaction {
            counts,
            offsets,
            gather_indices: HbmTensor::new(),
            combine_weights: HbmTensor::new(),
            active_count,
            active_experts,
            row_weights,
            direct_indices: HbmTensor::new(),
            direct_weights: HbmTensor::new(),
        }
    }

    fn dispatch_core<Rows: AxisName, TopK: AxisName, MaskRows, ReduceCounts, StoreWt>(
        &self,
        device: &mut Device,
        routes: &Routes<Rows, TopK, Chips>,
        mask_rows: MaskRows,
        reduce_counts: ReduceCounts,
        store_wt: StoreWt,
    ) -> (
        ExpertCounts<i32, LocalExperts, Chips>,
        ExpertCounts<i32, LocalExperts, Chips>,
        Value<Chips>,
        ExpertCounts<i32, LocalExperts, Chips>,
    )
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
        MaskRows: FnOnce(
            &mut Device,
            RowTable<i32, LocalExperts, Rows, Chips>,
            RowTable<f32, LocalExperts, Rows, Chips>,
        ) -> (
            RowTable<i32, LocalExperts, Rows, Chips>,
            RowTable<f32, LocalExperts, Rows, Chips>,
        ),
        ReduceCounts: FnOnce(
            &mut Device,
            RowTable<i32, LocalExperts, Rows, Chips>,
        ) -> ExpertLane<i32, LocalExperts, Chips>,
        StoreWt: FnOnce(&mut Device, &RowTable<f32, LocalExperts, Rows, Chips>),
    {
        let mut counts = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let offsets = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let mut active_count = Value::<Chips>::new();
        let mut active_experts = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();

        let first_dm: DmTensor<
            i32,
            Chips,
            Cluster,
            m![LocalExperts # ({ Sp<LocalExperts> })],
            m![1 # 8],
        > = self.first.borrow().to_dm(&mut device.tdma);
        let first_vrf = scalar::register(device, &first_dm);

        let local_dm: ExpertLane<i32, LocalExperts, Chips> =
            load_pairs_dm(device, self.local_ids.borrow());
        let target_dm: ExpertSlice<i32, LocalExperts, Chips> = device
            .main
            .begin(local_dm.view())
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &first_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let target_vrf: ExpertOp<i32, LocalExperts, Chips> = device
            .sub
            .begin(target_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let ids_dm: AllChoices<i32, LocalExperts, Rows, TopK, Chips> =
            load_routes_broadcast_dm(device, &routes.indices);
        let wts_dm: AllChoices<f32, LocalExperts, Rows, TopK, Chips> =
            load_routes_broadcast_dm(device, &routes.weights);

        type CView<R, K> =
            m![R / ({ Mc<R, K> }) = 1 # (R / ({ Mc<R, K> })), R % ({ Mc<R, K> }), K, 1 # 2];
        type RMut<R, K> =
            m![R / ({ Mc<R, K> }) = 1 #{!} (R / ({ Mc<R, K> })), R % ({ Mc<R, K> }), 1 # 2];
        let mut hit_raw: RowTable<i32, LocalExperts, Rows, Chips> = DmTensor::new();
        let mut wt_raw: RowTable<f32, LocalExperts, Rows, Chips> = DmTensor::new();
        #[unroll]
        for chunk in 0..(Rows::SIZE / MatchChunk::<Rows, TopK>::SIZE) {
            let ids_chunk = ids_dm
                .view()
                .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, CView<Rows, TopK>>(chunk);
            let wts_chunk = wts_dm
                .view()
                .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, CView<Rows, TopK>>(chunk);
            let wts_vrf: ChunkChoiceOp<f32, LocalExperts, Rows, TopK, Chips> = device
                .sub
                .begin(wts_chunk)
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .to_vrf();
            let diff: ChunkChoices<i32, LocalExperts, Rows, TopK, Chips> = device
                .main
                .begin(ids_chunk)
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            device
                .main
                .begin(diff.view())
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<TopK, m![Rows % ({ Mc<Rows, TopK> })], m![1 # 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    hit_raw
                        .view_mut()
                        .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, RMut<Rows, TopK>>(chunk),
                );
            device
                .main
                .begin(diff.view())
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<f32>()
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &wts_vrf))
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<TopK, m![Rows % ({ Mc<Rows, TopK> })], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    wt_raw
                        .view_mut()
                        .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, RMut<Rows, TopK>>(chunk),
                );
        }

        let (hit, wt) = mask_rows(device, hit_raw, wt_raw);

        store_wt(device, &wt);

        let counts_pair = reduce_counts(device, hit);
        let mut counts_staged: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, Lane]> =
            DmTensor::new();
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM; staging into 1 slice avoids 128 unaligned 8-byte HBM writes.
        unsafe {
            counts_pair
                .view()
                .reshape::<Chips, Cluster, m![LocalExperts # ({ Sp<LocalExperts> })], m![Lane]>()
        }
        .to_dm_view(&mut device.tdma, counts_staged.view_mut());
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM.
        unsafe {
            counts_staged.view().to_hbm_view(
                &mut device.tdma,
                counts.view_mut().reshape::<Chips, m![LocalExperts, Lane]>(),
            );
        }

        let active_sum: DmTensor<i32, Chips, Cluster, m![1 # ({ Sp<LocalExperts> })], m![1 # 2]> =
            device
                .main
                .begin(counts_pair.view())
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
                .vector_inter_slice_reduce::<m![1 # ({ Sp<LocalExperts> })], m![1]>(
                    InterSliceReduceOpI32::AddSat,
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        let active_hbm: HbmTensor<i32, Chips, m![1 # 2]> = active_sum.to_hbm(&mut device.tdma);
        active_hbm
            .view()
            .to_hbm_view(&mut device.tdma, active_count.view_mut());
        let num_active = active_count.extent::<m![LocalExperts]>();

        // SAFETY: `counts_staged` already holds `[LocalExperts, Lane]` on slice 0 without an HBM round-trip.
        let counts_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> =
            unsafe { counts_staged.reshape() };
        let ids_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> = {
            // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM and DM.
            let dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, Lane]> = unsafe {
                self.local_ids
                    .borrow()
                    .view()
                    .reshape::<Chips, m![LocalExperts, Lane]>()
                    .to_dm(&mut device.tdma)
            };
            // SAFETY: Inverse of the contiguous pair reshape above.
            unsafe { dm.reshape() }
        };
        let ids_vec_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 8]> =
            device
                .sub
                .begin(ids_vec.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .to_vrf();
        let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);
        let mut eligible: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> =
            device
                .main
                .begin(counts_vec.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(not_matched, LocalExperts::SIZE as i32),
                )
                .vector_fxp(FxpBinaryOp::AddFxp, &ids_vec_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        let mut active_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> =
            DmTensor::new();
        for slot in 0..num_active {
            device
                .main
                .begin(eligible.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<LocalExperts, m![1], m![1 # 4]>(
                    IntraSliceReduceOpI32::Min,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    active_dm
                        .view_mut()
                        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 #{!} (LocalExperts), 1 # 2]>(
                            slot,
                        ),
                );
            let best_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
                .sub
                .begin(
                    active_dm
                        .view()
                        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), 1 # 2]>(
                            slot,
                        ),
                )
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let diff: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> = device
                .main
                .begin(eligible.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let prev_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 8]> =
                device
                    .sub
                    .begin(eligible.view())
                    .fetch::<m![LocalExperts], m![1 # 2]>()
                    .collect::<m![LocalExperts], m![1 # 8]>()
                    .to_vrf();
            eligible = device
                .main
                .begin(diff.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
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
                    Branched::imm(MATCHED, LocalExperts::SIZE as i32).rf(not_matched, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        }
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM and HBM.
        unsafe {
            active_dm
                .view()
                .reshape::<Chips, Cluster, m![1 # 256], m![LocalExperts, Lane]>()
                .to_hbm_view(
                    &mut device.tdma,
                    active_experts
                        .view_mut()
                        .reshape::<Chips, m![LocalExperts, Lane]>(),
                );
        }
        (counts, offsets, active_count, active_experts)
    }

    fn dispatch<Rows: AxisName, TopK: AxisName>(
        &self,
        device: &mut Device,
        routes: &Routes<Rows, TopK, Chips>,
        live_rows: usize,
        live_hbm: Option<&Value<Chips>>,
    ) -> Compaction<LocalExperts, Rows, TopK, Chips>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
        PackSlotsDispatch<PACK_SLOTS>: PackSlotsRun,
    {
        if const { !PACK_SLOTS && Rows::SIZE > 1 } && live_rows == 1 {
            self.dispatch_prefix_single::<Rows, TopK>(device, routes)
        } else if const { !PACK_SLOTS && Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) }
            && live_rows > 0
            && live_rows <= 8
        {
            self.dispatch_prefix::<Rows, TopK, 8>(device, routes, live_rows, live_hbm)
        } else if const { !PACK_SLOTS && Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) }
            && live_rows > 0
            && live_rows <= 16
        {
            self.dispatch_prefix::<Rows, TopK, 16>(device, routes, live_rows, live_hbm)
        } else if const { !PACK_SLOTS && Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64) }
            && live_rows > 0
            && live_rows <= 64
        {
            self.dispatch_prefix::<Rows, TopK, 64>(device, routes, live_rows, live_hbm)
        } else {
            self.dispatch_full(device, routes, live_rows, live_hbm)
        }
    }

    fn dispatch_full<Rows: AxisName, TopK: AxisName>(
        &self,
        device: &mut Device,
        routes: &Routes<Rows, TopK, Chips>,
        live_rows: usize,
        live_hbm: Option<&Value<Chips>>,
    ) -> Compaction<LocalExperts, Rows, TopK, Chips>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
        PackSlotsDispatch<PACK_SLOTS>: PackSlotsRun,
    {
        const {
            assert!(LocalExperts::SIZE > 0 && LocalExperts::SIZE <= 256);
            assert!(LocalExperts::SIZE.is_power_of_two());
            assert!(Rows::SIZE > 0 && (!PACK_SLOTS || Rows::SIZE <= 256));
            assert!(Rows::SIZE.is_power_of_two());
            assert!(TopK::SIZE > 0);
        }

        let (direct_indices, direct_weights) = if const { PACK_SLOTS } {
            (
                copy_routes_hbm(device, &routes.indices),
                copy_routes_hbm(device, &routes.weights),
            )
        } else {
            (
                HbmTensor::<i32, Chips, m![Rows, TopK, 1 # 2]>::new(),
                HbmTensor::<f32, Chips, m![Rows, TopK, 1 # 2]>::new(),
            )
        };

        let mut counts = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let mut offsets = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let mut gather_indices = HbmTensor::<i32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();
        let mut combine_weights = HbmTensor::<f32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();
        let mut active_count = Value::<Chips>::new();
        let mut active_experts = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let mut row_weights = HbmTensor::<f32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();

        if live_rows == 0 {
            let seed: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> =
                self.first.borrow().to_dm(&mut device.tdma);
            let zero_hbm: HbmTensor<i32, Chips, m![1 # 2]> = device
                .main
                .begin(seed.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit::<m![1 # 2]>()
                .to_hbm(&mut device.tdma);
            zero_hbm
                .view()
                .to_hbm_view(&mut device.tdma, active_count.view_mut());
            return Compaction {
                counts,
                offsets,
                gather_indices,
                combine_weights,
                active_count,
                active_experts,
                row_weights,
                direct_indices,
                direct_weights,
            };
        }

        let first_dm: DmTensor<i32, Chips, Cluster, m![{ Sp<LocalExperts> }], m![1 # 8]> =
            self.first.borrow().to_dm(&mut device.tdma);
        // SAFETY: Every slice holds `first`; relabel to the local-expert slice axis.
        let first_dm: ExpertSlice<i32, LocalExperts, Chips> = unsafe { first_dm.reshape() };
        let first_vrf = scalar::register(device, &first_dm);

        let local_dm: ExpertLane<i32, LocalExperts, Chips> =
            load_pairs_dm(device, self.local_ids.borrow());
        let target_dm: ExpertSlice<i32, LocalExperts, Chips> = device
            .main
            .begin(local_dm.view())
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &first_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let target_vrf: ExpertOp<i32, LocalExperts, Chips> = device
            .sub
            .begin(target_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let ids_dm: AllChoices<i32, LocalExperts, Rows, TopK, Chips> =
            load_routes_broadcast_dm(device, &routes.indices);
        let wts_dm: AllChoices<f32, LocalExperts, Rows, TopK, Chips> =
            load_routes_broadcast_dm(device, &routes.weights);

        type CView<R, K> =
            m![R / ({ Mc<R, K> }) = 1 # (R / ({ Mc<R, K> })), R % ({ Mc<R, K> }), K, 1 # 2];
        type RMut<R, K> =
            m![R / ({ Mc<R, K> }) = 1 #{!} (R / ({ Mc<R, K> })), R % ({ Mc<R, K> }), 1 # 2];
        let mut hit_raw: RowTable<i32, LocalExperts, Rows, Chips> = DmTensor::new();
        let mut wt_raw: RowTable<f32, LocalExperts, Rows, Chips> = DmTensor::new();
        #[unroll]
        for chunk in 0..(Rows::SIZE / MatchChunk::<Rows, TopK>::SIZE) {
            let ids_chunk = ids_dm
                .view()
                .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, CView<Rows, TopK>>(chunk);
            let wts_chunk = wts_dm
                .view()
                .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, CView<Rows, TopK>>(chunk);
            let wts_vrf: ChunkChoiceOp<f32, LocalExperts, Rows, TopK, Chips> = device
                .sub
                .begin(wts_chunk)
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .to_vrf();
            let diff: ChunkChoices<i32, LocalExperts, Rows, TopK, Chips> = device
                .main
                .begin(ids_chunk)
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            device
                .main
                .begin(diff.view())
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<TopK, m![Rows % ({ Mc<Rows, TopK> })], m![1 # 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    hit_raw
                        .view_mut()
                        .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, RMut<Rows, TopK>>(chunk),
                );
            device
                .main
                .begin(diff.view())
                .fetch::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 2]>()
                .collect::<m![Rows % ({ Mc<Rows, TopK> }), TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<f32>()
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &wts_vrf))
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<TopK, m![Rows % ({ Mc<Rows, TopK> })], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    wt_raw
                        .view_mut()
                        .tile::<m![Rows / ({ Mc<Rows, TopK> })], 1, RMut<Rows, TopK>>(chunk),
                );
        }

        let (hit, wt) = if let Some(count) = live_hbm {
            if live_rows == Rows::SIZE {
                (hit_raw, wt_raw)
            } else {
                let row_ids = build_iota::<Rows, m![LocalExperts # ({ Sp<LocalExperts> })], Chips>(
                    device, &hit_raw,
                );
                let live_hbm_pkt: HbmTensor<i32, Chips, m![1 # 8]> = count.to_hbm(&mut device.tdma);
                let live_pkt: DmTensor<i32, Chips, Cluster, m![{ Sp<LocalExperts> }], m![1 # 8]> =
                    live_hbm_pkt.to_dm(&mut device.tdma);
                // SAFETY: Every slice holds `live_rows`; relabel to local-expert slices.
                let live_dm: ExpertSlice<i32, LocalExperts, Chips> = unsafe { live_pkt.reshape() };
                let live_vrf = scalar::register(device, &live_dm);
                let row_diff: RowTable<i32, LocalExperts, Rows, Chips> = device
                    .main
                    .begin(row_ids.view())
                    .fetch::<m![Rows], m![1 # 2]>()
                    .collect::<m![Rows], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &live_vrf)
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit();
                let valid_mask: RowTable<i32, LocalExperts, Rows, Chips> = device
                    .main
                    .begin(row_diff.view())
                    .fetch::<m![Rows], m![1 # 2]>()
                    .collect::<m![Rows], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, -1))
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit();
                let mut masked_hit: RowTable<i32, LocalExperts, Rows, Chips> = DmTensor::new();
                let mut masked_wt: RowTable<f32, LocalExperts, Rows, Chips> = DmTensor::new();
                for chunk in 0..Rows::SIZE / MatchChunk::<Rows, TopK>::SIZE {
                    let valid_vrf: VrfTensor<
                        i32,
                        Chips,
                        Cluster,
                        m![LocalExperts # ({ Sp<LocalExperts> })],
                        m![Rows % ({ Mc<Rows, TopK> }), 1 # 8],
                    > = device
                        .sub
                        .begin(valid_mask.view().tile::<
                            m![Rows / ({ Mc<Rows, TopK> })],
                            1,
                            m![Rows / ({ Mc<Rows, TopK> }) = 1 # (Rows / ({ Mc<Rows, TopK> })), Rows % ({ Mc<Rows, TopK> }), 1 # 2],
                        >(chunk))
                        .fetch::<m![Rows % ({ Mc<Rows, TopK> })], m![1 # 2]>()
                        .collect::<m![Rows % ({ Mc<Rows, TopK> })], m![1 # 8]>()
                        .to_vrf();
                    device
                        .main
                        .begin(hit_raw.view().tile::<
                            m![Rows / ({ Mc<Rows, TopK> })],
                            1,
                            m![Rows / ({ Mc<Rows, TopK> }) = 1 # (Rows / ({ Mc<Rows, TopK> })), Rows % ({ Mc<Rows, TopK> }), 1 # 2],
                        >(chunk))
                        .fetch::<m![Rows % ({ Mc<Rows, TopK> })], m![1 # 2]>()
                        .collect::<m![Rows % ({ Mc<Rows, TopK> })], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_logic(LogicBinaryOpI32::BitAnd, &valid_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 2]>()
                        .commit_view(masked_hit.view_mut().tile::<
                            m![Rows / ({ Mc<Rows, TopK> })],
                            1,
                            RMut<Rows, TopK>,
                        >(chunk));
                    device
                        .main
                        .begin(wt_raw.view().tile::<
                            m![Rows / ({ Mc<Rows, TopK> })],
                            1,
                            m![Rows / ({ Mc<Rows, TopK> }) = 1 # (Rows / ({ Mc<Rows, TopK> })), Rows % ({ Mc<Rows, TopK> }), 1 # 2],
                        >(chunk))
                        .fetch::<m![Rows % ({ Mc<Rows, TopK> })], m![1 # 2]>()
                        .collect::<m![Rows % ({ Mc<Rows, TopK> })], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_reinterpret::<i32>()
                        .vector_logic(LogicBinaryOpI32::BitAnd, &valid_vrf)
                        .vector_reinterpret::<f32>()
                        .vector_final()
                        .commit_trim::<m![1 # 2]>()
                        .commit_view(masked_wt.view_mut().tile::<
                            m![Rows / ({ Mc<Rows, TopK> })],
                            1,
                            RMut<Rows, TopK>,
                        >(chunk));
                }
                (masked_hit, masked_wt)
            }
        } else {
            (hit_raw, wt_raw)
        };

        store_slots_hbm(device, &wt, &mut row_weights);

        let counts_dm: ExpertSlice<i32, LocalExperts, Chips> = device
            .main
            .begin(hit.view())
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let counts_pair: ExpertLane<i32, LocalExperts, Chips> = device
            .main
            .begin(counts_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let mut counts_staged: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, Lane]> =
            DmTensor::new();
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM; staging into 1 slice avoids 128 unaligned 8-byte HBM writes.
        unsafe {
            counts_pair
                .view()
                .reshape::<Chips, Cluster, m![LocalExperts # ({ Sp<LocalExperts> })], m![Lane]>()
        }
        .to_dm_view(&mut device.tdma, counts_staged.view_mut());
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM.
        unsafe {
            counts_staged.view().to_hbm_view(
                &mut device.tdma,
                counts.view_mut().reshape::<Chips, m![LocalExperts, Lane]>(),
            );
        }

        let active_sum: DmTensor<i32, Chips, Cluster, m![1 # ({ Sp<LocalExperts> })], m![1 # 2]> =
            device
                .main
                .begin(counts_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
                .vector_inter_slice_reduce::<m![1 # ({ Sp<LocalExperts> })], m![1]>(
                    InterSliceReduceOpI32::AddSat,
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        let active_hbm: HbmTensor<i32, Chips, m![1 # 2]> = active_sum.to_hbm(&mut device.tdma);
        active_hbm
            .view()
            .to_hbm_view(&mut device.tdma, active_count.view_mut());
        let num_active = active_count.extent::<m![LocalExperts]>();

        // SAFETY: `counts_staged` already holds `[LocalExperts, Lane]` on slice 0 without an HBM round-trip.
        let counts_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> =
            unsafe { counts_staged.reshape() };
        let ids_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> = {
            // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM and DM.
            let dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, Lane]> = unsafe {
                self.local_ids
                    .borrow()
                    .view()
                    .reshape::<Chips, m![LocalExperts, Lane]>()
                    .to_dm(&mut device.tdma)
            };
            // SAFETY: Inverse of the contiguous pair reshape above.
            unsafe { dm.reshape() }
        };
        let ids_vec_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 8]> =
            device
                .sub
                .begin(ids_vec.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .to_vrf();
        let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);
        let mut eligible: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> =
            device
                .main
                .begin(counts_vec.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(not_matched, LocalExperts::SIZE as i32),
                )
                .vector_fxp(FxpBinaryOp::AddFxp, &ids_vec_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        let mut active_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> =
            DmTensor::new();
        for slot in 0..num_active {
            device
                .main
                .begin(eligible.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<LocalExperts, m![1], m![1 # 4]>(
                    IntraSliceReduceOpI32::Min,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    active_dm
                        .view_mut()
                        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 #{!} (LocalExperts), 1 # 2]>(
                            slot,
                        ),
                );
            let best_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
                .sub
                .begin(
                    active_dm
                        .view()
                        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), 1 # 2]>(
                            slot,
                        ),
                )
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let diff: DmTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 2]> = device
                .main
                .begin(eligible.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let prev_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![LocalExperts, 1 # 8]> =
                device
                    .sub
                    .begin(eligible.view())
                    .fetch::<m![LocalExperts], m![1 # 2]>()
                    .collect::<m![LocalExperts], m![1 # 8]>()
                    .to_vrf();
            eligible = device
                .main
                .begin(diff.view())
                .fetch::<m![LocalExperts], m![1 # 2]>()
                .collect::<m![LocalExperts], m![1 # 8]>()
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
                    Branched::imm(MATCHED, LocalExperts::SIZE as i32).rf(not_matched, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
        }
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM and HBM.
        unsafe {
            active_dm
                .view()
                .reshape::<Chips, Cluster, m![1 # 256], m![LocalExperts, Lane]>()
                .to_hbm_view(
                    &mut device.tdma,
                    active_experts
                        .view_mut()
                        .reshape::<Chips, m![LocalExperts, Lane]>(),
                );
        }
        let local_vrf: ExpertOp<i32, LocalExperts, Chips> = device
            .sub
            .begin(local_dm.view())
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        if const { !PACK_SLOTS } || live_rows <= const { DIRECT_SMALL_MAX_ROWS as usize } {
            return Compaction {
                counts,
                offsets,
                gather_indices,
                combine_weights,
                active_count,
                active_experts,
                row_weights,
                direct_indices,
                direct_weights,
            };
        }

        <PackSlotsDispatch<PACK_SLOTS> as PackSlotsRun>::run::<LocalExperts, Rows, Chips>(
            device,
            self.local_ids.borrow(),
            &counts,
            &local_vrf,
            &hit,
            &wt,
            &mut offsets,
            &mut gather_indices,
            &mut combine_weights,
        );

        Compaction {
            counts,
            offsets,
            gather_indices,
            combine_weights,
            active_count,
            active_experts,
            row_weights,
            direct_indices,
            direct_weights,
        }
    }
}

struct PackSlotsDispatch<const ENABLED: bool>;

trait PackSlotsRun {
    #[allow(clippy::too_many_arguments)]
    fn run<LocalExperts: AxisName, Rows: AxisName, Chips: M>(
        device: &mut Device,
        local_ids: &HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
        counts: &ExpertCounts<i32, LocalExperts, Chips>,
        local_vrf: &ExpertOp<i32, LocalExperts, Chips>,
        hit: &RowTable<i32, LocalExperts, Rows, Chips>,
        wt: &RowTable<f32, LocalExperts, Rows, Chips>,
        offsets: &mut ExpertCounts<i32, LocalExperts, Chips>,
        gather_indices: &mut ExpertSlots<i32, LocalExperts, Rows, Chips>,
        combine_weights: &mut ExpertSlots<f32, LocalExperts, Rows, Chips>,
    );
}

impl PackSlotsRun for PackSlotsDispatch<false> {
    fn run<LocalExperts: AxisName, Rows: AxisName, Chips: M>(
        _: &mut Device,
        _: &HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
        _: &ExpertCounts<i32, LocalExperts, Chips>,
        _: &ExpertOp<i32, LocalExperts, Chips>,
        _: &RowTable<i32, LocalExperts, Rows, Chips>,
        _: &RowTable<f32, LocalExperts, Rows, Chips>,
        _: &mut ExpertCounts<i32, LocalExperts, Chips>,
        _: &mut ExpertSlots<i32, LocalExperts, Rows, Chips>,
        _: &mut ExpertSlots<f32, LocalExperts, Rows, Chips>,
    ) {
    }
}

impl PackSlotsRun for PackSlotsDispatch<true> {
    fn run<LocalExperts: AxisName, Rows: AxisName, Chips: M>(
        device: &mut Device,
        local_ids: &HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
        counts: &ExpertCounts<i32, LocalExperts, Chips>,
        local_vrf: &ExpertOp<i32, LocalExperts, Chips>,
        hit: &RowTable<i32, LocalExperts, Rows, Chips>,
        wt: &RowTable<f32, LocalExperts, Rows, Chips>,
        offsets: &mut ExpertCounts<i32, LocalExperts, Chips>,
        gather_indices: &mut ExpertSlots<i32, LocalExperts, Rows, Chips>,
        combine_weights: &mut ExpertSlots<f32, LocalExperts, Rows, Chips>,
    ) {
        // Exclusive prefix sums across local experts in one slice-parallel reduction.
        let all_counts: RowTable<i32, LocalExperts, LocalExperts, Chips> =
            load_vec_broadcast_dm(device, counts);
        let all_counts_vrf: VrfTensor<
            i32,
            Chips,
            Cluster,
            m![LocalExperts # ({ Sp<LocalExperts> })],
            m![LocalExperts, 1 # 8],
        > = device
            .sub
            .begin(all_counts.view())
            .fetch::<m![LocalExperts], m![1 # 2]>()
            .collect::<m![LocalExperts], m![1 # 8]>()
            .to_vrf();
        let all_ids: RowTable<i32, LocalExperts, LocalExperts, Chips> =
            load_vec_broadcast_dm(device, local_ids);
        let id_diff: RowTable<i32, LocalExperts, LocalExperts, Chips> = device
            .main
            .begin(all_ids.view())
            .fetch::<m![LocalExperts], m![1 # 2]>()
            .collect::<m![LocalExperts], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, local_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let offsets_pair: ExpertLane<i32, LocalExperts, Chips> = device
            .main
            .begin(id_diff.view())
            .fetch::<m![LocalExperts], m![1 # 2]>()
            .collect::<m![LocalExperts], m![1 # 8]>()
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
                Branched::rf(MATCHED, &all_counts_vrf),
            )
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<LocalExperts, m![1], m![1 # 4]>(
                IntraSliceReduceOpI32::AddSat,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        store_pairs_hbm(device, &offsets_pair, offsets);

        // Dense slot compaction per expert via O(log^2 Rows) slice-parallel bitonic sort.
        let row_ids =
            build_iota::<Rows, m![LocalExperts # ({ Sp<LocalExperts> })], Chips>(device, hit);
        let row_ids_vrf: VrfTensor<
            i32,
            Chips,
            Cluster,
            m![LocalExperts # ({ Sp<LocalExperts> })],
            m![Rows, 1 # 8],
        > = device
            .sub
            .begin(row_ids.view())
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .to_vrf();
        let mut keys_dm: RowTable<i32, LocalExperts, Rows, Chips> = device
            .main
            .begin(hit.view())
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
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
                Branched::imm(MATCHED, Rows::SIZE as i32),
            )
            .vector_fxp(FxpBinaryOp::AddFxp, &row_ids_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let mut wt_bits: RowTable<i32, LocalExperts, Rows, Chips> = device
            .main
            .begin(wt.view())
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_reinterpret::<i32>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        bitonic_sort::<Rows, m![LocalExperts # ({ Sp<LocalExperts> })], Chips>(
            device,
            &mut keys_dm,
            Some(&mut wt_bits),
        );
        let sorted_wt: RowTable<f32, LocalExperts, Rows, Chips> = device
            .main
            .begin(wt_bits.view())
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_reinterpret::<f32>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        store_slots_hbm(device, &keys_dm, gather_indices);
        store_slots_hbm(device, &sorted_wt, combine_weights);
    }
}

/// Runtime live-row compaction switching automatically between direct and wave-compacted paths.
impl<
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
    const PACK_SLOTS: bool,
    First,
    LocalIds,
> !Op<(&Routes<Rows, TopK, Chips>, &Value<Chips>)>
    for RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
{
}

impl<
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
    const PACK_SLOTS: bool,
    First,
    LocalIds,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&Routes<Rows, TopK, Chips>, &Value<Chips>), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    PackSlotsDispatch<PACK_SLOTS>: PackSlotsRun,
{
    type Output = Compaction<LocalExperts, Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (routes, count): (&Routes<Rows, TopK, Chips>, &Value<Chips>),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "RouteDispatch executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "RouteDispatch requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "RouteDispatch requires Quant::Inherit or Quant::Bf16"
            );
        }
        let live_rows = count.extent::<m![Rows]>();
        self.dispatch(device, routes, live_rows, Some(count))
    }
}

impl<
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
    const PACK_SLOTS: bool,
    First,
    LocalIds,
    PlainEnvArg: PlainEnv,
> Module<(&Routes<Rows, TopK, Chips>, &Value<Chips>), PlainEnvArg, &mut ()>
    for RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    PackSlotsDispatch<PACK_SLOTS>: PackSlotsRun,
{
    type Output = Compaction<LocalExperts, Rows, TopK, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&Routes<Rows, TopK, Chips>, &Value<Chips>),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

/// Full-envelope compaction over all `Rows::SIZE` rows.
impl<
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
    const PACK_SLOTS: bool,
    First,
    LocalIds,
> !Op<&Routes<Rows, TopK, Chips>>
    for RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
{
}

impl<
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
    const PACK_SLOTS: bool,
    First,
    LocalIds,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Routes<Rows, TopK, Chips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    PackSlotsDispatch<PACK_SLOTS>: PackSlotsRun,
{
    type Output = Compaction<LocalExperts, Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        routes: &Routes<Rows, TopK, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "RouteDispatch executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "RouteDispatch requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "RouteDispatch requires Quant::Inherit or Quant::Bf16"
            );
        }
        self.dispatch(device, routes, Rows::SIZE, None)
    }
}

impl<
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
    const PACK_SLOTS: bool,
    First,
    LocalIds,
    PlainEnvArg: PlainEnv,
> Module<&Routes<Rows, TopK, Chips>, PlainEnvArg, &mut ()>
    for RouteDispatch<LocalExperts, Chips, PACK_SLOTS, First, LocalIds>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    PackSlotsDispatch<PACK_SLOTS>: PackSlotsRun,
{
    type Output = Compaction<LocalExperts, Rows, TopK, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Routes<Rows, TopK, Chips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

/// Pure-Rust routing compaction plan matching [`RouteDispatch`] semantics.
#[derive(Clone, Debug, PartialEq)]
pub struct HostRoutePlan {
    pub mode: DispatchMode,
    pub counts: Vec<usize>,
    pub offsets: Vec<usize>,
    pub gather_indices: Vec<usize>,
    pub combine_weights: Vec<f32>,
}

fn reduce_row_counts<LocalExperts: AxisName, Rows: AxisName, Chips: M>(
    device: &mut Device,
    hit: RowTable<i32, LocalExperts, Rows, Chips>,
) -> ExpertLane<i32, LocalExperts, Chips> {
    device
        .main
        .begin(hit.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit()
}

fn mask_tail_rows<LocalExperts: AxisName, Rows: AxisName, Chips: M>(
    device: &mut Device,
    hit_raw: RowTable<i32, LocalExperts, Rows, Chips>,
    wt_raw: RowTable<f32, LocalExperts, Rows, Chips>,
    live_rows: usize,
    live_hbm: Option<&Value<Chips>>,
) -> (
    RowTable<i32, LocalExperts, Rows, Chips>,
    RowTable<f32, LocalExperts, Rows, Chips>,
) {
    let Some(count) = live_hbm else {
        return (hit_raw, wt_raw);
    };
    if live_rows == Rows::SIZE {
        return (hit_raw, wt_raw);
    }
    let row_ids =
        build_iota::<Rows, m![LocalExperts # ({ Sp<LocalExperts> })], Chips>(device, &hit_raw);
    let live_hbm_pkt: HbmTensor<i32, Chips, m![1 # 8]> = count.to_hbm(&mut device.tdma);
    let live_dm: ExpertSlice<i32, LocalExperts, Chips> = live_hbm_pkt.to_dm(&mut device.tdma);
    let live_vrf = scalar::register(device, &live_dm);
    let row_diff: RowTable<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(row_ids.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &live_vrf)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let valid_mask: RowTable<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(row_diff.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, -1))
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let valid_vrf: VrfTensor<
        i32,
        Chips,
        Cluster,
        m![LocalExperts # ({ Sp<LocalExperts> })],
        m![Rows, 1 # 8],
    > = device
        .sub
        .begin(valid_mask.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .to_vrf();
    let masked_hit: RowTable<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(hit_raw.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, &valid_vrf)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let masked_wt: RowTable<f32, LocalExperts, Rows, Chips> = device
        .main
        .begin(wt_raw.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, &valid_vrf)
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    (masked_hit, masked_wt)
}

fn copy_routes_hbm<D: MaterializableScalar, Rows: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    src: &RouteSlots<D, Rows, TopK, Chips>,
) -> RouteSlots<D, Rows, TopK, Chips> {
    let mut dst = HbmTensor::<D, Chips, m![Rows, TopK, Lane]>::new();
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM.
    unsafe { src.view().reshape::<Chips, m![Rows, TopK, Lane]>() }
        .to_hbm_view(&mut device.tdma, dst.view_mut());
    // SAFETY: Inverse of the contiguous pair reshape above.
    unsafe { dst.reshape() }
}

fn load_routes_broadcast_dm<
    D: MaterializableScalar,
    LocalExperts: AxisName,
    Rows: AxisName,
    TopK: AxisName,
    Chips: M,
>(
    device: &mut Device,
    src: &RouteSlots<D, Rows, TopK, Chips>,
) -> AllChoices<D, LocalExperts, Rows, TopK, Chips> {
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM and DM.
    let dm: DmTensor<
        D,
        Chips,
        Cluster,
        m![LocalExperts # ({ Sp<LocalExperts> })],
        m![Rows, TopK, Lane],
    > = unsafe {
        src.view()
            .reshape::<Chips, m![Rows, TopK, Lane]>()
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Inverse of the contiguous pair reshape above.
    unsafe { dm.reshape() }
}

fn load_pairs_dm<D: MaterializableScalar, E: AxisName, Chips: M>(
    device: &mut Device,
    src: &HbmTensor<D, Chips, m![E, 1 # 2]>,
) -> DmTensor<D, Chips, Cluster, m![E # ({ Sp<E> })], m![1 # 2]> {
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM and DM.
    let dm: DmTensor<D, Chips, Cluster, m![E # ({ Sp<E> })], m![Lane]> = unsafe {
        src.view()
            .reshape::<Chips, m![E, Lane]>()
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Inverse of the contiguous pair reshape above.
    unsafe { dm.reshape() }
}

fn store_pairs_hbm<D: MaterializableScalar, E: AxisName, Chips: M>(
    device: &mut Device,
    src: &DmTensor<D, Chips, Cluster, m![E # ({ Sp<E> })], m![1 # 2]>,
    dst: &mut HbmTensor<D, Chips, m![E, 1 # 2]>,
) {
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots; staging into 1 slice turns `E` 8-byte writes into 1 burst.
    let mut staged: DmTensor<D, Chips, Cluster, m![1 # 256], m![E, Lane]> = DmTensor::new();
    unsafe {
        src.view()
            .reshape::<Chips, Cluster, m![E # ({ Sp<E> })], m![Lane]>()
    }
    .to_dm_view(&mut device.tdma, staged.view_mut());
    unsafe {
        staged.view().to_hbm_view(
            &mut device.tdma,
            dst.view_mut().reshape::<Chips, m![E, Lane]>(),
        );
    }
}

fn load_vec_broadcast_dm<D: MaterializableScalar, E: AxisName, N: AxisName, Chips: M>(
    device: &mut Device,
    src: &HbmTensor<D, Chips, m![N, 1 # 2]>,
) -> RowTable<D, E, N, Chips> {
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM and DM.
    let dm: DmTensor<D, Chips, Cluster, m![{ Sp<E> }], m![N, Lane]> = unsafe {
        src.view()
            .reshape::<Chips, m![N, Lane]>()
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Every slice holds the full `[N, Lane]` vector; relabel slice axis and restore `1 # 2`.
    unsafe { dm.reshape() }
}

fn store_slots_hbm<D: MaterializableScalar, E: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    src: &RowTable<D, E, R, Chips>,
    dst: &mut ExpertSlots<D, E, R, Chips>,
) {
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM and HBM.
    unsafe {
        src.view()
            .reshape::<Chips, Cluster, m![E # ({ Sp<E> })], m![R, Lane]>()
            .to_hbm_view(
                &mut device.tdma,
                dst.view_mut().reshape::<Chips, m![E, R, Lane]>(),
            );
    }
}

fn build_iota<N: AxisName, Sl: M, Chips: M>(
    device: &mut Device,
    seed: &DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>,
) -> DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]> {
    let mut ids: DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]> = device
        .main
        .begin(seed.view())
        .fetch::<m![N], m![1 # 2]>()
        .collect::<m![N], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    add_bit::<N, Sl, Chips, 1>(device, &mut ids);
    add_bit::<N, Sl, Chips, 2>(device, &mut ids);
    add_bit::<N, Sl, Chips, 4>(device, &mut ids);
    add_bit::<N, Sl, Chips, 8>(device, &mut ids);
    add_bit::<N, Sl, Chips, 16>(device, &mut ids);
    add_bit::<N, Sl, Chips, 32>(device, &mut ids);
    add_bit::<N, Sl, Chips, 64>(device, &mut ids);
    add_bit::<N, Sl, Chips, 128>(device, &mut ids);
    add_bit::<N, Sl, Chips, 256>(device, &mut ids);
    add_bit::<N, Sl, Chips, 512>(device, &mut ids);
    ids
}

fn add_bit<N: AxisName, Sl: M, Chips: M, const S: usize>(
    device: &mut Device,
    ids: &mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>,
) {
    if const { N::SIZE >= 2 * S } {
        type OutA<N, const S: usize> = Symbol<Outer<N, S>>;
        type InA<N, const S: usize> = Symbol<Inner<N, S>>;
        type Split<N, const S: usize> = m![{ OutA<N, S> }, Two, { InA<N, S> }, 1 # 2];
        type HalfView<N, const S: usize> = m![{ OutA<N, S> }, Two = 1 # 2, { InA<N, S> }, 1 # 2];
        type HalfMut<N, const S: usize> = m![{ OutA<N, S> }, Two = 1 #{!} 2, { InA<N, S> }, 1 # 2];

        let mut next: DmTensor<i32, Chips, Cluster, Sl, Split<N, S>> = DmTensor::new();
        // SAFETY: `Outer * 2 * Inner == N` for power-of-two `N >= 2 * S`.
        let src = unsafe { ids.view().reshape::<Chips, Cluster, Sl, Split<N, S>>() };
        device
            .main
            .begin(src.tile::<m![Two], 1, HalfView<N, S>>(0))
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(next.view_mut().tile::<m![Two], 1, HalfMut<N, S>>(0));
        device
            .main
            .begin(src.tile::<m![Two], 1, HalfView<N, S>>(1))
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitOr, S as i32)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(next.view_mut().tile::<m![Two], 1, HalfMut<N, S>>(1));
        // SAFETY: Inverse of the split reshape above.
        *ids = unsafe { next.reshape() };
    }
}

fn build_desc<N: AxisName, Sl: M, Chips: M, const B: usize>(
    device: &mut Device,
    seed: &DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>,
) -> DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]> {
    type OutA<N, const B: usize> = Symbol<Outer<N, B>>;
    type InA<N, const B: usize> = Symbol<Inner<N, B>>;
    type Split<N, const B: usize> = m![{ OutA<N, B> }, Two, { InA<N, B> }, 1 # 2];
    type HalfView<N, const B: usize> = m![{ OutA<N, B> }, Two = 1 # 2, { InA<N, B> }, 1 # 2];
    type HalfMut<N, const B: usize> = m![{ OutA<N, B> }, Two = 1 #{!} 2, { InA<N, B> }, 1 # 2];

    let mut desc: DmTensor<i32, Chips, Cluster, Sl, Split<N, B>> = DmTensor::new();
    // SAFETY: `Outer * 2 * Inner == N` when `N >= 2 * B`.
    let src = unsafe { seed.view().reshape::<Chips, Cluster, Sl, Split<N, B>>() };
    device
        .main
        .begin(src.tile::<m![Two], 1, HalfView<N, B>>(0))
        .fetch::<m![{ OutA<N, B> }, { InA<N, B> }], m![1 # 2]>()
        .collect::<m![{ OutA<N, B> }, { InA<N, B> }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(desc.view_mut().tile::<m![Two], 1, HalfMut<N, B>>(0));
    device
        .main
        .begin(src.tile::<m![Two], 1, HalfView<N, B>>(1))
        .fetch::<m![{ OutA<N, B> }, { InA<N, B> }], m![1 # 2]>()
        .collect::<m![{ OutA<N, B> }, { InA<N, B> }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, -1)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(desc.view_mut().tile::<m![Two], 1, HalfMut<N, B>>(1));
    // SAFETY: Inverse of the split reshape above.
    unsafe { desc.reshape() }
}

fn compare_swap<N: AxisName, Sl: M, Chips: M, const S: usize>(
    device: &mut Device,
    keys: &mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>,
    vals: Option<&mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>>,
    desc: Option<&DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>>,
) {
    if const { N::SIZE >= 2 * S } {
        type OutA<N, const S: usize> = Symbol<Outer<N, S>>;
        type InA<N, const S: usize> = Symbol<Inner<N, S>>;
        type Split<N, const S: usize> = m![{ OutA<N, S> }, Two, { InA<N, S> }, 1 # 2];
        type HalfView<N, const S: usize> = m![{ OutA<N, S> }, Two = 1 # 2, { InA<N, S> }, 1 # 2];
        type HalfMut<N, const S: usize> = m![{ OutA<N, S> }, Two = 1 #{!} 2, { InA<N, S> }, 1 # 2];
        type HalfDm<C, Sl, N, const S: usize> =
            DmTensor<i32, C, Cluster, Sl, m![{ OutA<N, S> }, { InA<N, S> }, 1 # 2]>;
        type HalfVrf<C, Sl, N, const S: usize> =
            VrfTensor<i32, C, Cluster, Sl, m![{ OutA<N, S> }, { InA<N, S> }, 1 # 8]>;

        // SAFETY: `Outer * 2 * Inner == N` for power-of-two `N >= 2 * S`.
        let k_split = unsafe { keys.view().reshape::<Chips, Cluster, Sl, Split<N, S>>() };
        let k_lo = k_split.tile::<m![Two], 1, HalfView<N, S>>(0);
        let k_hi = k_split.tile::<m![Two], 1, HalfView<N, S>>(1);
        let k_hi_vrf: HalfVrf<Chips, Sl, N, S> = device
            .sub
            .begin(k_hi.clone())
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .to_vrf();
        let diff: HalfDm<Chips, Sl, N, S> = device
            .main
            .begin(k_lo.clone())
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &k_hi_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let swap: HalfDm<Chips, Sl, N, S> = if let Some(desc_dm) = desc {
            // SAFETY: `desc_dm` matches `keys`'s layout.
            let d_lo = unsafe { desc_dm.view().reshape::<Chips, Cluster, Sl, Split<N, S>>() }
                .tile::<m![Two], 1, HalfView<N, S>>(0);
            let d_vrf: HalfVrf<Chips, Sl, N, S> = device
                .sub
                .begin(d_lo)
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .to_vrf();
            device
                .main
                .begin(diff.view())
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, -1))
                .vector_logic(LogicBinaryOpI32::BitXor, &d_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        } else {
            device
                .main
                .begin(diff.view())
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, -1))
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        };
        let swap_vrf: HalfVrf<Chips, Sl, N, S> = device
            .sub
            .begin(swap.view())
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .to_vrf();

        let delta_k: HalfDm<Chips, Sl, N, S> = device
            .main
            .begin(k_lo.clone())
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitXor, &k_hi_vrf)
            .vector_logic(LogicBinaryOpI32::BitAnd, &swap_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let delta_k_vrf: HalfVrf<Chips, Sl, N, S> = device
            .sub
            .begin(delta_k.view())
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .to_vrf();
        let mut next_k: DmTensor<i32, Chips, Cluster, Sl, Split<N, S>> = DmTensor::new();
        device
            .main
            .begin(k_lo)
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitXor, &delta_k_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(next_k.view_mut().tile::<m![Two], 1, HalfMut<N, S>>(0));
        device
            .main
            .begin(k_hi)
            .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
            .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitXor, &delta_k_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(next_k.view_mut().tile::<m![Two], 1, HalfMut<N, S>>(1));
        // SAFETY: Inverse of the split reshape above.
        *keys = unsafe { next_k.reshape() };

        if let Some(v) = vals {
            // SAFETY: `Outer * 2 * Inner == N` for power-of-two `N >= 2 * S`.
            let v_split = unsafe { v.view().reshape::<Chips, Cluster, Sl, Split<N, S>>() };
            let v_lo = v_split.tile::<m![Two], 1, HalfView<N, S>>(0);
            let v_hi = v_split.tile::<m![Two], 1, HalfView<N, S>>(1);
            let v_hi_vrf: HalfVrf<Chips, Sl, N, S> = device
                .sub
                .begin(v_hi.clone())
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .to_vrf();
            let delta_v: HalfDm<Chips, Sl, N, S> = device
                .main
                .begin(v_lo.clone())
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitXor, &v_hi_vrf)
                .vector_logic(LogicBinaryOpI32::BitAnd, &swap_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let delta_v_vrf: HalfVrf<Chips, Sl, N, S> = device
                .sub
                .begin(delta_v.view())
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .to_vrf();
            let mut next_v: DmTensor<i32, Chips, Cluster, Sl, Split<N, S>> = DmTensor::new();
            device
                .main
                .begin(v_lo)
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitXor, &delta_v_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(next_v.view_mut().tile::<m![Two], 1, HalfMut<N, S>>(0));
            device
                .main
                .begin(v_hi)
                .fetch::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 2]>()
                .collect::<m![{ OutA<N, S> }, { InA<N, S> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitXor, &delta_v_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(next_v.view_mut().tile::<m![Two], 1, HalfMut<N, S>>(1));
            // SAFETY: Inverse of the split reshape above.
            *v = unsafe { next_v.reshape() };
        }
    }
}

fn bitonic_block<N: AxisName, Sl: M, Chips: M, const B: usize>(
    device: &mut Device,
    keys: &mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>,
    mut vals: Option<&mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>>,
) {
    if const { N::SIZE >= B } {
        let desc = if const { B < N::SIZE } {
            Some(build_desc::<N, Sl, Chips, B>(device, keys))
        } else {
            None
        };
        let d = desc.as_ref();
        if const { B >= 256 } {
            compare_swap::<N, Sl, Chips, 128>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 128 } {
            compare_swap::<N, Sl, Chips, 64>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 64 } {
            compare_swap::<N, Sl, Chips, 32>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 32 } {
            compare_swap::<N, Sl, Chips, 16>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 16 } {
            compare_swap::<N, Sl, Chips, 8>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 8 } {
            compare_swap::<N, Sl, Chips, 4>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 4 } {
            compare_swap::<N, Sl, Chips, 2>(device, keys, vals.as_deref_mut(), d);
        }
        if const { B >= 2 } {
            compare_swap::<N, Sl, Chips, 1>(device, keys, vals, d);
        }
    }
}

fn bitonic_sort<N: AxisName, Sl: M, Chips: M>(
    device: &mut Device,
    keys: &mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>,
    mut vals: Option<&mut DmTensor<i32, Chips, Cluster, Sl, m![N, 1 # 2]>>,
) {
    bitonic_block::<N, Sl, Chips, 2>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 4>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 8>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 16>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 32>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 64>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 128>(device, keys, vals.as_deref_mut());
    bitonic_block::<N, Sl, Chips, 256>(device, keys, vals);
}

/// Selects direct vs wave-compacted dispatch for `live_rows`.
pub const fn dispatch_mode(live_rows: u16) -> DispatchMode {
    if is_direct_small(live_rows) {
        DispatchMode::DirectSmall
    } else {
        DispatchMode::WaveCompacted
    }
}

/// Pure-Rust reference for bucket-free token-to-expert routing compaction.
pub fn compact_routes(
    indices: &[i32],
    weights: &[f32],
    live_rows: usize,
    top_k: usize,
    first_expert: i32,
    local_experts: usize,
) -> HostRoutePlan {
    assert_eq!(indices.len(), weights.len());
    assert!(live_rows * top_k <= indices.len());
    let mode = dispatch_mode(live_rows.min(u16::MAX as usize) as u16);

    if mode == DispatchMode::DirectSmall {
        return HostRoutePlan {
            mode,
            counts: vec![0; local_experts],
            offsets: vec![0; local_experts],
            gather_indices: Vec::new(),
            combine_weights: Vec::new(),
        };
    }

    let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); local_experts];
    for row in 0..live_rows {
        for k in 0..top_k {
            let at = row * top_k + k;
            let local = indices[at] - first_expert;
            if let Ok(e) = usize::try_from(local)
                && e < local_experts
            {
                per_expert[e].push((row, weights[at]));
            }
        }
    }

    let counts: Vec<usize> = per_expert.iter().map(Vec::len).collect();
    let mut offsets = Vec::with_capacity(local_experts);
    let mut running = 0;
    for &c in &counts {
        offsets.push(running);
        running += c;
    }

    let mut gather_indices = Vec::with_capacity(running);
    let mut combine_weights = Vec::with_capacity(running);
    for entries in per_expert {
        for (row, weight) in entries {
            gather_indices.push(row);
            combine_weights.push(weight);
        }
    }

    HostRoutePlan {
        mode,
        counts,
        offsets,
        gather_indices,
        combine_weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compaction selects direct mode at or below `DIRECT_SMALL_MAX_ROWS` and wave-compacted
    /// histogram offsets above it.
    #[test]
    fn small_batch_direct_and_wave_compaction_contract() {
        let small_rows = usize::from(DIRECT_SMALL_MAX_ROWS);
        let small_idx = vec![0; small_rows * 2];
        let small_wts = vec![0.5; small_rows * 2];
        let direct = compact_routes(&small_idx, &small_wts, small_rows, 2, 0, 4);
        assert_eq!(direct.mode, DispatchMode::DirectSmall);
        assert!(direct.gather_indices.is_empty());

        let live = small_rows + 2;
        let mut idx = Vec::with_capacity(live * 2);
        let mut wts = Vec::with_capacity(live * 2);
        for row in 0..live {
            let e0 = (row % 6) as i32;
            let e1 = ((row + 2) % 6) as i32;
            idx.extend_from_slice(&[e0, e1]);
            wts.extend_from_slice(&[0.6, 0.4]);
        }
        // Local shard owns global experts 2..6 (4 local experts).
        let plan = compact_routes(&idx, &wts, live, 2, 2, 4);
        assert_eq!(plan.mode, DispatchMode::WaveCompacted);
        assert_eq!(plan.counts.len(), 4);
        assert_eq!(plan.offsets[0], 0);
        for e in 1..4 {
            assert_eq!(plan.offsets[e], plan.offsets[e - 1] + plan.counts[e - 1]);
        }
        let total: usize = plan.counts.iter().sum();
        assert_eq!(plan.gather_indices.len(), total);
        assert_eq!(plan.combine_weights.len(), total);
        // Every compacted entry matches the original route assignment.
        for e in 0..4 {
            let start = plan.offsets[e];
            let end = start + plan.counts[e];
            let global_e = 2 + e as i32;
            for slot in start..end {
                let row = plan.gather_indices[slot];
                let w = plan.combine_weights[slot];
                let row_idx = &idx[row * 2..(row + 1) * 2];
                let pos = row_idx.iter().position(|&x| x == global_e).unwrap();
                assert!((w - wts[row * 2 + pos]).abs() < 1e-6);
            }
        }
    }
}
