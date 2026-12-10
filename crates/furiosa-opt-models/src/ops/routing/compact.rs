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
use crate::Op;
use crate::load::Load;
use crate::ops::linear::grouped_moe::{DIRECT_SMALL_MAX_ROWS, is_direct_small};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{self, Value};

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

type ExpertSlice<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![1 # 8]>;
type ExpertPair<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![1 # 2]>;
type ExpertOp<D, E, C> = VrfTensor<D, C, Cluster, m![E # 256], m![1 # 8]>;
type RowChoices<D, E, K, C> = DmTensor<D, C, Cluster, m![E # 256], m![K, 1 # 2]>;
type BroadcastChoices<D, K, C> = DmTensor<D, C, Cluster, m![256], m![K, 1 # 2]>;
type ChoiceOp<D, E, K, C> = VrfTensor<D, C, Cluster, m![E # 256], m![K, 1 # 8]>;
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
    First = HbmTensor<i32, Chips, m![1 # 8]>,
    LocalIds = HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
> {
    /// Global expert ID of local expert `0`, in the first lane of an eight-word vector.
    pub first: First,
    /// Local expert ordinals `0..LocalExperts::SIZE`, each in the first word of a pair.
    pub local_ids: LocalIds,
    shape: PhantomData<fn() -> (LocalExperts, Chips)>,
}

impl<LocalExperts: AxisName, Chips: M, First, LocalIds>
    RouteDispatch<LocalExperts, Chips, First, LocalIds>
{
    /// Constructs a dispatcher for experts `first..first + LocalExperts::SIZE`.
    pub const fn new(first: First, local_ids: LocalIds) -> Self {
        Self {
            first,
            local_ids,
            shape: PhantomData,
        }
    }

    fn dispatch<Rows: AxisName, TopK: AxisName>(
        &self,
        device: &mut Device,
        routes: &Routes<Rows, TopK, Chips>,
        live_rows: usize,
    ) -> Compaction<LocalExperts, Rows, TopK, Chips>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
    {
        const {
            assert!(LocalExperts::SIZE > 0 && LocalExperts::SIZE <= 256);
            assert!(Rows::SIZE > 0 && TopK::SIZE > 0);
        }

        let mut direct_indices = HbmTensor::<i32, Chips, m![Rows, TopK, 1 # 2]>::new();
        routes
            .indices
            .view()
            .to_hbm_view(&mut device.tdma, direct_indices.view_mut());
        let mut direct_weights = HbmTensor::<f32, Chips, m![Rows, TopK, 1 # 2]>::new();
        routes
            .weights
            .view()
            .to_hbm_view(&mut device.tdma, direct_weights.view_mut());

        let mut counts = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let mut offsets = HbmTensor::<i32, Chips, m![LocalExperts, 1 # 2]>::new();
        let mut gather_indices = HbmTensor::<i32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();
        let mut combine_weights = HbmTensor::<f32, Chips, m![LocalExperts, Rows, 1 # 2]>::new();

        if live_rows == 0 || live_rows <= const { DIRECT_SMALL_MAX_ROWS as usize } {
            return Compaction {
                counts,
                offsets,
                gather_indices,
                combine_weights,
                direct_indices,
                direct_weights,
            };
        }

        let first_dm: DmTensor<i32, Chips, Cluster, m![256], m![1 # 8]> =
            self.first.borrow().to_dm(&mut device.tdma);
        // SAFETY: Every slice holds `first`; relabel to the local-expert slice axis.
        let first_dm: ExpertSlice<i32, LocalExperts, Chips> = unsafe { first_dm.reshape() };
        let first_vrf = scalar::register(device, &first_dm);

        let local_dm: ExpertPair<i32, LocalExperts, Chips> =
            self.local_ids.borrow().to_dm(&mut device.tdma);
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

        let mut running_count: ExpertSlice<i32, LocalExperts, Chips> = device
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

        let mut row_hits = HbmTensor::<i32, Chips, m![Rows, LocalExperts, 1 # 2]>::new();
        let mut row_weights = HbmTensor::<f32, Chips, m![Rows, LocalExperts, 1 # 2]>::new();

        for r in 0..live_rows {
            let ids_hbm = routes
                .indices
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # (Rows), TopK, 1 # 2]>(r);
            let wts_hbm = routes
                .weights
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # (Rows), TopK, 1 # 2]>(r);
            let ids_dm: BroadcastChoices<i32, TopK, Chips> = ids_hbm.to_dm(&mut device.tdma);
            // SAFETY: Every slice holds row `r`'s `TopK` choices.
            let ids_dm: RowChoices<i32, LocalExperts, TopK, Chips> = unsafe { ids_dm.reshape() };
            let wts_dm: BroadcastChoices<f32, TopK, Chips> = wts_hbm.to_dm(&mut device.tdma);
            // SAFETY: Every slice holds row `r`'s `TopK` weights.
            let wts_dm: RowChoices<f32, LocalExperts, TopK, Chips> = unsafe { wts_dm.reshape() };
            let wts_vrf: ChoiceOp<f32, LocalExperts, TopK, Chips> = device
                .sub
                .begin(wts_dm.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .to_vrf();

            let diff: RowChoices<i32, LocalExperts, TopK, Chips> = device
                .main
                .begin(ids_dm.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();

            let hit: ExpertSlice<i32, LocalExperts, Chips> = device
                .main
                .begin(diff.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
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
                .vector_intra_slice_reduce::<TopK, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let hit_pair: ExpertPair<i32, LocalExperts, Chips> = device
                .main
                .begin(hit.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            hit_pair.view().to_hbm_view(
                &mut device.tdma,
                row_hits
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} (Rows), LocalExperts, 1 # 2]>(r),
            );

            let wt: ExpertPair<f32, LocalExperts, Chips> = device
                .main
                .begin(diff.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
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
                .vector_intra_slice_reduce::<TopK, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            wt.view().to_hbm_view(
                &mut device.tdma,
                row_weights
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} (Rows), LocalExperts, 1 # 2]>(r),
            );

            let hit_vrf: ExpertOp<i32, LocalExperts, Chips> = device
                .sub
                .begin(hit.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            running_count = device
                .main
                .begin(running_count.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &hit_vrf)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        }

        let counts_pair: ExpertPair<i32, LocalExperts, Chips> = device
            .main
            .begin(running_count.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        counts_pair
            .view()
            .to_hbm_view(&mut device.tdma, counts.view_mut());

        let scalar_seed: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> =
            self.first.borrow().to_dm(&mut device.tdma);
        let one_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .main
            .begin(scalar_seed.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let one_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .sub
            .begin(one_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let mut prefix_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .main
            .begin(scalar_seed.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // Exclusive prefix sums across local experts and dense slot compaction per expert.
        for e in 0..LocalExperts::SIZE {
            let offset_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
                .main
                .begin(prefix_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            offset_dm.view().to_hbm_view(
                &mut device.tdma,
                offsets
                    .view_mut()
                    .tile::<m![LocalExperts], 1, m![LocalExperts = 1 #{!} (LocalExperts), 1 # 2]>(
                        e,
                    ),
            );

            let mut row_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
                .main
                .begin(scalar_seed.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let mut slot_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
                .main
                .begin(scalar_seed.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            for r in 0..live_rows {
                let mut h = HbmTensor::<i32, Chips, m![1]>::new();
                row_hits
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # (Rows), LocalExperts, 1 # 2]>(r)
                    .tile::<m![LocalExperts], 1, m![Rows = 1 # (Rows), LocalExperts = 1 # (LocalExperts), 1 # 2]>(e)
                    .to_hbm_view(&mut device.tdma, h.view_mut());
                let matched = h.view().to_spm(&mut device.tdma);
                if matched != 0 {
                    let slot_hbm: HbmTensor<i32, Chips, m![1 # 2]> = device
                        .main
                        .begin(slot_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_final()
                        .commit_trim::<m![1 # 2]>()
                        .commit::<m![1 # 2]>()
                        .to_hbm(&mut device.tdma);
                    let mut slot_word = HbmTensor::<i32, Chips, m![1]>::new();
                    slot_hbm
                        .view()
                        .to_hbm_view(&mut device.tdma, slot_word.view_mut());
                    let slot = slot_word.view().to_spm(&mut device.tdma) as usize;
                    let row_idx: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
                        .main
                        .begin(row_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_final()
                        .commit_trim::<m![1 # 2]>()
                        .commit();
                    row_idx.view().to_hbm_view(
                        &mut device.tdma,
                        gather_indices
                            .view_mut()
                            .tile::<m![LocalExperts], 1, m![LocalExperts = 1 #{!} (LocalExperts), Rows, 1 # 2]>(e)
                            .tile::<m![Rows], 1, m![LocalExperts = 1 #{!} (LocalExperts), Rows = 1 #{!} (Rows), 1 # 2]>(slot),
                    );
                    row_weights
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # (Rows), LocalExperts, 1 # 2]>(r)
                        .tile::<m![LocalExperts], 1, m![Rows = 1 # (Rows), LocalExperts = 1 # (LocalExperts), 1 # 2]>(e)
                        .to_hbm_view(
                            &mut device.tdma,
                            combine_weights
                                .view_mut()
                                .tile::<m![LocalExperts], 1, m![LocalExperts = 1 #{!} (LocalExperts), Rows, 1 # 2]>(e)
                                .tile::<m![Rows], 1, m![LocalExperts = 1 #{!} (LocalExperts), Rows = 1 #{!} (Rows), 1 # 2]>(slot),
                        );
                    let next_prefix: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
                        .main
                        .begin(prefix_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::AddFxp, &one_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_prefix
                        .view()
                        .to_dm_view(&mut device.tdma, prefix_dm.view_mut());
                    let next_slot: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
                        .main
                        .begin(slot_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::AddFxp, &one_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_slot
                        .view()
                        .to_dm_view(&mut device.tdma, slot_dm.view_mut());
                }
                row_dm = device
                    .main
                    .begin(row_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, &one_vrf)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            }
        }

        Compaction {
            counts,
            offsets,
            gather_indices,
            combine_weights,
            direct_indices,
            direct_weights,
        }
    }
}

/// Runtime live-row compaction switching automatically between direct and wave-compacted paths.
impl<LocalExperts: AxisName, Rows: AxisName, TopK: AxisName, Chips: M, First, LocalIds>
    Op<(&Routes<Rows, TopK, Chips>, &Value<Chips>)>
    for RouteDispatch<LocalExperts, Chips, First, LocalIds>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
{
    type Output = Compaction<LocalExperts, Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (routes, count): (&Routes<Rows, TopK, Chips>, &Value<Chips>),
    ) -> Self::Output {
        let live_rows = count.extent::<m![Rows]>();
        self.dispatch(device, routes, live_rows)
    }
}

/// Full-envelope compaction over all `Rows::SIZE` rows.
impl<LocalExperts: AxisName, Rows: AxisName, TopK: AxisName, Chips: M, First, LocalIds>
    Op<&Routes<Rows, TopK, Chips>> for RouteDispatch<LocalExperts, Chips, First, LocalIds>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>>,
{
    type Output = Compaction<LocalExperts, Rows, TopK, Chips>;

    fn forward(&self, device: &mut Device, routes: &Routes<Rows, TopK, Chips>) -> Self::Output {
        self.dispatch(device, routes, Rows::SIZE)
    }
}

/// Pure-Rust routing compaction plan matching [`RouteDispatch`] semantics.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutePlan {
    pub mode: DispatchMode,
    pub counts: Vec<usize>,
    pub offsets: Vec<usize>,
    pub gather_indices: Vec<usize>,
    pub combine_weights: Vec<f32>,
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
) -> RoutePlan {
    assert_eq!(indices.len(), weights.len());
    assert!(live_rows * top_k <= indices.len());
    let mode = dispatch_mode(live_rows.min(u16::MAX as usize) as u16);

    if mode == DispatchMode::DirectSmall {
        return RoutePlan {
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

    RoutePlan {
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
