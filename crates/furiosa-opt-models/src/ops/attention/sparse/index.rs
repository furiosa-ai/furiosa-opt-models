//! Per-query Top-K history entry selection over paged index keys.
//!
//! - Scores each candidate entry with `sum_h w[r, h] * ReLU(q[r, h] · k[e])` over `IndexHeads`
//!   heads of width `IndexDim`.
//! - Encodes each score into a strictly distinct monotone `i32` key breaking equal scores toward
//!   earlier entries, finds the exact `TOP_K`-th key by bit bisection, and compacts the selected
//!   entry indices and visibility masks.

use crate::Op;
use crate::load::Load;
use crate::ops::index::gather::Gather;
use crate::tensor::mapping::{BroadcastClusters as Cluster, BroadcastSlices as Slices};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar;
use furiosa_opt_core::{Context, Mapping};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

const _: () = {
    assert!(rank_bits(8) == 3);
    assert!(key_bits(8) == 19);
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Five-level DM hardware placement for per-row Top-K index selection across `Chips`.
pub struct IndexMap<Rows, IndexHeads, IndexDim, Chips = Chip>(
    PhantomData<(Rows, IndexHeads, IndexDim, Chips)>,
);

impl<Rows: AxisName, IndexHeads: AxisName, IndexDim: AxisName, Chips: M> Mapping
    for IndexMap<Rows, IndexHeads, IndexDim, Chips>
{
    type Sequence = m![Rows];
    type Chip = Chips;
    type Cluster = Cluster;
    type Slice = Slices;
    type InSlice = m![IndexHeads, IndexDim];
}

type Dm<D, Chips, E> = DmTensor<D, Chips, Cluster, Slices, E>;
type Vrf<D, Chips, E> = VrfTensor<D, Chips, Cluster, Slices, E>;
type TrfTile<Chips, Outer, Inner> =
    TrfTensor<bf16, Chips, Cluster, Slices, m![Outer % 8], m![Outer / 8, Inner]>;
type QueryRows<Rows, IndexHeads, IndexDim, Chips> =
    HbmTensor<bf16, Chips, m![Rows, IndexHeads, IndexDim]>;
type PickedHbm<D, Chips, const TOP_K: usize> = HbmTensor<D, Chips, m![{ Symbol<TopK<TOP_K>> }]>;

/// Axis carrying the `K` selected history entries per query row.
#[derive(Clone, Debug)]
pub struct TopK<const K: usize>;

impl<const K: usize> AxisName for TopK<K> {
    const NAME: Ident = Ident::new("TopK");
    const SIZE: usize = K;
}

/// Paged index key storage, one contiguous `IndexDim` vector per physical entry slot.
#[derive(DeviceSend)]
pub struct PagedKeys<IndexDim: AxisName, Chips: M = Chip> {
    pub entries: Slice<HbmTensor<bf16, Chips, m![IndexDim]>>,
}

/// Per-row index queries and head aggregation weights.
#[derive(DeviceSend)]
pub struct IndexQuery<Rows: AxisName, IndexHeads: AxisName, IndexDim: AxisName, Chips: M = Chip> {
    pub queries: QueryRows<Rows, IndexHeads, IndexDim, Chips>,
    pub weights: HbmTensor<f32, Chips, m![Rows, IndexHeads]>,
}

/// Candidate physical entry indices, ordinal positions `0..Entries`, and valid counts per row.
#[derive(DeviceSend)]
pub struct IndexTable<Rows: AxisName, Entries: AxisName, Chips: M = Chip> {
    /// Physical entry indices in paged storage, per query row and candidate slot.
    pub entries: HbmTensor<i32, Chips, m![Rows, Entries]>,
    /// Ordinal candidate positions `0, 1, ..., Entries::SIZE - 1` for visibility and tie-breaking.
    pub positions: HbmTensor<i32, Chips, m![Entries]>,
    /// Number of visible candidate entries per query row (`<= Entries::SIZE`).
    pub lengths: HbmTensor<i32, Chips, m![Rows]>,
}

/// Selected Top-K entry indices and additive visibility masks (`0.0` visible, `-inf` masked).
#[derive(DeviceSend)]
pub struct Selection<Rows: AxisName, const TOP_K: usize, Chips: M = Chip> {
    pub indices: HbmTensor<i32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]>,
    pub mask: HbmTensor<f32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]>,
}

/// Generic Top-K index selector computing weighted ReLU head scores over paged index keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct IndexSelect<const TOP_K: usize, IndexHeads, IndexDim> {
    shape: PhantomData<(IndexHeads, IndexDim)>,
}

impl<const TOP_K: usize, IndexHeads, IndexDim> IndexSelect<TOP_K, IndexHeads, IndexDim> {
    /// Constructs a Top-K index selector for `IndexHeads` heads of width `IndexDim`.
    pub const fn new() -> Self {
        Self { shape: PhantomData }
    }
}

impl<const TOP_K: usize, IndexHeads, IndexDim> Default
    for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<
    const TOP_K: usize,
    IndexHeads: AxisName,
    IndexDim: AxisName,
    Rows: AxisName,
    Entries: AxisName,
    Chips: M + 'static,
>
    Op<(
        &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
        &PagedKeys<IndexDim, Chips>,
        &IndexTable<Rows, Entries, Chips>,
    )> for IndexSelect<TOP_K, IndexHeads, IndexDim>
{
    type Output = Selection<Rows, TOP_K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, keys, table): (
            &IndexQuery<Rows, IndexHeads, IndexDim, Chips>,
            &PagedKeys<IndexDim, Chips>,
            &IndexTable<Rows, Entries, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                TOP_K > 0 && TOP_K.is_multiple_of(8),
                "TOP_K must be a positive multiple of 8"
            );
            assert!(
                Entries::SIZE >= TOP_K
                    && Entries::SIZE.is_multiple_of(8)
                    && Entries::SIZE <= (1 << 14),
                "Entries must be a multiple of 8 in TOP_K..=16384"
            );
            assert!(
                IndexHeads::SIZE > 0 && IndexHeads::SIZE.is_multiple_of(8),
                "IndexHeads must be a positive multiple of 8"
            );
            assert!(
                IndexDim::SIZE > 0 && IndexDim::SIZE.is_multiple_of(32),
                "IndexDim must be a positive multiple of 32"
            );
        }

        let pos_dm: Dm<i32, Chips, m![Entries]> = table.positions.to_dm(&mut device.tdma);
        let rank_vrf = build_ranks::<Entries, Chips>(device, &pos_dm);

        let mut indices: HbmTensor<i32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]> =
            HbmTensor::new();
        let mut mask: HbmTensor<f32, Chips, m![Rows, { Symbol<TopK<TOP_K>> }]> = HbmTensor::new();

        for row in 0..Rows::SIZE {
            let mut row_entries: HbmTensor<i32, Chips, m![Entries]> = HbmTensor::new();
            table
                .entries
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Entries]>(row)
                .to_hbm_view(&mut device.tdma, row_entries.view_mut());

            let row_offsets = scale_offsets::<Entries, IndexDim, Chips>(device, &row_entries);
            let gathered = Gather.forward(device, (&keys.entries, &row_offsets));
            let k_dm: Dm<bf16, Chips, m![Entries, IndexDim]> = gathered.to_dm(&mut device.tdma);

            let mut q_dm: Dm<bf16, Chips, m![IndexHeads, IndexDim]> = DmTensor::new();
            query
                .queries
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, IndexHeads, IndexDim]>(row)
                .to_dm_view(&mut device.tdma, q_dm.view_mut());

            let mut w_dm: Dm<f32, Chips, m![IndexHeads]> = DmTensor::new();
            query
                .weights
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, IndexHeads]>(row)
                .to_dm_view(&mut device.tdma, w_dm.view_mut());

            let scores =
                score_keys::<IndexHeads, IndexDim, Entries, Chips>(device, &q_dm, &w_dm, &k_dm);

            let row_len = scalar::read(
                device,
                table
                    .lengths
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows]>(row),
            );
            let len_packet = scalar::packet(device, &row_len);
            let len_vrf = scalar::register(device, &len_packet);

            let valid_tag = visible_tags::<Entries, Chips>(device, &pos_dm, &len_vrf);
            let order_keys = pack_keys::<Entries, Chips>(device, &scores, &valid_tag, &rank_vrf);
            let threshold = find_threshold::<TOP_K, Entries, Chips>(device, &order_keys);

            let entries_dm: Dm<i32, Chips, m![Entries]> = row_entries.to_dm(&mut device.tdma);
            let fallback = scalar::read(
                device,
                row_entries
                    .view()
                    .tile::<m![Entries], 1, m![Entries = 1 # Entries]>(0),
            );
            let fallback_packet = scalar::packet(device, &fallback);
            let fallback_vrf = scalar::register(device, &fallback_packet);

            let (picked_idx, picked_mask) = filter_selected::<TOP_K, Entries, Chips>(
                device,
                &order_keys,
                &threshold,
                &entries_dm,
                &valid_tag,
                &fallback_vrf,
            );

            picked_idx.view().to_hbm_view(
                &mut device.tdma,
                indices
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, { Symbol<TopK<TOP_K>> }]>(row),
            );
            picked_mask.view().to_hbm_view(
                &mut device.tdma,
                mask.view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, { Symbol<TopK<TOP_K>> }]>(row),
            );
        }

        Selection { indices, mask }
    }
}

/// Number of low bits reserved to distinguish `entries` positions (`1..=14`).
pub const fn rank_bits(entries: usize) -> u32 {
    assert!(
        entries > 0 && entries <= (1 << 14),
        "entries must fit 14 rank bits"
    );
    let bits = entries.next_power_of_two().trailing_zeros();
    if bits == 0 { 1 } else { bits }
}

/// Total monotone key bit width (`16` BF16 order bits plus tie-break rank bits).
pub const fn key_bits(entries: usize) -> u32 {
    16 + rank_bits(entries)
}

/// Validates execution context for Top-K index selection on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "index selection executes on Main or Sub"
    );
    context
}

fn scale_offsets<Entries: AxisName, IndexDim: AxisName, Chips: M>(
    device: &mut Device,
    entries: &HbmTensor<i32, Chips, m![Entries]>,
) -> HbmTensor<i32, Chips, m![Entries]> {
    let entries_dm: Dm<i32, Chips, m![Entries]> = entries.to_dm(&mut device.tdma);
    let offsets: Dm<i32, Chips, m![Entries]> = device
        .main
        .begin(entries_dm.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            const { (IndexDim::SIZE * bf16::BITS / 8) as i32 },
        )
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();
    offsets.to_hbm(&mut device.tdma)
}

fn build_ranks<Entries: AxisName, Chips: M>(
    device: &mut Device,
    positions: &Dm<i32, Chips, m![Entries]>,
) -> Vrf<i32, Chips, m![Entries]> {
    device
        .main
        .begin(positions.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, -1i32)
        .vector_clip(
            ClipBinaryOpI32::AddFxp,
            const { (Entries::SIZE - 1) as i32 },
        )
        .vector_final()
        .to_vrf(&mut device.sub)
}

fn visible_tags<Entries: AxisName, Chips: M>(
    device: &mut Device,
    positions: &Dm<i32, Chips, m![Entries]>,
    length: &Vrf<i32, Chips, m![1 # 8]>,
) -> Vrf<i4, Chips, m![Entries]> {
    let diff: Dm<i32, Chips, m![Entries]> = device
        .main
        .begin(positions.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, length)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();
    device
        .main
        .begin(diff.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub)
}

fn score_keys<IndexHeads: AxisName, IndexDim: AxisName, Entries: AxisName, Chips: M>(
    device: &mut Device,
    q_dm: &Dm<bf16, Chips, m![IndexHeads, IndexDim]>,
    w_dm: &Dm<f32, Chips, m![IndexHeads]>,
    k_dm: &Dm<bf16, Chips, m![Entries, IndexDim]>,
) -> Dm<bf16, Chips, m![Entries]> {
    let q_trf: TrfTile<Chips, IndexHeads, IndexDim> = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 16], m![IndexDim % 16]>()
        .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 16], m![IndexDim % 16]>()
        .to_trf();
    let w_vrf: Vrf<f32, Chips, m![IndexHeads]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![IndexHeads / 8], m![IndexHeads % 8]>()
        .collect::<m![IndexHeads / 8], m![IndexHeads % 8]>()
        .to_vrf();
    device
        .main
        .begin(k_dm.view())
        .fetch::<m![Entries, IndexDim / 16], m![IndexDim % 16]>()
        .collect::<m![Entries, IndexDim / 16], m![IndexDim % 16]>()
        .contract_outer::<m![Entries, IndexDim / 32, IndexHeads / 8], m![IndexDim % 32], _, _, _>(
            &q_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Entries, IndexHeads / 8]>()
        .contract_lane::<m![Entries, IndexHeads / 8], m![IndexHeads % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_narrow_split::<m![Entries, IndexHeads / 8, IndexHeads % 8 / 4], m![IndexHeads % 4]>(
        )
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            Branched::imm(BIT0_ONE, 0.0f32).rf(BIT0_ZERO, &w_vrf),
        )
        .vector_intra_slice_reduce::<IndexHeads, m![Entries], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Entries / 4], m![Entries % 4 # 16]>()
        .commit_trim::<m![Entries % 4]>()
        .commit()
}

fn pack_keys<Entries: AxisName, Chips: M>(
    device: &mut Device,
    scores: &Dm<bf16, Chips, m![Entries]>,
    valid_tag: &Vrf<i4, Chips, m![Entries]>,
    rank: &Vrf<i32, Chips, m![Entries]>,
) -> Dm<i32, Chips, m![Entries]> {
    let shift = const { rank_bits(Entries::SIZE) as i32 };
    let ordered: Dm<i32, Chips, m![Entries]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(
            LogicBinaryOpI32::BitXor,
            Branched::imm(BIT0_ONE, 0xffff_0000u32 as i32),
        )
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, i32::MIN))
        .vector_fxp(FxpBinaryOp::LogicRightShift, 16)
        .vector_fxp(FxpBinaryOp::LeftShift, shift)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    // Invisible entries keep order bits 0x0000 so every valid entry ranks above them.
    device
        .main
        .begin(ordered.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_tagged(valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_clip(ClipBinaryOpI32::AddFxp, rank)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit()
}

fn find_threshold<const TOP_K: usize, Entries: AxisName, Chips: M>(
    device: &mut Device,
    keys: &Dm<i32, Chips, m![Entries]>,
) -> Vrf<i32, Chips, m![1 # 8]> {
    let bits = const { key_bits(Entries::SIZE) };
    let top_bit = const { 1i32 << (key_bits(Entries::SIZE) - 1) };
    let mut init: Dm<i32, Chips, m![1 # 8]> = DmTensor::new();
    init.view_mut().memset(top_bit, &mut device.sub);
    let mut cand = scalar::register(device, &init);
    let mut step = top_bit as usize;
    let cutoff = const { TOP_K as i32 - Entries::SIZE as i32 };

    #[unroll]
    for _ in 0..bits {
        let below: Dm<i32, Chips, m![1 # 8]> = device
            .main
            .begin(keys.view())
            .fetch::<m![Entries / 8], m![Entries % 8]>()
            .collect::<m![Entries / 8], m![Entries % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &cand)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
            .vector_narrow_split::<m![Entries / 4], m![Entries % 4]>()
            .vector_intra_slice_reduce::<Entries, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let half = (step / 2) as i32;
        let down = half - step as i32;
        cand = device
            .main
            .begin(below.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(cutoff),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(BIT0_ONE, down).imm(BIT0_ZERO, half),
            )
            .vector_clip(ClipBinaryOpI32::AddFxp, &cand)
            .vector_final()
            .to_vrf(&mut device.sub);
        step /= 2;
    }
    cand
}

fn filter_selected<const TOP_K: usize, Entries: AxisName, Chips: M>(
    device: &mut Device,
    keys: &Dm<i32, Chips, m![Entries]>,
    threshold: &Vrf<i32, Chips, m![1 # 8]>,
    entries: &Dm<i32, Chips, m![Entries]>,
    valid_tag: &Vrf<i4, Chips, m![Entries]>,
    fallback: &Vrf<i32, Chips, m![1 # 8]>,
) -> (PickedHbm<i32, Chips, TOP_K>, PickedHbm<f32, Chips, TOP_K>) {
    let diff: Dm<i32, Chips, m![Entries]> = device
        .main
        .begin(keys.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, threshold)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    // Replace invalid candidate indices with a safe readable fallback so downstream gather stays valid.
    let safe_entries: Dm<i32, Chips, m![Entries]> = device
        .main
        .begin(entries.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_tagged(valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(BIT0_ZERO, 0i32))
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(BIT0_ZERO, fallback))
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    let mask_vals: Dm<f32, Chips, m![Entries]> = device
        .main
        .begin(entries.view())
        .fetch::<m![Entries / 8], m![Entries % 8]>()
        .collect::<m![Entries / 8], m![Entries % 8]>()
        .vector_init()
        .vector_tagged(valid_tag)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(BIT0_ZERO, f32::NEG_INFINITY.to_bits() as i32),
        )
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![Entries % 8]>()
        .commit();

    let diff_hbm: HbmTensor<i32, Chips, m![Entries]> = diff.to_hbm(&mut device.tdma);
    let safe_hbm: HbmTensor<i32, Chips, m![Entries]> = safe_entries.to_hbm(&mut device.tdma);
    let mask_hbm: HbmTensor<f32, Chips, m![Entries]> = mask_vals.to_hbm(&mut device.tdma);
    let mut picked_indices: PickedHbm<i32, Chips, TOP_K> = HbmTensor::new();
    let mut picked_mask: PickedHbm<f32, Chips, TOP_K> = HbmTensor::new();
    let mut slot_init: Dm<i32, Chips, m![1 # 8]> = DmTensor::new();
    slot_init.view_mut().memset(0i32, &mut device.sub);
    let mut slot_hbm = HbmTensor::<i32, Chips, m![1]>::new();
    slot_init
        .view()
        .to_hbm_view(&mut device.tdma, slot_hbm.view_mut());

    for e in 0..Entries::SIZE {
        let mut flag = HbmTensor::<i32, Chips, m![1]>::new();
        diff_hbm
            .view()
            .tile::<m![Entries], 1, m![Entries = 1 # Entries]>(e)
            .to_hbm_view(&mut device.tdma, flag.view_mut());
        let slot = slot_hbm.view().to_spm(&mut device.tdma) as usize;
        if flag.view().to_spm(&mut device.tdma) == 0 && slot < TOP_K {
            safe_hbm
                .view()
                .tile::<m![Entries], 1, m![Entries = 1 # Entries]>(e)
                .to_hbm_view(
                    &mut device.tdma,
                    picked_indices.view_mut().tile::<
                        m![{ Symbol<TopK<TOP_K>> }],
                        1,
                        m![{ Symbol<TopK<TOP_K>> } = 1 #{!} ({ Symbol<TopK<TOP_K>> })],
                    >(slot),
                );
            mask_hbm
                .view()
                .tile::<m![Entries], 1, m![Entries = 1 # Entries]>(e)
                .to_hbm_view(
                    &mut device.tdma,
                    picked_mask.view_mut().tile::<
                        m![{ Symbol<TopK<TOP_K>> }],
                        1,
                        m![{ Symbol<TopK<TOP_K>> } = 1 #{!} ({ Symbol<TopK<TOP_K>> })],
                    >(slot),
                );
            let cur_dm: Dm<i32, Chips, m![1 # 8]> = slot_hbm.to_dm(&mut device.tdma);
            let next_dm: Dm<i32, Chips, m![1 # 8]> = device
                .main
                .begin(cur_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, 1i32)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            next_dm
                .view()
                .to_hbm_view(&mut device.tdma, slot_hbm.view_mut());
        }
    }

    (picked_indices, picked_mask)
}

#[cfg(test)]
mod tests {
    use super::{IndexMap, IndexSelect, context, key_bits, rank_bits};
    use crate::tensor::parallel::Chip;
    use furiosa_opt_core::{Context, Transfer, fits_sram, is_legal_convert, is_legal_mapping};
    use furiosa_opt_std::prelude::*;

    fn select_device_math(
        queries: &[Vec<Vec<f32>>],
        weights: &[Vec<f32>],
        keys: &[Vec<f32>],
        entries: &[i32],
        valid_len: usize,
        top_k: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let count = entries.len();
        let shift = rank_bits(count);
        let bits = key_bits(count);
        let packed: Vec<i32> = (0..count)
            .map(|pos| {
                let rank = (count - 1 - pos) as i32;
                if pos >= valid_len {
                    return rank;
                }
                let key = &keys[entries[pos] as usize];
                let mut sum = 0.0f32;
                for (q_head, &w) in queries[0].iter().zip(weights[0].iter()) {
                    let dot: f32 = q_head.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
                    if dot > 0.0 {
                        sum += w * dot;
                    }
                }
                let rounded = bf16::from_f32(sum).to_f32();
                let raw = rounded.to_bits() as i32;
                let flipped = if rounded < 0.0 {
                    raw ^ (0xffff_0000u32 as i32)
                } else {
                    raw | i32::MIN
                };
                let order = ((flipped as u32) >> 16) as i32;
                (order << shift) + rank
            })
            .collect();

        let mut cand = 1i32 << (bits - 1);
        let mut step = cand as usize;
        let cutoff = top_k as i32 - count as i32;
        for _ in 0..bits {
            let neg_below: i32 = packed.iter().map(|&k| k.saturating_sub(cand) >> 31).sum();
            let half = (step / 2) as i32;
            cand = cand.wrapping_add(if neg_below < cutoff {
                half - step as i32
            } else {
                half
            });
            step /= 2;
        }

        let mut picked_idx = Vec::with_capacity(top_k);
        let mut picked_mask = Vec::with_capacity(top_k);
        for (pos, &k) in packed.iter().enumerate() {
            if k >= cand {
                if pos < valid_len {
                    picked_idx.push(entries[pos]);
                    picked_mask.push(0.0);
                } else {
                    picked_idx.push(entries[0]);
                    picked_mask.push(f32::NEG_INFINITY);
                }
            }
        }
        (picked_idx, picked_mask)
    }

    fn select_reference(
        queries: &[Vec<Vec<f32>>],
        weights: &[Vec<f32>],
        keys: &[Vec<f32>],
        entries: &[i32],
        valid_len: usize,
        top_k: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut scored: Vec<(usize, bool, f32)> = (0..entries.len())
            .map(|pos| {
                if pos >= valid_len {
                    return (pos, false, f32::NEG_INFINITY);
                }
                let key = &keys[entries[pos] as usize];
                let mut sum = 0.0f32;
                for (q_head, &w) in queries[0].iter().zip(weights[0].iter()) {
                    let dot: f32 = q_head.iter().zip(key.iter()).map(|(a, b)| a * b).sum();
                    if dot > 0.0 {
                        sum += w * dot;
                    }
                }
                (pos, true, bf16::from_f32(sum).to_f32())
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut chosen: Vec<(usize, bool)> =
            scored[..top_k].iter().map(|&(p, v, _)| (p, v)).collect();
        chosen.sort_by_key(|&(p, _)| p);
        let idx = chosen
            .iter()
            .map(|&(p, v)| if v { entries[p] } else { entries[0] })
            .collect();
        let mask = chosen
            .iter()
            .map(|&(_, v)| if v { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        (idx, mask)
    }

    /// Weighted ReLU index scoring and bit-bisection Top-K match CPU reference on mixed signs and ties.
    #[test]
    fn selects_exact_top_k_with_earlier_tie_break() {
        let queries = vec![vec![
            vec![1.0, 0.5, -0.25, 0.75],
            vec![-0.5, 1.0, 0.5, 0.25],
        ]];
        let weights = vec![vec![1.5, -0.75]];
        let keys = vec![
            vec![0.2, 0.1, 0.0, 0.1],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![-2.0, -2.0, -2.0, -2.0],
            vec![0.0, 2.0, 0.0, 0.0],
            vec![2.0, 0.5, 0.0, 0.5],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![-1.0, -3.0, -1.0, -1.0],
            vec![0.5, 0.5, 0.5, 0.5],
        ];
        let entries: Vec<i32> = (0..8).collect();
        for top_k in [1, 3, 4, 8] {
            let (got_idx, got_mask) =
                select_device_math(&queries, &weights, &keys, &entries, 8, top_k);
            let (ref_idx, ref_mask) =
                select_reference(&queries, &weights, &keys, &entries, 8, top_k);
            assert_eq!(got_idx, ref_idx, "top_k={top_k} index mismatch");
            assert_eq!(got_mask, ref_mask, "top_k={top_k} mask mismatch");
        }
        let (got_idx, _) = select_device_math(&queries, &weights, &keys, &entries, 8, 2);
        assert_eq!(got_idx, vec![1, 4]);
    }

    /// When visible length is smaller than TOP_K, all visible entries survive and trailing slots are masked.
    #[test]
    fn masks_slots_past_visible_length() {
        let queries = vec![vec![vec![1.0, 0.0], vec![0.0, 1.0]]];
        let weights = vec![vec![-1.0, -1.0]];
        let keys = vec![
            vec![2.0, 0.0],
            vec![0.5, 0.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
            vec![10.0, 10.0],
        ];
        let entries = vec![7, 6, 5, 4, 3, 2, 1, 0];
        let (got_idx, got_mask) = select_device_math(&queries, &weights, &keys, &entries, 2, 4);
        let (ref_idx, ref_mask) = select_reference(&queries, &weights, &keys, &entries, 2, 4);
        assert_eq!(got_idx, ref_idx);
        assert_eq!(got_mask, ref_mask);
        assert_eq!(got_mask.iter().filter(|m| **m == 0.0).count(), 2);
        assert_eq!(got_mask.iter().filter(|m| m.is_infinite()).count(), 2);
    }

    /// `IndexMap` satisfies five-level DM legality and `context` accepts `Main` or `Sub`.
    #[test]
    fn mapping_and_context_are_legal() {
        axes![R = 64, H = 8, D = 32];
        type Map1 = IndexMap<R, H, D, Chip>;
        type Map4 = IndexMap<R, H, D, m![4]>;
        assert!(is_legal_mapping::<Map1>());
        assert!(fits_sram::<bf16, Map1>());
        assert!(fits_sram::<bf16, Map4>());
        assert!(is_legal_convert::<Map1, Map4>(Transfer::Pdma));
        assert!(!is_legal_convert::<Map1, Map4>(Transfer::Tdma));
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
        let _selector = IndexSelect::<8, (), ()>::default();
    }
}
