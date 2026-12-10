//! Unified online-softmax scaled dot-product latent attention over a sliding local window plus
//! window-only, dense compressed, or sparse Top-K gathered history entries.

use super::index::{Selection, TopK};
use crate::Op;
use crate::load::Load;
use crate::ops::index::gather::Gather;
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
        state: OnlineState<Heads, Latent, Chips>,
    ) -> OnlineState<Heads, Latent, Chips> {
        const {
            assert!(
                TOP_K > 0 && TOP_K.is_multiple_of(16),
                "sparse TOP_K must be a positive multiple of 16"
            );
        }
        let mut idx: HbmTensor<i32, Chips, m![{ Symbol<TopK<TOP_K>> }]> = HbmTensor::new();
        self.selection
            .indices
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, { Symbol<TopK<TOP_K>> }]>(row)
            .to_hbm_view(&mut device.tdma, idx.view_mut());
        let mut msk: Dm<f32, Chips, m![{ Symbol<TopK<TOP_K>> }]> = DmTensor::new();
        self.selection
            .mask
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, { Symbol<TopK<TOP_K>> }]>(row)
            .to_dm_view(&mut device.tdma, msk.view_mut());
        let next = attend_chunk::<TopK<TOP_K>, Heads, Latent, Rotary, Chips>(
            device, scale, query, cache, &idx, &msk,
        );
        merge_state(device, &state, &next)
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
    Op<(
        &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
        &PagedLatent<Latent, Rotary, Chips>,
        &LocalWindow<Rows, Window, Chips>,
        Source,
    )> for SparseLatentAttend<Heads, Latent, Rotary, TOP_K, F32<BITS>>
where
    Source: HistorySource<Rows, Heads, Latent, Rotary, Chips>,
{
    type Output = HeadRows<bf16, Rows, Heads, Latent, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, cache, window, source): (
            &LatentQuery<Rows, Heads, Latent, Rotary, Chips>,
            &PagedLatent<Latent, Rotary, Chips>,
            &LocalWindow<Rows, Window, Chips>,
            Source,
        ),
    ) -> Self::Output {
        const {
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
}
