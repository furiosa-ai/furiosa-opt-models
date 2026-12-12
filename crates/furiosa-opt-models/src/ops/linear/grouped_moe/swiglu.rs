//! Generic grouped quantized SwiGLU expert leaf with runtime live-row and trip counts.
//!
//! - [`ExpertProj`] evaluates one expert's `down(bf16(silu(gate(x)) * up(x)))` over any
//!   single-row projection form (FP8 block-scaled, FP8 tensor-scaled, NVFP4, or BF16).
//! - [`GroupedSwiGlu`] evaluates `LOCAL_EXPERTS` local experts over `(activations, routes)` or
//!   compacted [`Compaction`] dispatch metadata, accumulating contributions in FP32 and rounding
//!   once to BF16 per row.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, Zero};
use furiosa_opt_std::prelude::*;

use super::DIRECT_SMALL_MAX_ROWS;
use super::compact_c0::{can_compact_c0, forward_compacted_c0};
use crate::Op;
use crate::load::Load;
use crate::ops::linear::{
    KeptDm, KeptOutputs, Linear, PackedTile, SliceOutputs,
    rows::{
        Cluster as KeptCluster, Half as KeptHalf, Kept as KeptSlices, Passes as LinearPasses,
        RowBlock as LinearRowBlock, RowBlocks as LinearRowBlocks,
        grouped::{C0Cluster, C0Kept, C0KeptDm, C0Rows, can_c0_shard},
    },
};
use crate::ops::normalization::{Chunk, FeatureSlices};
use crate::ops::pointwise::SwiGlu;
use crate::ops::routing::{Compaction, Routes};
use crate::ops::swiglu::{GateUp, rows::swiglu_c0_to_down_dm};
use crate::ops::vector::Silu as _;
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::form::{fp8, grouped::Packets};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::{self, Value};

axes![Lane = 2];

#[derive(Clone, Debug)]
struct BatchHalf<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BatchHalf<Rows> {
    const NAME: Ident = Ident::new("BatchHalf");
    const SIZE: usize = if Rows::SIZE >= 2 && Rows::SIZE.is_multiple_of(2) {
        Rows::SIZE / 2
    } else {
        Rows::SIZE
    };
}

#[derive(Clone, Debug)]
struct BatchParts<Rows, Hidden>(PhantomData<(Rows, Hidden)>);

impl<Rows: AxisName, Hidden: AxisName> AxisName for BatchParts<Rows, Hidden> {
    const NAME: Ident = Ident::new("BatchParts");
    const SIZE: usize = {
        let row_slices = BatchHalf::<Rows>::SIZE;
        assert!(row_slices > 0 && row_slices <= 256);
        assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(16));
        let by_slices = 256 / row_slices;
        let max_parts = if by_slices < 4 { by_slices } else { 4 };
        let units = Hidden::SIZE / 16;
        let mut parts = if max_parts < units { max_parts } else { units };
        while parts > 1 && !units.is_multiple_of(parts) {
            parts -= 1;
        }
        parts
    };
}

#[derive(Clone, Debug)]
struct BatchWidth<Rows, Hidden>(PhantomData<(Rows, Hidden)>);

impl<Rows: AxisName, Hidden: AxisName> AxisName for BatchWidth<Rows, Hidden> {
    const NAME: Ident = Ident::new("BatchWidth");
    const SIZE: usize = Hidden::SIZE / BatchParts::<Rows, Hidden>::SIZE;
}

#[derive(Clone, Debug)]
struct BatchMaxParts<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BatchMaxParts<Rows> {
    const NAME: Ident = Ident::new("BatchMaxParts");
    const SIZE: usize = 256 / BatchHalf::<Rows>::SIZE;
}

#[derive(Clone, Debug)]
struct BatchVrfChunk<Rows, Hidden>(PhantomData<(Rows, Hidden)>);

impl<Rows: AxisName, Hidden: AxisName> AxisName for BatchVrfChunk<Rows, Hidden> {
    const NAME: Ident = Ident::new("BatchVrfChunk");
    const SIZE: usize = {
        let bw = BatchWidth::<Rows, Hidden>::SIZE;
        let mut c = bw;
        while c > 16 && c * 4 + 256 > crate::specialize::VRF / 2 {
            assert!(c.is_multiple_of(2));
            c /= 2;
        }
        c
    };
}

type Bh<R> = Symbol<BatchHalf<R>>;
type Bw<R, H> = Symbol<BatchWidth<R, H>>;
type Bvc<R, H> = Symbol<BatchVrfChunk<R, H>>;
type Bmp<R> = Symbol<BatchMaxParts<R>>;
type BatchCluster<R> = m![R / ({ Bh<R> }) # 2];
type BatchSlice<R, H> = m![R % ({ Bh<R> }), H / ({ Bw<R, H> }) # ({ Bmp<R> })];
type BatchDm<D, R, H, C> =
    DmTensor<D, C, BatchCluster<R>, BatchSlice<R, H>, m![H % ({ Bw<R, H> })]>;
type BatchWeightDm<R, H, C> = DmTensor<f32, C, BatchCluster<R>, BatchSlice<R, H>, m![1 # 2]>;
type BatchWeightVrf<R, H, C> = VrfTensor<f32, C, BatchCluster<R>, BatchSlice<R, H>, m![1 # 8]>;

type FeatureDm<D, W, C> = DmTensor<D, C, Cluster, FeatureSlices<W>, m![W % ({ Symbol<Chunk<W>> })]>;
type FeatureVrf<D, W, C> =
    VrfTensor<D, C, Cluster, FeatureSlices<W>, m![W % ({ Symbol<Chunk<W>> })]>;
type ScalarVrf<D, W, C> = VrfTensor<D, C, Cluster, FeatureSlices<W>, m![1 # 8]>;
type Slots<D, R, K, C> = HbmTensor<D, C, m![R, K, 1 # 2]>;
type Located<R, K, C> = (Slots<i32, R, K, C>, Slots<i32, R, K, C>);
type ProjShape<H, I, C> = PhantomData<fn() -> (H, I, C)>;
type GroupedShape<H, I, K, C> = PhantomData<fn() -> (H, I, K, C)>;

/// Single-expert SwiGLU projection triple (`gate`, `up`, `down`) over any projection weight form.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Gate, Up, Down))]
pub struct ExpertProj<Gate, Up, Down, Hidden: AxisName, Intermediate: AxisName, Chips: M = Chip> {
    pub gate: Gate,
    pub up: Up,
    pub down: Down,
    shape: ProjShape<Hidden, Intermediate, Chips>,
}

impl<Gate, Up, Down, Hidden: AxisName, Intermediate: AxisName, Chips: M>
    ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>
{
    pub const fn new(gate: Gate, up: Up, down: Down) -> Self {
        Self {
            gate,
            up,
            down,
            shape: PhantomData,
        }
    }
}

impl<Gate, Up, Down, Hidden: AxisName, Intermediate: AxisName, Chips: M>
    Op<&HbmTensor<bf16, Chips, m![Hidden]>>
    for ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>
where
    Gate: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Intermediate]>,
        >,
    Up: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Intermediate]>,
        >,
    Down: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Intermediate]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Hidden]>,
    ) -> Self::Output {
        type Cs<W> = Symbol<Chunk<W>>;
        let gate = self.gate.forward(&mut *device, input);
        let up = self.up.forward(&mut *device, input);

        let gate_dm: FeatureDm<bf16, Intermediate, Chips> = gate.to_dm(&mut device.tdma);
        let up_dm: FeatureDm<bf16, Intermediate, Chips> = up.to_dm(&mut device.tdma);
        let up_vrf: FeatureVrf<f32, Intermediate, Chips> = device
            .sub
            .begin(up_dm.view())
            .fetch::<m![Intermediate % ({ Cs<Intermediate> }) / 16], m![Intermediate % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Intermediate % ({ Cs<Intermediate> }) / 8], m![Intermediate % 8]>()
            .to_vrf();
        let product: FeatureDm<bf16, Intermediate, Chips> = device
            .main
            .begin(gate_dm.view())
            .fetch::<m![Intermediate % ({ Cs<Intermediate> }) / 16], m![Intermediate % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Intermediate % ({ Cs<Intermediate> }) / 8], m![Intermediate % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Intermediate % ({ Cs<Intermediate> }) / 4],
                m![Intermediate % 4],
            >()
            .vector_silu()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
            .vector_widen_concat::<
                m![Intermediate % ({ Cs<Intermediate> }) / 8],
                m![Intermediate % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Intermediate % 8 # 16]>()
            .commit_trim::<m![Intermediate % 8]>()
            .commit();
        let product = product.to_hbm(&mut device.tdma);
        self.down.forward(device, &product)
    }
}

/// Batched SwiGLU expert (`down(swiglu(gate_up(x)))`) over a packed row-projection form.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(GateUpProj, DownProj))]
pub struct ExpertBatched<
    GateUpProj,
    DownProj,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M = Chip,
> {
    pub gate_up: GateUpProj,
    pub down: DownProj,
    shape: ProjShape<Hidden, Intermediate, Chips>,
}

impl<GateUpProj, DownProj, Hidden: AxisName, Intermediate: AxisName, Chips: M>
    ExpertBatched<GateUpProj, DownProj, Hidden, Intermediate, Chips>
{
    pub const fn new(gate_up: GateUpProj, down: DownProj) -> Self {
        Self {
            gate_up,
            down,
            shape: PhantomData,
        }
    }
}

impl<GateUpProj, DownProj, Rows: AxisName, Hidden: AxisName, Intermediate: AxisName, Chips: M>
    Op<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>
    for ExpertBatched<GateUpProj, DownProj, Hidden, Intermediate, Chips>
where
    GateUpProj: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Rows, { Symbol<GateUp<Intermediate>> }]>,
        >,
    DownProj: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Rows, Intermediate]>,
            Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    ) -> Self::Output {
        let gate_up = self.gate_up.forward(&mut *device, input);
        let mid = crate::Module::forward(&SwiGlu, &mut *device, (), &mut (), &gate_up);
        self.down.forward(device, &mid)
    }
}

/// Generic grouped quantized SwiGLU expert leaf executing local experts `first..first + N`.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(WeightForm, First))]
pub struct GroupedSwiGlu<
    WeightForm,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M = Chip,
    First = HbmTensor<i32, Chips, m![1 # 8]>,
    const SINGLE_BLOCK: bool = true,
> {
    /// Local expert projections owned by this chip.
    pub experts: [WeightForm; LOCAL_EXPERTS],
    /// Global expert index of local expert `0`, in the first lane of an eight-word vector.
    pub first: First,
    shape: GroupedShape<Hidden, Intermediate, TopK, Chips>,
}

impl<
    WeightForm,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const SINGLE_BLOCK: bool,
> GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First, SINGLE_BLOCK>
{
    pub const fn new(experts: [WeightForm; LOCAL_EXPERTS], first: First) -> Self {
        Self {
            experts,
            first,
            shape: PhantomData,
        }
    }

    fn locate<Rows: AxisName>(
        &self,
        device: &mut Device,
        indices: &Slots<i32, Rows, TopK, Chips>,
    ) -> Located<Rows, TopK, Chips>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    {
        type Each<D, R, K, C> = DmTensor<D, C, Cluster, m![1 # 256], m![R, K, 1 # 2]>;
        let first: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> =
            self.first.borrow().to_dm(&mut device.tdma);
        let first = scalar::register(device, &first);
        let indices: Each<i32, Rows, TopK, Chips> = indices.to_dm(&mut device.tdma);
        let local: Each<i32, Rows, TopK, Chips> = device
            .main
            .begin(indices.view())
            .fetch::<m![Rows, TopK], m![1 # 2]>()
            .collect::<m![Rows, TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &first)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let clamped: Each<i32, Rows, TopK, Chips> = device
            .main
            .begin(local.view())
            .fetch::<m![Rows, TopK], m![1 # 2]>()
            .collect::<m![Rows, TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Max, 0)
            .vector_clip(ClipBinaryOpI32::Min, LOCAL_EXPERTS as i32 - 1)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let mask: Each<i32, Rows, TopK, Chips> = device
            .main
            .begin(local.view())
            .fetch::<m![Rows, TopK], m![1 # 2]>()
            .collect::<m![Rows, TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::Greater(LOCAL_EXPERTS as i32 - 1),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(TagGuard::matches([Zero, Zero, Ignore, Ignore]), -1),
            )
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        (
            clamped.to_hbm(&mut device.tdma),
            mask.to_hbm(&mut device.tdma),
        )
    }

    fn eval_direct<Rows: AxisName>(
        &self,
        device: &mut Device,
        activations: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        indices: &Slots<i32, Rows, TopK, Chips>,
        weights: &Slots<f32, Rows, TopK, Chips>,
        live_rows: usize,
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        WeightForm: for<'a> Op<
                &'a HbmTensor<bf16, Chips, m![Hidden]>,
                Output = HbmTensor<bf16, Chips, m![Hidden]>,
            >,
    {
        type Cs<W> = Symbol<Chunk<W>>;
        const {
            assert!(LOCAL_EXPERTS > 0 && TopK::SIZE > 0);
        }
        let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();
        if live_rows == 0 {
            return output;
        }
        let (local_idx, local_mask) = self.locate(device, indices);

        for r in 0..live_rows {
            let mut row_x = HbmTensor::<bf16, Chips, m![Hidden]>::new();
            activations
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # (Rows), Hidden]>(r)
                .to_hbm_view(&mut device.tdma, row_x.view_mut());

            let row_dm: FeatureDm<bf16, Hidden, Chips> = row_x.to_dm(&mut device.tdma);
            let mut acc: FeatureDm<f32, Hidden, Chips> = device
                .main
                .begin(row_dm.view())
                .fetch::<m![Hidden % ({ Cs<Hidden> }) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

            for k in 0..TopK::SIZE {
                let mut at = HbmTensor::<i32, Chips, m![1]>::new();
                local_idx
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # (Rows), TopK, 1 # 2]>(r)
                    .tile::<m![TopK], 1, m![Rows = 1 # (Rows), TopK = 1 # (TopK), 1 # 2]>(k)
                    .to_hbm_view(&mut device.tdma, at.view_mut());
                let expert = at.view().to_spm(&mut device.tdma) as usize;
                let expert_out = self.experts[expert].forward(&mut *device, &row_x);
                let out_dm: FeatureDm<bf16, Hidden, Chips> = expert_out.to_dm(&mut device.tdma);

                let mut keep_hbm = HbmTensor::<i32, Chips, m![1 # 2]>::new();
                local_mask
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # (Rows), TopK, 1 # 2]>(r)
                    .tile::<m![TopK], 1, m![Rows = 1 # (Rows), TopK = 1 # (TopK), 1 # 2]>(k)
                    .to_hbm_view(&mut device.tdma, keep_hbm.view_mut());
                let keep_dm: DmTensor<i32, Chips, Cluster, m![256], m![1 # 2]> =
                    keep_hbm.to_dm(&mut device.tdma);
                // SAFETY: Every slice holds the same membership mask word.
                let keep_dm: DmTensor<i32, Chips, Cluster, FeatureSlices<Hidden>, m![1 # 2]> =
                    unsafe { keep_dm.reshape() };
                let keep_vrf: ScalarVrf<i32, Hidden, Chips> = device
                    .sub
                    .begin(keep_dm.view())
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();

                let mut wt_hbm = HbmTensor::<f32, Chips, m![1 # 2]>::new();
                weights
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # (Rows), TopK, 1 # 2]>(r)
                    .tile::<m![TopK], 1, m![Rows = 1 # (Rows), TopK = 1 # (TopK), 1 # 2]>(k)
                    .to_hbm_view(&mut device.tdma, wt_hbm.view_mut());
                let wt_dm: DmTensor<f32, Chips, Cluster, m![256], m![1 # 2]> =
                    wt_hbm.to_dm(&mut device.tdma);
                // SAFETY: Every slice holds the same routing weight scalar.
                let wt_dm: DmTensor<f32, Chips, Cluster, FeatureSlices<Hidden>, m![1 # 2]> =
                    unsafe { wt_dm.reshape() };
                let wt_vrf: ScalarVrf<f32, Hidden, Chips> = device
                    .sub
                    .begin(wt_dm.view())
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();

                let acc_vrf: FeatureVrf<f32, Hidden, Chips> = device
                    .sub
                    .begin(acc.view())
                    .fetch::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                acc = device
                    .main
                    .begin(out_dm.view())
                    .fetch::<m![Hidden % ({ Cs<Hidden> }) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, &keep_vrf)
                    .vector_reinterpret::<f32>()
                    .vector_narrow_split::<m![Hidden % ({ Cs<Hidden> }) / 4], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &acc_vrf)
                    .vector_widen_concat::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
            }

            let rounded: FeatureDm<bf16, Hidden, Chips> = device
                .main
                .begin(acc.view())
                .fetch::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            rounded.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} (Rows), Hidden]>(r),
            );
        }
        output
    }

    fn eval_compacted<LocalExperts: AxisName, Rows: AxisName>(
        &self,
        device: &mut Device,
        activations: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        compaction: &Compaction<LocalExperts, Rows, TopK, Chips>,
        live_rows: usize,
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]>
    where
        First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
        WeightForm: for<'a> Op<
                &'a HbmTensor<bf16, Chips, m![Hidden]>,
                Output = HbmTensor<bf16, Chips, m![Hidden]>,
            >,
    {
        type Cs<W> = Symbol<Chunk<W>>;
        const {
            assert!(LocalExperts::SIZE == LOCAL_EXPERTS);
            assert!(LOCAL_EXPERTS > 0 && TopK::SIZE > 0);
        }
        if live_rows <= const { DIRECT_SMALL_MAX_ROWS as usize } {
            return self.eval_direct(
                device,
                activations,
                &compaction.direct_indices,
                &compaction.direct_weights,
                live_rows,
            );
        }

        let mut accum = HbmTensor::<f32, Chips, m![Rows, Hidden]>::new();
        for r in 0..live_rows {
            let row_dm: FeatureDm<bf16, Hidden, Chips> = activations
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # (Rows), Hidden]>(r)
                .to_dm(&mut device.tdma);
            let zeros: FeatureDm<f32, Hidden, Chips> = device
                .main
                .begin(row_dm.view())
                .fetch::<m![Hidden % ({ Cs<Hidden> }) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            zeros.view().to_hbm_view(
                &mut device.tdma,
                accum
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} (Rows), Hidden]>(r),
            );
        }

        for e in 0..LOCAL_EXPERTS {
            let mut count_hbm = HbmTensor::<i32, Chips, m![1]>::new();
            compaction
                .counts
                .view()
                .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), 1 # 2]>(e)
                .to_hbm_view(&mut device.tdma, count_hbm.view_mut());
            let trips = count_hbm.extent::<m![Rows]>();

            for slot in 0..trips {
                let mut src_hbm = HbmTensor::<i32, Chips, m![1]>::new();
                compaction
                    .gather_indices
                    .view()
                    .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), Rows, 1 # 2]>(e)
                    .tile::<m![Rows], 1, m![LocalExperts = 1 # (LocalExperts), Rows = 1 # (Rows), 1 # 2]>(slot)
                    .to_hbm_view(&mut device.tdma, src_hbm.view_mut());
                let src = src_hbm.view().to_spm(&mut device.tdma) as usize;

                let mut row_x = HbmTensor::<bf16, Chips, m![Hidden]>::new();
                activations
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # (Rows), Hidden]>(src)
                    .to_hbm_view(&mut device.tdma, row_x.view_mut());
                let expert_out = self.experts[e].forward(&mut *device, &row_x);
                let out_dm: FeatureDm<bf16, Hidden, Chips> = expert_out.to_dm(&mut device.tdma);

                let mut wt_hbm = HbmTensor::<f32, Chips, m![1 # 2]>::new();
                compaction
                    .combine_weights
                    .view()
                    .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), Rows, 1 # 2]>(e)
                    .tile::<m![Rows], 1, m![LocalExperts = 1 # (LocalExperts), Rows = 1 # (Rows), 1 # 2]>(slot)
                    .to_hbm_view(&mut device.tdma, wt_hbm.view_mut());
                let wt_dm: DmTensor<f32, Chips, Cluster, m![256], m![1 # 2]> =
                    wt_hbm.to_dm(&mut device.tdma);
                // SAFETY: Every slice holds the same combine weight scalar.
                let wt_dm: DmTensor<f32, Chips, Cluster, FeatureSlices<Hidden>, m![1 # 2]> =
                    unsafe { wt_dm.reshape() };
                let wt_vrf: ScalarVrf<f32, Hidden, Chips> = device
                    .sub
                    .begin(wt_dm.view())
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();

                let prev_dm: FeatureDm<f32, Hidden, Chips> = accum
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # (Rows), Hidden]>(src)
                    .to_dm(&mut device.tdma);
                let prev_vrf: FeatureVrf<f32, Hidden, Chips> = device
                    .sub
                    .begin(prev_dm.view())
                    .fetch::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let updated: FeatureDm<f32, Hidden, Chips> = device
                    .main
                    .begin(out_dm.view())
                    .fetch::<m![Hidden % ({ Cs<Hidden> }) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Hidden % ({ Cs<Hidden> }) / 4], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
                    .vector_widen_concat::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                updated.view().to_hbm_view(
                    &mut device.tdma,
                    accum
                        .view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} (Rows), Hidden]>(src),
                );
            }
        }

        let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();
        for r in 0..live_rows {
            let acc_dm: FeatureDm<f32, Hidden, Chips> = accum
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # (Rows), Hidden]>(r)
                .to_dm(&mut device.tdma);
            let rounded: FeatureDm<bf16, Hidden, Chips> = device
                .main
                .begin(acc_dm.view())
                .fetch::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                .collect::<m![Hidden % ({ Cs<Hidden> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            rounded.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} (Rows), Hidden]>(r),
            );
        }
        output
    }
}

impl<
    WeightForm,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Routes<Rows, TopK, Chips>,
    )> for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
{
}

impl<
    WeightForm,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (activations, routes): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GroupedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupedSwiGlu requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Nvfp4 | Quant::Inherit),
                "GroupedSwiGlu requires Quant::Fp8, Quant::Nvfp4, or Quant::Inherit"
            );
        }
        self.eval_direct(
            device,
            activations,
            &routes.indices,
            &routes.weights,
            Rows::SIZE,
        )
    }
}

impl<
    WeightForm,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    TopK: AxisName,
    Chips: M,
    First,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const LOCAL_EXPERTS: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<
    WeightForm,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Routes<Rows, TopK, Chips>,
        &Value<Chips>,
    )> for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
{
}

impl<
    WeightForm,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (activations, routes, count): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GroupedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupedSwiGlu requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Nvfp4 | Quant::Inherit),
                "GroupedSwiGlu requires Quant::Fp8, Quant::Nvfp4, or Quant::Inherit"
            );
        }
        let live_rows = count.extent::<m![Rows]>();
        self.eval_direct(
            device,
            activations,
            &routes.indices,
            &routes.weights,
            live_rows,
        )
    }
}

impl<
    WeightForm,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    TopK: AxisName,
    Chips: M,
    First,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const LOCAL_EXPERTS: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<
    WeightForm,
    Aux,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    !Op<(
        &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
        &Routes<Rows, TopK, Chips>,
    )> for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
{
}

impl<
    WeightForm,
    Aux,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Routes<Rows, TopK, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        ((activations, _, count), routes): (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GroupedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupedSwiGlu requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Nvfp4 | Quant::Inherit),
                "GroupedSwiGlu requires Quant::Fp8, Quant::Nvfp4, or Quant::Inherit"
            );
        }
        let live_rows = count.extent::<m![Rows]>();
        self.eval_direct(
            device,
            activations,
            &routes.indices,
            &routes.weights,
            live_rows,
        )
    }
}

impl<
    WeightForm,
    Aux,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    TopK: AxisName,
    Chips: M,
    First,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const LOCAL_EXPERTS: usize,
>
    crate::Module<
        (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Routes<Rows, TopK, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<
    Gate,
    Up,
    Down,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Compaction<LocalExperts, Rows, TopK, Chips>,
        &Value<Chips>,
    )>
    for GroupedSwiGlu<
        ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
{
}

impl<
    Gate,
    Up,
    Down,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    >
    for GroupedSwiGlu<
        ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (activations, compaction, count): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GroupedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupedSwiGlu requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Nvfp4 | Quant::Inherit),
                "GroupedSwiGlu requires Quant::Fp8, Quant::Nvfp4, or Quant::Inherit"
            );
        }
        let live_rows = count.extent::<m![Rows]>();
        self.eval_compacted(device, activations, compaction, live_rows)
    }
}

impl<
    Gate,
    Up,
    Down,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    TopK: AxisName,
    Chips: M,
    First,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const LOCAL_EXPERTS: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    >
    for GroupedSwiGlu<
        ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    ExpertProj<Gate, Up, Down, Hidden, Intermediate, Chips>: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<
    W,
    S,
    WD,
    SD,
    Tile: AxisName,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Compaction<LocalExperts, Rows, TopK, Chips>,
        &Value<Chips>,
    )>
    for GroupedSwiGlu<
        ExpertBatched<
            Linear<
                Hidden,
                GateUp<Intermediate>,
                Chips,
                fp8::Rows<m![Hidden], m![{ Symbol<GateUp<Intermediate>> }], W, S, PackedTile<Tile>>,
            >,
            Linear<
                Intermediate,
                Hidden,
                Chips,
                fp8::Rows<m![Intermediate], m![Hidden], WD, SD, PackedTile<Tile>>,
            >,
            Hidden,
            Intermediate,
            Chips,
        >,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
{
}

impl<
    W,
    S,
    WD,
    SD,
    Tile: AxisName,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    >
    for GroupedSwiGlu<
        ExpertBatched<
            Linear<
                Hidden,
                GateUp<Intermediate>,
                Chips,
                fp8::Rows<m![Hidden], m![{ Symbol<GateUp<Intermediate>> }], W, S, PackedTile<Tile>>,
            >,
            Linear<
                Intermediate,
                Hidden,
                Chips,
                fp8::Rows<m![Intermediate], m![Hidden], WD, SD, PackedTile<Tile>>,
            >,
            Hidden,
            Intermediate,
            Chips,
        >,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<Hidden, GateUp<Intermediate>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<Intermediate>> }]>>,
    WD: Borrow<HbmTensor<f8e4m3, Chips, Packets<Intermediate, Hidden, Tile>>>,
    SD: Borrow<HbmTensor<f32, Chips, m![Hidden]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (activations, compaction, count): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GroupedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupedSwiGlu requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Nvfp4 | Quant::Inherit),
                "GroupedSwiGlu requires Quant::Fp8, Quant::Nvfp4, or Quant::Inherit"
            );
        }
        type GuLinear<H, I, C, W, S, T> = Linear<
            H,
            GateUp<I>,
            C,
            fp8::Rows<m![H], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<T>>,
        >;
        const {
            assert!(LocalExperts::SIZE == LOCAL_EXPERTS);
            assert!(LOCAL_EXPERTS > 0 && TopK::SIZE > 0);
            assert!(BatchVrfChunk::<Rows, Hidden>::SIZE * 4 + 256 <= crate::specialize::VRF);
        }
        let active = compaction.active_count.extent::<m![LocalExperts]>();
        if active == 0 {
            let x_dm: BatchDm<bf16, Rows, Hidden, Chips> = activations.to_dm(&mut device.tdma);
            let zeros: BatchDm<bf16, Rows, Hidden, Chips> = device
                .main
                .begin(x_dm.view())
                .fetch::<m![Hidden % ({ Bw<Rows, Hidden> }) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            return zeros.to_hbm(&mut device.tdma);
        }

        let live = count.extent::<m![Rows]>();
        let c0_ready = const {
            crate::ops::linear::rows::grouped::can_c0_shard::<
                Hidden,
                GateUp<Intermediate>,
                Rows,
                Tile,
            >() && crate::ops::linear::rows::grouped::can_c0_shard::<Intermediate, Hidden, Rows, Tile>(
            ) && Rows::SIZE > 64
                && Rows::SIZE.is_multiple_of(64)
                && 8 * KeptOutputs::<Intermediate, Hidden, Rows>::SIZE * 4 + 256
                    <= crate::specialize::VRF
        };
        if c0_ready && live <= 8 {
            self.forward_c0::<LocalExperts, Rows, 8>(device, activations, compaction, active)
        } else if c0_ready && live <= 16 {
            self.forward_c0::<LocalExperts, Rows, 16>(device, activations, compaction, active)
        } else if c0_ready && live <= 64 {
            self.forward_c0::<LocalExperts, Rows, 64>(device, activations, compaction, active)
        } else if const {
            <LinearRowBlocks<Rows> as AxisName>::SIZE == 1
                && <LinearPasses<Intermediate, Hidden, Rows> as AxisName>::SIZE == 1
                && crate::tensor::form::grouped::PacketK::<Intermediate, Hidden, Tile>::SIZE == 8
                && 8 * KeptOutputs::<Intermediate, Hidden, Rows>::SIZE * 4 + 256
                    <= crate::specialize::VRF
        } {
            self.forward_kept_dm::<LocalExperts, Rows>(device, activations, compaction, active)
        } else {
            let operand = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::load_w8a8::<Rows>(
                device,
                activations,
            );
            let e0 =
                read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, 0);
            let gu0 = self.experts[e0]
                .gate_up
                .forward_w8a8_kept_dm::<Rows>(&mut *device, &operand);
            let mid0 = Op::forward(&crate::ops::linear::GroupedOut(SwiGlu), &mut *device, &gu0);
            let out0 = Op::forward(&self.experts[e0].down, &mut *device, &mid0);
            let mut accum = scale_to_accum_dm::<LocalExperts, Rows, Hidden, Chips>(
                device,
                &out0,
                &compaction.row_weights,
                e0,
            );
            for idx in 1..active {
                let e = read_active_expert::<LocalExperts, Chips>(
                    device,
                    &compaction.active_experts,
                    idx,
                );
                let gu = self.experts[e]
                    .gate_up
                    .forward_w8a8_kept_dm::<Rows>(&mut *device, &operand);
                let mid = Op::forward(&crate::ops::linear::GroupedOut(SwiGlu), &mut *device, &gu);
                let out = Op::forward(&self.experts[e].down, &mut *device, &mid);
                accum = fma_accum_dm::<LocalExperts, Rows, Hidden, Chips>(
                    device,
                    &out,
                    &compaction.row_weights,
                    e,
                    &accum,
                );
            }
            round_accum_dm_to_bf16::<Rows, Hidden, Chips>(device, &accum)
        }
    }
}

impl<
    W,
    S,
    WD,
    SD,
    Tile: AxisName,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    TopK: AxisName,
    Chips: M,
    First,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const LOCAL_EXPERTS: usize,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    >
    for GroupedSwiGlu<
        ExpertBatched<
            Linear<
                Hidden,
                GateUp<Intermediate>,
                Chips,
                fp8::Rows<m![Hidden], m![{ Symbol<GateUp<Intermediate>> }], W, S, PackedTile<Tile>>,
            >,
            Linear<
                Intermediate,
                Hidden,
                Chips,
                fp8::Rows<m![Intermediate], m![Hidden], WD, SD, PackedTile<Tile>>,
            >,
            Hidden,
            Intermediate,
            Chips,
        >,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<Hidden, GateUp<Intermediate>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<Intermediate>> }]>>,
    WD: Borrow<HbmTensor<f8e4m3, Chips, Packets<Intermediate, Hidden, Tile>>>,
    SD: Borrow<HbmTensor<f32, Chips, m![Hidden]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    WeightForm,
    Aux,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    !Op<(
        &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
        &Compaction<LocalExperts, Rows, TopK, Chips>,
    )> for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
{
}

impl<
    WeightForm,
    Aux,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Compaction<LocalExperts, Rows, TopK, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        ((activations, _, count), compaction): (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Compaction<LocalExperts, Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "GroupedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupedSwiGlu requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Nvfp4 | Quant::Inherit),
                "GroupedSwiGlu requires Quant::Fp8, Quant::Nvfp4, or Quant::Inherit"
            );
        }
        let live_rows = count.extent::<m![Rows]>();
        self.eval_compacted(device, activations, compaction, live_rows)
    }
}

impl<
    WeightForm,
    Aux,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    TopK: AxisName,
    Chips: M,
    First,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const LOCAL_EXPERTS: usize,
>
    crate::Module<
        (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Compaction<LocalExperts, Rows, TopK, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for GroupedSwiGlu<WeightForm, Hidden, Intermediate, LOCAL_EXPERTS, TopK, Chips, First>
where
    First: Borrow<HbmTensor<i32, Chips, m![1 # 8]>>,
    WeightForm: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, Aux, Value<Chips>),
            &Compaction<LocalExperts, Rows, TopK, Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

#[derive(Clone, Debug)]
struct MoePrefixRows<const P: usize>;

impl<
    W,
    S,
    WD,
    SD,
    Tile: AxisName,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Compaction<LocalExperts, Rows, TopK, Chips>,
        &Value<Chips>,
    )>
    for GroupedSwiGlu<
        ExpertBatched<
            Linear<
                Hidden,
                GateUp<Intermediate>,
                Chips,
                fp8::Rows<m![Hidden], m![{ Symbol<GateUp<Intermediate>> }], W, S, PackedTile<Tile>>,
            >,
            Linear<
                Intermediate,
                Hidden,
                Chips,
                fp8::Rows<m![Intermediate], m![Hidden], WD, SD, PackedTile<Tile>>,
            >,
            Hidden,
            Intermediate,
            Chips,
        >,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
        false,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<Hidden, GateUp<Intermediate>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<Intermediate>> }]>>,
    WD: Borrow<HbmTensor<f8e4m3, Chips, Packets<Intermediate, Hidden, Tile>>>,
    SD: Borrow<HbmTensor<f32, Chips, m![Hidden]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (activations, compaction, _): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Compaction<LocalExperts, Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(LocalExperts::SIZE == LOCAL_EXPERTS);
            assert!(LOCAL_EXPERTS > 0 && TopK::SIZE > 0);
            assert!(BatchVrfChunk::<Rows, Hidden>::SIZE * 4 + 256 <= crate::specialize::VRF);
        }
        let active = compaction.active_count.extent::<m![LocalExperts]>();
        if active == 0 {
            let x_dm: BatchDm<bf16, Rows, Hidden, Chips> = activations.to_dm(&mut device.tdma);
            let zeros: BatchDm<bf16, Rows, Hidden, Chips> = device
                .main
                .begin(x_dm.view())
                .fetch::<m![Hidden % ({ Bw<Rows, Hidden> }) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            return zeros.to_hbm(&mut device.tdma);
        }

        if const { can_compact_c0::<Hidden, Intermediate, Rows, Tile, 32>() } {
            return forward_compacted_c0::<
                W,
                S,
                WD,
                SD,
                Tile,
                LocalExperts,
                Rows,
                Hidden,
                Intermediate,
                LOCAL_EXPERTS,
                TopK,
                Chips,
                First,
                false,
                32,
            >(self, device, activations, compaction, active);
        }

        let e0 = read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, 0);
        let gu0 = self.experts[e0].gate_up.forward(&mut *device, activations);
        let mid0 = crate::Module::forward(&SwiGlu, &mut *device, (), &mut (), &gu0);
        let out0 = self.experts[e0].down.forward(&mut *device, &mid0);
        let mut accum = scale_to_accum_dm::<LocalExperts, Rows, Hidden, Chips>(
            device,
            &out0,
            &compaction.row_weights,
            e0,
        );
        for idx in 1..active {
            let e =
                read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, idx);
            let gu = self.experts[e].gate_up.forward(&mut *device, activations);
            let mid = crate::Module::forward(&SwiGlu, &mut *device, (), &mut (), &gu);
            let out = self.experts[e].down.forward(&mut *device, &mid);
            accum = fma_accum_dm::<LocalExperts, Rows, Hidden, Chips>(
                device,
                &out,
                &compaction.row_weights,
                e,
                &accum,
            );
        }
        round_accum_dm_to_bf16::<Rows, Hidden, Chips>(device, &accum)
    }
}

impl<
    W,
    S,
    WD,
    SD,
    Tile: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
>
    GroupedSwiGlu<
        ExpertBatched<
            Linear<
                Hidden,
                GateUp<Intermediate>,
                Chips,
                fp8::Rows<m![Hidden], m![{ Symbol<GateUp<Intermediate>> }], W, S, PackedTile<Tile>>,
            >,
            Linear<
                Intermediate,
                Hidden,
                Chips,
                fp8::Rows<m![Intermediate], m![Hidden], WD, SD, PackedTile<Tile>>,
            >,
            Hidden,
            Intermediate,
            Chips,
        >,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<Hidden, GateUp<Intermediate>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<Intermediate>> }]>>,
    WD: Borrow<HbmTensor<f8e4m3, Chips, Packets<Intermediate, Hidden, Tile>>>,
    SD: Borrow<HbmTensor<f32, Chips, m![Hidden]>>,
{
    fn forward_c0<LocalExperts: AxisName, Rows: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        activations: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        compaction: &Compaction<LocalExperts, Rows, TopK, Chips>,
        active: usize,
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        type GuLinear<H, I, C, W, S, T> = Linear<
            H,
            GateUp<I>,
            C,
            fp8::Rows<m![H], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<T>>,
        >;
        type DownLinear<I, H, C, WD, SD, T> =
            Linear<I, H, C, fp8::Rows<m![I], m![H], WD, SD, PackedTile<T>>>;

        let operand = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::load_w8a8_c0::<Rows, C0>(
            device,
            activations,
        );
        let e0 = read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, 0);
        let gu_slab0 = self.experts[e0].gate_up.slab_c0::<Rows, C0>(device);
        let down_slab0 = self.experts[e0].down.slab_c0::<Rows, C0>(device);
        let gu0 = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::contract_w8a8_c0_slab::<
            Rows,
            C0,
        >(device, &gu_slab0, &operand);
        let mid0 =
            swiglu_c0_to_down_dm::<Hidden, Intermediate, Hidden, Rows, Chips, C0>(device, &gu0);
        if active == 1 {
            let out0 =
                DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::down_w8a8_c0_from_dm_slab::<
                    Rows,
                    C0,
                >(device, &down_slab0, &mid0);
            let accum = scale_c0_accum::<LocalExperts, Intermediate, Hidden, Rows, Chips, C0>(
                device,
                &out0,
                &compaction.row_weights,
                e0,
            );
            let rounded = round_c0_accum::<Intermediate, Hidden, Rows, Chips, C0>(device, &accum);
            return DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::store_c0_hbm::<Rows, C0>(
                device, &rounded,
            );
        }
        let e1 = read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, 1);
        let mut gu_slab = self.experts[e1].gate_up.slab_c0::<Rows, C0>(device);
        let out0 =
            DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::down_w8a8_c0_from_dm_slab::<
                Rows,
                C0,
            >(device, &down_slab0, &mid0);
        let mut accum = scale_c0_accum::<LocalExperts, Intermediate, Hidden, Rows, Chips, C0>(
            device,
            &out0,
            &compaction.row_weights,
            e0,
        );
        let mut down_slab = self.experts[e1].down.slab_c0::<Rows, C0>(device);
        let mut wt_dm =
            load_c0_expert_weights_dm::<LocalExperts, Intermediate, Hidden, Rows, Chips, C0>(
                device,
                &compaction.row_weights,
                e1,
            );
        for idx in 2..active {
            let gu = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::contract_w8a8_c0_slab::<
                Rows,
                C0,
            >(device, &gu_slab, &operand);
            let mid_dm =
                swiglu_c0_to_down_dm::<Hidden, Intermediate, Hidden, Rows, Chips, C0>(device, &gu);
            let e_next =
                read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, idx);
            gu_slab = self.experts[e_next].gate_up.slab_c0::<Rows, C0>(device);
            let out =
                DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::down_w8a8_c0_from_dm_slab::<
                    Rows,
                    C0,
                >(device, &down_slab, &mid_dm);
            accum = fma_c0_accum_dm::<Intermediate, Hidden, Rows, Chips, C0>(
                device, &out, &wt_dm, &accum,
            );
            down_slab = self.experts[e_next].down.slab_c0::<Rows, C0>(device);
            wt_dm = load_c0_expert_weights_dm::<LocalExperts, Intermediate, Hidden, Rows, Chips, C0>(
                device,
                &compaction.row_weights,
                e_next,
            );
        }
        let gu_last = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::contract_w8a8_c0_slab::<
            Rows,
            C0,
        >(device, &gu_slab, &operand);
        let mid_last =
            swiglu_c0_to_down_dm::<Hidden, Intermediate, Hidden, Rows, Chips, C0>(device, &gu_last);
        let out_last =
            DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::down_w8a8_c0_from_dm_slab::<
                Rows,
                C0,
            >(device, &down_slab, &mid_last);
        accum = fma_c0_accum_dm::<Intermediate, Hidden, Rows, Chips, C0>(
            device, &out_last, &wt_dm, &accum,
        );
        let rounded = round_c0_accum::<Intermediate, Hidden, Rows, Chips, C0>(device, &accum);
        DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::store_c0_hbm::<Rows, C0>(
            device, &rounded,
        )
    }

    fn forward_kept_dm<LocalExperts: AxisName, Rows: AxisName>(
        &self,
        device: &mut Device,
        activations: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        compaction: &Compaction<LocalExperts, Rows, TopK, Chips>,
        active: usize,
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        type GuLinear<H, I, C, W, S, T> = Linear<
            H,
            GateUp<I>,
            C,
            fp8::Rows<m![H], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<T>>,
        >;
        type DownLinear<I, H, C, WD, SD, T> =
            Linear<I, H, C, fp8::Rows<m![I], m![H], WD, SD, PackedTile<T>>>;
        type MidGroup<H, I, R> = SliceOutputs<H, GateUp<I>, R>;

        let operand = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::load_w8a8::<Rows>(
            device,
            activations,
        );
        let e0 = read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, 0);
        let gu0 = self.experts[e0]
            .gate_up
            .forward_w8a8_kept_dm::<Rows>(&mut *device, &operand);
        let mid0 = Op::forward(&crate::ops::linear::GroupedOut(SwiGlu), &mut *device, &gu0);
        let out0 = self.experts[e0]
            .down
            .forward_w8a8_grouped_kept_dm::<Rows, MidGroup<Hidden, Intermediate, Rows>>(
                &mut *device,
                &mid0,
            );
        let mut accum = scale_kept_accum::<LocalExperts, Intermediate, Hidden, Rows, Chips>(
            device,
            &out0,
            &compaction.row_weights,
            e0,
        );
        for idx in 1..active {
            let e =
                read_active_expert::<LocalExperts, Chips>(device, &compaction.active_experts, idx);
            let gu = self.experts[e]
                .gate_up
                .forward_w8a8_kept_dm::<Rows>(&mut *device, &operand);
            let mid = Op::forward(&crate::ops::linear::GroupedOut(SwiGlu), &mut *device, &gu);
            let out = self.experts[e]
                .down
                .forward_w8a8_grouped_kept_dm::<Rows, MidGroup<Hidden, Intermediate, Rows>>(
                    &mut *device,
                    &mid,
                );
            accum = fma_kept_accum::<LocalExperts, Intermediate, Hidden, Rows, Chips>(
                device,
                &out,
                &compaction.row_weights,
                e,
                &accum,
            );
        }
        let rounded = round_kept_accum::<Intermediate, Hidden, Rows, Chips>(device, &accum);
        DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::store_kept_dm_hbm::<Rows>(
            device, rounded,
        )
    }
}

fn load_kept_expert_weights_vrf<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> VrfTensor<
    f32,
    Chips,
    KeptCluster<Rows>,
    KeptSlices<Intermediate, Hidden, Rows>,
    m![{ Symbol<LinearRowBlock<Rows>> } % 8, 1 # 8],
> {
    type B<R> = Symbol<LinearRowBlock<R>>;
    type Hr<R> = Symbol<KeptHalf<R>>;
    // SAFETY: `Rows == B<Rows>` splits into `[cluster, row_group, row % 8]` matching `KeptDm`.
    let wt_pair: DmTensor<
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Lane],
    > = unsafe {
        row_weights
            .view()
            .reshape::<Chips, m![LocalExperts, { B<Rows> } / ({ Hr<Rows> }), { B<Rows> } % ({ Hr<Rows> }) / 8, { B<Rows> } % 8, Lane]>()
            .tile::<m![LocalExperts], 1, m![
                LocalExperts = 1 # (LocalExperts),
                { B<Rows> } / ({ Hr<Rows> }),
                { B<Rows> } % ({ Hr<Rows> }) / 8,
                { B<Rows> } % 8,
                Lane
            ]>(expert)
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Inverse of the contiguous pair reshape above; lane 0 holds each row's weight.
    let wt_dm: DmTensor<
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, 1 # 2],
    > = unsafe { wt_pair.reshape() };
    device
        .sub
        .begin(wt_dm.view())
        .fetch::<m![{ B<Rows> } % 8], m![1 # 2]>()
        .collect::<m![{ B<Rows> } % 8], m![1 # 8]>()
        .to_vrf()
}

fn scale_kept_accum<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    out_dm: &KeptDm<bf16, Intermediate, Hidden, Rows, Chips>,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> KeptDm<f32, Intermediate, Hidden, Rows, Chips> {
    type B<R> = Symbol<LinearRowBlock<R>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;
    let wt_vrf = load_kept_expert_weights_vrf::<LocalExperts, Intermediate, Hidden, Rows, Chips>(
        device,
        row_weights,
        expert,
    );
    // SAFETY: `Passes == 1` (`Hidden / PassOutputs == 1`), dropping the unit outer axis for VE.
    let flat: DmTensorView<
        '_,
        bf16,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = unsafe { out_dm.view().reshape() };
    let res: DmTensor<
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = device
        .main
        .begin(flat)
        .fetch::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
        .vector_widen_concat::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // SAFETY: Restore unit `Hidden / PassOutputs` axis of `KeptDm`.
    unsafe { res.reshape() }
}

fn fma_kept_accum<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    out_dm: &KeptDm<bf16, Intermediate, Hidden, Rows, Chips>,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
    prev_dm: &KeptDm<f32, Intermediate, Hidden, Rows, Chips>,
) -> KeptDm<f32, Intermediate, Hidden, Rows, Chips> {
    type B<R> = Symbol<LinearRowBlock<R>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;
    let wt_vrf = load_kept_expert_weights_vrf::<LocalExperts, Intermediate, Hidden, Rows, Chips>(
        device,
        row_weights,
        expert,
    );
    // SAFETY: `Passes == 1`, dropping the unit outer axis for VE.
    let flat_out: DmTensorView<
        '_,
        bf16,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = unsafe { out_dm.view().reshape() };
    let flat_prev: DmTensorView<
        '_,
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = unsafe { prev_dm.view().reshape() };
    let prev_vrf: VrfTensor<
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = device
        .sub
        .begin(flat_prev)
        .fetch::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .collect::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .to_vrf();
    let res: DmTensor<
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = device
        .main
        .begin(flat_out)
        .fetch::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
        .vector_widen_concat::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // SAFETY: Restore unit `Hidden / PassOutputs` axis of `KeptDm`.
    unsafe { res.reshape() }
}

fn round_kept_accum<Intermediate: AxisName, Hidden: AxisName, Rows: AxisName, Chips: M>(
    device: &mut Device,
    acc_dm: &KeptDm<f32, Intermediate, Hidden, Rows, Chips>,
) -> KeptDm<bf16, Intermediate, Hidden, Rows, Chips> {
    type B<R> = Symbol<LinearRowBlock<R>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;
    // SAFETY: `Passes == 1`, dropping the unit outer axis for VE.
    let flat: DmTensorView<
        '_,
        f32,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = unsafe { acc_dm.view().reshape() };
    let res: DmTensor<
        bf16,
        Chips,
        KeptCluster<Rows>,
        KeptSlices<Intermediate, Hidden, Rows>,
        m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = device
        .main
        .begin(flat)
        .fetch::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .collect::<
            m![{ B<Rows> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // SAFETY: Restore unit `Hidden / PassOutputs` axis of `KeptDm`.
    unsafe { res.reshape() }
}

fn load_c0_expert_weights_dm<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> DmTensor<
    f32,
    Chips,
    C0Cluster<Intermediate, Hidden, Rows>,
    C0Kept<Intermediate, Hidden, Rows, C0>,
    m![{ Symbol<C0Rows<Intermediate, Hidden, Rows, C0>> } % 8, 1 # 2],
> {
    type Cr<I, H, R, const C0: usize> = Symbol<C0Rows<I, H, R, C0>>;
    // SAFETY: `1 # 2` and `Lane` (= 2) share 8-byte slots; `[C0 / 8 # (Rows / 8), C0 % 8]` selects the first `C0` rows.
    let wt_pair: DmTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, C0>,
        m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Lane],
    > = unsafe {
        row_weights
            .view()
            .reshape::<Chips, m![LocalExperts, { Cr<Intermediate, Hidden, Rows, C0> } / 8 # (Rows / 8), { Cr<Intermediate, Hidden, Rows, C0> } % 8, Lane]>()
            .tile::<m![LocalExperts], 1, m![
                LocalExperts = 1 # (LocalExperts),
                { Cr<Intermediate, Hidden, Rows, C0> } / 8 # (Rows / 8),
                { Cr<Intermediate, Hidden, Rows, C0> } % 8,
                Lane
            ]>(expert)
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Inverse of the contiguous pair reshape above; lane 0 holds each row's weight.
    unsafe { wt_pair.reshape() }
}

fn load_c0_expert_weights_vrf<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> VrfTensor<
    f32,
    Chips,
    C0Cluster<Intermediate, Hidden, Rows>,
    C0Kept<Intermediate, Hidden, Rows, C0>,
    m![{ Symbol<C0Rows<Intermediate, Hidden, Rows, C0>> } % 8, 1 # 8],
> {
    type Cr<I, H, R, const C0: usize> = Symbol<C0Rows<I, H, R, C0>>;
    let wt_dm = load_c0_expert_weights_dm::<LocalExperts, Intermediate, Hidden, Rows, Chips, C0>(
        device,
        row_weights,
        expert,
    );
    device
        .sub
        .begin(wt_dm.view())
        .fetch::<m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8], m![1 # 2]>()
        .collect::<m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8], m![1 # 8]>()
        .to_vrf()
}

fn scale_c0_accum<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    out_dm: &C0KeptDm<Intermediate, Hidden, Rows, Chips, C0>,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> C0KeptDm<Intermediate, Hidden, Rows, Chips, C0, f32> {
    type Cr<I, H, R, const C0: usize> = Symbol<C0Rows<I, H, R, C0>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;
    let wt_vrf = load_c0_expert_weights_vrf::<LocalExperts, Intermediate, Hidden, Rows, Chips, C0>(
        device,
        row_weights,
        expert,
    );
    device
        .main
        .begin(out_dm.view())
        .fetch::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
        .vector_widen_concat::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn fma_c0_accum_dm<
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    out_dm: &C0KeptDm<Intermediate, Hidden, Rows, Chips, C0>,
    wt_dm: &DmTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, C0>,
        m![{ Symbol<C0Rows<Intermediate, Hidden, Rows, C0>> } % 8, 1 # 2],
    >,
    prev_dm: &C0KeptDm<Intermediate, Hidden, Rows, Chips, C0, f32>,
) -> C0KeptDm<Intermediate, Hidden, Rows, Chips, C0, f32> {
    type Cr<I, H, R, const C0: usize> = Symbol<C0Rows<I, H, R, C0>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;
    let wt_vrf: VrfTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, C0>,
        m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, 1 # 8],
    > = device
        .sub
        .begin(wt_dm.view())
        .fetch::<m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8], m![1 # 2]>()
        .collect::<m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8], m![1 # 8]>()
        .to_vrf();
    let prev_vrf: VrfTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, C0>,
        m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = device
        .sub
        .begin(prev_dm.view())
        .fetch::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .collect::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .to_vrf();
    device
        .main
        .begin(out_dm.view())
        .fetch::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
        .vector_widen_concat::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn round_c0_accum<
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    acc_dm: &C0KeptDm<Intermediate, Hidden, Rows, Chips, C0, f32>,
) -> C0KeptDm<Intermediate, Hidden, Rows, Chips, C0> {
    type Cr<I, H, R, const C0: usize> = Symbol<C0Rows<I, H, R, C0>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;
    device
        .main
        .begin(acc_dm.view())
        .fetch::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .collect::<
            m![{ Cr<Intermediate, Hidden, Rows, C0> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn read_active_expert<LocalExperts: AxisName, Chips: M>(
    device: &mut Device,
    active_experts: &HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
    idx: usize,
) -> usize {
    let mut e_hbm = HbmTensor::<i32, Chips, m![1]>::new();
    active_experts
        .view()
        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), 1 # 2]>(idx)
        .to_hbm_view(&mut device.tdma, e_hbm.view_mut());
    e_hbm.view().to_spm(&mut device.tdma) as usize
}

fn load_expert_weights_vrf<LocalExperts: AxisName, Rows: AxisName, Hidden: AxisName, Chips: M>(
    device: &mut Device,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> BatchWeightVrf<Rows, Hidden, Chips> {
    // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in HBM and DM.
    let wt_pair: DmTensor<f32, Chips, BatchCluster<Rows>, BatchSlice<Rows, Hidden>, m![Lane]> = unsafe {
        row_weights
            .view()
            .reshape::<Chips, m![LocalExperts, Rows, Lane]>()
            .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), Rows, Lane]>(expert)
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Inverse of the contiguous pair reshape above; lane 0 holds each row's weight.
    let wt_dm: BatchWeightDm<Rows, Hidden, Chips> = unsafe { wt_pair.reshape() };
    device
        .sub
        .begin(wt_dm.view())
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

fn scale_to_accum_dm<LocalExperts: AxisName, Rows: AxisName, Hidden: AxisName, Chips: M>(
    device: &mut Device,
    expert_out: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
) -> BatchDm<f32, Rows, Hidden, Chips> {
    let out_dm: BatchDm<bf16, Rows, Hidden, Chips> = expert_out.to_dm(&mut device.tdma);
    let wt_vrf =
        load_expert_weights_vrf::<LocalExperts, Rows, Hidden, Chips>(device, row_weights, expert);
    device
        .main
        .begin(out_dm.view())
        .fetch::<m![Hidden % ({ Bw<Rows, Hidden> }) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % ({ Bw<Rows, Hidden> }) / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
        .vector_widen_concat::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn fma_accum_dm<LocalExperts: AxisName, Rows: AxisName, Hidden: AxisName, Chips: M>(
    device: &mut Device,
    expert_out: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    expert: usize,
    prev_dm: &BatchDm<f32, Rows, Hidden, Chips>,
) -> BatchDm<f32, Rows, Hidden, Chips> {
    let out_dm: BatchDm<bf16, Rows, Hidden, Chips> = expert_out.to_dm(&mut device.tdma);
    let wt_vrf =
        load_expert_weights_vrf::<LocalExperts, Rows, Hidden, Chips>(device, row_weights, expert);
    let chunks = BatchWidth::<Rows, Hidden>::SIZE / BatchVrfChunk::<Rows, Hidden>::SIZE;
    let mut next: DmTensor<
        f32,
        Chips,
        BatchCluster<Rows>,
        BatchSlice<Rows, Hidden>,
        m![
            Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> }),
            Hidden % ({ Bvc<Rows, Hidden> })
        ],
    > = DmTensor::new();
    for c in 0..chunks {
        let prev_tile = prev_dm
            .view()
            .tile::<m![Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> })], 1, m![
                Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> }) = 1
                    # (Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> })),
                Hidden % ({ Bvc<Rows, Hidden> })
            ]>(c);
        let prev_vrf: VrfTensor<
            f32,
            Chips,
            BatchCluster<Rows>,
            BatchSlice<Rows, Hidden>,
            m![Hidden % ({ Bvc<Rows, Hidden> })],
        > = device
            .sub
            .begin(prev_tile)
            .fetch::<m![Hidden % ({ Bvc<Rows, Hidden> }) / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % ({ Bvc<Rows, Hidden> }) / 8], m![Hidden % 8]>()
            .to_vrf();
        let out_tile = out_dm
            .view()
            .tile::<m![Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> })], 1, m![
                Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> }) = 1
                    # (Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> })),
                Hidden % ({ Bvc<Rows, Hidden> })
            ]>(c);
        device
            .main
            .begin(out_tile)
            .fetch::<m![Hidden % ({ Bvc<Rows, Hidden> }) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Bvc<Rows, Hidden> }) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % ({ Bvc<Rows, Hidden> }) / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
            .vector_widen_concat::<m![Hidden % ({ Bvc<Rows, Hidden> }) / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                next.view_mut()
                    .tile::<m![Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> })], 1, m![
                        Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> }) = 1
                            #{!} (Hidden % ({ Bw<Rows, Hidden> }) / ({ Bvc<Rows, Hidden> })),
                        Hidden % ({ Bvc<Rows, Hidden> })
                    ]>(c),
            );
    }
    // SAFETY: chunked width axes flatten back to `Hidden % Bw`.
    unsafe { next.reshape() }
}

fn round_accum_dm_to_bf16<Rows: AxisName, Hidden: AxisName, Chips: M>(
    device: &mut Device,
    acc_dm: &BatchDm<f32, Rows, Hidden, Chips>,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
    let rounded: BatchDm<bf16, Rows, Hidden, Chips> = device
        .main
        .begin(acc_dm.view())
        .fetch::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    rounded.to_hbm(&mut device.tdma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::linear::fp8::TensorScaled;
    use crate::ops::linear::grouped_moe::{GroupedMoe, MoeGroupMap, context, exchange_transfer};
    use crate::ops::routing::{
        GroupScoreRouter, RouteDispatch, TableRouter, UNIT_SCALE, compact_routes,
        route_group_score, route_table,
    };
    use crate::tensor::form::BlockScaled;
    use crate::tensor::form::fp8::{self, Scales as Fp8Scales};
    use crate::tensor::form::nvfp4::{Late, Scales as Nvfp4Scales, W4A16};
    use crate::tensor::parallel::{Chip, Shard};
    use furiosa_opt_core::{Context, Method, Quant, Transfer, fits_sram, is_legal_convert};

    axes![
        TestRows = 16,
        TestHidden = 512,
        TestInter = 512,
        TestExperts = 32,
        TestGroups = 4,
        TestTopGroups = 2,
        TestTopK = 2,
        TestLocal = 4,
        TestVocab = 64
    ];

    type Fp8BlockProj<I, O, C> = BlockScaled<I, O, f8e4m3, f32, Fp8Scales<I, O>, fp8::Block, C>;
    type Fp8BlockExpert<C> = ExpertProj<
        Fp8BlockProj<TestHidden, TestInter, C>,
        Fp8BlockProj<TestHidden, TestInter, C>,
        Fp8BlockProj<TestInter, TestHidden, C>,
        TestHidden,
        TestInter,
        C,
    >;
    type Fp8TensorExpert<C> = ExpertProj<
        TensorScaled<TestHidden, TestInter, bf16, C>,
        TensorScaled<TestHidden, TestInter, bf16, C>,
        TensorScaled<TestInter, TestHidden, bf16, C>,
        TestHidden,
        TestInter,
        C,
    >;
    type Nvfp4Expert = ExpertProj<
        BlockScaled<
            TestHidden,
            TestInter,
            f4e2m1,
            f8e4m3,
            Nvfp4Scales<TestHidden, TestInter>,
            Late<W4A16>,
        >,
        BlockScaled<
            TestHidden,
            TestInter,
            f4e2m1,
            f8e4m3,
            Nvfp4Scales<TestHidden, TestInter>,
            Late<W4A16>,
        >,
        BlockScaled<
            TestInter,
            TestHidden,
            f4e2m1,
            f8e4m3,
            Nvfp4Scales<TestInter, TestHidden>,
            Late<W4A16>,
        >,
        TestHidden,
        TestInter,
        Chip,
    >;

    type ScoreRouter<C> =
        GroupScoreRouter<TestExperts, TestGroups, TestTopGroups, TestTopK, true, UNIT_SCALE, C>;
    type HashRouter<C> = TableRouter<TestTopK, TestVocab, UNIT_SCALE, C>;
    type ScoreMoe<W, C> = GroupedMoe<
        4,
        2,
        ScoreRouter<C>,
        GroupedSwiGlu<W, TestHidden, TestInter, 4, TestTopK, C>,
        (),
    >;
    type TableMoe<W, C> = GroupedMoe<
        4,
        2,
        HashRouter<C>,
        GroupedSwiGlu<W, TestHidden, TestInter, 4, TestTopK, C>,
        (),
    >;

    type ScoreInput<C> = (
        HbmTensor<bf16, C, m![TestRows, TestHidden]>,
        HbmTensor<bf16, C, m![TestRows, TestExperts]>,
        Value<C>,
    );
    type TableInput<C> = (
        HbmTensor<bf16, C, m![TestRows, TestHidden]>,
        HbmTensor<i32, C, m![TestRows]>,
        Value<C>,
    );
    type OutputRows<C> = HbmTensor<bf16, C, m![TestRows, TestHidden]>;

    type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
    type MainNvfp4 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Nvfp4 }>;

    /// Real NPU `GroupScoreRouter`, `TableRouter`, `RouteDispatch`, and quantized `GroupedSwiGlu`
    /// (`fp8::Block`, `fp8::TensorScaled`, `nvfp4::Late`) compose inside `GroupedMoe` over
    /// `MoeGroupMap` and `Method` across single- and multi-chip placements.
    #[test]
    fn real_npu_moe_leaves_compose_over_core() {
        type Tp4 = m![{ Symbol<Shard<4>> }];
        type Map1 = MoeGroupMap<TestRows, TestHidden, Chip>;
        type Map4 = MoeGroupMap<TestRows, TestHidden, Tp4>;

        assert!(fits_sram::<bf16, Map1>());
        assert!(fits_sram::<bf16, Map4>());
        assert!(is_legal_convert::<Map1, Map1>(exchange_transfer(1)));
        assert!(is_legal_convert::<Map1, Map4>(exchange_transfer(4)));
        assert!(!is_legal_convert::<Map1, Map4>(Transfer::Tdma));
        assert_eq!(context(), Context::Main);

        let _eval_fp8_score: fn(
            &mut Device,
            ScoreInput<Tp4>,
            &ScoreMoe<Fp8BlockExpert<Tp4>, Tp4>,
        ) -> OutputRows<Tp4> = |device, x, moe| moe.forward(device, MainFp8::default(), &mut (), x);

        let _eval_fp8_table: fn(
            &mut Device,
            TableInput<Chip>,
            &TableMoe<Fp8TensorExpert<Chip>, Chip>,
        ) -> OutputRows<Chip> =
            |device, x, moe| moe.forward(device, MainFp8::default(), &mut (), x);

        let _eval_nvfp4_score: fn(
            &mut Device,
            ScoreInput<Chip>,
            &ScoreMoe<Nvfp4Expert, Chip>,
        ) -> OutputRows<Chip> =
            |device, x, moe| moe.forward(device, MainNvfp4::default(), &mut (), x);

        let _eval_compacted: fn(
            &mut Device,
            &RouteDispatch<TestLocal, Chip>,
            &GroupedSwiGlu<Fp8BlockExpert<Chip>, TestHidden, TestInter, 4, TestTopK, Chip>,
            &HbmTensor<bf16, Chip, m![TestRows, TestHidden]>,
            &Routes<TestRows, TestTopK, Chip>,
            &Value<Chip>,
        ) -> OutputRows<Chip> = |device, dispatch, experts, acts, routes, count| {
            let compacted = Module::forward(
                dispatch,
                &mut *device,
                Method::<{ Context::Sub }>,
                &mut (),
                (routes, count),
            );
            Module::forward(
                experts,
                device,
                MainFp8::default(),
                &mut (),
                (acts, &compacted, count),
            )
        };
    }

    /// Reference parity across group-score routing, table routing, and compacted expert combine.
    #[test]
    fn reference_routing_and_compacted_combine_parity() {
        let rows = 10usize;
        let experts = 16usize;
        let groups = 2usize;
        let top_groups = 1usize;
        let top_k = 2usize;

        let mut all_ids = Vec::with_capacity(rows * top_k);
        let mut all_wts = Vec::with_capacity(rows * top_k);
        let bias = vec![0.0; experts];
        for r in 0..rows {
            let mut logits = vec![-2.0_f32; experts];
            let winner_group = r % groups;
            let base = winner_group * (experts / groups);
            logits[base] = 2.0;
            logits[base + 1] = 1.5;
            let (ids, wts) =
                route_group_score(&logits, &bias, groups, top_groups, top_k, true, 1.0);
            all_ids.extend_from_slice(&ids);
            all_wts.extend_from_slice(&wts);
        }

        // Compare direct weighted sum vs compacted scatter-accumulate over local shard 0..8.
        let plan = compact_routes(&all_ids, &all_wts, rows, top_k, 0, 8);
        let expert_val = |e: usize, row: usize| -> f32 { (e + 1) as f32 * (row + 1) as f32 };
        let mut direct = vec![0.0_f32; rows];
        for r in 0..rows {
            for k in 0..top_k {
                let e = all_ids[r * top_k + k];
                if (0..8).contains(&e) {
                    direct[r] += all_wts[r * top_k + k] * expert_val(e as usize, r);
                }
            }
        }
        let mut compacted = vec![0.0_f32; rows];
        for e in 0..8 {
            let start = plan.offsets[e];
            let end = start + plan.counts[e];
            for slot in start..end {
                let r = plan.gather_indices[slot];
                compacted[r] += plan.combine_weights[slot] * expert_val(e, r);
            }
        }
        for r in 0..rows {
            assert!((direct[r] - compacted[r]).abs() < 1e-5, "row {r} mismatch");
        }

        // Table routing parity on a deterministic token table.
        let table = vec![0, 3, 1, 2, 4, 5];
        let tokens = vec![0, 2, 1];
        let (t_ids, t_wts) = route_table(&tokens, &table, 2, None, 8, 1.0);
        assert_eq!(t_ids, vec![0, 3, 4, 5, 1, 2]);
        assert!(t_wts.iter().all(|&w| (w - 1.0).abs() < 1e-6));
    }
}
