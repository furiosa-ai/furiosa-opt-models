//! FP8 block-scaled and per-channel quantization via `Transfer<Scaled<...>, Direct|Switch>`.

use furiosa_opt_std::prelude::*;

use super::Transfer;
use super::route::{AlignSlice, SwitchOf, route};
use crate::Module;
use crate::ops::describe::SwitchSpec;
use crate::ops::method::{Direct, Main, Sub, Switch};
use crate::ops::pointwise::cast::Finite;
use crate::specialize::{SLICES, VRF};
use crate::tensor::form::fp8::{GROUP, Group};
use crate::tensor::map::{AxisFactor, ConstMapping};
use crate::tensor::mapping::Packet;
use crate::tensor::scaled::{Fp8Block, Fp8Channel, ScaleFormat, Scaled};

/// Reciprocal of E4M3 max finite value, matching reference quantizer rounding.
const RECIPROCAL: f32 = 1.0 / <f8e4m3 as Finite>::LARGEST;

/// Scale floor preventing division by zero on all-zero quantization groups.
const FLOOR: f32 = 1e-10 * RECIPROCAL;

/// Bitmask clearing the IEEE-754 FP32 sign bit.
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

/// VRF register cache reserve per TU pass.
const VRF_CACHE_RESERVE: usize = 1024;

/// Quantized code layout (`[Rows, K]` or lane-outer `[Rows % 8, Rows / S, K]`).
pub trait QuantCodes: ConstMapping + 'static {
    type Rows: ConstMapping + 'static;
    type Lane: ConstMapping + 'static;
    type Outer: ConstMapping + 'static;
    type K: AxisFactor + 'static;
    const LANE_OUTER: bool;
}

impl<R: ConstMapping + 'static, K: AxisFactor + 'static> QuantCodes for Pair<R, K> {
    type Rows = R;
    type Lane = Broadcast<1>;
    type Outer = R;
    type K = K;
    const LANE_OUTER: bool = false;
}

impl<R: ConstMapping + 'static, S: Count + 'static, K: AxisFactor + 'static> QuantCodes
    for Pair<Modulo<R, Broadcast<8>>, Pair<Stride<R, S>, K>>
{
    type Rows = Pair<Stride<R, S>, Modulo<R, Broadcast<8>>>;
    type Lane = Modulo<R, Broadcast<8>>;
    type Outer = Stride<R, S>;
    type K = K;
    const LANE_OUTER: bool = true;
}

type ScaledDm<X, C, S, Codes, Scales, F> =
    Scaled<DmTensor<f8e4m3, X, C, S, Codes>, DmTensor<f32, X, C, S, Scales>, F>;
type GroupedElem<C> = m![
    { <C as QuantCodes>::Rows },
    { <C as QuantCodes>::K } / 128,
    Group
];
type GroupedView<'a, X, C, S, Codes> = DmTensorView<'a, bf16, X, C, S, GroupedElem<Codes>>;
type SwitchedDm<X, C, S, E> =
    DmTensor<bf16, X, C, S, m![{ <E as QuantCodes>::Rows }, { <E as QuantCodes>::K }]>;

impl<
    X: M,
    C: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    CodesE: QuantCodes,
    ScaleE: M,
    F: ScaleFormat,
> SwitchOf<&DmTensor<bf16, X, C, SrcS, SrcE>>
    for Transfer<
        Scaled<DmTensor<f8e4m3, X, C, DstS, CodesE>, DmTensor<f32, X, C, DstS, ScaleE>, F>,
        Switch<Main>,
    >
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, m![{ CodesE::Rows }, { CodesE::K }], Symbol<Packet<bf16>>>()
            .into()
    }
}

/// Direct slice-local FP8 block-scaled (`GROUP = 128`) quantization on `Main`.
impl<Chips, Cluster, Slice, SrcElem, CodesElem, ScaleOuter, ScaleInner>
    Module<&DmTensor<bf16, Chips, Cluster, Slice, SrcElem>>
    for Transfer<
        ScaledDm<Chips, Cluster, Slice, CodesElem, Pair<ScaleOuter, ScaleInner>, Fp8Block>,
        Direct<Main>,
    >
where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    CodesElem: QuantCodes,
    ScaleOuter: ConstMapping,
    ScaleInner: ConstMapping,
{
    type Output =
        ScaledDm<Chips, Cluster, Slice, CodesElem, Pair<ScaleOuter, ScaleInner>, Fp8Block>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<bf16, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        check_block::<Cluster, Slice, SrcElem, CodesElem, ScaleOuter, ScaleInner>();
        // SAFETY: `K == KBlocks * 128`, preserving exact physical in-slice element order.
        let grouped = unsafe {
            input
                .view()
                .reshape::<Chips, Cluster, Slice, GroupedElem<CodesElem>>()
        };
        let scales = block_scales::<{ Tu::Main }, Chips, Cluster, Slice, ScaleOuter, ScaleInner, _>(
            &mut device.main,
            grouped.clone(),
        );
        let vrf = Transfer::<
            VrfTensor<f32, Chips, Cluster, Slice, Pair<ScaleOuter, ScaleInner>>,
            Direct<Sub>,
        >::new()
        .forward(device, &scales);
        let mut codes: DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem> = DmTensor::new();
        block_codes(&mut device.main, grouped, &vrf, &mut codes);
        Scaled::new(codes, scales)
    }
}

/// Direct slice-local FP8 block-scaled (`GROUP = 128`) quantization on `Sub`.
impl<Chips, Cluster, Slice, SrcElem, CodesElem, ScaleOuter, ScaleInner>
    Module<&DmTensor<bf16, Chips, Cluster, Slice, SrcElem>>
    for Transfer<
        ScaledDm<Chips, Cluster, Slice, CodesElem, Pair<ScaleOuter, ScaleInner>, Fp8Block>,
        Direct<Sub>,
    >
where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    CodesElem: QuantCodes,
    ScaleOuter: ConstMapping,
    ScaleInner: ConstMapping,
{
    type Output =
        ScaledDm<Chips, Cluster, Slice, CodesElem, Pair<ScaleOuter, ScaleInner>, Fp8Block>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<bf16, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        check_block::<Cluster, Slice, SrcElem, CodesElem, ScaleOuter, ScaleInner>();
        // SAFETY: `K == KBlocks * 128`, preserving exact physical in-slice element order.
        let grouped = unsafe {
            input
                .view()
                .reshape::<Chips, Cluster, Slice, GroupedElem<CodesElem>>()
        };
        let scales = block_scales::<{ Tu::Sub }, Chips, Cluster, Slice, ScaleOuter, ScaleInner, _>(
            &mut device.sub,
            grouped.clone(),
        );
        let vrf = Transfer::<
            VrfTensor<f32, Chips, Cluster, Slice, Pair<ScaleOuter, ScaleInner>>,
            Direct<Sub>,
        >::new()
        .forward(device, &scales);
        let mut codes: DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem> = DmTensor::new();
        block_codes(&mut device.sub, grouped, &vrf, &mut codes);
        Scaled::new(codes, scales)
    }
}

/// Switch-routed FP8 block-scaled quantization deriving `SwitchConfig` from `SrcSlice -> DstSlice`.
impl<Chips, Cluster, SrcSlice, SrcElem, DstSlice, CodesElem, ScaleOuter, ScaleInner>
    Module<&DmTensor<bf16, Chips, Cluster, SrcSlice, SrcElem>>
    for Transfer<
        ScaledDm<Chips, Cluster, DstSlice, CodesElem, Pair<ScaleOuter, ScaleInner>, Fp8Block>,
        Switch<Main>,
    >
where
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    CodesElem: QuantCodes,
    ScaleOuter: ConstMapping,
    ScaleInner: ConstMapping,
{
    type Output =
        ScaledDm<Chips, Cluster, DstSlice, CodesElem, Pair<ScaleOuter, ScaleInner>, Fp8Block>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<bf16, Chips, Cluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        let switched =
            Transfer::<SwitchedDm<Chips, Cluster, DstSlice, CodesElem>, Switch<Main>>::new()
                .forward(device, input);
        Transfer::<Self::Output, Direct<Main>>::new().forward(device, &switched)
    }
}

/// Direct slice-local FP8 per-channel quantization (max magnitude over full `K`) on `Main`.
impl<Chips, Cluster, Slice, SrcElem, CodesElem, ScaleElem>
    Module<&DmTensor<bf16, Chips, Cluster, Slice, SrcElem>>
    for Transfer<ScaledDm<Chips, Cluster, Slice, CodesElem, ScaleElem, Fp8Channel>, Direct<Main>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    CodesElem: QuantCodes,
    ScaleElem: ConstMapping,
{
    type Output = ScaledDm<Chips, Cluster, Slice, CodesElem, ScaleElem, Fp8Channel>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<bf16, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        type R<C> = <C as QuantCodes>::Rows;
        type K<C> = <C as QuantCodes>::K;

        check_channel::<Cluster, Slice, SrcElem, CodesElem, ScaleElem>();
        let raw = channel_scales::<
            { Tu::Main },
            Chips,
            Cluster,
            Slice,
            SrcElem,
            R<CodesElem>,
            K<CodesElem>,
        >(&mut device.main, input.view());
        let vrf =
            Transfer::<VrfTensor<f32, Chips, Cluster, Slice, R<CodesElem>>, Direct<Sub>>::new()
                .forward(device, &raw);
        let mut codes: DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem> = DmTensor::new();
        channel_codes(&mut device.main, input.view(), &vrf, &mut codes);
        // SAFETY: `ScaleElem::MAP == Rows::MAP`, preserving exact physical layout.
        let scales = unsafe { raw.reshape::<Chips, Cluster, Slice, ScaleElem>() };
        Scaled::new(codes, scales)
    }
}

/// Direct slice-local FP8 per-channel quantization (max magnitude over full `K`) on `Sub`.
impl<Chips, Cluster, Slice, SrcElem, CodesElem, ScaleElem>
    Module<&DmTensor<bf16, Chips, Cluster, Slice, SrcElem>>
    for Transfer<ScaledDm<Chips, Cluster, Slice, CodesElem, ScaleElem, Fp8Channel>, Direct<Sub>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    CodesElem: QuantCodes,
    ScaleElem: ConstMapping,
{
    type Output = ScaledDm<Chips, Cluster, Slice, CodesElem, ScaleElem, Fp8Channel>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<bf16, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        type R<C> = <C as QuantCodes>::Rows;
        type K<C> = <C as QuantCodes>::K;

        check_channel::<Cluster, Slice, SrcElem, CodesElem, ScaleElem>();
        let raw = channel_scales::<
            { Tu::Sub },
            Chips,
            Cluster,
            Slice,
            SrcElem,
            R<CodesElem>,
            K<CodesElem>,
        >(&mut device.sub, input.view());
        let vrf =
            Transfer::<VrfTensor<f32, Chips, Cluster, Slice, R<CodesElem>>, Direct<Sub>>::new()
                .forward(device, &raw);
        let mut codes: DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem> = DmTensor::new();
        channel_codes(&mut device.sub, input.view(), &vrf, &mut codes);
        // SAFETY: `ScaleElem::MAP == Rows::MAP`, preserving exact physical layout.
        let scales = unsafe { raw.reshape::<Chips, Cluster, Slice, ScaleElem>() };
        Scaled::new(codes, scales)
    }
}

/// Switch-routed FP8 per-channel quantization deriving `SwitchConfig` from `SrcSlice -> DstSlice`.
impl<Chips, Cluster, SrcSlice, SrcElem, DstSlice, CodesElem, ScaleElem>
    Module<&DmTensor<bf16, Chips, Cluster, SrcSlice, SrcElem>>
    for Transfer<ScaledDm<Chips, Cluster, DstSlice, CodesElem, ScaleElem, Fp8Channel>, Switch<Main>>
where
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    CodesElem: QuantCodes,
    ScaleElem: ConstMapping,
{
    type Output = ScaledDm<Chips, Cluster, DstSlice, CodesElem, ScaleElem, Fp8Channel>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<bf16, Chips, Cluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        let switched =
            Transfer::<SwitchedDm<Chips, Cluster, DstSlice, CodesElem>, Switch<Main>>::new()
                .forward(device, input);
        Transfer::<Self::Output, Direct<Main>>::new().forward(device, &switched)
    }
}

fn check_common<
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    Rows: ConstMapping,
    K: ConstMapping,
    const K_ALIGN: usize,
>() {
    const {
        assert!(
            Rows::SIZE >= 8 && Rows::SIZE.is_multiple_of(8),
            "Quantization rows must be a positive multiple of 8"
        );
        assert!(
            K::SIZE >= K_ALIGN && K::SIZE.is_multiple_of(K_ALIGN),
            "Quantization K must be aligned to format group"
        );
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= SLICES,
            "Quantization cluster/slice exceeds hardware bounds"
        );
        assert!(
            SrcElem::MAP.eq(<m![{ Rows }, { K }]>::MAP),
            "Quantization input must match [Rows, K]"
        );
    }
}

fn check_block<
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    CodesElem: QuantCodes,
    ScaleOuter: ConstMapping,
    ScaleInner: ConstMapping,
>() {
    type R<C> = <C as QuantCodes>::Rows;
    type K<C> = <C as QuantCodes>::K;

    check_common::<Cluster, Slice, SrcElem, R<CodesElem>, K<CodesElem>, GROUP>();
    const {
        assert!(
            (K::<CodesElem>::SIZE / GROUP) * R::<CodesElem>::SIZE * 4 <= VRF - VRF_CACHE_RESERVE,
            "Fp8Block scales exceed VRF capacity minus 1 KiB cache reserve"
        );
        let block_outer = Pair::<ScaleOuter, ScaleInner>::MAP
            .eq(<m![{ K<CodesElem> } / 128, { R<CodesElem> }]>::MAP);
        let row_outer = Pair::<ScaleOuter, ScaleInner>::MAP
            .eq(<m![{ R<CodesElem> }, { K<CodesElem> } / 128]>::MAP)
            && (K::<CodesElem>::SIZE / GROUP).is_multiple_of(2);
        assert!(
            block_outer || row_outer,
            "Fp8Block ScaleElem must be [K / 128, Rows] or [Rows, K / 128] with even K / 128"
        );
    }
}

fn check_channel<
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    CodesElem: QuantCodes,
    ScaleElem: ConstMapping,
>() {
    type R<C> = <C as QuantCodes>::Rows;
    type K<C> = <C as QuantCodes>::K;

    check_common::<Cluster, Slice, SrcElem, R<CodesElem>, K<CodesElem>, 16>();
    const {
        assert!(
            R::<CodesElem>::SIZE * 4 <= VRF - VRF_CACHE_RESERVE,
            "Fp8Channel scales exceed VRF capacity minus 1 KiB cache reserve"
        );
        assert!(
            ScaleElem::MAP.eq(R::<CodesElem>::MAP),
            "Fp8Channel ScaleElem must match Rows"
        );
    }
}

fn block_scales<const T: Tu, Chips, Cluster, Slice, Outer, Inner, SrcElem>(
    tu: &mut TuContext<T>,
    grouped: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
) -> DmTensor<f32, Chips, Cluster, Slice, Pair<Outer, Inner>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    Outer: M,
    Inner: M,
    SrcElem: M,
{
    tu.begin(grouped)
        .fetch::<m![{ Outer }, { Inner }, Group / 16], m![Group % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, { Inner }, Group / 8], m![Group % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Outer }, { Inner }, Group / 4], m![Group % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<Group, m![{ Outer }, { Inner }], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .transpose::<m![{ Outer }, { Inner } / 2], m![{ Inner } % 2 # 8]>()
        .commit_trim::<m![{ Inner } % 2]>()
        .commit()
}

fn block_codes<const T: Tu, Chips, Cluster, Slice, CodesElem, VrfElem>(
    tu: &mut TuContext<T>,
    grouped: GroupedView<'_, Chips, Cluster, Slice, CodesElem>,
    vrf: &VrfTensor<f32, Chips, Cluster, Slice, VrfElem>,
    codes: &mut DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem>,
) where
    Chips: M,
    Cluster: M,
    Slice: M,
    CodesElem: QuantCodes,
    VrfElem: M,
{
    type R<C> = <C as QuantCodes>::Rows;
    type Blocks<C> = m![{ <C as QuantCodes>::K } / 128];
    type LaneGrouped<C> =
        m![{ <C as QuantCodes>::Lane }, { <C as QuantCodes>::Outer }, { Blocks<C> }, Group];

    if const { !CodesElem::LANE_OUTER } {
        // SAFETY: contiguous `K == KBlocks * 128` local regrouping.
        let dst = unsafe {
            codes
                .view_mut()
                .reshape::<Chips, Cluster, Slice, GroupedElem<CodesElem>>()
        };
        scale_cast::<
            T,
            Chips,
            Cluster,
            Slice,
            _,
            m![{ R<CodesElem> }, { Blocks<CodesElem> }],
            m![Group],
            _,
            _,
        >(tu, grouped, vrf, dst);
    } else {
        // SAFETY: lane-outer `[Rows % 8, Rows / 8, K]` local regrouping for zero-LoadSfr StoTrf.
        let dst = unsafe {
            codes
                .view_mut()
                .reshape::<Chips, Cluster, Slice, LaneGrouped<CodesElem>>()
        };
        scale_cast::<
            T,
            Chips,
            Cluster,
            Slice,
            _,
            m![{ <CodesElem as QuantCodes>::Lane }, { <CodesElem as QuantCodes>::Outer }, { Blocks<CodesElem> }],
            m![Group],
            _,
            _,
        >(tu, grouped, vrf, dst);
    }
}

fn channel_scales<const T: Tu, Chips, Cluster, Slice, SrcElem, Rows, K>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
) -> DmTensor<f32, Chips, Cluster, Slice, Rows>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    Rows: M,
    K: AxisFactor,
{
    tu.begin(input)
        .fetch::<m![{ Rows }, { K } / 16], m![{ K } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Rows }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Rows }, { K } / 4], m![{ K } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Rows, m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .transpose::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
        .commit_trim::<m![{ Rows } % 2]>()
        .commit()
}

fn channel_codes<const T: Tu, Chips, Cluster, Slice, SrcElem, CodesElem, VrfElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
    vrf: &VrfTensor<f32, Chips, Cluster, Slice, VrfElem>,
    codes: &mut DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem>,
) where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    CodesElem: QuantCodes,
    VrfElem: M,
{
    type R<C> = <C as QuantCodes>::Rows;
    type K<C> = <C as QuantCodes>::K;

    if const { !CodesElem::LANE_OUTER } {
        scale_cast::<T, Chips, Cluster, Slice, SrcElem, R<CodesElem>, K<CodesElem>, _, _>(
            tu,
            input,
            vrf,
            codes.view_mut(),
        );
    } else {
        scale_cast::<
            T,
            Chips,
            Cluster,
            Slice,
            SrcElem,
            m![{ <CodesElem as QuantCodes>::Lane }, {
                <CodesElem as QuantCodes>::Outer
            }],
            K<CodesElem>,
            _,
            _,
        >(tu, input, vrf, codes.view_mut());
    }
}

fn scale_cast<const T: Tu, Chips, Cluster, Slice, SrcElem, Outer, Inner, VrfElem, DstElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
    vrf: &VrfTensor<f32, Chips, Cluster, Slice, VrfElem>,
    dst: DmTensorViewMut<'_, f8e4m3, Chips, Cluster, Slice, DstElem>,
) where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    Outer: M,
    Inner: M,
    VrfElem: M,
    DstElem: M,
{
    tu.begin(input)
        .fetch::<m![{ Outer }, { Inner } / 16], m![{ Inner } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, { Inner } / 4], m![{ Inner } % 4]>()
        .vector_fp_div(vrf)
        .vector_widen_concat::<m![{ Outer }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
        .commit_trim::<m![{ Inner } % 8]>()
        .commit_view(dst);
}
