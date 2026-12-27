//! FP8 block-scaled and per-channel quantization via `Contramap<Scaled<...>, Direct|Switch>`.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::method::{SLICES, VRF};
use crate::tensor::map::{AxisFactor, ConstMapping};
use crate::tensor::quant::fp8::{GROUP, Group};
use crate::tensor::quant::scaled::{Fp8Block, Fp8Channel, Scaled};

use pass::{block_codes, block_scales, channel_codes, channel_scales};

mod pass;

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

type ScaledDm<X, C, S, Codes, Scales, F> =
    Scaled<DmTensor<f8e4m3, X, C, S, Codes>, DmTensor<f32, X, C, S, Scales>, F>;

type GroupedElem<C> = m![
    { <C as QuantCodes>::Rows },
    { <C as QuantCodes>::K } / 128,
    Group
];

/// Direct slice-local FP8 block-scaled (`GROUP = 128`) quantization on `Main`.
impl<Chips, Cluster, Slice, SrcElem, CodesElem, ScaleOuter, ScaleInner>
    Module<&DmTensor<bf16, Chips, Cluster, Slice, SrcElem>>
    for Contramap<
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
        let vrf = Contramap::<
            VrfTensor<f32, Chips, Cluster, Slice, Pair<ScaleOuter, ScaleInner>>,
            Direct<Sub>,
        >::new()
        .forward(device, &scales);
        let mut codes: DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem> = DmTensor::new();
        block_codes(&mut device.main, grouped, &vrf, &mut codes);
        Scaled::new(codes, scales)
    }
}

/// Direct slice-local FP8 per-channel quantization (max magnitude over full `K`) on `Main`.
impl<Chips, Cluster, Slice, SrcElem, CodesElem, ScaleElem>
    Module<&DmTensor<bf16, Chips, Cluster, Slice, SrcElem>>
    for Contramap<ScaledDm<Chips, Cluster, Slice, CodesElem, ScaleElem, Fp8Channel>, Direct<Main>>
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
            Contramap::<VrfTensor<f32, Chips, Cluster, Slice, R<CodesElem>>, Direct<Sub>>::new()
                .forward(device, &raw);
        let mut codes: DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem> = DmTensor::new();
        channel_codes(&mut device.main, input.view(), &vrf, &mut codes);
        // SAFETY: `ScaleElem::MAP == Rows::MAP`, preserving exact physical layout.
        let scales = unsafe { raw.reshape::<Chips, Cluster, Slice, ScaleElem>() };
        Scaled::new(codes, scales)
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
