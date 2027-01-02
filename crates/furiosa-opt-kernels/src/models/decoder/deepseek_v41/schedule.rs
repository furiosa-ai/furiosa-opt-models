//! DeepSeek-V4.1's schedule: zero-HBM-roundtrip streaming MXFP4 (1x32) and MXFP8 (32x32)
//! contractions with 1+n+1 double-buffered expert prefetch, fused in-DM clamped SwiGLU, and
//! shared-input QKV / block-diagonal output projections.

use core::marker::PhantomData;

use super::{
    GroupInput, Head, Hidden, Intermediate, LayerAttn, Mxfp4Weight, Mxfp8Weight, OutputRank,
    OutputWidth, QueryRank, QueryWidth, RoutedExpert, SWIGLU_LOWER, SWIGLU_UPPER, SharedExpert,
};
use crate::Module;
use crate::Scheduled;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::order::{Lanes as _, Looked, Own, Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::stage::Stash;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::layout::{AxisFactor, Cells, Eight, Flat};
use crate::tensor::memory::Dram;
use crate::tensor::{dm, hbm, prelude::*, view};

axes![
    Groups8 = 8,
    Pair2 = 2,
    Local2 = 2,
    Half2 = 2,
    GateUp = 2,
    Three = 3,
    Four4 = 4,
    Six6 = 6,
    Codes46080 = 46_080,
    Scales1440 = 1440,
    Slices256 = 256
];

type EightRows = Symbol<Eight>;

#[derive(Clone, Debug)]
pub struct ScaleRows<Out, In>(PhantomData<fn() -> (Out, In)>);

impl<Out: M + 'static, In: M + 'static> AxisName for ScaleRows<Out, In> {
    const NAME: Ident = Ident::new("ScaleRows");
    const SIZE: usize = {
        let rows = Out::SIZE / 32;
        let cols = In::SIZE / 32;
        let group = if cols.is_multiple_of(8) {
            1
        } else if cols.is_multiple_of(4) {
            2
        } else if cols.is_multiple_of(2) {
            4
        } else {
            8
        };
        rows.next_multiple_of(group)
    };
}

struct Staged<D: MaterializableScalar, C: M, Cl: M, S: Cells, Out: Cells, In: Cells, Scales: M> {
    codes: DmTensor<D, C, Cl, S, Pair<Out, In>>,
    scales: DmTensor<bf16, C, Cl, S, Scales>,
}

type RoutedUpCl = m![Intermediate / 36 / 32];
type RoutedUpSl = m![Intermediate / 36 % 32, Hidden / 640];
type RoutedUpOutSl = m![Intermediate / 36 % 32, 1 # 8];

type RoutedDownCl = m![Hidden / 20 / 128];
type RoutedDownSl = m![Hidden / 20 % 128, Intermediate / 1152];
type RoutedDownOutSl = m![Hidden / 20 % 128, 1 # 2];

type PackedUpCl = m![Intermediate / 144 / 8];
type PackedUpSl = m![Intermediate / 144 % 8, Hidden / 160];
type PackedUpOutSl = m![Intermediate / 144 % 8, 1 # 32];

type PackedDownCl = m![Hidden / 80 / 32];
type PackedDownSl = m![Hidden / 80 % 32, Intermediate / 288];
type PackedDownOutSl = m![Hidden / 80 % 32, 1 # 8];

type E2Cl = m![Pair2];
type E2UpSl = m![Intermediate / 288, Hidden / 160];
type E2MidSl = m![Intermediate / 288, 1 # 32];
type E2DownSl = m![Hidden / 160, Intermediate / 288];
type E2DownOutSl = m![Hidden / 160, 1 # 8];

type E4Cl = m![Pair2];
type E4UpSl = m![Local2, Intermediate / 288, Hidden / 320];
type E4MidSl = m![Local2, Intermediate / 288, 1 # 16];
type E4DownSl = m![Local2, Hidden / 320, Intermediate / 288];
type E4DownOutSl = m![Local2, Hidden / 320, 1 # 8];

struct StagedE4Quad<C: M> {
    w13_codes: DmTensor<f4e2m1, C, E4Cl, m![Slices256], m![Four4, Codes46080]>,
    w2_codes: DmTensor<f4e2m1, C, E4Cl, m![Slices256], m![Half2, Codes46080]>,
    scales: DmTensor<f8e5m2, C, E4Cl, m![Slices256], m![Six6, Scales1440]>,
    x_dm: DmTensor<bf16, C, E4Cl, E4UpSl, m![Half2, Eight, Hidden % 160]>,
    weight_dm: DmTensor<bf16, C, E4Cl, E4MidSl, m![Eight, Intermediate % 288]>,
}

struct StagedE2Pair<C: M> {
    w13_codes: DmTensor<f4e2m1, C, E2Cl, m![Slices256], m![GateUp, Codes46080]>,
    w2_codes: DmTensor<f4e2m1, C, E2Cl, m![Slices256], m![Codes46080]>,
    scales: DmTensor<f8e5m2, C, E2Cl, m![Slices256], m![Three, Scales1440]>,
    x_dm: DmTensor<bf16, C, E2Cl, E2UpSl, m![Eight, Hidden % 160]>,
    weight_dm: DmTensor<bf16, C, E2Cl, E2MidSl, m![Eight, Intermediate % 288]>,
}

type StagedPackedUp<C> = Staged<
    f4e2m1,
    C,
    PackedUpCl,
    PackedUpSl,
    m![Intermediate % 144],
    m![Hidden % 160],
    m![Intermediate % 144, (Hidden % 160) / 32],
>;
type StagedPackedDown<C> = Staged<
    f4e2m1,
    C,
    PackedDownCl,
    PackedDownSl,
    m![Hidden % 80],
    m![Intermediate % 288],
    m![Hidden % 80, (Intermediate % 288) / 32],
>;

type PackedQaCl = m![QueryRank / 160 / 4];
type PackedQaHbmSl = m![QueryRank / 160 % 4, Hidden / 160];
type PackedQaSl = m![QueryRank / 160 % 4, 1 # 2, Hidden / 160];
type PackedQaOutSl = m![QueryRank / 160 % 4, 1 # 2, 1 # 32];

type PackedQbCl = m![QueryWidth / 512 / 32];
type PackedQbSl = m![QueryWidth / 512 % 32, QueryRank / 160];
type PackedQbOutSl = m![QueryWidth / 512 % 32, 1 # 8];

type PackedKvCl = m![Head / 64 / 4];
type PackedKvHbmSl = m![Head / 64 % 4, Hidden / 160];
type PackedKvSl = m![Head / 64 % 4, 1 # 2, Hidden / 160];
type PackedKvOutSl = m![Head / 64 % 4, 1 # 2, 1 # 32];

type OptSharedUpCl = m![Pair2];
type OptSharedUpSl = m![Intermediate / 288, Hidden / 160];
type OptSharedUpOutSl = m![Intermediate / 288, 1 # 32];
type OptSharedDownCl = m![Hidden / 160 / 16];
type OptSharedDownHbmSl = m![Hidden / 160 % 16, Intermediate / 288];
type OptSharedDownSl = m![Hidden / 160 % 16, 1 # 2, Intermediate / 288];
type OptSharedDownOutSl = m![Hidden / 160 % 16, 1 # 2, 1 # 8];

type OptWoACl = m![Groups8 / 4];
type OptWoASl = m![Groups8 % 4, OutputRank / 256, GroupInput / 256];
type OptWoAOutSl = m![Groups8 % 4, OutputRank / 256, 1 # 16];
type OptWoBCl = m![OutputWidth / 4096];
type OptWoBSl = m![Hidden / 1280, OutputWidth % 4096 / 64];
type OptWoBOutSl = m![Hidden / 1280, 1 # 64];

type SharedUpCl = m![Intermediate / 288 / 4];
type SharedUpSl = m![1 # 8, Intermediate / 288 % 4, Hidden / 640];
type SharedUpOutSl = m![1 # 8, Intermediate / 288 % 4, 1 # 8];

type SharedDownCl = m![Hidden / 160 / 16];
type SharedDownSl = m![1 # 8, Hidden / 160 % 16, Intermediate / 1152];
type SharedDownOutSl = m![1 # 8, Hidden / 160 % 16, 1 # 2];

type QaCl = m![QueryRank / 160 / 4];
type QaSl = m![1 # 8, QueryRank / 160 % 4, Hidden / 640];
type QaOutSl = m![1 # 8, QueryRank / 160 % 4, 1 # 8];

type QbCl = m![QueryWidth / 256 / 64];
type QbSl = m![1 # 2, QueryWidth / 256 % 64, QueryRank / 640];
type QbOutSl = m![1 # 2, QueryWidth / 256 % 64, 1 # 2];

type KvCl = m![Head / 64 / 4];
type KvSl = m![1 # 8, Head / 64 % 4, Hidden / 640];
type KvOutSl = m![1 # 8, Head / 64 % 4, 1 # 8];

type WoACl = m![OutputRank / 32 / 16];
type WoASl = m![OutputRank / 32 % 16, GroupInput / 256];
type WoAOutSl = m![OutputRank / 32 % 16, 1 # 16];

type WoBCl = m![Hidden / 160 / 16];
type WoBSl = m![Hidden / 160 % 16, OutputWidth / 512];
type WoBOutSl = m![Hidden / 160 % 16, 1 # 16];

/// Slice-contiguous packed MXFP4 weight in HBM (`[Cluster, Slice, Out_elem, In_elem]`) so each
/// slice loads all codes and scales in two single contiguous bursts with zero strided DMA splits.
#[derive(DeviceSend)]
pub struct PackedMxfp4<C: M, Cl: M, S: Cells, Out: Cells, In: Cells> {
    pub codes: HbmTensor<f4e2m1, C, m![{ Cl }, { S }, { Out }, { In }]>,
    pub scales: HbmTensor<bf16, C, m![{ Cl }, { S }, { Out }, { In } / 32]>,
}

/// Cluster-local quad of four packed routed MXFP4 experts (`2` clusters x `2` local experts of `2`
/// PEs / `128` slices each): halves loop trips (`24 -> 12`) and `mid_k` fan-out (`32 -> 16`),
/// doubling weight bursts (`47.19 MB` `w13` + `23.59 MB` `w2` + `4.42 MB` 1-byte `f8e5m2` scales)
/// while keeping each half-tile within the `7,168 B` per-slice VRF limit (`5,760 B` scales).
#[derive(DeviceSend)]
pub struct PackedE4RoutedQuad<C: M> {
    pub w13_codes: HbmTensor<f4e2m1, C, m![Pair2, Slices256, Four4, Codes46080]>,
    pub w2_codes: HbmTensor<f4e2m1, C, m![Pair2, Slices256, Half2, Codes46080]>,
    pub scales: HbmTensor<f8e5m2, C, m![Pair2, Slices256, Six6, Scales1440]>,
}

/// Cluster-local pair of two packed routed MXFP4 experts (`Cluster 0` = even expert, `Cluster 1` =
/// odd expert): splits `w13` (`23.59 MB` burst behind `cur.w1+w3+SwiGlu`) from `w2` (`11.80 MB`) +
/// 1-byte `f8e5m2` UE8M0 `scales` (`2.21 MB`) + next activations (overlapped behind `cur.w2+add_acc`),
/// saturating TDMA across all 24 pairs with `320 B >= 256 B` final store.
#[derive(DeviceSend)]
pub struct PackedE2RoutedPair<C: M> {
    pub w13_codes: HbmTensor<f4e2m1, C, m![Pair2, Slices256, GateUp, Codes46080]>,
    pub w2_codes: HbmTensor<f4e2m1, C, m![Pair2, Slices256, Codes46080]>,
    pub scales: HbmTensor<f8e5m2, C, m![Pair2, Slices256, Three, Scales1440]>,
}

/// Slice-contiguous packed routed MXFP4 expert in HBM (`256-B+` contiguous bursts per slice,
/// low output-slice fan-out `8` on `w1`/`w3` and `32` on `w2` to minimize activation broadcast).
#[derive(DeviceSend)]
pub struct PackedRoutedExpert<C: M> {
    pub w1: PackedMxfp4<C, PackedUpCl, PackedUpSl, m![Intermediate % 144], m![Hidden % 160]>,
    pub w3: PackedMxfp4<C, PackedUpCl, PackedUpSl, m![Intermediate % 144], m![Hidden % 160]>,
    pub w2: PackedMxfp4<C, PackedDownCl, PackedDownSl, m![Hidden % 80], m![Intermediate % 288]>,
}

/// Slice-contiguous packed MXFP8 (`32x32` UE8M0) weight in HBM with `ScaleRows`-padded per-slice
/// scales (`% 8 == 0` bf16) so every dense projection runs across all `256/256` slices in two
/// contiguous TDMA bursts.
#[derive(DeviceSend)]
pub struct PackedMxfp8<C: M, Cl: M, S: Cells, Out: Cells + 'static, In: Cells + 'static> {
    pub codes: HbmTensor<f8e4m3, C, m![{ Cl }, { S }, { Out }, { In }]>,
    pub scales: HbmTensor<bf16, C, m![{ Cl }, { S }, { Symbol<ScaleRows<Out, In>> }, { In } / 32]>,
}

/// Slice-contiguous packed shared MXFP8 expert (`Cluster 0` = `w1`, `Cluster 1` = `w3` in one
/// `512/512`-slice `23.59 MB` burst across all `8/8` PEs; `w2` spans all `8/8` PEs).
#[derive(DeviceSend)]
pub struct PackedSharedExpert<C: M> {
    pub gate_up:
        PackedMxfp8<C, OptSharedUpCl, OptSharedUpSl, m![Intermediate % 288], m![Hidden % 160]>,
    pub w2: PackedMxfp8<
        C,
        OptSharedDownCl,
        OptSharedDownHbmSl,
        m![Hidden % 160],
        m![Intermediate % 288],
    >,
}

/// Slice-contiguous packed MXFP8 QKV projections (`wq_b`: `512/512` `32x8`; `wq_a`/`wkv`: all `8/8`
/// PEs active via innermost padding, `>= 256 B` contiguous output stores).
#[derive(DeviceSend)]
pub struct PackedQkv<C: M> {
    pub wq_a: PackedMxfp8<C, PackedQaCl, PackedQaHbmSl, m![QueryRank % 160], m![Hidden % 160]>,
    pub wq_b: PackedMxfp8<C, PackedQbCl, PackedQbSl, m![QueryWidth % 512], m![QueryRank % 160]>,
    pub wkv: PackedMxfp8<C, PackedKvCl, PackedKvHbmSl, m![Head % 64], m![Hidden % 160]>,
}

/// Slice-contiguous packed MXFP8 block-diagonal output projections: all `8` `wo_a` groups fused
/// into one `512/512`-slice `33.55 MB` burst (`4` groups per cluster) feeding `wo_b` (`cl = OW/4096`,
/// `4 out x 64 k = 256/256` per cluster, `rep = 4`).
#[derive(DeviceSend)]
pub struct PackedOutput<C: M> {
    pub wo_a: PackedMxfp8<C, OptWoACl, OptWoASl, m![OutputRank % 256], m![GroupInput % 256]>,
    pub wo_b: PackedMxfp8<C, OptWoBCl, OptWoBSl, m![Hidden % 1280], m![OutputWidth % 64]>,
}

/// Fused routed MXFP4 expert for up to eight rows with zero weight HBM round-trips.
impl<C: M + 'static>
    Module<(
        &HbmTensor<bf16, C, m![Eight, Hidden]>,
        &HbmTensor<bf16, C, m![Eight, Intermediate]>,
    )> for Scheduled<RoutedExpert<Dram, C>>
{
    type Output = HbmTensor<bf16, C, m![Eight, Hidden]>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, weight): (
            &HbmTensor<bf16, C, m![Eight, Hidden]>,
            &HbmTensor<bf16, C, m![Eight, Intermediate]>,
        ),
    ) -> Self::Output {
        let expert = &self.0;
        let w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
            device,
            &expert.w1.weight,
        );
        let w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
            device,
            &expert.w3.weight,
        );
        let w2 =
            stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
                device,
                &expert.w2.weight,
            );
        let out = run_staged_routed(device, &w1, &w3, &w2, input, weight);
        store_out::<C, RoutedDownCl, RoutedDownOutSl, Hidden, 20, 128>(device, &out)
    }
}

/// Fused shared MXFP8 expert for up to eight rows with zero weight HBM round-trips.
impl<C: M + 'static> Module<&HbmTensor<bf16, C, m![Eight, Hidden]>>
    for Scheduled<SharedExpert<Dram, C>>
{
    type Output = HbmTensor<bf16, C, m![Eight, Hidden]>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, C, m![Eight, Hidden]>,
    ) -> Self::Output {
        let expert = &self.0;
        let x = load_act::<C, SharedUpCl, SharedUpSl, Hidden, 640>(device, input);
        let w1 = stage_mxfp8::<C, SharedUpCl, SharedUpSl, Intermediate, Hidden, 288, 9, 4, 640, 20>(
            device,
            &expert.w1.weight,
        );
        let w3 = stage_mxfp8::<C, SharedUpCl, SharedUpSl, Intermediate, Hidden, 288, 9, 4, 640, 20>(
            device,
            &expert.w3.weight,
        );
        let gate = stream_mxfp8::<
            C,
            SharedUpCl,
            SharedUpSl,
            SharedUpOutSl,
            m![Intermediate % 288],
            m![Hidden % 640],
        >(device, &x, &w1);
        let up = stream_mxfp8::<
            C,
            SharedUpCl,
            SharedUpSl,
            SharedUpOutSl,
            m![Intermediate % 288],
            m![Hidden % 640],
        >(device, &x, &w3);
        let mid = {
            type HalfElem = Symbol<Flat<m![Eight % 4, Intermediate % 288]>>;
            let lower = const { f32::from_bits(SWIGLU_LOWER as u32) };
            let upper = const { f32::from_bits(SWIGLU_UPPER as u32) };
            let g_halves = view::relabel::<
                DmTensorView<'_, bf16, C, SharedUpCl, SharedUpOutSl, m![Eight / 4, { HalfElem }]>,
                _,
            >(gate.view());
            let u_halves = view::relabel::<
                DmTensorView<'_, bf16, C, SharedUpCl, SharedUpOutSl, m![Eight / 4, { HalfElem }]>,
                _,
            >(up.view());
            let mut out: DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, m![Eight / 4, { HalfElem }]> =
                dm();
            for half in 0..2usize {
                let g_h = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfElem }], _>(
                    g_halves.clone(),
                    half,
                );
                let u_h = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfElem }], _>(
                    u_halves.clone(),
                    half,
                );
                let g_t = contramap::<
                    DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, g_h);
                let u_t = contramap::<
                    DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, u_h);
                let g_clamped: DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem> = map(
                    device,
                    Map::<DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem>, Own<HalfElem>>::on(
                        move |v| v.min(upper),
                    ),
                    g_t.view(),
                );
                let clamped_gate: DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem> = map(
                    device,
                    Map::<DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem>>::on(|v| {
                        v.stash().sigmoid().mul(Stash)
                    }),
                    g_clamped.view(),
                );
                let clamped_up: DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem> = map(
                    device,
                    Map::<DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem>, Own<HalfElem>>::on(
                        move |v| v.max(lower).min(upper),
                    ),
                    u_t.view(),
                );
                let up_vrf = contramap::<
                    VrfTensor<f32, C, SharedUpCl, SharedUpOutSl, HalfElem>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![{ HalfElem } / 8], m![{ HalfElem } % 8]>,
                    _,
                >(device, clamped_up.view());
                let prod: DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem> = zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, HalfElem>>::on(
                        |g, u| g.mul(u),
                    ),
                    (clamped_gate.view(), &up_vrf),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        view::pad::<m![1 # 2, { HalfElem }], _>(view::relabel::<
                            DmTensorView<
                                '_,
                                bf16,
                                C,
                                SharedUpCl,
                                SharedUpOutSl,
                                m![1, { HalfElem }],
                            >,
                            _,
                        >(
                            prod.view()
                        )),
                        view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 #{!} 2, { HalfElem }], _>(
                            out.view_mut(),
                            half,
                        ),
                    ),
                );
            }
            view::relabel::<
                DmTensor<bf16, C, SharedUpCl, SharedUpOutSl, m![Eight, Intermediate % 288]>,
                _,
            >(out)
        };
        let mid_buf = store_out::<C, SharedUpCl, SharedUpOutSl, Intermediate, 288, 4>(device, &mid);
        let w2 = stage_mxfp8::<
            C,
            SharedDownCl,
            SharedDownSl,
            Hidden,
            Intermediate,
            160,
            5,
            16,
            1152,
            36,
        >(device, &expert.w2.weight);
        let mid_act =
            load_act::<C, SharedDownCl, SharedDownSl, Intermediate, 1152>(device, &mid_buf);
        let out = stream_mxfp8::<
            C,
            SharedDownCl,
            SharedDownSl,
            SharedDownOutSl,
            m![Hidden % 160],
            m![Intermediate % 1152],
        >(device, &mid_act, &w2);
        store_out::<C, SharedDownCl, SharedDownOutSl, Hidden, 160, 16>(device, &out)
    }
}

/// Packed `512/512`-slice shared MXFP8 expert (`Cluster 0 = w1`, `Cluster 1 = w3` in one single
/// `23.59 MB` burst, zero `HalfElem` TDMA DM-DM copies, all `8/8` PEs active on `w2`).
#[inline]
pub fn forward_packed_shared<C: M + 'static>(
    device: &mut Device,
    expert: &PackedSharedExpert<C>,
    input: &HbmTensor<bf16, C, m![Eight, Hidden]>,
) -> HbmTensor<bf16, C, m![Eight, Hidden]> {
    let x = load_act::<C, OptSharedUpCl, OptSharedUpSl, Hidden, 160>(device, input);
    let wgu = stage_packed_mxfp8(device, &expert.gate_up);
    let gu = stream_packed_mxfp8::<
        C,
        OptSharedUpCl,
        OptSharedUpSl,
        OptSharedUpOutSl,
        m![Intermediate % 288],
        m![Hidden % 160],
    >(device, &x, &wgu);
    let w2 = stage_packed_mxfp8_mid2::<
        C,
        OptSharedDownCl,
        m![Hidden / 160 % 16],
        m![Intermediate / 288],
        m![Hidden % 160],
        m![Intermediate % 288],
    >(device, &expert.w2);
    let mut gu_hbm: HbmTensor<bf16, C, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]> =
        hbm();
    contramap::<_, { Transport::Tdma }, (), _>(device, (gu.view(), gu_hbm.view_mut()));
    type SwCl = m![Intermediate / 288 / 4];
    type SwSl = m![Intermediate / 288 % 4, 1 # 64];
    type HalfElem = Symbol<Flat<m![Eight % 4, Intermediate % 288]>>;
    let gate_dm = contramap::<
        DmTensor<bf16, C, SwCl, SwSl, m![Eight, Intermediate % 288]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    Pair2 = 1 # 2,
                    Intermediate / 288 / 4,
                    Intermediate / 288 % 4,
                    Eight,
                    Intermediate % 288
                ],
            >,
            _,
        >(view::tile::<
            m![Pair2],
            1,
            m![Pair2 = 1 # 2, Intermediate / 288, Eight, Intermediate % 288],
            _,
        >(gu_hbm.view(), 0)),
    );
    let up_dm = contramap::<
        DmTensor<bf16, C, SwCl, SwSl, m![Eight, Intermediate % 288]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    Pair2 = 1 # 2,
                    Intermediate / 288 / 4,
                    Intermediate / 288 % 4,
                    Eight,
                    Intermediate % 288
                ],
            >,
            _,
        >(view::tile::<
            m![Pair2],
            1,
            m![Pair2 = 1 # 2, Intermediate / 288, Eight, Intermediate % 288],
            _,
        >(gu_hbm.view(), 1)),
    );
    let lower = const { f32::from_bits(SWIGLU_LOWER as u32) };
    let upper = const { f32::from_bits(SWIGLU_UPPER as u32) };
    let g_h = view::relabel::<DmTensorView<'_, bf16, C, SwCl, SwSl, m![Eight / 4, { HalfElem }]>, _>(
        gate_dm.view(),
    );
    let u_h = view::relabel::<DmTensorView<'_, bf16, C, SwCl, SwSl, m![Eight / 4, { HalfElem }]>, _>(
        up_dm.view(),
    );
    let mut mid_h: DmTensor<bf16, C, SwCl, SwSl, m![Eight / 4, { HalfElem }]> = dm();
    for half in 0..2usize {
        let gt = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfElem }], _>(
            g_h.clone(),
            half,
        );
        let ut = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfElem }], _>(
            u_h.clone(),
            half,
        );
        let g_clamped: DmTensor<bf16, C, SwCl, SwSl, HalfElem> = map(
            device,
            Map::<DmTensor<bf16, C, SwCl, SwSl, HalfElem>, Own<HalfElem>>::on(move |v| {
                v.min(upper)
            }),
            gt,
        );
        let clamped_gate: DmTensor<bf16, C, SwCl, SwSl, HalfElem> = map(
            device,
            Map::<DmTensor<bf16, C, SwCl, SwSl, HalfElem>>::on(|v| v.stash().sigmoid().mul(Stash)),
            g_clamped.view(),
        );
        let clamped_up: DmTensor<bf16, C, SwCl, SwSl, HalfElem> = map(
            device,
            Map::<DmTensor<bf16, C, SwCl, SwSl, HalfElem>, Own<HalfElem>>::on(move |v| {
                v.max(lower).min(upper)
            }),
            ut,
        );
        let up_vrf = contramap::<
            VrfTensor<f32, C, SwCl, SwSl, HalfElem>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ HalfElem } / 8], m![{ HalfElem } % 8]>,
            _,
        >(device, clamped_up.view());
        let out_tile = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 #{!} 2, { HalfElem }], _>(
            mid_h.view_mut(),
            half,
        );
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, C, SwCl, SwSl, HalfElem>>::on(|g, u| g.mul(u)),
            (clamped_gate.view(), &up_vrf, out_tile),
        );
    }
    let mut mid_k: HbmTensor<bf16, C, m![Intermediate / 288, Eight, Intermediate % 288]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            view::relabel::<DmTensorView<'_, bf16, C, SwCl, SwSl, m![Eight, Intermediate % 288]>, _>(
                mid_h.view(),
            ),
            view::relabel::<
                HbmTensorViewMut<
                    '_,
                    bf16,
                    C,
                    m![
                        Intermediate / 288 / 4,
                        Intermediate / 288 % 4,
                        Eight,
                        Intermediate % 288
                    ],
                >,
                _,
            >(mid_k.view_mut()),
        ),
    );
    let mid_staged = contramap::<
        DmTensor<bf16, C, OptSharedDownCl, OptSharedDownSl, m![Eight, Intermediate % 288]>,
        { Transport::Tdma },
        (),
        _,
    >(device, mid_k.view());
    let mid_act = contramap::<
        TrfTensor<bf16, C, OptSharedDownCl, OptSharedDownSl, EightRows, m![1, Intermediate % 288]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<
                '_,
                bf16,
                C,
                OptSharedDownCl,
                OptSharedDownSl,
                m![Eight, 1, Intermediate % 288],
            >,
            _,
        >(mid_staged.view()),
    );
    let out = stream_packed_mxfp8::<
        C,
        OptSharedDownCl,
        OptSharedDownSl,
        OptSharedDownOutSl,
        m![Hidden % 160],
        m![Intermediate % 288],
    >(device, &mid_act, &w2);
    store_out::<C, OptSharedDownCl, OptSharedDownOutSl, Hidden, 160, 16>(device, &out)
}

/// Packed QKV projections with all `8/8` PEs active (`wq_a`/`wkv` innermost padding, `wq_b` `32x8`
/// full `512/512`, `>= 256 B` output stores, parallelized `rms_norm`).
#[inline]
pub fn project_qkv_packed<C: M + 'static>(
    device: &mut Device,
    qkv: &PackedQkv<C>,
    q_norm: &HbmTensor<bf16, C, m![QueryRank]>,
    kv_norm: &HbmTensor<bf16, C, m![Head]>,
    input: &HbmTensor<bf16, C, m![Eight, Hidden]>,
) -> (
    HbmTensor<bf16, C, m![Eight, QueryRank]>,
    HbmTensor<bf16, C, m![Eight, QueryWidth]>,
    HbmTensor<bf16, C, m![Eight, Head]>,
) {
    let x_qa = load_act::<C, PackedQaCl, PackedQaSl, Hidden, 160>(device, input);
    let wqa = stage_packed_mxfp8_mid2::<
        C,
        PackedQaCl,
        m![QueryRank / 160 % 4],
        m![Hidden / 160],
        m![QueryRank % 160],
        m![Hidden % 160],
    >(device, &qkv.wq_a);
    let wkv = stage_packed_mxfp8_mid2::<
        C,
        PackedKvCl,
        m![Head / 64 % 4],
        m![Hidden / 160],
        m![Head % 64],
        m![Hidden % 160],
    >(device, &qkv.wkv);
    let qa_out = stream_packed_mxfp8::<
        C,
        PackedQaCl,
        PackedQaSl,
        PackedQaOutSl,
        m![QueryRank % 160],
        m![Hidden % 160],
    >(device, &x_qa, &wqa);
    let qa = store_out::<C, PackedQaCl, PackedQaOutSl, QueryRank, 160, 4>(device, &qa_out);
    let qr = rms_norm_eight(device, &qa, q_norm);

    let x_kv = load_act::<C, PackedKvCl, PackedKvSl, Hidden, 160>(device, input);
    let wqb = stage_packed_mxfp8(device, &qkv.wq_b);
    let kv_out = stream_packed_mxfp8::<
        C,
        PackedKvCl,
        PackedKvSl,
        PackedKvOutSl,
        m![Head % 64],
        m![Hidden % 160],
    >(device, &x_kv, &wkv);
    let kv_pre = store_out::<C, PackedKvCl, PackedKvOutSl, Head, 64, 4>(device, &kv_out);
    let kv = rms_norm_eight(device, &kv_pre, kv_norm);

    let x_qb = load_act::<C, PackedQbCl, PackedQbSl, QueryRank, 160>(device, &qr);
    let qb_out = stream_packed_mxfp8::<
        C,
        PackedQbCl,
        PackedQbSl,
        PackedQbOutSl,
        m![QueryWidth % 512],
        m![QueryRank % 160],
    >(device, &x_qb, &wqb);
    let q = store_out::<C, PackedQbCl, PackedQbOutSl, QueryWidth, 512, 32>(device, &qb_out);
    (qr, q, kv)
}

/// Packed `512/512`-slice fused output projection: loads all `8` `wo_a` groups in one single
/// `33.55 MB` burst (`4` groups/cluster, `>= 512 B` intermediate burst, zero sub-256B write cliff),
/// then runs `wo_b` on `cl = OW/4096`, `4 out x 64 k` (`rep = 4`, `35.3 us` = `94% SOL`).
#[inline]
pub fn project_output_fused_packed<C: M + 'static>(
    device: &mut Device,
    inputs: &HbmTensor<bf16, C, m![Groups8, GroupInput / 256, Eight, GroupInput % 256]>,
    out_w: &PackedOutput<C>,
) -> HbmTensor<bf16, C, m![Eight, Hidden]> {
    let x_a_dm = contramap::<
        DmTensor<bf16, C, OptWoACl, OptWoASl, m![Eight, GroupInput % 256]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    Groups8 / 4,
                    Groups8 % 4,
                    GroupInput / 256,
                    Eight,
                    GroupInput % 256
                ],
            >,
            _,
        >(inputs.view()),
    );
    let x_a = contramap::<
        TrfTensor<bf16, C, OptWoACl, OptWoASl, EightRows, m![1, GroupInput % 256]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<'_, bf16, C, OptWoACl, OptWoASl, m![Eight, 1, GroupInput % 256]>,
            _,
        >(x_a_dm.view()),
    );
    let wa = stage_packed_mxfp8(device, &out_w.wo_a);
    let wb = stage_packed_mxfp8(device, &out_w.wo_b);
    let ya = stream_packed_mxfp8::<
        C,
        OptWoACl,
        OptWoASl,
        OptWoAOutSl,
        m![OutputRank % 256],
        m![GroupInput % 256],
    >(device, &x_a, &wa);
    let mut joined: HbmTensor<
        bf16,
        C,
        m![
            Groups8 / 4,
            Groups8 % 4,
            OutputRank / 256,
            Eight,
            OutputRank % 256
        ],
    > = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(device, (ya.view(), joined.view_mut()));
    let x_b_dm = contramap::<
        DmTensor<bf16, C, OptWoBCl, OptWoBSl, m![Eight, OutputWidth % 64]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    OutputWidth / 4096,
                    OutputWidth % 4096 / 256,
                    Eight,
                    OutputWidth % 256 / 64,
                    OutputWidth % 64
                ],
            >,
            _,
        >(joined.view()),
    );
    let x_b = contramap::<
        TrfTensor<bf16, C, OptWoBCl, OptWoBSl, EightRows, m![1, OutputWidth % 64]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<'_, bf16, C, OptWoBCl, OptWoBSl, m![Eight, 1, OutputWidth % 64]>,
            _,
        >(x_b_dm.view()),
    );
    let yb = stream_packed_mxfp8::<
        C,
        OptWoBCl,
        OptWoBSl,
        OptWoBOutSl,
        m![Hidden % 1280],
        m![OutputWidth % 64],
    >(device, &x_b, &wb);
    let mut halves: HbmTensor<bf16, C, m![OutputWidth / 4096, Eight, Hidden]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            yb.view(),
            view::relabel::<
                HbmTensorViewMut<
                    '_,
                    bf16,
                    C,
                    m![OutputWidth / 4096, Eight, Hidden / 1280, Hidden % 1280],
                >,
                _,
            >(halves.view_mut()),
        ),
    );
    type SumCl = m![Hidden / 160 / 16];
    type SumSl = m![Hidden / 160 % 16, Eight, 1 # 2];
    let h0 =
        contramap::<DmTensor<bf16, C, SumCl, SumSl, m![Hidden % 160]>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<
                HbmTensorView<
                    '_,
                    bf16,
                    C,
                    m![
                        OutputWidth / 4096 = 1 # 2,
                        Eight,
                        Hidden / 160 / 16,
                        Hidden / 160 % 16,
                        Hidden % 160
                    ],
                >,
                _,
            >(view::tile::<
                m![OutputWidth / 4096],
                1,
                m![OutputWidth / 4096 = 1 # 2, Eight, Hidden],
                _,
            >(halves.view(), 0)),
        );
    let h1 =
        contramap::<DmTensor<bf16, C, SumCl, SumSl, m![Hidden % 160]>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<
                HbmTensorView<
                    '_,
                    bf16,
                    C,
                    m![
                        OutputWidth / 4096 = 1 # 2,
                        Eight,
                        Hidden / 160 / 16,
                        Hidden / 160 % 16,
                        Hidden % 160
                    ],
                >,
                _,
            >(view::tile::<
                m![OutputWidth / 4096],
                1,
                m![OutputWidth / 4096 = 1 # 2, Eight, Hidden],
                _,
            >(halves.view(), 1)),
        );
    let h1_vrf = contramap::<
        VrfTensor<f32, C, SumCl, SumSl, m![Hidden % 160]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![(Hidden % 160) / 8], m![Hidden % 8]>,
        _,
    >(device, h1.view());
    let summed: DmTensor<bf16, C, SumCl, SumSl, m![Hidden % 160]> = zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, SumCl, SumSl, m![Hidden % 160]>>::on(|a, b| a.add(b)),
        (h0.view(), &h1_vrf),
    );
    let mut out: HbmTensor<bf16, C, m![Eight, Hidden]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            summed.view(),
            view::relabel::<
                HbmTensorViewMut<
                    '_,
                    bf16,
                    C,
                    m![Eight, Hidden / 160 / 16, Hidden / 160 % 16, Hidden % 160],
                >,
                _,
            >(out.view_mut()),
        ),
    );
    out
}

/// Fused MXFP8 QKV projection (`wq_a -> q_norm -> wq_b`, `wkv -> kv_norm`) with cross-projection
/// weight preload and zero weight HBM round-trips.
#[inline]
pub fn project_qkv<C: M + 'static, Comp, Idx>(
    device: &mut Device,
    attn: &LayerAttn<Comp, Idx, Dram, C>,
    input: &HbmTensor<bf16, C, m![Eight, Hidden]>,
) -> (
    HbmTensor<bf16, C, m![Eight, QueryRank]>,
    HbmTensor<bf16, C, m![Eight, QueryWidth]>,
    HbmTensor<bf16, C, m![Eight, Head]>,
) {
    let x_qa = load_act::<C, QaCl, QaSl, Hidden, 640>(device, input);
    let wqa = stage_mxfp8::<C, QaCl, QaSl, QueryRank, Hidden, 160, 5, 4, 640, 20>(
        device,
        &attn.wq_a.weight,
    );
    let wkv =
        stage_mxfp8::<C, KvCl, KvSl, Head, Hidden, 64, 2, 4, 640, 20>(device, &attn.wkv.weight);
    let qa_out = stream_mxfp8::<C, QaCl, QaSl, QaOutSl, m![QueryRank % 160], m![Hidden % 640]>(
        device, &x_qa, &wqa,
    );
    let qa = store_out::<C, QaCl, QaOutSl, QueryRank, 160, 4>(device, &qa_out);
    let qr = rms_norm_eight(device, &qa, &attn.q_norm.weight.tensor);

    let wqb = stage_mxfp8::<C, QbCl, QbSl, QueryWidth, QueryRank, 256, 8, 64, 640, 20>(
        device,
        &attn.wq_b.weight,
    );
    let x_kv = load_act::<C, KvCl, KvSl, Hidden, 640>(device, input);
    let kv_out = stream_mxfp8::<C, KvCl, KvSl, KvOutSl, m![Head % 64], m![Hidden % 640]>(
        device, &x_kv, &wkv,
    );
    let kv_pre = store_out::<C, KvCl, KvOutSl, Head, 64, 4>(device, &kv_out);
    let kv = rms_norm_eight(device, &kv_pre, &attn.kv_norm.weight.tensor);

    let x_qb = load_act::<C, QbCl, QbSl, QueryRank, 640>(device, &qr);
    let qb_out = stream_mxfp8::<C, QbCl, QbSl, QbOutSl, m![QueryWidth % 256], m![QueryRank % 640]>(
        device, &x_qb, &wqb,
    );
    let q = store_out::<C, QbCl, QbOutSl, QueryWidth, 256, 64>(device, &qb_out);
    (qr, q, kv)
}

/// Fused MXFP8 block-diagonal output projection (`8 x wo_a` + `wo_b`) in one launch with 1+n+1
/// cross-group ping-pong weight preload (`wo_a[g+1]` under `wo_a[g]`, `wo_b` under `wo_a[7]`).
#[inline]
pub fn project_output_fused<C: M + 'static>(
    device: &mut Device,
    inputs: &[HbmTensor<bf16, C, m![Eight, GroupInput]>; 8],
    wo_a_groups: &[Mxfp8Weight<GroupInput, OutputRank, Dram, C>; 8],
    wo_b: &Mxfp8Weight<OutputWidth, Hidden, Dram, C>,
) -> HbmTensor<bf16, C, m![Eight, Hidden]> {
    let mut joined: HbmTensor<bf16, C, m![Eight, Groups8, OutputRank]> = hbm();
    let mut even_w = stage_mxfp8::<C, WoACl, WoASl, OutputRank, GroupInput, 32, 1, 16, 256, 8>(
        device,
        &wo_a_groups[0],
    );
    for pair in 0..3usize {
        let g_even = pair * 2;
        let g_odd = g_even + 1;
        let odd_w = stage_mxfp8::<C, WoACl, WoASl, OutputRank, GroupInput, 32, 1, 16, 256, 8>(
            device,
            &wo_a_groups[g_odd],
        );
        let x_e = load_act::<C, WoACl, WoASl, GroupInput, 256>(device, &inputs[g_even]);
        let y_e =
            stream_mxfp8::<C, WoACl, WoASl, WoAOutSl, m![OutputRank % 32], m![GroupInput % 256]>(
                device, &x_e, &even_w,
            );
        store_group_out(device, &y_e, &mut joined, g_even);
        even_w = stage_mxfp8::<C, WoACl, WoASl, OutputRank, GroupInput, 32, 1, 16, 256, 8>(
            device,
            &wo_a_groups[g_even + 2],
        );
        let x_o = load_act::<C, WoACl, WoASl, GroupInput, 256>(device, &inputs[g_odd]);
        let y_o =
            stream_mxfp8::<C, WoACl, WoASl, WoAOutSl, m![OutputRank % 32], m![GroupInput % 256]>(
                device, &x_o, &odd_w,
            );
        store_group_out(device, &y_o, &mut joined, g_odd);
    }
    let last_odd = stage_mxfp8::<C, WoACl, WoASl, OutputRank, GroupInput, 32, 1, 16, 256, 8>(
        device,
        &wo_a_groups[7],
    );
    let x_6 = load_act::<C, WoACl, WoASl, GroupInput, 256>(device, &inputs[6]);
    let y_6 = stream_mxfp8::<C, WoACl, WoASl, WoAOutSl, m![OutputRank % 32], m![GroupInput % 256]>(
        device, &x_6, &even_w,
    );
    store_group_out(device, &y_6, &mut joined, 6);
    let wb = stage_mxfp8::<C, WoBCl, WoBSl, Hidden, OutputWidth, 160, 5, 16, 512, 16>(device, wo_b);
    let x_7 = load_act::<C, WoACl, WoASl, GroupInput, 256>(device, &inputs[7]);
    let y_7 = stream_mxfp8::<C, WoACl, WoASl, WoAOutSl, m![OutputRank % 32], m![GroupInput % 256]>(
        device, &x_7, &last_odd,
    );
    store_group_out(device, &y_7, &mut joined, 7);
    let flat_joined = view::alias::<m![Eight, OutputWidth], _, _, _>(&joined);
    let x_b = load_act::<C, WoBCl, WoBSl, OutputWidth, 512>(device, &flat_joined);
    let out = stream_mxfp8::<C, WoBCl, WoBSl, WoBOutSl, m![Hidden % 160], m![OutputWidth % 512]>(
        device, &x_b, &wb,
    );
    store_out::<C, WoBCl, WoBOutSl, Hidden, 160, 16>(device, &out)
}

/// Fused MXFP8 attention output group projection (`wo_a`: `4096 -> 1024`) with zero weight HBM
/// round-trips.
#[inline]
pub fn project_output_group<C: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<bf16, C, m![Eight, GroupInput]>,
    weight: &Mxfp8Weight<GroupInput, OutputRank, Dram, C>,
) -> HbmTensor<bf16, C, m![Eight, OutputRank]> {
    let x = load_act::<C, WoACl, WoASl, GroupInput, 256>(device, input);
    let w =
        stage_mxfp8::<C, WoACl, WoASl, OutputRank, GroupInput, 32, 1, 16, 256, 8>(device, weight);
    let out = stream_mxfp8::<C, WoACl, WoASl, WoAOutSl, m![OutputRank % 32], m![GroupInput % 256]>(
        device, &x, &w,
    );
    store_out::<C, WoACl, WoAOutSl, OutputRank, 32, 16>(device, &out)
}

/// Fused MXFP8 attention output merge projection (`wo_b`: `8192 -> 5120`) with zero weight HBM
/// round-trips.
#[inline]
pub fn project_output_merge<C: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<bf16, C, m![Eight, OutputWidth]>,
    weight: &Mxfp8Weight<OutputWidth, Hidden, Dram, C>,
) -> HbmTensor<bf16, C, m![Eight, Hidden]> {
    let x = load_act::<C, WoBCl, WoBSl, OutputWidth, 512>(device, input);
    let w =
        stage_mxfp8::<C, WoBCl, WoBSl, Hidden, OutputWidth, 160, 5, 16, 512, 16>(device, weight);
    let out = stream_mxfp8::<C, WoBCl, WoBSl, WoBOutSl, m![Hidden % 160], m![OutputWidth % 512]>(
        device, &x, &w,
    );
    store_out::<C, WoBCl, WoBOutSl, Hidden, 160, 16>(device, &out)
}

/// Prefill routed MXFP4 expert over 64 rows (`8 x 8`): stages `w1`, `w3`, and `w2` into DM once
/// and reuses them across all 8 groups of 8 rows with zero extra HBM weight reads.
#[inline]
pub fn prefill_routed_64<C: M + 'static>(
    device: &mut Device,
    expert: &RoutedExpert<Dram, C>,
    inputs: &[HbmTensor<bf16, C, m![Eight, Hidden]>; 8],
    weights: &[HbmTensor<bf16, C, m![Eight, Intermediate]>; 8],
) -> HbmTensor<bf16, C, m![Groups8, Eight, Hidden]> {
    let w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &expert.w1.weight,
    );
    let w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &expert.w3.weight,
    );
    let w2 = stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
        device,
        &expert.w2.weight,
    );
    let mut out: HbmTensor<bf16, C, m![Groups8, Eight, Hidden]> = hbm();
    for g in 0..8usize {
        let part = run_staged_routed(device, &w1, &w3, &w2, &inputs[g], &weights[g]);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::pad::<m![1 # Groups8, Eight, Hidden % 20], _>(view::relabel::<
                    DmTensorView<
                        '_,
                        bf16,
                        C,
                        RoutedDownCl,
                        RoutedDownOutSl,
                        m![1, Eight, Hidden % 20],
                    >,
                    _,
                >(part.view())),
                view::relabel::<
                    HbmTensorViewMut<
                        '_,
                        bf16,
                        C,
                        m![
                            Groups8 = 1 #{!} Groups8,
                            Eight,
                            Hidden / 20 / 128,
                            Hidden / 20 % 128,
                            Hidden % 20
                        ],
                    >,
                    _,
                >(view::tile::<
                    m![Groups8],
                    1,
                    m![Groups8 = 1 #{!} Groups8, Eight, Hidden],
                    _,
                >(out.view_mut(), g)),
            ),
        );
    }
    out
}

/// Double-buffered 1+n+1 sweep over `N` slice-contiguous packed local MXFP4 experts: loads the
/// current expert's activations first so `Tu::Main` starts immediately while TDMA prefetches the
/// alternating ping-pong expert's weights (`next.w1`/`next.w3` behind `cur.w1`/`cur.w3`/`SwiGLU`,
/// `next.w2` behind `cur.w2`/`add_acc`).
#[inline]
pub fn sweep_packed_routed<C: M + 'static, const N: usize>(
    device: &mut Device,
    experts: &[PackedRoutedExpert<C>; N],
    inputs: &[HbmTensor<bf16, C, m![Eight, Hidden]>; N],
    weights: &[HbmTensor<bf16, C, m![Eight, Intermediate]>; N],
) -> HbmTensor<bf16, C, m![Eight, Hidden]> {
    const {
        assert!(
            N >= 2 && N.is_multiple_of(2),
            "even expert count >= 2 for ping-pong sweep"
        )
    };
    let mut even_w1 = stage_packed_mxfp4(device, &experts[0].w1);
    let mut even_w3 = stage_packed_mxfp4(device, &experts[0].w3);
    let mut even_w2 = stage_packed_mxfp4(device, &experts[0].w2);
    let (mut acc, odd0) = run_packed_routed_overlapped(
        device,
        &even_w1,
        &even_w3,
        &even_w2,
        &inputs[0],
        &weights[0],
        Some(&experts[1]),
    );
    let (odd0_w1, odd0_w3, odd0_w2) = odd0.unwrap();
    if N == 2 {
        let p1 = run_packed_routed_overlapped(
            device,
            &odd0_w1,
            &odd0_w3,
            &odd0_w2,
            &inputs[1],
            &weights[1],
            None,
        )
        .0;
        add_packed_acc(device, &mut acc, &p1);
        return store_out::<C, PackedDownCl, PackedDownOutSl, Hidden, 80, 32>(device, &acc);
    }
    let (p1, next_even) = run_packed_routed_overlapped(
        device,
        &odd0_w1,
        &odd0_w3,
        &odd0_w2,
        &inputs[1],
        &weights[1],
        Some(&experts[2]),
    );
    add_packed_acc(device, &mut acc, &p1);
    let (w1, w3, w2) = next_even.unwrap();
    even_w1 = w1;
    even_w3 = w3;
    even_w2 = w2;

    for pair in 1..(N / 2 - 1) {
        let i_even = pair * 2;
        let i_odd = i_even + 1;
        let i_next = i_even + 2;
        let (pe, next_odd) = run_packed_routed_overlapped(
            device,
            &even_w1,
            &even_w3,
            &even_w2,
            &inputs[i_even],
            &weights[i_even],
            Some(&experts[i_odd]),
        );
        add_packed_acc(device, &mut acc, &pe);
        let (odd_w1, odd_w3, odd_w2) = next_odd.unwrap();
        let (po, next_ev) = run_packed_routed_overlapped(
            device,
            &odd_w1,
            &odd_w3,
            &odd_w2,
            &inputs[i_odd],
            &weights[i_odd],
            Some(&experts[i_next]),
        );
        add_packed_acc(device, &mut acc, &po);
        let (w1, w3, w2) = next_ev.unwrap();
        even_w1 = w1;
        even_w3 = w3;
        even_w2 = w2;
    }

    let last_even = N - 2;
    let last_odd = N - 1;
    let (pe, last_odd_w) = run_packed_routed_overlapped(
        device,
        &even_w1,
        &even_w3,
        &even_w2,
        &inputs[last_even],
        &weights[last_even],
        Some(&experts[last_odd]),
    );
    add_packed_acc(device, &mut acc, &pe);
    let (odd_w1, odd_w3, odd_w2) = last_odd_w.unwrap();
    let (po, _) = run_packed_routed_overlapped(
        device,
        &odd_w1,
        &odd_w3,
        &odd_w2,
        &inputs[last_odd],
        &weights[last_odd],
        None,
    );
    add_packed_acc(device, &mut acc, &po);
    store_out::<C, PackedDownCl, PackedDownOutSl, Hidden, 80, 32>(device, &acc)
}

/// Double-buffered 1+n+1 sweep over `N` (even, `>= 2`) local MXFP4 experts, prefetching expert
/// `i + 1` on TDMA into the alternating ping-pong buffer while the Tensor Unit executes expert `i`.
#[inline]
pub fn sweep_routed_experts<C: M + 'static, const N: usize>(
    device: &mut Device,
    experts: &[RoutedExpert<Dram, C>; N],
    inputs: &[HbmTensor<bf16, C, m![Eight, Hidden]>; N],
    weights: &[HbmTensor<bf16, C, m![Eight, Intermediate]>; N],
) -> HbmTensor<bf16, C, m![Eight, Hidden]> {
    const {
        assert!(
            N >= 2 && N.is_multiple_of(2),
            "even expert count >= 2 for ping-pong sweep"
        )
    };
    let mut even_w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[0].w1.weight,
    );
    let mut even_w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[0].w3.weight,
    );
    let mut even_w2 =
        stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
            device,
            &experts[0].w2.weight,
        );
    let odd0_w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[1].w1.weight,
    );
    let odd0_w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[1].w3.weight,
    );
    let odd0_w2 =
        stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
            device,
            &experts[1].w2.weight,
        );
    let mut acc = run_staged_routed(
        device,
        &even_w1,
        &even_w3,
        &even_w2,
        &inputs[0],
        &weights[0],
    );
    if N == 2 {
        let p1 = run_staged_routed(
            device,
            &odd0_w1,
            &odd0_w3,
            &odd0_w2,
            &inputs[1],
            &weights[1],
        );
        add_acc(device, &mut acc, &p1);
        return store_out::<C, RoutedDownCl, RoutedDownOutSl, Hidden, 20, 128>(device, &acc);
    }
    even_w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[2].w1.weight,
    );
    even_w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[2].w3.weight,
    );
    even_w2 = stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
        device,
        &experts[2].w2.weight,
    );
    let p1 = run_staged_routed(
        device,
        &odd0_w1,
        &odd0_w3,
        &odd0_w2,
        &inputs[1],
        &weights[1],
    );
    add_acc(device, &mut acc, &p1);

    for pair in 1..(N / 2 - 1) {
        let i_even = pair * 2;
        let i_odd = i_even + 1;
        let i_next = i_even + 2;
        let odd_w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
            device,
            &experts[i_odd].w1.weight,
        );
        let odd_w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
            device,
            &experts[i_odd].w3.weight,
        );
        let odd_w2 =
            stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
                device,
                &experts[i_odd].w2.weight,
            );
        let pe = run_staged_routed(
            device,
            &even_w1,
            &even_w3,
            &even_w2,
            &inputs[i_even],
            &weights[i_even],
        );
        add_acc(device, &mut acc, &pe);

        even_w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
            device,
            &experts[i_next].w1.weight,
        );
        even_w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
            device,
            &experts[i_next].w3.weight,
        );
        even_w2 =
            stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
                device,
                &experts[i_next].w2.weight,
            );
        let po = run_staged_routed(
            device,
            &odd_w1,
            &odd_w3,
            &odd_w2,
            &inputs[i_odd],
            &weights[i_odd],
        );
        add_acc(device, &mut acc, &po);
    }

    let last_even = N - 2;
    let last_odd = N - 1;
    let odd_w1 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[last_odd].w1.weight,
    );
    let odd_w3 = stage_mxfp4::<C, RoutedUpCl, RoutedUpSl, Intermediate, Hidden, 36, 32, 640, 20>(
        device,
        &experts[last_odd].w3.weight,
    );
    let odd_w2 =
        stage_mxfp4::<C, RoutedDownCl, RoutedDownSl, Hidden, Intermediate, 20, 128, 1152, 36>(
            device,
            &experts[last_odd].w2.weight,
        );
    let pe = run_staged_routed(
        device,
        &even_w1,
        &even_w3,
        &even_w2,
        &inputs[last_even],
        &weights[last_even],
    );
    add_acc(device, &mut acc, &pe);
    let po = run_staged_routed(
        device,
        &odd_w1,
        &odd_w3,
        &odd_w2,
        &inputs[last_odd],
        &weights[last_odd],
    );
    add_acc(device, &mut acc, &po);
    store_out::<C, RoutedDownCl, RoutedDownOutSl, Hidden, 20, 128>(device, &acc)
}

#[inline]
fn add_packed_acc<C: M>(
    device: &mut Device,
    acc: &mut DmTensor<bf16, C, PackedDownCl, PackedDownOutSl, m![Eight, Hidden % 80]>,
    part: &DmTensor<bf16, C, PackedDownCl, PackedDownOutSl, m![Eight, Hidden % 80]>,
) {
    type FlatOut = Symbol<Flat<m![Eight, Hidden % 80]>>;
    let prev = contramap::<
        VrfTensor<f32, C, PackedDownCl, PackedDownOutSl, FlatOut>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatOut } / 8], m![{ FlatOut } % 8]>,
        _,
    >(
        device,
        view::relabel::<DmTensorView<'_, bf16, C, PackedDownCl, PackedDownOutSl, FlatOut>, _>(
            acc.view(),
        ),
    );
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, PackedDownCl, PackedDownOutSl, FlatOut>>::on(|p, a| p.add(a)),
        (
            view::relabel::<DmTensorView<'_, bf16, C, PackedDownCl, PackedDownOutSl, FlatOut>, _>(
                part.view(),
            ),
            &prev,
            view::relabel::<DmTensorViewMut<'_, bf16, C, PackedDownCl, PackedDownOutSl, FlatOut>, _>(
                acc.view_mut(),
            ),
        ),
    );
}

#[inline]
fn run_packed_routed_overlapped<C: M + 'static>(
    device: &mut Device,
    w1: &StagedPackedUp<C>,
    w3: &StagedPackedUp<C>,
    w2: &StagedPackedDown<C>,
    input: &HbmTensor<bf16, C, m![Eight, Hidden]>,
    weight: &HbmTensor<bf16, C, m![Eight, Intermediate]>,
    next: Option<&PackedRoutedExpert<C>>,
) -> (
    DmTensor<bf16, C, PackedDownCl, PackedDownOutSl, m![Eight, Hidden % 80]>,
    Option<(StagedPackedUp<C>, StagedPackedUp<C>, StagedPackedDown<C>)>,
) {
    type FlatMid = Symbol<Flat<m![Eight, Intermediate % 144]>>;
    let lower = const { f32::from_bits(SWIGLU_LOWER as u32) };
    let upper = const { f32::from_bits(SWIGLU_UPPER as u32) };
    let x = load_act::<C, PackedUpCl, PackedUpSl, Hidden, 160>(device, input);
    let scale = contramap::<
        DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, m![Eight, Intermediate % 144]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    Eight,
                    Intermediate / 144 / 8,
                    Intermediate / 144 % 8,
                    Intermediate % 144
                ],
            >,
            _,
        >(weight.view()),
    );
    let next_up = next.map(|e| {
        (
            stage_packed_mxfp4(device, &e.w1),
            stage_packed_mxfp4(device, &e.w3),
        )
    });
    let gate = stream_mxfp4::<
        C,
        PackedUpCl,
        PackedUpSl,
        PackedUpOutSl,
        m![Intermediate % 144],
        m![Hidden % 160],
    >(device, &x, w1);
    let up = stream_mxfp4::<
        C,
        PackedUpCl,
        PackedUpSl,
        PackedUpOutSl,
        m![Intermediate % 144],
        m![Hidden % 160],
    >(device, &x, w3);
    let g_flat = view::relabel::<DmTensorView<'_, bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>, _>(
        gate.view(),
    );
    let u_flat = view::relabel::<DmTensorView<'_, bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>, _>(
        up.view(),
    );
    let s_flat = view::relabel::<DmTensorView<'_, bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>, _>(
        scale.view(),
    );
    let g_clamped: DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid> = map(
        device,
        Map::<DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>, Own<FlatMid>>::on(move |v| {
            v.min(upper)
        }),
        g_flat,
    );
    let g_silu: DmTensor<f32, C, PackedUpCl, PackedUpOutSl, FlatMid> = map(
        device,
        Map::<DmTensor<f32, C, PackedUpCl, PackedUpOutSl, FlatMid>>::on(|v| {
            v.stash().sigmoid().mul(Stash)
        }),
        g_clamped.view(),
    );
    let u_clamped: DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid> = map(
        device,
        Map::<DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>, Own<FlatMid>>::on(move |v| {
            v.max(lower).min(upper)
        }),
        u_flat,
    );
    let u_vrf = contramap::<
        VrfTensor<f32, C, PackedUpCl, PackedUpOutSl, FlatMid>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatMid } / 8], m![{ FlatMid } % 8]>,
        _,
    >(device, u_clamped.view());
    let act_flat: DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid> = zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>>::on(|g, u| g.mul(u)),
        (g_silu.view(), &u_vrf),
    );
    let s_vrf = contramap::<
        VrfTensor<f32, C, PackedUpCl, PackedUpOutSl, FlatMid>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatMid } / 8], m![{ FlatMid } % 8]>,
        _,
    >(device, s_flat);
    let weighted_flat: DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid> = zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, FlatMid>>::on(|m, s| m.mul(s)),
        (act_flat.view(), &s_vrf),
    );
    let mid: DmTensor<bf16, C, PackedUpCl, PackedUpOutSl, m![Eight, Intermediate % 144]> =
        view::relabel(weighted_flat);
    let mut mid_k: HbmTensor<bf16, C, m![Intermediate / 288, Eight, Intermediate % 288]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            mid.view(),
            view::relabel::<
                HbmTensorViewMut<
                    '_,
                    bf16,
                    C,
                    m![
                        Intermediate / 144 / 8,
                        Intermediate / 144 % 8 / 2,
                        Eight,
                        Intermediate / 144 % 2,
                        Intermediate % 144
                    ],
                >,
                _,
            >(mid_k.view_mut()),
        ),
    );
    let mid_staged = contramap::<
        DmTensor<bf16, C, PackedDownCl, PackedDownSl, m![Eight, Intermediate % 288]>,
        { Transport::Tdma },
        (),
        _,
    >(device, mid_k.view());
    let mid_act = contramap::<
        TrfTensor<bf16, C, PackedDownCl, PackedDownSl, EightRows, m![1, Intermediate % 288]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<'_, bf16, C, PackedDownCl, PackedDownSl, m![Eight, 1, Intermediate % 288]>,
            _,
        >(mid_staged.view()),
    );
    let next_all = next_up
        .zip(next)
        .map(|((nw1, nw3), e)| (nw1, nw3, stage_packed_mxfp4(device, &e.w2)));
    let out = stream_mxfp4::<
        C,
        PackedDownCl,
        PackedDownSl,
        PackedDownOutSl,
        m![Hidden % 80],
        m![Intermediate % 288],
    >(device, &mid_act, w2);
    (out, next_all)
}

#[inline]
fn add_acc<C: M>(
    device: &mut Device,
    acc: &mut DmTensor<bf16, C, RoutedDownCl, RoutedDownOutSl, m![Eight, Hidden % 20]>,
    part: &DmTensor<bf16, C, RoutedDownCl, RoutedDownOutSl, m![Eight, Hidden % 20]>,
) {
    type FlatOut = Symbol<Flat<m![Eight, Hidden % 20]>>;
    let prev = contramap::<
        VrfTensor<f32, C, RoutedDownCl, RoutedDownOutSl, FlatOut>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatOut } / 8], m![{ FlatOut } % 8]>,
        _,
    >(
        device,
        view::relabel::<DmTensorView<'_, bf16, C, RoutedDownCl, RoutedDownOutSl, FlatOut>, _>(
            acc.view(),
        ),
    );
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, RoutedDownCl, RoutedDownOutSl, FlatOut>>::on(|p, a| p.add(a)),
        (
            view::relabel::<DmTensorView<'_, bf16, C, RoutedDownCl, RoutedDownOutSl, FlatOut>, _>(
                part.view(),
            ),
            &prev,
            view::relabel::<DmTensorViewMut<'_, bf16, C, RoutedDownCl, RoutedDownOutSl, FlatOut>, _>(
                acc.view_mut(),
            ),
        ),
    );
}

#[inline]
fn run_staged_routed<C: M + 'static>(
    device: &mut Device,
    w1: &Staged<
        f4e2m1,
        C,
        RoutedUpCl,
        RoutedUpSl,
        m![Intermediate % 36],
        m![Hidden % 640],
        m![Intermediate % 36, (Hidden % 640) / 32],
    >,
    w3: &Staged<
        f4e2m1,
        C,
        RoutedUpCl,
        RoutedUpSl,
        m![Intermediate % 36],
        m![Hidden % 640],
        m![Intermediate % 36, (Hidden % 640) / 32],
    >,
    w2: &Staged<
        f4e2m1,
        C,
        RoutedDownCl,
        RoutedDownSl,
        m![Hidden % 20],
        m![Intermediate % 1152],
        m![Hidden % 20, (Intermediate % 1152) / 32],
    >,
    input: &HbmTensor<bf16, C, m![Eight, Hidden]>,
    weight: &HbmTensor<bf16, C, m![Eight, Intermediate]>,
) -> DmTensor<bf16, C, RoutedDownCl, RoutedDownOutSl, m![Eight, Hidden % 20]> {
    type FlatMid = Symbol<Flat<m![Eight, Intermediate % 36]>>;
    let lower = const { f32::from_bits(SWIGLU_LOWER as u32) };
    let upper = const { f32::from_bits(SWIGLU_UPPER as u32) };
    let x = load_act::<C, RoutedUpCl, RoutedUpSl, Hidden, 640>(device, input);
    let gate = stream_mxfp4::<
        C,
        RoutedUpCl,
        RoutedUpSl,
        RoutedUpOutSl,
        m![Intermediate % 36],
        m![Hidden % 640],
    >(device, &x, w1);
    let up = stream_mxfp4::<
        C,
        RoutedUpCl,
        RoutedUpSl,
        RoutedUpOutSl,
        m![Intermediate % 36],
        m![Hidden % 640],
    >(device, &x, w3);
    let scale = contramap::<
        DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, m![Eight, Intermediate % 36]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    Eight,
                    Intermediate / 36 / 32,
                    Intermediate / 36 % 32,
                    Intermediate % 36
                ],
            >,
            _,
        >(weight.view()),
    );
    let g_flat = view::relabel::<DmTensorView<'_, bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid>, _>(
        gate.view(),
    );
    let u_flat = view::relabel::<DmTensorView<'_, bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid>, _>(
        up.view(),
    );
    let s_flat = view::relabel::<DmTensorView<'_, bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid>, _>(
        scale.view(),
    );
    let g_clamped: DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid> = map(
        device,
        Map::<DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid>, Own<FlatMid>>::on(move |v| {
            v.min(upper)
        }),
        g_flat,
    );
    let g_silu: DmTensor<f32, C, RoutedUpCl, RoutedUpOutSl, FlatMid> = map(
        device,
        Map::<DmTensor<f32, C, RoutedUpCl, RoutedUpOutSl, FlatMid>>::on(|v| {
            v.stash().sigmoid().mul(Stash)
        }),
        g_clamped.view(),
    );
    let u_clamped: DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid> = map(
        device,
        Map::<DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid>, Own<FlatMid>>::on(move |v| {
            v.max(lower).min(upper)
        }),
        u_flat,
    );
    let u_vrf = contramap::<
        VrfTensor<f32, C, RoutedUpCl, RoutedUpOutSl, FlatMid>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatMid } / 8], m![{ FlatMid } % 8]>,
        _,
    >(device, u_clamped.view());
    let s_vrf = contramap::<
        VrfTensor<f32, C, RoutedUpCl, RoutedUpOutSl, FlatMid>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatMid } / 8], m![{ FlatMid } % 8]>,
        _,
    >(device, s_flat);
    let weighted_flat: DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid> = zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, FlatMid>>::on(|g, u| {
            g.mul(u).mul1(&s_vrf)
        }),
        (g_silu.view(), &u_vrf),
    );
    let mid: DmTensor<bf16, C, RoutedUpCl, RoutedUpOutSl, m![Eight, Intermediate % 36]> =
        view::relabel(weighted_flat);
    let mid_buf = store_out::<C, RoutedUpCl, RoutedUpOutSl, Intermediate, 36, 32>(device, &mid);
    let mid_act = load_act::<C, RoutedDownCl, RoutedDownSl, Intermediate, 1152>(device, &mid_buf);
    stream_mxfp4::<
        C,
        RoutedDownCl,
        RoutedDownSl,
        RoutedDownOutSl,
        m![Hidden % 20],
        m![Intermediate % 1152],
    >(device, &mid_act, w2)
}

#[inline]
fn load_act<C: M, Cl: M, S: Cells, In: AxisName, const CHUNK: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, C, m![Eight, In]>,
) -> TrfTensor<bf16, C, Cl, S, EightRows, m![1, In % ({ Broadcast<CHUNK> })]> {
    let staged = contramap::<
        DmTensor<bf16, C, Cl, S, m![Eight, In % ({ Broadcast<CHUNK> })]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![Eight, In / ({ Broadcast<CHUNK> }), In % ({ Broadcast<CHUNK> })],
            >,
            _,
        >(input.view()),
    );
    contramap::<
        TrfTensor<bf16, C, Cl, S, EightRows, m![1, In % ({ Broadcast<CHUNK> })]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<'_, bf16, C, Cl, S, m![Eight, 1, In % ({ Broadcast<CHUNK> })]>,
            _,
        >(staged.view()),
    )
}

#[inline]
fn stage_packed_mxfp8_mid2<
    C: M,
    Cl: M,
    SOut: Cells,
    SK: Cells,
    Out: Cells + 'static,
    In: Cells + 'static,
>(
    device: &mut Device,
    weight: &PackedMxfp8<C, Cl, m![{ SOut }, { SK }], Out, In>,
) -> Staged<
    f8e4m3,
    C,
    Cl,
    m![{ SOut }, 1 # 2, { SK }],
    Out,
    In,
    m![{ Symbol<ScaleRows<Out, In>> }, { In } / 32],
> {
    let codes = contramap::<
        DmTensor<f8e4m3, C, Cl, m![{ SOut }, 1 # 2, { SK }], Pair<Out, In>>,
        { Transport::Tdma },
        (),
        _,
    >(device, weight.codes.view());
    let scales = contramap::<
        DmTensor<
            bf16,
            C,
            Cl,
            m![{ SOut }, 1 # 2, { SK }],
            m![{ Symbol<ScaleRows<Out, In>> }, { In } / 32],
        >,
        { Transport::Tdma },
        (),
        _,
    >(device, weight.scales.view());
    Staged { codes, scales }
}

#[inline]
fn stage_packed_mxfp8<C: M, Cl: M, S: Cells, Out: Cells + 'static, In: Cells + 'static>(
    device: &mut Device,
    weight: &PackedMxfp8<C, Cl, S, Out, In>,
) -> Staged<f8e4m3, C, Cl, S, Out, In, m![{ Symbol<ScaleRows<Out, In>> }, { In } / 32]> {
    let codes = contramap::<DmTensor<f8e4m3, C, Cl, S, Pair<Out, In>>, { Transport::Tdma }, (), _>(
        device,
        weight.codes.view(),
    );
    let scales = contramap::<
        DmTensor<bf16, C, Cl, S, m![{ Symbol<ScaleRows<Out, In>> }, { In } / 32]>,
        { Transport::Tdma },
        (),
        _,
    >(device, weight.scales.view());
    Staged { codes, scales }
}

#[inline]
fn stage_packed_mxfp4<C: M, Cl: M, S: Cells, Out: Cells, In: Cells>(
    device: &mut Device,
    weight: &PackedMxfp4<C, Cl, S, Out, In>,
) -> Staged<f4e2m1, C, Cl, S, Out, In, m![{ Out }, { In } / 32]> {
    let codes = contramap::<DmTensor<f4e2m1, C, Cl, S, Pair<Out, In>>, { Transport::Tdma }, (), _>(
        device,
        weight.codes.view(),
    );
    let scales = contramap::<
        DmTensor<bf16, C, Cl, S, m![{ Out }, { In } / 32]>,
        { Transport::Tdma },
        (),
        _,
    >(device, weight.scales.view());
    Staged { codes, scales }
}

#[inline]
fn stage_mxfp4<
    C: M + 'static,
    Cl: M,
    S: Cells,
    Out: AxisName,
    In: AxisName,
    const OUT: usize,
    const HALF: usize,
    const IN: usize,
    const IN_BLK: usize,
>(
    device: &mut Device,
    weight: &Mxfp4Weight<In, Out, Dram, C>,
) -> Staged<
    f4e2m1,
    C,
    Cl,
    S,
    m![Out % ({ Broadcast<OUT> })],
    m![In % ({ Broadcast<IN> })],
    m![Out % ({ Broadcast<OUT> }), (In % ({ Broadcast<IN> })) / 32],
> {
    let codes = contramap::<
        DmTensor<f4e2m1, C, Cl, S, m![Out % ({ Broadcast<OUT> }), In % ({ Broadcast<IN> })]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                f4e2m1,
                C,
                m![
                    Out / ({ Broadcast<OUT> }) / ({ Broadcast<HALF> }),
                    Out / ({ Broadcast<OUT> }) % ({ Broadcast<HALF> }),
                    Out % ({ Broadcast<OUT> }),
                    In / ({ Broadcast<IN> }),
                    In % ({ Broadcast<IN> })
                ],
            >,
            _,
        >(weight.codes.view()),
    );
    let scales = contramap::<
        DmTensor<bf16, C, Cl, S, m![Out % ({ Broadcast<OUT> }), (In % ({ Broadcast<IN> })) / 32]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    Out / ({ Broadcast<OUT> }) / ({ Broadcast<HALF> }),
                    Out / ({ Broadcast<OUT> }) % ({ Broadcast<HALF> }),
                    Out % ({ Broadcast<OUT> }),
                    (In / 32) / ({ Broadcast<IN_BLK> }),
                    (In / 32) % ({ Broadcast<IN_BLK> })
                ],
            >,
            _,
        >(weight.scales.view()),
    );
    Staged { codes, scales }
}

#[inline]
fn stage_mxfp8<
    C: M + 'static,
    Cl: M,
    S: Cells,
    Out: AxisName,
    In: AxisName,
    const OUT: usize,
    const OUT_BLK: usize,
    const HALF: usize,
    const IN: usize,
    const IN_BLK: usize,
>(
    device: &mut Device,
    weight: &Mxfp8Weight<In, Out, Dram, C>,
) -> Staged<
    f8e4m3,
    C,
    Cl,
    S,
    m![Out % ({ Broadcast<OUT> })],
    m![In % ({ Broadcast<IN> })],
    m![(Out % ({ Broadcast<OUT> })) / 32, (In % ({ Broadcast<IN> })) / 32],
> {
    let codes = contramap::<
        DmTensor<f8e4m3, C, Cl, S, m![Out % ({ Broadcast<OUT> }), In % ({ Broadcast<IN> })]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                f8e4m3,
                C,
                m![
                    Out / ({ Broadcast<OUT> }) / ({ Broadcast<HALF> }),
                    Out / ({ Broadcast<OUT> }) % ({ Broadcast<HALF> }),
                    Out % ({ Broadcast<OUT> }),
                    In / ({ Broadcast<IN> }),
                    In % ({ Broadcast<IN> })
                ],
            >,
            _,
        >(weight.codes.view()),
    );
    let scales = contramap::<
        DmTensor<
            bf16,
            C,
            Cl,
            S,
            m![(Out % ({ Broadcast<OUT> })) / 32, (In % ({ Broadcast<IN> })) / 32],
        >,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        view::relabel::<
            HbmTensorView<
                '_,
                bf16,
                C,
                m![
                    (Out / 32) / ({ Broadcast<OUT_BLK> }) / ({ Broadcast<HALF> }),
                    (Out / 32) / ({ Broadcast<OUT_BLK> }) % ({ Broadcast<HALF> }),
                    (Out / 32) % ({ Broadcast<OUT_BLK> }),
                    (In / 32) / ({ Broadcast<IN_BLK> }),
                    (In / 32) % ({ Broadcast<IN_BLK> })
                ],
            >,
            _,
        >(weight.scales.view()),
    );
    Staged { codes, scales }
}

#[inline]
fn stream_mxfp4<C: M, Cl: M, S: Cells, To: Cells, Out: Cells, In: Cells + AxisFactor>(
    device: &mut Device,
    rows: &TrfTensor<bf16, C, Cl, S, EightRows, m![1, { In }]>,
    weight: &Staged<f4e2m1, C, Cl, S, Out, In, m![{ Out }, { In } / 32]>,
) -> DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> {
    type ScaleMap<O, I> = m![{ O }, { I } / 32];
    let flat_scales = view::relabel::<
        DmTensorView<'_, bf16, C, Cl, S, Symbol<Flat<ScaleMap<Out, In>>>>,
        _,
    >(weight.scales.view());
    let scales: VrfTensor<f32, C, Cl, S, Symbol<Flat<ScaleMap<Out, In>>>> =
        contramap::<
            VrfTensor<_, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } / 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } % 8],
            >,
            _,
        >(device, flat_scales);
    let scales: VrfTensor<f32, C, Cl, S, ScaleMap<Out, In>> = view::relabel(scales);
    let mut out: DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> = dm();
    contract(
        device,
        Contract::<
            DmTensor<bf16, C, Cl, To, m![1]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Looked<
                    bf16,
                    Packets<
                        m![{ Out }, { In } / 16],
                        m![{ In } % 16],
                        m![{ In } % 16],
                        m![{ Out }, { In } / 32],
                        m![{ In } % 32],
                    >,
                >,
                Packets<m![{ Out }, { In } / 32, 1], m![{ In } % 32]>,
                Packets<m![{ Out }, { In } / 32, 1], m![1]>,
                Packets<
                    m![{ Out }, { In } / 32, 1],
                    EightRows,
                    Turned<m![{ Out } / 4, Eight], m![{ Out } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain()
                .fours()
                .mul(&scales)
                .reduce::<
                    { ReduceOp::Sum },
                    <In as AxisFactor>::Axis,
                    m![{ m![{ Out }, 1] }, Eight / 4],
                    m![Eight % 4],
                >()
                .eights()
                .reduce_slices::<{ ReduceOp::Sum }, _, Out>()
        }),
        (weight.codes.view(), rows, out.view_mut()),
    );
    out
}

#[inline]
fn stream_packed_mxfp8<
    C: M,
    Cl: M,
    S: Cells,
    To: Cells,
    Out: Cells + 'static,
    In: Cells + AxisFactor + 'static,
>(
    device: &mut Device,
    rows: &TrfTensor<bf16, C, Cl, S, EightRows, m![1, { In }]>,
    weight: &Staged<f8e4m3, C, Cl, S, Out, In, m![{ Symbol<ScaleRows<Out, In>> }, { In } / 32]>,
) -> DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> {
    type ScaleMap<O, I> = m![({ O } / 32) # ({ Symbol<ScaleRows<O, I>> }), { I } / 32];
    let flat_scales = view::relabel::<
        DmTensorView<'_, bf16, C, Cl, S, Symbol<Flat<ScaleMap<Out, In>>>>,
        _,
    >(weight.scales.view());
    let scales: VrfTensor<f32, C, Cl, S, m![{ Symbol<Flat<ScaleMap<Out, In>>> }]> =
        contramap::<
            VrfTensor<_, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } / 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } % 8],
            >,
            _,
        >(device, flat_scales);
    let scales = view::unflatten_vrf::<f32, C, Cl, S, ScaleMap<Out, In>>(scales);
    let codes = view::relabel::<
        DmTensorView<'_, f8e4m3, C, Cl, S, m![{ Out } / 32, { Out } % 32, { In }]>,
        _,
    >(weight.codes.view());
    let mut out: DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> = dm();
    contract(
        device,
        Contract::<
            DmTensor<bf16, C, Cl, To, m![1]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Looked<
                    bf16,
                    Packets<
                        m![{ Out } / 32, { Out } % 32, { In } / 16],
                        m![{ In } % 16],
                        m![{ In } % 16],
                        m![{ Out } / 32, { Out } % 32, { In } / 32],
                        m![{ In } % 32],
                    >,
                >,
                Packets<m![{ Out } / 32, { Out } % 32, { In } / 32, 1], m![{ In } % 32]>,
                Packets<m![{ Out } / 32, { Out } % 32, { In } / 32, 1], m![1]>,
                Packets<
                    m![{ Out } / 32, { Out } % 32, { In } / 32, 1],
                    EightRows,
                    Turned<m![{ Out } / 4, Eight], m![{ Out } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain()
                .fours()
                .mul(&scales)
                .reduce::<
                    { ReduceOp::Sum },
                    <In as AxisFactor>::Axis,
                    m![{ m![{ Out } / 32, { Out } % 32, 1] }, Eight / 4],
                    m![Eight % 4],
                >()
                .eights()
                .reduce_slices::<{ ReduceOp::Sum }, _, m![{ Out } / 32, { Out } % 32]>()
        }),
        (codes, rows, out.view_mut()),
    );
    out
}

#[inline]
fn stream_mxfp8<C: M, Cl: M, S: Cells, To: Cells, Out: Cells, In: Cells + AxisFactor>(
    device: &mut Device,
    rows: &TrfTensor<bf16, C, Cl, S, EightRows, m![1, { In }]>,
    weight: &Staged<f8e4m3, C, Cl, S, Out, In, m![{ Out } / 32, { In } / 32]>,
) -> DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> {
    type ScaleMap<O, I> = m![({ O } / 32) # ({ Symbol<ScaleRows<O, I>> }), { I } / 32];
    let padded = view::pad::<ScaleMap<Out, In>, _>(weight.scales.view());
    let flat_scales = view::flatten(padded);
    let scales: VrfTensor<f32, C, Cl, S, m![{ Symbol<Flat<ScaleMap<Out, In>>> }]> =
        contramap::<
            VrfTensor<_, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } / 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } % 8],
            >,
            _,
        >(device, flat_scales);
    let scales = view::unflatten_vrf::<f32, C, Cl, S, ScaleMap<Out, In>>(scales);
    let codes = view::relabel::<
        DmTensorView<'_, f8e4m3, C, Cl, S, m![{ Out } / 32, { Out } % 32, { In }]>,
        _,
    >(weight.codes.view());
    let mut out: DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> = dm();
    contract(
        device,
        Contract::<
            DmTensor<bf16, C, Cl, To, m![1]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Looked<
                    bf16,
                    Packets<
                        m![{ Out } / 32, { Out } % 32, { In } / 16],
                        m![{ In } % 16],
                        m![{ In } % 16],
                        m![{ Out } / 32, { Out } % 32, { In } / 32],
                        m![{ In } % 32],
                    >,
                >,
                Packets<m![{ Out } / 32, { Out } % 32, { In } / 32, 1], m![{ In } % 32]>,
                Packets<m![{ Out } / 32, { Out } % 32, { In } / 32, 1], m![1]>,
                Packets<
                    m![{ Out } / 32, { Out } % 32, { In } / 32, 1],
                    EightRows,
                    Turned<m![{ Out } / 4, Eight], m![{ Out } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain()
                .fours()
                .mul(&scales)
                .reduce::<
                    { ReduceOp::Sum },
                    <In as AxisFactor>::Axis,
                    m![{ m![{ Out } / 32, { Out } % 32, 1] }, Eight / 4],
                    m![Eight % 4],
                >()
                .eights()
                .reduce_slices::<{ ReduceOp::Sum }, _, m![{ Out } / 32, { Out } % 32]>()
        }),
        (codes, rows, out.view_mut()),
    );
    out
}

#[inline]
fn rms_norm_eight<C: M, W: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, C, m![Eight, W]>,
    gain: &HbmTensor<bf16, C, m![W]>,
) -> HbmTensor<bf16, C, m![Eight, W]> {
    type Cl = m![Eight / 4];
    type Sl = m![Eight % 4, 1 # 64];
    type Order<W> = Packets<m![W / 8], m![W % 8]>;
    let inv_w = const { 1.0_f32 / W::SIZE as f32 };
    let eps = const { f32::from_bits(super::EPSILON as u32) };
    let x = contramap::<DmTensor<bf16, C, Cl, Sl, m![W]>, { Transport::Tdma }, (), _>(
        &mut *device,
        view::relabel::<HbmTensorView<'_, bf16, C, m![Eight / 4, Eight % 4, W]>, _>(input.view()),
    );
    let g_buf = contramap::<DmTensor<bf16, C, Cl, Sl, m![W]>, { Transport::Tdma }, (), _>(
        &mut *device,
        gain.view(),
    );
    let g_vrf =
        contramap::<VrfTensor<f32, C, Cl, Sl, m![W]>, { Transport::Direct(Tu::Sub) }, Order<W>, _>(
            &mut *device,
            g_buf.view(),
        );
    let sum: DmTensor<f32, C, Cl, Sl, m![1 # 8]> = reduce(
        &mut *device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<f32, C, Cl, Sl, m![1 # 8]>,
            Along<W, Order<W>, m![1], m![1 # 8]>,
        >::on(|v| v.fours().square(), |s| s.pad()),
        x.view(),
    );
    let inv_rms: VrfTensor<f32, C, Cl, Sl, m![1 # 8]> = map(
        &mut *device,
        Map::<VrfTensor<f32, C, Cl, Sl, m![1 # 8]>, Packets<m![1], m![1 # 8]>, { Tu::Sub }>::on(
            |s| s.first().mul(inv_w).add(eps).rsqrt().pad(),
        ),
        sum.view(),
    );
    let normed: DmTensor<bf16, C, Cl, Sl, m![W]> = map(
        &mut *device,
        Map::<DmTensor<bf16, C, Cl, Sl, m![W]>, Order<W>>::on(|v| {
            v.fp(|v| v.mul(&inv_rms).mul1(&g_vrf))
        }),
        x.view(),
    );
    let mut out: HbmTensor<bf16, C, m![Eight, W]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            normed.view(),
            view::relabel::<HbmTensorViewMut<'_, bf16, C, m![Eight / 4, Eight % 4, W]>, _>(
                out.view_mut(),
            ),
        ),
    );
    out
}

#[inline]
fn store_out<C: M, Cl: M, S: Cells, Out: AxisName, const OUT: usize, const HALF: usize>(
    device: &mut Device,
    src: &DmTensor<bf16, C, Cl, S, m![Eight, Out % ({ Broadcast<OUT> })]>,
) -> HbmTensor<bf16, C, m![Eight, Out]> {
    let mut dst: HbmTensor<bf16, C, m![Eight, Out]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            src.view(),
            view::relabel::<
                HbmTensorViewMut<
                    '_,
                    bf16,
                    C,
                    m![
                        Eight,
                        Out / ({ Broadcast<OUT> }) / ({ Broadcast<HALF> }),
                        Out / ({ Broadcast<OUT> }) % ({ Broadcast<HALF> }),
                        Out % ({ Broadcast<OUT> })
                    ],
                >,
                _,
            >(dst.view_mut()),
        ),
    );
    dst
}

/// Cluster-local `E2` ping-pong sweep over `P` pairs (`2 * P` local MXFP4 experts): each cluster
/// runs one complete expert end-to-end in SRAM (`0` HBM intermediate round-trips, `320 B >= 256 B`
/// final store, K-contiguous inputs, activation-first overlap).
#[inline]
pub fn sweep_e2_routed<C: M + 'static, const P: usize>(
    device: &mut Device,
    pairs: &[PackedE2RoutedPair<C>; P],
    inputs: &[HbmTensor<bf16, C, m![Pair2, Hidden / 160, Eight, Hidden % 160]>; P],
    weights: &[HbmTensor<bf16, C, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>; P],
) -> HbmTensor<bf16, C, m![Pair2, Eight, Hidden]> {
    const {
        assert!(
            P >= 2 && P.is_multiple_of(2),
            "even pair count >= 2 for E2 ping-pong sweep"
        )
    };
    let mut even_w = StagedE2Pair {
        w13_codes: contramap::<
            DmTensor<f4e2m1, C, E2Cl, m![Slices256], m![GateUp, Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, pairs[0].w13_codes.view()),
        w2_codes: contramap::<
            DmTensor<f4e2m1, C, E2Cl, m![Slices256], m![Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, pairs[0].w2_codes.view()),
        scales: contramap::<
            DmTensor<f8e5m2, C, E2Cl, m![Slices256], m![Three, Scales1440]>,
            { Transport::Tdma },
            (),
            _,
        >(device, pairs[0].scales.view()),
        x_dm: contramap::<
            DmTensor<bf16, C, E2Cl, E2UpSl, m![Eight, Hidden % 160]>,
            { Transport::Tdma },
            (),
            _,
        >(device, inputs[0].view()),
        weight_dm: contramap::<
            DmTensor<bf16, C, E2Cl, E2MidSl, m![Eight, Intermediate % 288]>,
            { Transport::Tdma },
            (),
            _,
        >(device, weights[0].view()),
    };
    let (mut acc, odd0) =
        run_e2_pair_overlapped(device, &even_w, Some((&pairs[1], &inputs[1], &weights[1])));
    let odd0_w = odd0.unwrap();
    if P == 2 {
        let (p1, _) = run_e2_pair_overlapped(device, &odd0_w, None);
        add_e2_acc(device, &mut acc, &p1);
        return store_e2_out(device, &acc);
    }
    let (p1, next_even) =
        run_e2_pair_overlapped(device, &odd0_w, Some((&pairs[2], &inputs[2], &weights[2])));
    add_e2_acc(device, &mut acc, &p1);
    even_w = next_even.unwrap();

    for pair in 1..(P / 2 - 1) {
        let i_even = pair * 2;
        let i_odd = i_even + 1;
        let i_next = i_even + 2;
        let (pe, next_odd) = run_e2_pair_overlapped(
            device,
            &even_w,
            Some((&pairs[i_odd], &inputs[i_odd], &weights[i_odd])),
        );
        add_e2_acc(device, &mut acc, &pe);
        let odd_w = next_odd.unwrap();
        let (po, next_ev) = run_e2_pair_overlapped(
            device,
            &odd_w,
            Some((&pairs[i_next], &inputs[i_next], &weights[i_next])),
        );
        add_e2_acc(device, &mut acc, &po);
        even_w = next_ev.unwrap();
    }

    let last_odd = P - 1;
    let (pe, last_odd_w) = run_e2_pair_overlapped(
        device,
        &even_w,
        Some((&pairs[last_odd], &inputs[last_odd], &weights[last_odd])),
    );
    add_e2_acc(device, &mut acc, &pe);
    let odd_w = last_odd_w.unwrap();
    let (po, _) = run_e2_pair_overlapped(device, &odd_w, None);
    add_e2_acc(device, &mut acc, &po);
    store_e2_out(device, &acc)
}

/// Four-expert-parallel (`E4`) ping-pong sweep over `Q` quads (`4 * Q` local MXFP4 experts): runs
/// `4` experts concurrently (`2` PEs / `128` slices per expert) with `w13 / (w2 + 1B f8e5m2 scales
/// + next_x)` split prefetch and two VRF-legal `160`-wide halves per slice (`152 MB` double-buffer
/// in `256 MiB` chip SRAM).
#[inline]
pub fn sweep_e4_routed<C: M + 'static, const Q: usize>(
    device: &mut Device,
    quads: &[PackedE4RoutedQuad<C>; Q],
    inputs: &[HbmTensor<bf16, C, m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>; Q],
    weights: &[HbmTensor<bf16, C, m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>;
         Q],
) -> (
    HbmTensor<bf16, C, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
    HbmTensor<bf16, C, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
) {
    const {
        assert!(
            Q >= 2 && Q.is_multiple_of(2),
            "even quad count >= 2 for E4 ping-pong sweep"
        )
    };
    let mut even_w = StagedE4Quad {
        w13_codes: contramap::<
            DmTensor<f4e2m1, C, E4Cl, m![Slices256], m![Four4, Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, quads[0].w13_codes.view()),
        w2_codes: contramap::<
            DmTensor<f4e2m1, C, E4Cl, m![Slices256], m![Half2, Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, quads[0].w2_codes.view()),
        scales: contramap::<
            DmTensor<f8e5m2, C, E4Cl, m![Slices256], m![Six6, Scales1440]>,
            { Transport::Tdma },
            (),
            _,
        >(device, quads[0].scales.view()),
        x_dm: contramap::<
            DmTensor<bf16, C, E4Cl, E4UpSl, m![Half2, Eight, Hidden % 160]>,
            { Transport::Tdma },
            (),
            _,
        >(device, inputs[0].view()),
        weight_dm: contramap::<
            DmTensor<bf16, C, E4Cl, E4MidSl, m![Eight, Intermediate % 288]>,
            { Transport::Tdma },
            (),
            _,
        >(device, weights[0].view()),
    };
    let ((mut acc0, mut acc1), odd0) =
        run_e4_quad_overlapped(device, &even_w, Some((&quads[1], &inputs[1], &weights[1])));
    let odd0_w = odd0.unwrap();
    if Q == 2 {
        let ((p0, p1), _) = run_e4_quad_overlapped(device, &odd0_w, None);
        add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc0, &p0);
        add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc1, &p1);
        return (store_e4_half(device, &acc0), store_e4_half(device, &acc1));
    }
    let ((p0, p1), next_even) =
        run_e4_quad_overlapped(device, &odd0_w, Some((&quads[2], &inputs[2], &weights[2])));
    add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc0, &p0);
    add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc1, &p1);
    even_w = next_even.unwrap();

    for q in 1..(Q / 2 - 1) {
        let i_even = q * 2;
        let i_odd = i_even + 1;
        let i_next = i_even + 2;
        let ((pe0, pe1), next_odd) = run_e4_quad_overlapped(
            device,
            &even_w,
            Some((&quads[i_odd], &inputs[i_odd], &weights[i_odd])),
        );
        add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc0, &pe0);
        add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc1, &pe1);
        let odd_w = next_odd.unwrap();
        let ((po0, po1), next_ev) = run_e4_quad_overlapped(
            device,
            &odd_w,
            Some((&quads[i_next], &inputs[i_next], &weights[i_next])),
        );
        add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc0, &po0);
        add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc1, &po1);
        even_w = next_ev.unwrap();
    }

    let last_odd = Q - 1;
    let ((pe0, pe1), last_odd_w) = run_e4_quad_overlapped(
        device,
        &even_w,
        Some((&quads[last_odd], &inputs[last_odd], &weights[last_odd])),
    );
    add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc0, &pe0);
    add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc1, &pe1);
    let odd_w = last_odd_w.unwrap();
    let ((po0, po1), _) = run_e4_quad_overlapped(device, &odd_w, None);
    add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc0, &po0);
    add_dm_out::<C, E4Cl, E4DownOutSl, m![Hidden % 160]>(device, &mut acc1, &po1);
    (store_e4_half(device, &acc0), store_e4_half(device, &acc1))
}

#[device(chip = 8)]
pub fn v41_e4_sweep48(
    device: &mut Device,
    quads: &[PackedE4RoutedQuad<Symbol<crate::functional::collective::Shard<8>>>; 12],
    inputs: &[HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160],
    >; 12],
    weights: &[HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288],
    >; 12],
) -> (
    HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160],
    >,
    HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160],
    >,
) {
    sweep_e4_routed(device, quads, inputs, weights)
}

#[device(chip = 8)]
pub fn v41_e2_sweep48(
    device: &mut Device,
    pairs: &[PackedE2RoutedPair<Symbol<crate::functional::collective::Shard<8>>>; 24],
    inputs: &[HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Hidden / 160, Eight, Hidden % 160],
    >; 24],
    weights: &[HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Intermediate / 288, Eight, Intermediate % 288],
    >; 24],
) -> HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Pair2, Eight, Hidden]> {
    sweep_e2_routed(device, pairs, inputs, weights)
}

#[device(chip = 8)]
pub fn v41_e2_sweep4(
    device: &mut Device,
    pairs: &[PackedE2RoutedPair<Symbol<crate::functional::collective::Shard<8>>>; 2],
    inputs: &[HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Hidden / 160, Eight, Hidden % 160],
    >; 2],
    weights: &[HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Pair2, Intermediate / 288, Eight, Intermediate % 288],
    >; 2],
) -> HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Pair2, Eight, Hidden]> {
    sweep_e2_routed(device, pairs, inputs, weights)
}

#[device(chip = 8)]
pub fn v41_packed_sweep4(
    device: &mut Device,
    experts: &[PackedRoutedExpert<Symbol<crate::functional::collective::Shard<8>>>; 4],
    inputs: &[HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Hidden]>;
         4],
    weights: &[HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Intermediate]>;
         4],
) -> HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Hidden]> {
    sweep_packed_routed(device, experts, inputs, weights)
}

#[device(chip = 8)]
pub fn v41_packed_shared(
    device: &mut Device,
    expert: &PackedSharedExpert<Symbol<crate::functional::collective::Shard<8>>>,
    input: &HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Hidden]>,
) -> HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Hidden]> {
    forward_packed_shared(device, expert, input)
}

#[device(chip = 8)]
pub fn v41_packed_qkv(
    device: &mut Device,
    qkv: &PackedQkv<Symbol<crate::functional::collective::Shard<8>>>,
    q_norm: &HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![QueryRank]>,
    kv_norm: &HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Head]>,
    input: &HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Hidden]>,
) -> (
    HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, QueryRank]>,
    HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, QueryWidth]>,
    HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Head]>,
) {
    project_qkv_packed(device, qkv, q_norm, kv_norm, input)
}

#[device(chip = 8)]
pub fn v41_packed_wo_fused(
    device: &mut Device,
    inputs: &HbmTensor<
        bf16,
        Symbol<crate::functional::collective::Shard<8>>,
        m![Groups8, GroupInput / 256, Eight, GroupInput % 256],
    >,
    out_w: &PackedOutput<Symbol<crate::functional::collective::Shard<8>>>,
) -> HbmTensor<bf16, Symbol<crate::functional::collective::Shard<8>>, m![Eight, Hidden]> {
    project_output_fused_packed(device, inputs, out_w)
}

#[inline]
fn store_e2_out<C: M>(
    device: &mut Device,
    data: &DmTensor<bf16, C, E2Cl, E2DownOutSl, m![Eight, Hidden % 160]>,
) -> HbmTensor<bf16, C, m![Pair2, Eight, Hidden]> {
    let mut out: HbmTensor<bf16, C, m![Pair2, Eight, Hidden]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            data.view(),
            view::relabel::<
                HbmTensorViewMut<'_, bf16, C, m![Pair2, Eight, Hidden / 160, Hidden % 160]>,
                _,
            >(out.view_mut()),
        ),
    );
    out
}

#[inline]
fn add_e2_acc<C: M>(
    device: &mut Device,
    acc: &mut DmTensor<bf16, C, E2Cl, E2DownOutSl, m![Eight, Hidden % 160]>,
    part: &DmTensor<bf16, C, E2Cl, E2DownOutSl, m![Eight, Hidden % 160]>,
) {
    type FlatOut = Symbol<Flat<m![Eight, Hidden % 160]>>;
    let prev = contramap::<
        VrfTensor<f32, C, E2Cl, E2DownOutSl, FlatOut>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![{ FlatOut } / 8], m![{ FlatOut } % 8]>,
        _,
    >(
        device,
        view::relabel::<DmTensorView<'_, bf16, C, E2Cl, E2DownOutSl, FlatOut>, _>(acc.view()),
    );
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, C, E2Cl, E2DownOutSl, FlatOut>>::on(|p, a| p.add(a)),
        (
            view::relabel::<DmTensorView<'_, bf16, C, E2Cl, E2DownOutSl, FlatOut>, _>(part.view()),
            &prev,
            view::relabel::<DmTensorViewMut<'_, bf16, C, E2Cl, E2DownOutSl, FlatOut>, _>(
                acc.view_mut(),
            ),
        ),
    );
}

#[inline]
fn add_dm_out<C: M, Cl: M, S: Cells, Out: Cells>(
    device: &mut Device,
    acc: &mut DmTensor<bf16, C, Cl, S, m![Eight, { Out }]>,
    part: &DmTensor<bf16, C, Cl, S, m![Eight, { Out }]>,
) {
    type HalfOut<O> = Symbol<Flat<m![Eight % 4, { O }]>>;
    let p_h = view::relabel::<DmTensorView<'_, bf16, C, Cl, S, m![Eight / 4, { HalfOut<Out> }]>, _>(
        part.view(),
    );
    for half in 0..2usize {
        let a_view = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfOut<Out> }], _>(
            view::relabel::<DmTensorView<'_, bf16, C, Cl, S, m![Eight / 4, { HalfOut<Out> }]>, _>(
                acc.view(),
            ),
            half,
        );
        let prev = contramap::<
            VrfTensor<f32, C, Cl, S, HalfOut<Out>>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![1, { HalfOut<Out> } / 8],
                m![{ HalfOut<Out> } % 8],
                m![{ HalfOut<Out> } % 8],
                m![{ HalfOut<Out> } / 8],
                m![{ HalfOut<Out> } % 8],
            >,
            _,
        >(device, a_view);
        let pt = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfOut<Out> }], _>(
            p_h.clone(),
            half,
        );
        let out_tile = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 #{!} 2, { HalfOut<Out> }], _>(
            view::relabel::<DmTensorViewMut<'_, bf16, C, Cl, S, m![Eight / 4, { HalfOut<Out> }]>, _>(
                acc.view_mut(),
            ),
            half,
        );
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, C, Cl, S, HalfOut<Out>>>::on(|p, a| p.add(a)),
            (pt, &prev, out_tile),
        );
    }
}

#[inline]
fn store_e4_half<C: M>(
    device: &mut Device,
    acc: &DmTensor<bf16, C, E4Cl, E4DownOutSl, m![Eight, Hidden % 160]>,
) -> HbmTensor<bf16, C, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]> {
    let mut dst: HbmTensor<bf16, C, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]> = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(device, (acc.view(), dst.view_mut()));
    dst
}

#[inline]
fn run_e4_quad_overlapped<C: M + 'static>(
    device: &mut Device,
    w: &StagedE4Quad<C>,
    next: Option<(
        &PackedE4RoutedQuad<C>,
        &HbmTensor<bf16, C, m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>,
        &HbmTensor<bf16, C, m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>,
    )>,
) -> (
    (
        DmTensor<bf16, C, E4Cl, E4DownOutSl, m![Eight, Hidden % 160]>,
        DmTensor<bf16, C, E4Cl, E4DownOutSl, m![Eight, Hidden % 160]>,
    ),
    Option<StagedE4Quad<C>>,
) {
    type HalfMid = Symbol<Flat<m![Eight % 4, Intermediate % 288]>>;
    type XOrder = Packets<
        m![1, Eight, (Hidden % 160) / 16],
        m![(Hidden % 160) % 16],
        m![(Hidden % 160) % 16],
        m![Eight, 1, (Hidden % 160) / 16],
        m![(Hidden % 160) % 16],
    >;
    let lower = const { f32::from_bits(SWIGLU_LOWER as u32) };
    let upper = const { f32::from_bits(SWIGLU_UPPER as u32) };
    let x0 = contramap::<
        TrfTensor<bf16, C, E4Cl, E4UpSl, EightRows, m![1, Hidden % 160]>,
        { Transport::Direct(Tu::Sub) },
        XOrder,
        _,
    >(
        device,
        view::tile::<m![Half2], 1, m![Half2 = 1 # 2, Eight, Hidden % 160], _>(w.x_dm.view(), 0),
    );
    let x1 = contramap::<
        TrfTensor<bf16, C, E4Cl, E4UpSl, EightRows, m![1, Hidden % 160]>,
        { Transport::Direct(Tu::Sub) },
        XOrder,
        _,
    >(
        device,
        view::tile::<m![Half2], 1, m![Half2 = 1 # 2, Eight, Hidden % 160], _>(w.x_dm.view(), 1),
    );
    let next_w13 = next.map(|(q, _, _)| {
        contramap::<
            DmTensor<f4e2m1, C, E4Cl, m![Slices256], m![Four4, Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, q.w13_codes.view())
    });
    let w1_c0 = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E4Cl, E4UpSl, m![1 # 4, Intermediate % 288, Hidden % 160]>,
        _,
    >(
        view::tile::<m![Four4], 1, m![Four4 = 1 # 4, Codes46080], _>(w.w13_codes.view(), 0),
    );
    let w1_s0 = view::relabel::<
        DmTensorView<
            '_,
            f8e5m2,
            C,
            E4Cl,
            E4UpSl,
            m![1 # 6, Intermediate % 288, (Hidden % 160) / 32],
        >,
        _,
    >(view::tile::<m![Six6], 1, m![Six6 = 1 # 6, Scales1440], _>(
        w.scales.view(),
        0,
    ));
    let mut gate = stream_mxfp4_f8_padded::<
        C,
        E4Cl,
        E4UpSl,
        E4MidSl,
        m![Intermediate % 288],
        m![Hidden % 160],
        4,
        6,
    >(device, &x0, w1_c0, w1_s0);
    let w1_c1 = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E4Cl, E4UpSl, m![1 # 4, Intermediate % 288, Hidden % 160]>,
        _,
    >(
        view::tile::<m![Four4], 1, m![Four4 = 1 # 4, Codes46080], _>(w.w13_codes.view(), 1),
    );
    let w1_s1 = view::relabel::<
        DmTensorView<
            '_,
            f8e5m2,
            C,
            E4Cl,
            E4UpSl,
            m![1 # 6, Intermediate % 288, (Hidden % 160) / 32],
        >,
        _,
    >(view::tile::<m![Six6], 1, m![Six6 = 1 # 6, Scales1440], _>(
        w.scales.view(),
        1,
    ));
    let gate1 = stream_mxfp4_f8_padded::<
        C,
        E4Cl,
        E4UpSl,
        E4MidSl,
        m![Intermediate % 288],
        m![Hidden % 160],
        4,
        6,
    >(device, &x1, w1_c1, w1_s1);
    add_dm_out::<C, E4Cl, E4MidSl, m![Intermediate % 288]>(device, &mut gate, &gate1);

    let w3_c0 = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E4Cl, E4UpSl, m![1 # 4, Intermediate % 288, Hidden % 160]>,
        _,
    >(
        view::tile::<m![Four4], 1, m![Four4 = 1 # 4, Codes46080], _>(w.w13_codes.view(), 2),
    );
    let w3_s0 = view::relabel::<
        DmTensorView<
            '_,
            f8e5m2,
            C,
            E4Cl,
            E4UpSl,
            m![1 # 6, Intermediate % 288, (Hidden % 160) / 32],
        >,
        _,
    >(view::tile::<m![Six6], 1, m![Six6 = 1 # 6, Scales1440], _>(
        w.scales.view(),
        2,
    ));
    let mut up = stream_mxfp4_f8_padded::<
        C,
        E4Cl,
        E4UpSl,
        E4MidSl,
        m![Intermediate % 288],
        m![Hidden % 160],
        4,
        6,
    >(device, &x0, w3_c0, w3_s0);
    let w3_c1 = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E4Cl, E4UpSl, m![1 # 4, Intermediate % 288, Hidden % 160]>,
        _,
    >(
        view::tile::<m![Four4], 1, m![Four4 = 1 # 4, Codes46080], _>(w.w13_codes.view(), 3),
    );
    let w3_s1 = view::relabel::<
        DmTensorView<
            '_,
            f8e5m2,
            C,
            E4Cl,
            E4UpSl,
            m![1 # 6, Intermediate % 288, (Hidden % 160) / 32],
        >,
        _,
    >(view::tile::<m![Six6], 1, m![Six6 = 1 # 6, Scales1440], _>(
        w.scales.view(),
        3,
    ));
    let up1 = stream_mxfp4_f8_padded::<
        C,
        E4Cl,
        E4UpSl,
        E4MidSl,
        m![Intermediate % 288],
        m![Hidden % 160],
        4,
        6,
    >(device, &x1, w3_c1, w3_s1);
    add_dm_out::<C, E4Cl, E4MidSl, m![Intermediate % 288]>(device, &mut up, &up1);

    let g_h = view::relabel::<
        DmTensorView<'_, bf16, C, E4Cl, E4MidSl, m![Eight / 4, { HalfMid }]>,
        _,
    >(gate.view());
    let u_h = view::relabel::<
        DmTensorView<'_, bf16, C, E4Cl, E4MidSl, m![Eight / 4, { HalfMid }]>,
        _,
    >(up.view());
    let s_h = view::relabel::<
        DmTensorView<'_, bf16, C, E4Cl, E4MidSl, m![Eight / 4, { HalfMid }]>,
        _,
    >(w.weight_dm.view());
    let mut mid_h: DmTensor<bf16, C, E4Cl, E4MidSl, m![Eight / 4, { HalfMid }]> = dm();
    for half in 0..2usize {
        let gt = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfMid }], _>(
            g_h.clone(),
            half,
        );
        let ut = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfMid }], _>(
            u_h.clone(),
            half,
        );
        let st = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfMid }], _>(
            s_h.clone(),
            half,
        );
        let g_clamped: DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid> = map(
            device,
            Map::<DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid>, Own<HalfMid>>::on(move |v| {
                v.min(upper)
            }),
            gt,
        );
        let g_silu: DmTensor<f32, C, E4Cl, E4MidSl, HalfMid> = map(
            device,
            Map::<DmTensor<f32, C, E4Cl, E4MidSl, HalfMid>>::on(|v| v.stash().sigmoid().mul(Stash)),
            g_clamped.view(),
        );
        let u_clamped: DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid> = map(
            device,
            Map::<DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid>, Own<HalfMid>>::on(move |v| {
                v.max(lower).min(upper)
            }),
            ut,
        );
        let u_vrf = contramap::<
            VrfTensor<f32, C, E4Cl, E4MidSl, HalfMid>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ HalfMid } / 8], m![{ HalfMid } % 8]>,
            _,
        >(device, u_clamped.view());
        let prod: DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid>>::on(|g, u| g.mul(u)),
            (g_silu.view(), &u_vrf),
        );
        let s_vrf = contramap::<
            VrfTensor<f32, C, E4Cl, E4MidSl, HalfMid>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ HalfMid } / 8], m![{ HalfMid } % 8]>,
            _,
        >(device, st);
        let out_tile = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 #{!} 2, { HalfMid }], _>(
            mid_h.view_mut(),
            half,
        );
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, C, E4Cl, E4MidSl, HalfMid>>::on(|m, s| m.mul(s)),
            (prod.view(), &s_vrf, out_tile),
        );
    }
    let mut mid_k: HbmTensor<
        bf16,
        C,
        m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288],
    > = hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            view::relabel::<
                DmTensorView<'_, bf16, C, E4Cl, E4MidSl, m![Eight, Intermediate % 288]>,
                _,
            >(mid_h.view()),
            mid_k.view_mut(),
        ),
    );
    let mid_staged = contramap::<
        DmTensor<bf16, C, E4Cl, E4DownSl, m![Eight, Intermediate % 288]>,
        { Transport::Tdma },
        (),
        _,
    >(device, mid_k.view());
    let mid_act = contramap::<
        TrfTensor<bf16, C, E4Cl, E4DownSl, EightRows, m![1, Intermediate % 288]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<'_, bf16, C, E4Cl, E4DownSl, m![Eight, 1, Intermediate % 288]>,
            _,
        >(mid_staged.view()),
    );
    let next_w = next_w13.zip(next).map(|(w13_codes, (q, nx, nw))| {
        let w2_codes = contramap::<
            DmTensor<f4e2m1, C, E4Cl, m![Slices256], m![Half2, Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, q.w2_codes.view());
        let scales = contramap::<
            DmTensor<f8e5m2, C, E4Cl, m![Slices256], m![Six6, Scales1440]>,
            { Transport::Tdma },
            (),
            _,
        >(device, q.scales.view());
        let x_dm = contramap::<
            DmTensor<bf16, C, E4Cl, E4UpSl, m![Half2, Eight, Hidden % 160]>,
            { Transport::Tdma },
            (),
            _,
        >(device, nx.view());
        let weight_dm = contramap::<
            DmTensor<bf16, C, E4Cl, E4MidSl, m![Eight, Intermediate % 288]>,
            { Transport::Tdma },
            (),
            _,
        >(device, nw.view());
        StagedE4Quad {
            w13_codes,
            w2_codes,
            scales,
            x_dm,
            weight_dm,
        }
    });
    let w2_c0 = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E4Cl, E4DownSl, m![1 # 2, Hidden % 160, Intermediate % 288]>,
        _,
    >(
        view::tile::<m![Half2], 1, m![Half2 = 1 # 2, Codes46080], _>(w.w2_codes.view(), 0),
    );
    let w2_s0 = view::relabel::<
        DmTensorView<
            '_,
            f8e5m2,
            C,
            E4Cl,
            E4DownSl,
            m![1 # 6, Hidden % 160, (Intermediate % 288) / 32],
        >,
        _,
    >(view::tile::<m![Six6], 1, m![Six6 = 1 # 6, Scales1440], _>(
        w.scales.view(),
        4,
    ));
    let out0 = stream_mxfp4_f8_padded::<
        C,
        E4Cl,
        E4DownSl,
        E4DownOutSl,
        m![Hidden % 160],
        m![Intermediate % 288],
        2,
        6,
    >(device, &mid_act, w2_c0, w2_s0);
    let w2_c1 = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E4Cl, E4DownSl, m![1 # 2, Hidden % 160, Intermediate % 288]>,
        _,
    >(
        view::tile::<m![Half2], 1, m![Half2 = 1 # 2, Codes46080], _>(w.w2_codes.view(), 1),
    );
    let w2_s1 = view::relabel::<
        DmTensorView<
            '_,
            f8e5m2,
            C,
            E4Cl,
            E4DownSl,
            m![1 # 6, Hidden % 160, (Intermediate % 288) / 32],
        >,
        _,
    >(view::tile::<m![Six6], 1, m![Six6 = 1 # 6, Scales1440], _>(
        w.scales.view(),
        5,
    ));
    let out1 = stream_mxfp4_f8_padded::<
        C,
        E4Cl,
        E4DownSl,
        E4DownOutSl,
        m![Hidden % 160],
        m![Intermediate % 288],
        2,
        6,
    >(device, &mid_act, w2_c1, w2_s1);
    ((out0, out1), next_w)
}

#[inline]
fn stream_mxfp4_f8_padded<
    C: M,
    Cl: M,
    S: Cells,
    To: Cells,
    Out: Cells,
    In: Cells + AxisFactor,
    const PAD: usize,
    const SPAD: usize,
>(
    device: &mut Device,
    rows: &TrfTensor<bf16, C, Cl, S, EightRows, m![1, { In }]>,
    codes: DmTensorView<'_, f4e2m1, C, Cl, S, m![1 # { PAD }, { Out }, { In }]>,
    scales_dm: DmTensorView<'_, f8e5m2, C, Cl, S, m![1 # { SPAD }, { Out }, { In } / 32]>,
) -> DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> {
    type ScaleMap<O, I> = m![{ O }, { I } / 32];
    let flat_scales = view::relabel::<
        DmTensorView<'_, f8e5m2, C, Cl, S, m![1 # { SPAD }, { Symbol<Flat<ScaleMap<Out, In>>> }]>,
        _,
    >(scales_dm);
    let scales: VrfTensor<f32, C, Cl, S, Symbol<Flat<ScaleMap<Out, In>>>> =
        contramap::<
            VrfTensor<_, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![1, { Symbol<Flat<ScaleMap<Out, In>>> } / 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } % 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } % 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } / 8],
                m![{ Symbol<Flat<ScaleMap<Out, In>>> } % 8],
            >,
            _,
        >(device, flat_scales);
    let scales: VrfTensor<f32, C, Cl, S, ScaleMap<Out, In>> = view::relabel(scales);
    let mut out: DmTensor<bf16, C, Cl, To, m![Eight, { Out }]> = dm();
    contract(
        device,
        Contract::<
            DmTensor<bf16, C, Cl, To, m![1]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Looked<
                    bf16,
                    Packets<
                        m![1, { Out }, { In } / 16],
                        m![{ In } % 16],
                        m![{ In } % 16],
                        m![{ Out }, { In } / 32],
                        m![{ In } % 32],
                    >,
                >,
                Packets<m![{ Out }, { In } / 32, 1], m![{ In } % 32]>,
                Packets<m![{ Out }, { In } / 32, 1], m![1]>,
                Packets<
                    m![{ Out }, { In } / 32, 1],
                    EightRows,
                    Turned<m![{ Out } / 4, Eight], m![{ Out } % 4]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain()
                .fours()
                .mul(&scales)
                .reduce::<
                    { ReduceOp::Sum },
                    <In as AxisFactor>::Axis,
                    m![{ m![{ Out }, 1] }, Eight / 4],
                    m![Eight % 4],
                >()
                .eights()
                .reduce_slices::<{ ReduceOp::Sum }, _, Out>()
        }),
        (codes, rows, out.view_mut()),
    );
    out
}

#[inline]
fn run_e2_pair_overlapped<C: M + 'static>(
    device: &mut Device,
    w: &StagedE2Pair<C>,
    next: Option<(
        &PackedE2RoutedPair<C>,
        &HbmTensor<bf16, C, m![Pair2, Hidden / 160, Eight, Hidden % 160]>,
        &HbmTensor<bf16, C, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>,
    )>,
) -> (
    DmTensor<bf16, C, E2Cl, E2DownOutSl, m![Eight, Hidden % 160]>,
    Option<StagedE2Pair<C>>,
) {
    type HalfMid = Symbol<Flat<m![Eight % 4, Intermediate % 288]>>;
    let lower = const { f32::from_bits(SWIGLU_LOWER as u32) };
    let upper = const { f32::from_bits(SWIGLU_UPPER as u32) };
    let x = contramap::<
        TrfTensor<bf16, C, E2Cl, E2UpSl, EightRows, m![1, Hidden % 160]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<DmTensorView<'_, bf16, C, E2Cl, E2UpSl, m![Eight, 1, Hidden % 160]>, _>(
            w.x_dm.view(),
        ),
    );
    // Prefetch ONLY next.w13_codes (23.59 MB) behind cur.w1 + w3 + SwiGLU so mid_k never stalls
    // behind next.w2 + next.scales!
    let next_w13 = next.map(|(e, _, _)| {
        contramap::<
            DmTensor<f4e2m1, C, E2Cl, m![Slices256], m![GateUp, Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, e.w13_codes.view())
    });
    let w1_c = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E2Cl, E2UpSl, m![1 # 2, Intermediate % 288, Hidden % 160]>,
        _,
    >(
        view::tile::<m![GateUp], 1, m![GateUp = 1 # 2, Codes46080], _>(w.w13_codes.view(), 0),
    );
    let w1_s =
        view::relabel::<
            DmTensorView<
                '_,
                f8e5m2,
                C,
                E2Cl,
                E2UpSl,
                m![1 # 3, Intermediate % 288, (Hidden % 160) / 32],
            >,
            _,
        >(view::tile::<m![Three], 1, m![Three = 1 # 3, Scales1440], _>(w.scales.view(), 0));
    let gate = stream_mxfp4_f8_padded::<
        C,
        E2Cl,
        E2UpSl,
        E2MidSl,
        m![Intermediate % 288],
        m![Hidden % 160],
        2,
        3,
    >(device, &x, w1_c, w1_s);
    let w3_c = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E2Cl, E2UpSl, m![1 # 2, Intermediate % 288, Hidden % 160]>,
        _,
    >(
        view::tile::<m![GateUp], 1, m![GateUp = 1 # 2, Codes46080], _>(w.w13_codes.view(), 1),
    );
    let w3_s =
        view::relabel::<
            DmTensorView<
                '_,
                f8e5m2,
                C,
                E2Cl,
                E2UpSl,
                m![1 # 3, Intermediate % 288, (Hidden % 160) / 32],
            >,
            _,
        >(view::tile::<m![Three], 1, m![Three = 1 # 3, Scales1440], _>(w.scales.view(), 1));
    let up = stream_mxfp4_f8_padded::<
        C,
        E2Cl,
        E2UpSl,
        E2MidSl,
        m![Intermediate % 288],
        m![Hidden % 160],
        2,
        3,
    >(device, &x, w3_c, w3_s);
    let g_h = view::relabel::<
        DmTensorView<'_, bf16, C, E2Cl, E2MidSl, m![Eight / 4, { HalfMid }]>,
        _,
    >(gate.view());
    let u_h = view::relabel::<
        DmTensorView<'_, bf16, C, E2Cl, E2MidSl, m![Eight / 4, { HalfMid }]>,
        _,
    >(up.view());
    let s_h = view::relabel::<
        DmTensorView<'_, bf16, C, E2Cl, E2MidSl, m![Eight / 4, { HalfMid }]>,
        _,
    >(w.weight_dm.view());
    let mut mid_h: DmTensor<bf16, C, E2Cl, E2MidSl, m![Eight / 4, { HalfMid }]> = dm();
    for half in 0..2usize {
        let gt = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfMid }], _>(
            g_h.clone(),
            half,
        );
        let ut = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfMid }], _>(
            u_h.clone(),
            half,
        );
        let st = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 # 2, { HalfMid }], _>(
            s_h.clone(),
            half,
        );
        let g_clamped: DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid> = map(
            device,
            Map::<DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid>, Own<HalfMid>>::on(move |v| {
                v.min(upper)
            }),
            gt,
        );
        let g_silu: DmTensor<f32, C, E2Cl, E2MidSl, HalfMid> = map(
            device,
            Map::<DmTensor<f32, C, E2Cl, E2MidSl, HalfMid>>::on(|v| v.stash().sigmoid().mul(Stash)),
            g_clamped.view(),
        );
        let u_clamped: DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid> = map(
            device,
            Map::<DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid>, Own<HalfMid>>::on(move |v| {
                v.max(lower).min(upper)
            }),
            ut,
        );
        let u_vrf = contramap::<
            VrfTensor<f32, C, E2Cl, E2MidSl, HalfMid>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ HalfMid } / 8], m![{ HalfMid } % 8]>,
            _,
        >(device, u_clamped.view());
        let prod: DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid>>::on(|g, u| g.mul(u)),
            (g_silu.view(), &u_vrf),
        );
        let s_vrf = contramap::<
            VrfTensor<f32, C, E2Cl, E2MidSl, HalfMid>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ HalfMid } / 8], m![{ HalfMid } % 8]>,
            _,
        >(device, st);
        let out_tile = view::tile::<m![Eight / 4], 1, m![Eight / 4 = 1 #{!} 2, { HalfMid }], _>(
            mid_h.view_mut(),
            half,
        );
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, C, E2Cl, E2MidSl, HalfMid>>::on(|m, s| m.mul(s)),
            (prod.view(), &s_vrf, out_tile),
        );
    }
    // 3.96 us TDMA mid_k bounce beats 256-slice Switch (38-40 us on Sub) by 10x.
    let mut mid_k: HbmTensor<bf16, C, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]> =
        hbm();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            view::relabel::<
                DmTensorView<'_, bf16, C, E2Cl, E2MidSl, m![Eight, Intermediate % 288]>,
                _,
            >(mid_h.view()),
            mid_k.view_mut(),
        ),
    );
    let mid_staged = contramap::<
        DmTensor<bf16, C, E2Cl, E2DownSl, m![Eight, Intermediate % 288]>,
        { Transport::Tdma },
        (),
        _,
    >(device, mid_k.view());
    let mid_act = contramap::<
        TrfTensor<bf16, C, E2Cl, E2DownSl, EightRows, m![1, Intermediate % 288]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<'_, bf16, C, E2Cl, E2DownSl, m![Eight, 1, Intermediate % 288]>,
            _,
        >(mid_staged.view()),
    );
    // Overlap next.w2 + 1B f8e5m2 next.scales + next.x + next.weight behind cur.w2 + add_e2_acc!
    let next_w = next_w13.zip(next).map(|(w13_codes, (e, nx, nw))| {
        let w2_codes = contramap::<
            DmTensor<f4e2m1, C, E2Cl, m![Slices256], m![Codes46080]>,
            { Transport::Tdma },
            (),
            _,
        >(device, e.w2_codes.view());
        let scales = contramap::<
            DmTensor<f8e5m2, C, E2Cl, m![Slices256], m![Three, Scales1440]>,
            { Transport::Tdma },
            (),
            _,
        >(device, e.scales.view());
        let x_dm = contramap::<
            DmTensor<bf16, C, E2Cl, E2UpSl, m![Eight, Hidden % 160]>,
            { Transport::Tdma },
            (),
            _,
        >(device, nx.view());
        let weight_dm = contramap::<
            DmTensor<bf16, C, E2Cl, E2MidSl, m![Eight, Intermediate % 288]>,
            { Transport::Tdma },
            (),
            _,
        >(device, nw.view());
        StagedE2Pair {
            w13_codes,
            w2_codes,
            scales,
            x_dm,
            weight_dm,
        }
    });
    let w2_c = view::relabel::<
        DmTensorView<'_, f4e2m1, C, E2Cl, E2DownSl, m![1 # 1, Hidden % 160, Intermediate % 288]>,
        _,
    >(w.w2_codes.view());
    let w2_s =
        view::relabel::<
            DmTensorView<
                '_,
                f8e5m2,
                C,
                E2Cl,
                E2DownSl,
                m![1 # 3, Hidden % 160, (Intermediate % 288) / 32],
            >,
            _,
        >(view::tile::<m![Three], 1, m![Three = 1 # 3, Scales1440], _>(w.scales.view(), 2));
    let out = stream_mxfp4_f8_padded::<
        C,
        E2Cl,
        E2DownSl,
        E2DownOutSl,
        m![Hidden % 160],
        m![Intermediate % 288],
        1,
        3,
    >(device, &mid_act, w2_c, w2_s);
    (out, next_w)
}

#[inline]
fn store_group_out<C: M>(
    device: &mut Device,
    src: &DmTensor<bf16, C, WoACl, WoAOutSl, m![Eight, OutputRank % 32]>,
    dst: &mut HbmTensor<bf16, C, m![Eight, Groups8, OutputRank]>,
    group: usize,
) {
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            src.view(),
            view::relabel::<
                HbmTensorViewMut<
                    '_,
                    bf16,
                    C,
                    m![
                        Eight,
                        Groups8 = 1 #{!} Groups8,
                        OutputRank / 32 / 16,
                        OutputRank / 32 % 16,
                        OutputRank % 32
                    ],
                >,
                _,
            >(view::tile::<
                m![Groups8],
                1,
                m![Eight, Groups8 = 1 #{!} Groups8, OutputRank],
                _,
            >(dst.view_mut(), group)),
        ),
    );
}
