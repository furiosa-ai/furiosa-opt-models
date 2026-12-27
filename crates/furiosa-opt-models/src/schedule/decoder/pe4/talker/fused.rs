//! Single-pass 8 KB VRF fused residual (`SingleDenseHalfResidual`) and SwiGLU
//! (`SingleDenseSwiGlu`) GEMM blocks for the 4-PE Talker.

use super::super::common::*;
use super::{
    Blk64, EighthOf, GateUpSplit, MlpThirds, OutHalves, RowTiles32, TalkHalfHidden, TalkHidden,
    TalkInter, TalkMlpThird, Wave8, WaveBounds, Waves4,
};
use crate::load::{Context, LoadError};
use crate::models::decoder::attention::qwen3_tts::pe4::ops::{SixteenthOf, Tiles32};
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

pub(super) type HalfResWeightDm32<In> = Dm1<
    bf16,
    m![TalkHalfHidden / 512, TalkHalfHidden % 512 / 64, In / ({ SixteenthOf<In> })],
    m![TalkHalfHidden % 64, In % ({ SixteenthOf<In> })],
>;

/// 1-cluster 2-half residual projection `Blk64<R, In> + Blk64<R, 2048> -> Blk64<R, 2048>`
/// (`o_proj: In=2048` and `down_proj: In=6144`): each half computes `16` blocks of `64` x `16`
/// input parts of `In / 16` (`256` slices), `Broadcast1(8, 16)` (`InnerTime = 64`), single-pass
/// `8 KB` `res_vrf` fused residual add (`32 * 64 = 2048` FP32 — zero row split), `4 KB` linear
/// stores, pipelining half 0 -> half 1 -> `prefetch_next`.
#[derive(DeviceSend)]
pub struct SingleDenseHalfResidual<In: AxisName> {
    pub weight0: HbmTensor<
        bf16,
        Chip,
        m![
            TalkHalfHidden / 64,
            In / ({ SixteenthOf<In> }),
            TalkHalfHidden % 64,
            In % ({ SixteenthOf<In> })
        ],
    >,
    pub weight1: Hbm1<
        bf16,
        m![
            TalkHalfHidden / 64,
            In / ({ SixteenthOf<In> }),
            TalkHalfHidden % 64,
            In % ({ SixteenthOf<In> })
        ],
    >,
}

impl<In: AxisName> SingleDenseHalfResidual<In> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(In::SIZE.is_multiple_of(1024) && 64 * (In::SIZE / 16) <= 32768);
        };
        let pack_half = |cx: &mut Context<'_>, base: usize| -> Result<_, LoadError> {
            let packed = pack_weight_4d(
                TalkHalfHidden::SIZE / 64,
                16,
                64,
                In::SIZE / 16,
                base,
                &coeff,
            );
            hbm_load!(
                cx,
                bf16,
                m![
                    TalkHalfHidden / 64,
                    In / ({ SixteenthOf<In> }),
                    TalkHalfHidden % 64,
                    In % ({ SixteenthOf<In> })
                ],
                packed
            )
        };
        Ok(Self {
            weight0: pack_half(cx, 0)?,
            weight1: pack_half(cx, TalkHalfHidden::SIZE)?,
        })
    }

    pub(super) fn stage_weight0(&self, device: &mut Device) -> HalfResWeightDm32<In> {
        self.weight0.to_dm(&mut device.tdma)
    }

    pub(super) fn stage_weight1(&self, device: &mut Device) -> HalfResWeightDm32<In> {
        self.weight1.to_dm(&mut device.tdma)
    }

    pub(super) fn run_halves_impl<
        R: RowTiles32,
        const TILE0_DYNAMIC: bool,
        const LAST_DYNAMIC: bool,
        const PRELOAD_RES1: bool,
        N0,
        N1,
    >(
        &self,
        device: &mut Device,
        w0_dm: HalfResWeightDm32<In>,
        (input, residual): (&Hbm1<bf16, Blk64<R, In>>, &Hbm1<bf16, Blk64<R, TalkHidden>>),
        waves: WaveBounds,
        before_half0: impl FnOnce(&mut Device) -> (HalfResWeightDm32<In>, N0),
        before_half1: impl FnOnce(&mut Device) -> N1,
    ) -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N0, N1) {
        let (tile0_waves, last_waves) = (waves.tile0, waves.last);
        type Sl<In> =
            m![TalkHalfHidden / 512, TalkHalfHidden % 512 / 64, In / ({ SixteenthOf<In> })];
        type SrcSlW<In> = m![TalkHalfHidden / 512, Wave8, In / ({ SixteenthOf<In> })];
        type Red = m![TalkHalfHidden / 64, 1 # 16];

        // SAFETY: `OutHalves * (TalkHalfHidden / 64) == TalkHidden / 64`, `Tile32 == Waves4 * Wave8`.
        let res_halves: HbmV1<
            '_,
            bf16,
            m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        > = unsafe { residual.view().reshape() };
        let mut out_halves: Hbm1<
            bf16,
            m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
        > = HbmTensor::new();

        macro_rules! load_trf {
            ($w_dm:expr) => {{
                let w_dm = $w_dm;
                let w_trf: Trf1<
                    bf16, Sl<In>, m![TalkHalfHidden % 8],
                    m![TalkHalfHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, In % 16 # 16],
                > = sub_trf!(
                    device, w_dm.view(),
                    m![TalkHalfHidden % 8, TalkHalfHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16], m![In % 16]
                    => m![TalkHalfHidden % 8, TalkHalfHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16], m![In % 16 # 16]
                );
                drop(w_dm);
                w_trf
            }};
        }

        macro_rules! res_mma {
            ($device:expr, $w_trf:expr, $x_in:expr, $r_in:expr, [$($w:tt)*], $commit:ident($($dst:expr)?)) => {{
                let res_vrf: Vrf1<f32, Red, m![$($w)* Wave8, TalkHalfHidden % 64]> =
                    sub_vrf!(cast $device, $r_in, m![$($w)* Wave8, TalkHalfHidden % 64 / 16], m![TalkHalfHidden % 16] => m![$($w)* Wave8, TalkHalfHidden % 64 / 8], m![TalkHalfHidden % 8]);
                pe4_mma!(
                    $device, $x_in, $w_trf,
                    fetch: [m![$($w)* In % ({ SixteenthOf<In> }) / 64, In % 64 / 16], m![In % 16]],
                    switch: [Sl<In>, m![$($w)* In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8], 8, 16],
                    collect: [m![In % 16 # 16]],
                    outer: [m![$($w)* In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8, TalkHalfHidden % 64 / 8]],
                    time: [m![$($w)* Wave8, TalkHalfHidden % 64 / 8]],
                    lane: [m![TalkHalfHidden % 8]],
                    red: [Red]
                )
                .vector_narrow_split::<m![$($w)* Wave8, TalkHalfHidden % 64 / 4], m![TalkHalfHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                .vector_widen_concat::<m![$($w)* Wave8, TalkHalfHidden % 64 / 8], m![TalkHalfHidden % 8]>()
                .vector_final().cast::<bf16, m![TalkHalfHidden % 8 # 16]>().commit_trim::<m![TalkHalfHidden % 8]>().$commit($($dst)?)
            }};
        }

        macro_rules! run_res_tile {
                (@one $device:expr, $w_trf:expr, $x_all:expr, $res_all:expr, $half:expr, $out_halves:expr, $tile:expr, full) => {{
                    let x_t = tile32!(ro $x_all.view(), R, $tile, In % ({ SixteenthOf<In> }) / 64, Waves4, In % 64);
                    let r_t = tile32!(ro $res_all.view(), R, $tile, Waves4, Wave8, TalkHalfHidden % 64);
                    let out_dm: Dm1<bf16, Red, m![Waves4, Wave8, TalkHalfHidden % 64]> =
                        res_mma!($device, $w_trf, x_t, r_t, [Waves4,], commit());
                    let dst = tile32!(mut $out_halves.view_mut(), R, $tile, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64)
                        .tile::<m![OutHalves], 1, m![{ Tiles32<R> } = 1 #{!} ({ Tiles32<R> }), OutHalves = 1 #{!} 2, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64]>($half);
                    out_dm.view().to_hbm_view(&mut $device.tdma, dst);
                }};
                (@sub $device:expr, $w_trf:expr, $x_all:expr, $res_all:expr, $half:expr, $out_halves:expr, $tile:expr, $w:tt, [$($ax:tt)*], $is_w1:tt) => {{
                    let x_w = tile32_w!(ro $x_all.view(), R, $tile, $w, [In % ({ SixteenthOf<In> }) / 64,], [In % 64]);
                    let r_w = tile32_w!(ro $res_all.view(), R, $tile, $w, [], [Wave8, TalkHalfHidden % 64]);
                    let dst = tile32!(mut $out_halves.view_mut(), R, $tile, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64)
                        .tile::<m![OutHalves], 1, m![{ Tiles32<R> } = 1 #{!} ({ Tiles32<R> }), OutHalves = 1 #{!} 2, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64]>($half)
                        .tile::<m![Waves4], $w, m![{ Tiles32<R> } = 1 #{!} ({ Tiles32<R> }), OutHalves = 1 #{!} 2, TalkHalfHidden / 64, Waves4 = $w #{!} 4, Wave8, TalkHalfHidden % 64]>(0);
                    run_res_tile!(@emit $device, $w_trf, x_w, r_w, dst, $w, [$($ax)*], $is_w1);
                }};
                (@emit $device:expr, $w_trf:expr, $x_w:expr, $r_w:expr, $dst:expr, 1, [], w1) => {
                    let out_dm: Dm1<bf16, Red, m![Wave8, TalkHalfHidden % 64]> =
                        res_mma!($device, $w_trf, $x_w, $r_w, [], commit());
                    out_dm.view().to_hbm_view(&mut $device.tdma, $dst);
                };
                (@emit $device:expr, $w_trf:expr, $x_w:expr, $r_w:expr, $dst:expr, $w:literal, [$($ax:tt)*], wn) => {
                    let mut out_dm: Dm1<bf16, Red, m![Waves4, Wave8, TalkHalfHidden % 64]> = DmTensor::new();
                    res_mma!(
                        $device, $w_trf, $x_w, $r_w, [$($ax)*],
                        commit_view(out_dm.view_mut().tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8, TalkHalfHidden % 64]>(0))
                    );
                    out_dm.view().tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8, TalkHalfHidden % 64]>(0)
                        .to_hbm_view(&mut $device.tdma, $dst);
                };
                ($device:expr, $w_trf:expr, $x_all:expr, $res_all:expr, $half:expr, $out_halves:expr, $tile:expr, full) => { run_res_tile!(@one $device, $w_trf, $x_all, $res_all, $half, $out_halves, $tile, full) };
                ($device:expr, $w_trf:expr, $x_all:expr, $res_all:expr, $half:expr, $out_halves:expr, $tile:expr, w1) => { run_res_tile!(@sub $device, $w_trf, $x_all, $res_all, $half, $out_halves, $tile, 1, [], w1) };
                ($device:expr, $w_trf:expr, $x_all:expr, $res_all:expr, $half:expr, $out_halves:expr, $tile:expr, $w:literal) => { run_res_tile!(@sub $device, $w_trf, $x_all, $res_all, $half, $out_halves, $tile, $w, [Waves4 = $w,], wn) };
            }

        macro_rules! run_half {
            ($w_trf:expr, $x_all:expr, $res_all:expr, $half:expr) => {{
                dispatch_row_tiles!(
                    R,
                    TILE0_DYNAMIC,
                    LAST_DYNAMIC,
                    tile0_waves,
                    last_waves,
                    (|tile| run_res_tile!(
                        device, &$w_trf, &$x_all, &$res_all, $half, out_halves, tile, full
                    )),
                    (|tile, waves| waves_1234!(
                        waves,
                        run_res_tile!(
                            device, &$w_trf, &$x_all, &$res_all, $half, out_halves, tile, w1
                        ),
                        run_res_tile!(
                            device, &$w_trf, &$x_all, &$res_all, $half, out_halves, tile, 2
                        ),
                        run_res_tile!(
                            device, &$w_trf, &$x_all, &$res_all, $half, out_halves, tile, 3
                        ),
                        run_res_tile!(
                            device, &$w_trf, &$x_all, &$res_all, $half, out_halves, tile, full
                        )
                    ))
                );
            }};
        }

        let load_res = |device: &mut Device,
                        half: usize|
         -> Dm1<
            bf16,
            Red,
            m![{ Tiles32<R> }, Waves4, Wave8, TalkHalfHidden % 64],
        > {
            let r_view = res_halves.tile::<m![OutHalves], 1, m![
                { Tiles32<R> }, OutHalves = 1 # 2, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64
            ]>(half);
            talk_load_tile0_or_all!(
                device, r_view, tile0_waves, R, TILE0_DYNAMIC, LAST_DYNAMIC,
                dm_sl: Red,
                src_pre: [OutHalves = 1 # 2, TalkHalfHidden / 64], src_post: [Wave8, TalkHalfHidden % 64],
                dst_pre: [], dst_post: [Wave8, TalkHalfHidden % 64]
            )
        };

        let w0_trf = load_trf!(w0_dm);
        // SAFETY: `Tile32 == Waves4 * Wave8`.
        let x_view: HbmV1<'_, bf16, m![{ Tiles32<R> }, In / 64, Waves4, Wave8, In % 64]> =
            unsafe { input.view().reshape() };
        let x_all: Dm1<
            bf16,
            SrcSlW<In>,
            m![{ Tiles32<R> }, In % ({ SixteenthOf<In> }) / 64, Waves4, In % 64],
        > = talk_load_tile0_or_all!(
            device, x_view, tile0_waves, R, TILE0_DYNAMIC, LAST_DYNAMIC,
            dm_sl: SrcSlW<In>,
            src_pre: [In / 64], src_post: [Wave8, In % 64],
            dst_pre: [In % ({ SixteenthOf<In> }) / 64,], dst_post: [In % 64]
        );
        let res0_all = load_res(device, 0);
        let (n0, n1) = if const { PRELOAD_RES1 } {
            let res1_all = load_res(device, 1);
            let (w1_dm, n0) = before_half0(device);
            run_half!(w0_trf, x_all, res0_all, 0);
            drop(w0_trf);
            drop(res0_all);
            let w1_trf = load_trf!(w1_dm);
            let n1 = before_half1(device);
            run_half!(w1_trf, x_all, res1_all, 1);
            (n0, n1)
        } else {
            let (w1_dm, n0) = before_half0(device);
            run_half!(w0_trf, x_all, res0_all, 0);
            drop(w0_trf);
            drop(res0_all);
            let w1_trf = load_trf!(w1_dm);
            let res1_all = load_res(device, 1);
            let n1 = before_half1(device);
            run_half!(w1_trf, x_all, res1_all, 1);
            (n0, n1)
        };

        // SAFETY: inverse of `OutHalves * (TalkHalfHidden / 64) == TalkHidden / 64`, `Waves4 * Wave8 == Tile32`.
        let out: Hbm1<bf16, Blk64<R, TalkHidden>> = unsafe { out_halves.reshape() };
        (out, n0, n1)
    }
}

pub(super) type SwiGluWeightDm32 = Dm1<
    bf16,
    m![TalkMlpThird / 256, TalkMlpThird % 256 / 64, TalkHidden / ({ EighthOf<TalkHidden> })],
    m![GateUpSplit, TalkMlpThird % 64, TalkHidden % ({ EighthOf<TalkHidden> })],
>;

/// 1-cluster fused Gate+Up+SwiGLU for one third of Talker MLP (`2048 -> 2 * 2048 -> 2048`):
/// `32` blocks of `64` gate + `64` up x `8` input parts of `256` (`TRF = 32768 bf16 = 64 KB`),
/// `Broadcast1(4, 8)` (`InnerTime = 4 * 2 * 8 = 64`), single-pass `8 KB` `up_vrf` SwiGLU (zero
/// loop), `4 KB` contiguous `act_3d` stores.
#[derive(DeviceSend)]
pub struct SingleDenseSwiGlu {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            TalkMlpThird / 64,
            TalkHidden / ({ EighthOf<TalkHidden> }),
            GateUpSplit,
            TalkMlpThird % 64,
            TalkHidden % ({ EighthOf<TalkHidden> })
        ],
    >,
}

impl SingleDenseSwiGlu {
    pub fn pack(
        cx: &mut Context<'_>,
        gate_coeff: impl Fn(usize, usize) -> f32,
        up_coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        let part = TalkHidden::SIZE / 8;
        let blocks = TalkMlpThird::SIZE / 64;
        let mut packed = Vec::with_capacity(2 * TalkMlpThird::SIZE * TalkHidden::SIZE);
        for b in 0..blocks {
            for ch in 0..8 {
                for side in 0..2 {
                    for w in 0..64 {
                        let out = b * 64 + w;
                        for p in 0..part {
                            let v = if side == 0 {
                                gate_coeff(out, ch * part + p)
                            } else {
                                up_coeff(out, ch * part + p)
                            };
                            packed.push(bf16::from_f32(v));
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: hbm_load!(
                cx,
                bf16,
                m![
                    TalkMlpThird / 64,
                    TalkHidden / ({ EighthOf<TalkHidden> }),
                    GateUpSplit,
                    TalkMlpThird % 64,
                    TalkHidden % ({ EighthOf<TalkHidden> })
                ],
                packed
            )?,
        })
    }

    pub(super) fn stage_weight(&self, device: &mut Device) -> SwiGluWeightDm32 {
        self.weight.to_dm(&mut device.tdma)
    }

    pub(super) fn run_thirds_impl<
        R: RowTiles32,
        const TILE0_DYNAMIC: bool,
        const LAST_DYNAMIC: bool,
        N0,
        N1,
        N2,
    >(
        device: &mut Device,
        w0_dm: SwiGluWeightDm32,
        input: &Hbm1<bf16, Blk64<R, TalkHidden>>,
        waves: WaveBounds,
        before_third0: impl FnOnce(&mut Device) -> (SwiGluWeightDm32, N0),
        before_third1: impl FnOnce(&mut Device) -> (SwiGluWeightDm32, N1),
        before_third2: impl FnOnce(&mut Device) -> N2,
    ) -> (Hbm1<bf16, Blk64<R, TalkInter>>, N0, N1, N2) {
        let (tile0_waves, last_waves) = (waves.tile0, waves.last);
        type Sl = m![
            TalkMlpThird / 256,
            TalkMlpThird % 256 / 64,
            TalkHidden / ({ EighthOf<TalkHidden> })
        ];
        type SrcSlW = m![TalkMlpThird / 256, Wave8 % 4, TalkHidden / ({ EighthOf<TalkHidden> })];
        type Red = m![TalkMlpThird / 64, 1 # 8];

        let mut out_3d: Hbm1<
            bf16,
            m![{ Tiles32<R> }, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64],
        > = HbmTensor::new();

        macro_rules! load_trf {
            ($w_dm:expr) => {{
                let w_dm = $w_dm;
                let w_trf: Trf1<
                    bf16, Sl, m![TalkMlpThird % 8],
                    m![GateUpSplit, TalkMlpThird % 64 / 8, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16, TalkHidden % 16 # 16],
                > = sub_trf!(
                    device, w_dm.view(),
                    m![TalkMlpThird % 8, GateUpSplit, TalkMlpThird % 64 / 8, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16], m![TalkHidden % 16]
                    => m![TalkMlpThird % 8, GateUpSplit, TalkMlpThird % 64 / 8, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16], m![TalkHidden % 16 # 16]
                );
                drop(w_dm);
                w_trf
            }};
        }

        // `vector_silu()` stashes the narrowed stream in VRF (`vrf_cache`), so `up_vrf` +
        // `vrf_cache` fits 8 KB/slice up to 16 rows (`Waves4 = 2`: `4 KB + 4 KB = 8 KB`).
        macro_rules! swiglu_act {
                    ($device:expr, $sum_view:expr, tile_pre: [$($tp:tt)*], w: [$($w:tt)*], $commit:ident($($dst:expr)?)) => {{
                        let up_vrf: Vrf1<f32, Red, m![$($w)* Wave8 / 4, Wave8 % 4, TalkMlpThird % 64]> =
                            sub_vrf!($device, $sum_view.tile::< m![GateUpSplit], 1, m![$($tp)* Wave8 / 4, Wave8 % 4, GateUpSplit = 1 # 2, TalkMlpThird % 64], >(1), m![$($w)* Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8], m![TalkMlpThird % 8]);
                        vec_main!($device, $sum_view.tile::< m![GateUpSplit], 1, m![$($tp)* Wave8 / 4, Wave8 % 4, GateUpSplit = 1 # 2, TalkMlpThird % 64], >(0), m![$($w)* Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8], m![TalkMlpThird % 8], TagMode::Zero, .vector_narrow_split::<m![$($w)* Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 4], m![TalkMlpThird % 4]>(), .vector_silu(), .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf), .vector_widen_concat::<m![$($w)* Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8], m![TalkMlpThird % 8]>())
                            .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
                            .commit_trim::<m![TalkMlpThird % 8]>()
                            .$commit($($dst)?)
                    }};
                }

        macro_rules! swiglu_slice {
                    ($device:expr, $sum_dm:expr, $out_dm:expr, $w_cnt:literal, $wave_off:expr, [$($w:tt)*]) => {{
                        let sum_p = $sum_dm.view().tile::<
                            m![Waves4],
                            $w_cnt,
                            m![Waves4 = $w_cnt # 4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64],
                        >($wave_off);
                        swiglu_act!(
                            $device, sum_p, tile_pre: [Waves4 = $w_cnt # 4,], w: [$($w)*],
                            commit_view($out_dm.view_mut().tile::<
                                m![Waves4],
                                $w_cnt,
                                m![Waves4 = $w_cnt #{!} 4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                            >($wave_off))
                        );
                    }};
                }

        macro_rules! swiglu_mma {
            ($device:expr, $w_trf:expr, $x_in:expr, [$($w:tt)*]) => {
                pe4_mma!(
                    $device, $x_in, $w_trf,
                    fetch: [m![$($w)* Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16], m![TalkHidden % 16]],
                    switch: [Sl, m![$($w)* Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16, Wave8 % 4], 4, 8],
                    collect: [m![TalkHidden % 16 # 16]],
                    outer: [m![$($w)* Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8]],
                    time: [m![$($w)* Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8]],
                    lane: [m![TalkMlpThird % 8]],
                    red: [Red]
                )
                .vector_final().commit_trim::<m![TalkMlpThird % 8]>()
            };
        }

        macro_rules! run_sw_tile {
                (@one $device:expr, $w_trf:expr, $x_all:expr, $third:expr, $out_3d:expr, $tile:expr, full) => {{
                    let x_t = tile32!(ro $x_all.view(), R, $tile, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64);
                    let sum_dm: Dm1<f32, Red, m![Waves4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64]> =
                        swiglu_mma!($device, $w_trf, x_t, [Waves4,]).commit();
                    let mut out_dm: Dm1<bf16, Red, m![Waves4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64]> = DmTensor::new();
                    swiglu_slice!($device, sum_dm, out_dm, 2, 0, [Waves4 = 2,]);
                    swiglu_slice!($device, sum_dm, out_dm, 2, 2, [Waves4 = 2,]);
                    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                    let out_dm_w: Dm1<bf16, Red, m![Waves4, Wave8, TalkMlpThird % 64]> = unsafe { out_dm.reshape() };
                    let dst = tile32!(mut $out_3d.view_mut(), R, $tile, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64)
                        .tile::<m![MlpThirds], 1, m![{ Tiles32<R> } = 1 #{!} ({ Tiles32<R> }), MlpThirds = 1 #{!} 3, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64]>($third);
                    out_dm_w.view().to_hbm_view(&mut $device.tdma, dst);
                }};
                (@sub $device:expr, $w_trf:expr, $x_all:expr, $third:expr, $out_3d:expr, $tile:expr, $w:tt, $mode:tt) => {{
                    let x_w = tile32_w!(ro $x_all.view(), R, $tile, $w, [TalkHidden % ({ EighthOf<TalkHidden> }) / 64,], [Wave8 / 4, TalkHidden % 64]);
                    let dst = tile32!(mut $out_3d.view_mut(), R, $tile, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64)
                        .tile::<m![MlpThirds], 1, m![{ Tiles32<R> } = 1 #{!} ({ Tiles32<R> }), MlpThirds = 1 #{!} 3, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64]>($third)
                        .tile::<m![Waves4], $w, m![{ Tiles32<R> } = 1 #{!} ({ Tiles32<R> }), MlpThirds = 1 #{!} 3, TalkMlpThird / 64, Waves4 = $w #{!} 4, Wave8, TalkMlpThird % 64]>(0);
                    run_sw_tile!(@emit $device, $w_trf, x_w, dst, $w, $mode);
                }};
                (@emit $device:expr, $w_trf:expr, $x_w:expr, $dst:expr, 1, w1) => {
                    let sum_dm: Dm1<f32, Red, m![Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64]> =
                        swiglu_mma!($device, $w_trf, $x_w, []).commit();
                    let out_dm: Dm1<bf16, Red, m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64]> =
                        swiglu_act!($device, sum_dm.view(), tile_pre: [], w: [], commit());
                    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                    let out_dm_8: Dm1<bf16, Red, m![Wave8, TalkMlpThird % 64]> = unsafe { out_dm.reshape() };
                    out_dm_8.view().to_hbm_view(&mut $device.tdma, $dst);
                };
                (@emit $device:expr, $w_trf:expr, $x_w:expr, $dst:expr, $w:literal, $has_third:literal) => {
                    let mut sum_dm: Dm1<f32, Red, m![Waves4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64]> = DmTensor::new();
                    swiglu_mma!($device, $w_trf, $x_w, [Waves4 = $w,]).commit_view(
                        sum_dm.view_mut().tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64]>(0),
                    );
                    let mut out_dm: Dm1<bf16, Red, m![Waves4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64]> = DmTensor::new();
                    swiglu_slice!($device, sum_dm, out_dm, 2, 0, [Waves4 = 2,]);
                    if $has_third {
                        swiglu_slice!($device, sum_dm, out_dm, 1, 2, []);
                    }
                    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                    let out_dm_w: Dm1<bf16, Red, m![Waves4, Wave8, TalkMlpThird % 64]> = unsafe { out_dm.reshape() };
                    out_dm_w.view().tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8, TalkMlpThird % 64]>(0)
                        .to_hbm_view(&mut $device.tdma, $dst);
                };
                ($device:expr, $w_trf:expr, $x_all:expr, $third:expr, $out_3d:expr, $tile:expr, full) => { run_sw_tile!(@one $device, $w_trf, $x_all, $third, $out_3d, $tile, full) };
                ($device:expr, $w_trf:expr, $x_all:expr, $third:expr, $out_3d:expr, $tile:expr, w1) => { run_sw_tile!(@sub $device, $w_trf, $x_all, $third, $out_3d, $tile, 1, w1) };
                ($device:expr, $w_trf:expr, $x_all:expr, $third:expr, $out_3d:expr, $tile:expr, $w:literal, $has_third:literal) => { run_sw_tile!(@sub $device, $w_trf, $x_all, $third, $out_3d, $tile, $w, $has_third) };
            }

        macro_rules! run_third {
            ($w_trf:expr, $x_all:expr, $third:expr) => {{
                dispatch_row_tiles!(
                    R,
                    TILE0_DYNAMIC,
                    LAST_DYNAMIC,
                    tile0_waves,
                    last_waves,
                    (|tile| run_sw_tile!(device, &$w_trf, &$x_all, $third, out_3d, tile, full)),
                    (|tile, waves| waves_1234!(
                        waves,
                        run_sw_tile!(device, &$w_trf, &$x_all, $third, out_3d, tile, w1),
                        run_sw_tile!(device, &$w_trf, &$x_all, $third, out_3d, tile, 2, false),
                        run_sw_tile!(device, &$w_trf, &$x_all, $third, out_3d, tile, 3, true),
                        run_sw_tile!(device, &$w_trf, &$x_all, $third, out_3d, tile, full)
                    ))
                );
            }};
        }

        let w0_trf = load_trf!(w0_dm);
        // SAFETY: `Tile32 == Waves4 * Wave8`.
        let x_view: HbmV1<
            '_,
            bf16,
            m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        > = unsafe { input.view().reshape() };
        let x_all: Dm1<
            bf16,
            SrcSlW,
            m![{ Tiles32<R> }, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64],
        > = talk_load_tile0_or_all!(
            device, x_view, tile0_waves, R, TILE0_DYNAMIC, LAST_DYNAMIC,
            dm_sl: SrcSlW,
            src_pre: [TalkHidden / 64], src_post: [Wave8, TalkHidden % 64],
            dst_pre: [TalkHidden % ({ EighthOf<TalkHidden> }) / 64,], dst_post: [Wave8 / 4, TalkHidden % 64]
        );
        let (w1_dm, n0) = before_third0(device);
        run_third!(w0_trf, x_all, 0);
        drop(w0_trf);

        let w1_trf = load_trf!(w1_dm);
        let (w2_dm, n1) = before_third1(device);
        run_third!(w1_trf, x_all, 1);
        drop(w1_trf);

        let w2_trf = load_trf!(w2_dm);
        let n2 = before_third2(device);
        run_third!(w2_trf, x_all, 2);

        // SAFETY: `MlpThirds * (TalkMlpThird / 64) == TalkInter / 64`, `Waves4 * Wave8 == Tile32`.
        let out: Hbm1<bf16, Blk64<R, TalkInter>> = unsafe { out_3d.reshape() };
        (out, n0, n1, n2)
    }
}
