//! 1-cluster BF16 QKV and Codec LM-head GEMM projections for the 4-PE Talker.

use super::super::common::*;
use super::{Blk64, Blk128, EighthOf, RowTiles32, TalkBatch32, TalkHidden, Wave8, Waves4};
use crate::load::{Context, LoadError};
use crate::models::decoder::attention::qwen3_tts::Talked;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::Tiles32;
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

pub(super) type QkvWeightDm32<In, Out> = Dm1<
    bf16,
    m![Out / 512, Out % 512 / 128, In / ({ EighthOf<In> })],
    m![Out % 128, In % ({ EighthOf<In> })],
>;

/// 1-cluster dense projection `Blk64<R, In(2048)> -> Blk128<R, Out(4096)>`:
/// `32` output blocks of `128` x `8` input parts of `256` (`TRF = 32768 bf16 = 64 KB`),
/// `Broadcast1(4, 8)` (`InnerTime = 4 * 16 = 64`), 1x weight HBM traffic, 1-pass `1/2/3/4`-wave
/// execution on tile `0` and `R::LAST_TILE`.
#[derive(DeviceSend)]
pub struct SingleDenseQkv<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![Out / 128, In / ({ EighthOf<In> }), Out % 128, In % ({ EighthOf<In> })],
    >,
}

impl<In: AxisName, Out: AxisName> SingleDenseQkv<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(Out::SIZE == 4096, "SingleDenseQkv requires Out == 4096");
            assert!(In::SIZE.is_multiple_of(512) && 128 * (In::SIZE / 8) <= 32768);
        };
        let packed = pack_weight_4d(Out::SIZE / 128, 8, 128, In::SIZE / 8, 0, coeff);
        Ok(Self {
            weight: hbm_load!(
                cx,
                bf16,
                m![Out / 128, In / ({ EighthOf<In> }), Out % 128, In % ({ EighthOf<In> })],
                packed
            )?,
        })
    }

    pub(super) fn stage_weight(&self, device: &mut Device) -> QkvWeightDm32<In, Out> {
        self.weight.to_dm(&mut device.tdma)
    }

    pub(super) fn run_staged_impl<
        R: RowTiles32,
        const TILE0_DYNAMIC: bool,
        const LAST_DYNAMIC: bool,
        N,
    >(
        &self,
        device: &mut Device,
        w_dm: QkvWeightDm32<In, Out>,
        input: &Hbm1<bf16, Blk64<R, In>>,
        tile0_waves: usize,
        last_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hbm1<bf16, Blk128<R, Out>>, N) {
        type Sl<In, Out> = m![Out / 512, Out % 512 / 128, In / ({ EighthOf<In> })];
        type SrcSlW<In, Out> = m![Out / 512, Wave8 % 4, In / ({ EighthOf<In> })];
        type Red<Out> = m![Out / 128, 1 # 8];
        let w_trf: Trf1<
            bf16,
            Sl<In, Out>,
            m![Out % 8],
            m![
                Out % 128 / 8,
                In % ({ EighthOf<In> }) / 64,
                In % 64 / 16,
                In % 16 # 16
            ],
        > = sub_trf!(device, w_dm.view(), m![Out % 8, Out % 128 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16], m![In % 16] => m![Out % 8, Out % 128 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16], m![In % 16 # 16]);
        drop(w_dm);

        // SAFETY: `Tile32 == Waves4 * Wave8`.
        let x_view: HbmV1<'_, bf16, m![{ Tiles32<R> }, In / 64, Waves4, Wave8, In % 64]> =
            unsafe { input.view().reshape() };
        let x_all: Dm1<
            bf16,
            SrcSlW<In, Out>,
            m![{ Tiles32<R> }, In % ({ EighthOf<In> }) / 64, Waves4, Wave8 / 4, In % 64],
        > = talk_load_tile0_or_all!(
            device, x_view, tile0_waves, R, TILE0_DYNAMIC, LAST_DYNAMIC,
            dm_sl: SrcSlW<In, Out>,
            src_pre: [In / 64], src_post: [Wave8, In % 64],
            dst_pre: [In % ({ EighthOf<In> }) / 64,], dst_post: [Wave8 / 4, In % 64]
        );
        let next = prefetch(device);

        let mut out_tiled: Hbm1<bf16, m![{ Tiles32<R> }, Out / 128, Waves4, Wave8, Out % 128]> =
            HbmTensor::new();

        macro_rules! qkv_mma {
            ($device:expr, $x_in:expr, [$($w:tt)*]) => {
                pe4_mma!(
                    $device, $x_in, &w_trf,
                    fetch: [m![$($w)* Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16], m![In % 16]],
                    switch: [Sl<In, Out>, m![$($w)* Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Wave8 % 4], 4, 8],
                    collect: [m![In % 16 # 16]],
                    outer: [m![$($w)* Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Wave8 % 4, Out % 128 / 8]],
                    time: [m![$($w)* Wave8 / 4, Wave8 % 4, Out % 128 / 8]],
                    lane: [m![Out % 8]],
                    red: [Red<Out>]
                )
                .vector_final().cast::<bf16, m![Out % 8 # 16]>().commit_trim::<m![Out % 8]>()
            };
        }

        macro_rules! run_qkv_tile {
            (@one $device:expr, $out_tiled:expr, $tile:expr, full) => {{
                let x_t = tile32!(ro x_all.view(), R, $tile, In % ({ EighthOf<In> }) / 64, Waves4, Wave8 / 4, In % 64);
                let out_dm: Dm1<bf16, Red<Out>, m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128]> =
                    qkv_mma!($device, x_t, [Waves4,]).commit();
                // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                let out_dm_w: Dm1<bf16, Red<Out>, m![Waves4, Wave8, Out % 128]> = unsafe { out_dm.reshape() };
                out_dm_w.view().to_hbm_view(&mut $device.tdma, tile32!(mut $out_tiled.view_mut(), R, $tile, Out / 128, Waves4, Wave8, Out % 128));
            }};
            (@sub $device:expr, $out_tiled:expr, $tile:expr, $w:tt, [$($ax:tt)*], $mode:tt) => {{
                let x_t = tile32_w!(ro x_all.view(), R, $tile, $w, [In % ({ EighthOf<In> }) / 64,], [Wave8 / 4, In % 64]);
                let dst = tile32_w!(mut $out_tiled.view_mut(), R, $tile, $w, [Out / 128,], [Wave8, Out % 128]);
                run_qkv_tile!(@emit $device, x_t, dst, $w, [$($ax)*], $mode);
            }};
            (@emit $device:expr, $x_t:expr, $dst:expr, 1, [], w1) => {
                let out_dm: Dm1<bf16, Red<Out>, m![Wave8 / 4, Wave8 % 4, Out % 128]> =
                    qkv_mma!($device, $x_t, []).commit();
                // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                let out_dm_8: Dm1<bf16, Red<Out>, m![Wave8, Out % 128]> = unsafe { out_dm.reshape() };
                out_dm_8.view().to_hbm_view(&mut $device.tdma, $dst);
            };
            (@emit $device:expr, $x_t:expr, $dst:expr, $w:literal, [$($ax:tt)*], wn) => {
                let mut out_dm: Dm1<bf16, Red<Out>, m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128]> = DmTensor::new();
                qkv_mma!($device, $x_t, [$($ax)*]).commit_view(
                    out_dm.view_mut().tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, Wave8 % 4, Out % 128]>(0),
                );
                // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                let out_dm_w: Dm1<bf16, Red<Out>, m![Waves4, Wave8, Out % 128]> = unsafe { out_dm.reshape() };
                out_dm_w.view().tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8, Out % 128]>(0)
                    .to_hbm_view(&mut $device.tdma, $dst);
            };
            ($device:expr, $out_tiled:expr, $tile:expr, full) => { run_qkv_tile!(@one $device, $out_tiled, $tile, full) };
            ($device:expr, $out_tiled:expr, $tile:expr, w1) => { run_qkv_tile!(@sub $device, $out_tiled, $tile, 1, [], w1) };
            ($device:expr, $out_tiled:expr, $tile:expr, $w:literal) => { run_qkv_tile!(@sub $device, $out_tiled, $tile, $w, [Waves4 = $w,], wn) };
        }

        dispatch_row_tiles!(
            R,
            TILE0_DYNAMIC,
            LAST_DYNAMIC,
            tile0_waves,
            last_waves,
            (|tile| run_qkv_tile!(device, out_tiled, tile, full)),
            (|tile, waves| waves_1234!(
                waves,
                run_qkv_tile!(device, out_tiled, tile, w1),
                run_qkv_tile!(device, out_tiled, tile, 2),
                run_qkv_tile!(device, out_tiled, tile, 3),
                run_qkv_tile!(device, out_tiled, tile, full)
            ))
        );

        // SAFETY: `Waves4 * Wave8 == Tile32`.
        let out: Hbm1<bf16, Blk128<R, Out>> = unsafe { out_tiled.reshape() };
        (out, next)
    }
}

pub(super) type CodecHeadWeightDm32 = Dm1<
    bf16,
    m![Talked / 384, Talked % 384 / 96, TalkHidden / ({ EighthOf<TalkHidden> })],
    m![Talked % 96, TalkHidden % ({ EighthOf<TalkHidden> })],
>;

/// 1-cluster exact-vocab `codec_head` projection `Blk64<TalkBatch32, 2048> -> [32, 3072]`:
/// `32` output blocks of `96` x `8` input parts of `256` (`12 MiB` exact HBM weight vs `16 MiB`
/// padded, `TRF = 48 KB/slice`), `Broadcast1(4, 8)`, 1-pass `1/2/3/4`-wave execution, and direct
/// in-DM transpose to row-major `[TalkBatch32, Talked]` (eliminating intermediate HBM roundtrip).
#[derive(DeviceSend)]
pub struct SingleDenseCodecHead {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Talked / 96,
            TalkHidden / ({ EighthOf<TalkHidden> }),
            Talked % 96,
            TalkHidden % ({ EighthOf<TalkHidden> })
        ],
    >,
    pub bias: Hbm1<f32, m![Talked]>,
}

impl SingleDenseCodecHead {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let packed = pack_weight_4d(Talked::SIZE / 96, 8, 96, TalkHidden::SIZE / 8, 0, coeff);
        let biases: Vec<f32> = (0..Talked::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: hbm_load!(
                cx,
                bf16,
                m![
                    Talked / 96,
                    TalkHidden / ({ EighthOf<TalkHidden> }),
                    Talked % 96,
                    TalkHidden % ({ EighthOf<TalkHidden> })
                ],
                packed
            )?,
            bias: hbm_load!(cx, f32, m![Talked], biases)?,
        })
    }

    pub(super) fn stage_weight(&self, device: &mut Device) -> CodecHeadWeightDm32 {
        self.weight.to_dm(&mut device.tdma)
    }

    pub(super) fn run_staged_waves(
        &self,
        device: &mut Device,
        w_dm: CodecHeadWeightDm32,
        input: &Hbm1<bf16, Blk64<TalkBatch32, TalkHidden>>,
        active_waves: usize,
    ) -> Hbm1<bf16, m![TalkBatch32, Talked]> {
        type Sl = m![Talked / 384, Talked % 384 / 96, TalkHidden / ({ EighthOf<TalkHidden> })];
        type SrcSlW = m![Talked / 384, Wave8 % 4, TalkHidden / ({ EighthOf<TalkHidden> })];
        type Red = m![Talked / 96, 1 # 8];
        type LogitSlicesW = m![Waves4, Wave8 / 4, Talked / 96];

        let w_trf: Trf1<
            bf16,
            Sl,
            m![Talked % 8],
            m![
                Talked % 96 / 8,
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                TalkHidden % 64 / 16,
                TalkHidden % 16 # 16
            ],
        > = sub_trf!(device, w_dm.view(), m![Talked % 8, Talked % 96 / 8, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16], m![TalkHidden % 16] => m![Talked % 8, Talked % 96 / 8, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16], m![TalkHidden % 16 # 16]);
        drop(w_dm);

        let b_dm: Dm1<f32, Red, m![Talked % 96]> = self.bias.to_dm(&mut device.tdma);
        let bias_vrf: Vrf1<f32, Red, m![Talked % 96]> =
            sub_vrf!(device, b_dm.view(), m![Talked % 96 / 8], m![Talked % 8]);

        // SAFETY: `Tiles32<TalkBatch32> == 1`, `Tile32 == Waves4 * Wave8`.
        let x_view: HbmV1<'_, bf16, m![TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
            unsafe { input.view().reshape() };
        let mut x_dm: Dm1<
            bf16,
            SrcSlW,
            m![TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64],
        > = DmTensor::new();
        macro_rules! load_head_x_w {
            ($w:literal) => {{
                x_view
                    .tile::<m![Waves4], $w, m![TalkHidden / 64, Waves4 = $w # 4, Wave8, TalkHidden % 64]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        x_dm.view_mut().tile::<m![Waves4], $w, m![
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden % 64
                        ]>(0),
                    );
            }};
        }
        waves_1234!(@call active_waves, load_head_x_w,
            x_view.to_dm_view(&mut device.tdma, x_dm.view_mut())
        );

        let mut out_dm: Dm1<bf16, Red, m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96]> =
            DmTensor::new();
        let mut rm_dm: Dm1<bf16, LogitSlicesW, m![Wave8 % 4, Talked % 96]> = DmTensor::new();
        let mut out_hbm: Hbm1<bf16, m![Waves4, Wave8, Talked]> = HbmTensor::new();

        macro_rules! head_mma {
            ($x_in:expr, $dst:expr, [$($w:tt)*]) => {
                pe4_mma!(
                    device, $x_in, &w_trf,
                    fetch: [m![$($w)* Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16], m![TalkHidden % 16]],
                    switch: [Sl, m![$($w)* Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16, Wave8 % 4], 4, 8],
                    collect: [m![TalkHidden % 16 # 16]],
                    outer: [m![$($w)* Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16, Wave8 % 4, Talked % 96 / 8]],
                    time: [m![$($w)* Wave8 / 4, Wave8 % 4, Talked % 96 / 8]],
                    lane: [m![Talked % 8]],
                    red: [Red]
                )
                .vector_narrow_split::<m![$($w)* Wave8 / 4, Wave8 % 4, Talked % 96 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                .vector_widen_concat::<m![$($w)* Wave8 / 4, Wave8 % 4, Talked % 96 / 8], m![Talked % 8]>()
                .vector_final().cast::<bf16, m![Talked % 8 # 16]>().commit_trim::<m![Talked % 8]>().commit_view($dst);
            };
        }

        macro_rules! run_head_w {
            ($w:literal, [$($wp:tt)*]) => {{
                let x_w = x_dm.view().tile::<m![Waves4], $w, m![
                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4 = $w # 4, Wave8 / 4, TalkHidden % 64
                ]>(0);
                head_mma!(
                    x_w,
                    out_dm.view_mut().tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, Wave8 % 4, Talked % 96]>(0),
                    [$($wp)*]
                );
                out_dm
                    .view()
                    .tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, Wave8 % 4, Talked % 96]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        rm_dm.view_mut().slice_tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, Talked / 96]>(0),
                    );
                rm_dm
                    .view()
                    .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, Talked / 96]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        out_hbm.view_mut().tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8, Talked]>(0),
                    );
            }};
        }

        waves_1234!(
            active_waves,
            run_head_w!(1, []),
            run_head_w!(2, [Waves4 = 2,]),
            run_head_w!(3, [Waves4 = 3,]),
            {
                head_mma!(x_dm.view(), out_dm.view_mut(), [Waves4,]);
                out_dm.view().to_dm_view(&mut device.tdma, rm_dm.view_mut());
                rm_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, out_hbm.view_mut());
            }
        );

        // SAFETY: `Waves4 * Wave8 == TalkBatch32`.
        unsafe { out_hbm.reshape() }
    }
}
