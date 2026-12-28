//! Prefill and mixed 8x-systolic dual-cluster linear/QKV/residual/SwiGLU kernels.

use furiosa_opt_std::prelude::*;

use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;

use super::norm::{rms_norm_prefill_blk32_hoisted, rms_norm_sl464_dm};
use super::weights::AsrSwiGluOut4In64;
use super::{
    AsrDenseOut4In64WeightDm, AsrQkvWeightDm, AsrSwiGluWeightDm, Blk, Blk32, EighthOf, GateUpSplit,
    HalfOf, MlpThirds, PrefillShape, SixtyFourthOf, Sl464Cl, Sl464NormDmView, Sl464Sl, TalkHidden,
    TalkInter, TalkMlpThird, TalkQkv, Tile64, Tiles64,
};

macro_rules! tile_blk_r {
    (ro $view:expr, $tile:expr, [$($rest:tt)+]) => {
        $view.tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), $($rest)+]>($tile)
    };
    (rw $view:expr, $tile:expr, [$($rest:tt)+]) => {
        $view.tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 #{!} ({ Tiles64<R> }), $($rest)+]>($tile)
    };
}

macro_rules! prefill_norm_view {
    ($device:expr, $input:expr, $norm_w:expr, $out:ty) => {{
        let normed_hbm = if const { R::BLOCKS >= 2 } {
            Some(rms_norm_prefill_blk32_hoisted::<R, $out>(
                $device, $input, $norm_w,
            ))
        } else {
            None
        };
        normed_hbm
    }};
}

type PrefillNormXDm<Out> =
    DmTensor<bf16, Chip, Sl464Cl<Out>, Sl464Sl<Out>, m![Tile64, TalkHidden % 32]>;
type PrefillNormXTrf<Out> = TrfTensor<
    bf16,
    Chip,
    Sl464Cl<Out>,
    Sl464Sl<Out>,
    m![Tile64 % 8],
    m![
        TalkHidden % 32 / 4,
        Tile64 / 32,
        Tile64 % 32 / 8,
        TalkHidden % 4
    ],
>;

#[inline(always)]
fn prefill_load_norm_x<R: PrefillShape, Out: AxisName>(
    device: &mut Device,
    x_tiled: &HbmTensorView<'_, bf16, Chip, Blk32<R, TalkHidden>>,
    tile: usize,
) -> PrefillNormXDm<Out> {
    tile_blk_r!(ro x_tiled.clone(), tile, [TalkHidden / 32, Tile64, TalkHidden % 32])
        .to_dm(&mut device.tdma)
}

#[inline(always)]
fn prefill_fill_norm_trf<R: PrefillShape, Out: AxisName>(
    device: &mut Device,
    x_dm: &PrefillNormXDm<Out>,
    norm_w_dm: &Sl464NormDmView<'_, Out>,
) -> PrefillNormXTrf<Out> {
    let to_trf = |dev: &mut Device,
                  v: DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<Out>,
        Sl464Sl<Out>,
        m![Tile64, TalkHidden % 32],
    >| {
        dev.sub
                .begin(v)
                .fetch::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .collect::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .to_trf()
    };
    if const { R::BLOCKS == 1 } {
        let y_dm = rms_norm_sl464_dm::<Out, m![Tile64], _>(device, x_dm.view(), norm_w_dm);
        to_trf(device, y_dm.view())
    } else {
        to_trf(device, x_dm.view())
    }
}

/// Zero-switch `Sl = [4, 64]` fused in-DM `RMSNorm` + 8x-systolic prefill QKV projection
/// (`W`-in-DM / `X`-in-TRF) over `Blk32<R, TalkHidden>` -> `Blk<R, TalkQkv>` with late prefetch.
pub(crate) fn prefill_qkv_staged<R: PrefillShape, N>(
    device: &mut Device,
    w_dm: AsrQkvWeightDm,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    norm_w_dm: &Sl464NormDmView<'_, TalkQkv>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk<R, TalkQkv>>, N) {
    type Cl = Sl464Cl<TalkQkv>;
    type Kept = m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, Tile64 / 32, Tile64 % 32 / 8];
    type OutDm = DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkQkv % 64]>;

    let normed_hbm = prefill_norm_view!(device, input, norm_w_dm, TalkQkv);
    let x_tiled = match &normed_hbm {
        Some(t) => t.view(),
        None => input.view(),
    };
    let mut out_tiled: HbmTensor<bf16, Chip, Blk<R, TalkQkv>> = HbmTensor::new();

    let load_x =
        |dev: &mut Device, tile: usize| prefill_load_norm_x::<R, TalkQkv>(dev, &x_tiled, tile);
    let contract_into = |dev: &mut Device,
                         w_dm: &AsrQkvWeightDm,
                         x_trf: &PrefillNormXTrf<TalkQkv>,
                         dst: &mut OutDm| {
        dev.main
            .begin(w_dm.view())
            .fetch::<
                m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4],
                m![TalkQkv % 8, TalkHidden % 4],
            >()
            .collect::<
                m![(TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4), TalkQkv % 8 / 4],
                m![TalkQkv % 4, TalkHidden % 4],
            >()
            .contract_outer::<
                m![
                    TalkQkv % 512 / 64,
                    TalkQkv % 64 / 8,
                    TalkHidden % 32 / 4,
                    Tile64 / 32,
                    Tile64 % 32 / 8
                ],
                m![TalkQkv % 8, TalkHidden % 4],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![TalkQkv % 8]>()
            .contract_time::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, Tile64 / 32, Tile64 % 32 / 8]>()
            .contract_lane::<
                m![
                    TalkQkv % 512 / 64,
                    TalkQkv % 64 / 8,
                    Tile64 / 32,
                    Tile64 % 32 / 8,
                    TalkQkv % 8
                ],
                m![Tile64 % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<Kept, m![TalkQkv % 64 / 8, TalkQkv % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .cast::<bf16, m![Tile64 % 8 # 16]>()
            .transpose::<m![TalkQkv % 64 / 4, Tile64 % 8], m![TalkQkv % 4 # 16]>()
            .commit_trim::<m![TalkQkv % 4]>()
            .commit_view(dst.view_mut());
    };
    let store_out = |dev: &mut Device,
                     src: &OutDm,
                     out_tiled: &mut HbmTensor<bf16, Chip, Blk<R, TalkQkv>>,
                     tile: usize| {
        src.view().to_hbm_view(
            &mut dev.tdma,
            tile_blk_r!(rw out_tiled.view_mut(), tile, [TalkQkv / 64, Tile64, TalkQkv % 64]),
        );
    };

    let mut kept: OutDm = DmTensor::new();
    let mut held: OutDm = DmTensor::new();
    let mut x_a = load_x(device, 0);
    let next = if const { R::BLOCKS == 1 } {
        let next = prefetch(device);
        let x_trf = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_a, norm_w_dm);
        drop(x_a);
        contract_into(device, &w_dm, &x_trf, &mut kept);
        store_out(device, &kept, &mut out_tiled, 0);
        next
    } else if const { R::BLOCKS == 2 } {
        let x_b = load_x(device, 1);
        let trf0 = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_a, norm_w_dm);
        drop(x_a);
        let next = prefetch(device);
        contract_into(device, &w_dm, &trf0, &mut kept);
        let trf1 = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_b, norm_w_dm);
        drop(x_b);
        drop(trf0);
        store_out(device, &kept, &mut out_tiled, 0);
        contract_into(device, &w_dm, &trf1, &mut held);
        drop(trf1);
        store_out(device, &held, &mut out_tiled, 1);
        next
    } else {
        let mut x_b = load_x(device, 1);
        let mut trf0 = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_a, norm_w_dm);
        x_a = load_x(device, 2);
        #[unroll]
        for pair in 0..R::BLOCKS / 2 - 1 {
            let block = 2 * pair;
            contract_into(device, &w_dm, &trf0, &mut kept);
            let trf1 = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_b, norm_w_dm);
            drop(trf0);
            x_b = load_x(device, block + 3);
            store_out(device, &kept, &mut out_tiled, block);

            contract_into(device, &w_dm, &trf1, &mut held);
            trf0 = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_a, norm_w_dm);
            drop(trf1);
            if block + 4 < R::BLOCKS {
                x_a = load_x(device, block + 4);
            }
            store_out(device, &held, &mut out_tiled, block + 1);
        }
        let last_block = R::BLOCKS - 2;
        let next = prefetch(device);
        contract_into(device, &w_dm, &trf0, &mut kept);
        let trf1 = prefill_fill_norm_trf::<R, TalkQkv>(device, &x_b, norm_w_dm);
        drop(x_a);
        drop(x_b);
        drop(trf0);
        store_out(device, &kept, &mut out_tiled, last_block);
        contract_into(device, &w_dm, &trf1, &mut held);
        drop(trf1);
        store_out(device, &held, &mut out_tiled, last_block + 1);
        next
    };
    (out_tiled, next)
}

/// Zero-switch `Sl = [4, 64]` 8x-systolic prefill residual projection (`o_proj` & `down_proj`)
/// with 256-slice `Blk32<R, TalkHidden>` residual add and zero-stall weight prefetch.
pub(crate) fn prefill_residual_out4in64_staged<In: AxisName, R: PrefillShape, N>(
    device: &mut Device,
    w_dm: AsrDenseOut4In64WeightDm<In, TalkHidden>,
    input: &HbmTensor<bf16, Chip, Blk32<R, In>>,
    residual: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
    type Cl = m![TalkHidden / ({ HalfOf<TalkHidden> })];
    type Sl<In> = m![
        TalkHidden % ({ HalfOf<TalkHidden> }) / ({ EighthOf<TalkHidden> }),
        In / ({ SixtyFourthOf<In> })
    ];
    type Kept = m![
        TalkHidden % ({ HalfOf<TalkHidden> }) / 32,
        Tile64 / 32,
        Tile64 % 32 / 8
    ];
    type XDm<In> =
        DmTensor<bf16, Chip, Cl, Sl<In>, m![In % ({ SixtyFourthOf<In> }) / 32, Tile64, In % 32]>;
    type ResDm = DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]>;
    type XTrf<In> = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl<In>,
        m![Tile64 % 8],
        m![
            In % ({ SixtyFourthOf<In> }) / 32,
            In % 32 / 4,
            Tile64 / 32,
            Tile64 % 32 / 8,
            In % 4
        ],
    >;

    let act_v = input.view();
    let res_tiled = residual.view();
    let mut out_tiled: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> = HbmTensor::new();
    let load_x = |dev: &mut Device, tile: usize| -> XDm<In> {
        tile_blk_r!(ro act_v, tile, [In / 32, Tile64, In % 32]).to_dm(&mut dev.tdma)
    };
    let load_res = |dev: &mut Device, tile: usize| -> ResDm {
        tile_blk_r!(ro res_tiled, tile, [TalkHidden / 32, Tile64, TalkHidden % 32])
            .to_dm(&mut dev.tdma)
    };
    let fill_trf = |dev: &mut Device, x_dm: &XDm<In>| -> XTrf<In> {
        dev.sub
            .begin(x_dm.view())
            .fetch::<m![
                Tile64 % 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4,
                Tile64 / 32
            ], m![Tile64 % 32 / 8, In % 4]>()
            .collect::<m![
                Tile64 % 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4,
                Tile64 / 32
            ], m![Tile64 % 32 / 8, In % 4]>()
            .to_trf()
    };
    let load_res_vrf = |dev: &mut Device,
                        res_dm: &ResDm|
     -> VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]> {
        dev.sub
            .begin(res_dm.view())
            .fetch::<m![Tile64 % 8, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
            .to_vrf()
    };
    let contract_matmul = |dev: &mut Device,
                           w_dm: &AsrDenseOut4In64WeightDm<In, TalkHidden>,
                           x_trf: &XTrf<In>|
     -> DmTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]> {
        dev.main
            .begin(w_dm.view())
            .fetch::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4
            ], m![TalkHidden % 8, In % 4]>()
            .collect::<m![
                (
                    TalkHidden % 256 / 32,
                    TalkHidden % 32 / 8,
                    In % ({ SixtyFourthOf<In> }) / 32,
                    In % 32 / 4
                ),
                TalkHidden % 8 / 4
            ], m![TalkHidden % 4, In % 4]>()
            .contract_outer::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4,
                Tile64 / 32,
                Tile64 % 32 / 8
            ], m![TalkHidden % 8, In % 4], _, _, _>(x_trf)
            .contract_packet::<m![TalkHidden % 8]>()
            .contract_time::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                Tile64 / 32,
                Tile64 % 32 / 8
            ]>()
            .contract_lane::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                Tile64 / 32,
                Tile64 % 32 / 8,
                TalkHidden % 8
            ], m![Tile64 % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<Kept, m![TalkHidden % 32 / 8, TalkHidden % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .transpose::<m![TalkHidden % 32 / 2, Tile64 % 8], m![TalkHidden % 2 # 8]>()
            .commit_trim::<m![TalkHidden % 2]>()
            .commit()
    };
    let add_res_store =
        |dev: &mut Device,
         sum_dm: DmTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]>,
         res_vrf: &VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]>,
         dst: &mut ResDm| {
            dev.main
                .begin(sum_dm.view())
                .fetch::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .collect::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Tile64 % 8, TalkHidden % 32 / 4], m![TalkHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, res_vrf)
                .vector_widen_concat::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![TalkHidden % 8 # 16]>()
                .commit_trim::<m![TalkHidden % 8]>()
                .commit_view(dst.view_mut());
        };
    let store_out = |dev: &mut Device,
                     src: &ResDm,
                     out_tiled: &mut HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
                     tile: usize| {
        src.view().to_hbm_view(
            &mut dev.tdma,
            tile_blk_r!(rw out_tiled.view_mut(), tile, [TalkHidden / 32, Tile64, TalkHidden % 32]),
        );
    };

    let mut kept: ResDm = DmTensor::new();
    let mut held: ResDm = DmTensor::new();
    let mut x_a = load_x(device, 0);
    let mut r_a = load_res(device, 0);

    let next = if const { R::BLOCKS == 1 } {
        let trf0 = fill_trf(device, &x_a);
        drop(x_a);
        let rv0 = load_res_vrf(device, &r_a);
        drop(r_a);
        let next = prefetch(device);
        let sum0 = contract_matmul(device, &w_dm, &trf0);
        drop(trf0);
        add_res_store(device, sum0, &rv0, &mut kept);
        drop(rv0);
        store_out(device, &kept, &mut out_tiled, 0);
        next
    } else if const { R::BLOCKS == 2 } {
        let x_b = load_x(device, 1);
        let r_b = load_res(device, 1);
        let trf0 = fill_trf(device, &x_a);
        drop(x_a);
        let rv0 = load_res_vrf(device, &r_a);
        drop(r_a);
        let next = prefetch(device);
        let sum0 = contract_matmul(device, &w_dm, &trf0);
        let trf1 = fill_trf(device, &x_b);
        drop(x_b);
        drop(trf0);
        add_res_store(device, sum0, &rv0, &mut kept);
        drop(rv0);
        let rv1 = load_res_vrf(device, &r_b);
        drop(r_b);
        store_out(device, &kept, &mut out_tiled, 0);
        let sum1 = contract_matmul(device, &w_dm, &trf1);
        drop(trf1);
        add_res_store(device, sum1, &rv1, &mut held);
        drop(rv1);
        store_out(device, &held, &mut out_tiled, 1);
        next
    } else {
        let mut x_b = load_x(device, 1);
        let mut r_b = load_res(device, 1);
        let mut trf0 = fill_trf(device, &x_a);
        let mut rv0 = load_res_vrf(device, &r_a);
        x_a = load_x(device, 2);
        r_a = load_res(device, 2);
        #[unroll]
        for pair in 0..R::BLOCKS / 2 - 1 {
            let block = 2 * pair;
            let sum0 = contract_matmul(device, &w_dm, &trf0);
            let trf1 = fill_trf(device, &x_b);
            drop(trf0);
            x_b = load_x(device, block + 3);
            add_res_store(device, sum0, &rv0, &mut kept);
            drop(rv0);
            let rv1 = load_res_vrf(device, &r_b);
            r_b = load_res(device, block + 3);
            store_out(device, &kept, &mut out_tiled, block);

            let sum1 = contract_matmul(device, &w_dm, &trf1);
            trf0 = fill_trf(device, &x_a);
            drop(trf1);
            if block + 4 < R::BLOCKS {
                x_a = load_x(device, block + 4);
            }
            add_res_store(device, sum1, &rv1, &mut held);
            drop(rv1);
            rv0 = load_res_vrf(device, &r_a);
            if block + 4 < R::BLOCKS {
                r_a = load_res(device, block + 4);
            }
            store_out(device, &held, &mut out_tiled, block + 1);
        }
        let last_block = R::BLOCKS - 2;
        let next = prefetch(device);
        let sum_last0 = contract_matmul(device, &w_dm, &trf0);
        let trf1 = fill_trf(device, &x_b);
        drop(x_a);
        drop(x_b);
        drop(trf0);
        add_res_store(device, sum_last0, &rv0, &mut kept);
        drop(rv0);
        let rv1 = load_res_vrf(device, &r_b);
        drop(r_a);
        drop(r_b);
        store_out(device, &kept, &mut out_tiled, last_block);
        let sum_last1 = contract_matmul(device, &w_dm, &trf1);
        drop(trf1);
        add_res_store(device, sum_last1, &rv1, &mut held);
        drop(rv1);
        store_out(device, &held, &mut out_tiled, last_block + 1);
        next
    };
    (out_tiled, next)
}

/// Zero-switch `Sl = [4, 64]` fused in-DM `RMSNorm` + 3-way pipelined 8x-systolic Gate+Up+SwiGLU
/// over all three MLP thirds (`2048 -> 6144`).
pub(crate) fn prefill_swiglu_all_thirds_staged<R: PrefillShape, N>(
    device: &mut Device,
    gate_up: &[AsrSwiGluOut4In64; MlpThirds::SIZE],
    g0_w: AsrSwiGluWeightDm,
    g1_w: AsrSwiGluWeightDm,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    norm_w_dm: &Sl464NormDmView<'_, TalkMlpThird>,
    prefetch_down: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkInter>>, N) {
    type Cl = Sl464Cl<TalkMlpThird>;
    type Kept = m![
        TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32,
        Tile64 / 32,
        Tile64 % 32 / 8
    ];
    type Out3Dm = DmTensor<bf16, Chip, Cl, Kept, m![MlpThirds, Tile64 % 8, TalkMlpThird % 32]>;

    let normed_hbm = prefill_norm_view!(device, input, norm_w_dm, TalkMlpThird);
    let x_tiled = match &normed_hbm {
        Some(t) => t.view(),
        None => input.view(),
    };
    let mut act_3d: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles64<R> }, MlpThirds, TalkMlpThird / 32, Tile64, TalkMlpThird % 32],
    > = HbmTensor::new();

    let load_x =
        |dev: &mut Device, tile: usize| prefill_load_norm_x::<R, TalkMlpThird>(dev, &x_tiled, tile);
    let contract_swiglu_into = |dev: &mut Device,
                                w_dm: &AsrSwiGluWeightDm,
                                x_trf: &PrefillNormXTrf<TalkMlpThird>,
                                dst: &mut Out3Dm,
                                third: usize| {
        let sum_dm: DmTensor<
            f32,
            Chip,
            Cl,
            Kept,
            m![GateUpSplit, Tile64 % 8, TalkMlpThird % 32],
        > = dev
            .main
            .begin(w_dm.view())
            .fetch::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    TalkHidden % 32 / 4
                ],
                m![TalkMlpThird % 8, TalkHidden % 4],
            >()
            .collect::<
                m![
                    (
                        GateUpSplit,
                        TalkMlpThird % 256 / 32,
                        TalkMlpThird % 32 / 8,
                        TalkHidden % 32 / 4
                    ),
                    TalkMlpThird % 8 / 4
                ],
                m![TalkMlpThird % 4, TalkHidden % 4],
            >()
            .contract_outer::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    TalkHidden % 32 / 4,
                    Tile64 / 32,
                    Tile64 % 32 / 8
                ],
                m![TalkMlpThird % 8, TalkHidden % 4],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![TalkMlpThird % 8]>()
            .contract_time::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    Tile64 / 32,
                    Tile64 % 32 / 8
                ],
            >()
            .contract_lane::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    Tile64 / 32,
                    Tile64 % 32 / 8,
                    TalkMlpThird % 8
                ],
                m![Tile64 % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Kept,
                m![GateUpSplit, TalkMlpThird % 32 / 8, TalkMlpThird % 8],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .transpose::<
                m![GateUpSplit, TalkMlpThird % 32 / 2, Tile64 % 8],
                m![TalkMlpThird % 2 # 8],
            >()
            .commit_trim::<m![TalkMlpThird % 2]>()
            .commit();

        let up_vrf: VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkMlpThird % 32]> = dev
            .sub
            .begin(sum_dm.view().tile::<
                m![GateUpSplit],
                1,
                m![GateUpSplit = 1 # 2, Tile64 % 8, TalkMlpThird % 32],
            >(1))
            .fetch::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .collect::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .to_vrf();
        dev.main
            .begin(sum_dm.view().tile::<
                m![GateUpSplit],
                1,
                m![GateUpSplit = 1 # 2, Tile64 % 8, TalkMlpThird % 32],
            >(0))
            .fetch::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .collect::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tile64 % 8, TalkMlpThird % 32 / 4], m![TalkMlpThird % 4]>()
            .vector_silu()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
            .vector_widen_concat::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .vector_final()
            .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
            .commit_trim::<m![TalkMlpThird % 8]>()
            .commit_view(dst.view_mut().tile::<
                m![MlpThirds],
                1,
                m![MlpThirds = 1 #{!} 3, Tile64 % 8, TalkMlpThird % 32],
            >(third));
    };
    let store_out_block = |dev: &mut Device,
                           src: &Out3Dm,
                           out_3d: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles64<R> }, MlpThirds, TalkMlpThird / 32, Tile64, TalkMlpThird % 32],
    >,
                           tile: usize| {
        src.view().to_hbm_view(
            &mut dev.tdma,
            tile_blk_r!(rw out_3d.view_mut(), tile, [MlpThirds, TalkMlpThird / 32, Tile64, TalkMlpThird % 32]),
        );
    };

    macro_rules! finish_thirds_12 {
        ($g2:expr, $trf:expr, $buf:expr, $tile:expr) => {
            contract_swiglu_into(device, &g1_w, &$trf, &mut $buf, 1);
            contract_swiglu_into(device, &$g2, &$trf, &mut $buf, 2);
            drop($trf);
            store_out_block(device, &$buf, &mut act_3d, $tile);
        };
    }
    macro_rules! finish_last_block {
        ($g2:expr, $trf:expr, $buf:expr, $tile:expr) => {{
            contract_swiglu_into(device, &g0_w, &$trf, &mut $buf, 0);
            drop(g0_w);
            contract_swiglu_into(device, &g1_w, &$trf, &mut $buf, 1);
            drop(g1_w);
            contract_swiglu_into(device, &$g2, &$trf, &mut $buf, 2);
            drop($g2);
            store_out_block(device, &$buf, &mut act_3d, $tile);
        }};
    }

    let mut kept: Out3Dm = DmTensor::new();
    let mut held: Out3Dm = DmTensor::new();
    let next_down = if const { R::BLOCKS == 1 } {
        let x_a = load_x(device, 0);
        let g2_w = gate_up[2].stage_weight(device);
        let x_trf = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_a, norm_w_dm);
        drop(x_a);
        contract_swiglu_into(device, &g0_w, &x_trf, &mut kept, 0);
        drop(g0_w);
        let down_w = prefetch_down(device);
        contract_swiglu_into(device, &g1_w, &x_trf, &mut kept, 1);
        drop(g1_w);
        contract_swiglu_into(device, &g2_w, &x_trf, &mut kept, 2);
        drop(g2_w);
        store_out_block(device, &kept, &mut act_3d, 0);
        down_w
    } else if const { R::BLOCKS == 2 } {
        let x_a = load_x(device, 0);
        let x_b = load_x(device, 1);
        let g2_w = gate_up[2].stage_weight(device);
        let trf0 = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_a, norm_w_dm);
        drop(x_a);
        contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
        let trf1 = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_b, norm_w_dm);
        drop(x_b);
        finish_thirds_12!(g2_w, trf0, kept, 0);
        let down_w = prefetch_down(device);
        finish_last_block!(g2_w, trf1, held, 1);
        down_w
    } else {
        let mut x_a = load_x(device, 0);
        let mut x_b = load_x(device, 1);
        let mut trf0 = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_a, norm_w_dm);
        x_a = load_x(device, 2);
        let g2_w = gate_up[2].stage_weight(device);
        #[unroll]
        for pair in 0..R::BLOCKS / 2 - 1 {
            let block = 2 * pair;
            contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
            let trf1 = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_b, norm_w_dm);
            x_b = load_x(device, block + 3);
            finish_thirds_12!(g2_w, trf0, kept, block);

            contract_swiglu_into(device, &g0_w, &trf1, &mut held, 0);
            trf0 = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_a, norm_w_dm);
            if block + 4 < R::BLOCKS {
                x_a = load_x(device, block + 4);
            }
            finish_thirds_12!(g2_w, trf1, held, block + 1);
        }

        let last_block = R::BLOCKS - 2;
        contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
        let trf1 = prefill_fill_norm_trf::<R, TalkMlpThird>(device, &x_b, norm_w_dm);
        drop(x_a);
        drop(x_b);
        let down_w = prefetch_down(device);
        finish_thirds_12!(g2_w, trf0, kept, last_block);
        finish_last_block!(g2_w, trf1, held, last_block + 1);
        down_w
    };
    // SAFETY: `MlpThirds * (TalkMlpThird / 32) == TalkInter / 32`.
    let act: HbmTensor<bf16, Chip, Blk32<R, TalkInter>> = unsafe { act_3d.reshape() };
    (act, next_down)
}
