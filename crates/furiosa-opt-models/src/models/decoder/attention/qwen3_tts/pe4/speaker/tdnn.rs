//! 4-PE ECAPA-TDNN convolutional front, SE-Res2Net blocks, TDNN1/2, and MFA projections.

use furiosa_opt_std::prelude::*;

use super::super::super::speaker::{Channels, Mel, PARTS};
use super::pool::masked_mean;
use super::se::{run_excite, run_gate_residual, run_squeeze};
use super::*;
use crate::tensor::parallel::Chip;

// ---------------------------------------------------------------------------

/// Layer 0: 5-tap DM-sliding conv `128 -> 512` + bias + ReLU, single hoisted TRF (`20,480 <= 32,768`).
pub(super) fn run_first<R: AxisName, T: AxisName, Ext: AxisName, const RW: usize>(
    device: &mut Device,
    weight: &Hbm<bf16, m![Channels / 32, Channels % 32, Tap5, Mel]>,
    bias: &Hbm<f32, m![Channels]>,
    body: &Hbm<bf16, m![R, Mel]>,
    halo: &Hbm<bf16, m![R, Mel]>,
) -> Hbm<bf16, m![R, Channels]> {
    const {
        assert!(RW == T::SIZE / 16);
        assert!(Ext::SIZE == RW + 4);
    }
    type RwAx<T> = Div<T, 16>;
    type Sl<T> = m![T / ({ RwAx<T> }), Channels / 32];

    let bias_dm: Dm<f32, Sl<T>, m![Channels % 32]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: Vrf<f32, Sl<T>, m![Channels % 32]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Channels % 32 / 8], Ch8>()
        .collect::<m![Channels % 32 / 8], Ch8>()
        .to_vrf();
    let w_dm: Dm<bf16, Sl<T>, m![Channels % 32, Tap5, Mel]> = weight.to_dm(&mut device.tdma);
    let w_trf: Trf<bf16, Sl<T>, Ch8, m![Channels % 32 / 8, Tap5, Mel / 16, Mel % 16 # 16]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Channels % 8, Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16]>()
        .collect::<m![Channels % 8, Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles<R, T> * T`.
    let body_view: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Mel]> = unsafe { body.view().reshape() };
    let halo_view: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Mel]> = unsafe { halo.view().reshape() };
    let mut output: Hbm<bf16, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let h_dm: Dm<bf16, Sl<T>, m![T % ({ RwAx<T> }) = 4, Mel]> =
            tile_rt!(halo_view, at, R, T, Mel)
                .tile::<m![T % ({ RwAx<T> })], 4, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T / ({ RwAx<T> }),
                    T % ({ RwAx<T> }) = 4 # ({ RwAx<T> }),
                    Mel
                ]>(0)
                .to_dm(&mut device.tdma);
        let h_ext: Dm<bf16, Sl<T>, m![Ext = 4, Mel]> = unsafe { h_dm.reshape() };
        let b_dm: Dm<bf16, Sl<T>, m![T % ({ RwAx<T> }), Mel]> =
            tile_rt!(body_view, at, R, T, Mel).to_dm(&mut device.tdma);
        let b_ext: Dm<bf16, Sl<T>, m![Ext = { RW }, Mel]> = unsafe { b_dm.reshape() };

        let mut ext_dm: Dm<bf16, Sl<T>, m![Ext, Mel]> = DmTensor::new();
        dm_copy_bf16!(
            device,
            h_ext.view(),
            ext_dm
                .view_mut()
                .tile::<m![Ext], 4, m![Ext = 4 #{!} Ext, Mel]>(0),
            m![Ext = 4, Mel / 16],
            m![Mel % 16]
        );
        drop(h_ext);
        dm_copy_bf16!(
            device,
            b_ext.view(),
            ext_dm
                .view_mut()
                .tile::<m![Ext], RW, m![Ext = { RW } #{!} Ext, Mel]>(4),
            m![Ext = { RW }, Mel / 16],
            m![Mel % 16]
        );
        drop(b_ext);

        let mut col5_ext: Dm<bf16, Sl<T>, m![Tap5, Ext = { RW }, Mel]> = DmTensor::new();
        #[unroll]
        for tap in 0..5 {
            dm_copy_bf16!(
                device,
                ext_dm
                    .view()
                    .tile::<m![Ext], RW, m![Ext = { RW } # Ext, Mel]>(tap),
                col5_ext
                    .view_mut()
                    .tile::<m![Tap5], 1, m![Tap5 = 1 #{!} 5, Ext = { RW }, Mel]>(tap),
                m![Ext = { RW }, Mel / 16],
                m![Mel % 16]
            );
        }
        drop(ext_dm);

        let col5: Dm<bf16, Sl<T>, m![Tap5, T % ({ RwAx<T> }), Mel]> = unsafe { col5_ext.reshape() };
        let result: Dm<bf16, Sl<T>, m![T % ({ RwAx<T> }), Channels % 32]> = device
            .main
            .begin(col5.view())
            .fetch::<m![T % ({ RwAx<T> }), Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16]>()
            .collect::<m![T % ({ RwAx<T> }), Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16 # 16]>()
            .contract_outer::<
                m![T % ({ RwAx<T> }), Channels % 32 / 8, Tap5, Mel / 16],
                m![Mel % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![T % ({ RwAx<T> }), Channels % 32 / 8]>()
            .contract_lane::<m![T % ({ RwAx<T> }), Channels % 32 / 8], Ch8>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<Ch8>()
            .commit();
        drop(col5);

        result.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut output.view_mut(), at, R, T, Channels),
        );
    }

    unsafe { output.reshape() }
}

/// One `SqueezeExcitationRes2NetBlock`: `tdnn1 -> 7x DM-sliding res2net -> tdnn2 -> SE -> + residual`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_se_res2net_block<
    R: AxisName,
    T: AxisName,
    Framed: AxisName,
    Ext: AxisName,
    const R_LEN: usize,
    const RW_RES: usize,
    const RW_STAT: usize,
    const D: usize,
>(
    device: &mut Device,
    block: &BlockPe4,
    x_in: &Hbm<bf16, m![R, Channels]>,
    mean_mask: &Hbm<f32, m![R, 1 # 8]>,
    reflect_src: &Hbm<i32, m![Eight]>,
    reflect_dst: &Hbm<i32, m![Eight]>,
) -> Hbm<bf16, m![R, Channels]> {
    let parts = run_tdnn1::<R, T>(device, &block.tdnn1_w, &block.tdnn1_b, x_in);
    let outs = run_res2net::<R, Framed, Ext, R_LEN, RW_RES, D>(
        device,
        &block.res2net_w,
        &block.res2net_b,
        &parts,
        reflect_src,
        reflect_dst,
    );
    drop(parts);
    let after = run_tdnn2::<R, T>(device, &block.tdnn2_w, &block.tdnn2_b, &outs);
    drop(outs);
    let mean = masked_mean::<R, T>(device, &after, mean_mask);
    let squeezed = run_squeeze(device, &block.squeeze_w, &block.squeeze_b, &mean);
    drop(mean);
    let gate = run_excite(device, &block.excite_w, &block.excite_b, &squeezed);
    drop(squeezed);
    run_gate_residual::<R, T, RW_STAT>(device, &after, &gate, x_in)
}

/// 7-stage single-tile DM-sliding Res2Net (`64` row groups x `4` channel blocks = `256` slices).
fn run_res2net<
    R: AxisName,
    Framed: AxisName,
    Ext: AxisName,
    const R_LEN: usize,
    const RW: usize,
    const D: usize,
>(
    device: &mut Device,
    weights: &[Hbm<bf16, m![Width64Out / 16, Width64Out % 16, Tap3, Width64]>; PARTS - 1],
    biases: &[Hbm<f32, m![Width64Out]>; PARTS - 1],
    parts: &Hbm<bf16, m![Parts8, R, Width64]>,
    reflect_src: &Hbm<i32, m![Eight]>,
    reflect_dst: &Hbm<i32, m![Eight]>,
) -> Hbm<bf16, m![Parts8, R, Width64]> {
    const {
        assert!(R_LEN == R::SIZE && RW == R::SIZE / 64);
        assert!(Framed::SIZE == Groups66::SIZE * RW && Ext::SIZE == RW + 8);
        assert!(D >= 2 && D <= 4);
    }
    type RwAx<R> = Div<R, 64>;
    type Sl = m![Groups66 = 64, Width64Out / 16];
    type SlIn<R> = m![R / ({ RwAx<R> }), Width64 / 16];
    type SlIn66 = m![Groups66 = 64, Width64 / 16];

    let mut outs: Hbm<bf16, m![Parts8, R, Width64]> = HbmTensor::new();
    parts
        .view()
        .tile::<m![Parts8], 1, m![Parts8 = 1 # 8, R, Width64]>(0)
        .to_hbm_view(
            &mut device.tdma,
            outs.view_mut()
                .tile::<m![Parts8], 1, m![Parts8 = 1 #{!} 8, R, Width64]>(0),
        );

    let mut framed: Hbm<bf16, m![Groups66, R % ({ RwAx<R> }), Width64]> = HbmTensor::new();
    {
        let p1_dm: Dm<bf16, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> = parts
            .view()
            .tile::<m![Parts8], 1, m![Parts8 = 1 # 8, R, Width64]>(1)
            .to_dm(&mut device.tdma);
        let p1_66: Dm<bf16, SlIn66, m![R % ({ RwAx<R> }), Width64 % 16]> =
            unsafe { p1_dm.reshape() };
        p1_66.view().to_hbm_view(
            &mut device.tdma,
            framed.view_mut().tile::<m![Groups66], 64, m![
                Groups66 = 64 #{!} 66,
                R % ({ RwAx<R> }),
                Width64
            ]>(1),
        );
    }

    #[unroll]
    for stage in 0..(PARTS - 1) {
        let p = stage + 1;
        let refl_dm: Dm<bf16, m![Eight # 256], m![Width64]> = {
            let flat: HbmV<'_, bf16, m![Framed, Width64]> = unsafe { framed.view().reshape() };
            flat.gather::<m![Framed], m![Width64]>()
                .by_byte_offsets(reflect_src)
                .to_dm(&mut device.tdma)
        };
        {
            let flat_mut: HbmVMut<'_, bf16, m![Framed, Width64]> =
                unsafe { framed.view_mut().reshape() };
            flat_mut
                .scatter::<m![Framed], m![Width64]>()
                .by_byte_offsets(reflect_dst.view())
                .from_dm_view(&mut device.tdma, refl_dm.view());
        }
        drop(refl_dm);

        let bias_dm: Dm<f32, Sl, m![Width64Out % 16]> = biases[stage].to_dm(&mut device.tdma);
        let bias_vrf: Vrf<f32, Sl, m![Width64Out % 16]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![Width64Out % 16 / 8], m![Width64Out % 8]>()
            .collect::<m![Width64Out % 16 / 8], m![Width64Out % 8]>()
            .to_vrf();
        let w_dm: Dm<bf16, Sl, m![Width64Out % 16, Tap3, Width64]> =
            weights[stage].to_dm(&mut device.tdma);
        let w_trf: Trf<
            bf16, Sl,
            m![Width64Out % 8],
            m![Width64Out % 16 / 8, Tap3, Width64 / 16, Width64 % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Width64Out % 8, Width64Out % 16 / 8, Tap3, Width64 / 16], m![Width64 % 16]>()
            .collect::<m![Width64Out % 8, Width64Out % 16 / 8, Tap3, Width64 / 16], m![Width64 % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        let hl_dm: Dm<bf16, Sl, m![R % ({ RwAx<R> }) = 4, Width64]> = framed
            .view()
            .tile::<m![Groups66], 64, m![Groups66 = 64 # 66, R % ({ RwAx<R> }), Width64]>(0)
            .tile::<m![R % ({ RwAx<R> })], 4, m![
                Groups66 = 64 # 66,
                R % ({ RwAx<R> }) = 4 # ({ RwAx<R> }),
                Width64
            ]>(RW - 4)
            .to_dm(&mut device.tdma);
        let hl_ext: Dm<bf16, Sl, m![Ext = 4, Width64]> = unsafe { hl_dm.reshape() };
        let b_dm: Dm<bf16, Sl, m![R % ({ RwAx<R> }), Width64]> = framed
            .view()
            .tile::<m![Groups66], 64, m![Groups66 = 64 # 66, R % ({ RwAx<R> }), Width64]>(1)
            .to_dm(&mut device.tdma);
        let b_ext: Dm<bf16, Sl, m![Ext = { RW }, Width64]> = unsafe { b_dm.reshape() };
        let hr_dm: Dm<bf16, Sl, m![R % ({ RwAx<R> }) = 4, Width64]> = framed
            .view()
            .tile::<m![Groups66], 64, m![Groups66 = 64 # 66, R % ({ RwAx<R> }), Width64]>(2)
            .tile::<m![R % ({ RwAx<R> })], 4, m![
                Groups66 = 64 # 66,
                R % ({ RwAx<R> }) = 4 # ({ RwAx<R> }),
                Width64
            ]>(0)
            .to_dm(&mut device.tdma);
        let hr_ext: Dm<bf16, Sl, m![Ext = 4, Width64]> = unsafe { hr_dm.reshape() };

        let mut ext_dm: Dm<bf16, Sl, m![Ext, Width64]> = DmTensor::new();
        dm_copy_bf16!(
            device,
            hl_ext.view(),
            ext_dm
                .view_mut()
                .tile::<m![Ext], 4, m![Ext = 4 #{!} Ext, Width64]>(0),
            m![Ext = 4, Width64 / 16],
            m![Width64 % 16]
        );
        drop(hl_ext);
        dm_copy_bf16!(
            device,
            b_ext.view(),
            ext_dm
                .view_mut()
                .tile::<m![Ext], RW, m![Ext = { RW } #{!} Ext, Width64]>(4),
            m![Ext = { RW }, Width64 / 16],
            m![Width64 % 16]
        );
        drop(b_ext);
        dm_copy_bf16!(
            device,
            hr_ext.view(),
            ext_dm
                .view_mut()
                .tile::<m![Ext], 4, m![Ext = 4 #{!} Ext, Width64]>(4 + RW),
            m![Ext = 4, Width64 / 16],
            m![Width64 % 16]
        );
        drop(hr_ext);

        let mut col3_ext: Dm<bf16, Sl, m![Tap3, Ext = { RW }, Width64]> = DmTensor::new();
        #[unroll]
        for tap in 0..3 {
            dm_copy_bf16!(
                device,
                ext_dm
                    .view()
                    .tile::<m![Ext], RW, m![Ext = { RW } # Ext, Width64]>(4 - D + tap * D),
                col3_ext
                    .view_mut()
                    .tile::<m![Tap3], 1, m![Tap3 = 1 #{!} 3, Ext = { RW }, Width64]>(tap),
                m![Ext = { RW }, Width64 / 16],
                m![Width64 % 16]
            );
        }
        drop(ext_dm);

        let col3: Dm<bf16, Sl, m![Tap3, R % ({ RwAx<R> }), Width64]> =
            unsafe { col3_ext.reshape() };
        let out_dm_out: Dm<bf16, Sl, m![R % ({ RwAx<R> }), Width64Out % 16]> = device
            .main
            .begin(col3.view())
            .fetch::<m![R % ({ RwAx<R> }), Width64Out % 16 / 8, Tap3, Width64 / 16], m![Width64 % 16]>()
            .collect::<m![R % ({ RwAx<R> }), Width64Out % 16 / 8, Tap3, Width64 / 16], m![Width64 % 16 # 16]>()
            .contract_outer::<
                m![R % ({ RwAx<R> }), Width64Out % 16 / 8, Tap3, Width64 / 16],
                m![Width64 % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![R % ({ RwAx<R> }), Width64Out % 16 / 8]>()
            .contract_lane::<m![R % ({ RwAx<R> }), Width64Out % 16 / 8], m![Width64Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
            .cast::<bf16, m![Width64Out % 8 # 16]>()
            .commit_trim::<m![Width64Out % 8]>()
            .commit();
        drop(col3);

        let out_dm: Dm<bf16, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> =
            unsafe { out_dm_out.reshape() };
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            outs.view_mut()
                .tile::<m![Parts8], 1, m![Parts8 = 1 #{!} 8, R, Width64]>(p),
        );

        if p + 1 < PARTS {
            let next_dm: Dm<bf16, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> = parts
                .view()
                .tile::<m![Parts8], 1, m![Parts8 = 1 # 8, R, Width64]>(p + 1)
                .to_dm(&mut device.tdma);
            let out_vrf: Vrf<f32, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> = device
                .sub
                .begin(out_dm.view())
                .fetch::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                .to_vrf();
            let sum_dm: Dm<bf16, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> = device
                .main
                .begin(next_dm.view())
                .fetch::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &out_vrf)
                .vector_final()
                .cast::<bf16, m![Width64 % 8 # 16]>()
                .commit_trim::<m![Width64 % 8]>()
                .commit();
            let sum_66: Dm<bf16, SlIn66, m![R % ({ RwAx<R> }), Width64 % 16]> =
                unsafe { sum_dm.reshape() };
            sum_66.view().to_hbm_view(
                &mut device.tdma,
                framed.view_mut().tile::<m![Groups66], 64, m![
                    Groups66 = 64 #{!} 66,
                    R % ({ RwAx<R> }),
                    Width64
                ]>(1),
            );
        }
    }

    outs
}

fn run_tdnn1<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &Hbm<bf16, m![Parts8, Channels / 64, Width64, Channels % 64]>,
    bias: &Hbm<f32, m![Parts8, Width64]>,
    x_in: &Hbm<bf16, m![R, Channels]>,
) -> Hbm<bf16, m![Parts8, R, Width64]> {
    type RwAx<T> = Div<T, 4>;
    type Sl<T> = m![T / ({ RwAx<T> }), Parts8, Channels / 64];
    type SrcSl<T> = m![T / ({ RwAx<T> }), T % 8, Channels / 64];
    type Red<T> = m![T / ({ RwAx<T> }), Parts8, 1 # 8];

    let (bias_vrf, w_trf) = load_bias_and_trf!(
        device, weight, bias,
        sl: Sl<T>, red: Red<T>,
        w_dm: m![Width64, Channels % 64], w_fetch: m![Width64 / 8, Channels % 64 / 16],
        b_dm: m![Width64], b_lanes: m![Width64 / 8],
        in_ax: Channels, out_ax: Width64
    );
    let x_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x_in.view().reshape() };
    let mut out_tiled: Hbm<bf16, m![Parts8, { Tiles<R, T> }, T, Width64]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let x_src: Dm<bf16, SrcSl<T>, m![T % ({ RwAx<T> }) / 8, Channels % 64]> =
            tile_rt!(x_tiled, at, R, T, Channels).to_dm(&mut device.tdma);
        let out_dm: Dm<bf16, Red<T>, m![T % ({ RwAx<T> }) / 8, T % 8, Width64]> = broadcast1_body!(
            device, x_src, w_trf, bias_vrf,
            sl: Sl<T>, red: Red<T>, slice1: 8,
            fetch: m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16],
            sw: m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16, T % 8],
            outer: m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16, T % 8, Width64 / 8],
            time: m![T % ({ RwAx<T> }) / 8, T % 8, Width64 / 8],
            in_ax: Channels, out_ax: Width64, mode: bf16_relu
        );
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                Parts8,
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Width64
            ]>(at),
        );
    }
    unsafe { out_tiled.reshape() }
}

fn run_tdnn2<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &Hbm<bf16, m![Channels / 64, Parts8, Channels % 64, Width64]>,
    bias: &Hbm<f32, m![Channels]>,
    outs: &Hbm<bf16, m![Parts8, R, Width64]>,
) -> Hbm<bf16, m![R, Channels]> {
    type RwAx<T> = Div<T, 4>;
    type Sl<T> = m![T / ({ RwAx<T> }), Channels / 64, Parts8];
    type SrcSl<T> = m![T / ({ RwAx<T> }), T % 8, Parts8];
    type Red<T> = m![T / ({ RwAx<T> }), Channels / 64, 1 # 8];

    let (bias_vrf, w_trf) = load_bias_and_trf!(
        device, weight, bias,
        sl: Sl<T>, red: Red<T>,
        w_dm: m![Channels % 64, Width64], w_fetch: m![Channels % 64 / 8, Width64 / 16],
        b_dm: m![Channels % 64], b_lanes: m![Channels % 64 / 8],
        in_ax: Width64, out_ax: Channels
    );
    let outs_tiled: HbmV<'_, bf16, m![Parts8, { Tiles<R, T> }, T, Width64]> =
        unsafe { outs.view().reshape() };
    let mut after_tiled: Hbm<bf16, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let x_src: Dm<bf16, SrcSl<T>, m![T % ({ RwAx<T> }) / 8, Width64]> =
            outs_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![Parts8, { Tiles<R, T> } = 1 # ({ Tiles<R, T> }), T, Width64]>(at)
                .to_dm(&mut device.tdma);
        let out_dm: Dm<bf16, Red<T>, m![T % ({ RwAx<T> }) / 8, T % 8, Channels % 64]> = broadcast1_body!(
            device, x_src, w_trf, bias_vrf,
            sl: Sl<T>, red: Red<T>, slice1: 8,
            fetch: m![T % ({ RwAx<T> }) / 8, Width64 / 16],
            sw: m![T % ({ RwAx<T> }) / 8, Width64 / 16, T % 8],
            outer: m![T % ({ RwAx<T> }) / 8, Width64 / 16, T % 8, Channels % 64 / 8],
            time: m![T % ({ RwAx<T> }) / 8, T % 8, Channels % 64 / 8],
            in_ax: Width64, out_ax: Channels, mode: bf16_relu
        );
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut after_tiled.view_mut(), at, R, T, Channels),
        );
    }
    unsafe { after_tiled.reshape() }
}

pub(super) fn run_mfa_group<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<
        bf16,
        Chip,
        m![
            ChannelsOut / 64,
            Channels / 64,
            ChannelsOut % 64,
            Three,
            Channels % 64
        ],
    >,
    bias: &Hbm<f32, m![ChannelsOut]>,
    inputs: [&Hbm<bf16, m![R, Channels]>; 3],
) -> Hbm<bf16, m![R, Channels]> {
    type RwAx<T> = Div<T, 4>;
    type Sl<T> = m![T / ({ RwAx<T> }), ChannelsOut / 64, Channels / 64];
    type SrcSl<T> = m![T / ({ RwAx<T> }), T % 8, Channels / 64];
    type Red<T> = m![T / ({ RwAx<T> }), ChannelsOut / 64, 1 # 8];

    let (bias_vrf, w_trf) = load_bias_and_trf!(
        device, weight, bias,
        sl: Sl<T>, red: Red<T>,
        w_dm: m![ChannelsOut % 64, Three, Channels % 64],
        w_fetch: m![ChannelsOut % 64 / 8, Three, Channels % 64 / 16],
        b_dm: m![ChannelsOut % 64], b_lanes: m![ChannelsOut % 64 / 8],
        in_ax: Channels, out_ax: ChannelsOut
    );
    let in_tiled: [HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]>; 3] = [
        unsafe { inputs[0].view().reshape() },
        unsafe { inputs[1].view().reshape() },
        unsafe { inputs[2].view().reshape() },
    ];
    let mut out_tiled: Hbm<bf16, m![{ Tiles<R, T> }, T, ChannelsOut]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let mut col3_src: Dm<bf16, SrcSl<T>, m![Three, T % ({ RwAx<T> }) / 8, Channels % 64]> =
            DmTensor::new();
        #[unroll]
        for s in 0..3 {
            tile_rt!(in_tiled[s], at, R, T, Channels)
                .to_dm_view(
                    &mut device.tdma,
                    col3_src.view_mut().tile::<m![Three], 1, m![Three = 1 #{!} 3, T % ({ RwAx<T> }) / 8, Channels % 64]>(s),
                );
        }
        let out_dm: Dm<bf16, Red<T>, m![T % ({ RwAx<T> }) / 8, T % 8, ChannelsOut % 64]> = broadcast1_body!(
            device, col3_src, w_trf, bias_vrf,
            sl: Sl<T>, red: Red<T>, slice1: 8,
            fetch: m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16],
            sw: m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16, T % 8],
            outer: m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16, T % 8, ChannelsOut % 64 / 8],
            time: m![T % ({ RwAx<T> }) / 8, T % 8, ChannelsOut % 64 / 8],
            in_ax: Channels, out_ax: ChannelsOut, mode: bf16_relu
        );
        drop(col3_src);
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut out_tiled.view_mut(), at, R, T, ChannelsOut),
        );
    }
    unsafe { out_tiled.reshape() }
}
