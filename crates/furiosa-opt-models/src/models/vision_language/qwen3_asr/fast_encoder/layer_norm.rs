//! In-DM 512-slice LayerNorm directly on `Hidden32<W>` with `g=1` preload overlap.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::span::WindowSpan;
use super::types::{Hidden32, LN_EPS, Layers24, Ln4, LnGroups32, Width, WinKeys};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::convolution::asr_conv::fetch_vrf_f32;
use crate::tensor::parallel::Chip;

#[derive(Clone, Debug)]
pub(super) struct LnGroupsAxis<W>(PhantomData<W>);

impl<W: WindowSpan> AxisName for LnGroupsAxis<W> {
    const NAME: Ident = Ident::new("LnGroups");
    const SIZE: usize = W::WINDOWS / W::LnBatch::SIZE;
}

pub(super) type LnG<W> = Symbol<LnGroupsAxis<W>>;
pub(super) type LnCl = m![WinKeys / 64];
pub(super) type LnSl = m![WinKeys % 64 / 8, Width / 32];
pub(super) type LnAllRed = m![WinKeys % 64 / 8, LnGroups32];
pub(super) type LnParamVrf = VrfTensor<f32, Chip, LnCl, LnSl, m![Width % 32]>;
pub(super) type LnAllDm = DmTensor<bf16, Chip, LnCl, LnSl, m![Layers24, Ln4, Width % 32]>;

/// LayerNorm affine parameters held in HBM (`ln_post`); tower layers use hoisted `LnAllDm`.
#[derive(DeviceSend)]
pub struct FastLayerNorm {
    pub weight: HbmTensor<bf16, Chip, m![Width]>,
    pub bias: HbmTensor<bf16, Chip, m![Width]>,
}

impl FastLayerNorm {
    pub(super) fn load(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let w = cx.field("weight", "weight", |cx| cx.floats(from, &[Width::SIZE]))?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
        Ok(Self {
            weight: cx.field("w", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![Width]>::from_vec(w.into_iter().map(bf16::from_f32)),
                )
            })?,
            bias: cx.field("b", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![Width]>::from_vec(b.into_iter().map(bf16::from_f32)),
                )
            })?,
        })
    }

    pub(super) fn forward_hidden32<W: WindowSpan, N>(
        &self,
        device: &mut Device,
        input: &Hidden32<W>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<W>, N) {
        let w_dm: DmTensor<bf16, Chip, LnCl, LnSl, m![Width % 32]> =
            self.weight.to_dm(&mut device.tdma);
        let w_vrf: LnParamVrf = fetch_vrf_f32!(
            device,
            w_dm.view(),
            fetch = m![Width % 32 / 16],
            collect = m![Width % 32 / 8],
            ax = Width,
        );
        drop(w_dm);

        let b_dm: DmTensor<bf16, Chip, LnCl, LnSl, m![Width % 32]> =
            self.bias.to_dm(&mut device.tdma);
        let b_vrf: LnParamVrf = fetch_vrf_f32!(
            device,
            b_dm.view(),
            fetch = m![Width % 32 / 16],
            collect = m![Width % 32 / 8],
            ax = Width,
        );
        drop(b_dm);

        let (out, next, ()) =
            forward_hidden32_vrf::<W, _, _>(device, |_| (w_vrf, b_vrf), input, prefetch, |_, _| ());
        (out, next)
    }
}

macro_rules! ln_reduce_moment {
    ($device:expr, $x_dm:expr, $W:ident $(, var = $mean_vrf:expr)?) => {
        $device
            .main
            .begin($x_dm.view())
            .fetch::<m![{ Symbol<$W::LnBatch> }, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<$W::LnBatch> }, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<$W::LnBatch> }, WinKeys % 8, Width % 32 / 4],
                m![Width % 4],
            >()
            $(
                .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            )?
            .vector_intra_slice_reduce::<Width, m![{ Symbol<$W::LnBatch> }, WinKeys % 8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div(const { Width::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<LnAllRed, m![{ Symbol<$W::LnBatch> }, WinKeys % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
}

pub(super) fn load_ln_layer_vrf(
    device: &mut Device,
    dm: &LnAllDm,
    layer_idx: usize,
    slot: usize,
) -> LnParamVrf {
    fetch_vrf_f32!(
        device,
        dm.view()
            .tile::<m![Layers24], 1, m![Layers24 = 1 # 24, Ln4, Width % 32]>(layer_idx)
            .tile::<m![Ln4], 1, m![Layers24 = 1 # 24, Ln4 = 1 # 4, Width % 32]>(slot),
        fetch = m![Width % 32 / 16],
        collect = m![Width % 32 / 8],
        ax = Width,
    )
}

pub(super) fn forward_hidden32_vrf<W: WindowSpan, N, P>(
    device: &mut Device,
    load_params: impl FnOnce(&mut Device) -> (LnParamVrf, LnParamVrf),
    input: &Hidden32<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
    preload: impl FnOnce(
        &mut Device,
        &HbmTensorView<'_, bf16, Chip, m![{ Symbol<W::Wins> }, Width / 32, WinKeys, Width % 32]>,
    ) -> P,
) -> (Hidden32<W>, N, P) {
    type TileDm<W> = DmTensor<
        bf16,
        Chip,
        LnCl,
        LnSl,
        m![{ Symbol<<W as WindowSpan>::LnBatch> }, WinKeys % 8, Width % 32],
    >;
    type StatDm<W> = DmTensor<
        f32,
        Chip,
        LnCl,
        LnSl,
        m![{ Symbol<<W as WindowSpan>::LnBatch> }, WinKeys % 8, 1 # 8],
    >;
    type StatVrf<W> = VrfTensor<
        f32,
        Chip,
        LnCl,
        LnSl,
        m![{ Symbol<<W as WindowSpan>::LnBatch> }, WinKeys % 8, 1 # 8],
    >;

    let in_g: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ LnG<W> }, { Symbol<W::LnBatch> }, Width / 32, WinKeys, Width % 32],
    > = unsafe { input.view().reshape() };
    let load_g = |device: &mut Device, g: usize, dst: &mut TileDm<W>| {
        in_g.tile::<LnG<W>, 1, m![
            { LnG<W> } = 1 # ({ LnG<W> }),
            { Symbol<W::LnBatch> },
            Width / 32,
            WinKeys,
            Width % 32
        ]>(g)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };

    let mut x0: TileDm<W> = DmTensor::new();
    let mut y0: TileDm<W> = DmTensor::new();
    load_g(device, 0, &mut x0);
    // Overlap `sub` VRF fetch of hoisted LN params with `load_g(0)` DMA.
    let (w_vrf, b_vrf) = load_params(device);

    let norm_one = |device: &mut Device, x_dm: &TileDm<W>, y_dm: &mut TileDm<W>| {
        let mean_red: DmTensor<
            f32,
            Chip,
            LnCl,
            LnAllRed,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = ln_reduce_moment!(device, x_dm, W);
        let mean_dm: StatDm<W> = unsafe { mean_red.reshape() };
        let mean_vrf: StatVrf<W> = device
            .sub
            .begin(mean_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .to_vrf();
        drop(mean_dm);

        let var_red: DmTensor<
            f32,
            Chip,
            LnCl,
            LnAllRed,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = ln_reduce_moment!(device, x_dm, W, var = &mean_vrf);
        let var_dm: StatDm<W> = unsafe { var_red.reshape() };
        let rstd_vrf: StatVrf<W> = device
            .sub
            .begin(var_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, LN_EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(var_dm);

        device
            .main
            .begin(x_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 4],
                m![Width % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
            .vector_widen_concat::<
                m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 8],
                m![Width % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit_view(y_dm.view_mut());
        drop(mean_vrf);
        drop(rstd_vrf);
    };

    let mut out_g: HbmTensor<
        bf16,
        Chip,
        m![{ LnG<W> }, { Symbol<W::LnBatch> }, Width / 32, WinKeys, Width % 32],
    > = HbmTensor::new();
    let store_g = |device: &mut Device,
                   y_dm: &TileDm<W>,
                   out_g: &mut HbmTensor<
        bf16,
        Chip,
        m![{ LnG<W> }, { Symbol<W::LnBatch> }, Width / 32, WinKeys, Width % 32],
    >,
                   g: usize| {
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out_g.view_mut().tile::<LnG<W>, 1, m![
                { LnG<W> } = 1 #{!} ({ LnG<W> }),
                { Symbol<W::LnBatch> },
                Width / 32,
                WinKeys,
                Width % 32
            ]>(g),
        );
    };

    if const { LnGroupsAxis::<W>::SIZE == 1 } {
        let next = prefetch(device);
        norm_one(device, &x0, &mut y0);
        store_g(device, &y0, &mut out_g, 0);
        drop(w_vrf);
        drop(b_vrf);
        let out: Hidden32<W> = unsafe { out_g.reshape() };
        let pre = preload(device, &out.view());
        (out, next, pre)
    } else {
        let mut x1: TileDm<W> = DmTensor::new();
        let mut y1: TileDm<W> = DmTensor::new();
        load_g(device, 1, &mut x1);
        norm_one(device, &x0, &mut y0);
        store_g(device, &y0, &mut out_g, 0);
        drop(x0);
        drop(y0);
        let next = prefetch(device);
        // Overlap `qkv`/`fc1` pair-0 `load_in` (`8.8k` on TDMA, reading already-stored windows 0..2)
        // with `norm_one(1)` (`6.5k` on `main`).
        let pre = {
            let out_ref: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![{ Symbol<W::Wins> }, Width / 32, WinKeys, Width % 32],
            > = unsafe { out_g.view().reshape() };
            preload(device, &out_ref)
        };
        norm_one(device, &x1, &mut y1);
        store_g(device, &y1, &mut out_g, 1);
        drop(w_vrf);
        drop(b_vrf);
        (unsafe { out_g.reshape() }, next, pre)
    }
}
