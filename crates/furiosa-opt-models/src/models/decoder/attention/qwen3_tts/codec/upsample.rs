//! Codec upsampling stages (`Upsample`, `ConvNeXtPe4`, `UpsamplePe4`, and framed 4-PE depthwise
//! 7-tap convolution + LayerNorm).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::normalization::LayerNorm;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::base::{CONVNEXT_LN_EPS, ConvNeXtBase, EPSILON, UpsampleBase};
use super::*;

// ---------------------------------------------------------------------------

/// Packed 4-PE ConvNeXt block.
#[derive(DeviceSend)]
pub struct ConvNeXtPe4 {
    pub dw_weight: [HbmTensor<bf16, Chip, m![Latent]>; TAPS],
    pub dw_bias: HbmTensor<f32, Chip, m![Latent]>,
    pub norm_weight: HbmTensor<bf16, Chip, m![Latent]>,
    pub norm_bias: HbmTensor<bf16, Chip, m![Latent]>,
    pub pwconv1: CausalConv<Latent, Expanded, Tap1>,
    pub pwconv2: CausalConv<Expanded, Latent, Tap1>,
}

/// Packed 4-PE upsampler.
#[derive(DeviceSend)]
pub struct UpsamplePe4Weights {
    pub transpose: CausalConv<Latent, Phases, Tap1>,
    pub block: ConvNeXtPe4,
}

/// Topology-dispatched upsampler (keeps `waveform.upsample: [Upsample; 2]` for tests).
pub struct Upsample {
    pub base: Option<UpsampleBase>,
    pub pe4: Option<UpsamplePe4Weights>,
}

#[derive(Clone, Debug)]
struct HalfRows<R>(PhantomData<R>);
impl<R: AxisName> AxisName for HalfRows<R> {
    const NAME: Ident = Ident::new("HalfRows");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(2));
        R::SIZE / 2
    };
}

#[derive(Clone, Debug)]
struct QuarterRows<R>(PhantomData<R>);
impl<R: AxisName> AxisName for QuarterRows<R> {
    const NAME: Ident = Ident::new("QuarterRows");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(4));
        R::SIZE / 4
    };
}

#[derive(Clone, Debug)]
struct DwWavesPe4;
impl AxisName for DwWavesPe4 {
    const NAME: Ident = Ident::new("DwWavesPe4");
    const SIZE: usize = 2;
}

type DwCl = m![{ Symbol<ClusterOf<1>> }];
type DwSl<R> = m![[{ Symbol<HalfRows<R>> } / ({ Symbol<QuarterRows<R>> }), Latent / 8] # 256];
type DwStatSl<R> = m![[{ Symbol<HalfRows<R>> } / ({ Symbol<QuarterRows<R>> }), 1 # ({ Symbol<LatentGroups128> })] # 256];
type DwRows<R> = m![{ Symbol<HalfRows<R>> } % ({ Symbol<QuarterRows<R>> })];
type DwDm<T, R, E> = DmTensor<T, Chip, DwCl, DwSl<R>, E>;
type DwVrf<T, R, E> = VrfTensor<T, Chip, DwCl, DwSl<R>, E>;

/// Single-launch 4-PE `upsample[0] -> upsample[1]` (`[R, Latent] -> [4*R, Latent]`).
#[derive(DeviceSend)]
pub struct UpsamplePe4<
    'a,
    R2: AxisName,
    R4: AxisName,
    TTile0: causal::FramedSlice,
    CTile0: causal::FramedSlice,
    H2: causal::FramedSlice,
    TTile1: causal::FramedSlice,
    CTile1: causal::FramedSlice,
    H4: causal::FramedSlice,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
> {
    pub first: &'a UpsamplePe4Weights,
    pub second: &'a UpsamplePe4Weights,
    pub marker: PhantomData<(R2, R4, TTile0, CTile0, H2, TTile1, CTile1, H4)>,
}

impl<
    X,
    R2: AxisName,
    R4: AxisName,
    TTile0: causal::FramedSlice,
    CTile0: causal::FramedSlice,
    H2: causal::FramedSlice,
    TTile1: causal::FramedSlice,
    CTile1: causal::FramedSlice,
    H4: causal::FramedSlice,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
> !Op<X>
    for UpsamplePe4<
        '_,
        R2,
        R4,
        TTile0,
        CTile0,
        H2,
        TTile1,
        CTile1,
        H4,
        PAD_P0,
        PAD2,
        PAD_P1,
        PAD4,
        QR2,
        QR4,
    >
{
}

impl<
    'x,
    R: AxisName,
    R2: AxisName,
    R4: AxisName,
    TTile0: causal::FramedSlice,
    CTile0: causal::FramedSlice,
    H2: causal::FramedSlice,
    TTile1: causal::FramedSlice,
    CTile1: causal::FramedSlice,
    H4: causal::FramedSlice,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
    E,
> Module<&'x HbmTensor<bf16, Chip, m![R, Latent]>, E, &mut ()>
    for UpsamplePe4<
        '_,
        R2,
        R4,
        TTile0,
        CTile0,
        H2,
        TTile1,
        CTile1,
        H4,
        PAD_P0,
        PAD2,
        PAD_P1,
        PAD4,
        QR2,
        QR4,
    >
{
    type Output = HbmTensor<bf16, Chip, m![R4, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![R, Latent]>,
    ) -> Self::Output {
        use causal::{
            Pad8, run_dense1_into_framed_pe4, run_dense1_res_from_framed_pe4, zero_lead_at_pe4,
        };
        const {
            assert!(R2::SIZE == 2 * R::SIZE && R4::SIZE == 2 * R2::SIZE);
            assert!(PAD2 == 2 * PAD_P0 && PAD4 == 2 * PAD_P1);
        }
        macro_rules! run_upsample_stage {
            ($up:expr, $rin:ty, $rout:ty, $ttile:ty, $ctile:ty, $half:ty, $pad_p:expr, $pad:expr, $qr:expr, $inp:expr) => {{
                let mut phased: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<$rin, $pad_p>> }, Phases]> =
                    HbmTensor::new();
                run_dense1_into_framed_pe4::<$rin, FramedAxis<$rin, $pad_p>, Latent, Phases, Tap1, $ttile, $pad_p>(
                    device, &$up.transpose, $inp, &mut phased,
                );
                let mut buf: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<$rout, $pad>> }, Latent]> =
                    unsafe { phased.reshape() };
                zero_lead_at_pe4::<FramedAxis<$rout, $pad>, Pad8, Latent>(device, &mut buf, $pad - 8);
                let normed = run_depthwise_conv7_norm_framed_pe4::<$rout, FramedAxis<$rout, $pad>, $half, $pad, $qr>(
                    device, &$up.block, &buf,
                );
                let wide = Op::forward(
                    &CausalDense1Gelu2x::<Latent, Expanded, Tap1, $ctile, 1> {
                        conv: &$up.block.pwconv1,
                        tile: PhantomData,
                    },
                    &mut *device,
                    &normed,
                );
                drop(normed);
                let out = run_dense1_res_from_framed_pe4::<$rout, FramedAxis<$rout, $pad>, Expanded, Latent, Tap1, $ctile, $pad>(
                    device, &$up.block.pwconv2, &wide, &buf,
                );
                drop(wide);
                drop(buf);
                out
            }};
        }
        let x2 = run_upsample_stage!(self.first, R, R2, TTile0, CTile0, H2, PAD_P0, PAD2, QR2, x);
        let x4 = run_upsample_stage!(
            self.second,
            R2,
            R4,
            TTile1,
            CTile1,
            H4,
            PAD_P1,
            PAD4,
            QR4,
            &x2
        );
        drop(x2);
        x4
    }
}

impl Upsample {
    pub(super) fn read(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: &str,
    ) -> Result<Self, LoadError> {
        let (latent, expanded) = (Latent::SIZE, Expanded::SIZE);
        let at = format!("upsample.{at}");
        let tw = floats(
            cx,
            from,
            &format!("{at}.0.conv.weight"),
            &[latent, latent, 2],
        )?;
        let tb = floats(cx, from, &format!("{at}.0.conv.bias"), &[latent])?;
        let b_at = format!("{at}.1");
        let dw_w = floats(
            cx,
            from,
            &format!("{b_at}.dwconv.conv.weight"),
            &[latent, 1, TAPS],
        )?;
        let dw_b = floats(cx, from, &format!("{b_at}.dwconv.conv.bias"), &[latent])?;
        let ln_w = floats(cx, from, &format!("{b_at}.norm.weight"), &[latent])?;
        let ln_b = floats(cx, from, &format!("{b_at}.norm.bias"), &[latent])?;
        let pw1_w = floats(
            cx,
            from,
            &format!("{b_at}.pwconv1.weight"),
            &[expanded, latent],
        )?;
        let pw1_b = floats(cx, from, &format!("{b_at}.pwconv1.bias"), &[expanded])?;
        let gamma = floats(cx, from, &format!("{b_at}.gamma"), &[latent])?;
        let pw2_w = floats(
            cx,
            from,
            &format!("{b_at}.pwconv2.weight"),
            &[latent, expanded],
        )?;
        let pw2_b = floats(cx, from, &format!("{b_at}.pwconv2.bias"), &[latent])?;

        let vec_bf16 = |values: &[f32]| {
            HostTensor::<bf16, m![Latent]>::from_vec(
                values
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect::<Vec<_>>(),
            )
        };
        if cx.is_pe4() {
            let transpose = CausalConv::<Latent, Phases, Tap1>::pack(
                cx,
                |out, _, inp| tw[(inp * latent + out % latent) * 2 + out / latent],
                |out| tb[out % latent],
            )?;
            let mut dw_weight = Vec::with_capacity(TAPS);
            for tap in 0..TAPS {
                let vals: Vec<bf16> = (0..latent)
                    .map(|c| bf16::from_f32(dw_w[c * TAPS + tap]))
                    .collect();
                dw_weight.push(HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![Latent]>::from_vec(vals),
                )?);
            }
            let block = ConvNeXtPe4 {
                dw_weight: dw_weight.try_into().unwrap_or_else(|_| unreachable!()),
                dw_bias: HbmTensor::load(cx, HostTensor::<f32, m![Latent]>::from_vec(dw_b))?,
                norm_weight: HbmTensor::load(cx, vec_bf16(&ln_w))?,
                norm_bias: HbmTensor::load(cx, vec_bf16(&ln_b))?,
                pwconv1: CausalConv::<Latent, Expanded, Tap1>::pack(
                    cx,
                    |o, _, i| pw1_w[o * latent + i],
                    |o| pw1_b[o],
                )?,
                pwconv2: CausalConv::<Expanded, Latent, Tap1>::pack(
                    cx,
                    |o, _, i| 0.5 * gamma[o] * pw2_w[o * expanded + i],
                    |o| gamma[o] * pw2_b[o],
                )?,
            };
            Ok(Self {
                base: None,
                pe4: Some(UpsamplePe4Weights { transpose, block }),
            })
        } else {
            let [transpose] = taps::<1, Latent, Phases>(
                cx,
                |_, out, inp| Some(tw[(inp * latent + out % latent) * 2 + out / latent]),
                |out| Some(tb[out % latent]),
            )?;
            let dwconv = taps::<TAPS, Latent, LatentOut>(
                cx,
                |tap, out, inp| (out == inp).then(|| dw_w[out * TAPS + tap]),
                |out| Some(dw_b[out]),
            )?;
            let norm = LayerNorm::new(
                HbmTensor::load(cx, vec_bf16(&ln_w))?,
                HbmTensor::load(cx, vec_bf16(&ln_b))?,
                HbmTensor::load(
                    cx,
                    HostTensor::<f32, m![1]>::from_vec(vec![f32::from_bits(EPSILON as u32)]),
                )?,
            );
            let [pwconv1] = taps::<1, Latent, Expanded>(
                cx,
                |_, o, i| Some(pw1_w[o * latent + i]),
                |o| Some(pw1_b[o]),
            )?;
            let [pwconv2] = taps::<1, Expanded, Latent>(
                cx,
                |_, o, i| Some(gamma[o] * pw2_w[o * expanded + i]),
                |o| Some(gamma[o] * pw2_b[o]),
            )?;
            Ok(Self {
                base: Some(UpsampleBase {
                    transpose,
                    block: ConvNeXtBase {
                        dwconv,
                        norm,
                        pwconv1,
                        pwconv2,
                    },
                }),
                pe4: None,
            })
        }
    }
}

/// Framed 4-PE `DepthwiseConv7Norm`: hoists 7 depthwise weights to VRF and slides DM once per wave.
fn run_depthwise_conv7_norm_framed_pe4<
    R: AxisName,
    FR: AxisName,
    Half: causal::FramedSlice,
    const PAD: usize,
    const QR: usize,
>(
    device: &mut Device,
    block: &ConvNeXtPe4,
    in_buf: &HbmTensor<bf16, Chip, m![FR, Latent]>,
) -> HbmTensor<bf16, Chip, m![R, Latent]> {
    const {
        assert!(
            Half::SIZE == HalfRows::<R>::SIZE && R::SIZE == DwWavesPe4::SIZE * HalfRows::<R>::SIZE
        );
        assert!(FR::SIZE.is_multiple_of(Half::SIZE) && PAD >= 8);
        assert!(
            QR == QuarterRows::<R>::SIZE && QR.is_multiple_of(8) && FR::SIZE.is_multiple_of(QR)
        );
    }
    type DwExt<const Q: usize> = Symbol<causal::ExtRow7<8, Q>>;

    let bias_dm: DwDm<f32, R, m![Latent % 8]> = block.dw_bias.to_dm(&mut device.tdma);
    let bias_vrf: DwVrf<f32, R, m![Latent % 8]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![1], m![Latent % 8]>()
        .collect::<m![1], m![Latent % 8]>()
        .to_vrf();
    drop(bias_dm);

    let load_bf16_vrf = |dev: &mut Device,
                         w: &HbmTensor<bf16, Chip, m![Latent]>|
     -> DwVrf<f32, R, m![Latent % 8]> {
        let dm: DwDm<bf16, R, m![Latent % 8]> = w.to_dm(&mut dev.tdma);
        dev.sub
            .begin(dm.view())
            .fetch::<m![1], m![Latent % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![1], m![Latent % 8]>()
            .to_vrf()
    };
    let ln_w_vrf = load_bf16_vrf(device, &block.norm_weight);
    let ln_b_vrf = load_bf16_vrf(device, &block.norm_bias);
    let w_vrfs = [
        load_bf16_vrf(device, &block.dw_weight[0]),
        load_bf16_vrf(device, &block.dw_weight[1]),
        load_bf16_vrf(device, &block.dw_weight[2]),
        load_bf16_vrf(device, &block.dw_weight[3]),
        load_bf16_vrf(device, &block.dw_weight[4]),
        load_bf16_vrf(device, &block.dw_weight[5]),
        load_bf16_vrf(device, &block.dw_weight[6]),
    ];

    let mut out_hbm: HbmTensor<
        bf16,
        Chip,
        m![DwWavesPe4, { Symbol<ClusterOf<1>> }, { Symbol<HalfRows<R>> }, Latent],
    > = HbmTensor::new();

    for wave in 0..DwWavesPe4::SIZE {
        let halo_view: HbmTensorView<'_, bf16, Chip, m![{ Symbol<HalfRows<R>> } # FR, Latent]> =
            unsafe { Half::slice_framed(in_buf, PAD - 8 + wave * Half::SIZE).reshape() };
        let h_dm: DwDm<bf16, R, m![{ DwExt<QR> } = 8, Latent % 8]> = if const { QR == 8 } {
            let dm: DwDm<bf16, R, m![{ DwRows<R> }, Latent % 8]> =
                halo_view.to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        } else {
            let dm: DwDm<bf16, R, m![{ Symbol<HalfRows<R>> } % ({ Symbol<QuarterRows<R>> }) = 8, Latent % 8]> = halo_view
                .tile::<DwRows<R>, 8, m![
                    { Symbol<HalfRows<R>> } / ({ Symbol<QuarterRows<R>> }) # ({ Symbol<causal::DivAxis<FR, QuarterRows<R>>> }),
                    { Symbol<HalfRows<R>> } % ({ Symbol<QuarterRows<R>> }) = 8 # ({ Symbol<QuarterRows<R>> }),
                    Latent
                ]>(0)
                .to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        };
        let body_view: HbmTensorView<'_, bf16, Chip, m![{ Symbol<HalfRows<R>> } # FR, Latent]> =
            unsafe { Half::slice_framed(in_buf, PAD + wave * Half::SIZE).reshape() };
        let body_dm: DwDm<bf16, R, m![{ DwRows<R> }, Latent % 8]> =
            body_view.to_dm(&mut device.tdma);
        let b_dm: DwDm<bf16, R, m![{ DwExt<QR> } = { QR }, Latent % 8]> =
            unsafe { body_dm.reshape() };

        let mut ext_dm: DwDm<f32, R, m![{ DwExt<QR> }, Latent % 8]> = DmTensor::new();
        macro_rules! copy_f32 {
            ($src:expr, $n:expr, $off:expr) => {
                device
                    .main
                    .begin($src.view())
                    .fetch::<m![{ DwExt<QR> } = { $n }], m![Latent % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ DwExt<QR> } = { $n }], m![Latent % 8]>()
                    .commit_trim::<m![Latent % 8]>()
                    .commit_view(ext_dm.view_mut().tile::<DwExt<QR>, $n, m![{ DwExt<QR> } = { $n } #{!} ({ DwExt<QR> }), Latent % 8]>($off));
            };
        }
        copy_f32!(h_dm, 8, 0);
        drop(h_dm);
        copy_f32!(b_dm, QR, 8);
        drop(b_dm);

        let mut acc_ext: DwDm<f32, R, m![{ DwExt<QR> } = { QR }, Latent % 8]> = DmTensor::new();
        macro_rules! dw_mac {
            ($view:expr, $w:expr, $add:expr) => {
                device
                    .main
                    .begin($view)
                    .fetch::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .collect::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ DwExt<QR> } = { QR }, Latent % 8 / 4], m![Latent % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $w)
                    .vector_fp_binary(FpBinaryOp::AddF, $add)
                    .vector_widen_concat::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .vector_final()
                    .commit_trim::<m![Latent % 8]>()
                    .commit()
            };
        }
        #[unroll]
        for tap in 0..TAPS {
            let tap_view = ext_dm
                .view()
                .tile::<DwExt<QR>, QR, m![{ DwExt<QR> } = { QR } # ({ DwExt<QR> }), Latent % 8]>(
                    2 + tap,
                );
            acc_ext = if tap == 0 {
                dw_mac!(tap_view, &w_vrfs[tap], &bias_vrf)
            } else {
                let prev_vrf: DwVrf<f32, R, m![{ DwExt<QR> } = { QR }, Latent % 8]> = device
                    .sub
                    .begin(acc_ext.view())
                    .fetch::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .collect::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .to_vrf();
                let next = dw_mac!(tap_view, &w_vrfs[tap], &prev_vrf);
                drop(prev_vrf);
                next
            };
        }
        drop(ext_dm);
        let acc: DwDm<f32, R, m![{ DwRows<R> }, Latent % 8]> = unsafe { acc_ext.reshape() };

        let reduce_mean = |dev: &mut Device,
                           src: &DwDm<f32, R, m![{ DwRows<R> }, Latent % 8]>,
                           square: bool|
         -> DwDm<f32, R, m![{ DwRows<R> }, 1 # 8]> {
            let ve = dev
                .main
                .begin(src.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>();
            let stat: DmTensor<f32, Chip, DwCl, DwStatSl<R>, m![{ DwRows<R> }, 1 # 8]> = if square {
                ve.vector_stash()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                    .vector_intra_slice_reduce::<Latent, DwRows<R>, m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_fp_div(const { Latent::SIZE as f32 })
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<DwStatSl<R>, DwRows<R>>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            } else {
                ve.vector_intra_slice_reduce::<Latent, DwRows<R>, m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(const { Latent::SIZE as f32 })
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<DwStatSl<R>, DwRows<R>>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
            };
            unsafe { stat.reshape() }
        };

        let mean_dm = reduce_mean(device, &acc, false);
        let mean_vrf: DwVrf<f32, R, m![{ DwRows<R> }, 1 # 8]> = device
            .sub
            .begin(mean_dm.view())
            .fetch::<DwRows<R>, m![1 # 8]>()
            .collect::<DwRows<R>, m![1 # 8]>()
            .to_vrf();
        let centered: DwDm<f32, R, m![{ DwRows<R> }, Latent % 8]> = device
            .main
            .begin(acc.view())
            .fetch::<DwRows<R>, m![Latent % 8]>()
            .collect::<DwRows<R>, m![Latent % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
            .vector_final()
            .commit_trim::<m![Latent % 8]>()
            .commit();
        drop(mean_vrf);
        drop(mean_dm);
        drop(acc);

        let var_dm = reduce_mean(device, &centered, true);
        let inv_vrf: DwVrf<f32, R, m![{ DwRows<R> }, 1 # 8]> = device
            .sub
            .begin(var_dm.view())
            .fetch::<DwRows<R>, m![1 # 8]>()
            .collect::<DwRows<R>, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, CONVNEXT_LN_EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(var_dm);

        let out_dm: DwDm<bf16, R, m![{ DwRows<R> }, Latent % 8]> = device
            .main
            .begin(centered.view())
            .fetch::<DwRows<R>, m![Latent % 8]>()
            .collect::<DwRows<R>, m![Latent % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ln_w_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &ln_b_vrf)
            .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
            .vector_final()
            .cast::<bf16, m![Latent % 8 # 16]>()
            .commit_trim::<m![Latent % 8]>()
            .commit();
        drop(centered);
        drop(inv_vrf);
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_hbm.view_mut().tile::<m![DwWavesPe4], 1, m![DwWavesPe4 = 1 #{!} 2, { Symbol<ClusterOf<1>> }, { Symbol<HalfRows<R>> }, Latent]>(wave),
        );
    }
    unsafe { out_hbm.reshape() }
}
