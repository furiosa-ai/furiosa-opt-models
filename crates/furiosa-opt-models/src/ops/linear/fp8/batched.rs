//! Model-agnostic 512-slice batched FP8 linear and SwiGLU leaves at full FP8 DPE throughput.
//!
//! - Processes `128`-row blocks (`2` clusters × `64` rows/cluster = `8`-way TRF row-group reuse)
//!   across `Sl = [Out / (Out / 16), In / (In / 16)]` (`256` slices/cluster), keeping `W <= 32 KiB`
//!   (`1` DM page, `0` row-slice weight replication -> `4–13 us` HBM load!) and loading `X`
//!   directly from HBM into DM (`0` DM-to-DM `x_load` copy, `<= 28 KiB` half-TRF bank!).
//! - Re-packs narrow outputs (`Out < 2048`) to `256-B`..`2,048-B` bursts before HBM store.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

axes![Rb = 128];

type Cl = m![Rb / 64];
type Sl<In, Out> = m![Out / (Out / 16), In / (In / 16)];
type RedSl<Out> = m![Out / (Out / 16), Out % (Out / 16) / (Out / 32), Rb % 64 / 8];
type YBurstSl<Out> = m![Rb % 64, Out / (Out / 4)];

/// Contiguous slice-packed FP8 weight `[Np(16), Kp(16), N_slice, K_slice]` (`<= 32 KiB/slice`).
pub type Fp8Weight<In, Out, Chips = Chip> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Out / (Out / 16),
        In / (In / 16),
        Out % (Out / 16),
        In % (In / 16)
    ],
>;

/// Indexed per-layer FP8 weight stack `[Layers, Np(16), Kp(16), N_slice, K_slice]`.
pub type LayeredFp8Weight<Layers, In, Out, Chips = Chip> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Layers,
        Out / (Out / 16),
        In / (In / 16),
        Out % (Out / 16),
        In % (In / 16)
    ],
>;

/// Row-major FP8 activation matrix `[Rows, Width]`.
pub type Fp8Rows<Rows, Width, Chips = Chip> = HbmTensor<f8e4m3, Chips, m![Rows, Width]>;

/// Row-major BF16 activation matrix `[Rows, Width]`.
pub type Bf16Rows<Rows, Width, Chips = Chip> = HbmTensor<bf16, Chips, m![Rows, Width]>;

type WeightDm<In, Out, Chips> =
    DmTensor<f8e4m3, Chips, Cl, Sl<In, Out>, m![Out % (Out / 16), In % (In / 16)]>;
type ActDm<In, Out, Chips> = DmTensor<f8e4m3, Chips, Cl, Sl<In, Out>, m![Rb % 64, In % (In / 16)]>;
type ActTrf<In, Out, Chips> =
    TrfTensor<f8e4m3, Chips, Cl, Sl<In, Out>, m![Rb % 8], m![Rb % 64 / 8, In % (In / 16)]>;
type OutDm<D, Out, Chips> = DmTensor<D, Chips, Cl, RedSl<Out>, m![Rb % 8, Out % (Out / 32)]>;
type YBurstDm<D, Out, Chips> = DmTensor<D, Chips, Cl, YBurstSl<Out>, m![Out % (Out / 4)]>;
type SumDm<Out, Chips> = DmTensor<f32, Chips, Cl, RedSl<Out>, m![Rb % 8, Out % (Out / 32)]>;

/// Model-agnostic 512-slice batched FP8 linear leaf (`K_slice >= 64`, `8`-way reuse, `0` DM-to-DM x copy).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BatchedFp8Linear<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (In, Out, MaxRows, Chips)>,
);

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BatchedFp8Linear<In, Out, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn forward_bf16_view(
        &self,
        device: &mut Device,
        weight: HbmTensorView<
            '_,
            f8e4m3,
            Chips,
            m![
                Out / (Out / 16),
                In / (In / 16),
                Out % (Out / 16),
                In % (In / 16)
            ],
        >,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out: &mut Bf16Rows<MaxRows, Out, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE >= 512 && Out::SIZE.is_multiple_of(512));
            assert!(MaxRows::SIZE >= Rb::SIZE && MaxRows::SIZE.is_multiple_of(Rb::SIZE));
            assert!((Out::SIZE / 16) * (In::SIZE / 16) <= 32768);
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
        if blocks == 0 {
            return;
        }

        let w_dm: WeightDm<In, Out, Chips> = weight.to_dm(&mut device.tdma);
        let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Rb, In]>() };

        let mut x_a: ActDm<In, Out, Chips> = DmTensor::new();
        let mut x_b: ActDm<In, Out, Chips> = DmTensor::new();
        let load_x = |dev: &mut Device, blk_idx: usize, dst: &mut ActDm<In, Out, Chips>| {
            x_blk
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(
                    blk_idx,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_x = |dev: &mut Device,
                     blk_idx: usize,
                     src: &ActDm<In, Out, Chips>,
                     out: &mut Bf16Rows<MaxRows, Out, Chips>| {
            let x_trf: ActTrf<In, Out, Chips> = dev
                .sub
                .begin(src.view())
                .fetch::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .to_trf();

            let y_dm: OutDm<bf16, Out, Chips> = dev
                .main
                .begin(w_dm.view())
                .fetch::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Out % (Out / 16), In % (In / 16) / 64, Rb % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out % (Out / 16), Rb % 64 / 8]>()
                .contract_lane::<m![Out % (Out / 16), Rb % 64 / 8], m![Rb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Out>, m![Out % (Out / 32)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Out % (Out / 32), Rb % 8 / 4], m![Rb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Out % (Out / 32)], m![Rb % 8]>()
                .vector_final()
                .cast::<bf16, m![Rb % 8 # 16]>()
                .transpose::<m![Out % (Out / 32) / 4, Rb % 8], m![Out % 4 # 16]>()
                .commit_trim::<m![Out % 4]>()
                .commit();

            drop(x_trf);
            if const { Out::SIZE >= 4096 } {
                y_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 128, Rb, Out]>() }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Out]>(
                            blk_idx,
                        ),
                );
            } else {
                let y_burst: YBurstDm<bf16, Out, Chips> = y_dm.to_dm(&mut dev.tdma);
                y_burst.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 128, Rb, Out]>() }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Out]>(
                            blk_idx,
                        ),
                );
            }
        };

        load_x(device, 0, &mut x_a);
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            run_x(device, b0, &x_a, out);
            if b1 + 1 < blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            run_x(device, b1, &x_b, out);
        }
        if blocks % 2 == 1 {
            run_x(device, blocks - 1, &x_a, out);
        }
    }

    pub fn forward_fp8_view(
        &self,
        device: &mut Device,
        weight: HbmTensorView<
            '_,
            f8e4m3,
            Chips,
            m![
                Out / (Out / 16),
                In / (In / 16),
                Out % (Out / 16),
                In % (In / 16)
            ],
        >,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out: &mut Fp8Rows<MaxRows, Out, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE >= 512 && Out::SIZE.is_multiple_of(512));
            assert!(MaxRows::SIZE >= Rb::SIZE && MaxRows::SIZE.is_multiple_of(Rb::SIZE));
            assert!((Out::SIZE / 16) * (In::SIZE / 16) <= 32768);
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
        if blocks == 0 {
            return;
        }

        let w_dm: WeightDm<In, Out, Chips> = weight.to_dm(&mut device.tdma);
        let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Rb, In]>() };

        let mut x_a: ActDm<In, Out, Chips> = DmTensor::new();
        let mut x_b: ActDm<In, Out, Chips> = DmTensor::new();
        let load_x = |dev: &mut Device, blk_idx: usize, dst: &mut ActDm<In, Out, Chips>| {
            x_blk
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(
                    blk_idx,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_x = |dev: &mut Device,
                     blk_idx: usize,
                     src: &ActDm<In, Out, Chips>,
                     out: &mut Fp8Rows<MaxRows, Out, Chips>| {
            let x_trf: ActTrf<In, Out, Chips> = dev
                .sub
                .begin(src.view())
                .fetch::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .to_trf();

            let y_dm: OutDm<f8e4m3, Out, Chips> = dev
                .main
                .begin(w_dm.view())
                .fetch::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Out % (Out / 16), In % (In / 16) / 64, Rb % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out % (Out / 16), Rb % 64 / 8]>()
                .contract_lane::<m![Out % (Out / 16), Rb % 64 / 8], m![Rb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Out>, m![Out % (Out / 32)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Out % (Out / 32), Rb % 8 / 4], m![Rb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Out % (Out / 32)], m![Rb % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Rb % 8 # 32]>()
                .transpose::<m![Out % (Out / 32) / 8, Rb % 8], m![Out % 8 # 32]>()
                .commit_trim::<m![Out % 8]>()
                .commit();

            drop(x_trf);
            if const { Out::SIZE >= 8192 } {
                y_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 128, Rb, Out]>() }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Out]>(
                            blk_idx,
                        ),
                );
            } else {
                let y_burst: YBurstDm<f8e4m3, Out, Chips> = y_dm.to_dm(&mut dev.tdma);
                y_burst.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 128, Rb, Out]>() }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Out]>(
                            blk_idx,
                        ),
                );
            }
        };

        load_x(device, 0, &mut x_a);
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            run_x(device, b0, &x_a, out);
            if b1 + 1 < blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            run_x(device, b1, &x_b, out);
        }
        if blocks % 2 == 1 {
            run_x(device, blocks - 1, &x_a, out);
        }
    }

    pub fn forward_layer_bf16<Layers: AxisName>(
        &self,
        device: &mut Device,
        weights: &LayeredFp8Weight<Layers, In, Out, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out: &mut Bf16Rows<MaxRows, Out, Chips>,
    ) {
        let w: Fp8Weight<In, Out, Chips> = unsafe {
            weights
                .view()
                .tile::<m![Layers], 1, m![
                    Layers = 1 # Layers,
                    Out / (Out / 16),
                    In / (In / 16),
                    Out % (Out / 16),
                    In % (In / 16)
                ]>(layer)
                .alias()
        };
        self.forward_bf16_view(device, w.view(), x, live, scale, out);
    }

    pub fn forward_layer_fp8<Layers: AxisName>(
        &self,
        device: &mut Device,
        weights: &LayeredFp8Weight<Layers, In, Out, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out: &mut Fp8Rows<MaxRows, Out, Chips>,
    ) {
        let w: Fp8Weight<In, Out, Chips> = unsafe {
            weights
                .view()
                .tile::<m![Layers], 1, m![
                    Layers = 1 # Layers,
                    Out / (Out / 16),
                    In / (In / 16),
                    Out % (Out / 16),
                    In % (In / 16)
                ]>(layer)
                .alias()
        };
        self.forward_fp8_view(device, w.view(), x, live, scale, out);
    }
}

/// Fast 512-slice BF16 -> FP8 E4M3 activation quantizer (`128`-row runtime blocks, `1,024-B` bursts).
pub fn quantize_rows_fp8<MaxRows: AxisName, Width: AxisName, Chips: M>(
    device: &mut Device,
    input: &Bf16Rows<MaxRows, Width, Chips>,
    live: &Value<Chips>,
    inv_scale: f32,
    output: &mut Fp8Rows<MaxRows, Width, Chips>,
) {
    const {
        assert!(Width::SIZE >= 512 && Width::SIZE.is_multiple_of(512));
        assert!(MaxRows::SIZE >= Rb::SIZE && MaxRows::SIZE.is_multiple_of(Rb::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
    if blocks == 0 {
        return;
    }
    type QSl<W> = m![Rb % 64, W / (W / 4)];
    let in_blk = unsafe {
        input
            .view()
            .reshape::<Chips, m![MaxRows / 128, Rb, Width]>()
    };
    for blk in 0..blocks {
        let x_dm: DmTensor<bf16, Chips, Cl, QSl<Width>, m![Width % (Width / 4)]> = in_blk
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, Width]>(blk)
            .to_dm(&mut device.tdma);
        let q_dm: DmTensor<f8e4m3, Chips, Cl, QSl<Width>, m![Width % (Width / 4)]> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Width % (Width / 4) / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % (Width / 4) / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Width % (Width / 4) / 4], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_scale)
            .vector_widen_concat::<m![Width % (Width / 4) / 8], m![Width % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
            .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
            .vector_final()
            .cast::<f8e4m3, m![Width % 8 # 32]>()
            .commit_trim::<m![Width % 8]>()
            .commit();
        q_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, Rb, Width]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Width]>(
                blk,
            ),
        );
    }
}

/// Wide-K (`In >= 4096`, `Np = 4, Kp = 64`, `Rb = 256`) 512-slice FP8 linear (`4x` less X broadcast,
/// `0x` weight replication, `<= 32 KiB` weight DM, `16`-way TRF reuse).
pub type WideFp8Weight<Layers, In, Out, Chips = Chip> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Layers,
        Out / (Out / 4),
        In / (In / 64),
        Out % (Out / 4),
        In % (In / 64)
    ],
>;

axes![WideRb = 256];
pub type WideCl = m![WideRb / 128];
type WideSl<In, Out> = m![Out / (Out / 4), In / (In / 64)];
type WideXLoadSl<In, Out> = m![Out / (Out / 4), In / 256, WideRb % 128 / 32];
type WideRedSl<Out> = m![
    Out / (Out / 4),
    Out % (Out / 4) / (Out / 16),
    WideRb % 128 / 8
];
type WideYBurstSl<Out> = m![WideRb % 128 / 2, Out / (Out / 4)];

/// 512-slice `Np = 4, Kp = 64` FP8 linear for `In >= 4096` (`4x` less X load than `Np = 16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct WideFp8Linear<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (In, Out, MaxRows, Chips)>,
);

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    WideFp8Linear<In, Out, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_fp8<Layers: AxisName>(
        &self,
        device: &mut Device,
        weights: &WideFp8Weight<Layers, In, Out, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out: &mut Fp8Rows<MaxRows, Out, Chips>,
    ) {
        const {
            assert!(In::SIZE == 8192);
            assert!(Out::SIZE >= 512 && Out::SIZE.is_multiple_of(512));
            assert!(MaxRows::SIZE >= WideRb::SIZE && MaxRows::SIZE.is_multiple_of(WideRb::SIZE));
            assert!((Out::SIZE / 4) * (In::SIZE / 64) <= 32768);
        }
        type Wide256XLoadSl<I, O> = m![O / (O / 4), I / 256, WideRb % 128 / 64];
        let n_rows = live.extent::<m![MaxRows]>();
        let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
        if blocks == 0 {
            return;
        }
        let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
        let mut x_a: DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            Wide256XLoadSl<In, Out>,
            m![WideRb % 64, In % 256],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            Wide256XLoadSl<In, Out>,
            m![WideRb % 64, In % 256],
        > = DmTensor::new();
        let load_x = |dev: &mut Device,
                      blk: usize,
                      dst: &mut DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            Wide256XLoadSl<In, Out>,
            m![WideRb % 64, In % 256],
        >| {
            x_blk
                .clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(
                    blk,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        load_x(device, 0, &mut x_a);
        let w_dm: DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideSl<In, Out>,
            m![Out % (Out / 4), In % (In / 64)],
        > = weights
            .view()
            .tile::<m![Layers], 1, m![
                Layers = 1 # Layers,
                Out / (Out / 4),
                In / (In / 64),
                Out % (Out / 4),
                In % (In / 64)
            ]>(layer)
            .to_dm(&mut device.tdma);
        type WideOutRedSl<O> = m![
            O / (O / 4),
            O % (O / 4) / (O / 16),
            WideRb % 64 / 8,
            WideRb % 128 / 64
        ];
        let make_trf = |dev: &mut Device,
                        src: &DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            Wide256XLoadSl<In, Out>,
            m![WideRb % 64, In % 256],
        >|
         -> TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideSl<In, Out>,
            m![WideRb % 8],
            m![In % 128 / 64, WideRb % 64 / 8, WideRb % 128 / 64, In % 64],
        > {
            dev.sub
                .begin(src.view())
                .fetch::<m![WideRb % 8, In % 128 / 64, WideRb % 64 / 8, In % 256 / 128], m![
                    In % 64
                ]>()
                .switch::<WideSl<In, Out>, m![
                    WideRb % 8,
                    In % 128 / 64,
                    WideRb % 64 / 8,
                    WideRb % 128 / 64
                ]>(SwitchConfig::InterTranspose {
                    slice1: 2,
                    slice0: 1,
                    time0: 1,
                })
                .collect::<m![
                    WideRb % 8,
                    In % 128 / 64,
                    WideRb % 64 / 8,
                    WideRb % 128 / 64,
                    In % 64 / 32
                ], m![In % 32]>()
                .to_trf()
        };
        let run_main = |dev: &mut Device,
                        x_trf: &TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideSl<In, Out>,
            m![WideRb % 8],
            m![In % 128 / 64, WideRb % 64 / 8, WideRb % 128 / 64, In % 64],
        >|
         -> DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideOutRedSl<Out>,
            m![WideRb % 8, Out % (Out / 16)],
        > {
            dev.main
                .begin(w_dm.view())
                .fetch::<m![Out % (Out / 4), In % (In / 64) / 32], m![In % 32]>()
                .collect::<m![Out % (Out / 4), In % (In / 64) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Out % (Out / 4), In % (In / 64) / 64, WideRb % 64 / 8, WideRb % 128 / 64],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out % (Out / 4), WideRb % 64 / 8, WideRb % 128 / 64]>()
                .contract_lane::<
                    m![Out % (Out / 4), WideRb % 64 / 8, WideRb % 128 / 64],
                    m![WideRb % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<WideOutRedSl<Out>, m![Out % (Out / 16)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Out % (Out / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Out % (Out / 16)], m![WideRb % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![WideRb % 8 # 32]>()
                .transpose::<m![Out % (Out / 16) / 8, WideRb % 8], m![Out % 8 # 32]>()
                .commit_trim::<m![Out % 8]>()
                .commit()
        };
        let store_y = |dev: &mut Device,
                       blk: usize,
                       y_dm: DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideOutRedSl<Out>,
            m![WideRb % 8, Out % (Out / 16)],
        >,
                       out: &mut Fp8Rows<MaxRows, Out, Chips>| {
            if const { Out::SIZE >= 2048 } {
                y_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 256, WideRb, Out]>() }
                        .tile::<
                            m![MaxRows / 256],
                            1,
                            m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Out],
                        >(blk),
                );
            } else {
                type OutBurstSl<O> = m![
                    O / (O / 4),
                    WideRb % 8 / 2,
                    WideRb % 64 / 8,
                    WideRb % 128 / 64
                ];
                let y_burst: DmTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    OutBurstSl<Out>,
                    m![WideRb % 2, Out % (Out / 4)],
                > = dev
                    .sub
                    .begin(y_dm.view())
                    .fetch::<m![WideRb % 2, WideRb % 8 / 2], m![Out % (Out / 16)]>()
                    .switch::<OutBurstSl<Out>, m![WideRb % 2, Out % (Out / 4) / (Out / 16)]>(
                        SwitchConfig::InterTranspose {
                            slice1: 4,
                            slice0: 16,
                            time0: 1,
                        },
                    )
                    .collect::<m![WideRb % 2, Out % (Out / 4) / 32], m![Out % 32]>()
                    .commit_trim::<m![Out % 32]>()
                    .commit();
                y_burst.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 256, WideRb, Out]>() }
                        .tile::<
                            m![MaxRows / 256],
                            1,
                            m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Out],
                        >(blk),
                );
            }
        };
        if blocks == 2 {
            load_x(device, 1, &mut x_b);
            let t0 = make_trf(device, &x_a);
            let y0 = run_main(device, &t0);
            let t1 = make_trf(device, &x_b);
            drop(t0);
            store_y(device, 0, y0, out);
            let y1 = run_main(device, &t1);
            drop(t1);
            store_y(device, 1, y1, out);
        } else if blocks == 4 {
            load_x(device, 1, &mut x_b);
            let t0 = make_trf(device, &x_a);
            let y0 = run_main(device, &t0);
            let t1 = make_trf(device, &x_b);
            drop(t0);
            load_x(device, 2, &mut x_a);
            let y1 = run_main(device, &t1);
            store_y(device, 0, y0, out);
            drop(t1);
            store_y(device, 1, y1, out);
            load_x(device, 3, &mut x_b);
            let t2 = make_trf(device, &x_a);
            let y2 = run_main(device, &t2);
            let t3 = make_trf(device, &x_b);
            drop(t2);
            store_y(device, 2, y2, out);
            let y3 = run_main(device, &t3);
            drop(t3);
            store_y(device, 3, y3, out);
        } else {
            let pairs = blocks / 2;
            for pair in 0..pairs {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                load_x(device, b1, &mut x_b);
                let t0 = make_trf(device, &x_a);
                let y0 = run_main(device, &t0);
                let t1 = make_trf(device, &x_b);
                drop(t0);
                if b1 + 1 < blocks {
                    load_x(device, b1 + 1, &mut x_a);
                }
                let y1 = run_main(device, &t1);
                store_y(device, b0, y0, out);
                drop(t1);
                store_y(device, b1, y1, out);
            }
            if blocks % 2 == 1 {
                let tl = make_trf(device, &x_a);
                let yl = run_main(device, &tl);
                drop(tl);
                store_y(device, blocks - 1, yl, out);
            }
        }
    }
}

/// Fused `q_a` + `kv_a` (`In = 4096`, `Np = 4, Kp = 64`, `Rb = 256`) sharing ONE `x_cur`/`x_trf` load!
/// Preloaded `16 x 16` FP8 weight in DM for overlapping weight DMA with prior compute or collectives.
#[allow(clippy::too_many_arguments)]
pub fn forward_wide_gate_bf16<
    Layers: AxisName,
    In: AxisName,
    Out: AxisName,
    MaxRows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    weight: &WideFp8Weight<Layers, In, Out, Chips>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out: &mut Bf16Rows<MaxRows, Out, Chips>,
) {
    const {
        assert!(In::SIZE == 4096);
        assert!(Out::SIZE == 64);
        assert!(MaxRows::SIZE >= WideRb::SIZE && MaxRows::SIZE.is_multiple_of(WideRb::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return;
    }

    let w_dm: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideSl<In, Out>,
        m![Out % (Out / 4), In % (In / 64)],
    > = weight
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Out / (Out / 4),
            In / (In / 64),
            Out % (Out / 4),
            In % (In / 64)
        ]>(layer)
        .to_dm(&mut device.tdma);

    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_a: DmTensor<f8e4m3, Chips, WideCl, WideXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let mut x_b: DmTensor<f8e4m3, Chips, WideCl, WideXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let load_x = |dev: &mut Device,
                  blk: usize,
                  dst: &mut DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideXLoadSl<In, Out>,
        m![WideRb % 32, In % 256],
    >| {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_x = |dev: &mut Device,
                 blk: usize,
                 src: &DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideXLoadSl<In, Out>,
        m![WideRb % 32, In % 256],
    >,
                 out: &mut Bf16Rows<MaxRows, Out, Chips>| {
        let x_wide: DmTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideSl<In, Out>,
            m![WideRb % 32, In % 64 / 32, WideRb % 128 / 32, In % 32],
        > = dev
            .sub
            .begin(src.view())
            .fetch::<m![WideRb % 32, In % 64 / 32, In % 256 / 64], m![In % 32]>()
            .switch::<WideSl<In, Out>, m![WideRb % 32, In % 64 / 32, WideRb % 128 / 32]>(
                SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 1,
                    time0: 1,
                },
            )
            .collect::<m![WideRb % 32, In % 64 / 32, WideRb % 128 / 32], m![In % 32]>()
            .commit_trim::<m![In % 32]>()
            .commit();
        let x_trf: TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideSl<In, Out>,
            m![WideRb % 8],
            m![WideRb % 128 / 8, In % (In / 64)],
        > = dev
            .sub
            .begin(x_wide.view())
            .fetch::<m![WideRb % 8, WideRb % 128 / 32, WideRb % 32 / 8, In % 64 / 32], m![In % 32]>(
            )
            .collect::<m![WideRb % 8, WideRb % 128 / 8, In % (In / 64) / 32], m![In % 32]>()
            .to_trf();
        drop(x_wide);

        let y_dm: DmTensor<bf16, Chips, WideCl, WideRedSl<Out>, m![WideRb % 8, Out % (Out / 16)]> =
            dev.main
                .begin(w_dm.view())
                .fetch::<m![Out % (Out / 4), In % (In / 64) / 32], m![In % 32]>()
                .collect::<m![Out % (Out / 4), In % (In / 64) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Out % (Out / 4), In % (In / 64) / 64, WideRb % 128 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out % (Out / 4), WideRb % 128 / 8]>()
                .contract_lane::<m![Out % (Out / 4), WideRb % 128 / 8], m![WideRb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<WideRedSl<Out>, m![Out % (Out / 16)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Out % (Out / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Out % (Out / 16)], m![WideRb % 8]>()
                .vector_final()
                .cast::<bf16, m![WideRb % 8 # 16]>()
                .transpose::<m![Out % (Out / 16) / 4, WideRb % 8], m![Out % 4 # 16]>()
                .commit_trim::<m![Out % 4]>()
                .commit();
        drop(x_trf);

        let y_burst: DmTensor<
            bf16,
            Chips,
            WideCl,
            m![WideRb % 128 / 2, 1 # 4],
            m![WideRb % 2, Out],
        > = y_dm.to_dm(&mut dev.tdma);
        y_burst.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out.view_mut()
                    .reshape::<Chips, m![MaxRows / 256, WideRb, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Out]>(
                blk,
            ),
        );
    };
    load_x(device, 0, &mut x_a);
    let pairs = blocks / 2;
    for pair in 0..pairs {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        load_x(device, b1, &mut x_b);
        run_x(device, b0, &x_a, out);
        if b1 + 1 < blocks {
            load_x(device, b1 + 1, &mut x_a);
        }
        run_x(device, b1, &x_b, out);
    }
    if blocks % 2 == 1 {
        run_x(device, blocks - 1, &x_a, out);
    }
}

pub type WideProjWeightDm<In, Out, Chips = Chip> = DmTensor<
    f8e4m3,
    Chips,
    WideCl,
    m![Out / (Out / 16), In / (In / 16)],
    m![Out % (Out / 16), In % (In / 16)],
>;

/// Loads layer `layer` of a `16 x 16` FP8 weight into a preallocated DM tensor.
pub fn load_proj_weight<Layers: AxisName, In: AxisName, Out: AxisName, Chips: M>(
    device: &mut Device,
    weights: &LayeredFp8Weight<Layers, In, Out, Chips>,
    layer: usize,
    dst: &mut WideProjWeightDm<In, Out, Chips>,
) {
    weights
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Out / (Out / 16),
            In / (In / 16),
            Out % (Out / 16),
            In % (In / 16)
        ]>(layer)
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

#[allow(clippy::too_many_arguments)]
pub fn forward_wide_qkv_pair<
    Layers: AxisName,
    In: AxisName,
    OutA: AxisName,
    OutB: AxisName,
    MaxRows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    w_a: &WideFp8Weight<Layers, In, OutA, Chips>,
    w_b: &WideFp8Weight<Layers, In, OutB, Chips>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out_a: &mut Fp8Rows<MaxRows, OutA, Chips>,
    out_b: &mut Fp8Rows<MaxRows, OutB, Chips>,
) {
    wide_pair_preload(
        device,
        w_a,
        w_b,
        layer,
        x,
        live,
        scale,
        out_a,
        out_b,
        |_| {},
    );
}

#[allow(clippy::too_many_arguments)]
pub fn wide_pair_preload<
    Layers: AxisName,
    In: AxisName,
    OutA: AxisName,
    OutB: AxisName,
    MaxRows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    w_a: &WideFp8Weight<Layers, In, OutA, Chips>,
    w_b: &WideFp8Weight<Layers, In, OutB, Chips>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out_a: &mut Fp8Rows<MaxRows, OutA, Chips>,
    out_b: &mut Fp8Rows<MaxRows, OutB, Chips>,
    mut preload: impl FnMut(&mut Device),
) {
    const {
        assert!(In::SIZE == 4096);
        assert!(OutA::SIZE >= 512 && OutA::SIZE.is_multiple_of(512));
        assert!(OutB::SIZE >= 512 && OutB::SIZE.is_multiple_of(512));
        assert!(MaxRows::SIZE >= WideRb::SIZE && MaxRows::SIZE.is_multiple_of(WideRb::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return;
    }
    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_a: DmTensor<f8e4m3, Chips, WideCl, WideXLoadSl<In, OutA>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let mut x_b: DmTensor<f8e4m3, Chips, WideCl, WideXLoadSl<In, OutA>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let load_x = |dev: &mut Device,
                  blk: usize,
                  dst: &mut DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideXLoadSl<In, OutA>,
        m![WideRb % 32, In % 256],
    >| {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    load_x(device, 0, &mut x_a);
    let wa_dm: DmTensor<f8e4m3, Chips, WideCl, WideSl<In, OutA>, m![OutA % (OutA / 4), In % (In / 64)]> =
        w_a.view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, OutA / (OutA / 4), In / (In / 64), OutA % (OutA / 4), In % (In / 64)]>(layer)
            .to_dm(&mut device.tdma);
    let wb_dm: DmTensor<f8e4m3, Chips, WideCl, WideSl<In, OutB>, m![OutB % (OutB / 4), In % (In / 64)]> =
        w_b.view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, OutB / (OutB / 4), In / (In / 64), OutB % (OutB / 4), In % (In / 64)]>(layer)
            .to_dm(&mut device.tdma);

    type PairRedSl<O> = m![
        O / (O / 4),
        O % (O / 4) / (O / 16),
        WideRb % 32 / 8,
        WideRb % 128 / 32
    ];
    type PairBurstSl<O> = m![O / (O / 2), WideRb % 8, WideRb % 32 / 8, WideRb % 128 / 32];
    let make_trf_a = |dev: &mut Device,
                      src: &DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideXLoadSl<In, OutA>,
        m![WideRb % 32, In % 256],
    >|
     -> TrfTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideSl<In, OutA>,
        m![WideRb % 8],
        m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 64)],
    > {
        dev.sub
            .begin(src.view())
            .fetch::<m![WideRb % 8, WideRb % 32 / 8, In % 256 / 64], m![In % 64]>()
            .switch::<WideSl<In, OutA>, m![WideRb % 8, WideRb % 32 / 8, WideRb % 128 / 32]>(
                SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 1,
                    time0: 1,
                },
            )
            .collect::<m![
                WideRb % 8,
                WideRb % 32 / 8,
                WideRb % 128 / 32,
                In % (In / 64) / 32
            ], m![In % 32]>()
            .to_trf()
    };
    let run_pair_main = |dev: &mut Device,
                         blk: usize,
                         src: &DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideXLoadSl<In, OutA>,
        m![WideRb % 32, In % 256],
    >,
                         x_trf_a: TrfTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideSl<In, OutA>,
        m![WideRb % 8],
        m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 64)],
    >,
                         out_a: &mut Fp8Rows<MaxRows, OutA, Chips>|
     -> DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        PairRedSl<OutB>,
        m![WideRb % 8, OutB % (OutB / 16)],
    > {
        let ya_dm: DmTensor<f8e4m3, Chips, WideCl, PairRedSl<OutA>, m![WideRb % 8, OutA % (OutA / 16)]> =
            dev.main
                .begin(wa_dm.view())
                .fetch::<m![OutA % (OutA / 4), In % (In / 64) / 32], m![In % 32]>()
                .collect::<m![OutA % (OutA / 4), In % (In / 64) / 32], m![In % 32]>()
                .contract_outer::<m![OutA % (OutA / 4), In % (In / 64) / 64, WideRb % 32 / 8, WideRb % 128 / 32], m![In % 64], _, _, _>(&x_trf_a)
                .contract_packet::<m![1]>()
                .contract_time::<m![OutA % (OutA / 4), WideRb % 32 / 8, WideRb % 128 / 32]>()
                .contract_lane::<m![OutA % (OutA / 4), WideRb % 32 / 8, WideRb % 128 / 32], m![WideRb % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<PairRedSl<OutA>, m![OutA % (OutA / 16)]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![OutA % (OutA / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![OutA % (OutA / 16)], m![WideRb % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![WideRb % 8 # 32]>()
                .transpose::<m![OutA % (OutA / 16) / 8, WideRb % 8], m![OutA % 8 # 32]>()
                .commit_trim::<m![OutA % 8]>()
                .commit();
        let src_b: DmTensorView<
            '_,
            f8e4m3,
            Chips,
            WideCl,
            WideXLoadSl<In, OutB>,
            m![WideRb % 32, In % 256],
        > = unsafe { src.view().reshape() };
        let x_trf_b: TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            WideSl<In, OutB>,
            m![WideRb % 8],
            m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 64)],
        > = dev
            .sub
            .begin(src_b)
            .fetch::<m![WideRb % 8, WideRb % 32 / 8, In % 256 / 64], m![In % 64]>()
            .switch::<WideSl<In, OutB>, m![WideRb % 8, WideRb % 32 / 8, WideRb % 128 / 32]>(
                SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 1,
                    time0: 1,
                },
            )
            .collect::<m![
                WideRb % 8,
                WideRb % 32 / 8,
                WideRb % 128 / 32,
                In % (In / 64) / 32
            ], m![In % 32]>()
            .to_trf();
        drop(x_trf_a);
        let yb_dm: DmTensor<f8e4m3, Chips, WideCl, PairRedSl<OutB>, m![WideRb % 8, OutB % (OutB / 16)]> =
            dev.main
                .begin(wb_dm.view())
                .fetch::<m![OutB % (OutB / 4), In % (In / 64) / 32], m![In % 32]>()
                .collect::<m![OutB % (OutB / 4), In % (In / 64) / 32], m![In % 32]>()
                .contract_outer::<m![OutB % (OutB / 4), In % (In / 64) / 64, WideRb % 32 / 8, WideRb % 128 / 32], m![In % 64], _, _, _>(&x_trf_b)
                .contract_packet::<m![1]>()
                .contract_time::<m![OutB % (OutB / 4), WideRb % 32 / 8, WideRb % 128 / 32]>()
                .contract_lane::<m![OutB % (OutB / 4), WideRb % 32 / 8, WideRb % 128 / 32], m![WideRb % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<PairRedSl<OutB>, m![OutB % (OutB / 16)]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![OutB % (OutB / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![OutB % (OutB / 16)], m![WideRb % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![WideRb % 8 # 32]>()
                .transpose::<m![OutB % (OutB / 16) / 8, WideRb % 8], m![OutB % 8 # 32]>()
                .commit_trim::<m![OutB % 8]>()
                .commit();
        drop(x_trf_b);

        let ya_b: DmTensor<f8e4m3, Chips, WideCl, PairBurstSl<OutA>, m![OutA % (OutA / 2)]> = dev
            .sub
            .begin(ya_dm.view())
            .fetch::<m![WideRb % 8], m![OutA % (OutA / 16)]>()
            .switch::<PairBurstSl<OutA>, m![OutA % (OutA / 2) / (OutA / 16)]>(
                SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 16,
                    time0: 1,
                },
            )
            .collect::<m![OutA % (OutA / 2) / 32], m![OutA % 32]>()
            .commit_trim::<m![OutA % 32]>()
            .commit();
        ya_b.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_a
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 256, WideRb, OutA]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, OutA]>(
                blk,
            ),
        );
        yb_dm
    };
    let store_b = |dev: &mut Device,
                   blk: usize,
                   yb_dm: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        PairRedSl<OutB>,
        m![WideRb % 8, OutB % (OutB / 16)],
    >,
                   out_b: &mut Fp8Rows<MaxRows, OutB, Chips>| {
        let yb_b: DmTensor<f8e4m3, Chips, WideCl, PairBurstSl<OutB>, m![OutB % (OutB / 2)]> = dev
            .sub
            .begin(yb_dm.view())
            .fetch::<m![WideRb % 8], m![OutB % (OutB / 16)]>()
            .switch::<PairBurstSl<OutB>, m![OutB % (OutB / 2) / (OutB / 16)]>(
                SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 16,
                    time0: 1,
                },
            )
            .collect::<m![OutB % (OutB / 2) / 32], m![OutB % 32]>()
            .commit_trim::<m![OutB % 32]>()
            .commit();
        yb_b.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_b
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 256, WideRb, OutB]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, OutB]>(
                blk,
            ),
        );
    };
    if blocks == 2 {
        load_x(device, 1, &mut x_b);
        let ta0 = make_trf_a(device, &x_a);
        let yb0 = run_pair_main(device, 0, &x_a, ta0, out_a);
        preload(device);
        let ta1 = make_trf_a(device, &x_b);
        let yb1 = run_pair_main(device, 1, &x_b, ta1, out_a);
        store_b(device, 0, yb0, out_b);
        store_b(device, 1, yb1, out_b);
    } else if blocks == 4 {
        load_x(device, 1, &mut x_b);
        let ta0 = make_trf_a(device, &x_a);
        let yb0 = run_pair_main(device, 0, &x_a, ta0, out_a);
        let ta1 = make_trf_a(device, &x_b);
        load_x(device, 2, &mut x_a);
        let yb1 = run_pair_main(device, 1, &x_b, ta1, out_a);
        store_b(device, 0, yb0, out_b);
        store_b(device, 1, yb1, out_b);
        load_x(device, 3, &mut x_b);
        preload(device);
        let ta2 = make_trf_a(device, &x_a);
        let yb2 = run_pair_main(device, 2, &x_a, ta2, out_a);
        let ta3 = make_trf_a(device, &x_b);
        let yb3 = run_pair_main(device, 3, &x_b, ta3, out_a);
        store_b(device, 2, yb2, out_b);
        store_b(device, 3, yb3, out_b);
    } else {
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            if pair + 1 == pairs && blocks % 2 == 0 {
                preload(device);
            }
            let ta0 = make_trf_a(device, &x_a);
            let yb0 = run_pair_main(device, b0, &x_a, ta0, out_a);
            let ta1 = make_trf_a(device, &x_b);
            if b1 + 1 < blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            let yb1 = run_pair_main(device, b1, &x_b, ta1, out_a);
            store_b(device, b0, yb0, out_b);
            store_b(device, b1, yb1, out_b);
        }
        if blocks % 2 == 1 {
            preload(device);
            let tal = make_trf_a(device, &x_a);
            let ybl = run_pair_main(device, blocks - 1, &x_a, tal, out_a);
            store_b(device, blocks - 1, ybl, out_b);
        }
    }
}

/// Wide-K (`In = 4096, Inter = 2048`, `Np = 4, Kp = 64`, `Rb = 256`) SwiGLU `gate+up` preloading
/// weights & block-0 `x` before calling `Ep4TokenDispatch::dispatch_with_overlap` (100% static, `0` `dyn`).
pub type Chips4 = m![{ Symbol<crate::tensor::parallel::Shard<4>> }];

#[allow(clippy::too_many_arguments)]
pub fn run_wide_shared_gate_up<
    Layers: AxisName,
    In: AxisName,
    Inter: AxisName,
    MaxRows: AxisName,
>(
    device: &mut Device,
    gate_w: &WideFp8Weight<Layers, In, Inter, Chips4>,
    up_w: &WideFp8Weight<Layers, In, Inter, Chips4>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips4>,
    live: &Value<Chips4>,
    gate_scale: f32,
    up_scale: f32,
    local_x4: &mut HbmTensor<i8, Chips4, m![MaxRows, In / 2]>,
    global_x4: &mut HbmTensor<
        i8,
        Chips4,
        m![{ Symbol<crate::ops::collective::Pieces<MaxRows, 4>> }, In / 2],
    >,
    x_glob: &mut HbmTensor<
        f8e4m3,
        Chips4,
        m![{ Symbol<crate::ops::collective::Pieces<MaxRows, 4>> }, In],
    >,
    mid: &mut Fp8Rows<MaxRows, Inter, Chips4>,
) {
    type Chips = Chips4;
    const {
        assert!(In::SIZE == 4096);
        assert!(Inter::SIZE == 2048);
        assert!(MaxRows::SIZE >= WideRb::SIZE && MaxRows::SIZE.is_multiple_of(WideRb::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return;
    }
    let wg_dm: DmTensor<f8e4m3, Chips, WideCl, WideSl<In, Inter>, m![Inter % (Inter / 4), In % (In / 64)]> =
        gate_w.view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Inter / (Inter / 4), In / (In / 64), Inter % (Inter / 4), In % (In / 64)]>(layer)
            .to_dm(&mut device.tdma);
    let wu_dm: DmTensor<f8e4m3, Chips, WideCl, WideSl<In, Inter>, m![Inter % (Inter / 4), In % (In / 64)]> =
        up_w.view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Inter / (Inter / 4), In / (In / 64), Inter % (Inter / 4), In % (In / 64)]>(layer)
            .to_dm(&mut device.tdma);

    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_all: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideSl<In, Inter>,
        m![MaxRows / 256, WideRb % 128, In % (In / 64)],
    > = DmTensor::new();
    for blk in 0..blocks {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(
                &mut device.tdma,
                x_all.view_mut().tile::<
                    m![MaxRows / 256],
                    1,
                    m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb % 128, In % (In / 64)],
                >(blk),
            );
    }
    let mut act_all: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideRedSl<Inter>,
        m![MaxRows / 256, WideRb % 8, Inter % (Inter / 16)],
    > = DmTensor::new();

    {
        let run_body = |dev: &mut Device| {
            for blk in 0..blocks {
                let x_trf: TrfTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    WideSl<In, Inter>,
                    m![WideRb % 8],
                    m![WideRb % 128 / 8, In % (In / 64)],
                > = dev
                    .sub
                    .begin(x_all.view().tile::<
                        m![MaxRows / 256],
                        1,
                        m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb % 128, In % (In / 64)],
                    >(blk))
                    .fetch::<m![WideRb % 8, WideRb % 128 / 8, In % (In / 64) / 32], m![In % 32]>()
                    .collect::<m![WideRb % 8, WideRb % 128 / 8, In % (In / 64) / 32], m![In % 32]>()
                    .to_trf();

                let gate_dm: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .main
                    .begin(wg_dm.view())
                    .fetch::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .collect::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Inter % (Inter / 4), In % (In / 64) / 64, WideRb % 128 / 8],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Inter % (Inter / 4), WideRb % 128 / 8]>()
                    .contract_lane::<m![Inter % (Inter / 4), WideRb % 128 / 8], m![WideRb % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<WideRedSl<Inter>, m![Inter % (Inter / 16)]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Inter % (Inter / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
                    .vector_stash()
                    .vector_fp_unary(FpUnaryOp::Sigmoid)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                    .vector_widen_concat::<m![Inter % (Inter / 16)], m![WideRb % 8]>()
                    .vector_final()
                    .transpose::<m![Inter % (Inter / 16) / 2, WideRb % 8], m![Inter % 2 # 8]>()
                    .commit_trim::<m![Inter % 2]>()
                    .commit();

                let up_dm: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .main
                    .begin(wu_dm.view())
                    .fetch::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .collect::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Inter % (Inter / 4), In % (In / 64) / 64, WideRb % 128 / 8],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Inter % (Inter / 4), WideRb % 128 / 8]>()
                    .contract_lane::<m![Inter % (Inter / 4), WideRb % 128 / 8], m![WideRb % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<WideRedSl<Inter>, m![Inter % (Inter / 16)]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Inter % (Inter / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), up_scale)
                    .vector_widen_concat::<m![Inter % (Inter / 16)], m![WideRb % 8]>()
                    .vector_final()
                    .transpose::<m![Inter % (Inter / 16) / 2, WideRb % 8], m![Inter % 2 # 8]>()
                    .commit_trim::<m![Inter % 2]>()
                    .commit();
                drop(x_trf);

                let up_vrf: VrfTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .sub
                    .begin(up_dm.view())
                    .fetch::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .collect::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .to_vrf();
                dev.main
                    .begin(gate_dm.view())
                    .fetch::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .collect::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![WideRb % 8, Inter % (Inter / 16) / 4], m![Inter % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up_vrf)
                    .vector_widen_concat::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                    .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                    .vector_final()
                    .cast::<f8e4m3, m![Inter % 8 # 32]>()
                    .commit_trim::<m![Inter % 8]>()
                    .commit_view(act_all.view_mut().tile::<
                        m![MaxRows / 256],
                        1,
                        m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb % 8, Inter % (Inter / 16)],
                    >(blk));
            }
        };
        crate::ops::collective::dispatch_4bit_overlapped::<MaxRows, In>(
            device, x, live, local_x4, global_x4, x_glob, run_body,
        );
    }
    drop(x_all);
    drop(wg_dm);
    drop(wu_dm);
    for blk in 0..blocks {
        act_all
            .view()
            .tile::<
                m![MaxRows / 256],
                1,
                m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb % 8, Inter % (Inter / 16)],
            >(blk)
            .to_hbm_view(
                &mut device.tdma,
                unsafe { mid.view_mut().reshape::<Chips, m![MaxRows / 256, WideRb, Inter]>() }
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Inter]>(
                        blk,
                    ),
            );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_wide_shared_gate_up_raw4<
    Layers: AxisName,
    In: AxisName,
    Inter: AxisName,
    MaxRows: AxisName,
>(
    device: &mut Device,
    gate_w: &WideFp8Weight<Layers, In, Inter, Chips4>,
    up_w: &WideFp8Weight<Layers, In, Inter, Chips4>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips4>,
    live: &Value<Chips4>,
    gate_scale: f32,
    up_scale: f32,
    local_x4: &mut HbmTensor<i8, Chips4, m![MaxRows, In / 2]>,
    global_x4: &mut HbmTensor<
        i8,
        Chips4,
        m![{ Symbol<crate::ops::collective::Pieces<MaxRows, 4>> }, In / 2],
    >,
    mid: &mut Fp8Rows<MaxRows, Inter, Chips4>,
) {
    type Chips = Chips4;
    const {
        assert!(In::SIZE == 4096);
        assert!(Inter::SIZE == 2048);
        assert!(MaxRows::SIZE >= WideRb::SIZE && MaxRows::SIZE.is_multiple_of(WideRb::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return;
    }
    let wg_dm: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideSl<In, Inter>,
        m![Inter % (Inter / 4), In % (In / 64)],
    > = gate_w
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Inter / (Inter / 4),
            In / (In / 64),
            Inter % (Inter / 4),
            In % (In / 64)
        ]>(layer)
        .to_dm(&mut device.tdma);
    let wu_dm: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        WideSl<In, Inter>,
        m![Inter % (Inter / 4), In % (In / 64)],
    > = up_w
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Inter / (Inter / 4),
            In / (In / 64),
            Inter % (Inter / 4),
            In % (In / 64)
        ]>(layer)
        .to_dm(&mut device.tdma);

    type Wide1xSl<I> = m![WideRb % 4, I / 256, WideRb % 128 / 32];
    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_all: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        Wide1xSl<In>,
        m![MaxRows / 256, WideRb % 32 / 4, In % 256],
    > = DmTensor::new();
    for blk in 0..blocks {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(
                &mut device.tdma,
                x_all.view_mut().tile::<
                    m![MaxRows / 256],
                    1,
                    m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb % 32 / 4, In % 256],
                >(blk),
            );
    }
    type MidBurstSl<I> = m![I / (I / 4), WideRb % 8 / 2, WideRb % 128 / 8];
    let mut burst_all: DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        MidBurstSl<Inter>,
        m![MaxRows / 256, WideRb % 2, Inter % (Inter / 4)],
    > = DmTensor::new();

    {
        let run_body = |dev: &mut Device| {
            for blk in 0..blocks {
                let x_bcast: DmTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    WideXLoadSl<In, Inter>,
                    m![In % 256 / 64, WideRb % 32, In % 64],
                > = dev
                    .sub
                    .begin(x_all.view().tile::<
                        m![MaxRows / 256],
                        1,
                        m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb % 32 / 4, In % 256],
                    >(blk))
                    .fetch::<m![In % 256 / 64, WideRb % 32 / 4], m![In % 64]>()
                    .switch::<WideXLoadSl<In, Inter>, m![In % 256 / 64, WideRb % 32 / 4, WideRb % 4]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 64,
                        },
                    )
                    .collect::<m![In % 256 / 64, WideRb % 32, In % 64 / 32], m![In % 32]>()
                    .commit_trim::<m![In % 32]>()
                    .commit();
                let x_wide: DmTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    WideSl<In, Inter>,
                    m![WideRb % 32, In % 64 / 32, WideRb % 128 / 32, In % 32],
                > = dev
                    .sub
                    .begin(x_bcast.view())
                    .fetch::<m![WideRb % 32, In % 64 / 32, In % 256 / 64], m![In % 32]>()
                    .switch::<WideSl<In, Inter>, m![WideRb % 32, In % 64 / 32, WideRb % 128 / 32]>(
                        SwitchConfig::InterTranspose {
                            slice1: 4,
                            slice0: 1,
                            time0: 1,
                        },
                    )
                    .collect::<m![WideRb % 32, In % 64 / 32, WideRb % 128 / 32], m![In % 32]>()
                    .commit_trim::<m![In % 32]>()
                    .commit();
                drop(x_bcast);
                let x_trf: TrfTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    WideSl<In, Inter>,
                    m![WideRb % 8],
                    m![WideRb % 128 / 8, In % (In / 64)],
                > = dev
                    .sub
                    .begin(x_wide.view())
                    .fetch::<m![WideRb % 8, WideRb % 128 / 32, WideRb % 32 / 8, In % 64 / 32], m![In % 32]>()
                    .collect::<m![WideRb % 8, WideRb % 128 / 8, In % (In / 64) / 32], m![In % 32]>()
                    .to_trf();
                drop(x_wide);

                let gate_dm: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .main
                    .begin(wg_dm.view())
                    .fetch::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .collect::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Inter % (Inter / 4), In % (In / 64) / 64, WideRb % 128 / 8],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Inter % (Inter / 4), WideRb % 128 / 8]>()
                    .contract_lane::<m![Inter % (Inter / 4), WideRb % 128 / 8], m![WideRb % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<WideRedSl<Inter>, m![Inter % (Inter / 16)]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Inter % (Inter / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
                    .vector_stash()
                    .vector_fp_unary(FpUnaryOp::Sigmoid)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                    .vector_widen_concat::<m![Inter % (Inter / 16)], m![WideRb % 8]>()
                    .vector_final()
                    .transpose::<m![Inter % (Inter / 16) / 2, WideRb % 8], m![Inter % 2 # 8]>()
                    .commit_trim::<m![Inter % 2]>()
                    .commit();

                let up_dm: DmTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .main
                    .begin(wu_dm.view())
                    .fetch::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .collect::<m![Inter % (Inter / 4), In % (In / 64) / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Inter % (Inter / 4), In % (In / 64) / 64, WideRb % 128 / 8],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Inter % (Inter / 4), WideRb % 128 / 8]>()
                    .contract_lane::<m![Inter % (Inter / 4), WideRb % 128 / 8], m![WideRb % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<WideRedSl<Inter>, m![Inter % (Inter / 16)]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Inter % (Inter / 16), WideRb % 8 / 4], m![WideRb % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), up_scale)
                    .vector_widen_concat::<m![Inter % (Inter / 16)], m![WideRb % 8]>()
                    .vector_final()
                    .transpose::<m![Inter % (Inter / 16) / 2, WideRb % 8], m![Inter % 2 # 8]>()
                    .commit_trim::<m![Inter % 2]>()
                    .commit();
                drop(x_trf);

                let up_vrf: VrfTensor<
                    f32,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .sub
                    .begin(up_dm.view())
                    .fetch::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .collect::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .to_vrf();
                let act_dm: DmTensor<
                    f8e4m3,
                    Chips,
                    WideCl,
                    WideRedSl<Inter>,
                    m![WideRb % 8, Inter % (Inter / 16)],
                > = dev
                    .main
                    .begin(gate_dm.view())
                    .fetch::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .collect::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![WideRb % 8, Inter % (Inter / 16) / 4], m![Inter % 4]>(
                    )
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up_vrf)
                    .vector_widen_concat::<m![WideRb % 8, Inter % (Inter / 16) / 8], m![Inter % 8]>(
                    )
                    .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                    .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                    .vector_final()
                    .cast::<f8e4m3, m![Inter % 8 # 32]>()
                    .commit_trim::<m![Inter % 8]>()
                    .commit();
                dev.sub
                    .begin(act_dm.view())
                    .fetch::<m![WideRb % 2, WideRb % 8 / 2], m![Inter % (Inter / 16)]>()
                    .switch::<MidBurstSl<Inter>, m![WideRb % 2, Inter % (Inter / 4) / (Inter / 16)]>(
                        SwitchConfig::InterTranspose {
                            slice1: 4,
                            slice0: 16,
                            time0: 1,
                        },
                    )
                    .collect::<m![WideRb % 2, Inter % (Inter / 4) / 32], m![Inter % 32]>()
                    .commit_trim::<m![Inter % 32]>()
                    .commit_view(burst_all.view_mut().tile::<
                        m![MaxRows / 256],
                        1,
                        m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb % 2, Inter % (Inter / 4)],
                    >(blk));
            }
        };
        crate::ops::collective::dispatch_4bit_raw::<MaxRows, In>(
            device, x, live, local_x4, global_x4, run_body,
        );
    }
    drop(x_all);
    drop(wg_dm);
    drop(wu_dm);
    for blk in 0..blocks {
        burst_all
            .view()
            .tile::<
                m![MaxRows / 256],
                1,
                m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb % 2, Inter % (Inter / 4)],
            >(blk)
            .to_hbm_view(
                &mut device.tdma,
                unsafe { mid.view_mut().reshape::<Chips, m![MaxRows / 256, WideRb, Inter]>() }
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Inter]>(
                        blk,
                    ),
            );
    }
}

pub type WideDownWeight<Layers, In, Out, Chips = Chip> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Layers,
        Out / (Out / 8),
        In / (In / 32),
        Out % (Out / 8),
        In % (In / 32)
    ],
>;

#[allow(clippy::too_many_arguments)]
pub fn run_shared_down_wide_and_alltoall<
    Layers: AxisName,
    In: AxisName,
    Out: AxisName,
    MaxRows: AxisName,
>(
    device: &mut Device,
    down_w: &WideDownWeight<Layers, In, Out, Chips4>,
    layer: usize,
    mid: &Fp8Rows<MaxRows, In, Chips4>,
    local_global_4: &HbmTensor<
        i8,
        Chips4,
        m![{ Symbol<crate::ops::collective::Pieces<MaxRows, 4>> }, Out / 2],
    >,
    shared_bf16: &mut Bf16Rows<MaxRows, Out, Chips4>,
    live: &Value<Chips4>,
    down_scale: f32,
    fp8_scale: f32,
    exchanged_4: &mut crate::ops::collective::ExchangedFp4<MaxRows, Out>,
    out_bf16: &mut Bf16Rows<MaxRows, Out, Chips4>,
) {
    shared_down_a2a(
        device,
        down_w,
        layer,
        mid,
        local_global_4,
        shared_bf16,
        live,
        down_scale,
        exchanged_4,
    );
    crate::ops::collective::decode_exchanged_add::<MaxRows, Out>(
        device,
        exchanged_4,
        shared_bf16,
        live,
        fp8_scale,
        out_bf16,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn shared_down_a2a<Layers: AxisName, In: AxisName, Out: AxisName, MaxRows: AxisName>(
    device: &mut Device,
    down_w: &WideDownWeight<Layers, In, Out, Chips4>,
    layer: usize,
    mid: &Fp8Rows<MaxRows, In, Chips4>,
    local_global_4: &HbmTensor<
        i8,
        Chips4,
        m![{ Symbol<crate::ops::collective::Pieces<MaxRows, 4>> }, Out / 2],
    >,
    shared_bf16: &mut Bf16Rows<MaxRows, Out, Chips4>,
    live: &Value<Chips4>,
    down_scale: f32,
    exchanged_4: &mut crate::ops::collective::ExchangedFp4<MaxRows, Out>,
) {
    type Chips = Chips4;
    type OutCl<O> = m![O / (O / 2)];
    type WDnSl<I, O> = m![O % (O / 2) / (O / 16), I / (I / 32)];
    type WDnXLoadSl<I, O> = m![O % (O / 2) / (O / 16), I / 256, Rb / 32];
    type WDn1xSl<I> = m![Rb % 8, I / 256, Rb / 32];
    type WDnRedSl<O> = m![
        O % (O / 2) / (O / 16),
        O % (O / 16) / (O / 32),
        Rb % 32 / 8,
        Rb / 32
    ];
    const {
        assert!(In::SIZE == 2048);
        assert!(Out::SIZE == 4096);
        assert!(MaxRows::SIZE == 1024);
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks256 = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
    if blocks == 0 {
        return;
    }
    let w_dm: DmTensor<
        f8e4m3,
        Chips,
        OutCl<Out>,
        WDnSl<In, Out>,
        m![Out % (Out / 16), In % (In / 32)],
    > = down_w
        .view()
        .tile::<
            m![Layers],
            1,
            m![Layers = 1 # Layers, Out / (Out / 8), In / (In / 32), Out % (Out / 8), In % (In / 32)],
        >(layer)
        .to_dm(&mut device.tdma);

    let x_blk = unsafe {
        mid.view()
            .reshape::<Chips, m![MaxRows / 256, WideRb / 128, Rb, In]>()
    };
    let mut x_all: DmTensor<
        f8e4m3,
        Chips,
        OutCl<Out>,
        WDn1xSl<In>,
        m![MaxRows / 256, WideRb / 128, Rb % 32 / 8, In % 256],
    > = DmTensor::new();
    for blk in 0..blocks256 {
        x_blk
            .clone()
            .tile::<
                m![MaxRows / 256],
                1,
                m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb / 128, Rb, In],
            >(blk)
            .to_dm_view(
                &mut device.tdma,
                x_all.view_mut().tile::<
                    m![MaxRows / 256],
                    1,
                    m![
                        MaxRows / 256 = 1 #{!} (MaxRows / 256),
                        WideRb / 128,
                        Rb % 32 / 8,
                        In % 256
                    ],
                >(blk),
            );
    }
    let mut y_all: DmTensor<
        bf16,
        Chips,
        OutCl<Out>,
        WDnRedSl<Out>,
        m![MaxRows / 128, Rb % 8, Out % (Out / 32)],
    > = DmTensor::new();

    let x_all_128: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        OutCl<Out>,
        WDn1xSl<In>,
        m![MaxRows / 128, Rb % 32 / 8, In % 256],
    > = unsafe { x_all.view().reshape() };
    crate::ops::collective::alltoall_4bit_raw::<MaxRows, Out>(
        device,
        local_global_4,
        shared_bf16,
        live,
        exchanged_4,
        |dev, sh_out| {
            for blk in 0..blocks {
                let x_bcast: DmTensor<
                    f8e4m3,
                    Chips,
                    OutCl<Out>,
                    WDnXLoadSl<In, Out>,
                    m![In % 256 / 64, Rb % 32, In % 64],
                > = dev
                    .sub
                    .begin(x_all_128.clone().tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 # (MaxRows / 128), Rb % 32 / 8, In % 256],
                    >(blk))
                    .fetch::<m![In % 256 / 64, Rb % 32 / 8], m![In % 64]>()
                    .switch::<WDnXLoadSl<In, Out>, m![In % 256 / 64, Rb % 32 / 8, Rb % 8]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 8,
                            slice0: 32,
                        },
                    )
                    .collect::<m![In % 256 / 64, Rb % 32, In % 64 / 32], m![In % 32]>()
                    .commit_trim::<m![In % 32]>()
                    .commit();
                let x_trf: TrfTensor<
                    f8e4m3,
                    Chips,
                    OutCl<Out>,
                    WDnSl<In, Out>,
                    m![Rb % 8],
                    m![Rb % 32 / 8, Rb / 32, In % (In / 32)],
                > = dev
                    .sub
                    .begin(x_bcast.view())
                    .fetch::<m![Rb % 8, Rb % 32 / 8, In % 256 / 64], m![In % 64]>()
                    .switch::<WDnSl<In, Out>, m![Rb % 8, Rb % 32 / 8, Rb / 32]>(
                        SwitchConfig::InterTranspose {
                            slice1: 4,
                            slice0: 1,
                            time0: 1,
                        },
                    )
                    .collect::<m![Rb % 8, Rb % 32 / 8, Rb / 32, In % (In / 32) / 32], m![In % 32]>()
                    .to_trf();
                drop(x_bcast);

                dev.main
                    .begin(w_dm.view())
                    .fetch::<m![Out % (Out / 16), In % (In / 32) / 32], m![In % 32]>()
                    .collect::<m![Out % (Out / 16), In % (In / 32) / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Out % (Out / 16), In % (In / 32) / 64, Rb % 32 / 8, Rb / 32],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Out % (Out / 16), Rb % 32 / 8, Rb / 32]>()
                    .contract_lane::<m![Out % (Out / 16), Rb % 32 / 8, Rb / 32], m![Rb % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<WDnRedSl<Out>, m![Out % (Out / 32)]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Out % (Out / 32), Rb % 8 / 4], m![Rb % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), down_scale)
                    .vector_widen_concat::<m![Out % (Out / 32)], m![Rb % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Rb % 8 # 16]>()
                    .transpose::<m![Out % (Out / 32) / 4, Rb % 8], m![Out % 4 # 16]>()
                    .commit_trim::<m![Out % 4]>()
                    .commit_view(y_all.view_mut().tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb % 8, Out % (Out / 32)],
                    >(blk));
                drop(x_trf);
            }
            let y_256: DmTensorView<
                '_,
                bf16,
                Chips,
                OutCl<Out>,
                WDnRedSl<Out>,
                m![MaxRows / 256, WideRb / 128, Rb % 8, Out % (Out / 32)],
            > = unsafe { y_all.view().reshape() };
            for blk in 0..blocks256 {
                y_256
                    .clone()
                    .tile::<
                        m![MaxRows / 256],
                        1,
                        m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb / 128, Rb % 8, Out % (Out / 32)],
                    >(blk)
                    .to_hbm_view(
                        &mut dev.tdma,
                        unsafe {
                            sh_out
                                .view_mut()
                                .reshape::<Chips, m![MaxRows / 256, WideRb / 128, Rb, Out]>()
                        }
                        .tile::<
                            m![MaxRows / 256],
                            1,
                            m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb / 128, Rb, Out],
                        >(blk),
                    );
            }
        },
    );
}

pub type LowMulticastWeight<Layers, In, Out, Chips = Chip> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Layers,
        Out / (Out / 8),
        In / (In / 16),
        Out % (Out / 8),
        In % (In / 16)
    ],
>;

#[allow(clippy::too_many_arguments)]
pub fn forward_wide_wqb_fp8<
    Layers: AxisName,
    In: AxisName,
    Out: AxisName,
    MaxRows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    weights: &LayeredFp8Weight<Layers, In, Out, Chips>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out: &mut Fp8Rows<MaxRows, Out, Chips>,
) {
    let mut w_dm: WideProjWeightDm<In, Out, Chips> = DmTensor::new();
    load_proj_weight(device, weights, layer, &mut w_dm);
    wide_wqb_loaded(device, &w_dm, x, live, scale, out);
}

#[allow(clippy::too_many_arguments)]
pub fn wide_wqb_loaded<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>(
    device: &mut Device,
    w_dm: &WideProjWeightDm<In, Out, Chips>,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out: &mut Fp8Rows<MaxRows, Out, Chips>,
) {
    type QSl<I, O> = m![O / (O / 16), I / (I / 16)];
    type QXLoadSl<I, O> = m![O / (O / 16), I / 256, WideRb % 128 / 32];
    type QRedSl<O> = m![O / (O / 16), WideRb % 32 / 8, WideRb % 128 / 32];
    const {
        assert!(In::SIZE == 1024);
        assert!(Out::SIZE == 8192);
        assert!(MaxRows::SIZE == 1024);
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return;
    }

    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_a: DmTensor<f8e4m3, Chips, WideCl, QXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let mut x_b: DmTensor<f8e4m3, Chips, WideCl, QXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let load_x = |dev: &mut Device,
                  blk: usize,
                  dst: &mut DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        QXLoadSl<In, Out>,
        m![WideRb % 32, In % 256],
    >| {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let make_trf =
        |dev: &mut Device,
         src: &DmTensor<f8e4m3, Chips, WideCl, QXLoadSl<In, Out>, m![WideRb % 32, In % 256]>|
         -> TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            QSl<In, Out>,
            m![WideRb % 8],
            m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 16)],
        > {
            dev.sub
                .begin(src.view())
                .fetch::<m![WideRb % 8, WideRb % 32 / 8, In % 256 / 64], m![In % 64]>()
                .switch::<QSl<In, Out>, m![WideRb % 8, WideRb % 32 / 8, WideRb % 128 / 32]>(
                    SwitchConfig::InterTranspose {
                        slice1: 4,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![
                    WideRb % 8,
                    WideRb % 32 / 8,
                    WideRb % 128 / 32,
                    In % (In / 16) / 32
                ], m![In % 32]>()
                .to_trf()
        };
    let run_main = |dev: &mut Device,
                    x_trf: &TrfTensor<
        f8e4m3,
        Chips,
        WideCl,
        QSl<In, Out>,
        m![WideRb % 8],
        m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 16)],
    >|
     -> DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        QRedSl<Out>,
        m![WideRb % 8, Out % (Out / 16)],
    > {
        dev.main
            .begin(w_dm.view())
            .fetch::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
            .collect::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
            .contract_outer::<
                m![Out % (Out / 16), In % (In / 16) / 64, WideRb % 32 / 8, WideRb % 128 / 32],
                m![In % 64],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Out % (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32]>()
            .contract_lane::<m![Out % (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32], m![WideRb % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<QRedSl<Out>, m![Out % (Out / 16)]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Out % (Out / 16), WideRb % 8 / 4], m![WideRb % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![Out % (Out / 16)], m![WideRb % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
            .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
            .vector_final()
            .cast::<f8e4m3, m![WideRb % 8 # 32]>()
            .transpose::<m![Out % (Out / 16) / 8, WideRb % 8], m![Out % 8 # 32]>()
            .commit_trim::<m![Out % 8]>()
            .commit()
    };
    let store_y =
        |dev: &mut Device,
         blk: usize,
         y_dm: DmTensor<f8e4m3, Chips, WideCl, QRedSl<Out>, m![WideRb % 8, Out % (Out / 16)]>,
         out: &mut Fp8Rows<MaxRows, Out, Chips>| {
            y_dm.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out.view_mut()
                    .reshape::<Chips, m![MaxRows / 256, WideRb, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Out]>(
                blk,
            ),
        );
        };
    load_x(device, 0, &mut x_a);
    if blocks == 2 {
        load_x(device, 1, &mut x_b);
        let t0 = make_trf(device, &x_a);
        let y0 = run_main(device, &t0);
        let t1 = make_trf(device, &x_b);
        drop(t0);
        store_y(device, 0, y0, out);
        let y1 = run_main(device, &t1);
        drop(t1);
        store_y(device, 1, y1, out);
    } else if blocks == 4 {
        load_x(device, 1, &mut x_b);
        let t0 = make_trf(device, &x_a);
        let y0 = run_main(device, &t0);
        let t1 = make_trf(device, &x_b);
        drop(t0);
        load_x(device, 2, &mut x_a);
        let y1 = run_main(device, &t1);
        store_y(device, 0, y0, out);
        drop(t1);
        store_y(device, 1, y1, out);
        load_x(device, 3, &mut x_b);
        let t2 = make_trf(device, &x_a);
        let y2 = run_main(device, &t2);
        let t3 = make_trf(device, &x_b);
        drop(t2);
        store_y(device, 2, y2, out);
        let y3 = run_main(device, &t3);
        drop(t3);
        store_y(device, 3, y3, out);
    } else {
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            let t0 = make_trf(device, &x_a);
            let y0 = run_main(device, &t0);
            let t1 = make_trf(device, &x_b);
            drop(t0);
            if b1 + 1 < blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            let y1 = run_main(device, &t1);
            store_y(device, b0, y0, out);
            drop(t1);
            store_y(device, b1, y1, out);
        }
        if blocks % 2 == 1 {
            let tl = make_trf(device, &x_a);
            let yl = run_main(device, &tl);
            drop(tl);
            store_y(device, blocks - 1, yl, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn forward_wide_wob_bf16<
    Layers: AxisName,
    In: AxisName,
    Out: AxisName,
    MaxRows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    weights: &LayeredFp8Weight<Layers, In, Out, Chips>,
    layer: usize,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out: &mut Bf16Rows<MaxRows, Out, Chips>,
) {
    let mut w_dm: WideProjWeightDm<In, Out, Chips> = DmTensor::new();
    load_proj_weight(device, weights, layer, &mut w_dm);
    wide_wob_loaded(device, &w_dm, x, live, scale, out);
}

/// Output DM tensor of a `256`-row wide BF16 projection (`16 KiB/slice` for `1024` rows).
pub type WideOutSl<Out> = m![Out / (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32];
pub type WideOutDm<Out, MaxRows, Chips = Chip> =
    DmTensor<bf16, Chips, WideCl, WideOutSl<Out>, m![MaxRows / 256, WideRb % 8, Out % (Out / 16)]>;

#[allow(clippy::too_many_arguments)]
pub fn wide_wob_loaded_dm<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>(
    device: &mut Device,
    w_dm: &WideProjWeightDm<In, Out, Chips>,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
) -> WideOutDm<Out, MaxRows, Chips> {
    type OSl<I, O> = m![O / (O / 16), I / (I / 16)];
    type OXLoadSl<I, O> = m![O / (O / 16), I / 256, WideRb % 128 / 32];
    const {
        assert!(In::SIZE == 1024);
        assert!(Out::SIZE == 4096);
        assert!(MaxRows::SIZE == 1024);
    }
    let mut y_all: WideOutDm<Out, MaxRows, Chips> = DmTensor::new();
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return y_all;
    }

    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_a: DmTensor<f8e4m3, Chips, WideCl, OXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let mut x_b: DmTensor<f8e4m3, Chips, WideCl, OXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let load_x = |dev: &mut Device,
                  blk: usize,
                  dst: &mut DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        OXLoadSl<In, Out>,
        m![WideRb % 32, In % 256],
    >| {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let make_trf =
        |dev: &mut Device,
         src: &DmTensor<f8e4m3, Chips, WideCl, OXLoadSl<In, Out>, m![WideRb % 32, In % 256]>|
         -> TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            OSl<In, Out>,
            m![WideRb % 8],
            m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 16)],
        > {
            dev.sub
                .begin(src.view())
                .fetch::<m![WideRb % 8, WideRb % 32 / 8, In % 256 / 64], m![In % 64]>()
                .switch::<OSl<In, Out>, m![WideRb % 8, WideRb % 32 / 8, WideRb % 128 / 32]>(
                    SwitchConfig::InterTranspose {
                        slice1: 4,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![
                    WideRb % 8,
                    WideRb % 32 / 8,
                    WideRb % 128 / 32,
                    In % (In / 16) / 32
                ], m![In % 32]>()
                .to_trf()
        };
    let run_main = |dev: &mut Device,
                    blk: usize,
                    x_trf: &TrfTensor<
        f8e4m3,
        Chips,
        WideCl,
        OSl<In, Out>,
        m![WideRb % 8],
        m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 16)],
    >,
                    y_all: &mut WideOutDm<Out, MaxRows, Chips>| {
        dev.main
            .begin(w_dm.view())
            .fetch::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
            .collect::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
            .contract_outer::<
                m![Out % (Out / 16), In % (In / 16) / 64, WideRb % 32 / 8, WideRb % 128 / 32],
                m![In % 64],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Out % (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32]>()
            .contract_lane::<m![Out % (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32], m![WideRb % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<WideOutSl<Out>, m![Out % (Out / 16)]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Out % (Out / 16), WideRb % 8 / 4], m![WideRb % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![Out % (Out / 16)], m![WideRb % 8]>()
            .vector_final()
            .cast::<bf16, m![WideRb % 8 # 16]>()
            .transpose::<m![Out % (Out / 16) / 4, WideRb % 8], m![Out % 4 # 16]>()
            .commit_trim::<m![Out % 4]>()
            .commit_view(y_all.view_mut().tile::<
                m![MaxRows / 256],
                1,
                m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb % 8, Out % (Out / 16)],
            >(blk));
    };
    load_x(device, 0, &mut x_a);
    if blocks == 2 {
        load_x(device, 1, &mut x_b);
        let t0 = make_trf(device, &x_a);
        run_main(device, 0, &t0, &mut y_all);
        let t1 = make_trf(device, &x_b);
        drop(t0);
        run_main(device, 1, &t1, &mut y_all);
        drop(t1);
    } else if blocks == 4 {
        load_x(device, 1, &mut x_b);
        let t0 = make_trf(device, &x_a);
        run_main(device, 0, &t0, &mut y_all);
        let t1 = make_trf(device, &x_b);
        drop(t0);
        load_x(device, 2, &mut x_a);
        run_main(device, 1, &t1, &mut y_all);
        drop(t1);
        load_x(device, 3, &mut x_b);
        let t2 = make_trf(device, &x_a);
        run_main(device, 2, &t2, &mut y_all);
        let t3 = make_trf(device, &x_b);
        drop(t2);
        run_main(device, 3, &t3, &mut y_all);
        drop(t3);
    } else {
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            let t0 = make_trf(device, &x_a);
            run_main(device, b0, &t0, &mut y_all);
            let t1 = make_trf(device, &x_b);
            drop(t0);
            if b1 + 1 < blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            run_main(device, b1, &t1, &mut y_all);
            drop(t1);
        }
        if blocks % 2 == 1 {
            let tl = make_trf(device, &x_a);
            run_main(device, blocks - 1, &tl, &mut y_all);
            drop(tl);
        }
    }
    y_all
}

#[allow(clippy::too_many_arguments)]
pub fn wide_wob_loaded<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>(
    device: &mut Device,
    w_dm: &WideProjWeightDm<In, Out, Chips>,
    x: &Fp8Rows<MaxRows, In, Chips>,
    live: &Value<Chips>,
    scale: f32,
    out: &mut Bf16Rows<MaxRows, Out, Chips>,
) {
    type OSl<I, O> = m![O / (O / 16), I / (I / 16)];
    type OXLoadSl<I, O> = m![O / (O / 16), I / 256, WideRb % 128 / 32];
    type ORedSl<O> = m![O / (O / 16), WideRb % 32 / 8, WideRb % 128 / 32];
    const {
        assert!(In::SIZE == 1024);
        assert!(Out::SIZE == 4096);
        assert!(MaxRows::SIZE == 1024);
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + WideRb::SIZE - 1) / WideRb::SIZE;
    if blocks == 0 {
        return;
    }

    let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRb, In]>() };
    let mut x_a: DmTensor<f8e4m3, Chips, WideCl, OXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let mut x_b: DmTensor<f8e4m3, Chips, WideCl, OXLoadSl<In, Out>, m![WideRb % 32, In % 256]> =
        DmTensor::new();
    let load_x = |dev: &mut Device,
                  blk: usize,
                  dst: &mut DmTensor<
        f8e4m3,
        Chips,
        WideCl,
        OXLoadSl<In, Out>,
        m![WideRb % 32, In % 256],
    >| {
        x_blk
            .clone()
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRb, In]>(blk)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let make_trf =
        |dev: &mut Device,
         src: &DmTensor<f8e4m3, Chips, WideCl, OXLoadSl<In, Out>, m![WideRb % 32, In % 256]>|
         -> TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            OSl<In, Out>,
            m![WideRb % 8],
            m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 16)],
        > {
            dev.sub
                .begin(src.view())
                .fetch::<m![WideRb % 8, WideRb % 32 / 8, In % 256 / 64], m![In % 64]>()
                .switch::<OSl<In, Out>, m![WideRb % 8, WideRb % 32 / 8, WideRb % 128 / 32]>(
                    SwitchConfig::InterTranspose {
                        slice1: 4,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![
                    WideRb % 8,
                    WideRb % 32 / 8,
                    WideRb % 128 / 32,
                    In % (In / 16) / 32
                ], m![In % 32]>()
                .to_trf()
        };
    let run_main = |dev: &mut Device,
                    x_trf: &TrfTensor<
        f8e4m3,
        Chips,
        WideCl,
        OSl<In, Out>,
        m![WideRb % 8],
        m![WideRb % 32 / 8, WideRb % 128 / 32, In % (In / 16)],
    >|
     -> DmTensor<
        bf16,
        Chips,
        WideCl,
        ORedSl<Out>,
        m![WideRb % 8, Out % (Out / 16)],
    > {
        dev.main
            .begin(w_dm.view())
            .fetch::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
            .collect::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
            .contract_outer::<
                m![Out % (Out / 16), In % (In / 16) / 64, WideRb % 32 / 8, WideRb % 128 / 32],
                m![In % 64],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Out % (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32]>()
            .contract_lane::<m![Out % (Out / 16), WideRb % 32 / 8, WideRb % 128 / 32], m![WideRb % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<ORedSl<Out>, m![Out % (Out / 16)]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Out % (Out / 16), WideRb % 8 / 4], m![WideRb % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![Out % (Out / 16)], m![WideRb % 8]>()
            .vector_final()
            .cast::<bf16, m![WideRb % 8 # 16]>()
            .transpose::<m![Out % (Out / 16) / 4, WideRb % 8], m![Out % 4 # 16]>()
            .commit_trim::<m![Out % 4]>()
            .commit()
    };
    let store_y =
        |dev: &mut Device,
         blk: usize,
         y_dm: DmTensor<bf16, Chips, WideCl, ORedSl<Out>, m![WideRb % 8, Out % (Out / 16)]>,
         out: &mut Bf16Rows<MaxRows, Out, Chips>| {
            y_dm.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out.view_mut()
                    .reshape::<Chips, m![MaxRows / 256, WideRb, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRb, Out]>(
                blk,
            ),
        );
        };
    load_x(device, 0, &mut x_a);
    if blocks == 2 {
        load_x(device, 1, &mut x_b);
        let t0 = make_trf(device, &x_a);
        let y0 = run_main(device, &t0);
        let t1 = make_trf(device, &x_b);
        drop(t0);
        store_y(device, 0, y0, out);
        let y1 = run_main(device, &t1);
        drop(t1);
        store_y(device, 1, y1, out);
    } else if blocks == 4 {
        load_x(device, 1, &mut x_b);
        let t0 = make_trf(device, &x_a);
        let y0 = run_main(device, &t0);
        let t1 = make_trf(device, &x_b);
        drop(t0);
        load_x(device, 2, &mut x_a);
        let y1 = run_main(device, &t1);
        store_y(device, 0, y0, out);
        drop(t1);
        store_y(device, 1, y1, out);
        load_x(device, 3, &mut x_b);
        let t2 = make_trf(device, &x_a);
        let y2 = run_main(device, &t2);
        let t3 = make_trf(device, &x_b);
        drop(t2);
        store_y(device, 2, y2, out);
        let y3 = run_main(device, &t3);
        drop(t3);
        store_y(device, 3, y3, out);
    } else {
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_x(device, b1, &mut x_b);
            let t0 = make_trf(device, &x_a);
            let y0 = run_main(device, &t0);
            let t1 = make_trf(device, &x_b);
            drop(t0);
            if b1 + 1 < blocks {
                load_x(device, b1 + 1, &mut x_a);
            }
            let y1 = run_main(device, &t1);
            store_y(device, b0, y0, out);
            drop(t1);
            store_y(device, b1, y1, out);
        }
        if blocks % 2 == 1 {
            let tl = make_trf(device, &x_a);
            let yl = run_main(device, &tl);
            drop(tl);
            store_y(device, blocks - 1, yl, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_shared_down_and_alltoall<
    Layers: AxisName,
    In: AxisName,
    Out: AxisName,
    MaxRows: AxisName,
>(
    device: &mut Device,
    down_w: &LayeredFp8Weight<Layers, In, Out, Chips4>,
    layer: usize,
    mid: &Fp8Rows<MaxRows, In, Chips4>,
    local_global_4: &HbmTensor<
        i8,
        Chips4,
        m![{ Symbol<crate::ops::collective::Pieces<MaxRows, 4>> }, Out / 2],
    >,
    shared_bf16: &mut Bf16Rows<MaxRows, Out, Chips4>,
    live: &Value<Chips4>,
    down_scale: f32,
    fp8_scale: f32,
    exchanged_4: &mut crate::ops::collective::ExchangedFp4<MaxRows, Out>,
    out_bf16: &mut Bf16Rows<MaxRows, Out, Chips4>,
) {
    type Chips = Chips4;
    const {
        assert!(In::SIZE == 2048);
        assert!(Out::SIZE == 4096);
        assert!(MaxRows::SIZE == 1024);
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
    if blocks == 0 {
        return;
    }
    let w_dm: WeightDm<In, Out, Chips> = down_w
        .view()
        .tile::<
            m![Layers],
            1,
            m![Layers = 1 # Layers, Out / (Out / 16), In / (In / 16), Out % (Out / 16), In % (In / 16)],
        >(layer)
        .to_dm(&mut device.tdma);
    let x_blk = unsafe { mid.view().reshape::<Chips, m![MaxRows / 128, Rb, In]>() };
    let mut x_all: DmTensor<
        f8e4m3,
        Chips,
        Cl,
        Sl<In, Out>,
        m![MaxRows / 128, Rb % 64, In % (In / 16)],
    > = DmTensor::new();
    for blk in 0..blocks {
        x_blk
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(blk)
            .to_dm_view(
                &mut device.tdma,
                x_all.view_mut().tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb % 64, In % (In / 16)],
                >(blk),
            );
    }
    let mut y_all: DmTensor<
        bf16,
        Chips,
        Cl,
        RedSl<Out>,
        m![MaxRows / 128, Rb % 8, Out % (Out / 32)],
    > = DmTensor::new();

    crate::ops::collective::alltoall_4bit_and_add_shared::<MaxRows, Out>(
        device,
        local_global_4,
        shared_bf16,
        live,
        fp8_scale,
        exchanged_4,
        out_bf16,
        |dev, sh_out| {
            for blk in 0..blocks {
                let x_trf: ActTrf<In, Out, Chips> = dev
                    .sub
                    .begin(x_all.view().tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 # (MaxRows / 128), Rb % 64, In % (In / 16)],
                    >(blk))
                    .fetch::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                    .collect::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                    .to_trf();

                dev.main
                    .begin(w_dm.view())
                    .fetch::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
                    .collect::<m![Out % (Out / 16), In % (In / 16) / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Out % (Out / 16), In % (In / 16) / 64, Rb % 64 / 8],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Out % (Out / 16), Rb % 64 / 8]>()
                    .contract_lane::<m![Out % (Out / 16), Rb % 64 / 8], m![Rb % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<RedSl<Out>, m![Out % (Out / 32)]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Out % (Out / 32), Rb % 8 / 4], m![Rb % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), down_scale)
                    .vector_widen_concat::<m![Out % (Out / 32)], m![Rb % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Rb % 8 # 16]>()
                    .transpose::<m![Out % (Out / 32) / 4, Rb % 8], m![Out % 4 # 16]>()
                    .commit_trim::<m![Out % 4]>()
                    .commit_view(y_all.view_mut().tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb % 8, Out % (Out / 32)],
                    >(blk));
                drop(x_trf);
            }
            for blk in 0..blocks {
                y_all
                    .view()
                    .tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 # (MaxRows / 128), Rb % 8, Out % (Out / 32)],
                    >(blk)
                    .to_hbm_view(
                        &mut dev.tdma,
                        unsafe {
                            sh_out
                                .view_mut()
                                .reshape::<Chips, m![MaxRows / 128, Rb, Out]>()
                        }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Out]>(
                            blk,
                        ),
                    );
            }
        },
    );
}

/// Model-agnostic 512-slice batched FP8 SwiGLU leaf (`gate`, `up`, `SiLU`, `down`) for shared experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BatchedFp8SwiGlu<In: AxisName, Inter: AxisName, MaxRows: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (In, Inter, MaxRows, Chips)>,
);

impl<In: AxisName, Inter: AxisName, MaxRows: AxisName, Chips: M>
    BatchedFp8SwiGlu<In, Inter, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_with_pre_bcast<Layers: AxisName>(
        &self,
        device: &mut Device,
        gate_w: &LayeredFp8Weight<Layers, In, Inter, Chips>,
        up_w: &LayeredFp8Weight<Layers, In, Inter, Chips>,
        down_w: &LayeredFp8Weight<Layers, Inter, In, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        gate_scale: f32,
        up_scale: f32,
        down_scale: f32,
        mid: &mut Fp8Rows<MaxRows, Inter, Chips>,
        out: &mut Bf16Rows<MaxRows, In, Chips>,
        mut launch_bcast: impl FnMut(&mut Device),
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE.is_multiple_of(1024));
            assert!(Inter::SIZE >= 1024 && Inter::SIZE.is_multiple_of(1024));
            assert!(MaxRows::SIZE >= Rb::SIZE && MaxRows::SIZE.is_multiple_of(Rb::SIZE));
            assert!((Inter::SIZE / 16) * (In::SIZE / 16) <= 32768);
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
        if blocks == 0 {
            return;
        }

        let load_w = |device: &mut Device,
                      tbl: &LayeredFp8Weight<Layers, In, Inter, Chips>|
         -> WeightDm<In, Inter, Chips> {
            tbl.view()
                .tile::<m![Layers], 1, m![
                    Layers = 1 # Layers,
                    Inter / (Inter / 16),
                    In / (In / 16),
                    Inter % (Inter / 16),
                    In % (In / 16)
                ]>(layer)
                .to_dm(&mut device.tdma)
        };
        // Preload weights and block-0 activations BEFORE `launch_bcast` so `Main` runs while PCIe is in flight!
        let wg_dm = load_w(device, gate_w);
        let wu_dm = load_w(device, up_w);

        let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Rb, In]>() };
        let mut x_cur: ActDm<In, Inter, Chips> = DmTensor::new();
        x_blk
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(0)
            .to_dm_view(&mut device.tdma, x_cur.view_mut());

        // Launch 4-chip PCIe `Broadcast<4>` right before block-0 `Main` compute!
        launch_bcast(device);

        for blk in 0..blocks {
            let x_trf: ActTrf<In, Inter, Chips> = device
                .sub
                .begin(x_cur.view())
                .fetch::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .to_trf();

            let mut x_next: ActDm<In, Inter, Chips> = DmTensor::new();
            if blk + 1 < blocks {
                x_blk
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(
                        blk + 1,
                    )
                    .to_dm_view(&mut device.tdma, x_next.view_mut());
            }

            let gate_dm: SumDm<Inter, Chips> = device
                .main
                .begin(wg_dm.view())
                .fetch::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Inter % (Inter / 16), In % (In / 16) / 64, Rb % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Inter % (Inter / 16), Rb % 64 / 8]>()
                .contract_lane::<m![Inter % (Inter / 16), Rb % 64 / 8], m![Rb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Inter>, m![Inter % (Inter / 32)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Inter % (Inter / 32), Rb % 8 / 4], m![Rb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
                .vector_stash()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_widen_concat::<m![Inter % (Inter / 32)], m![Rb % 8]>()
                .vector_final()
                .transpose::<m![Inter % (Inter / 32) / 2, Rb % 8], m![Inter % 2 # 8]>()
                .commit_trim::<m![Inter % 2]>()
                .commit();

            let up_dm: SumDm<Inter, Chips> = device
                .main
                .begin(wu_dm.view())
                .fetch::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Inter % (Inter / 16), In % (In / 16) / 64, Rb % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Inter % (Inter / 16), Rb % 64 / 8]>()
                .contract_lane::<m![Inter % (Inter / 16), Rb % 64 / 8], m![Rb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Inter>, m![Inter % (Inter / 32)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Inter % (Inter / 32), Rb % 8 / 4], m![Rb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), up_scale)
                .vector_widen_concat::<m![Inter % (Inter / 32)], m![Rb % 8]>()
                .vector_final()
                .transpose::<m![Inter % (Inter / 32) / 2, Rb % 8], m![Inter % 2 # 8]>()
                .commit_trim::<m![Inter % 2]>()
                .commit();

            drop(x_trf);
            let up_vrf: VrfTensor<f32, Chips, Cl, RedSl<Inter>, m![Rb % 8, Inter % (Inter / 32)]> =
                device
                    .sub
                    .begin(up_dm.view())
                    .fetch::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                    .collect::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                    .to_vrf();
            let act_dm: OutDm<f8e4m3, Inter, Chips> = device
                .main
                .begin(gate_dm.view())
                .fetch::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                .collect::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rb % 8, Inter % (Inter / 32) / 4], m![Inter % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up_vrf)
                .vector_widen_concat::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Inter % 8 # 32]>()
                .commit_trim::<m![Inter % 8]>()
                .commit();

            let act_burst: YBurstDm<f8e4m3, Inter, Chips> = act_dm.to_dm(&mut device.tdma);
            act_burst.view().to_hbm_view(
                &mut device.tdma,
                unsafe { mid.view_mut().reshape::<Chips, m![MaxRows / 128, Rb, Inter]>() }
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Inter]>(
                        blk,
                    ),
            );
            x_cur = x_next;
        }
        drop(wg_dm);
        drop(wu_dm);

        BatchedFp8Linear::<Inter, In, MaxRows, Chips>::new()
            .forward_layer_bf16(device, down_w, layer, mid, live, down_scale, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer<Layers: AxisName>(
        &self,
        device: &mut Device,
        gate_w: &LayeredFp8Weight<Layers, In, Inter, Chips>,
        up_w: &LayeredFp8Weight<Layers, In, Inter, Chips>,
        down_w: &LayeredFp8Weight<Layers, Inter, In, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        gate_scale: f32,
        up_scale: f32,
        down_scale: f32,
        mid: &mut Fp8Rows<MaxRows, Inter, Chips>,
        out: &mut Bf16Rows<MaxRows, In, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE.is_multiple_of(1024));
            assert!(Inter::SIZE >= 1024 && Inter::SIZE.is_multiple_of(1024));
            assert!(MaxRows::SIZE >= Rb::SIZE && MaxRows::SIZE.is_multiple_of(Rb::SIZE));
            assert!((Inter::SIZE / 16) * (In::SIZE / 16) <= 32768);
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let blocks = (n_rows + Rb::SIZE - 1) / Rb::SIZE;
        if blocks == 0 {
            return;
        }

        let load_w = |device: &mut Device,
                      tbl: &LayeredFp8Weight<Layers, In, Inter, Chips>|
         -> WeightDm<In, Inter, Chips> {
            tbl.view()
                .tile::<m![Layers], 1, m![
                    Layers = 1 # Layers,
                    Inter / (Inter / 16),
                    In / (In / 16),
                    Inter % (Inter / 16),
                    In % (In / 16)
                ]>(layer)
                .to_dm(&mut device.tdma)
        };
        let wg_dm = load_w(device, gate_w);
        let wu_dm = load_w(device, up_w);

        let x_blk = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Rb, In]>() };
        let mut x_cur: ActDm<In, Inter, Chips> = DmTensor::new();
        x_blk
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(0)
            .to_dm_view(&mut device.tdma, x_cur.view_mut());

        for blk in 0..blocks {
            let x_trf: ActTrf<In, Inter, Chips> = device
                .sub
                .begin(x_cur.view())
                .fetch::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Rb % 8, Rb % 64 / 8, In % (In / 16) / 32], m![In % 32]>()
                .to_trf();

            let mut x_next: ActDm<In, Inter, Chips> = DmTensor::new();
            if blk + 1 < blocks {
                x_blk
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rb, In]>(
                        blk + 1,
                    )
                    .to_dm_view(&mut device.tdma, x_next.view_mut());
            }

            let gate_dm: SumDm<Inter, Chips> = device
                .main
                .begin(wg_dm.view())
                .fetch::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Inter % (Inter / 16), In % (In / 16) / 64, Rb % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Inter % (Inter / 16), Rb % 64 / 8]>()
                .contract_lane::<m![Inter % (Inter / 16), Rb % 64 / 8], m![Rb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Inter>, m![Inter % (Inter / 32)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Inter % (Inter / 32), Rb % 8 / 4], m![Rb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
                .vector_stash()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_widen_concat::<m![Inter % (Inter / 32)], m![Rb % 8]>()
                .vector_final()
                .transpose::<m![Inter % (Inter / 32) / 2, Rb % 8], m![Inter % 2 # 8]>()
                .commit_trim::<m![Inter % 2]>()
                .commit();

            let up_dm: SumDm<Inter, Chips> = device
                .main
                .begin(wu_dm.view())
                .fetch::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .collect::<m![Inter % (Inter / 16), In % (In / 16) / 32], m![In % 32]>()
                .contract_outer::<
                    m![Inter % (Inter / 16), In % (In / 16) / 64, Rb % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Inter % (Inter / 16), Rb % 64 / 8]>()
                .contract_lane::<m![Inter % (Inter / 16), Rb % 64 / 8], m![Rb % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Inter>, m![Inter % (Inter / 32)]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Inter % (Inter / 32), Rb % 8 / 4], m![Rb % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), up_scale)
                .vector_widen_concat::<m![Inter % (Inter / 32)], m![Rb % 8]>()
                .vector_final()
                .transpose::<m![Inter % (Inter / 32) / 2, Rb % 8], m![Inter % 2 # 8]>()
                .commit_trim::<m![Inter % 2]>()
                .commit();

            drop(x_trf);
            let up_vrf: VrfTensor<f32, Chips, Cl, RedSl<Inter>, m![Rb % 8, Inter % (Inter / 32)]> =
                device
                    .sub
                    .begin(up_dm.view())
                    .fetch::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                    .collect::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                    .to_vrf();
            let act_dm: OutDm<f8e4m3, Inter, Chips> = device
                .main
                .begin(gate_dm.view())
                .fetch::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                .collect::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rb % 8, Inter % (Inter / 32) / 4], m![Inter % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up_vrf)
                .vector_widen_concat::<m![Rb % 8, Inter % (Inter / 32) / 8], m![Inter % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Inter % 8 # 32]>()
                .commit_trim::<m![Inter % 8]>()
                .commit();

            let act_burst: YBurstDm<f8e4m3, Inter, Chips> = act_dm.to_dm(&mut device.tdma);
            act_burst.view().to_hbm_view(
                &mut device.tdma,
                unsafe { mid.view_mut().reshape::<Chips, m![MaxRows / 128, Rb, Inter]>() }
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rb, Inter]>(
                        blk,
                    ),
            );
            x_cur = x_next;
        }
        drop(wg_dm);
        drop(wu_dm);

        BatchedFp8Linear::<Inter, In, MaxRows, Chips>::new()
            .forward_layer_bf16(device, down_w, layer, mid, live, down_scale, out);
    }
}
