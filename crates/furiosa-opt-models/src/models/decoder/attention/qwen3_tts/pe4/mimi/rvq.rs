//! 4-PE Mimi downsample and 16-codebook in-device FP32-residual RVQ kernels.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::codec::encoder::{
    Code, EncTap2, Entries, GROUPS, Hidden, HiddenOut, Stored,
};
use super::seanet::run_sliding_conv_pe4;
use super::transformer::run_dense_pe4;
use super::*;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

#[derive(DeviceSend)]
pub struct DownsampleWeightsPe4 {
    pub conv: PackedConvPe4<FramePair, HiddenOut, EncTap2, Part64, Blk128>,
    pub halo_128: HbmTensor<i32, Chip, m![{ Symbol<axis::Rows<128>> }]>,
    pub halo_192: HbmTensor<i32, Chip, m![{ Symbol<axis::Rows<192>> }]>,
    pub halo_256: HbmTensor<i32, Chip, m![{ Symbol<axis::Rows<256>> }]>,
}

#[derive(DeviceSend)]
pub struct RvqWeightsPe4 {
    pub sem_proj: PackedDensePe4<HiddenOut, Code, Part32, Blk32>,
    pub ac_proj: PackedDensePe4<HiddenOut, Code, Part32, Blk32>,
    pub codebook_weights:
        HbmTensor<bf16, Chip, m![Groups16, Entries / 64, Code / 32, Entries % 64, Code % 32]>,
    pub codebook_biases: HbmTensor<f32, Chip, m![Groups16, Entries / 64, Entries % 64, 1 # 8]>,
    pub entries: HbmTensor<bf16, Chip, m![Stored, Code]>,
    pub ranks: HbmTensor<i32, Chip, m![Entries / 64, Entries % 64, 1 # 8]>,
    pub group_bases: HbmTensor<i32, Chip, m![Groups16, 1 # 8]>,
}

type RvqSlices = m![Entries / 64, Code / 32];
type RvqScoreSlices = m![Entries / 64, 1 # 8];
type RvqOutSlices<C> = m![C / 8 # 256];

/// Downsample `[F, Hidden] -> [C, 512]` with in-device replicate pad in ONE 4-PE launch.
#[derive(DeviceSend)]
pub struct DownsamplePe4<'a, S: MimiPe4Span> {
    pub downsample: &'a DownsampleWeightsPe4,
    pub span: PhantomData<S>,
}

impl<S: MimiPe4Span, X> !Op<X> for DownsamplePe4<'_, S> {}

impl<'x, S: MimiPe4Span, E>
    Module<&'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>, E, &mut ()>
    for DownsamplePe4<'_, S>
{
    type Output = HbmTensor<bf16, Chip, m![{ Symbol<S::Coded> }, HiddenOut]>;
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>,
    ) -> Self::Output {
        run_downsample_pe4::<S>(device, self.downsample, x)
    }
}

/// Downsample + 16-codebook RVQ `[F, Hidden] -> [Groups16, C]` i32 in ONE 4-PE launch.
#[derive(DeviceSend)]
pub struct DownsampleRvqPe4<'a, S: MimiPe4Span> {
    pub downsample: &'a DownsampleWeightsPe4,
    pub rvq: &'a RvqWeightsPe4,
    pub span: PhantomData<S>,
}

impl<S: MimiPe4Span, X> !Op<X> for DownsampleRvqPe4<'_, S> {}

impl<'x, S: MimiPe4Span, E>
    Module<&'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>, E, &mut ()>
    for DownsampleRvqPe4<'_, S>
{
    type Output = HbmTensor<i32, Chip, m![Groups16, { Symbol<S::Coded> }]>;
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>,
    ) -> Self::Output {
        let latents = run_downsample_pe4::<S>(device, self.downsample, x);
        run_rvq_pe4::<S::Coded>(device, self.rvq, &latents)
    }
}

/// Projects `[C, HiddenOut(512)] -> ([C, Code(256)] f32, [C, Code(256)] bf16)` in 1 pass per tile.
fn run_ac_proj_pe4<C: AxisName>(
    device: &mut Device,
    proj: &PackedDensePe4<HiddenOut, Code, Part32, Blk32>,
    latents: &Hbm<bf16, m![C, HiddenOut]>,
) -> (Hbm<f32, m![C, Code]>, Hbm<bf16, m![C, Code]>) {
    type TileCnt<C> = Symbol<TilesPe4<C, Tile32>>;
    type Sl = PSlices<HiddenOut, Code, Part32, Blk32, Tile32>;
    type Red = PReduced<HiddenOut, Code, Part32, Blk32, Tile32>;
    type Row = PRow<HiddenOut, Code, Part32, Blk32, Tile32>;

    let w_dm: Dm<bf16, Sl, m![{ PWithin<Code, Blk32> }, { PPartIn<HiddenOut, Part32> }]> =
        proj.weight.to_dm(&mut device.tdma);
    let reg = load_dense_trf::<HiddenOut, Code, Part32, Blk32, Tile32>(device, w_dm);

    let in_view: HbmV<'_, bf16, m![{ TileCnt<C> }, Tile32, HiddenOut]> =
        unsafe { latents.view().reshape() };
    let mut out_f32: Hbm<f32, m![{ TileCnt<C> }, Tile32, Code]> = HbmTensor::new();
    let mut out_bf16: Hbm<bf16, m![{ TileCnt<C> }, Tile32, Code]> = HbmTensor::new();

    for at in 0..TilesPe4::<C, Tile32>::SIZE {
        let col_dm: Dm<bf16, Sl, m![{ Row }, { PPartIn<HiddenOut, Part32> }]> = in_view
            .tile::<TileCnt<C>, 1, m![{ TileCnt<C> } = 1 # ({ TileCnt<C> }), Tile32, HiddenOut]>(at)
            .to_dm(&mut device.tdma);
        let f32_dm: Dm<f32, Red, m![{ Row }, { PWithin<Code, Blk32> }]> =
            dense_contract_ve!(device, col_dm, reg, HiddenOut, Code, Part32, Blk32, Tile32)
                .vector_final()
                .commit_trim::<m![Code % 8]>()
                .commit();
        drop(col_dm);
        f32_dm.view().to_hbm_view(
            &mut device.tdma,
            out_f32
                .view_mut()
                .tile::<TileCnt<C>, 1, m![{ TileCnt<C> } = 1 #{!} ({ TileCnt<C> }), Tile32, Code]>(
                    at,
                ),
        );
        let bf16_dm: Dm<bf16, Red, m![{ Row }, { PWithin<Code, Blk32> }]> = device
            .main
            .begin(f32_dm.view())
            .fetch::<m![{ Row }, { PLanes<Code, Blk32> }], m![Code % 8]>()
            .collect::<m![{ Row }, { PLanes<Code, Blk32> }], m![Code % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Code % 8 # 16]>()
            .commit_trim::<m![Code % 8]>()
            .commit();
        drop(f32_dm);
        bf16_dm.view().to_hbm_view(
            &mut device.tdma,
            out_bf16
                .view_mut()
                .tile::<TileCnt<C>, 1, m![{ TileCnt<C> } = 1 #{!} ({ TileCnt<C> }), Tile32, Code]>(
                    at,
                ),
        );
    }
    unsafe { (out_f32.reshape(), out_bf16.reshape()) }
}

fn score_and_argmax_all<C: AxisName>(
    device: &mut Device,
    rvq: &RvqWeightsPe4,
    group: usize,
    x_hbm: &Hbm<bf16, m![C, Code]>,
    ranks_vrf: &Vrf<i32, RvqScoreSlices, m![Entries % 64, 1 # 8]>,
) -> Dm<i32, RvqOutSlices<C>, m![C % 8]> {
    use BitReq::{Ignore, One, Zero};
    let (neg, zero, not_zero) = (
        TagGuard::matches([One, Ignore, Ignore, Ignore]),
        TagGuard::matches([Ignore, One, Ignore, Ignore]),
        TagGuard::matches([Ignore, Zero, Ignore, Ignore]),
    );

    let x_dm: Dm<bf16, RvqSlices, m![C, Code % 32]> = x_hbm.to_dm(&mut device.tdma);
    let x_trf: Trf<bf16, RvqSlices, m![C % 8], m![C / 8, Code % 32 / 16, Code % 16 # 16]> = device
        .sub
        .begin(x_dm.view())
        .fetch::<m![C % 8, C / 8, Code % 32 / 16], m![Code % 16]>()
        .collect::<m![C % 8, C / 8, Code % 32 / 16], m![Code % 16 # 16]>()
        .to_trf();
    drop(x_dm);

    let w_dm: Dm<bf16, RvqSlices, m![Entries % 64, Code % 32]> = rvq
        .codebook_weights
        .view()
        .tile::<m![Groups16], 1, m![Groups16 = 1 # 16, Entries / 64, Code / 32, Entries % 64, Code % 32]>(group)
        .to_dm(&mut device.tdma);
    let b_dm: Dm<f32, RvqScoreSlices, m![Entries % 64, 1 # 8]> = rvq
        .codebook_biases
        .view()
        .tile::<m![Groups16], 1, m![Groups16 = 1 # 16, Entries / 64, Entries % 64, 1 # 8]>(group)
        .to_dm(&mut device.tdma);
    let bias_vrf: Vrf<f32, RvqScoreSlices, m![Entries % 64, 1 # 8]> = device
        .sub
        .begin(b_dm.view())
        .fetch::<m![Entries % 64], m![1 # 8]>()
        .collect::<m![Entries % 64], m![1 # 8]>()
        .to_vrf();
    drop(b_dm);

    let scores: Dm<f32, RvqScoreSlices, m![Entries % 64, C]> = device
        .main
        .begin(w_dm.view())
        .fetch::<m![Entries % 64, C / 8, Code % 32 / 16], m![Code % 16]>()
        .collect::<m![Entries % 64, C / 8, Code % 32 / 16], m![Code % 16 # 16]>()
        .contract_outer::<m![Entries % 64, C / 8, Code % 32 / 16], m![Code % 16 # 16], _, _, _>(
            &x_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Entries % 64, C / 8]>()
        .contract_lane::<m![Entries % 64, C / 8], m![C % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<RvqScoreSlices, m![Entries % 64, C / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Entries % 64, C / 8, C % 8 / 4], m![C % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
        .vector_widen_concat::<m![Entries % 64, C / 8], m![C % 8]>()
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit();
    drop(w_dm);
    drop(x_trf);
    drop(bias_vrf);

    let local_max: Dm<i32, RvqScoreSlices, m![C]> = device
        .main
        .begin(scores.view())
        .fetch::<m![C / 8, Entries % 64], m![C % 8]>()
        .collect::<m![C / 8, Entries % 64], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_ffff))
        .vector_logic(
            LogicBinaryOpI32::BitAnd,
            Branched::imm(zero, 0i32).imm(not_zero, -2048i32),
        )
        .vector_fxp(FxpBinaryOp::AddFxp, ranks_vrf)
        .vector_narrow_split::<m![C / 8, Entries % 64, C % 8 / 4], m![C % 4]>()
        .vector_intra_slice_reduce::<Entries, m![C / 4], m![C % 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_concat::<m![C / 8], m![C % 8]>()
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit();
    drop(scores);

    let local_hbm: Hbm<i32, m![Entries / 64, C]> = local_max.to_hbm(&mut device.tdma);
    let local_dm: Dm<i32, RvqOutSlices<C>, m![Entries / 64, C % 8]> =
        local_hbm.to_dm(&mut device.tdma);
    drop(local_hbm);

    let picked_key: Dm<i32, RvqOutSlices<C>, m![C % 8]> = device
        .main
        .begin(local_dm.view())
        .fetch::<m![Entries / 64], m![C % 8]>()
        .collect::<m![Entries / 64], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Entries / 64, C % 8 / 4], m![C % 4]>()
        .vector_intra_slice_reduce::<Entries, m![C % 8 / 4], m![C % 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_concat::<m![1], m![C % 8]>()
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit();
    drop(local_dm);

    device
        .main
        .begin(picked_key.view())
        .fetch::<m![1], m![C % 8]>()
        .collect::<m![1], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 2047i32)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { Entries::SIZE as i32 - 1 },
        )
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit()
}

fn run_rvq_pe4<C: AxisName>(
    device: &mut Device,
    rvq: &RvqWeightsPe4,
    latents: &Hbm<bf16, m![C, HiddenOut]>,
) -> Hbm<i32, m![Groups16, C]> {
    type FrameSlices<C> = m![C # 256];
    let mut out_codes: Hbm<i32, m![Groups16, C]> = HbmTensor::new();

    let ranks_dm: Dm<i32, RvqScoreSlices, m![Entries % 64, 1 # 8]> =
        rvq.ranks.to_dm(&mut device.tdma);
    let ranks_vrf: Vrf<i32, RvqScoreSlices, m![Entries % 64, 1 # 8]> = device
        .sub
        .begin(ranks_dm.view())
        .fetch::<m![Entries % 64], m![1 # 8]>()
        .collect::<m![Entries % 64], m![1 # 8]>()
        .to_vrf();
    drop(ranks_dm);

    let store_code = |dev: &mut Device,
                      out: &mut Hbm<i32, m![Groups16, C]>,
                      g: usize,
                      x: &Hbm<bf16, m![C, Code]>| {
        let code_dm = score_and_argmax_all::<C>(dev, rvq, g, x, &ranks_vrf);
        code_dm.view().to_hbm_view(
            &mut dev.tdma,
            out.view_mut()
                .tile::<m![Groups16], 1, m![Groups16 = 1 #{!} 16, C]>(g),
        );
        code_dm
    };

    let sem_x = run_dense_pe4::<C, HiddenOut, Code, Part32, Blk32, Tile32, false>(
        device,
        &rvq.sem_proj,
        latents,
        None,
    );
    drop(store_code(device, &mut out_codes, 0, &sem_x));
    drop(sem_x);

    let (res_f32_hbm, mut res_bf16_hbm) = run_ac_proj_pe4::<C>(device, &rvq.ac_proj, latents);
    let mut res_f32_dm: Dm<f32, FrameSlices<C>, m![Code]> = res_f32_hbm.to_dm(&mut device.tdma);
    drop(res_f32_hbm);

    for g in 1..GROUPS - 1 {
        let code_dm = store_code(device, &mut out_codes, g, &res_bf16_hbm);
        let base_dm: Dm<i32, RvqOutSlices<C>, m![1 # 8]> = rvq
            .group_bases
            .view()
            .tile::<m![Groups16], 1, m![Groups16 = 1 # 16, 1 # 8]>(g)
            .to_dm(&mut device.tdma);
        let base_vrf: Vrf<i32, RvqOutSlices<C>, m![1 # 8]> = device
            .sub
            .begin(base_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(base_dm);

        let off_dm: Dm<i32, RvqOutSlices<C>, m![C % 8]> = device
            .main
            .begin(code_dm.view())
            .fetch::<m![1], m![C % 8]>()
            .collect::<m![1], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf)
            .vector_fxp(FxpBinaryOp::LeftShift, 9)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        drop(base_vrf);
        drop(code_dm);

        let offsets_flat: Hbm<i32, m![C]> = off_dm.to_hbm(&mut device.tdma);
        let gathered_dm: Dm<bf16, FrameSlices<C>, m![Code]> = rvq
            .entries
            .gather::<m![Stored], m![Code]>()
            .by_byte_offsets(&offsets_flat)
            .to_dm(&mut device.tdma);
        drop(offsets_flat);
        let ent_vrf: Vrf<f32, FrameSlices<C>, m![Code]> = device
            .sub
            .begin(gathered_dm.view())
            .fetch::<m![Code / 8], m![Code % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Code / 8], m![Code % 8]>()
            .to_vrf();
        drop(gathered_dm);

        res_f32_dm = device
            .main
            .begin(res_f32_dm.view())
            .fetch::<m![Code / 8], m![Code % 8]>()
            .collect::<m![Code / 8], m![Code % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Code / 4], m![Code % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &ent_vrf)
            .vector_widen_concat::<m![Code / 8], m![Code % 8]>()
            .vector_final()
            .commit_trim::<m![Code % 8]>()
            .commit();
        drop(ent_vrf);

        let next_bf16_dm: Dm<bf16, FrameSlices<C>, m![Code]> = device
            .main
            .begin(res_f32_dm.view())
            .fetch::<m![Code / 8], m![Code % 8]>()
            .collect::<m![Code / 8], m![Code % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Code % 8 # 16]>()
            .commit_trim::<m![Code % 8]>()
            .commit();
        res_bf16_hbm = next_bf16_dm.to_hbm(&mut device.tdma);
    }
    drop(res_f32_dm);
    drop(store_code(
        device,
        &mut out_codes,
        GROUPS - 1,
        &res_bf16_hbm,
    ));
    out_codes
}

fn run_downsample_pe4<S: MimiPe4Span>(
    device: &mut Device,
    down: &DownsampleWeightsPe4,
    x: &Hbm<bf16, m![{ Symbol<S::Frames> }, Hidden]>,
) -> Hbm<bf16, m![{ Symbol<S::Coded> }, HiddenOut]> {
    let halo_dm: Dm<bf16, m![{ Symbol<S::Frames> } # 256], m![Hidden]> = x
        .gather::<m![{ Symbol<S::Frames> }], m![Hidden]>()
        .by_byte_offsets(S::halo_offsets(down))
        .to_dm(&mut device.tdma);
    let halo_frames: Hbm<bf16, m![{ Symbol<S::Frames> }, Hidden]> =
        halo_dm.to_hbm(&mut device.tdma);
    let body_view: HbmV<'_, bf16, m![{ Symbol<S::Coded> }, FramePair]> =
        unsafe { x.view().reshape() };
    let halo: Hbm<bf16, m![{ Symbol<S::Coded> }, FramePair]> = unsafe { halo_frames.reshape() };
    run_sliding_conv_pe4::<
        S::Coded,
        FramePair,
        HiddenOut,
        EncTap2,
        Part64,
        Blk128,
        Tile32,
        2,
        1,
        8,
        false,
        false,
        false,
    >(device, &down.conv, body_view, halo.view())
}
