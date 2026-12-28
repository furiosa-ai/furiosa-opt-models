//! 4-PE SEANet encoder weights and single-TRF DM-sliding causal convolution + fused ELU kernels.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::codec::encoder::{EncTap1, EncTap2, EncTap3, UNIT};
use super::super::super::codec::floats;
use super::*;
use crate::load::{Checkpoint, Context, LoadError};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

#[derive(DeviceSend)]
pub struct StagePe4<
    C: AxisName,
    H: AxisName,
    DownIn: AxisName,
    DownOut: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    DownPart: AxisName,
    DownBlk: AxisName,
> {
    pub unit: PackedConvPe4<C, H, EncTap3, UnitPart, UnitBlk>,
    pub expand: PackedConvPe4<H, C, EncTap1, ExpPart, ExpBlk>,
    pub down: PackedConvPe4<DownIn, DownOut, EncTap2, DownPart, DownBlk>,
}

#[derive(DeviceSend)]
pub struct SeanetWeightsPe4 {
    pub first: PackedConvPe4<Raw16, Wide1, EncTap2, Part16, Blk128>,
    pub stage1: StagePe4<C64, C32, D256, C128, Part64, Blk32, Part32, Blk64, Part128, Blk128>,
    pub stage2: StagePe4<C128, C64, D640, C256, Part128, Blk64, Part64, Blk128, Part80, Blk128>,
    pub stage3: StagePe4<C256, C128, D1536, C512, Part64, Blk128, Part128, Blk128, Part96, Blk128>,
    pub stage4:
        StagePe4<C512, C256, D4096, C1024, Part64, Blk128, Part128, Blk128, Part128, Blk128>,
    pub last: PackedConvPe4<C1024, Hidden, EncTap3, Part64, Blk128>,
}

/// 4-PE launch wrapper for a single-TRF DM-sliding causal convolution `(&body, &halo) -> [R, Out]`.
#[derive(DeviceSend)]
pub struct SlidingConvPe4<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
> {
    pub conv: &'a PackedConvPe4<In, Out, Tap, Part, Blk>,
    pub tile: PhantomData<Tile>,
}

impl<
    X,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
> !Op<X>
    for SlidingConvPe4<'_, In, Out, Tap, Part, Blk, Tile, TAPS, H, RW, PRE_ELU, POST_ELU, HAS_BIAS>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    >
    for SlidingConvPe4<'_, In, Out, Tap, Part, Blk, Tile, TAPS, H, RW, PRE_ELU, POST_ELU, HAS_BIAS>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        run_sliding_conv_pe4::<
            R,
            In,
            Out,
            Tap,
            Part,
            Blk,
            Tile,
            TAPS,
            H,
            RW,
            PRE_ELU,
            POST_ELU,
            HAS_BIAS,
        >(device, self.conv, body.view(), halo.view())
    }
}

/// Fused SEANet residual unit (`pre-ELU -> unit(Tap=3) -> post-ELU -> expand(+res) -> post-ELU`)
/// in ONE 4-PE launch.
#[derive(DeviceSend)]
pub struct StageUnitExpandPe4<
    'a,
    C: AxisName,
    HCh: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    UnitTile: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    ExpTile: AxisName,
    const RW_U: usize,
> {
    pub unit: &'a PackedConvPe4<C, HCh, EncTap3, UnitPart, UnitBlk>,
    pub expand: &'a PackedConvPe4<HCh, C, EncTap1, ExpPart, ExpBlk>,
    pub tiles: PhantomData<(UnitTile, ExpTile)>,
}

impl<
    X,
    C: AxisName,
    HCh: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    UnitTile: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    ExpTile: AxisName,
    const RW_U: usize,
> !Op<X>
    for StageUnitExpandPe4<'_, C, HCh, UnitPart, UnitBlk, UnitTile, ExpPart, ExpBlk, ExpTile, RW_U>
{
}

impl<
    'x,
    R: AxisName,
    C: AxisName,
    HCh: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    UnitTile: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    ExpTile: AxisName,
    const RW_U: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, C]>,
            &'x HbmTensor<bf16, Chip, m![R, C]>,
        ),
        E,
        &mut (),
    >
    for StageUnitExpandPe4<'_, C, HCh, UnitPart, UnitBlk, UnitTile, ExpPart, ExpBlk, ExpTile, RW_U>
{
    type Output = HbmTensor<bf16, Chip, m![R, C]>;
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, C]>,
            &'x HbmTensor<bf16, Chip, m![R, C]>,
        ),
    ) -> Self::Output {
        let hidden = run_sliding_conv_pe4::<
            R,
            C,
            HCh,
            EncTap3,
            UnitPart,
            UnitBlk,
            UnitTile,
            3,
            2,
            RW_U,
            true,
            true,
            true,
        >(device, self.unit, body.view(), halo.view());
        run_expand_elu_pe4::<R, HCh, C, ExpPart, ExpBlk, ExpTile>(
            device,
            self.expand,
            &hidden,
            body,
        )
    }
}

// ============================================================================
// Optimized 256-Slice Chunk64 MimiTransformerPe4 (8 Layers, 1 Launch)
// ============================================================================

pub(super) fn read_stage<
    C: AxisName,
    H: AxisName,
    DownIn: AxisName,
    DownOut: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    DownPart: AxisName,
    DownBlk: AxisName,
>(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    stride: usize,
    (unit_idx, down_idx): (usize, usize),
) -> Result<
    StagePe4<C, H, DownIn, DownOut, UnitPart, UnitBlk, ExpPart, ExpBlk, DownPart, DownBlk>,
    LoadError,
> {
    let (c, h, d_out, k_down) = (C::SIZE, H::SIZE, DownOut::SIZE, 2 * stride);
    let path = format!("encoder.layers.{unit_idx}.block");
    let w = floats(cx, from, &format!("{path}.1.conv.weight"), &[h, c, UNIT])?;
    let b = floats(cx, from, &format!("{path}.1.conv.bias"), &[h])?;
    let unit = PackedConvPe4::pack(cx, |o, t, i| w[(o * c + i) * UNIT + t], |o| b[o])?;

    let w = floats(cx, from, &format!("{path}.3.conv.weight"), &[c, h, 1])?;
    let b = floats(cx, from, &format!("{path}.3.conv.bias"), &[c])?;
    let expand = PackedConvPe4::pack(cx, |o, _, i| w[o * h + i], |o| b[o])?;

    let w = floats(
        cx,
        from,
        &format!("encoder.layers.{down_idx}.conv.weight"),
        &[d_out, c, k_down],
    )?;
    let b = floats(
        cx,
        from,
        &format!("encoder.layers.{down_idx}.conv.bias"),
        &[d_out],
    )?;
    let down = PackedConvPe4::pack(
        cx,
        |o, t, i| w[(o * c + i % c) * k_down + t * stride + i / c],
        |o| b[o],
    )?;
    Ok(StagePe4 { unit, expand, down })
}

fn copy_or_elu_into_ext<
    In: AxisName,
    Part: AxisName,
    Sl: M,
    const H: usize,
    const RW: usize,
    const N: usize,
    const APPLY_ELU: bool,
>(
    device: &mut Device,
    src: &Dm<bf16, Sl, m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> }]>,
    dst: &mut Dm<bf16, Sl, m![{ Ext<H, RW> }, { PPartIn<In, Part> }]>,
    offset: usize,
) {
    let dst_tile = dst.view_mut().tile::<
        Ext<H, RW>,
        N,
        m![{ Ext<H, RW> } = { N } #{!} ({ Ext<H, RW> }), { PPartIn<In, Part> }],
    >(offset);
    if const { APPLY_ELU } {
        use BitReq::{Ignore, One};
        let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        device
            .main
            .begin(src.view())
            .fetch::<m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False]))
            .vector_narrow_split::<m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8, In % 8 / 4], m![In % 4]>()
            .vector_fp_unary((neg, FpUnaryOp::Exp))
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1.0f32))
            .vector_widen_concat::<m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8], m![In % 8]>()
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(dst_tile);
    } else {
        device
            .main
            .begin(src.view())
            .fetch::<m![{ Ext<H, RW> } = { N }, { PSubK<In, Part> }], PFlitIn<In>>()
            .collect::<m![{ Ext<H, RW> } = { N }, { PSubK<In, Part> }], PFlitIn<In>>()
            .commit_trim::<PFlitIn<In>>()
            .commit_view(dst_tile);
    }
}

fn elu_f32_to_bf16<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName, Tile: AxisName>(
    device: &mut Device,
    src: &Dm<
        f32,
        PReduced<In, Out, Part, Blk, Tile>,
        m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
    >,
) -> Dm<
    bf16,
    PReduced<In, Out, Part, Blk, Tile>,
    m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
> {
    use BitReq::{Ignore, One};
    let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    device
        .main
        .begin(src.view())
        .fetch::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
        .collect::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_narrow_split::<
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, Out % 8 / 4],
            m![Out % 4],
        >()
        .vector_fp_unary((neg, FpUnaryOp::Exp))
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1.0f32))
        .vector_widen_concat::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
        .vector_final()
        .cast::<bf16, m![Out % 8 # 16]>()
        .commit_trim::<m![Out % 8]>()
        .commit()
}

pub(super) fn run_sliding_conv_pe4<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
>(
    device: &mut Device,
    conv: &PackedConvPe4<In, Out, Tap, Part, Blk>,
    body: HbmV<'_, bf16, m![R, In]>,
    halo: HbmV<'_, bf16, m![R, In]>,
) -> Hbm<bf16, m![R, Out]> {
    const {
        assert!(Tap::SIZE == TAPS && H + 1 == TAPS);
        assert!(RW == MimiRg::<In, Out, Part, Blk, Tile>::SIZE && RW.is_multiple_of(H) && H < RW);
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
    };

    let bias = load_bias_vrf::<In, Out, Part, Blk, Tile>(device, &conv.bias);
    let w_dm: Dm<
        bf16,
        PSlices<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }, Tap, { PPartIn<In, Part> }],
    > = conv.weight.to_dm(&mut device.tdma);
    let reg: Trf<
        bf16,
        PSlices<In, Out, Part, Blk, Tile>,
        m![Out % 8],
        m![{ PLanes<Out, Blk> }, Tap, { PSubK<In, Part> }, { PFlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { PLanes<Out, Blk> }, Tap, { PSubK<In, Part> }], PFlitIn<In>>()
        .collect::<m![Out % 8, { PLanes<Out, Blk> }, Tap, { PSubK<In, Part> }], PFlitPad<In>>()
        .to_trf();
    drop(w_dm);

    let body_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile> }, Tile, In]> = unsafe { body.reshape() };
    let halo_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile> }, Tile, In]> = unsafe { halo.reshape() };
    let mut output: Hbm<bf16, m![{ TileCnt<R, Tile> }, Tile, Out]> = HbmTensor::new();

    for at in 0..TilesPe4::<R, Tile>::SIZE {
        let h_dm: Dm<
            bf16, PSlices<In, Out, Part, Blk, Tile>,
            m![Tile % ({ PRows<In, Out, Part, Blk, Tile> }) = { H }, { PPartIn<In, Part> }],
        > = tile_cnt!(halo_view, at, R, Tile, In)
            .tile::<PRow<In, Out, Part, Blk, Tile>, H, m![
                { TileCnt<R, Tile> } = 1 # ({ TileCnt<R, Tile> }),
                Tile / ({ PRows<In, Out, Part, Blk, Tile> }),
                Tile % ({ PRows<In, Out, Part, Blk, Tile> }) = { H } # ({ PRows<In, Out, Part, Blk, Tile> }),
                In
            ]>(0)
            .to_dm(&mut device.tdma);
        let h_ext: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ Ext<H, RW> } = { H }, { PPartIn<In, Part> }],
        > = unsafe { h_dm.reshape() };
        let body_dm: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = tile_cnt!(body_view, at, R, Tile, In).to_dm(&mut device.tdma);
        let b_ext: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ Ext<H, RW> } = { RW }, { PPartIn<In, Part> }],
        > = unsafe { body_dm.reshape() };

        let mut act_dm: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ Ext<H, RW> }, { PPartIn<In, Part> }],
        > = DmTensor::new();
        copy_or_elu_into_ext::<In, Part, PSlices<In, Out, Part, Blk, Tile>, H, RW, H, PRE_ELU>(
            device,
            &h_ext,
            &mut act_dm,
            0,
        );
        drop(h_ext);
        copy_or_elu_into_ext::<In, Part, PSlices<In, Out, Part, Blk, Tile>, H, RW, RW, PRE_ELU>(
            device,
            &b_ext,
            &mut act_dm,
            H,
        );
        drop(b_ext);

        let mut col_ext: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![Tap, { Ext<H, RW> } = { RW }, { PPartIn<In, Part> }],
        > = DmTensor::new();
        #[unroll]
        for t in 0..TAPS {
            device
                .main
                .begin(act_dm.view().tile::<Ext<H, RW>, RW, m![{ Ext<H, RW> } = { RW } # ({ Ext<H, RW> }), { PPartIn<In, Part> }]>(t))
                .fetch::<m![{ Ext<H, RW> } = { RW }, { PSubK<In, Part> }], PFlitIn<In>>()
                .collect::<m![{ Ext<H, RW> } = { RW }, { PSubK<In, Part> }], PFlitIn<In>>()
                .commit_trim::<PFlitIn<In>>()
                .commit_view(col_ext.view_mut().tile::<m![Tap], 1, m![Tap = 1 #{!} Tap, { Ext<H, RW> } = { RW }, { PPartIn<In, Part> }]>(t));
        }
        drop(act_dm);

        let col: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![Tap, { PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = unsafe { col_ext.reshape() };
        let base_ve = device
            .main
            .begin(col.view())
            .fetch::<PTimeTap<In, Out, Tap, Part, Blk, Tile>, PFlitIn<In>>()
            .collect::<PTimeTap<In, Out, Tap, Part, Blk, Tile>, PFlitPad<In>>()
            .contract_outer::<PTimeTap<In, Out, Tap, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
            .contract_lane::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<PReduced<In, Out, Part, Blk, Tile>, m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);

        let result: Dm<
            bf16,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = if const { POST_ELU } {
            let biased: Dm<
                f32,
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
            > = if const { HAS_BIAS } {
                base_ve
                    .vector_clip(ClipBinaryOpF32::Add, &bias)
                    .vector_final()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            } else {
                base_ve.vector_final().commit_trim::<m![Out % 8]>().commit()
            };
            drop(col);
            elu_f32_to_bf16::<In, Out, Part, Blk, Tile>(device, &biased)
        } else {
            let out = if const { HAS_BIAS } {
                base_ve
                    .vector_clip(ClipBinaryOpF32::Add, &bias)
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            } else {
                base_ve
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            };
            drop(col);
            out
        };

        result.view().to_hbm_view(
            &mut device.tdma,
            tile_cnt!(mut output.view_mut(), at, R, Tile, Out),
        );
    }
    unsafe { output.reshape() }
}

fn run_expand_elu_pe4<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
>(
    device: &mut Device,
    conv: &PackedConvPe4<In, Out, EncTap1, Part, Blk>,
    input: &Hbm<bf16, m![R, In]>,
    residual: &Hbm<bf16, m![R, Out]>,
) -> Hbm<bf16, m![R, Out]> {
    const {
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        assert!(MimiRg::<In, Out, Part, Blk, Tile>::SIZE * Blk::SIZE + Blk::SIZE <= 2048);
    };

    let bias = load_bias_vrf::<In, Out, Part, Blk, Tile>(device, &conv.bias);
    let w_dm: Dm<bf16, PSlices<In, Out, Part, Blk, Tile>, m![{ PWithin<Out, Blk> }, { PPartIn<In, Part> }]> = conv
        .weight
        .view()
        .tile::<m![EncTap1], 1, m![{ PBlocks<Out, Blk> }, { PChunks<In, Part> }, { PWithin<Out, Blk> }, EncTap1 = 1 # 1, { PPartIn<In, Part> }]>(0)
        .to_dm(&mut device.tdma);
    let reg = load_dense_trf::<In, Out, Part, Blk, Tile>(device, w_dm);

    let in_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile> }, Tile, In]> =
        unsafe { input.view().reshape() };
    let res_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile> }, Tile, Out]> =
        unsafe { residual.view().reshape() };
    let mut output: Hbm<bf16, m![{ TileCnt<R, Tile> }, Tile, Out]> = HbmTensor::new();

    for at in 0..TilesPe4::<R, Tile>::SIZE {
        let col_dm: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = tile_cnt!(in_view, at, R, Tile, In).to_dm(&mut device.tdma);
        let res_dm: Dm<
            bf16,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = tile_cnt!(res_view, at, R, Tile, Out).to_dm(&mut device.tdma);
        let res_vrf: Vrf<
            f32,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = device
            .sub
            .begin(res_dm.view())
            .fetch::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
            .to_vrf();
        drop(res_dm);

        let sum_f32: Dm<f32, PReduced<In, Out, Part, Blk, Tile>, m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }]> = device
            .main
            .begin(col_dm.view())
            .fetch::<PTime1<In, Out, Part, Blk, Tile>, PFlitIn<In>>()
            .collect::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>>()
            .contract_outer::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
            .contract_lane::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<PReduced<In, Out, Part, Blk, Tile>, m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, Out % 8 / 4], m![Out % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &bias)
            .vector_widen_concat::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col_dm);
        drop(res_vrf);

        let result = elu_f32_to_bf16::<In, Out, Part, Blk, Tile>(device, &sum_f32);
        drop(sum_f32);
        result.view().to_hbm_view(
            &mut device.tdma,
            tile_cnt!(mut output.view_mut(), at, R, Tile, Out),
        );
    }
    unsafe { output.reshape() }
}
