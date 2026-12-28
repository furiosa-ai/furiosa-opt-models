//! Generic 1-tap dense projections (`CausalDense1*`) and multi-tap HBM-windowed `CausalLaunch`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::pointwise::add::Add;
use crate::ops::vector::Silu;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::{
    Blocks, CausalConv, Chunks, Cl, Dm, FlitIn, FlitPad, FramedSlice, GateUpSplit, HalfOutBlock,
    HbmV, Lanes, OutBlock, PackedWeight, PartIn, Reduced, Row, RowGroup, Rows, Slices, SubK,
    SwiGluSplits, TileCnt, Tiles, Time, Trf, Vrf, VrfChunk, VrfGroups, Within,
};

macro_rules! dense1_tiles {
    (
        $device:expr, $weight:expr, $bias_hbm:expr, $input:expr,
        $r:ident, $in:ident, $out:ident, $tap:ident, $tile:ident, $cl:expr,
        |$at:ident, $col_dm:ident, $register:ident, $bias:ident| $body:block
    ) => {{
        let $bias = load_bias_vrf!(@base $device, $bias_hbm, $cl, $in, $out, $tile);
        let $register = load_trf_1tap_hbm!($device, $weight, $cl, $in, $out, $tap, $tile);
        let in_view: HbmV<'_, bf16, m![{ TileCnt<$r, $tile, $cl> }, { Cl<$cl> }, $tile, $in]> =
            unsafe { $input.view().reshape() };
        for $at in 0..Tiles::<$r, $tile, $cl>::SIZE {
            let $col_dm: Dm<bf16, $cl, Slices<$in, $out, $tile>, m![{ Row<$in, $out, $tile> }, { PartIn<$in> }]> =
                tile_cl!(in_view, $at, $r, $tile, $cl, $in).to_dm(&mut $device.tdma);
            $body
        }
    }};
}

macro_rules! define_dense1_wrapper {
    ($(#[$meta:meta])* $name:ident, unary, $gelu:literal) => {
        $(#[$meta])*
        #[derive(DeviceSend)]
        pub struct $name<'a, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize = 2> {
            pub conv: &'a CausalConv<In, Out, Tap>,
            pub tile: PhantomData<Tile>,
        }
        impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize>
            Op<&'x HbmTensor<bf16, Chip, m![R, In]>> for $name<'_, In, Out, Tap, Tile, CL>
        {
            type Output = HbmTensor<bf16, Chip, m![R, Out]>;
            fn forward(&self, device: &mut Device, input: &'x HbmTensor<bf16, Chip, m![R, In]>) -> Self::Output {
                run_dense1::<R, In, Out, Tap, Tile, CL, $gelu>(device, &self.conv.weight, &self.conv.bias, input, None)
            }
        }
    };
}

define_dense1_wrapper!(
    /// 1-tap dense linear/pointwise op (`[R, In] -> [R, Out]`) keeping weights resident in TRF.
    CausalDense1, unary, false
);
define_dense1_wrapper!(
    /// 1-tap dense projection with fused `2 * gelu(y) = y * (1 + erf(y / sqrt(2)))` in DM.
    CausalDense1Gelu2x, unary, true
);

/// 1-tap dense linear/pointwise op with fused FP32 residual addition (`conv(x) + residual`).
#[derive(DeviceSend)]
pub struct CausalDense1Residual<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize>
    Op<(
        &'x HbmTensor<bf16, Chip, m![R, In]>,
        &'x HbmTensor<bf16, Chip, m![R, Out]>,
    )> for CausalDense1Residual<'_, In, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, residual): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, Out]>,
        ),
    ) -> Self::Output {
        run_dense1::<R, In, Out, Tap, Tile, CL, false>(
            device,
            &self.conv.weight,
            &self.conv.bias,
            input,
            Some(residual),
        )
    }
}

/// Fused 1-tap `gate_up_proj + silu(gate) * up` in DM (`[R, In] -> [R, Out]`).
#[derive(DeviceSend)]
pub struct CausalDense1SwiGlu<
    'a,
    In: AxisName,
    DoubleOut: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, DoubleOut, Tap>,
    pub marker: PhantomData<(Out, Tile)>,
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    DoubleOut: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize,
> Op<&'x HbmTensor<bf16, Chip, m![R, In]>>
    for CausalDense1SwiGlu<'_, In, DoubleOut, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chip, m![R, In]>,
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE == 1 && DoubleOut::SIZE == 2 * Out::SIZE);
            assert!(OutBlock::<In, DoubleOut>::SIZE.is_multiple_of(16));
            assert!(RowGroup::<In, DoubleOut, Tile>::SIZE.is_multiple_of(SwiGluSplits::SIZE));
            assert!(R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE);
        };
        type HalfBlock<In, DoubleOut> = Symbol<HalfOutBlock<In, DoubleOut>>;
        type ReducedHalf<In, DoubleOut, Out, Tile> = m![[
            Tile / ({ Rows<In, DoubleOut, Tile> }),
            Out / ({ HalfBlock<In, DoubleOut> }),
            1 # ({ Chunks<In> })
        ] # 256];
        type SubRow<In, DoubleOut, Tile> = m![{ Row<In, DoubleOut, Tile> } / 8];
        type HalfWithin<In, DoubleOut, Out> = m![Out % ({ HalfBlock<In, DoubleOut> })];

        let register = load_trf_1tap_hbm!(device, self.conv.weight, CL, In, DoubleOut, Tap, Tile);
        let in_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile, CL> }, { Cl<CL> }, Tile, In]> =
            unsafe { input.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ TileCnt<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let col_dm: Dm<
                bf16,
                CL,
                Slices<In, DoubleOut, Tile>,
                m![{ Row<In, DoubleOut, Tile> }, { PartIn<In> }],
            > = tile_cl!(in_view, at, R, Tile, CL, In).to_dm(&mut device.tdma);

            let gate_up: Dm<f32, CL, Reduced<In, DoubleOut, Tile>, m![{ Row<In, DoubleOut, Tile> }, { Within<In, DoubleOut> }]> =
                contract_reduce_bias!(
                    @stem device, col_dm.view(), &register,
                    Time<In, DoubleOut, Tile>, Row<In, DoubleOut, Tile>, Lanes<In, DoubleOut>, In, DoubleOut
                )
                .vector_inter_slice_reduce::<
                    Reduced<In, DoubleOut, Tile>,
                    m![{ Row<In, DoubleOut, Tile> }, { Lanes<In, DoubleOut> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![DoubleOut % 8]>()
                .commit();
            drop(col_dm);

            let gu: Dm<
                f32,
                CL,
                ReducedHalf<In, DoubleOut, Out, Tile>,
                m![SwiGluSplits, { SubRow<In, DoubleOut, Tile> }, GateUpSplit, { HalfWithin<In, DoubleOut, Out> }],
            > = unsafe { gate_up.reshape() };
            let mut out_q: Dm<
                bf16,
                CL,
                ReducedHalf<In, DoubleOut, Out, Tile>,
                m![SwiGluSplits, { SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> }],
            > = DmTensor::new();

            for q in 0..SwiGluSplits::SIZE {
                let slice_gu = |g: usize| {
                    gu.view()
                        .tile::<m![SwiGluSplits], 1, m![SwiGluSplits = 1 # 8, { SubRow<In, DoubleOut, Tile> }, GateUpSplit, { HalfWithin<In, DoubleOut, Out> }]>(q)
                        .tile::<m![GateUpSplit], 1, m![SwiGluSplits = 1 # 8, { SubRow<In, DoubleOut, Tile> }, GateUpSplit = 1 # 2, { HalfWithin<In, DoubleOut, Out> }]>(g)
                };
                let up_vrf: Vrf<f32, CL, ReducedHalf<In, DoubleOut, Out, Tile>, m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> }]> = device
                    .sub
                    .begin(slice_gu(1))
                    .fetch::<m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> } / 8], m![Out % 8]>()
                    .collect::<m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> } / 8], m![Out % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(slice_gu(0))
                    .fetch::<m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> } / 8], m![Out % 8]>()
                    .collect::<m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> } / 8], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> } / 4], m![Out % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![{ SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> } / 8], m![Out % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(out_q.view_mut().tile::<m![SwiGluSplits], 1, m![SwiGluSplits = 1 #{!} 8, { SubRow<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> }]>(q));
            }

            let result: Dm<
                bf16,
                CL,
                ReducedHalf<In, DoubleOut, Out, Tile>,
                m![{ Row<In, DoubleOut, Tile> }, { HalfWithin<In, DoubleOut, Out> }],
            > = unsafe { out_q.reshape() };
            result.view().to_hbm_view(
                &mut device.tdma,
                tile_cl!(mut output.view_mut(), at, R, Tile, CL, Out),
            );
        }
        unsafe { output.reshape() }
    }
}

/// Launches `CausalConv` over `N == Tap::SIZE` pre-windowed HBM slices `[R, In]`.
#[derive(DeviceSend)]
pub struct CausalLaunch<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const N: usize,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<X, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const N: usize, const CL: usize>
    !Op<X> for CausalLaunch<'_, In, Out, Tap, Tile, N, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const N: usize,
    const CL: usize,
    E,
> Module<&'x [HbmTensor<bf16, Chip, m![R, In]>; N], E, &mut ()>
    for CausalLaunch<'_, In, Out, Tap, Tile, N, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        windows: &'x [HbmTensor<bf16, Chip, m![R, In]>; N],
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE == N && Out::SIZE.is_multiple_of(8));
            assert!(R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE);
        };

        let bias = load_bias_vrf!(@base device, self.conv.bias, CL, In, Out, Tile);
        let weights: Dm<
            bf16,
            CL,
            Slices<In, Out, Tile>,
            m![Tap, { Within<In, Out> }, { PartIn<In> }],
        > = self.conv.weight.to_dm(&mut device.tdma);
        let mut output: HbmTensor<bf16, Chip, m![{ TileCnt<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let mut acc: Dm<
                f32,
                CL,
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = DmTensor::new();

            #[unroll]
            for tap in 0..N {
                let register = load_trf_tap_dm!(device, weights, tap, CL, In, Out, Tap, Tile);
                let win_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile, CL> }, { Cl<CL> }, Tile, In]> =
                    unsafe { windows[tap].view().reshape() };
                let col_dm: Dm<
                    bf16,
                    CL,
                    Slices<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { PartIn<In> }],
                > = tile_cl!(win_view, at, R, Tile, CL, In).to_dm(&mut device.tdma);
                let partial = contract_partial_f32!(@base device, col_dm.view(), &register, CL, In, Out, Tile);
                acc = if tap == 0 {
                    partial
                } else {
                    Op::forward(&Add, &mut *device, (acc.view(), partial.view()))
                };
            }

            let result = reduce_add_bias_bf16!(@base device, acc, &bias, CL, In, Out, Tile);
            result.view().to_hbm_view(
                &mut device.tdma,
                tile_cl!(mut output.view_mut(), at, R, Tile, CL, Out),
            );
        }
        unsafe { output.reshape() }
    }
}

/// Framed 4-PE 1-tap dense projection writing `[R, Out]` into `out_buf[OUT_PAD..OUT_PAD+R]`.
pub fn run_dense1_into_framed_pe4<
    R: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const OUT_PAD: usize,
>(
    device: &mut Device,
    conv: &CausalConv<In, Out, Tap>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, Out]>,
) {
    const {
        assert!(Tap::SIZE == 1 && Out::SIZE.is_multiple_of(8));
        assert!(
            R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE
                && FROut::SIZE.is_multiple_of(Tile::SIZE)
        );
    }

    dense1_tiles!(
        device,
        conv.weight,
        conv.bias,
        input,
        R,
        In,
        Out,
        Tap,
        Tile,
        1,
        |at, col_dm, register, bias| {
            let out = contract_reduce_bias!(@base bf16, device, col_dm.view(), &register, &bias, 1, In, Out, Tile);
            drop(col_dm);
            out.view().to_hbm_view(
                &mut device.tdma,
                Tile::slice_framed_mut(out_buf, OUT_PAD + at * Tile::SIZE),
            );
        }
    );
}

/// Framed 4-PE 1-tap dense projection with fused FP32 residual from `res_buf[RES_PAD..RES_PAD+R]`.
pub fn run_dense1_res_from_framed_pe4<
    R: AxisName,
    FRRes: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const RES_PAD: usize,
>(
    device: &mut Device,
    conv: &CausalConv<In, Out, Tap>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    res_buf: &HbmTensor<bf16, Chip, m![FRRes, Out]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Tap::SIZE == 1 && Out::SIZE.is_multiple_of(8));
        assert!(
            R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE
                && FRRes::SIZE.is_multiple_of(Tile::SIZE)
        );
    }

    let mut output: HbmTensor<bf16, Chip, m![{ TileCnt<R, Tile, 1> }, { Cl<1> }, Tile, Out]> =
        HbmTensor::new();
    dense1_tiles!(
        device,
        conv.weight,
        conv.bias,
        input,
        R,
        In,
        Out,
        Tap,
        Tile,
        1,
        |at, col_dm, register, bias| {
            let res_dm: Dm<
                bf16,
                1,
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = Tile::slice_framed(res_buf, RES_PAD + at * Tile::SIZE).to_dm(&mut device.tdma);
            let biased = contract_reduce_bias!(@base f32, device, col_dm.view(), &register, &bias, 1, In, Out, Tile);
            drop(col_dm);
            let result = add_residual_vrf_chunked!(device, biased, res_dm, 1, In, Out, Tile);
            result.view().to_hbm_view(
                &mut device.tdma,
                tile_cl!(mut output.view_mut(), at, R, Tile, 1, Out),
            );
        }
    );
    unsafe { output.reshape() }
}

fn run_dense1<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize,
    const GELU2X: bool,
>(
    device: &mut Device,
    weight: &PackedWeight<In, Out, Tap>,
    conv_bias: &HbmTensor<f32, Chip, m![Out]>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    residual: Option<&HbmTensor<bf16, Chip, m![R, Out]>>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Tap::SIZE == 1, "CausalDense1 requires Tap1");
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE);
    };

    let mut output: HbmTensor<bf16, Chip, m![{ TileCnt<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
        HbmTensor::new();
    dense1_tiles!(
        device,
        weight,
        conv_bias,
        input,
        R,
        In,
        Out,
        Tap,
        Tile,
        CL,
        |at, col_dm, register, bias| {
            let result = if let Some(res) = residual {
                let res_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
                    unsafe { res.view().reshape() };
                let res_dm: Dm<
                    bf16,
                    CL,
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
                > = tile_cl!(res_view, at, R, Tile, CL, Out).to_dm(&mut device.tdma);
                let biased = contract_reduce_bias!(@base f32, device, col_dm.view(), &register, &bias, CL, In, Out, Tile);
                drop(col_dm);
                add_residual_vrf_chunked!(device, biased, res_dm, CL, In, Out, Tile)
            } else if const { GELU2X } {
                let biased = contract_reduce_bias!(@base f32, device, col_dm.view(), &register, &bias, CL, In, Out, Tile);
                drop(col_dm);
                device
                    .main
                    .begin(biased.view())
                    .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }, Out % 8 / 4], m![Out % 4]>()
                    .vector_stash()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), core::f32::consts::FRAC_1_SQRT_2)
                    .vector_fp_unary(FpUnaryOp::Erf)
                    .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                    .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul1), BinaryArgMode::Mode10, Stash)
                    .vector_widen_concat::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            } else {
                let out = contract_reduce_bias!(@base bf16, device, col_dm.view(), &register, &bias, CL, In, Out, Tile);
                drop(col_dm);
                out
            };
            result.view().to_hbm_view(
                &mut device.tdma,
                tile_cl!(mut output.view_mut(), at, R, Tile, CL, Out),
            );
        }
    );
    unsafe { output.reshape() }
}
