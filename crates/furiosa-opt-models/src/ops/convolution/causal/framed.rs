//! Framed 4-PE fused SnakeBeta + causal/transposed convolution device kernels.

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::snake::Periodic;
use crate::tensor::parallel::Chip;

use super::snake::{snake_into_ext, snake_into_out246};
use super::{
    Blocks, CausalConv, CausalConv2Full, CausalConv7, CausalConv7Full, Chunks, Cl, DivAxis, Dm,
    Ext7, FlitIn, FlitPad, Four, FramedSlice, HbmV, HbmVMut, InPart, InPart7, Lanes, Lanes7,
    Lanes7Full, Out8, OutBlock, OutExt246, OutGroups30, OutRow240, OutSl, OutSlices, OutWaves,
    OutputConv7, PartIn, PartIn7, Reduced, Reduced7, Reduced7Full, Row, Row7, Row7Full, RowGroup,
    RowGroup7, RowGroup7Full, Rows, Rows7, Rows7Full, Slices, Slices7, Slices7Full, SubK, SubK7,
    Tap2, Tap3, Tap7, TileCnt, Tiles, Time, Time2Full, Time7Full, Time7Triple, Trf, Vrf, VrfChunk,
    VrfGroups, Win14, Within, Within7, Within7Full,
};

macro_rules! gather_taps_ext {
    (@drop $drop_act:ident, $col:ident, $dev:expr, $act_dm:expr, $k:literal, $tap_axis:ident, $base_off:expr, $stride:expr, $h:expr, $rw:expr, $sl:ty, $part_in:ty, $sub_k:ty, $in:ident, $row:ty) => {
        gather_taps_ext!($col, $dev, $act_dm, $k, $tap_axis, $base_off, $stride, $h, $rw, $sl, $part_in, $sub_k, $in, $row, { drop($drop_act); });
    };
    ($col:ident, $dev:expr, $act_dm:expr, $k:literal, $tap_axis:ident, $base_off:expr, $stride:expr, $h:expr, $rw:expr, $sl:ty, $part_in:ty, $sub_k:ty, $in:ident, $row:ty) => {
        gather_taps_ext!($col, $dev, $act_dm, $k, $tap_axis, $base_off, $stride, $h, $rw, $sl, $part_in, $sub_k, $in, $row, {});
    };
    ($col:ident, $dev:expr, $act_dm:expr, $k:literal, $tap_axis:ident, $base_off:expr, $stride:expr, $h:expr, $rw:expr, $sl:ty, $part_in:ty, $sub_k:ty, $in:ident, $row:ty, { $($after:tt)* }) => {
        let mut col_ext: Dm<bf16, 1, $sl, m![$tap_axis, { Ext7<$h, $rw> } = { $rw }, { $part_in }]> = DmTensor::new();
        let base_off = $base_off;
        #[unroll]
        for t in 0..$k {
            $dev.main
                .begin($act_dm.view().tile::<Ext7<$h, $rw>, $rw, m![{ Ext7<$h, $rw> } = { $rw } # ({ Ext7<$h, $rw> }), { $part_in }]>(base_off + t * $stride))
                .fetch::<m![{ Ext7<$h, $rw> } = { $rw }, { $sub_k }], FlitIn<$in>>()
                .collect::<m![{ Ext7<$h, $rw> } = { $rw }, { $sub_k }], FlitIn<$in>>()
                .commit_trim::<FlitIn<$in>>()
                .commit_view(col_ext.view_mut().tile::<m![$tap_axis], 1, m![$tap_axis = 1 #{!} $k, { Ext7<$h, $rw> } = { $rw }, { $part_in }]>(t));
        }
        $($after)*
        let $col: Dm<bf16, 1, $sl, m![$tap_axis, { $row }, { $part_in }]> = unsafe { col_ext.reshape() };
    };
}

macro_rules! contract_ext_tap {
    ($dev:expr, $act:expr, $off:expr, $reg:expr, $h:expr, $rw:expr, $sl:ty, $part_in:ty, $sub_k:ty, $row:ty, $lanes:ty, $within:ty, $in:ident, $out:ident) => {{
        let p_ext = contract_partial_f32!(
            $dev,
            $act.view().tile::<Ext7<$h, $rw>, $rw, m![{ Ext7<$h, $rw> } = { $rw } # ({ Ext7<$h, $rw> }), { $part_in }]>($off),
            $reg, 1, $sl,
            m![{ Ext7<$h, $rw> } = { $rw }, { $lanes }, { $sub_k }],
            m![{ Ext7<$h, $rw> } = { $rw }], $lanes, $within, $in, $out
        );
        let p: Dm<f32, 1, $sl, m![{ $row }, { $within }]> = unsafe { p_ext.reshape() };
        p
    }};
}

macro_rules! sum2_reduce_store {
    ($dev:expr, $p0:ident, $p1:ident, $bias:expr, $red:ty, $row:ty, $lanes:ty, $within:ty, $out:ident, $dst:expr) => {{
        let acc = Op::forward(&Add, &mut *$dev, ($p0.view(), $p1.view()));
        drop($p0);
        drop($p1);
        let result = reduce_add_bias_bf16!($dev, acc, $bias, 1, $red, $row, $lanes, $within, $out);
        drop(acc);
        result.view().to_hbm_view(&mut $dev.tdma, $dst);
    }};
}

macro_rules! run_snake_full_trf_body {
    (
        @base $device:expr, $snake:expr, $conv:expr, $in_buf:expr,
        $r:ident, $fr:ident, $in:ident, $out:ident, $tile:ident,
        $pad:expr, $d:expr, $h:expr, $rw:expr, $k:literal, $tap_ax:ident, $base_off:expr, $time_ty:ty,
        |$at:ident, $result:ident| $store:expr
    ) => {
        run_snake_full_trf_body!(
            @go $device, $snake, $conv, $in_buf, $r, $fr, $in, $out, $tile,
            $pad, $d, $h, $rw, $k, $tap_ax, $base_off,
            InPart<$in>, PartIn<$in>, SubK<$in>, Slices<$in, $out, $tile>, Reduced<$in, $out, $tile>,
            Rows<$in, $out, $tile>, Row<$in, $out, $tile>, RowGroup<$in, $out, $tile>,
            Within<$in, $out>, Lanes<$in, $out>, $time_ty, |$at, $result| $store
        )
    };
    (
        @t7f $device:expr, $snake:expr, $conv:expr, $in_buf:expr,
        $r:ident, $fr:ident, $in:ident, $out:ident, $tile:ident,
        $pad:expr, $d:expr, $h:expr, $rw:expr, $k:literal, $tap_ax:ident, $base_off:expr, $time_ty:ty,
        |$at:ident, $result:ident| $store:expr
    ) => {
        run_snake_full_trf_body!(
            @go $device, $snake, $conv, $in_buf, $r, $fr, $in, $out, $tile,
            $pad, $d, $h, $rw, $k, $tap_ax, $base_off,
            InPart7<$in>, PartIn7<$in>, SubK7<$in>, Slices7Full<$in, $out, $tile>, Reduced7Full<$in, $out, $tile>,
            Rows7Full<$in, $out, $tile>, Row7Full<$in, $out, $tile>, RowGroup7Full<$in, $out, $tile>,
            Within7Full<$in, $out>, Lanes7Full<$in, $out>, $time_ty, |$at, $result| $store
        )
    };
    (
        @go $device:expr, $snake:expr, $conv:expr, $in_buf:expr,
        $r:ident, $fr:ident, $in:ident, $out:ident, $tile:ident,
        $pad:expr, $d:expr, $h:expr, $rw:expr, $k:literal, $tap_ax:ident, $base_off:expr,
        $part_ty:ty, $part_in:ty, $sub_k:ty, $sl:ty, $red:ty, $rows:ty, $row:ty, $rg:ty,
        $within:ty, $lanes:ty, $time_ty:ty, |$at:ident, $result:ident| $store:expr
    ) => {{
        let bias = load_bias_vrf!($device, $conv.bias, 1, $red, $within, $lanes, $out);
        let (frequency, scale, weight_p) = load_snake_params!($device, $snake, 1, $sl, $part_in, $in);
        let w_dm: Dm<bf16, 1, $sl, m![{ $within }, $tap_ax, { $part_in }]> = $conv.weight.to_dm(&mut $device.tdma);
        let reg = load_trf!($device, w_dm.view(), 1, $sl, $lanes, $sub_k, $in, $out, tap: $tap_ax);
        drop(w_dm);

        for $at in 0..Tiles::<$r, $tile, 1>::SIZE {
            load_framed_snake_ext!(
                act_dm, $device, $in_buf, $tile, $at, $pad, $h, $rw,
                $fr, $in, $part_ty, $part_in, $sl, $rows, $row, $rg,
                &frequency, &scale, &weight_p
            );
            gather_taps_ext!(@drop act_dm, col, $device, act_dm, $k, $tap_ax, $base_off, $d, $h, $rw, $sl, $part_in, $sub_k, $in, $row);
            let $result = contract_reduce_bias!(bf16, $device, col.view(), &reg, &bias, 1, $red, $time_ty, $row, $lanes, $within, $in, $out);
            drop(col);
            $store;
        }
    }};
}

/// Framed 4-PE split 2-tap `SnakeBeta -> transposed conv` reading `in_buf` and writing `out_buf`.
pub fn run_snake2_split_framed_pe4<
    R: AxisName,
    FRIn: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const PAD_IN: usize,
    const OUT_PAD: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv<In, Out, Tap>,
    in_buf: &HbmTensor<bf16, Chip, m![FRIn, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, Out]>,
) {
    const {
        assert!(
            Tap::SIZE == 2 && Out::SIZE.is_multiple_of(8) && RW == RowGroup::<In, Out, Tile>::SIZE
        );
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRIn::SIZE.is_multiple_of(RW) && FROut::SIZE.is_multiple_of(RW) && PAD_IN >= 1);
    };

    let bias = load_bias_vrf!(@base device, conv.bias, 1, In, Out, Tile);
    let (frequency, scale, weight_p) =
        load_snake_params!(device, snake, 1, Slices<In, Out, Tile>, PartIn<In>, In);
    let weights: Dm<bf16, 1, Slices<In, Out, Tile>, m![Tap, { Within<In, Out> }, { PartIn<In> }]> =
        conv.weight.to_dm(&mut device.tdma);

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        load_framed_snake_ext!(@base act_dm, device, in_buf, Tile, at, PAD_IN, 1, RW, FRIn, In, Out, &frequency, &scale, &weight_p);
        let reg0 = load_trf_tap_dm!(device, weights, 0, 1, In, Out, Tap, Tile);
        let p0 = contract_ext_tap!(device, act_dm, 0, &reg0, 1, RW, Slices<In, Out, Tile>, PartIn<In>, SubK<In>, Row<In, Out, Tile>, Lanes<In, Out>, Within<In, Out>, In, Out);
        let reg1 = load_trf_tap_dm!(device, weights, 1, 1, In, Out, Tap, Tile);
        let p1 = contract_ext_tap!(device, act_dm, 1, &reg1, 1, RW, Slices<In, Out, Tile>, PartIn<In>, SubK<In>, Row<In, Out, Tile>, Lanes<In, Out>, Within<In, Out>, In, Out);
        drop(act_dm);
        sum2_reduce_store!(
            device, p0, p1, &bias,
            Reduced<In, Out, Tile>, Row<In, Out, Tile>, Lanes<In, Out>, Within<In, Out>, Out,
            Tile::slice_framed_mut(out_buf, OUT_PAD + at * Tile::SIZE)
        );
    }
}

/// Framed 4-PE single-TRF 2-tap `SnakeBeta -> transposed conv` reading `in_buf` and writing `out_buf`.
pub fn run_snake2_full_framed_pe4<
    R: AxisName,
    FRIn: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: FramedSlice,
    const PAD_IN: usize,
    const OUT_PAD: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv2Full<In, Out>,
    in_buf: &HbmTensor<bf16, Chip, m![FRIn, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, Out]>,
) {
    const {
        assert!(Out::SIZE.is_multiple_of(8) && RW == RowGroup::<In, Out, Tile>::SIZE);
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRIn::SIZE.is_multiple_of(RW) && FROut::SIZE.is_multiple_of(RW) && PAD_IN >= 1);
    };
    run_snake_full_trf_body!(
        @base device, snake, conv, in_buf, R, FRIn, In, Out, Tile, PAD_IN, 1, 1, RW, 2, Tap2, 0, Time2Full<In, Out, Tile>,
        |at, result| result.view().to_hbm_view(&mut device.tdma, Tile::slice_framed_mut(out_buf, OUT_PAD + at * Tile::SIZE))
    );
}

/// Framed 4-PE split 2-tap `block1.transpose` reading pre-snaked `snaked_buf`.
pub fn run_block1_transpose_presnaked_pe4<
    R: AxisName,
    FRIn: AxisName,
    FROutPhased: AxisName,
    In: AxisName,
    QOut: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const PAD_IN: usize,
    const OUT_PAD: usize,
>(
    device: &mut Device,
    convs: &[CausalConv<In, QOut, Tap>; 4],
    snaked_buf: &HbmTensor<bf16, Chip, m![FRIn, In]>,
    out_phased: &mut HbmTensor<bf16, Chip, m![FROutPhased, Four, QOut]>,
) {
    const {
        assert!(
            Tap::SIZE == 2
                && QOut::SIZE.is_multiple_of(8)
                && R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE
        );
        assert!(
            FRIn::SIZE.is_multiple_of(Tile::SIZE)
                && FROutPhased::SIZE.is_multiple_of(Tile::SIZE)
                && PAD_IN >= 1
        );
    };

    #[unroll]
    for q in 0..4 {
        let conv = &convs[q];
        let bias = load_bias_vrf!(@base device, conv.bias, 1, In, QOut, Tile);
        let weights: Dm<
            bf16,
            1,
            Slices<In, QOut, Tile>,
            m![Tap, { Within<In, QOut> }, { PartIn<In> }],
        > = conv.weight.to_dm(&mut device.tdma);

        for at in 0..Tiles::<R, Tile, 1>::SIZE {
            let run_tap = |dev: &mut Device, tap_idx: usize, row_start: usize| {
                let reg = load_trf_tap_dm!(dev, weights, tap_idx, 1, In, QOut, Tap, Tile);
                let col: Dm<
                    bf16,
                    1,
                    Slices<In, QOut, Tile>,
                    m![{ Row<In, QOut, Tile> }, { PartIn<In> }],
                > = Tile::slice_framed(snaked_buf, row_start).to_dm(&mut dev.tdma);
                let p = contract_partial_f32!(@base dev, col.view(), &reg, 1, In, QOut, Tile);
                drop(col);
                drop(reg);
                p
            };
            let base = PAD_IN + at * Tile::SIZE;
            let p0 = run_tap(device, 0, base - 1);
            let p1 = run_tap(device, 1, base);
            sum2_reduce_store!(
                device, p0, p1, &bias,
                Reduced<In, QOut, Tile>, Row<In, QOut, Tile>, Lanes<In, QOut>, Within<In, QOut>, QOut,
                Tile::slice_framed_phase_mut(out_phased, OUT_PAD + at * Tile::SIZE, q)
            );
        }
        drop(weights);
        drop(bias);
    }
}

/// Framed 4-PE `3+3+1` TRF 7-tap `SnakeBeta -> dilated causal conv`.
pub fn run_snake7_framed_pe4<
    R: AxisName,
    FR: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: FramedSlice,
    const PAD: usize,
    const D: usize,
    const H: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv7<In, Out>,
    in_buf: &HbmTensor<bf16, Chip, m![FR, In]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Out::SIZE.is_multiple_of(8) && H >= 6 * D && H <= RW && RW.is_multiple_of(H));
        assert!(
            RW == RowGroup7::<In, Out, Tile>::SIZE
                && R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE
        );
        assert!(FR::SIZE.is_multiple_of(RW) && PAD >= H);
    };
    type Sl<In, Out, Tile> = Slices7<In, Out, Tile>;
    type TripDm<In, Out, Tile> =
        Dm<bf16, 1, Sl<In, Out, Tile>, m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }]>;

    let bias = load_bias_vrf!(@t7 device, conv.bias, 1, In, Out, Tile);
    let (frequency, scale, weight_p) =
        load_snake_params!(device, snake, 1, Sl<In, Out, Tile>, PartIn7<In>, In);
    let w0_dm: TripDm<In, Out, Tile> = conv.g0.to_dm(&mut device.tdma);
    let w1_dm: TripDm<In, Out, Tile> = conv.g1.to_dm(&mut device.tdma);
    let w2_dm: Dm<bf16, 1, Sl<In, Out, Tile>, m![{ Within7<In, Out> }, { PartIn7<In> }]> =
        conv.g2.to_dm(&mut device.tdma);
    let mut output: HbmTensor<bf16, Chip, m![{ TileCnt<R, Tile, 1> }, { Cl<1> }, Tile, Out]> =
        HbmTensor::new();

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        load_framed_snake_ext!(@t7 act_dm, device, in_buf, Tile, at, PAD, H, RW, FR, In, Out, &frequency, &scale, &weight_p);
        let base_off = H - 6 * D;
        let run_triple = |dev: &mut Device, w_dm: &TripDm<In, Out, Tile>, tap_base: usize| {
            let reg = load_trf!(dev, w_dm.view(), 1, Sl<In, Out, Tile>, Lanes7<In, Out>, SubK7<In>, In, Out, tap: Tap3);
            gather_taps_ext!(col, dev, act_dm, 3, Tap3, base_off + tap_base * D, D, H, RW, Sl<In, Out, Tile>, PartIn7<In>, SubK7<In>, In, Row7<In, Out, Tile>);
            let p = contract_partial_f32!(dev, col.view(), &reg, 1, Sl<In, Out, Tile>, Time7Triple<In, Out, Tile>, Row7<In, Out, Tile>, Lanes7<In, Out>, Within7<In, Out>, In, Out);
            drop(col);
            p
        };

        let p0 = run_triple(device, &w0_dm, 0);
        let p1 = run_triple(device, &w1_dm, 3);
        let acc01 = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
        drop(p0);
        drop(p1);

        let reg2 = load_trf!(device, w2_dm.view(), 1, Sl<In, Out, Tile>, Lanes7<In, Out>, SubK7<In>, In, Out);
        let p2 = contract_ext_tap!(device, act_dm, H, &reg2, H, RW, Sl<In, Out, Tile>, PartIn7<In>, SubK7<In>, Row7<In, Out, Tile>, Lanes7<In, Out>, Within7<In, Out>, In, Out);
        drop(act_dm);

        sum2_reduce_store!(
            device, acc01, p2, &bias,
            Reduced7<In, Out, Tile>, Row7<In, Out, Tile>, Lanes7<In, Out>, Within7<In, Out>, Out,
            tile_cl!(mut output.view_mut(), at, R, Tile, 1, Out)
        );
    }
    unsafe { output.reshape() }
}

/// Framed 4-PE single-TRF 7-tap `SnakeBeta -> dilated causal conv`.
pub fn run_snake7_full_framed_pe4<
    R: AxisName,
    FR: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: FramedSlice,
    const PAD: usize,
    const D: usize,
    const H: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv7Full<In, Out>,
    in_buf: &HbmTensor<bf16, Chip, m![FR, In]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Out::SIZE.is_multiple_of(8) && H >= 6 * D && H <= RW && RW.is_multiple_of(H));
        assert!(
            RW == RowGroup7Full::<In, Out, Tile>::SIZE
                && R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE
        );
        assert!(FR::SIZE.is_multiple_of(RW) && PAD >= H);
    };
    let mut output: HbmTensor<bf16, Chip, m![{ TileCnt<R, Tile, 1> }, { Cl<1> }, Tile, Out]> =
        HbmTensor::new();
    run_snake_full_trf_body!(
        @t7f device, snake, conv, in_buf, R, FR, In, Out, Tile, PAD, D, H, RW, 7, Tap7, H - 6 * D, Time7Full<In, Out, Tile>,
        |at, result| result.view().to_hbm_view(&mut device.tdma, tile_cl!(mut output.view_mut(), at, R, Tile, 1, Out))
    );
    unsafe { output.reshape() }
}

/// Framed 4-PE `SnakeBeta -> 1x1 conv -> residual add` writing into `out_buf[PAD..PAD+R]`.
pub fn run_snake_residual_into_framed_pe4<
    R: AxisName,
    FRRes: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const PAD: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv<In, Out, Tap>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    res_buf: &HbmTensor<bf16, Chip, m![FRRes, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, In]>,
) {
    const {
        assert!(Tap::SIZE == 1 && In::SIZE == Out::SIZE && Out::SIZE.is_multiple_of(8));
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(
            FRRes::SIZE.is_multiple_of(RowGroup::<In, Out, Tile>::SIZE)
                && FROut::SIZE.is_multiple_of(RowGroup::<In, Out, Tile>::SIZE)
        );
    };
    type XChk<In, Out, Tile> = Symbol<VrfChunk<RowGroup<In, Out, Tile>, InPart<In>, 1024>>;
    type XGrp<In, Out, Tile> = Symbol<VrfGroups<RowGroup<In, Out, Tile>, InPart<In>, 1024>>;
    type XShape<In, Out, Tile> =
        m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }];
    type ColDm<In, Out, Tile> =
        Dm<bf16, 1, Slices<In, Out, Tile>, m![{ Row<In, Out, Tile> }, { PartIn<In> }]>;

    let bias = load_bias_vrf!(@base device, conv.bias, 1, In, Out, Tile);
    let (frequency, scale, weight_p) =
        load_snake_params!(device, snake, 1, Slices<In, Out, Tile>, PartIn<In>, In);
    let register = load_trf_1tap_hbm!(device, conv.weight, 1, In, Out, Tap, Tile);
    let in_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile, 1> }, { Cl<1> }, Tile, In]> =
        unsafe { input.view().reshape() };

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let col_dm: ColDm<In, Out, Tile> =
            tile_cl!(in_view, at, R, Tile, 1, In).to_dm(&mut device.tdma);
        let turns = snake_turns_pass!(device, col_dm.view(), &frequency, 1, Slices<In, Out, Tile>, Row<In, Out, Tile>, PartIn<In>, In);

        let col_q: Dm<bf16, 1, Slices<In, Out, Tile>, XShape<In, Out, Tile>> =
            unsafe { col_dm.reshape() };
        let turns_q: Dm<i32, 1, Slices<In, Out, Tile>, XShape<In, Out, Tile>> =
            unsafe { turns.reshape() };
        let mut act_q: Dm<bf16, 1, Slices<In, Out, Tile>, XShape<In, Out, Tile>> = DmTensor::new();
        for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, InPart<In>, 1024>::SIZE {
            snake_cos_add_commit!(
                device,
                tile1_sym!(col_q.view(), XGrp<In, Out, Tile>, c, { XChk<In, Out, Tile> }, { PartIn<In> }),
                tile1_sym!(turns_q.view(), XGrp<In, Out, Tile>, c, { XChk<In, Out, Tile> }, { PartIn<In> }),
                tile1_sym!(mut act_q.view_mut(), XGrp<In, Out, Tile>, c, { XChk<In, Out, Tile> }, { PartIn<In> }),
                &scale, &weight_p, 1, Slices<In, Out, Tile>, XChk<In, Out, Tile>, PartIn<In>, In
            );
        }
        drop(col_q);
        drop(turns_q);
        let act_dm: ColDm<In, Out, Tile> = unsafe { act_q.reshape() };

        let res_view: HbmV<'_, bf16, m![Tile # FRRes, Out]> =
            unsafe { Tile::slice_framed(res_buf, PAD + at * Tile::SIZE).reshape() };
        let res_dm: Dm<
            bf16,
            1,
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = res_view.to_dm(&mut device.tdma);

        let biased = contract_reduce_bias!(@base f32, device, act_dm.view(), &register, &bias, 1, In, Out, Tile);
        drop(act_dm);

        let result = add_residual_vrf_chunked!(device, biased, res_dm, 1, In, Out, Tile);
        let dst_view: HbmVMut<'_, bf16, m![Tile #{!} FROut, Out]> =
            unsafe { Tile::slice_framed_mut(out_buf, PAD + at * Tile::SIZE).reshape() };
        result.view().to_hbm_view(&mut device.tdma, dst_view);
    }
}

/// Framed 4-PE final `SnakeBeta -> 7-tap 1-ch conv -> [-1, 1] clamp`.
pub fn run_output_framed_pe4<
    R: AxisName,
    FR: AxisName,
    In: AxisName,
    const PAD: usize,
    const WAVE_ROWS: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &OutputConv7<In>,
    in_buf: &HbmTensor<bf16, Chip, m![FR, In]>,
) -> HbmTensor<bf16, Chip, m![R]> {
    const {
        assert!(In::SIZE.is_multiple_of(16) && R::SIZE.is_multiple_of(OutRow240::SIZE));
        assert!(R::SIZE == OutWaves::<R, 1>::SIZE * OutSlices::<R, 1>::SIZE * OutRow240::SIZE);
        assert!(WAVE_ROWS == OutSlices::<R, 1>::SIZE * OutRow240::SIZE);
        assert!(FR::SIZE.is_multiple_of(OutRow240::SIZE) && PAD >= 6 && PAD + R::SIZE <= FR::SIZE);
    };
    type Waves<R> = Symbol<OutWaves<R, 1>>;
    type Sl<R> = OutSl<R, 1>;
    type OutDm<T, R, E> = Dm<T, 1, Sl<R>, E>;
    type WaveSl<R, FR> = m![{ Symbol<OutSlices<R, 1>> } # ({ Symbol<DivAxis<FR, OutRow240>> })];

    let bias_dm: OutDm<f32, R, m![Out8]> = conv.bias.to_dm(&mut device.tdma);
    let bias: Vrf<f32, 1, Sl<R>, m![Out8]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![1], m![Out8]>()
        .collect::<m![1], m![Out8]>()
        .to_vrf();
    drop(bias_dm);

    let w_dm: OutDm<bf16, R, m![Out8, Win14, In]> = conv.weight.to_dm(&mut device.tdma);
    let w_trf: Trf<bf16, 1, Sl<R>, m![Out8], m![Win14, In / 16, In % 16 # 16]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out8, Win14, In / 16], m![In % 16]>()
        .collect::<m![Out8, Win14, In / 16], m![In % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    let (frequency, scale, weight_p) = load_snake_params!(device, snake, 1, Sl<R>, m![In], In);
    let mut out_hbm: HbmTensor<
        bf16,
        Chip,
        m![{ Waves<R> }, { Cl<1> }, { Symbol<OutSlices<R, 1>> }, OutRow240],
    > = HbmTensor::new();

    for wave in 0..OutWaves::<R, 1>::SIZE {
        let slice_wave = |start: usize| -> HbmV<'_, bf16, m![{ WaveSl<R, FR> }, OutRow240, In]> {
            unsafe {
                in_buf
                    .view()
                    .tile::<m![FR], WAVE_ROWS, m![FR = { WAVE_ROWS } # FR, In]>(start)
                    .reshape()
            }
        };
        let halo_dm: OutDm<bf16, R, m![OutRow240 = 6, In]> = slice_wave(PAD - 6 + wave * WAVE_ROWS)
            .tile::<m![OutRow240], 6, m![{ WaveSl<R, FR> }, OutRow240 = 6 # 240, In]>(0)
            .to_dm(&mut device.tdma);
        let body_dm: OutDm<bf16, R, m![OutRow240, In]> =
            slice_wave(PAD + wave * WAVE_ROWS).to_dm(&mut device.tdma);

        let mut act_dm: OutDm<bf16, R, m![OutExt246, In]> = DmTensor::new();
        let h_ext: OutDm<bf16, R, m![OutExt246 = 6, In]> = unsafe { halo_dm.reshape() };
        snake_into_out246::<R, In, 6, 6, 1>(
            device,
            h_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let b_ext: OutDm<bf16, R, m![OutExt246 = 240, In]> = unsafe { body_dm.reshape() };
        snake_into_out246::<R, In, 240, 12, 1>(
            device,
            b_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            6,
        );

        let mut col14_ext: OutDm<bf16, R, m![OutGroups30, OutExt246 = 14, In]> = DmTensor::new();
        for g in 0..OutGroups30::SIZE {
            device
                .main
                .begin(act_dm.view().tile::<m![OutExt246], 14, m![OutExt246 = 14 # 246, In]>(g * Out8::SIZE))
                .fetch::<m![OutExt246 = 14, In / 16], m![In % 16]>()
                .collect::<m![OutExt246 = 14, In / 16], m![In % 16]>()
                .commit_trim::<m![In % 16]>()
                .commit_view(col14_ext.view_mut().tile::<m![OutGroups30], 1, m![OutGroups30 = 1 #{!} 30, OutExt246 = 14, In]>(g));
        }
        drop(act_dm);
        let col14: OutDm<bf16, R, m![OutGroups30, Win14, In]> = unsafe { col14_ext.reshape() };

        let out_dm: OutDm<bf16, R, m![OutGroups30, Out8]> = device
            .main
            .begin(col14.view())
            .fetch::<m![OutGroups30, Win14, In / 16], m![In % 16]>()
            .collect::<m![OutGroups30, Win14, In / 16], m![In % 16 # 16]>()
            .contract_outer::<m![OutGroups30, Win14, In / 16], m![In % 16 # 16], _, _, _>(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![OutGroups30]>()
            .contract_lane::<m![OutGroups30], m![Out8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_clip(ClipBinaryOpF32::Max, -1.0f32)
            .vector_clip(ClipBinaryOpF32::Min, 1.0f32)
            .vector_final()
            .cast::<bf16, m![Out8 # 16]>()
            .commit_trim::<m![Out8]>()
            .commit();
        drop(col14);

        let out_240: OutDm<bf16, R, m![OutRow240]> = unsafe { out_dm.reshape() };
        out_240.view().to_hbm_view(
            &mut device.tdma,
            tile1_sym!(mut out_hbm.view_mut(), Waves<R>, wave, { Cl<1> }, { Symbol<OutSlices<R, 1>> }, OutRow240),
        );
    }
    unsafe { out_hbm.reshape() }
}
