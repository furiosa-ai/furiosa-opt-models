//! In-DM SnakeBeta activation helpers and framed 4-PE padding/pre-snaking routines.

use furiosa_opt_std::prelude::*;

use crate::ops::pointwise::snake::Periodic;
use crate::specialize::SLICES;
use crate::tensor::parallel::Chip;

use super::{Chunks, Dm, Ext7, FramedSlice, InPart, OutExt246, OutSl, Pad8, PartIn, Vrf};

pub(super) const SNAKE_INTEGER: u32 = 10;
pub(super) const SNAKE_DROPPED: u32 = SNAKE_INTEGER + 1;

macro_rules! load_snake_params {
    ($dev:expr, $snake:expr, $cl:expr, $sl:ty, $part_in:ty, $in:ident) => {{
        let load_param = |dev: &mut Device, v: &HbmTensor<f32, Chip, m![$in]>| {
            let dm: Dm<f32, $cl, $sl, $part_in> = v.to_dm(&mut dev.tdma);
            dev.sub
                .begin(dm.view())
                .fetch::<m![{ $part_in } / 8], m![$in % 8]>()
                .collect::<m![{ $part_in } / 8], m![$in % 8]>()
                .to_vrf::<$part_in>()
        };
        (
            load_param($dev, &($snake).frequency),
            load_param($dev, &($snake).scale),
            load_param($dev, &($snake).weight),
        )
    }};
}

macro_rules! snake_turns_pass {
    ($dev:expr, $in_view:expr, $freq:expr, $cl:expr, $sl:ty, $rows_dim:ty, $part_in:ty, $in:ident) => {{
        let turns: Dm<i32, $cl, $sl, m![{ $rows_dim }, { $part_in }]> = $dev
            .main
            .begin($in_view)
            .fetch::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ $rows_dim }, { $part_in } / 8, $in % 8 / 4 % 2], m![$in % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $freq)
            .vector_widen_concat::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .vector_fp_to_fxp(crate::ops::convolution::causal::snake::SNAKE_INTEGER)
            .vector_final()
            .commit_trim::<m![$in % 8]>()
            .commit();
        turns
    }};
}

macro_rules! snake_cos_add_commit {
    (@drop $drop_x:ident, $dev:expr, $x_view:expr, $turns_view:expr, $dst_view:expr, $scale:expr, $wp:expr, $cl:expr, $sl:ty, $rows_dim:ty, $part_in:ty, $in:ident) => {
        snake_cos_add_commit!(@go $dev, $x_view, { drop($drop_x); }, $turns_view, $dst_view, $scale, $wp, $cl, $sl, $rows_dim, $part_in, $in)
    };
    ($dev:expr, $x_view:expr, $turns_view:expr, $dst_view:expr, $scale:expr, $wp:expr, $cl:expr, $sl:ty, $rows_dim:ty, $part_in:ty, $in:ident) => {
        snake_cos_add_commit!(@go $dev, $x_view, {}, $turns_view, $dst_view, $scale, $wp, $cl, $sl, $rows_dim, $part_in, $in)
    };
    (@go $dev:expr, $x_view:expr, { $($after_vrf:tt)* }, $turns_view:expr, $dst_view:expr, $scale:expr, $wp:expr, $cl:expr, $sl:ty, $rows_dim:ty, $part_in:ty, $in:ident) => {{
        let x_vrf: Vrf<f32, $cl, $sl, m![{ $rows_dim }, { $part_in }]> = $dev
            .sub
            .begin($x_view)
            .fetch::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .to_vrf();
        $($after_vrf)*
        $dev.main
            .begin($turns_view)
            .fetch::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .collect::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::LeftShift, crate::ops::convolution::causal::snake::SNAKE_DROPPED as i32)
            .vector_fxp(FxpBinaryOp::LogicRightShift, crate::ops::convolution::causal::snake::SNAKE_DROPPED as i32)
            .vector_fxp_to_fp(crate::ops::convolution::causal::snake::SNAKE_INTEGER)
            .vector_narrow_split::<m![{ $rows_dim }, { $part_in } / 8, $in % 8 / 4 % 2], m![$in % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), core::f32::consts::TAU)
            .vector_fp_unary(FpUnaryOp::Cos)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), $wp)
            .vector_fp_binary(FpBinaryOp::AddF, $scale)
            .vector_widen_concat::<m![{ $rows_dim }, { $part_in } / 8], m![$in % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
            .vector_final()
            .cast::<bf16, m![$in % 8 # 16]>()
            .commit_trim::<m![$in % 8]>()
            .commit_view($dst_view);
    }};
}

macro_rules! snake_pass2_loop {
    ($dev:expr, $input:expr, $turns:expr, $act_dm:expr, $offset:expr, $scale:expr, $wp:expr, $ext:ty, $n:ident, $c:ident, $cl:ident, $sl:ty, $part_in:ty, $in:ident) => {
        const { assert!($n.is_multiple_of($c)) };
        for ci in 0..($n / $c) {
            snake_cos_add_commit!(
                $dev,
                $input.view().tile::<m![{ $ext } = { $n }], $c, m![{ $ext } = { $c } # { $n }, { $part_in }]>(ci * $c),
                $turns.view().tile::<m![{ $ext } = { $n }], $c, m![{ $ext } = { $c } # { $n }, { $part_in }]>(ci * $c),
                $act_dm.view_mut().tile::<$ext, $c, m![{ $ext } = { $c } #{!} ({ $ext }), { $part_in }]>($offset + ci * $c),
                $scale, $wp, $cl, $sl, m![{ $ext } = { $c }], $part_in, $in
            );
        }
    };
}

macro_rules! load_framed_snake_ext {
    (@base $act_dm:ident, $dev:expr, $in_buf:expr, $tile:ident, $at:expr, $pad:expr, $h:expr, $rw:expr, $fr:ident, $in:ident, $out:ident, $freq:expr, $scale:expr, $wp:expr) => {
        load_framed_snake_ext!(
            $act_dm, $dev, $in_buf, $tile, $at, $pad, $h, $rw, $fr, $in,
            InPart<$in>, PartIn<$in>, Slices<$in, $out, $tile>, Rows<$in, $out, $tile>, Row<$in, $out, $tile>, RowGroup<$in, $out, $tile>,
            $freq, $scale, $wp
        );
    };
    (@t7 $act_dm:ident, $dev:expr, $in_buf:expr, $tile:ident, $at:expr, $pad:expr, $h:expr, $rw:expr, $fr:ident, $in:ident, $out:ident, $freq:expr, $scale:expr, $wp:expr) => {
        load_framed_snake_ext!(
            $act_dm, $dev, $in_buf, $tile, $at, $pad, $h, $rw, $fr, $in,
            InPart7<$in>, PartIn7<$in>, Slices7<$in, $out, $tile>, Rows7<$in, $out, $tile>, Row7<$in, $out, $tile>, RowGroup7<$in, $out, $tile>,
            $freq, $scale, $wp
        );
    };
    (
        $act_dm:ident, $dev:expr, $in_buf:expr, $tile:ident, $at:expr, $pad:expr, $h:expr, $rw:expr,
        $fr:ident, $in:ident, $part_ty:ty, $part_in:ty, $sl:ty, $rows:ty, $row:ty, $rg:ty,
        $freq:expr, $scale:expr, $wp:expr
    ) => {
        let halo_tile = $tile::slice_framed($in_buf, $pad - $h + $at * $tile::SIZE);
        let h_ext: Dm<bf16, 1, $sl, m![{ Ext7<$h, $rw> } = { $h }, { $part_in }]> =
            if const { $h == $rw } {
                let dm: Dm<bf16, 1, $sl, m![{ $row }, { $part_in }]> = halo_tile.to_dm(&mut $dev.tdma);
                unsafe { dm.reshape() }
            } else {
                let dm: Dm<bf16, 1, $sl, m![$tile % ({ $rows }) = { $h }, { $part_in }]> = halo_tile
                    .tile::<$row, $h, m![$tile / ({ $rows }) # ({ Symbol<DivAxis<$fr, $rg>> }), $tile % ({ $rows }) = { $h } # ({ $rows }), $in]>(0)
                    .to_dm(&mut $dev.tdma);
                unsafe { dm.reshape() }
            };

        let body_dm: Dm<bf16, 1, $sl, m![{ $row }, { $part_in }]> =
            $tile::slice_framed($in_buf, $pad + $at * $tile::SIZE).to_dm(&mut $dev.tdma);
        let mut $act_dm: Dm<bf16, 1, $sl, m![{ Ext7<$h, $rw> }, { $part_in }]> = DmTensor::new();

        snake_into_ext::<$in, $part_ty, $sl, $h, $rw, $h, 1>($dev, h_ext, $freq, $scale, $wp, &mut $act_dm, 0);
        let b_ext: Dm<bf16, 1, $sl, m![{ Ext7<$h, $rw> } = { $rw }, { $part_in }]> = unsafe { body_dm.reshape() };
        snake_into_ext::<$in, $part_ty, $sl, $h, $rw, $rw, 1>($dev, b_ext, $freq, $scale, $wp, &mut $act_dm, $h);
    };
}

/// Zeroes `Pad` rows starting at row `start` of a framed 4-PE HBM buffer `[FR, C]`.
pub fn zero_lead_at_pe4<FR: AxisName, Pad: FramedSlice, C: AxisName>(
    device: &mut Device,
    buf: &mut HbmTensor<bf16, Chip, m![FR, C]>,
    start: usize,
) {
    const {
        assert!(
            Pad::SIZE.is_multiple_of(2)
                && Pad::SIZE / 2 <= SLICES
                && FR::SIZE.is_multiple_of(Pad::SIZE)
        );
    }
    let mut zeros: Dm<bf16, 1, m![Pad / 2 # 256], m![Pad % 2, C]> = DmTensor::new();
    zeros
        .view_mut()
        .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    zeros
        .view()
        .to_hbm_view(&mut device.tdma, Pad::slice_framed_mut(buf, start));
}

/// Applies `SnakeBeta` once to `[R0, C]` and writes `[PAD..PAD+R0]` into `dst` with trailing 8 pad
/// rows zeroed.
pub fn frame_snake_input_pe4<
    R0: AxisName,
    FR0: AxisName,
    CopyTile: FramedSlice,
    RowStep: AxisName,
    C: AxisName,
    const PAD: usize,
    const CRW: usize,
>(
    device: &mut Device,
    snake: &Periodic<C, Chip>,
    src: &HbmTensor<bf16, Chip, m![R0, C]>,
    dst: &mut HbmTensor<bf16, Chip, m![FR0, C]>,
) {
    const {
        assert!(R0::SIZE.is_multiple_of(CopyTile::SIZE) && FR0::SIZE == R0::SIZE + PAD);
        assert!(PAD >= Pad8::SIZE && FR0::SIZE.is_multiple_of(Pad8::SIZE));
        assert!(
            RowStep::SIZE == CRW && CopyTile::SIZE == 8 * CRW && C::SIZE / InPart::<C>::SIZE == 32
        );
    }
    type Sl<CopyTile, RowStep, C> = m![[CopyTile / RowStep, { Chunks<C> }] # 256];
    type RowDm<CopyTile, RowStep, C> =
        Dm<bf16, 1, Sl<CopyTile, RowStep, C>, m![CopyTile % RowStep, { PartIn<C> }]>;

    zero_lead_at_pe4::<FR0, Pad8, C>(device, dst, PAD - Pad8::SIZE);
    let (frequency, scale, weight_p) =
        load_snake_params!(device, snake, 1, Sl<CopyTile, RowStep, C>, PartIn<C>, C);

    for at in 0..(R0::SIZE / CopyTile::SIZE) {
        let dm: RowDm<CopyTile, RowStep, C> =
            CopyTile::slice_framed(src, at * CopyTile::SIZE).to_dm(&mut device.tdma);
        let in_ext: Dm<
            bf16,
            1,
            Sl<CopyTile, RowStep, C>,
            m![{ Ext7<0, CRW> } = { CRW }, { PartIn<C> }],
        > = unsafe { dm.reshape() };
        let mut act_dm: Dm<bf16, 1, Sl<CopyTile, RowStep, C>, m![{ Ext7<0, CRW> }, { PartIn<C> }]> =
            DmTensor::new();
        snake_into_ext::<C, InPart<C>, Sl<CopyTile, RowStep, C>, 0, CRW, CRW, 1>(
            device,
            in_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let out_dm: RowDm<CopyTile, RowStep, C> = unsafe { act_dm.reshape() };
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            CopyTile::slice_framed_mut(dst, PAD + at * CopyTile::SIZE),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn snake_into_ext<
    In: AxisName,
    P: AxisName,
    Sl: M,
    const H: usize,
    const RW: usize,
    const N: usize,
    const CL: usize,
>(
    device: &mut Device,
    input: Dm<bf16, CL, Sl, m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })]>,
    frequency: &Vrf<f32, CL, Sl, m![In % ({ Symbol<P> })]>,
    scale: &Vrf<f32, CL, Sl, m![In % ({ Symbol<P> })]>,
    weight_p: &Vrf<f32, CL, Sl, m![In % ({ Symbol<P> })]>,
    act_dm: &mut Dm<bf16, CL, Sl, m![{ Ext7<H, RW> }, In % ({ Symbol<P> })]>,
    offset: usize,
) {
    let turns = snake_turns_pass!(
        device,
        input.view(),
        frequency,
        CL,
        Sl,
        m![{ Ext7<H, RW> } = { N }],
        m![In % ({ Symbol<P> })],
        In
    );
    macro_rules! pass2 {
        ($c:literal) => {
            snake_pass2_chunked::<In, P, Sl, H, RW, N, $c, CL>(
                device, input, turns, scale, weight_p, act_dm, offset,
            )
        };
    }
    if const { N <= 20 } {
        snake_cos_add_commit!(
            @drop input,
            device, input.view(), turns.view(),
            act_dm.view_mut().tile::<Ext7<H, RW>, N, m![{ Ext7<H, RW> } = { N } #{!} ({ Ext7<H, RW> }), In % ({ Symbol<P> })]>(offset),
            scale, weight_p, CL, Sl, m![{ Ext7<H, RW> } = { N }], m![In % ({ Symbol<P> })], In
        );
        drop(turns);
    } else if const { N.is_multiple_of(20) } {
        pass2!(20);
    } else if const { N.is_multiple_of(16) } {
        pass2!(16);
    } else if const { N.is_multiple_of(15) } {
        pass2!(15);
    } else if const { N.is_multiple_of(12) } {
        pass2!(12);
    } else {
        pass2!(10);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn snake_into_out246<
    R: AxisName,
    In: AxisName,
    const N: usize,
    const C: usize,
    const CL: usize,
>(
    device: &mut Device,
    input: Dm<bf16, CL, OutSl<R, CL>, m![OutExt246 = { N }, In]>,
    frequency: &Vrf<f32, CL, OutSl<R, CL>, m![In]>,
    scale: &Vrf<f32, CL, OutSl<R, CL>, m![In]>,
    weight_p: &Vrf<f32, CL, OutSl<R, CL>, m![In]>,
    act_dm: &mut Dm<bf16, CL, OutSl<R, CL>, m![OutExt246, In]>,
    offset: usize,
) {
    let turns = snake_turns_pass!(device, input.view(), frequency, CL, OutSl<R, CL>, m![OutExt246 = { N }], m![In], In);
    snake_pass2_loop!(device, input, turns, act_dm, offset, scale, weight_p, m![OutExt246], N, C, CL, OutSl<R, CL>, m![In], In);
}

#[allow(clippy::too_many_arguments)]
fn snake_pass2_chunked<
    In: AxisName,
    P: AxisName,
    Sl: M,
    const H: usize,
    const RW: usize,
    const N: usize,
    const C: usize,
    const CL: usize,
>(
    device: &mut Device,
    input: Dm<bf16, CL, Sl, m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })]>,
    turns: Dm<i32, CL, Sl, m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })]>,
    scale: &Vrf<f32, CL, Sl, m![In % ({ Symbol<P> })]>,
    weight_p: &Vrf<f32, CL, Sl, m![In % ({ Symbol<P> })]>,
    act_dm: &mut Dm<bf16, CL, Sl, m![{ Ext7<H, RW> }, In % ({ Symbol<P> })]>,
    offset: usize,
) {
    snake_pass2_loop!(device, input, turns, act_dm, offset, scale, weight_p, Ext7<H, RW>, N, C, CL, Sl, m![In % ({ Symbol<P> })], In);
    drop(input);
    drop(turns);
}
