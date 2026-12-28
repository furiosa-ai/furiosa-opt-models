//! Causal 1D dense convolutions over time-major BF16 signals `[R, In] -> [R, Out]`:
//! - Weights are pre-packed at load time into `[Tap, Out/OutBlock, In/InPart, Out%OutBlock, In%InPart]`
//!   so every slice loads one contiguous 18-24 KB burst from HBM instead of strided 96 B slices.
//! - Input channels use wide contiguous bursts (`InPart = min(In, 192)`), and outputs use wide
//!   `OutBlock = 96` or `64` aligned blocks.
//! - 4-PE half-chip framed helpers (`*_framed_pe4`) keep activations DM-resident across SnakeBeta,
//!   dilated 7-tap / 2-tap transposed convolutions, residual additions, and final waveform head.

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

pub use axes::*;
pub use dense::{
    CausalDense1, CausalDense1Gelu2x, CausalDense1Residual, CausalDense1SwiGlu, CausalLaunch,
    run_dense1_into_framed_pe4, run_dense1_res_from_framed_pe4,
};
pub use framed::{
    run_block1_transpose_presnaked_pe4, run_output_framed_pe4, run_snake_residual_into_framed_pe4,
    run_snake2_full_framed_pe4, run_snake2_split_framed_pe4, run_snake7_framed_pe4,
    run_snake7_full_framed_pe4,
};
pub use snake::{frame_snake_input_pe4, zero_lead_at_pe4};
pub use weights::{
    CausalConv, CausalConv2Full, CausalConv7, CausalConv7Full, OutputConv7, PackedWeight,
};

/// Slices a `Self::SIZE`-row window out of an HBM buffer `[FR, C]` at row `start`.
pub trait FramedSlice: AxisName {
    fn slice_framed<'a, FR: AxisName, C: AxisName>(
        buf: &'a HbmTensor<bf16, Chip, m![FR, C]>,
        start: usize,
    ) -> HbmTensorView<'a, bf16, Chip, m![Self # FR, C]>;

    fn slice_framed_mut<'a, FR: AxisName, C: AxisName>(
        buf: &'a mut HbmTensor<bf16, Chip, m![FR, C]>,
        start: usize,
    ) -> HbmTensorViewMut<'a, bf16, Chip, m![Self #{!} FR, C]>;

    fn slice_framed_phase_mut<'a, FR: AxisName, C: AxisName>(
        buf: &'a mut HbmTensor<bf16, Chip, m![FR, Four, C]>,
        start: usize,
        q: usize,
    ) -> HbmTensorViewMut<'a, bf16, Chip, m![Self #{!} FR, Four = 1 #{!} 4, C]>;
}

/// Implements [`FramedSlice`] for tile axes with compile-time literal sizes.
#[macro_export]
macro_rules! impl_framed_slice {
    ($($ty:ty => $n:literal),* $(,)?) => {
        $(
            impl $crate::ops::convolution::causal::FramedSlice for $ty {
                fn slice_framed<'a, FR: furiosa_opt_std::prelude::AxisName, C: furiosa_opt_std::prelude::AxisName>(
                    buf: &'a furiosa_opt_std::prelude::HbmTensor<furiosa_opt_std::prelude::bf16, $crate::tensor::parallel::Chip, furiosa_opt_std::prelude::m![FR, C]>,
                    start: usize,
                ) -> furiosa_opt_std::prelude::HbmTensorView<'a, furiosa_opt_std::prelude::bf16, $crate::tensor::parallel::Chip, furiosa_opt_std::prelude::m![Self # FR, C]> {
                    use furiosa_opt_std::prelude::{AxisName, m};
                    const { assert!(<$ty as AxisName>::SIZE == $n) };
                    unsafe { buf.view().tile::<m![FR], $n, m![FR = $n # FR, C]>(start).reshape() }
                }
                fn slice_framed_mut<'a, FR: furiosa_opt_std::prelude::AxisName, C: furiosa_opt_std::prelude::AxisName>(
                    buf: &'a mut furiosa_opt_std::prelude::HbmTensor<furiosa_opt_std::prelude::bf16, $crate::tensor::parallel::Chip, furiosa_opt_std::prelude::m![FR, C]>,
                    start: usize,
                ) -> furiosa_opt_std::prelude::HbmTensorViewMut<'a, furiosa_opt_std::prelude::bf16, $crate::tensor::parallel::Chip, furiosa_opt_std::prelude::m![Self #{!} FR, C]> {
                    use furiosa_opt_std::prelude::{AxisName, m};
                    const { assert!(<$ty as AxisName>::SIZE == $n) };
                    unsafe { buf.view_mut().tile::<m![FR], $n, m![FR = $n #{!} FR, C]>(start).reshape() }
                }
                fn slice_framed_phase_mut<'a, FR: furiosa_opt_std::prelude::AxisName, C: furiosa_opt_std::prelude::AxisName>(
                    buf: &'a mut furiosa_opt_std::prelude::HbmTensor<furiosa_opt_std::prelude::bf16, $crate::tensor::parallel::Chip, furiosa_opt_std::prelude::m![FR, { furiosa_opt_std::prelude::Symbol<$crate::ops::convolution::causal::Four> }, C]>,
                    start: usize,
                    q: usize,
                ) -> furiosa_opt_std::prelude::HbmTensorViewMut<'a, furiosa_opt_std::prelude::bf16, $crate::tensor::parallel::Chip, furiosa_opt_std::prelude::m![Self #{!} FR, { furiosa_opt_std::prelude::Symbol<$crate::ops::convolution::causal::Four> } = 1 #{!} 4, C]> {
                    use furiosa_opt_std::prelude::{AxisName, Symbol, m};
                    use $crate::ops::convolution::causal::Four;
                    const { assert!(<$ty as AxisName>::SIZE == $n) };
                    unsafe {
                        buf.view_mut()
                            .tile::<m![FR], $n, m![FR = $n #{!} FR, { Symbol<Four> }, C]>(start)
                            .tile::<m![{ Symbol<Four> }], 1, m![FR = $n #{!} FR, { Symbol<Four> } = 1 #{!} 4, C]>(q)
                            .reshape()
                    }
                }
            }
        )*
    };
}

impl_framed_slice!(
    Pad8 => 8,
    Pad16 => 16,
    Pad32 => 32,
    Pad128 => 128,
    Pad160 => 160,
    Pad480 => 480,
    CopyTile24 => 24,
    CopyTile32 => 32,
);

// ---------------------------------------------------------------------------
// Internal DRY macros for identical RNGD DMA/TRF/VPU pipelines
// ---------------------------------------------------------------------------

macro_rules! tile_cl {
    ($v:expr, $at:expr, $r:ident, $t:ident, $cl:expr, $ch:ident) => {
        ($v).tile::<TileCnt<$r, $t, $cl>, 1, m![{ TileCnt<$r, $t, $cl> } = 1 # ({ TileCnt<$r, $t, $cl> }), { Cl<$cl> }, $t, $ch]>($at)
    };
    (mut $v:expr, $at:expr, $r:ident, $t:ident, $cl:expr, $ch:ident) => {
        ($v).tile::<TileCnt<$r, $t, $cl>, 1, m![{ TileCnt<$r, $t, $cl> } = 1 #{!} ({ TileCnt<$r, $t, $cl> }), { Cl<$cl> }, $t, $ch]>($at)
    };
}

macro_rules! tile1_sym {
    ($v:expr, $grp:ty, $idx:expr, $($rest:tt)+) => {
        ($v).tile::<$grp, 1, m![{ $grp } = 1 # ({ $grp }), $($rest)+]>($idx)
    };
    (mut $v:expr, $grp:ty, $idx:expr, $($rest:tt)+) => {
        ($v).tile::<$grp, 1, m![{ $grp } = 1 #{!} ({ $grp }), $($rest)+]>($idx)
    };
}

macro_rules! load_bias_vrf {
    (@base $dev:expr, $bias:expr, $cl:expr, $in:ident, $out:ident, $tile:ident) => {
        load_bias_vrf!($dev, $bias, $cl, Reduced<$in, $out, $tile>, Within<$in, $out>, Lanes<$in, $out>, $out)
    };
    (@t7 $dev:expr, $bias:expr, $cl:expr, $in:ident, $out:ident, $tile:ident) => {
        load_bias_vrf!($dev, $bias, $cl, Reduced7<$in, $out, $tile>, Within7<$in, $out>, Lanes7<$in, $out>, $out)
    };
    ($dev:expr, $bias:expr, $cl:expr, $red:ty, $within:ty, $lanes:ty, $out:ident) => {{
        let bias_dm: Dm<f32, $cl, $red, $within> = ($bias).to_dm(&mut $dev.tdma);
        let bias: Vrf<f32, $cl, $red, $within> = $dev
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ $lanes }], m![$out % 8]>()
            .collect::<m![{ $lanes }], m![$out % 8]>()
            .to_vrf();
        drop(bias_dm);
        bias
    }};
}

macro_rules! load_trf {
    ($dev:expr, $view:expr, $cl:expr, $sl:ty, $lanes:ty, $sub_k:ty, $in:ident, $out:ident $(, tap: $tap_ax:ident)?) => {{
        let reg: Trf<bf16, $cl, $sl, m![$out % 8], m![{ $lanes }, $($tap_ax,)? { $sub_k }, { FlitPad<$in> }]> = $dev
            .sub
            .begin($view)
            .fetch::<m![$out % 8, { $lanes }, $($tap_ax,)? { $sub_k }], FlitIn<$in>>()
            .collect::<m![$out % 8, { $lanes }, $($tap_ax,)? { $sub_k }], FlitPad<$in>>()
            .to_trf();
        reg
    }};
}

macro_rules! load_trf_1tap_hbm {
    ($dev:expr, $weight:expr, $cl:expr, $in:ident, $out:ident, $tap:ident, $tile:ident) => {{
        let w_dm: Dm<bf16, $cl, Slices<$in, $out, $tile>, m![{ Within<$in, $out> }, { PartIn<$in> }]> = ($weight)
            .view()
            .tile::<m![$tap], 1, m![$tap = 1 # $tap, { Blocks<$in, $out> }, { Chunks<$in> }, { Within<$in, $out> }, { PartIn<$in> }]>(0)
            .to_dm(&mut $dev.tdma);
        let reg = load_trf!($dev, w_dm.view(), $cl, Slices<$in, $out, $tile>, Lanes<$in, $out>, SubK<$in>, $in, $out);
        drop(w_dm);
        reg
    }};
}

macro_rules! load_trf_tap_dm {
    ($dev:expr, $weights_dm:expr, $tap_idx:expr, $cl:expr, $in:ident, $out:ident, $tap:ident, $tile:ident) => {
        load_trf!(
            $dev,
            ($weights_dm).view().tile::<m![$tap], 1, m![$tap = 1 # $tap, { Within<$in, $out> }, { PartIn<$in> }]>($tap_idx),
            $cl, Slices<$in, $out, $tile>, Lanes<$in, $out>, SubK<$in>, $in, $out
        )
    };
}

macro_rules! contract_reduce_bias {
    (@stem $dev:expr, $view:expr, $reg:expr, $time:ty, $row:ty, $lanes:ty, $in:ident, $out:ident) => {
        $dev.main
            .begin($view)
            .fetch::<$time, FlitIn<$in>>()
            .collect::<$time, FlitPad<$in>>()
            .contract_outer::<$time, FlitPad<$in>, _, _, _>($reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ $row }, { $lanes }]>()
            .contract_lane::<m![{ $row }, { $lanes }], m![$out % 8]>(LaneMode::Interleaved)
            .vector_init()
    };
    (@ve $dev:expr, $view:expr, $reg:expr, $bias:expr, $red:ty, $time:ty, $row:ty, $lanes:ty, $in:ident, $out:ident) => {
        contract_reduce_bias!(@stem $dev, $view, $reg, $time, $row, $lanes, $in, $out)
            .vector_inter_slice_reduce::<$red, m![{ $row }, { $lanes }]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, $bias)
            .vector_final()
    };
    (@base $dt:ident, $dev:expr, $view:expr, $reg:expr, $bias:expr, $cl:expr, $in:ident, $out:ident, $tile:ident) => {
        contract_reduce_bias!(
            $dt, $dev, $view, $reg, $bias, $cl,
            Reduced<$in, $out, $tile>, Time<$in, $out, $tile>, Row<$in, $out, $tile>, Lanes<$in, $out>, Within<$in, $out>, $in, $out
        )
    };
    (bf16, $dev:expr, $view:expr, $reg:expr, $bias:expr, $cl:expr, $red:ty, $time:ty, $row:ty, $lanes:ty, $within:ty, $in:ident, $out:ident) => {{
        let out: Dm<bf16, $cl, $red, m![{ $row }, { $within }]> = contract_reduce_bias!(@ve $dev, $view, $reg, $bias, $red, $time, $row, $lanes, $in, $out)
            .cast::<bf16, m![$out % 8 # 16]>()
            .commit_trim::<m![$out % 8]>()
            .commit();
        out
    }};
    (f32, $dev:expr, $view:expr, $reg:expr, $bias:expr, $cl:expr, $red:ty, $time:ty, $row:ty, $lanes:ty, $within:ty, $in:ident, $out:ident) => {{
        let out: Dm<f32, $cl, $red, m![{ $row }, { $within }]> = contract_reduce_bias!(@ve $dev, $view, $reg, $bias, $red, $time, $row, $lanes, $in, $out)
            .commit_trim::<m![$out % 8]>()
            .commit();
        out
    }};
}

macro_rules! contract_partial_f32 {
    (@base $dev:expr, $view:expr, $reg:expr, $cl:expr, $in:ident, $out:ident, $tile:ident) => {
        contract_partial_f32!(
            $dev, $view, $reg, $cl,
            Slices<$in, $out, $tile>, Time<$in, $out, $tile>, Row<$in, $out, $tile>, Lanes<$in, $out>, Within<$in, $out>, $in, $out
        )
    };
    ($dev:expr, $view:expr, $reg:expr, $cl:expr, $sl:ty, $time:ty, $row:ty, $lanes:ty, $within:ty, $in:ident, $out:ident) => {{
        let partial: Dm<f32, $cl, $sl, m![{ $row }, { $within }]> =
            contract_reduce_bias!(@stem $dev, $view, $reg, $time, $row, $lanes, $in, $out)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![$out % 8]>()
                .commit();
        partial
    }};
}

macro_rules! reduce_add_bias_bf16 {
    (@base $dev:expr, $acc:expr, $bias:expr, $cl:expr, $in:ident, $out:ident, $tile:ident) => {
        reduce_add_bias_bf16!($dev, $acc, $bias, $cl, Reduced<$in, $out, $tile>, Row<$in, $out, $tile>, Lanes<$in, $out>, Within<$in, $out>, $out)
    };
    ($dev:expr, $acc:expr, $bias:expr, $cl:expr, $red:ty, $row:ty, $lanes:ty, $within:ty, $out:ident) => {{
        let out: Dm<bf16, $cl, $red, m![{ $row }, { $within }]> = $dev
            .main
            .begin(($acc).view())
            .fetch::<m![{ $row }, { $lanes }], m![$out % 8]>()
            .collect::<m![{ $row }, { $lanes }], m![$out % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<$red, m![{ $row }, { $lanes }]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, $bias)
            .vector_final()
            .cast::<bf16, m![$out % 8 # 16]>()
            .commit_trim::<m![$out % 8]>()
            .commit();
        out
    }};
}

macro_rules! add_residual_vrf_chunked {
    ($dev:expr, $biased:expr, $res_dm:expr, $cl:expr, $in:ident, $out:ident, $tile:ident) => {{
        type RChk<In, Out, Tile> = Symbol<VrfChunk<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
        type RGrp<In, Out, Tile> = Symbol<VrfGroups<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
        type RShape<In, Out, Tile> = m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }];
        let biased_q: Dm<f32, $cl, Reduced<$in, $out, $tile>, RShape<$in, $out, $tile>> = unsafe { $biased.reshape() };
        let res_q: Dm<bf16, $cl, Reduced<$in, $out, $tile>, RShape<$in, $out, $tile>> = unsafe { $res_dm.reshape() };
        let mut out_q: Dm<bf16, $cl, Reduced<$in, $out, $tile>, RShape<$in, $out, $tile>> = DmTensor::new();
        for c in 0..VrfGroups::<RowGroup<$in, $out, $tile>, OutBlock<$in, $out>, 1024>::SIZE {
            let res_vrf: Vrf<f32, $cl, Reduced<$in, $out, $tile>, m![{ RChk<$in, $out, $tile> }, { Within<$in, $out> }]> = $dev
                .sub
                .begin(tile1_sym!(res_q.view(), RGrp<$in, $out, $tile>, c, { RChk<$in, $out, $tile> }, { Within<$in, $out> }))
                .fetch::<m![{ RChk<$in, $out, $tile> }, { Lanes<$in, $out> }], m![$out % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ RChk<$in, $out, $tile> }, { Lanes<$in, $out> }], m![$out % 8]>()
                .to_vrf();
            $dev.main
                .begin(tile1_sym!(biased_q.view(), RGrp<$in, $out, $tile>, c, { RChk<$in, $out, $tile> }, { Within<$in, $out> }))
                .fetch::<m![{ RChk<$in, $out, $tile> }, { Lanes<$in, $out> }], m![$out % 8]>()
                .collect::<m![{ RChk<$in, $out, $tile> }, { Lanes<$in, $out> }], m![$out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                .vector_final()
                .cast::<bf16, m![$out % 8 # 16]>()
                .commit_trim::<m![$out % 8]>()
                .commit_view(tile1_sym!(mut out_q.view_mut(), RGrp<$in, $out, $tile>, c, { RChk<$in, $out, $tile> }, { Within<$in, $out> }));
        }
        drop(biased_q);
        drop(res_q);
        let result: Dm<bf16, $cl, Reduced<$in, $out, $tile>, m![{ Row<$in, $out, $tile> }, { Within<$in, $out> }]> =
            unsafe { out_q.reshape() };
        result
    }};
}

mod axes;
mod dense;
#[macro_use]
mod snake;
mod framed;
mod weights;
