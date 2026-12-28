//! Reusable 8-PE strided 2D convolution leaf kernels and zero-cost 64-byte-packet VISA helpers
//! for audio-encoder frontends (`p3` + `conv2d1` + 4-time-parallel `conv2d2`/`conv2d3`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::parallel::Chip;

pub use conv1::{load_p3_and_conv1_weights, run_conv2d1_v6};
pub use conv2::run_conv2d2_v6;
pub use conv3::run_conv2d3_v6;
pub(crate) use visa::{
    add_vrf_bf16, commit_gelu2x_bf16, commit_gelu2x_body, commit_gelu2x_f32, contract_tail,
    fetch_vrf_f32, fill_packet_trf,
};

#[macro_use]
mod conv_t4;
pub mod conv1;
pub mod conv2;
pub mod conv3;

axes![
    Mel = 128,
    Mel102 = 102,
    Mel100 = 100,
    Pair2 = 2,
    TimeTap = 2,
    FreqPair = 2,
    T50 = 50,
    T51 = 51,
    T64 = 64,
    Pairs32 = 32,
    T40 = 40,
    Pairs20 = 20,
    T16 = 16,
    Chunk8 = 8,
    Chunk4 = 4,
    Tap3 = 3,
    Tap9 = 9,
    Freq64 = 64,
    Freq32 = 32,
    Freq16 = 16,
    Patch16 = 16,
    ConvIn = 512,
    ConvCh = 512,
    FlatIn = 4608,
    Row32 = 32,
    Row64 = 64,
    Row128 = 128,
    Flat = 8192,
    Phases16 = 16
];

/// Stored (unpadded) channel count in Qwen3-ASR's `conv2d1`/`conv2d2`/`conv2d3` weights (`480`,
/// zero-padded to `ConvCh = 512` for 64-byte-aligned systolic contractions).
pub const STORED_CH: usize = 480;

const _: () = assert!(FlatIn::SIZE == Tap9::SIZE * ConvIn::SIZE);
const _: () = assert!(Flat::SIZE == Freq16::SIZE * ConvCh::SIZE);
const _: () = assert!(Mel100::SIZE == T50::SIZE * Pair2::SIZE);
const _: () = assert!(Mel102::SIZE == T51::SIZE * Pair2::SIZE);
const _: () = assert!(T64::SIZE == Pairs32::SIZE * TimeTap::SIZE);
const _: () = assert!(T40::SIZE == Pairs20::SIZE * TimeTap::SIZE);
const _: () = assert!(Row128::SIZE == Chunk4::SIZE * Freq32::SIZE);
const _: () = assert!(Row64::SIZE == Chunk4::SIZE * Freq16::SIZE);

/// Number of 8-chunk groups (`C / 8`) for an 8-chunk-aligned frontend batch axis `C`.
#[derive(Clone, Debug)]
pub struct ChunkGroups8<C>(PhantomData<C>);

impl<C: AxisName> AxisName for ChunkGroups8<C> {
    const NAME: Ident = Ident::new("ChunkGroups8");
    const SIZE: usize = {
        assert!(C::SIZE.is_multiple_of(8));
        C::SIZE / 8
    };
}

pub(crate) type CG8<C> = Symbol<ChunkGroups8<C>>;

/// 4-time-parallel (`T4 x O2 x K32`) packed `3x3` stride-2 convolution weights and undivided bias.
#[derive(DeviceSend)]
pub struct PackedConv2dT4 {
    pub weight: HbmTensor<bf16, Chip, m![ConvCh / 256, FlatIn / 144, ConvCh % 256, FlatIn % 144]>,
    pub bias: HbmTensor<f32, Chip, m![ConvCh]>,
}

pub(crate) type C2Cl = m![Chunk8 / 4];
pub(crate) type C2Sl = m![Pairs32 = 4, ConvCh / 256, FlatIn / 144];
pub(crate) type C2HalfKept = m![Pairs32 = 4, ConvCh / 256, ConvCh % 256 / 64, Row64 / 8];
pub(crate) type C2HalfFolded = m![ConvCh % 256 / 64, ConvCh % 64 / 8, Row64 / 8, ConvCh % 8];
pub type C2WeightDm = DmTensor<bf16, Chip, C2Cl, C2Sl, m![ConvCh % 256, FlatIn % 144]>;
pub(crate) type C2HalfBiasVrf =
    VrfTensor<f32, Chip, C2Cl, C2HalfKept, m![ConvCh % 64 / 8, ConvCh % 8]>;
pub(crate) type C2HalfReg = TrfTensor<
    bf16,
    Chip,
    C2Cl,
    C2Sl,
    m![Row64 % 8],
    m![FlatIn % 144 / 4, Row64 / 32, Row64 % 32 / 8, FlatIn % 4],
>;

pub(crate) type C3Sl = m![Pairs20 = 4, ConvCh / 256, FlatIn / 144];
pub(crate) type C3Kept = m![Pairs20 = 4, ConvCh / 256, ConvCh % 256 / 64, Row64 / 8];
pub(crate) type C3Folded = m![ConvCh % 256 / 64, ConvCh % 64 / 8, Row64 / 8, ConvCh % 8];
pub type C3WeightDm = DmTensor<bf16, Chip, C2Cl, C3Sl, m![ConvCh % 256, FlatIn % 144]>;
pub(crate) type C3BiasVrf = VrfTensor<f32, Chip, C2Cl, C3Kept, m![ConvCh % 64 / 8, ConvCh % 8]>;
pub(crate) type C3Reg = TrfTensor<
    bf16,
    Chip,
    C2Cl,
    C3Sl,
    m![Row64 % 8],
    m![FlatIn % 144 / 4, Row64 / 32, Row64 % 32 / 8, FlatIn % 4],
>;

#[allow(clippy::arbitrary_source_item_ordering)]
mod visa {
    /// Fill a 64-byte-packet `TrfTensor` on `device.sub` for `Contraction::packets(..., 4)`.
    macro_rules! fill_packet_trf {
    ($device:expr, $view:expr, $row:ident, $in_ax:ident, $ks:literal) => {
        $device
            .sub
            .begin($view)
            .fetch::<m![$row % 8, $in_ax % $ks / 4, $row / 32], m![$row % 32 / 8, $in_ax % 4]>()
            .collect::<m![$row % 8, $in_ax % $ks / 4, $row / 32], m![$row % 32 / 8, $in_ax % 4]>()
            .to_trf()
    };
}

    /// Run a 64-byte-packet `Contraction` -> `InterSliceReduceOpF32::Add` -> optional VRF bias add ->
    /// `Rounded::tail` BF16 commit to DM.
    macro_rules! contract_tail {
    (
        $device:expr,
        $slab:expr,
        $reg:expr,
        $dst:expr,
        in_ax = $in_ax:ident,
        out_ax = $out_ax:ident,
        row = $row:ident,
        ns = $ns:literal,
        ks = $ks:literal,
        nr = $nr:literal,
        folded = $folded:ty,
        kept = $kept:ty
        $(, bias = $offsets:expr)? $(,)?
    ) => {{
        let sums = $crate::ops::linear::kernel::Contraction::<$in_ax, $out_ax>::packets::<
            m![$out_ax % $ns / 8],
            m![$in_ax % $ks / 4],
            m![$out_ax % 8],
            m![$row / 8],
            $folded,
            m![$row % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >($device, $slab, $reg)
        .vector_init()
        .vector_inter_slice_reduce::<$kept, m![$out_ax % $nr / 8, $out_ax % 8]>(
            InterSliceReduceOpF32::Add,
        )
        $(
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, $offsets)
        )?
        .vector_final();
        $crate::ops::linear::kernel::Rounded::tail::<
            _,
            _,
            _,
            _,
            m![$row % 8],
            m![$out_ax % $nr / 4, $row % 8],
            m![$out_ax % 4],
            _,
            _,
        >(sums, $dst);
    }};
}

    /// Exact `Gelu2x` (`x * (1 + erf(x / sqrt(2)))`) epilogue from BF16 or FP32 DM to BF16 DM.
    macro_rules! commit_gelu2x_body {
    ($chain:expr, $dst:expr, $collect_time:ty, $narrow_time:ty, $ax:ident) => {
        $chain
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<$narrow_time, m![$ax % 4]>()
            .vector_stash()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                core::f32::consts::FRAC_1_SQRT_2,
            )
            .vector_fp_unary(FpUnaryOp::Erf)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<$collect_time, m![$ax % 8]>()
            .vector_final()
            .cast::<bf16, m![$ax % 8 # 16]>()
            .commit_trim::<m![$ax % 8]>()
            .commit_view($dst)
    };
}

    /// Exact `Gelu2x` epilogue from BF16 DM to BF16 DM on `device.main`.
    macro_rules! commit_gelu2x_bf16 {
        (
        $device:expr,
        $src:expr,
        $dst:expr,
        fetch = $fetch_time:ty,
        collect = $collect_time:ty,
        narrow = $narrow_time:ty,
        ax = $ax:ident $(,)?
    ) => {
            $crate::ops::convolution::asr_conv::commit_gelu2x_body!(
                $device
                    .main
                    .begin($src)
                    .fetch::<$fetch_time, m![$ax % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<$collect_time, m![$ax % 8]>(),
                $dst,
                $collect_time,
                $narrow_time,
                $ax
            )
        };
    }

    /// Exact `Gelu2x` epilogue from FP32 DM to BF16 DM on `device.main`.
    macro_rules! commit_gelu2x_f32 {
        (
        $device:expr,
        $src:expr,
        $dst:expr,
        collect = $collect_time:ty,
        narrow = $narrow_time:ty,
        ax = $ax:ident $(,)?
    ) => {
            $crate::ops::convolution::asr_conv::commit_gelu2x_body!(
                $device
                    .main
                    .begin($src)
                    .fetch::<$collect_time, m![$ax % 8]>()
                    .collect::<$collect_time, m![$ax % 8]>(),
                $dst,
                $collect_time,
                $narrow_time,
                $ax
            )
        };
    }

    /// Fetch BF16 DM tensor to FP32 VRF on `device.sub`.
    macro_rules! fetch_vrf_f32 {
        (
        $device:expr,
        $src:expr,
        fetch = $fetch_time:ty,
        collect = $collect_time:ty,
        ax = $ax:ident $(,)?
    ) => {
            $device
                .sub
                .begin($src)
                .fetch::<$fetch_time, m![$ax % 16]>()
                .fetch_cast::<f32>()
                .collect::<$collect_time, m![$ax % 8]>()
                .to_vrf()
        };
    }

    /// Add FP32 VRF tensor to BF16 DM tensor on `device.main` and commit rounded BF16 to DM.
    macro_rules! add_vrf_bf16 {
    (
        $device:expr,
        $src:expr,
        $vrf:expr,
        $dst:expr,
        fetch = $fetch_time:ty,
        collect = $collect_time:ty,
        ax = $ax:ident $(,)?
    ) => {
        $device
            .main
            .begin($src)
            .fetch::<$fetch_time, m![$ax % 16]>()
            .fetch_cast::<f32>()
            .collect::<$collect_time, m![$ax % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, $vrf)
            .vector_final()
            .cast::<bf16, m![$ax % 8 # 16]>()
            .commit_trim::<m![$ax % 8]>()
            .commit_view($dst)
    };
}

    pub(crate) use {
        add_vrf_bf16, commit_gelu2x_bf16, commit_gelu2x_body, commit_gelu2x_f32, contract_tail,
        fetch_vrf_f32, fill_packet_trf,
    };
}

/// Pack a `[480, 480, 3, 3]` stride-2 conv2d checkpoint layer into `[ConvCh/256, FlatIn/144, 256, 144]`.
pub fn pack_conv2d_t4(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    weight_scale: f32,
) -> Result<PackedConv2dT4, LoadError> {
    let w = cx.field("weight", "weight", |cx| {
        cx.floats(from, &[STORED_CH, STORED_CH, 3, 3])
    })?;
    let b = cx.field("bias", "bias", |cx| cx.floats(from, &[STORED_CH]))?;

    let mut packed = Vec::with_capacity(ConvCh::SIZE * FlatIn::SIZE);
    for ob in 0..2 {
        for ip in 0..32 {
            for ow in 0..256 {
                let out_ch = ob * 256 + ow;
                for kt in 0..3 {
                    for kf in 0..3 {
                        for ic in 0..16 {
                            let in_ch = ip * 16 + ic;
                            let val = if out_ch < STORED_CH && in_ch < STORED_CH {
                                w[((out_ch * STORED_CH + in_ch) * 3 + kf) * 3 + kt] * weight_scale
                            } else {
                                0.0
                            };
                            packed.push(bf16::from_f32(val));
                        }
                    }
                }
            }
        }
    }

    // Full undivided bias: applied post-`inter_slice_reduce` (`VeOrder::InterFirst`) on kept slices.
    let mut bias = vec![0.0_f32; ConvCh::SIZE];
    bias[..STORED_CH].copy_from_slice(&b[..STORED_CH]);

    type WeightHost = HostTensor<bf16, m![ConvCh / 256, FlatIn / 144, ConvCh % 256, FlatIn % 144]>;
    Ok(PackedConv2dT4 {
        weight: cx.field("w", "", |cx| {
            HbmTensor::load(cx, WeightHost::from_vec(packed))
        })?,
        bias: cx.field("b", "", |cx| {
            HbmTensor::load(cx, HostTensor::<f32, m![ConvCh]>::from_vec(bias))
        })?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![
        TestChunks8 = 8,
        TestChunks16 = 16,
        TestChunks32 = 32,
        TestChunks64 = 64
    ];

    #[test]
    fn conv_axis_and_chunk_group_invariants() {
        assert_eq!(FlatIn::SIZE, Tap9::SIZE * ConvIn::SIZE);
        assert_eq!(Flat::SIZE, Freq16::SIZE * ConvCh::SIZE);
        assert_eq!(Mel100::SIZE, T50::SIZE * Pair2::SIZE);
        assert_eq!(Mel102::SIZE, T51::SIZE * Pair2::SIZE);
        assert_eq!(T64::SIZE, Pairs32::SIZE * TimeTap::SIZE);
        assert_eq!(T40::SIZE, Pairs20::SIZE * TimeTap::SIZE);
        assert_eq!(Row128::SIZE, Chunk4::SIZE * Freq32::SIZE);
        assert_eq!(Row64::SIZE, Chunk4::SIZE * Freq16::SIZE);
        assert!(STORED_CH < ConvCh::SIZE);

        assert_eq!(ChunkGroups8::<TestChunks8>::SIZE, 1);
        assert_eq!(ChunkGroups8::<TestChunks16>::SIZE, 2);
        assert_eq!(ChunkGroups8::<TestChunks32>::SIZE, 4);
        assert_eq!(ChunkGroups8::<TestChunks64>::SIZE, 8);
    }
}
