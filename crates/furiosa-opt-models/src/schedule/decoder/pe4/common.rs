//! Private 1-cluster (`m![1]`, 256-slice) aliases, weight packers, and vector/sub pipeline helpers
//! shared by the 4-PE Qwen3-TTS Talker and Code Predictor layer schedules.

use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

pub(in crate::schedule::decoder::pe4) const EPSILON: usize = 1e-6_f32.to_bits() as usize;

pub(in crate::schedule::decoder::pe4) type Dm1<D, S, E> = DmTensor<D, Chip, m![1], S, E>;
pub(in crate::schedule::decoder::pe4) type Vrf1<D, S, E> = VrfTensor<D, Chip, m![1], S, E>;
pub(in crate::schedule::decoder::pe4) type DmV1<'a, D, S, E> =
    DmTensorView<'a, D, Chip, m![1], S, E>;
pub(in crate::schedule::decoder::pe4) type DmVm1<'a, D, S, E> =
    DmTensorViewMut<'a, D, Chip, m![1], S, E>;

pub(in crate::schedule::decoder::pe4) type Trf1<D, S, L, E> = TrfTensor<D, Chip, m![1], S, L, E>;
pub(in crate::schedule::decoder::pe4) type Hbm1<D, E> = HbmTensor<D, Chip, E>;
pub(in crate::schedule::decoder::pe4) type HbmV1<'a, D, E> = HbmTensorView<'a, D, Chip, E>;
pub(in crate::schedule::decoder::pe4) type HbmVm1<'a, D, E> = HbmTensorViewMut<'a, D, Chip, E>;

macro_rules! hbm_load {
    ($cx:expr, $dt:ty, $sh:ty, $vec:expr $(,)?) => {
        <HbmTensor<_, _, _> as $crate::load::Load<_>>::load(
            $cx,
            HostTensor::<$dt, $sh>::from_vec($vec),
        )
    };
}

macro_rules! sub_vrf {
    ($dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?) => {
        $dev.sub.begin($src).fetch::<$f0, $f1>().collect::<sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1)>().to_vrf()
    };
    (cast $dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?) => {
        $dev.sub.begin($src).fetch::<$f0, $f1>().fetch_cast::<f32>().collect::<sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1)>().to_vrf()
    };
    (@or $a:ty ; $b:ty) => { $a };
    (@or ; $b:ty) => { $b };
}

macro_rules! sub_trf {
    ($dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?) => {
        $dev.sub.begin($src).fetch::<$f0, $f1>().collect::<sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1)>().to_trf()
    };
}

macro_rules! vec_main {
    (@go $b:expr, $c0:ty, $c1:ty, $tag:expr $(, .$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
        $b.collect::<$c0, $c1>().vector_init().vector_intra_slice_tag($tag)$(.$op $(::<$($t),+>)? ($($a),*))*.vector_final()
    };
    ($dev:expr, $src:expr, $f0:ty, $f1:ty, $tag:expr $(, .$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
        vec_main!(@go $dev.main.begin($src).fetch::<$f0, $f1>(), $f0, $f1, $tag $(, .$op $(::<$($t),+>)? ($($a),*))*)
    };
    (cast $dev:expr, $src:expr, $f0:ty, $f1:ty $(=> $c0:ty, $c1:ty)?, $tag:expr $(, .$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
        vec_main!(@go $dev.main.begin($src).fetch::<$f0, $f1>().fetch_cast::<f32>(), sub_vrf!(@or $($c0)? ; $f0), sub_vrf!(@or $($c1)? ; $f1), $tag $(, .$op $(::<$($t),+>)? ($($a),*))*)
    };
}

macro_rules! waves_1234 {
    (@call $waves:expr, $mac:ident, $w4:expr) => {
        waves_1234!($waves, $mac!(1), $mac!(2), $mac!(3), $w4)
    };
    ($waves:expr, $w1:expr, $w2:expr, $w3:expr, $w4:expr $(,)?) => {
        if $waves <= 1 {
            $w1;
        } else if $waves == 2 {
            $w2;
        } else if $waves == 3 {
            $w3;
        } else {
            $w4;
        }
    };
}

/// Shared 1-cluster Broadcast1 GEMM contraction + inter-slice FP32 reduction pipeline
/// up through `.vector_intra_slice_tag(TagMode::Zero)`.
macro_rules! pe4_mma {
    (
        $device:expr, $src:expr, $w_trf:expr,
        fetch: [$f0:ty, $f1:ty],
        switch: [$sl:ty, $sw_t:ty, $s1:expr, $s0:expr],
        collect: [$c1:ty],
        outer: [$out_t:ty],
        time: [$t_ax:ty],
        lane: [$lane_ax:ty],
        red: [$red:ty]
    ) => {
        $device
            .main
            .begin($src)
            .fetch::<$f0, $f1>()
            .switch::<$sl, $sw_t>(SwitchConfig::Broadcast1 {
                slice1: $s1,
                slice0: $s0,
            })
            .collect::<$sw_t, $c1>()
            .contract_outer::<$out_t, $c1, _, _, _>($w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<$t_ax>()
            .contract_lane::<$t_ax, $lane_ax>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<$red, $t_ax>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
    };
}

pub(in crate::schedule::decoder::pe4) fn pack_weight_4d(
    out_blocks: usize,
    in_parts: usize,
    block_size: usize,
    part_size: usize,
    out_base: usize,
    coeff: impl Fn(usize, usize) -> f32,
) -> Vec<bf16> {
    let mut packed = Vec::with_capacity(out_blocks * block_size * in_parts * part_size);
    for b in 0..out_blocks {
        for ch in 0..in_parts {
            for w in 0..block_size {
                let out = out_base + b * block_size + w;
                for p in 0..part_size {
                    packed.push(bf16::from_f32(coeff(out, ch * part_size + p)));
                }
            }
        }
    }
    packed
}

pub(in crate::schedule::decoder::pe4) fn pack_interleaved_bf16(
    out_blocks: usize,
    in_parts: usize,
    block_size: usize,
    part_size: usize,
    coeff: impl Fn(usize, usize) -> f32,
) -> Vec<bf16> {
    let mut packed = Vec::with_capacity(out_blocks * block_size * in_parts * part_size);
    for b in 0..out_blocks {
        for ch in 0..in_parts {
            for lane in 0..8 {
                for grp in 0..(block_size / 8) {
                    let out = b * block_size + grp * 8 + lane;
                    for p in 0..part_size {
                        packed.push(bf16::from_f32(coeff(out, ch * part_size + p)));
                    }
                }
            }
        }
    }
    packed
}
