//! Fast runtime-prefix 4-chip EP4 / TP4 FP8 collectives and 512-slice slot combine leaves.
//!
//! - [`Ep4TokenDispatch`]: 1-shot prefix `Broadcast<4>` FP8 token gather (`128 / 512 / 1024` rows)
//!   with zero loop barrier so `Shared` expert overlaps directly with PCIe dispatch.
//! - [`FastEpSlotCombine`]: 512-slice double-buffered weighted combine (`128`-row blocks, `1,024-B`
//!   HBM3 bursts) with direct FP8 quantization into `[SlotRows, Hidden]`.
//! - [`Ep4AllToAllReduce`]: 1-shot prefix `AllToAll<Parallel<4>>` FP8 exchange + 512-slice owner
//!   FP32 sum + fused `Shared` residual add into `[MaxLocal, Hidden]` BF16.
//! - [`FastAllReduceFp8`]: 1-shot prefix `Broadcast<4>` FP8 + 512-slice FP32 sum for `TP4` attention.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{ChipMap, O, Pieces};
use crate::load::Load;
use crate::tensor::{memory::residency::Residency, parallel::Shard, scalar::Value};

axes![
    CombBlk = 128,
    Comb256 = 256,
    Peers4 = 4,
    Pref16 = 16,
    Pref128 = 128,
    Pref448 = 448,
    ActGlobal = 4096,
    HalfH = 2048,
    HalfO = 512
];

type Cl = m![CombBlk / 64];
type Sl<H> = m![CombBlk % 64, H / (H / 4)];
type Cl256 = m![Comb256 / 128];
type Sl256<H> = m![Comb256 % 128 / 2, H / (H / 4)];

/// Exchanged 4-chip 4-bit packed (`2,048 B/row`) buffer owned by `O<4>` with peer shards `[Shard<4>, MaxLocal, Hidden / 2]`.
pub type ExchangedFp4<MaxLocal, Hidden> =
    HbmTensor<i8, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden / 2]>;

/// Exchanged 4-chip FP8 buffer owned by `O<4>` with peer shards `[Shard<4>, MaxLocal, Hidden]`.
pub type ExchangedFp8<MaxLocal, Hidden> =
    HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>;

/// Chip-owner axis `O<4>` re-exported for host tensor allocation of [`ExchangedFp8`].
pub type O4 = O<4>;

fn broadcast_prefix_extent_4bit<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_x4: &HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>,
    global_x4: &mut HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
) {
    let padded: HbmTensor<i8, ChipMap<4>, m![S # MaxLocal, Hidden / 2]> =
        unsafe { local_x4.view().alias() };
    let compact: HbmTensor<i8, ChipMap<4>, m![S, Hidden / 2]> = unsafe { padded.view().alias() };
    let dst = unsafe {
        global_x4
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden / 2]>()
    };
    compact.view().to_hbm_view(&mut device.tdma, dst);
}

fn alltoall_prefix_extent_4bit<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_global_4: &HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
    exchanged_4: &mut HbmTensor<i8, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden / 2]>,
) {
    let src = unsafe {
        local_global_4
            .view()
            .reshape::<ChipMap<4>, m![{ O<4> }, S # MaxLocal, Hidden / 2]>()
    };
    let dst = unsafe {
        exchanged_4
            .view_mut()
            .reshape::<m![{ O<4> }], m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden / 2]>()
    };
    src.to_hbm_view(&mut device.tdma, dst);
}

/// Packs `f8e4m3 [MaxLocal, Hidden]` -> `4-bit` (`i8 [MaxLocal, Hidden / 2]`, `2x` less PCIe!),
/// broadcasts across 4 chips via `Broadcast<4>`, and decodes via hardware `f4e2m1 -> f8e4m3` LUT.
pub fn dispatch_4bit_overlapped<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    live_local: &Value<ChipMap<4>>,
    local_x4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>,
    global_x4: &mut HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
    global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
    mut work: impl FnMut(&mut Device),
) {
    const {
        assert!(MaxLocal::SIZE == 1024);
        assert!(Hidden::SIZE == 4096);
    }
    let n_local = live_local.extent::<m![MaxLocal]>();
    if n_local == 0 {
        return;
    }
    let pack_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
    let src_blk = unsafe {
        local_x
            .view()
            .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
    };
    let mut x_a: DmTensor<f8e4m3, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
        DmTensor::new();
    let mut x_b: DmTensor<f8e4m3, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
        DmTensor::new();
    let load_pack = |dev: &mut Device,
                     blk_idx: usize,
                     dst: &mut DmTensor<
        f8e4m3,
        ChipMap<4>,
        Cl,
        Sl<Hidden>,
        m![Hidden % (Hidden / 4)],
    >| {
        src_blk
            .clone()
            .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden]>(blk_idx)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_pack =
        |dev: &mut Device,
         blk_idx: usize,
         src: &DmTensor<f8e4m3, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]>,
         local_x4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>| {
            let x_i8 = unsafe { src.view().reinterpret::<i8, m![2, HalfH % 512]>() };
            let lo_vrf: VrfTensor<i32, ChipMap<4>, Cl, Sl<Hidden>, m![HalfH % 512]> = dev
                .sub
                .begin(x_i8.clone().tile::<m![2], 1, m![2 = 1 # 2, HalfH % 512]>(0))
                .fetch::<m![HalfH % 512 / 32], m![HalfH % 32]>()
                .fetch_cast::<i32>()
                .collect::<m![HalfH % 512 / 8], m![HalfH % 8]>()
                .to_vrf();
            let packed_dm: DmTensor<i8, ChipMap<4>, Cl, Sl<Hidden>, m![HalfH % 512]> = dev
                .main
                .begin(x_i8.tile::<m![2], 1, m![2 = 1 # 2, HalfH % 512]>(1))
                .fetch::<m![HalfH % 512 / 32], m![HalfH % 32]>()
                .fetch_cast::<i32>()
                .collect::<m![HalfH % 512 / 8], m![HalfH % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fi32)
                .vector_fxp(FxpBinaryOp::MulInt, 16i32)
                .vector_clip(ClipBinaryOpI32::AddFxp, &lo_vrf)
                .vector_final()
                .cast::<i8, m![HalfH % 8 # 32]>()
                .commit_trim::<m![HalfH % 8]>()
                .commit();
            let packed_view = unsafe {
                packed_dm
                    .view()
                    .reshape::<ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4) / 2]>()
            };
            packed_view.to_hbm_view(
            &mut dev.tdma,
            unsafe {
                local_x4
                    .view_mut()
                    .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden / 2]>()
            }
            .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden / 2]>(blk_idx),
        );
        };
    load_pack(device, 0, &mut x_a);
    let pack_pairs = pack_blocks / 2;
    for pair in 0..pack_pairs {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        load_pack(device, b1, &mut x_b);
        run_pack(device, b0, &x_a, local_x4);
        if b1 + 1 < pack_blocks {
            load_pack(device, b1 + 1, &mut x_a);
        }
        run_pack(device, b1, &x_b, local_x4);
    }
    if pack_blocks % 2 == 1 {
        run_pack(device, pack_blocks - 1, &x_a, local_x4);
    }
    drop(x_a);
    drop(x_b);

    if n_local <= Pref128::SIZE {
        broadcast_prefix_extent_4bit::<Pref128, MaxLocal, Hidden>(device, local_x4, global_x4);
        work(device);
    } else if n_local <= Pref448::SIZE {
        broadcast_prefix_extent_4bit::<Pref448, MaxLocal, Hidden>(device, local_x4, global_x4);
        work(device);
    } else {
        let dst = unsafe {
            global_x4
                .view_mut()
                .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden / 2]>()
        };
        local_x4.view().to_hbm_view(&mut device.tdma, dst);
        work(device);
    }

    let g4_blk = unsafe {
        global_x4
            .view()
            .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden / 2]>()
    };
    let mut p_a: DmTensor<i8, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4) / 2]> =
        DmTensor::new();
    let mut p_b: DmTensor<i8, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4) / 2]> =
        DmTensor::new();
    let load_g4 = |dev: &mut Device,
                   p: usize,
                   blk_idx: usize,
                   dst: &mut DmTensor<
        i8,
        ChipMap<4>,
        Cl,
        Sl<Hidden>,
        m![Hidden % (Hidden / 4) / 2],
    >| {
        g4_blk
            .clone()
            .tile::<m![Peers4], 1, m![Peers4 = 1 # 4, MaxLocal / 128, CombBlk, Hidden / 2]>(p)
            .tile::<m![MaxLocal / 128], 1, m![Peers4 = 1 # 4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden / 2]>(blk_idx)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_g4 = |dev: &mut Device,
                  p: usize,
                  blk_idx: usize,
                  src: &DmTensor<i8, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4) / 2]>,
                  global_x: &mut HbmTensor<
        f8e4m3,
        ChipMap<4>,
        m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden],
    >| {
        let f4_v = unsafe {
            src.view()
                .reinterpret::<f4e2m1, m![Hidden % (Hidden / 4)]>()
        };
        let f8_dm: DmTensor<f8e4m3, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = dev
            .main
            .begin(f4_v)
            .fetch::<m![Hidden % (Hidden / 4) / 32], m![Hidden % 32]>()
            .fetch_table_lookup::<f8e4m3>()
            .collect::<m![Hidden % (Hidden / 4) / 32], m![Hidden % 32]>()
            .commit_trim::<m![Hidden % 32]>()
            .commit();
        f8_dm.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                global_x
                    .view_mut()
                    .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
            }
            .tile::<m![Peers4], 1, m![Peers4 = 1 #{!} 4, MaxLocal / 128, CombBlk, Hidden]>(p)
            .tile::<m![MaxLocal / 128], 1, m![Peers4 = 1 #{!} 4, MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden]>(blk_idx),
        );
    };
    for p in 0..4usize {
        load_g4(device, p, 0, &mut p_a);
        for pair in 0..pack_pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_g4(device, p, b1, &mut p_b);
            run_g4(device, p, b0, &p_a, global_x);
            if b1 + 1 < pack_blocks {
                load_g4(device, p, b1 + 1, &mut p_a);
            }
            run_g4(device, p, b1, &p_b, global_x);
        }
        if pack_blocks % 2 == 1 {
            run_g4(device, p, pack_blocks - 1, &p_a, global_x);
        }
    }
}

/// Packs FP8 activations to 4-bit (`256`-row blocks) and broadcasts across 4 chips without HBM FP8 decode.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_4bit_raw<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    live_local: &Value<ChipMap<4>>,
    local_x4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>,
    global_x4: &mut HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
    mut work: impl FnMut(&mut Device),
) {
    const {
        assert!(MaxLocal::SIZE == 1024);
        assert!(Hidden::SIZE == 4096);
    }
    let n_local = live_local.extent::<m![MaxLocal]>();
    if n_local == 0 {
        return;
    }
    let pack_blocks = (n_local + Comb256::SIZE - 1) / Comb256::SIZE;
    let src_blk = unsafe {
        local_x
            .view()
            .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden]>()
    };
    let mut x_a: DmTensor<
        f8e4m3,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 2, Hidden % (Hidden / 4)],
    > = DmTensor::new();
    let mut x_b: DmTensor<
        f8e4m3,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 2, Hidden % (Hidden / 4)],
    > = DmTensor::new();
    let load_pack = |dev: &mut Device,
                     blk_idx: usize,
                     dst: &mut DmTensor<
        f8e4m3,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 2, Hidden % (Hidden / 4)],
    >| {
        src_blk
            .clone()
            .tile::<m![MaxLocal / 256], 1, m![MaxLocal / 256 = 1 # (MaxLocal / 256), Comb256, Hidden]>(
                blk_idx,
            )
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_pack =
        |dev: &mut Device,
         blk_idx: usize,
         src: &DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl256,
            Sl256<Hidden>,
            m![Comb256 % 2, Hidden % (Hidden / 4)],
        >,
         local_x4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>| {
            let x_i8 = unsafe {
                src.view()
                    .reinterpret::<i8, m![Comb256 % 2, 2, HalfH % 512]>()
            };
            let lo_vrf: VrfTensor<
                i32,
                ChipMap<4>,
                Cl256,
                Sl256<Hidden>,
                m![Comb256 % 2, HalfH % 512],
            > = dev
                .sub
                .begin(
                    x_i8.clone()
                        .tile::<m![2], 1, m![Comb256 % 2, 2 = 1 # 2, HalfH % 512]>(0),
                )
                .fetch::<m![Comb256 % 2, HalfH % 512 / 32], m![HalfH % 32]>()
                .fetch_cast::<i32>()
                .collect::<m![Comb256 % 2, HalfH % 512 / 8], m![HalfH % 8]>()
                .to_vrf();
            let packed_dm: DmTensor<
                i8,
                ChipMap<4>,
                Cl256,
                Sl256<Hidden>,
                m![Comb256 % 2, HalfH % 512],
            > = dev
                .main
                .begin(x_i8.tile::<m![2], 1, m![Comb256 % 2, 2 = 1 # 2, HalfH % 512]>(1))
                .fetch::<m![Comb256 % 2, HalfH % 512 / 32], m![HalfH % 32]>()
                .fetch_cast::<i32>()
                .collect::<m![Comb256 % 2, HalfH % 512 / 8], m![HalfH % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fi32)
                .vector_fxp(FxpBinaryOp::MulInt, 16i32)
                .vector_clip(ClipBinaryOpI32::AddFxp, &lo_vrf)
                .vector_final()
                .cast::<i8, m![HalfH % 8 # 32]>()
                .commit_trim::<m![HalfH % 8]>()
                .commit();
            let packed_view = unsafe {
                packed_dm
                .view()
                .reshape::<ChipMap<4>, Cl256, Sl256<Hidden>, m![Comb256 % 2, Hidden % (Hidden / 4) / 2]>()
            };
            packed_view.to_hbm_view(
            &mut dev.tdma,
            unsafe {
                local_x4
                    .view_mut()
                    .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden / 2]>()
            }
            .tile::<m![MaxLocal / 256], 1, m![MaxLocal / 256 = 1 #{!} (MaxLocal / 256), Comb256, Hidden / 2]>(
                blk_idx,
            ),
        );
        };
    load_pack(device, 0, &mut x_a);
    let pack_pairs = pack_blocks / 2;
    for pair in 0..pack_pairs {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        load_pack(device, b1, &mut x_b);
        run_pack(device, b0, &x_a, local_x4);
        if b1 + 1 < pack_blocks {
            load_pack(device, b1 + 1, &mut x_a);
        }
        run_pack(device, b1, &x_b, local_x4);
    }
    if pack_blocks % 2 == 1 {
        run_pack(device, pack_blocks - 1, &x_a, local_x4);
    }
    drop(x_a);
    drop(x_b);

    if n_local <= Pref16::SIZE {
        broadcast_prefix_extent_4bit::<Pref16, MaxLocal, Hidden>(device, local_x4, global_x4);
        work(device);
    } else if n_local <= Pref128::SIZE {
        broadcast_prefix_extent_4bit::<Pref128, MaxLocal, Hidden>(device, local_x4, global_x4);
        work(device);
    } else if n_local <= Pref448::SIZE {
        broadcast_prefix_extent_4bit::<Pref448, MaxLocal, Hidden>(device, local_x4, global_x4);
        work(device);
    } else {
        let dst = unsafe {
            global_x4
                .view_mut()
                .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden / 2]>()
        };
        local_x4.view().to_hbm_view(&mut device.tdma, dst);
        work(device);
    }
}

/// Runs 4-bit `AllToAll` overlapped with `work`, then decodes, sums peers, and adds `Shared`.
#[allow(clippy::too_many_arguments)]
pub fn alltoall_4bit_raw<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_global_4: &HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
    shared_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    live_local: &Value<ChipMap<4>>,
    exchanged_4: &mut ExchangedFp4<MaxLocal, Hidden>,
    mut work: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
) {
    const {
        assert!(MaxLocal::SIZE == 1024);
        assert!(Hidden::SIZE == 4096);
    }
    let n_local = live_local.extent::<m![MaxLocal]>();
    if n_local == 0 {
        return;
    }
    if n_local <= Pref128::SIZE {
        alltoall_prefix_extent_4bit::<Pref128, MaxLocal, Hidden>(
            device,
            local_global_4,
            exchanged_4,
        );
        work(device, shared_bf16);
    } else if n_local <= Pref448::SIZE {
        alltoall_prefix_extent_4bit::<Pref448, MaxLocal, Hidden>(
            device,
            local_global_4,
            exchanged_4,
        );
        work(device, shared_bf16);
    } else {
        let src = unsafe {
            local_global_4
                .view()
                .reshape::<ChipMap<4>, m![{ O<4> }, MaxLocal, Hidden / 2]>()
        };
        src.to_hbm_view(&mut device.tdma, exchanged_4.view_mut());
        work(device, shared_bf16);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn decode_exchanged_add<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    exchanged_4: &ExchangedFp4<MaxLocal, Hidden>,
    shared_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    live_local: &Value<ChipMap<4>>,
    fp8_scale: f32,
    out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
) {
    const {
        assert!(MaxLocal::SIZE == 1024);
        assert!(Hidden::SIZE == 4096);
    }
    let n_local = live_local.extent::<m![MaxLocal]>();
    if n_local == 0 {
        return;
    }
    let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;

    let ex_view = unsafe {
        exchanged_4
            .view()
            .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden / 2]>()
    };
    let sh_view = unsafe {
        shared_bf16
            .view()
            .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
    };
    let mut peers4_a: DmTensor<
        i8,
        ChipMap<4>,
        Cl,
        Sl<Hidden>,
        m![Peers4, Hidden % (Hidden / 4) / 2],
    > = DmTensor::new();
    let mut peers4_b: DmTensor<
        i8,
        ChipMap<4>,
        Cl,
        Sl<Hidden>,
        m![Peers4, Hidden % (Hidden / 4) / 2],
    > = DmTensor::new();
    let mut sh_a: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
        DmTensor::new();
    let mut sh_b: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
        DmTensor::new();
    let load_ps = |dev: &mut Device,
                   blk_idx: usize,
                   pd: &mut DmTensor<
        i8,
        ChipMap<4>,
        Cl,
        Sl<Hidden>,
        m![Peers4, Hidden % (Hidden / 4) / 2],
    >,
                   sd: &mut DmTensor<
        bf16,
        ChipMap<4>,
        Cl,
        Sl<Hidden>,
        m![Hidden % (Hidden / 4)],
    >| {
        ex_view
            .clone()
            .tile::<m![MaxLocal / 128], 1, m![Peers4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden / 2]>(blk_idx)
            .to_dm_view(&mut dev.tdma, pd.view_mut());
        sh_view
            .clone()
            .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden]>(blk_idx)
            .to_dm_view(&mut dev.tdma, sd.view_mut());
    };
    let run_ps =
        |dev: &mut Device,
         blk_idx: usize,
         ps: &DmTensor<i8, ChipMap<4>, Cl, Sl<Hidden>, m![Peers4, Hidden % (Hidden / 4) / 2]>,
         ss: &DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]>,
         out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>| {
            let sh_vrf: VrfTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = dev
                .sub
                .begin(ss.view())
                .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .to_vrf();
            let f4_v = unsafe {
                ps.view()
                    .reinterpret::<f4e2m1, m![Peers4, Hidden % (Hidden / 4)]>()
            };
            let peers_dm: DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                Sl<Hidden>,
                m![Peers4, Hidden % (Hidden / 4)],
            > = dev
                .main
                .begin(f4_v)
                .fetch::<m![Peers4, Hidden % (Hidden / 4) / 32], m![Hidden % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Peers4, Hidden % (Hidden / 4) / 32], m![Hidden % 32]>()
                .commit_trim::<m![Hidden % 32]>()
                .commit();
            let sum_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = dev
            .main
            .begin(peers_dm.view())
            .fetch::<m![Hidden % (Hidden / 4) / 32, Peers4], m![Hidden % 32]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
            .vector_intra_slice_reduce::<
                Peers4,
                m![Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
            sum_dm.view().to_hbm_view(
            &mut dev.tdma,
            unsafe { out_bf16.view_mut().reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>() }
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden]>(blk_idx),
        );
        };
    load_ps(device, 0, &mut peers4_a, &mut sh_a);
    let comb_pairs = comb_blocks / 2;
    for pair in 0..comb_pairs {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        load_ps(device, b1, &mut peers4_b, &mut sh_b);
        run_ps(device, b0, &peers4_a, &sh_a, out_bf16);
        if b1 + 1 < comb_blocks {
            load_ps(device, b1 + 1, &mut peers4_a, &mut sh_a);
        }
        run_ps(device, b1, &peers4_b, &sh_b, out_bf16);
    }
    if comb_blocks % 2 == 1 {
        run_ps(device, comb_blocks - 1, &peers4_a, &sh_a, out_bf16);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn alltoall_4bit_and_add_shared<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_global_4: &HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
    shared_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    live_local: &Value<ChipMap<4>>,
    fp8_scale: f32,
    exchanged_4: &mut ExchangedFp4<MaxLocal, Hidden>,
    out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    work: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
) {
    alltoall_4bit_raw(
        device,
        local_global_4,
        shared_bf16,
        live_local,
        exchanged_4,
        work,
    );
    decode_exchanged_add(
        device,
        exchanged_4,
        shared_bf16,
        live_local,
        fp8_scale,
        out_bf16,
    );
}

fn broadcast_prefix_extent<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
) {
    let padded: HbmTensor<f8e4m3, ChipMap<4>, m![S # MaxLocal, Hidden]> =
        unsafe { local_x.view().alias() };
    let compact: HbmTensor<f8e4m3, ChipMap<4>, m![S, Hidden]> = unsafe { padded.view().alias() };
    let dst = unsafe {
        global_x
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden]>()
    };
    compact.view().to_hbm_view(&mut device.tdma, dst);
}

/// 1-shot prefix 4-chip `Broadcast<4>` FP8 token dispatch (`[MaxLocal, Hidden] -> [4*MaxLocal, Hidden]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Ep4TokenDispatch<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> Ep4TokenDispatch<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn dispatch_into(
        &self,
        device: &mut Device,
        local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
    ) {
        const {
            assert!(MaxLocal::SIZE == 1024);
            assert!(Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            broadcast_prefix_extent::<Pref128, MaxLocal, Hidden>(device, local_x, global_x);
        } else if n_local <= Pref448::SIZE {
            broadcast_prefix_extent::<Pref448, MaxLocal, Hidden>(device, local_x, global_x);
        } else {
            let dst = unsafe {
                global_x
                    .view_mut()
                    .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>()
            };
            local_x.view().to_hbm_view(&mut device.tdma, dst);
        }
    }

    /// Launches 1-shot prefix `Broadcast<4>` and runs `work` inside the same branch so PCIe overlaps `Main`.
    pub fn dispatch_with_overlap(
        &self,
        device: &mut Device,
        local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        mut work: impl FnMut(&mut Device),
    ) {
        const {
            assert!(MaxLocal::SIZE == 1024);
            assert!(Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            broadcast_prefix_extent::<Pref128, MaxLocal, Hidden>(device, local_x, global_x);
            work(device);
        } else if n_local <= Pref448::SIZE {
            broadcast_prefix_extent::<Pref448, MaxLocal, Hidden>(device, local_x, global_x);
            work(device);
        } else {
            let dst = unsafe {
                global_x
                    .view_mut()
                    .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>()
            };
            local_x.view().to_hbm_view(&mut device.tdma, dst);
            work(device);
        }
    }
}

/// 512-slice weighted slot combine (`128`-row blocks, `2,048-B` BF16 / `1,024-B` FP8 bursts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct FastEpSlotCombine<
    SlotRows: AxisName,
    SlotsPerRow: AxisName,
    Hidden: AxisName,
    Chips: M = ChipMap<4>,
>(PhantomData<fn() -> (SlotRows, SlotsPerRow, Hidden, Chips)>);

impl<SlotRows: AxisName, SlotsPerRow: AxisName, Hidden: AxisName, Chips: M>
    FastEpSlotCombine<SlotRows, SlotsPerRow, Hidden, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn combine_to_fp8<OutRows: AxisName>(
        &self,
        device: &mut Device,
        slots: &HbmTensor<bf16, Chips, m![SlotRows, SlotsPerRow, Hidden]>,
        weights: &HbmTensor<f32, Chips, m![SlotRows, 16]>,
        live_global: &Value<Chips>,
        inv_scale: f32,
        out_fp8: &mut HbmTensor<f8e4m3, Chips, m![OutRows, Hidden]>,
    ) {
        const {
            assert!(SlotRows::SIZE >= ActGlobal::SIZE);
            assert!(OutRows::SIZE == ActGlobal::SIZE);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(SlotsPerRow::SIZE > 0 && SlotsPerRow::SIZE <= 16);
        }
        let n_rows = live_global.extent::<m![SlotRows]>();
        let blocks = (n_rows + CombBlk::SIZE - 1) / CombBlk::SIZE;
        if blocks == 0 {
            return;
        }
        // SAFETY: `ActGlobal = 4096 = 32 * 128` active prefix inside `SlotRows = 4160`.
        let s_pad: HbmTensor<bf16, Chips, m![ActGlobal # SlotRows, SlotsPerRow, Hidden]> =
            unsafe { slots.view().alias() };
        let s_act: HbmTensor<bf16, Chips, m![ActGlobal, SlotsPerRow, Hidden]> =
            unsafe { s_pad.view().alias() };
        let s_blk = unsafe {
            s_act
                .view()
                .reshape::<Chips, m![ActGlobal / 128, CombBlk, SlotsPerRow, Hidden]>()
        };
        let w_pad: HbmTensor<f32, Chips, m![ActGlobal # SlotRows, 16]> =
            unsafe { weights.view().alias() };
        let w_act: HbmTensor<f32, Chips, m![ActGlobal, 16]> = unsafe { w_pad.view().alias() };
        let w_blk = unsafe {
            w_act
                .view()
                .reshape::<Chips, m![ActGlobal / 128, CombBlk, 16]>()
        };

        let mut x_cur: DmTensor<
            bf16,
            Chips,
            Cl,
            Sl<Hidden>,
            m![SlotsPerRow, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut w_cur: DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]> = DmTensor::new();
        s_blk
            .clone()
            .tile::<m![ActGlobal / 128], 1, m![ActGlobal / 128 = 1 # (ActGlobal / 128), CombBlk, SlotsPerRow, Hidden]>(0)
            .to_dm_view(&mut device.tdma, x_cur.view_mut());
        w_blk
            .clone()
            .tile::<m![ActGlobal / 128], 1, m![ActGlobal / 128 = 1 # (ActGlobal / 128), CombBlk, 16]>(0)
            .to_dm_view(&mut device.tdma, w_cur.view_mut());

        let mut prev_y: DmTensor<f8e4m3, Chips, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
            DmTensor::new();
        for blk in 0..blocks {
            let mut x_next: DmTensor<
                bf16,
                Chips,
                Cl,
                Sl<Hidden>,
                m![SlotsPerRow, Hidden % (Hidden / 4)],
            > = DmTensor::new();
            let mut w_next: DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]> = DmTensor::new();
            if blk + 1 < blocks {
                s_blk
                    .clone()
                    .tile::<m![ActGlobal / 128], 1, m![ActGlobal / 128 = 1 # (ActGlobal / 128), CombBlk, SlotsPerRow, Hidden]>(blk + 1)
                    .to_dm_view(&mut device.tdma, x_next.view_mut());
                w_blk
                    .clone()
                    .tile::<m![ActGlobal / 128], 1, m![ActGlobal / 128 = 1 # (ActGlobal / 128), CombBlk, 16]>(blk + 1)
                    .to_dm_view(&mut device.tdma, w_next.view_mut());
            }

            let w_vrf: VrfTensor<f32, Chips, Cl, Sl<Hidden>, m![SlotsPerRow, 1 # 8]> = device
                .sub
                .begin(unsafe {
                    w_cur
                        .view()
                        .reshape::<Chips, Cl, Sl<Hidden>, m![SlotsPerRow # 16]>()
                })
                .fetch::<m![SlotsPerRow], m![1 # 8]>()
                .collect::<m![SlotsPerRow], m![1 # 8]>()
                .to_vrf();
            let y_dm: DmTensor<f8e4m3, Chips, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = device
                .main
                .begin(x_cur.view())
                .fetch::<m![Hidden % (Hidden / 4) / 8, SlotsPerRow], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % (Hidden / 4) / 8, SlotsPerRow], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Hidden % (Hidden / 4) / 8, SlotsPerRow, Hidden % 8 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_scale)
                .vector_intra_slice_reduce::<
                    SlotsPerRow,
                    m![Hidden % (Hidden / 4) / 8, Hidden % 8 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            if blk > 0 {
                prev_y.view().to_hbm_view(
                    &mut device.tdma,
                    unsafe {
                        out_fp8
                            .view_mut()
                            .reshape::<Chips, m![ActGlobal / 128, CombBlk, Hidden]>()
                    }
                    .tile::<
                        m![ActGlobal / 128],
                        1,
                        m![ActGlobal / 128 = 1 #{!} (ActGlobal / 128), CombBlk, Hidden],
                    >(blk - 1),
                );
            }
            prev_y = y_dm;
            x_cur = x_next;
            w_cur = w_next;
        }
        prev_y.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_fp8
                    .view_mut()
                    .reshape::<Chips, m![ActGlobal / 128, CombBlk, Hidden]>()
            }
            .tile::<
                m![ActGlobal / 128],
                1,
                m![ActGlobal / 128 = 1 #{!} (ActGlobal / 128), CombBlk, Hidden],
            >(blocks - 1),
        );
    }

    /// Fuses 6-slot weighted sum + 4-bit nibble packing into `out_4bit` (skips `local_global_fp8` HBM round-trip).
    #[allow(clippy::too_many_arguments)]
    pub fn combine_to_4bit<OutRows: AxisName>(
        &self,
        device: &mut Device,
        slots: &HbmTensor<bf16, Chips, m![SlotRows, SlotsPerRow, Hidden]>,
        weights: &HbmTensor<f32, Chips, m![SlotRows, 16]>,
        live_global: &Value<Chips>,
        inv_scale: f32,
        out_4bit: &mut HbmTensor<i8, Chips, m![OutRows, Hidden / 2]>,
    ) {
        const {
            assert!(SlotRows::SIZE >= ActGlobal::SIZE);
            assert!(OutRows::SIZE == ActGlobal::SIZE);
            assert!(Hidden::SIZE == 4096);
            assert!(SlotsPerRow::SIZE > 0 && SlotsPerRow::SIZE <= 16);
        }
        let n_rows = live_global.extent::<m![SlotRows]>();
        let blocks = (n_rows + CombBlk::SIZE - 1) / CombBlk::SIZE;
        if blocks == 0 {
            return;
        }
        let s_pad: HbmTensor<bf16, Chips, m![ActGlobal # SlotRows, SlotsPerRow, Hidden]> =
            unsafe { slots.view().alias() };
        let s_act: HbmTensor<bf16, Chips, m![ActGlobal, SlotsPerRow, Hidden]> =
            unsafe { s_pad.view().alias() };
        let s_blk = unsafe {
            s_act
                .view()
                .reshape::<Chips, m![ActGlobal / 128, CombBlk, SlotsPerRow, Hidden]>()
        };
        let w_pad: HbmTensor<f32, Chips, m![ActGlobal # SlotRows, 16]> =
            unsafe { weights.view().alias() };
        let w_act: HbmTensor<f32, Chips, m![ActGlobal, 16]> = unsafe { w_pad.view().alias() };
        let w_blk = unsafe {
            w_act
                .view()
                .reshape::<Chips, m![ActGlobal / 128, CombBlk, 16]>()
        };

        let mut x_a: DmTensor<bf16, Chips, Cl, Sl<Hidden>, m![SlotsPerRow, Hidden % (Hidden / 4)]> =
            DmTensor::new();
        let mut x_b: DmTensor<bf16, Chips, Cl, Sl<Hidden>, m![SlotsPerRow, Hidden % (Hidden / 4)]> =
            DmTensor::new();
        let mut w_a: DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]> = DmTensor::new();
        let mut w_b: DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]> = DmTensor::new();
        let load_xw =
            |dev: &mut Device,
             blk_idx: usize,
             xd: &mut DmTensor<
                bf16,
                Chips,
                Cl,
                Sl<Hidden>,
                m![SlotsPerRow, Hidden % (Hidden / 4)],
            >,
             wd: &mut DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]>| {
                s_blk
                .clone()
                .tile::<m![ActGlobal / 128], 1, m![ActGlobal / 128 = 1 # (ActGlobal / 128), CombBlk, SlotsPerRow, Hidden]>(blk_idx)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
                w_blk
                .clone()
                .tile::<m![ActGlobal / 128], 1, m![ActGlobal / 128 = 1 # (ActGlobal / 128), CombBlk, 16]>(blk_idx)
                .to_dm_view(&mut dev.tdma, wd.view_mut());
            };
        let run_xw =
            |dev: &mut Device,
             blk_idx: usize,
             xs: &DmTensor<bf16, Chips, Cl, Sl<Hidden>, m![SlotsPerRow, Hidden % (Hidden / 4)]>,
             ws: &DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]>,
             out_4bit: &mut HbmTensor<i8, Chips, m![OutRows, Hidden / 2]>| {
                let w_vrf: VrfTensor<f32, Chips, Cl, Sl<Hidden>, m![SlotsPerRow, 1 # 8]> = dev
                    .sub
                    .begin(unsafe {
                        ws.view()
                            .reshape::<Chips, Cl, Sl<Hidden>, m![SlotsPerRow # 16]>()
                    })
                    .fetch::<m![SlotsPerRow], m![1 # 8]>()
                    .collect::<m![SlotsPerRow], m![1 # 8]>()
                    .to_vrf();
                let y_dm: DmTensor<f8e4m3, Chips, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = dev
                .main
                .begin(xs.view())
                .fetch::<m![Hidden % (Hidden / 4) / 8, SlotsPerRow], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % (Hidden / 4) / 8, SlotsPerRow], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Hidden % (Hidden / 4) / 8, SlotsPerRow, Hidden % 8 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_scale)
                .vector_intra_slice_reduce::<
                    SlotsPerRow,
                    m![Hidden % (Hidden / 4) / 8, Hidden % 8 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
                let y_i8 = unsafe { y_dm.view().reinterpret::<i8, m![2, HalfH % 512]>() };
                let lo_vrf: VrfTensor<i32, Chips, Cl, Sl<Hidden>, m![HalfH % 512]> = dev
                    .sub
                    .begin(y_i8.clone().tile::<m![2], 1, m![2 = 1 # 2, HalfH % 512]>(0))
                    .fetch::<m![HalfH % 512 / 32], m![HalfH % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![HalfH % 512 / 8], m![HalfH % 8]>()
                    .to_vrf();
                let packed_dm: DmTensor<i8, Chips, Cl, Sl<Hidden>, m![HalfH % 512]> = dev
                    .main
                    .begin(y_i8.tile::<m![2], 1, m![2 = 1 # 2, HalfH % 512]>(1))
                    .fetch::<m![HalfH % 512 / 32], m![HalfH % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![HalfH % 512 / 8], m![HalfH % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fi32)
                    .vector_fxp(FxpBinaryOp::MulInt, 16i32)
                    .vector_clip(ClipBinaryOpI32::AddFxp, &lo_vrf)
                    .vector_final()
                    .cast::<i8, m![HalfH % 8 # 32]>()
                    .commit_trim::<m![HalfH % 8]>()
                    .commit();
                let packed_view = unsafe {
                    packed_dm
                        .view()
                        .reshape::<Chips, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4) / 2]>()
                };
                packed_view.to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    out_4bit
                        .view_mut()
                        .reshape::<Chips, m![ActGlobal / 128, CombBlk, Hidden / 2]>()
                }
                .tile::<
                    m![ActGlobal / 128],
                    1,
                    m![ActGlobal / 128 = 1 #{!} (ActGlobal / 128), CombBlk, Hidden / 2],
                >(blk_idx),
            );
            };

        load_xw(device, 0, &mut x_a, &mut w_a);
        let pairs = blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_xw(device, b1, &mut x_b, &mut w_b);
            run_xw(device, b0, &x_a, &w_a, out_4bit);
            if b1 + 1 < blocks {
                load_xw(device, b1 + 1, &mut x_a, &mut w_a);
            }
            run_xw(device, b1, &x_b, &w_b, out_4bit);
        }
        if blocks % 2 == 1 {
            run_xw(device, blocks - 1, &x_a, &w_a, out_4bit);
        }
    }

    /// Combines FP8 slot contributions (`256`-row blocks, `1,024-B` bursts) into 4-bit output.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_fp8_to_4bit<OutRows: AxisName>(
        &self,
        device: &mut Device,
        slots: &HbmTensor<f8e4m3, Chips, m![SlotRows, SlotsPerRow, Hidden]>,
        weights: &HbmTensor<f32, Chips, m![SlotRows, 16]>,
        live_local: &Value<Chips>,
        inv_scale: f32,
        out_4bit: &mut HbmTensor<i8, Chips, m![OutRows, Hidden / 2]>,
    ) {
        const {
            assert!(SlotRows::SIZE >= ActGlobal::SIZE);
            assert!(OutRows::SIZE == ActGlobal::SIZE);
            assert!(Hidden::SIZE == 4096);
            assert!(SlotsPerRow::SIZE > 0 && SlotsPerRow::SIZE <= 16);
        }
        let n_local = live_local.extent::<m![ActGlobal / 4]>();
        let local_blocks = (n_local + Comb256::SIZE - 1) / Comb256::SIZE;
        if local_blocks == 0 {
            return;
        }
        let s_pad: HbmTensor<f8e4m3, Chips, m![ActGlobal # SlotRows, SlotsPerRow, Hidden]> =
            unsafe { slots.view().alias() };
        let s_act: HbmTensor<f8e4m3, Chips, m![ActGlobal, SlotsPerRow, Hidden]> =
            unsafe { s_pad.view().alias() };
        let s_flat = unsafe {
            s_act
                .view()
                .reshape::<Chips, m![ActGlobal / 256, Comb256, SlotsPerRow, Hidden]>()
        };
        let w_pad: HbmTensor<f32, Chips, m![ActGlobal # SlotRows, 16]> =
            unsafe { weights.view().alias() };
        let w_act: HbmTensor<f32, Chips, m![ActGlobal, 16]> = unsafe { w_pad.view().alias() };
        let w_flat = unsafe {
            w_act
                .view()
                .reshape::<Chips, m![ActGlobal / 256, Comb256, 16]>()
        };

        let mut x_a: DmTensor<
            f8e4m3,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![Comb256 % 2, SlotsPerRow, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            f8e4m3,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![Comb256 % 2, SlotsPerRow, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let w_all: DmTensor<
            f32,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![ActGlobal / 256, Comb256 % 2, 16],
        > = w_flat.to_dm(&mut device.tdma);

        let mut out_all_dm: DmTensor<
            i8,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![ActGlobal / 256, Comb256 % 2, HalfH % 512],
        > = DmTensor::new();

        let load_flat = |dev: &mut Device,
                         gblk: usize,
                         xd: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![Comb256 % 2, SlotsPerRow, Hidden % (Hidden / 4)],
        >| {
            s_flat
                .clone()
                .tile::<
                    m![ActGlobal / 256],
                    1,
                    m![ActGlobal / 256 = 1 # (ActGlobal / 256), Comb256, SlotsPerRow, Hidden],
                >(gblk)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
        };
        let run_flat = |dev: &mut Device,
                        gblk: usize,
                        xs: &DmTensor<
            f8e4m3,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![Comb256 % 2, SlotsPerRow, Hidden % (Hidden / 4)],
        >,
                        out_all_dm: &mut DmTensor<
            i8,
            Chips,
            Cl256,
            Sl256<Hidden>,
            m![ActGlobal / 256, Comb256 % 2, HalfH % 512],
        >| {
            let w_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cl256,
                    Sl256<Hidden>,
                    m![Comb256 % 2, SlotsPerRow, 1 # 8],
                > = dev
                    .sub
                    .begin(unsafe {
                        w_all
                            .view()
                            .tile::<
                                m![ActGlobal / 256],
                                1,
                                m![ActGlobal / 256 = 1 # (ActGlobal / 256), Comb256 % 2, 16],
                            >(gblk)
                            .reshape::<
                                Chips,
                                Cl256,
                                Sl256<Hidden>,
                                m![ActGlobal / 256 = 1 # (ActGlobal / 256), Comb256 % 2, SlotsPerRow # 16],
                            >()
                    })
                    .fetch::<m![Comb256 % 2, SlotsPerRow], m![1 # 8]>()
                    .collect::<m![Comb256 % 2, SlotsPerRow], m![1 # 8]>()
                    .to_vrf();
            let y_dm: DmTensor<
                f8e4m3,
                Chips,
                Cl256,
                Sl256<Hidden>,
                m![Comb256 % 2, Hidden % (Hidden / 4)],
            > = dev
                .main
                .begin(xs.view())
                .fetch::<m![Comb256 % 2, Hidden % (Hidden / 4) / 32, SlotsPerRow], m![Hidden % 32]>()
                .fetch_cast::<f32>()
                .collect::<
                    m![Comb256 % 2, Hidden % (Hidden / 4) / 32, SlotsPerRow, Hidden % 32 / 8],
                    m![Hidden % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Comb256 % 2, Hidden % (Hidden / 4) / 32, SlotsPerRow, Hidden % 32 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_scale)
                .vector_intra_slice_reduce::<
                    SlotsPerRow,
                    m![Comb256 % 2, Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Comb256 % 2, Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            let y_i8 = unsafe {
                y_dm.view()
                    .reinterpret::<i8, m![Comb256 % 2, 2, HalfH % 512]>()
            };
            let lo_vrf: VrfTensor<i32, Chips, Cl256, Sl256<Hidden>, m![Comb256 % 2, HalfH % 512]> =
                dev.sub
                    .begin(
                        y_i8.clone()
                            .tile::<m![2], 1, m![Comb256 % 2, 2 = 1 # 2, HalfH % 512]>(0),
                    )
                    .fetch::<m![Comb256 % 2, HalfH % 512 / 32], m![HalfH % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![Comb256 % 2, HalfH % 512 / 8], m![HalfH % 8]>()
                    .to_vrf();
            dev.main
                    .begin(y_i8.tile::<m![2], 1, m![Comb256 % 2, 2 = 1 # 2, HalfH % 512]>(1))
                    .fetch::<m![Comb256 % 2, HalfH % 512 / 32], m![HalfH % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![Comb256 % 2, HalfH % 512 / 8], m![HalfH % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fi32)
                    .vector_fxp(FxpBinaryOp::MulInt, 16i32)
                    .vector_clip(ClipBinaryOpI32::AddFxp, &lo_vrf)
                    .vector_final()
                    .cast::<i8, m![HalfH % 8 # 32]>()
                    .commit_trim::<m![HalfH % 8]>()
                    .commit_view(out_all_dm.view_mut().tile::<
                        m![ActGlobal / 256],
                        1,
                        m![ActGlobal / 256 = 1 #{!} (ActGlobal / 256), Comb256 % 2, HalfH % 512],
                    >(gblk));
        };

        if local_blocks == 4 {
            load_flat(device, 0, &mut x_a);
            for pair in 0..8usize {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                load_flat(device, b1, &mut x_b);
                run_flat(device, b0, &x_a, &mut out_all_dm);
                if b1 + 1 < 16 {
                    load_flat(device, b1 + 1, &mut x_a);
                }
                run_flat(device, b1, &x_b, &mut out_all_dm);
            }
        } else {
            let pairs = local_blocks / 2;
            load_flat(device, 0, &mut x_a);
            for p in 0..4usize {
                let base = p * 4;
                if local_blocks % 2 == 1 && p > 0 {
                    load_flat(device, base, &mut x_a);
                }
                for pair in 0..pairs {
                    let b0 = base + pair * 2;
                    let b1 = b0 + 1;
                    load_flat(device, b1, &mut x_b);
                    run_flat(device, b0, &x_a, &mut out_all_dm);
                    if pair * 2 + 2 < local_blocks {
                        load_flat(device, b1 + 1, &mut x_a);
                    } else if local_blocks % 2 == 0 && p + 1 < 4 {
                        load_flat(device, (p + 1) * 4, &mut x_a);
                    }
                    run_flat(device, b1, &x_b, &mut out_all_dm);
                }
                if local_blocks % 2 == 1 {
                    run_flat(device, base + local_blocks - 1, &x_a, &mut out_all_dm);
                }
            }
        }
        drop(x_a);
        drop(x_b);
        drop(w_all);

        let out_all_view = unsafe {
            out_all_dm.view().reshape::<
                Chips,
                Cl256,
                Sl256<Hidden>,
                m![ActGlobal / 256, Comb256 % 2, Hidden % (Hidden / 4) / 2],
            >()
        };
        if local_blocks == 4 {
            out_all_view.to_hbm_view(&mut device.tdma, unsafe {
                out_4bit
                    .view_mut()
                    .reshape::<Chips, m![ActGlobal / 256, Comb256, Hidden / 2]>()
            });
        } else if local_blocks == 2 {
            let mut store_peer = |p: usize| {
                out_all_view
                    .clone()
                    .tile::<
                        m![ActGlobal / 256],
                        2,
                        m![
                            ActGlobal / 256 = 2 # (ActGlobal / 256),
                            Comb256 % 2,
                            Hidden % (Hidden / 4) / 2
                        ],
                    >(p * 4)
                    .to_hbm_view(
                        &mut device.tdma,
                        unsafe {
                            out_4bit
                                .view_mut()
                                .reshape::<Chips, m![ActGlobal / 256, Comb256, Hidden / 2]>()
                        }
                        .tile::<
                            m![ActGlobal / 256],
                            2,
                            m![ActGlobal / 256 = 2 #{!} (ActGlobal / 256), Comb256, Hidden / 2],
                        >(p * 4),
                    );
            };
            store_peer(0);
            store_peer(1);
            store_peer(2);
            store_peer(3);
        } else {
            for p in 0..4usize {
                for b in 0..local_blocks {
                    let gblk = p * 4 + b;
                    out_all_view
                        .clone()
                        .tile::<
                            m![ActGlobal / 256],
                            1,
                            m![
                                ActGlobal / 256 = 1 # (ActGlobal / 256),
                                Comb256 % 2,
                                Hidden % (Hidden / 4) / 2
                            ],
                        >(gblk)
                        .to_hbm_view(
                            &mut device.tdma,
                            unsafe {
                                out_4bit
                                    .view_mut()
                                    .reshape::<Chips, m![ActGlobal / 256, Comb256, Hidden / 2]>()
                            }
                            .tile::<
                                m![ActGlobal / 256],
                                1,
                                m![ActGlobal / 256 = 1 #{!} (ActGlobal / 256), Comb256, Hidden / 2],
                            >(gblk),
                        );
                }
            }
        }
    }
}

fn alltoall_prefix_extent<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_global_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
    exchanged: &mut HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
) {
    let src = unsafe {
        local_global_fp8
            .view()
            .reshape::<ChipMap<4>, m![{ O<4> }, S # MaxLocal, Hidden]>()
    };
    let dst = unsafe {
        exchanged
            .view_mut()
            .reshape::<m![{ O<4> }], m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden]>()
    };
    src.to_hbm_view(&mut device.tdma, dst);
}

/// 1-shot prefix 4-chip FP8 `AllToAll` + 512-slice owner FP32 sum + fused `Shared` residual add.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Ep4AllToAllReduce<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> Ep4AllToAllReduce<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Runs 1-shot prefix `AllToAll` overlapped with `work` inside the same branch, then owner-sums + `shared`.
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_with_overlap_and_add_shared(
        &self,
        device: &mut Device,
        local_global_fp8: &HbmTensor<
            f8e4m3,
            ChipMap<4>,
            m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden],
        >,
        shared_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        exchanged: &mut HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        mut work: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
    ) {
        const {
            assert!(MaxLocal::SIZE == 1024);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            alltoall_prefix_extent::<Pref128, MaxLocal, Hidden>(
                device,
                local_global_fp8,
                exchanged,
            );
            work(device, shared_bf16);
        } else if n_local <= Pref448::SIZE {
            alltoall_prefix_extent::<Pref448, MaxLocal, Hidden>(
                device,
                local_global_fp8,
                exchanged,
            );
            work(device, shared_bf16);
        } else {
            let src = unsafe {
                local_global_fp8
                    .view()
                    .reshape::<ChipMap<4>, m![{ O<4> }, MaxLocal, Hidden]>()
            };
            src.to_hbm_view(&mut device.tdma, exchanged.view_mut());
            work(device, shared_bf16);
        }

        let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let ex_view = unsafe {
            exchanged
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
        };
        let sh_view = unsafe {
            shared_bf16
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
        };
        for blk in 0..comb_blocks {
            let peers_dm: DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                Sl<Hidden>,
                m![Peers4, Hidden % (Hidden / 4)],
            > = ex_view
                .clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![Peers4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(blk)
                .to_dm(&mut device.tdma);
            let sh_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = sh_view
                .clone()
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden]>(blk)
                .to_dm(&mut device.tdma);
            let sh_vrf: VrfTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                device
                    .sub
                    .begin(sh_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .to_vrf();
            let peers_sum_f32: DmTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                device
                    .main
                    .begin(peers_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 32, Peers4], m![Hidden % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
                    .vector_intra_slice_reduce::<
                        Peers4,
                        m![Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
            let sum_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                device
                    .main
                    .begin(peers_sum_f32.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
            sum_dm.view().to_hbm_view(
                &mut device.tdma,
                unsafe { out_bf16.view_mut().reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>() }
                    .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden]>(blk),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exchange_and_add_shared(
        &self,
        device: &mut Device,
        local_global_fp8: &HbmTensor<
            f8e4m3,
            ChipMap<4>,
            m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden],
        >,
        shared_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        exchanged: &mut HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        const {
            assert!(MaxLocal::SIZE == 1024);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        // Step 1: 1-shot prefix 4-chip FP8 AllToAll over PCIe.
        if n_local <= Pref128::SIZE {
            alltoall_prefix_extent::<Pref128, MaxLocal, Hidden>(
                device,
                local_global_fp8,
                exchanged,
            );
        } else if n_local <= Pref448::SIZE {
            alltoall_prefix_extent::<Pref448, MaxLocal, Hidden>(
                device,
                local_global_fp8,
                exchanged,
            );
        } else {
            let src = unsafe {
                local_global_fp8
                    .view()
                    .reshape::<ChipMap<4>, m![{ O<4> }, MaxLocal, Hidden]>()
            };
            src.to_hbm_view(&mut device.tdma, exchanged.view_mut());
        }

        // Step 2: 512-slice FP32 sum of 4 peer partials + `shared_bf16` -> BF16 (`128`-row blocks, `1,024-B` bursts).
        let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let ex_view = unsafe {
            exchanged
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
        };
        let sh_view = unsafe {
            shared_bf16
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
        };
        for blk in 0..comb_blocks {
            let peers_dm: DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                Sl<Hidden>,
                m![Peers4, Hidden % (Hidden / 4)],
            > = ex_view
                .clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![Peers4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(blk)
                .to_dm(&mut device.tdma);
            let sh_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = sh_view
                .clone()
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden]>(blk)
                .to_dm(&mut device.tdma);
            let sh_vrf: VrfTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                device
                    .sub
                    .begin(sh_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .to_vrf();
            let peers_sum_f32: DmTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                device
                    .main
                    .begin(peers_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 32, Peers4], m![Hidden % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
                    .vector_intra_slice_reduce::<
                        Peers4,
                        m![Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
            let sum_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                device
                    .main
                    .begin(peers_sum_f32.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
            sum_dm.view().to_hbm_view(
                &mut device.tdma,
                unsafe { out_bf16.view_mut().reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>() }
                    .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden]>(blk),
            );
        }
    }
}

/// Fast 1-shot prefix 4-chip FP8 AllReduce (`Broadcast<4>` + 512-slice FP32 sum -> BF16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct FastAllReduceFp8<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> FastAllReduceFp8<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn reduce_into(
        &self,
        device: &mut Device,
        local_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        gathered: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        self.reduce_into_overlap(
            device,
            local_fp8,
            live_local,
            fp8_scale,
            gathered,
            out_fp8,
            |_| {},
        );
    }

    pub fn reduce_into_overlap<F: FnMut(&mut Device)>(
        &self,
        device: &mut Device,
        local_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        gathered: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        work: F,
    ) {
        Ep4TokenDispatch::<MaxLocal, Hidden>::new()
            .dispatch_with_overlap(device, local_fp8, live_local, gathered, work);
        let n_local = live_local.extent::<m![MaxLocal]>();
        let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        if comb_blocks == 0 {
            return;
        }
        let g_view = unsafe {
            gathered
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
        };
        let load_p = |dev: &mut Device,
                      b: usize,
                      dst: &mut DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        >| {
            g_view
                .clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![Peers4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(b)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_p =
            |dev: &mut Device,
             b: usize,
             peers_dm: &DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                Sl<Hidden>,
                m![Peers4, Hidden % (Hidden / 4)],
            >,
             out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>| {
                let sum_dm: DmTensor<f8e4m3, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                dev.main
                    .begin(peers_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 32, Peers4], m![Hidden % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
                    .vector_intra_slice_reduce::<
                        Peers4,
                        m![Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
                    .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
                    .vector_final()
                    .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                sum_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe { out_fp8.view_mut().reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>() }
                    .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden]>(b),
            );
            };
        let mut p_a: DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut p_b: DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        load_p(device, 0, &mut p_a);
        let pairs = comb_blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_p(device, b1, &mut p_b);
            run_p(device, b0, &p_a, out_fp8);
            if b1 + 1 < comb_blocks {
                load_p(device, b1 + 1, &mut p_a);
            }
            run_p(device, b1, &p_b, out_fp8);
        }
        if comb_blocks % 2 == 1 {
            run_p(device, comb_blocks - 1, &p_a, out_fp8);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_4bit_into(
        &self,
        device: &mut Device,
        local_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        local_4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>,
        gathered_4: &mut HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
        out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        self.reduce_4bit_overlap(
            device,
            local_fp8,
            live_local,
            fp8_scale,
            local_4,
            gathered_4,
            out_fp8,
            |_| {},
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_4bit_overlap(
        &self,
        device: &mut Device,
        local_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        local_4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>,
        gathered_4: &mut HbmTensor<i8, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 2]>,
        out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        mut work: impl FnMut(&mut Device),
    ) {
        type SlAr<H> = m![Comb256 % 128, H / (H / 2)];
        const {
            assert!(MaxLocal::SIZE == 1024);
            assert!(Hidden::SIZE == 1024);
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        let comb_blocks = (n_local + Comb256::SIZE - 1) / Comb256::SIZE;
        if comb_blocks == 0 {
            return;
        }
        let src_blk = unsafe {
            local_fp8
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden]>()
        };
        let mut x_a: DmTensor<f8e4m3, ChipMap<4>, Cl256, SlAr<Hidden>, m![Hidden % (Hidden / 2)]> =
            DmTensor::new();
        let mut x_b: DmTensor<f8e4m3, ChipMap<4>, Cl256, SlAr<Hidden>, m![Hidden % (Hidden / 2)]> =
            DmTensor::new();
        let load_p = |dev: &mut Device,
                      blk_idx: usize,
                      dst: &mut DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl256,
            SlAr<Hidden>,
            m![Hidden % (Hidden / 2)],
        >| {
            src_blk
                .clone()
                .tile::<m![MaxLocal / 256], 1, m![MaxLocal / 256 = 1 # (MaxLocal / 256), Comb256, Hidden]>(blk_idx)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_p =
            |dev: &mut Device,
             blk_idx: usize,
             src: &DmTensor<f8e4m3, ChipMap<4>, Cl256, SlAr<Hidden>, m![Hidden % (Hidden / 2)]>,
             local_4: &mut HbmTensor<i8, ChipMap<4>, m![MaxLocal, Hidden / 2]>| {
                let x_i8 = unsafe { src.view().reinterpret::<i8, m![2, HalfO % 256]>() };
                let lo_vrf: VrfTensor<i32, ChipMap<4>, Cl256, SlAr<Hidden>, m![HalfO % 256]> = dev
                    .sub
                    .begin(x_i8.clone().tile::<m![2], 1, m![2 = 1 # 2, HalfO % 256]>(0))
                    .fetch::<m![HalfO % 256 / 32], m![HalfO % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![HalfO % 256 / 8], m![HalfO % 8]>()
                    .to_vrf();
                let packed_dm: DmTensor<i8, ChipMap<4>, Cl256, SlAr<Hidden>, m![HalfO % 256]> = dev
                    .main
                    .begin(x_i8.tile::<m![2], 1, m![2 = 1 # 2, HalfO % 256]>(1))
                    .fetch::<m![HalfO % 256 / 32], m![HalfO % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![HalfO % 256 / 8], m![HalfO % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fi32)
                    .vector_fxp(FxpBinaryOp::MulInt, 16i32)
                    .vector_clip(ClipBinaryOpI32::AddFxp, &lo_vrf)
                    .vector_final()
                    .cast::<i8, m![HalfO % 8 # 32]>()
                    .commit_trim::<m![HalfO % 8]>()
                    .commit();
                let packed_view = unsafe {
                    packed_dm
                        .view()
                        .reshape::<ChipMap<4>, Cl256, SlAr<Hidden>, m![Hidden % (Hidden / 2) / 2]>()
                };
                packed_view.to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        local_4
                            .view_mut()
                            .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden / 2]>()
                    }
                    .tile::<
                        m![MaxLocal / 256],
                        1,
                        m![MaxLocal / 256 = 1 #{!} (MaxLocal / 256), Comb256, Hidden / 2],
                    >(blk_idx),
                );
            };
        load_p(device, 0, &mut x_a);
        let pairs = comb_blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_p(device, b1, &mut x_b);
            run_p(device, b0, &x_a, local_4);
            if b1 + 1 < comb_blocks {
                load_p(device, b1 + 1, &mut x_a);
            }
            run_p(device, b1, &x_b, local_4);
        }
        if comb_blocks % 2 == 1 {
            run_p(device, comb_blocks - 1, &x_a, local_4);
        }
        drop(x_a);
        drop(x_b);

        if n_local <= Pref128::SIZE {
            broadcast_prefix_extent_4bit::<Pref128, MaxLocal, Hidden>(device, local_4, gathered_4);
            work(device);
        } else if n_local <= Pref448::SIZE {
            broadcast_prefix_extent_4bit::<Pref448, MaxLocal, Hidden>(device, local_4, gathered_4);
            work(device);
        } else {
            let dst = unsafe {
                gathered_4
                    .view_mut()
                    .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden / 2]>()
            };
            local_4.view().to_hbm_view(&mut device.tdma, dst);
            work(device);
        }

        let g_view = unsafe {
            gathered_4
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 256, Comb256, Hidden / 2]>()
        };
        let mut p_a: DmTensor<
            i8,
            ChipMap<4>,
            Cl256,
            SlAr<Hidden>,
            m![Peers4, Hidden % (Hidden / 2) / 2],
        > = DmTensor::new();
        let mut p_b: DmTensor<
            i8,
            ChipMap<4>,
            Cl256,
            SlAr<Hidden>,
            m![Peers4, Hidden % (Hidden / 2) / 2],
        > = DmTensor::new();
        let load_g = |dev: &mut Device,
                      blk_idx: usize,
                      dst: &mut DmTensor<
            i8,
            ChipMap<4>,
            Cl256,
            SlAr<Hidden>,
            m![Peers4, Hidden % (Hidden / 2) / 2],
        >| {
            g_view
                .clone()
                .tile::<
                    m![MaxLocal / 256],
                    1,
                    m![Peers4, MaxLocal / 256 = 1 # (MaxLocal / 256), Comb256, Hidden / 2],
                >(blk_idx)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_g =
            |dev: &mut Device,
             blk_idx: usize,
             src: &DmTensor<
                i8,
                ChipMap<4>,
                Cl256,
                SlAr<Hidden>,
                m![Peers4, Hidden % (Hidden / 2) / 2],
            >,
             out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>| {
                let f4_v = unsafe {
                    src.view()
                        .reinterpret::<f4e2m1, m![Peers4, Hidden % (Hidden / 2)]>()
                };
                let peers_dm: DmTensor<
                    f8e4m3,
                    ChipMap<4>,
                    Cl256,
                    SlAr<Hidden>,
                    m![Peers4, Hidden % (Hidden / 2)],
                > = dev
                    .main
                    .begin(f4_v)
                    .fetch::<m![Peers4, Hidden % (Hidden / 2) / 32], m![Hidden % 32]>()
                    .fetch_table_lookup::<f8e4m3>()
                    .collect::<m![Peers4, Hidden % (Hidden / 2) / 32], m![Hidden % 32]>()
                    .commit_trim::<m![Hidden % 32]>()
                    .commit();
                let sum_dm: DmTensor<
                    f8e4m3,
                    ChipMap<4>,
                    Cl256,
                    SlAr<Hidden>,
                    m![Hidden % (Hidden / 2)],
                > = dev
                    .main
                    .begin(peers_dm.view())
                    .fetch::<m![Hidden % (Hidden / 2) / 32, Peers4], m![Hidden % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![Hidden % (Hidden / 2) / 32, Peers4, Hidden % 32 / 8],
                        m![Hidden % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Hidden % (Hidden / 2) / 32, Peers4, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
                    .vector_intra_slice_reduce::<
                        Peers4,
                        m![Hidden % (Hidden / 2) / 32, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![Hidden % (Hidden / 2) / 8], m![Hidden % 8]>()
                    .vector_final()
                    .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                sum_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_fp8
                            .view_mut()
                            .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden]>()
                    }
                    .tile::<
                        m![MaxLocal / 256],
                        1,
                        m![MaxLocal / 256 = 1 #{!} (MaxLocal / 256), Comb256, Hidden],
                    >(blk_idx),
                );
            };
        load_g(device, 0, &mut p_a);
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_g(device, b1, &mut p_b);
            run_g(device, b0, &p_a, out_fp8);
            if b1 + 1 < comb_blocks {
                load_g(device, b1 + 1, &mut p_a);
            }
            run_g(device, b1, &p_b, out_fp8);
        }
        if comb_blocks % 2 == 1 {
            run_g(device, comb_blocks - 1, &p_a, out_fp8);
        }
    }
}
