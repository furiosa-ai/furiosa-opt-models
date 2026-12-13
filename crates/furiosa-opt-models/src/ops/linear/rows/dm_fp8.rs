//! Dual-tier DM/HBM FP8 row projections:
//! - `live <= 128`: DM-resident `DmQuantized` -> `DmRows` / HBM, with `sub` `SwitchConfig::Broadcast1`
//!   issued BEFORE `load_dm_act_scale_c0` so `Broadcast1` runs 100% in parallel with weight DMA.
//! - `live > 128` (`P1024`): caches `all_coded` once via `load_quantized_block` (with `KGroup` burst
//!   for `down_proj`) and writes directly to `output.hbm` with zero `ParallelMemSet` and zero 40x
//!   `Broadcast1`.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::dm::{DmHalf2, DmLane8, DmParts, DmQuantized, DmRowGrp8, DmRows};
use super::grouped::{
    ActScaleDm, AllActScaleDm, AllCodedDm, C0Folded, C0Rows, Output, PackedFp8, PairedActScaleDm,
    PairedCluster, PairedCodedDm, PairedFillBlock, PairedFp8Register, PairedHalfPasses, PairedKept,
    PairedKeptDm, PairedPassOut, PairedScaleDm, Pho, Php, Pnp, contract_paired_vrf,
    contract_paired_vrf_view, contract_w8a8_vrf_view, fill_fp8_trf_view, fill_paired_trf,
    load_act_scale_vrf_view, load_paired_act_scale_vrf, load_paired_weight_scale_vrf,
    load_quantized_block, load_quantized_dm_owned, load_quantized_paired_block,
    load_quantized_paired_c0, load_weight_scale_vrf, store_paired_block,
};
use super::{
    B, Bs, Cluster, Fp8CollectOut, Fp8WeightFetchOut, Half, Hr, KChunk, Ks, Lines, Np, Nr, Ns,
    Passes, QuantizedRows, Result, Rows, Sink, Slab, Slices,
};
use crate::ops::linear::Linear;
use crate::ops::linear::grouped::PackedTile;
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::form::fp8;
use crate::tensor::form::grouped::{DefaultTile, PacketBlock, PacketK, PacketOut, Packets};
use crate::tensor::memory::Dm;
use crate::{Begin, Module, Op};

type Pb<I, O, Tile> = Symbol<PacketBlock<I, O, Tile>>;
type Pk<I, O, Tile> = Symbol<PacketK<I, O, Tile>>;
type Po<I, O, Tile> = Symbol<PacketOut<I, O, Tile>>;

#[derive(Clone, Debug)]
struct HalfNs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for HalfNs<I, O, R> {
    const NAME: Ident = Ident::new("Fp8HalfSliceOut");
    const SIZE: usize = <super::SliceOutputs<I, O, R> as AxisName>::SIZE / 2;
}

type Hns<I, O, R> = Symbol<HalfNs<I, O, R>>;

#[derive(Clone, Debug)]
struct QuarterNs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for QuarterNs<I, O, R> {
    const NAME: Ident = Ident::new("Fp8QuarterSliceOut");
    const SIZE: usize = <super::SliceOutputs<I, O, R> as AxisName>::SIZE / 4;
}

type Qns<I, O, R> = Symbol<QuarterNs<I, O, R>>;

#[derive(Clone, Debug)]
struct Fp8C0Span<const N: usize>;

impl<const N: usize> AxisName for Fp8C0Span<N> {
    const NAME: Ident = Ident::new("Fp8DmC0Span");
    const SIZE: usize = if N >= 64 { 64 } else { N };
}

pub(crate) struct SliceMode<const M: usize>;

pub struct Fp8Slab<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName = DefaultTile> {
    pub(crate) codes: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![
            O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ],
    >,
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName> Default
    for Fp8Slab<I, O, R, Chips, Tile>
{
    fn default() -> Self {
        Self {
            codes: DmTensor::new(),
        }
    }
}

impl<I: AxisName, O: AxisName, Chips: M, Tile: AxisName> PackedFp8<'_, I, O, Chips, Tile> {
    pub(crate) fn run_paired_with_reg_guest<R: AxisName, Tr: M, const C0: usize>(
        &self,
        device: &mut Device,
        register: &TrfTensor<
            f8e4m3,
            Chips,
            PairedCluster<O>,
            Slices<I, O, R>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
            Tr,
        >,
        act_scale: &VrfTensor<
            f32,
            Chips,
            PairedCluster<O>,
            PairedKept<I, O, R, C0>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        >,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        mut on_before_main: impl FnMut(&mut Device),
        mut on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, C0>, usize),
    ) {
        let half_passes = PairedHalfPasses::<I, O, R>::SIZE;
        let sc0 = load_paired_scales0::<I, O, R, Chips, C0>(device, self.scales);
        // SAFETY: `slab0` holds paired pass 0 codes when `live <= 128`.
        let c0 = unsafe {
            slab0
                .codes
                .view()
                .reshape::<Chips, PairedCluster<O>, Slices<I, O, R>, m![
                    O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
        };
        let mut kept: PairedPassOut<I, O, R, Chips, C0> = DmTensor::new();
        if const { PairedHalfPasses::<I, O, R>::SIZE == 1 } {
            on_before_main(device);
            contract_paired_generic(device, c0, sc0.view(), register, act_scale, kept.view_mut());
            on_pass(device, &kept, 0);
        } else {
            let mut held: PairedPassOut<I, O, R, Chips, C0> = DmTensor::new();
            let mut slab = self.slab_paired_c0::<R, C0>(device, 1);
            contract_paired_generic(device, c0, sc0.view(), register, act_scale, kept.view_mut());
            #[unroll]
            for pass in 1..half_passes - 1 {
                let next = self.slab_paired_c0::<R, C0>(device, pass + 1);
                if pass % 2 == 1 {
                    contract_paired_generic(
                        device,
                        slab.0.view(),
                        slab.1.view(),
                        register,
                        act_scale,
                        held.view_mut(),
                    );
                    on_pass(device, &kept, pass - 1);
                } else {
                    contract_paired_generic(
                        device,
                        slab.0.view(),
                        slab.1.view(),
                        register,
                        act_scale,
                        kept.view_mut(),
                    );
                    on_pass(device, &held, pass - 1);
                }
                slab = next;
            }
            let last = half_passes - 1;
            on_before_main(device);
            if const { PairedHalfPasses::<I, O, R>::SIZE % 2 == 0 } {
                contract_paired_generic(
                    device,
                    slab.0.view(),
                    slab.1.view(),
                    register,
                    act_scale,
                    held.view_mut(),
                );
                on_pass(device, &kept, last - 1);
                on_pass(device, &held, last);
            } else {
                contract_paired_generic(
                    device,
                    slab.0.view(),
                    slab.1.view(),
                    register,
                    act_scale,
                    kept.view_mut(),
                );
                on_pass(device, &held, last - 1);
                on_pass(device, &kept, last);
            }
        }
    }

    pub(crate) fn run_paired_with_reg<R: AxisName, Tr: M, const C0: usize>(
        &self,
        device: &mut Device,
        register: &TrfTensor<
            f8e4m3,
            Chips,
            PairedCluster<O>,
            Slices<I, O, R>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
            Tr,
        >,
        act_scale: &VrfTensor<
            f32,
            Chips,
            PairedCluster<O>,
            PairedKept<I, O, R, C0>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        >,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, C0>, usize),
    ) {
        self.run_paired_with_reg_guest::<R, Tr, C0>(
            device,
            register,
            act_scale,
            slab0,
            |_| {},
            on_pass,
        );
    }

    pub(crate) fn run_dm_paired_8_pref_guest<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_before_main: impl FnMut(&mut Device),
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 8>, usize),
    ) {
        let reg = fill_dm_c0_8::<I, O, R, P, Chips, Tile>(device, rows);
        let act_scale = load_dm_act_scale_c0_8::<I, O, R, P, Chips>(device, rows);
        self.run_paired_with_reg_guest::<R, _, 8>(
            device,
            &reg,
            &act_scale,
            slab0,
            on_before_main,
            on_pass,
        );
    }

    pub(crate) fn run_dm_paired_8_pref<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 8>, usize),
    ) {
        self.run_dm_paired_8_pref_guest::<R, P>(device, rows, slab0, |_| {}, on_pass);
    }

    pub(crate) fn run_dm_paired_32_pref_guest<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_before_main: impl FnMut(&mut Device),
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 32>, usize),
    ) {
        let reg = fill_dm_c0_32::<I, O, R, P, Chips, Tile>(device, rows);
        let act_scale = load_dm_act_scale_c0::<I, O, R, P, Chips, 32>(device, rows);
        self.run_paired_with_reg_guest::<R, _, 32>(
            device,
            &reg,
            &act_scale,
            slab0,
            on_before_main,
            on_pass,
        );
    }

    pub(crate) fn run_dm_paired_32_pref<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 32>, usize),
    ) {
        self.run_dm_paired_32_pref_guest::<R, P>(device, rows, slab0, |_| {}, on_pass);
    }

    pub(crate) fn run_dm_paired_64_pref_guest<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_before_main: impl FnMut(&mut Device),
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 64>, usize),
    ) {
        let reg = fill_dm_bcast_64::<I, O, R, P, Chips, Tile>(device, rows);
        let act_scale = load_dm_act_scale_c0::<I, O, R, P, Chips, 64>(device, rows);
        self.run_paired_with_reg_guest::<R, _, 64>(
            device,
            &reg,
            &act_scale,
            slab0,
            on_before_main,
            on_pass,
        );
    }

    pub(crate) fn run_dm_paired_64_pref<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 64>, usize),
    ) {
        self.run_dm_paired_64_pref_guest::<R, P>(device, rows, slab0, |_| {}, on_pass);
    }

    pub(crate) fn run_dm_paired_128_pref_guest<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_before_main: impl FnMut(&mut Device),
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 128>, usize),
    ) {
        let reg = fill_dm_bcast_128::<I, O, R, P, Chips, Tile>(device, rows);
        let act_scale = load_dm_act_scale_c0::<I, O, R, P, Chips, 128>(device, rows);
        self.run_paired_with_reg_guest::<R, _, 128>(
            device,
            &reg,
            &act_scale,
            slab0,
            on_before_main,
            on_pass,
        );
    }

    pub(crate) fn run_dm_paired_128_pref<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_pass: impl FnMut(&mut Device, &PairedPassOut<I, O, R, Chips, 128>, usize),
    ) {
        self.run_dm_paired_128_pref_guest::<R, P>(device, rows, slab0, |_| {}, on_pass);
    }

    pub(crate) fn run_hbm_blocks<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        mut on_tile: impl FnMut(&mut Device, &Result<bf16, I, O, R, Chips, Rows<I, O, R>>, usize, usize),
    ) {
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        let mut held: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        if const { <Bs<R> as M>::SIZE == 1 } {
            let (c0, s0) = load_quantized_dm_owned::<I, O, R, P, Chips, Tile>(device, rows, 0);
            let reg0 = fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(device, c0.view());
            let act0 = load_act_scale_vrf_view::<I, O, R, Chips, _>(device, s0.view());
            #[unroll]
            for pass in 0..passes {
                let slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &reg0, &act0, kept.view_mut());
                on_tile(device, &kept, 0, pass);
            }
            return;
        }
        if const { <Bs<R> as M>::SIZE == 4 } {
            type BlkDm<I0, O0, R0, C> =
                DmTensor<f8e4m3, C, Cluster<R0>, Slices<I0, O0, R0>, Lines<I0, O0, R0>>;
            let fill_c = |device: &mut Device, coded: &BlkDm<I, O, R, Chips>| {
                fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(device, coded.view())
            };
            let scale_s = |device: &mut Device, scales: &ActScaleDm<I, O, R, Chips>| {
                load_act_scale_vrf_view::<I, O, R, Chips, _>(device, scales.view())
            };
            let (c0, s0) = load_quantized_dm_owned::<I, O, R, P, Chips, Tile>(device, rows, 0);
            let slab0 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            let (c1, s1) = load_quantized_dm_owned::<I, O, R, P, Chips, Tile>(device, rows, 1);
            let reg0 = fill_c(device, &c0);
            let act0 = scale_s(device, &s0);
            let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg0, &act0, kept.view_mut());
            let (c2, s2) = load_quantized_dm_owned::<I, O, R, P, Chips, Tile>(device, rows, 2);
            let reg1 = fill_c(device, &c1);
            let act1 = scale_s(device, &s1);
            on_tile(device, &kept, 0, 0);
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg1, &act1, held.view_mut());
            let (c3, s3) = load_quantized_dm_owned::<I, O, R, P, Chips, Tile>(device, rows, 3);
            let reg2 = fill_c(device, &c2);
            let act2 = scale_s(device, &s2);
            on_tile(device, &held, 1, 0);
            if const { <Passes<I, O, R> as AxisName>::SIZE == 1 } {
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg2, &act2, kept.view_mut());
                let reg3 = fill_c(device, &c3);
                let act3 = scale_s(device, &s3);
                on_tile(device, &kept, 2, 0);
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg3, &act3, held.view_mut());
                on_tile(device, &held, 3, 0);
            } else {
                let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg2, &act2, kept.view_mut());
                let reg3 = fill_c(device, &c3);
                let act3 = scale_s(device, &s3);
                on_tile(device, &kept, 2, 0);
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg3, &act3, held.view_mut());
                let mut ra = fill_c(device, &c0);
                let mut aa = scale_s(device, &s0);
                on_tile(device, &held, 3, 0);
                #[unroll]
                for pass in 1..passes - 1 {
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                    let r1 = fill_c(device, &c1);
                    let a1 = scale_s(device, &s1);
                    on_tile(device, &kept, 0, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &r1, &a1, held.view_mut());
                    let r2 = fill_c(device, &c2);
                    let a2 = scale_s(device, &s2);
                    on_tile(device, &held, 1, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &r2, &a2, kept.view_mut());
                    let r3 = fill_c(device, &c3);
                    let a3 = scale_s(device, &s3);
                    on_tile(device, &kept, 2, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &r3, &a3, held.view_mut());
                    ra = fill_c(device, &c0);
                    aa = scale_s(device, &s0);
                    on_tile(device, &held, 3, pass);
                    slab = next;
                }
                let last_pass = passes - 1;
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                let r1 = fill_c(device, &c1);
                let a1 = scale_s(device, &s1);
                on_tile(device, &kept, 0, last_pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &r1, &a1, held.view_mut());
                let r2 = fill_c(device, &c2);
                let a2 = scale_s(device, &s2);
                on_tile(device, &held, 1, last_pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &r2, &a2, kept.view_mut());
                let r3 = fill_c(device, &c3);
                let a3 = scale_s(device, &s3);
                on_tile(device, &kept, 2, last_pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &r3, &a3, held.view_mut());
                on_tile(device, &held, 3, last_pass);
            }
            return;
        }
        let blocks = <Bs<R> as M>::SIZE;
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            0,
            &mut all_coded,
            &mut all_scales,
        );
        let slab0 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            1,
            &mut all_coded,
            &mut all_scales,
        );
        let mut reg_a = fill_blk(device, &all_coded, 0);
        let mut act_a = scale_blk(device, &all_scales, 0);
        let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
        let pairs = blocks.saturating_sub(2) / 2;
        #[unroll]
        for pair in 0..pairs {
            let block = 2 * pair;
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_a, &act_a, kept.view_mut());
            let reg_b = fill_blk(device, &all_coded, block + 1);
            let act_b = scale_blk(device, &all_scales, block + 1);
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                block + 2,
                &mut all_coded,
                &mut all_scales,
            );
            on_tile(device, &kept, block, 0);
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_b, &act_b, held.view_mut());
            reg_a = fill_blk(device, &all_coded, block + 2);
            act_a = scale_blk(device, &all_scales, block + 2);
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                block + 3,
                &mut all_coded,
                &mut all_scales,
            );
            on_tile(device, &held, block + 1, 0);
        }
        let last_even = blocks.saturating_sub(2);
        if const { <Passes<I, O, R> as AxisName>::SIZE == 1 } {
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_a, &act_a, kept.view_mut());
            let reg_b = fill_blk(device, &all_coded, last_even + 1);
            let act_b = scale_blk(device, &all_scales, last_even + 1);
            on_tile(device, &kept, last_even, 0);
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_b, &act_b, held.view_mut());
            on_tile(device, &held, last_even + 1, 0);
        } else {
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_a, &act_a, kept.view_mut());
            let reg_b = fill_blk(device, &all_coded, last_even + 1);
            let act_b = scale_blk(device, &all_scales, last_even + 1);
            on_tile(device, &kept, last_even, 0);
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_b, &act_b, held.view_mut());
            let mut ra = fill_blk(device, &all_coded, 0);
            let mut aa = scale_blk(device, &all_scales, 0);
            on_tile(device, &held, last_even + 1, 0);
            #[unroll]
            for pass in 1..passes - 1 {
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                #[unroll]
                for pair in 0..pairs {
                    let block = 2 * pair;
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                    let rb = fill_blk(device, &all_coded, block + 1);
                    let ab = scale_blk(device, &all_scales, block + 1);
                    on_tile(device, &kept, block, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &rb, &ab, held.view_mut());
                    ra = fill_blk(device, &all_coded, block + 2);
                    aa = scale_blk(device, &all_scales, block + 2);
                    on_tile(device, &held, block + 1, pass);
                }
                contract_w8a8_vrf_view(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                let rb = fill_blk(device, &all_coded, last_even + 1);
                let ab = scale_blk(device, &all_scales, last_even + 1);
                on_tile(device, &kept, last_even, pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &rb, &ab, held.view_mut());
                ra = fill_blk(device, &all_coded, 0);
                aa = scale_blk(device, &all_scales, 0);
                on_tile(device, &held, last_even + 1, pass);
                slab = next;
            }
            let last_pass = passes - 1;
            let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            #[unroll]
            for pair in 0..pairs {
                let block = 2 * pair;
                contract_w8a8_vrf_view(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                let rb = fill_blk(device, &all_coded, block + 1);
                let ab = scale_blk(device, &all_scales, block + 1);
                on_tile(device, &kept, block, last_pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &rb, &ab, held.view_mut());
                ra = fill_blk(device, &all_coded, block + 2);
                aa = scale_blk(device, &all_scales, block + 2);
                on_tile(device, &held, block + 1, last_pass);
            }
            contract_w8a8_vrf_view(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
            let rb = fill_blk(device, &all_coded, last_even + 1);
            let ab = scale_blk(device, &all_scales, last_even + 1);
            on_tile(device, &kept, last_even, last_pass);
            contract_w8a8_vrf_view(device, &slab.0, &ws, &rb, &ab, held.view_mut());
            on_tile(device, &held, last_even + 1, last_pass);
        }
    }

    pub(crate) fn run_hbm_blocks_paired_pref<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        self.run_hbm_blocks_paired_pref_guest::<R, P>(device, rows, slab0, output, |_| {});
    }

    pub(crate) fn run_hbm_blocks_paired_pref_guest<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
        mut on_tail: impl FnMut(&mut Device),
    ) {
        assert!(Half::<R>::SIZE == 128);
        assert!(R::SIZE == 8 * 128);
        assert!(Passes::<I, O, R>::SIZE == 2);
        let fill_p = |d: &mut Device, c: &PairedCodedDm<I, O, R, Chips>| {
            fill_paired_trf::<I, O, R, Chips, Tile>(d, c)
        };
        let scale_p = |d: &mut Device, s: &PairedActScaleDm<I, O, R, Chips, 128>| {
            load_paired_act_scale_vrf::<I, O, R, Chips>(d, s)
        };
        let mut kept: PairedPassOut<I, O, R, Chips, 128> = DmTensor::new();
        let mut held: PairedPassOut<I, O, R, Chips, 128> = DmTensor::new();
        let (mut ca, mut sa) =
            load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 0);
        let sc0 = load_paired_scales0::<I, O, R, Chips, 128>(device, self.scales);
        // SAFETY: `slab0.codes` holds pass-0 codes for `PairedCluster<O>`.
        let c0 = unsafe {
            slab0
                .codes
                .view()
                .reshape::<Chips, PairedCluster<O>, Slices<I, O, R>, m![
                    O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
        };
        let ws = load_paired_weight_scale_vrf::<I, O, R, Chips>(device, &sc0);
        let mut ra = fill_p(device, &ca);
        let mut aa = scale_p(device, &sa);
        let (mut cb, mut sb) =
            load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 1);
        #[unroll]
        for pair in 0..3 {
            let b = 2 * pair;
            contract_paired_vrf_view(device, c0.clone(), &ws, &ra, &aa, kept.view_mut());
            let rb = fill_p(device, &cb);
            let ab = scale_p(device, &sb);
            (ca, sa) = load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, b + 2);
            store_paired_block(device, &kept, b, 0, output);
            contract_paired_vrf_view(device, c0.clone(), &ws, &rb, &ab, held.view_mut());
            ra = fill_p(device, &ca);
            aa = scale_p(device, &sa);
            (cb, sb) = load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, b + 3);
            store_paired_block(device, &held, b + 1, 0, output);
        }
        on_tail(device);
        contract_paired_vrf_view(device, c0.clone(), &ws, &ra, &aa, kept.view_mut());
        let rb = fill_p(device, &cb);
        let ab = scale_p(device, &sb);
        store_paired_block(device, &kept, 6, 0, output);
        contract_paired_vrf_view(device, c0, &ws, &rb, &ab, held.view_mut());
        store_paired_block(device, &held, 7, 0, output);
    }

    pub(crate) fn run_hbm_blocks_paired<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        assert!(Half::<R>::SIZE == 128);
        assert!(R::SIZE == 8 * 128);
        assert!(Passes::<I, O, R>::SIZE.is_multiple_of(2));
        let half_passes = PairedHalfPasses::<I, O, R>::SIZE;
        let fill_p = |d: &mut Device, c: &PairedCodedDm<I, O, R, Chips>| {
            fill_paired_trf::<I, O, R, Chips, Tile>(d, c)
        };
        let scale_p = |d: &mut Device, s: &PairedActScaleDm<I, O, R, Chips, 128>| {
            load_paired_act_scale_vrf::<I, O, R, Chips>(d, s)
        };
        let mut kept: PairedPassOut<I, O, R, Chips, 128> = DmTensor::new();
        let mut held: PairedPassOut<I, O, R, Chips, 128> = DmTensor::new();
        let (mut ca, mut sa) =
            load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 0);
        let mut slab = self.slab_paired_c0::<R, 128>(device, 0);
        let (mut cb, mut sb) =
            load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 1);
        let mut ra = fill_p(device, &ca);
        let mut aa = scale_p(device, &sa);
        #[unroll]
        for pass in 0..half_passes {
            let ws = load_paired_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            #[unroll]
            for pair in 0..3 {
                let b = 2 * pair;
                contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                let rb = fill_p(device, &cb);
                let ab = scale_p(device, &sb);
                (ca, sa) =
                    load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, b + 2);
                store_paired_block(device, &kept, b, pass, output);
                contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, held.view_mut());
                ra = fill_p(device, &ca);
                aa = scale_p(device, &sa);
                (cb, sb) =
                    load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, b + 3);
                store_paired_block(device, &held, b + 1, pass, output);
            }
            if pass + 1 < half_passes {
                let next_slab = self.slab_paired_c0::<R, 128>(device, pass + 1);
                contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                let rb = fill_p(device, &cb);
                let ab = scale_p(device, &sb);
                (ca, sa) = load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 0);
                store_paired_block(device, &kept, 6, pass, output);
                contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, held.view_mut());
                ra = fill_p(device, &ca);
                aa = scale_p(device, &sa);
                (cb, sb) = load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 1);
                store_paired_block(device, &held, 7, pass, output);
                slab = next_slab;
            } else {
                contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
                let rb = fill_p(device, &cb);
                let ab = scale_p(device, &sb);
                store_paired_block(device, &kept, 6, pass, output);
                contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, held.view_mut());
                store_paired_block(device, &held, 7, pass, output);
            }
        }
    }

    pub(crate) fn run_dm_unpaired<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        mut on_pass: impl FnMut(&mut Device, &Result<bf16, I, O, R, Chips, Rows<I, O, R>>, usize),
    ) {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        const {
            assert!(Half::<R>::SIZE == 128);
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        }
        let mut coded_dm: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
            DmTensor::new();
        // SAFETY: `DmHalf2 * DmRowGrp8 * DmLane8 == 128 == Half<R>` and `m![2]` matches `Cluster<R>`.
        let src_codes = unsafe {
            rows.codes.view().reshape::<
                Chips,
                Cluster<R>,
                m![{ B<R> } % ({ Hr<R> }) % 64 / 8, I / ({ Kc<I, P> })],
                m![{ B<R> } % ({ Hr<R> }) / 64, { B<R> } % 8, I % ({ Kc<I, P> })],
            >()
        };
        src_codes.to_dm_view(&mut device.tdma, coded_dm.view_mut());
        let mut act_scale_dm: ActScaleDm<I, O, R, Chips> = DmTensor::new();
        // SAFETY: slice 0 of `DmParts<P>` holds the 128 per-row scales for both clusters.
        let src_scales = unsafe {
            rows.scales
                .view()
                .slice_tile::<m![{ Symbol<DmParts<P>> }], 1, m![
                    DmRowGrp8,
                    { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })
                ]>(0)
                .reshape::<
                    Chips,
                    Cluster<R>,
                    m![{ B<R> } % ({ Hr<R> }) % 64 / 8, 1 # ({ Symbol<DmParts<P>> })],
                    m![{ B<R> } % ({ Hr<R> }) / 64, { B<R> } % 8],
                >()
        };
        src_scales.to_dm_view(&mut device.tdma, act_scale_dm.view_mut());
        let reg = fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(device, coded_dm.view());
        let act = load_act_scale_vrf_view::<I, O, R, Chips, _>(device, act_scale_dm.view());
        let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        let _ = slab0;
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        #[unroll]
        for pass in 0..passes {
            let slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
            let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            contract_w8a8_vrf_view(device, &slab.0, &ws, &reg, &act, kept.view_mut());
            on_pass(device, &kept, pass);
        }
    }

    pub(crate) fn forward_dm_to_hbm_pref<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        live: usize,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        if const { !Passes::<I, O, R>::SIZE.is_multiple_of(2) } {
            let mut sink = Output(output);
            if live <= 128 {
                self.run_dm_unpaired::<R, P>(device, rows, slab0, |d, k, p| {
                    sink.store(d, k, (0, p));
                });
            } else {
                self.run_hbm_blocks::<R, P>(device, &rows.hbm, |d, k, b, p| {
                    sink.store(d, k, (b, p));
                });
            }
            return;
        }
        if live <= 8 {
            self.run_dm_paired_8_pref::<R, P>(device, rows, slab0, |d, k, p| {
                Self::store_paired_c0::<R, 8>(d, k, p, output);
            });
        } else if live <= 32 {
            self.run_dm_paired_32_pref::<R, P>(device, rows, slab0, |d, k, p| {
                Self::store_paired_c0::<R, 32>(d, k, p, output);
            });
        } else if live <= 64 {
            self.run_dm_paired_64_pref::<R, P>(device, rows, slab0, |d, k, p| {
                Self::store_paired_c0::<R, 64>(d, k, p, output);
            });
        } else if live <= 128 {
            self.run_dm_paired_128_pref::<R, P>(device, rows, slab0, |d, k, p| {
                Self::store_paired_c0::<R, 128>(d, k, p, output);
            });
        } else if const { Passes::<I, O, R>::SIZE == 2 && Half::<R>::SIZE == 128 && R::SIZE == 8 * 128 }
        {
            self.run_hbm_blocks_paired_pref::<R, P>(device, &rows.hbm, slab0, output);
        } else if const {
            Passes::<I, O, R>::SIZE.is_multiple_of(2)
                && Half::<R>::SIZE == 128
                && R::SIZE == 8 * 128
        } {
            self.run_hbm_blocks_paired::<R, P>(device, &rows.hbm, output);
        } else {
            let mut sink = Output(output);
            self.run_hbm_blocks::<R, P>(device, &rows.hbm, |d, k, b, p| {
                sink.store(d, k, (b, p));
            });
        }
    }

    pub(crate) fn forward_dm_to_hbm<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        live: usize,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        let slab0 = prefetch_slab0_for::<I, O, R, Chips, Tile>(device, self, live);
        self.forward_dm_to_hbm_pref(device, rows, &slab0, live, output);
    }

    fn finish_paired_with_reg_guest<R: AxisName, Tr: M, const P_OUT: usize, const C0: usize>(
        &self,
        device: &mut Device,
        reg: &TrfTensor<
            f8e4m3,
            Chips,
            PairedCluster<O>,
            Slices<I, O, R>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
            Tr,
        >,
        act_scale: &VrfTensor<
            f32,
            Chips,
            PairedCluster<O>,
            PairedKept<I, O, R, C0>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        >,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        on_before_main: impl FnMut(&mut Device),
        output: &mut DmRows<R, O, P_OUT, Chips>,
    ) {
        if const { Passes::<I, O, R>::SIZE == 2 } {
            self.run_paired_with_reg_guest::<R, _, C0>(
                device,
                reg,
                act_scale,
                slab0,
                on_before_main,
                |d, k, _p| {
                    store_paired_pass_dm_rows::<I, O, R, P_OUT, Chips, C0>(d, k, output);
                },
            );
        } else {
            let mut acc: PairedKeptDm<I, O, R, Chips, C0> = DmTensor::new();
            self.run_paired_with_reg_guest::<R, _, C0>(
                device,
                reg,
                act_scale,
                slab0,
                on_before_main,
                |d, k, p| {
                    k.view().to_dm_view(
                        &mut d.tdma,
                        acc.view_mut().tile::<m![{ Php<I, O, R> }], 1, m![
                            { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
                            { Symbol<C0Rows<I, O, R, C0>> } % 8,
                            O % ({ Nr<I, O, R> })
                        ]>(p),
                    );
                },
            );
            store_paired_dm_rows::<I, O, R, P_OUT, Chips, C0>(device, &acc, output);
        }
    }

    fn finish_paired_with_reg<R: AxisName, Tr: M, const P_OUT: usize, const C0: usize>(
        &self,
        device: &mut Device,
        reg: &TrfTensor<
            f8e4m3,
            Chips,
            PairedCluster<O>,
            Slices<I, O, R>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
            Tr,
        >,
        act_scale: &VrfTensor<
            f32,
            Chips,
            PairedCluster<O>,
            PairedKept<I, O, R, C0>,
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        >,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        output: &mut DmRows<R, O, P_OUT, Chips>,
    ) {
        self.finish_paired_with_reg_guest::<R, Tr, P_OUT, C0>(
            device,
            reg,
            act_scale,
            slab0,
            |_| {},
            output,
        );
    }

    pub(crate) fn forward_dm_to_dm_rows<R: AxisName, const P: usize, const P_OUT: usize>(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        live: usize,
    ) -> DmRows<R, O, P_OUT, Chips> {
        let mut unit = ();
        self.forward_dm_to_dm_rows_guest::<R, P, P_OUT, ()>(
            device,
            rows,
            slab0,
            live,
            &mut unit,
            |_, _| {},
            |_, _| {},
            |_, _| {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_dm_to_dm_rows_guest<
        R: AxisName,
        const P: usize,
        const P_OUT: usize,
        S,
    >(
        &self,
        device: &mut Device,
        rows: &DmQuantized<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        live: usize,
        state: &mut S,
        mut on_before_main: impl FnMut(&mut Device, &mut S),
        mut on_after_dm: impl FnMut(&mut Device, &mut S),
        mut on_after_hbm: impl FnMut(&mut Device, &mut S),
    ) -> DmRows<R, O, P_OUT, Chips> {
        let mut output = DmRows::<R, O, P_OUT, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        if const { !Passes::<I, O, R>::SIZE.is_multiple_of(2) } {
            if live <= 128 {
                let mut acc: DmTensor<
                    bf16,
                    Chips,
                    Cluster<R>,
                    super::Kept<I, O, R>,
                    m![O / ({ Np<I, O, R> }), { B<R> } % 8, O % ({ Nr<I, O, R> })],
                > = DmTensor::new();
                self.run_dm_unpaired::<R, P>(device, rows, slab0, |d, k, p| {
                    k.view().to_dm_view(
                        &mut d.tdma,
                        acc.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                            O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                            { B<R> } % 8,
                            O % ({ Nr<I, O, R> })
                        ]>(p),
                    );
                });
                store_unpaired_dm::<I, O, R, P_OUT, Chips>(device, &acc, &mut output);
                on_after_dm(device, state);
            } else {
                let mut sink = Output(&mut output.hbm);
                self.run_hbm_blocks::<R, P>(device, &rows.hbm, |d, k, b, p| {
                    sink.store(d, k, (b, p));
                });
                on_after_hbm(device, state);
            }
            return output;
        }
        if live <= 8 {
            if const { Passes::<I, O, R>::SIZE == 2 } {
                self.run_dm_paired_8_pref_guest::<R, P>(
                    device,
                    rows,
                    slab0,
                    |d| on_before_main(d, state),
                    |d, k, _p| {
                        store_paired_pass_dm_c0_8::<I, O, R, P_OUT, Chips>(d, k, &mut output);
                    },
                );
            } else {
                let mut acc: PairedKeptDm<I, O, R, Chips, 8> = DmTensor::new();
                self.run_dm_paired_8_pref_guest::<R, P>(
                    device,
                    rows,
                    slab0,
                    |d| on_before_main(d, state),
                    |d, k, p| {
                        k.view().to_dm_view(
                            &mut d.tdma,
                            acc.view_mut().tile::<m![{ Php<I, O, R> }], 1, m![
                                { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
                                { Symbol<C0Rows<I, O, R, 8>> } % 8,
                                O % ({ Nr<I, O, R> })
                            ]>(p),
                        );
                    },
                );
                store_paired_dm_c0_8::<I, O, R, P_OUT, Chips>(device, &acc, &mut output);
            }
        } else if live <= 64 {
            let reg = fill_dm_bcast_64::<I, O, R, P, Chips, Tile>(device, rows);
            let act_scale = load_dm_act_scale_c0::<I, O, R, P, Chips, 64>(device, rows);
            self.finish_paired_with_reg_guest::<R, _, P_OUT, 64>(
                device,
                &reg,
                &act_scale,
                slab0,
                |d| on_before_main(d, state),
                &mut output,
            );
        } else if live <= 128 {
            let reg = fill_dm_bcast_128::<I, O, R, P, Chips, Tile>(device, rows);
            let act_scale = load_dm_act_scale_c0::<I, O, R, P, Chips, 128>(device, rows);
            self.finish_paired_with_reg_guest::<R, _, P_OUT, 128>(
                device,
                &reg,
                &act_scale,
                slab0,
                |d| on_before_main(d, state),
                &mut output,
            );
        } else if const { Passes::<I, O, R>::SIZE == 2 && Half::<R>::SIZE == 128 && R::SIZE == 8 * 128 }
        {
            self.run_hbm_blocks_paired_pref::<R, P>(device, &rows.hbm, slab0, &mut output.hbm);
        } else if const {
            Passes::<I, O, R>::SIZE.is_multiple_of(2)
                && Half::<R>::SIZE == 128
                && R::SIZE == 8 * 128
        } {
            self.run_hbm_blocks_paired::<R, P>(device, &rows.hbm, &mut output.hbm);
        } else {
            let mut sink = Output(&mut output.hbm);
            self.run_hbm_blocks::<R, P>(device, &rows.hbm, |d, k, b, p| {
                sink.store(d, k, (b, p));
            });
        }
        if live <= 128 {
            on_after_dm(device, state);
        } else {
            on_after_hbm(device, state);
        }
        output
    }

    pub(crate) fn forward_dm_down_rows<R: AxisName, const P: usize, const P_OUT: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        slab0: &Fp8Slab<I, O, R, Chips, Tile>,
        live: usize,
    ) -> DmRows<R, O, P_OUT, Chips> {
        let mut output = DmRows::<R, O, P_OUT, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        if const { !Passes::<I, O, R>::SIZE.is_multiple_of(2) } {
            if live <= 128 {
                let (c0, s0) = load_quantized_dm_owned::<I, O, R, P, Chips, Tile>(device, rows, 0);
                let reg = fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(device, c0.view());
                let act = load_act_scale_vrf_view::<I, O, R, Chips, _>(device, s0.view());
                let mut acc: DmTensor<
                    bf16,
                    Chips,
                    Cluster<R>,
                    super::Kept<I, O, R>,
                    m![O / ({ Np<I, O, R> }), { B<R> } % 8, O % ({ Nr<I, O, R> })],
                > = DmTensor::new();
                let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                let _ = slab0;
                let passes = <Passes<I, O, R> as AxisName>::SIZE;
                #[unroll]
                for pass in 0..passes {
                    let slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &reg, &act, kept.view_mut());
                    kept.view().to_dm_view(
                        &mut device.tdma,
                        acc.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                            O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                            { B<R> } % 8,
                            O % ({ Nr<I, O, R> })
                        ]>(pass),
                    );
                }
                store_unpaired_dm::<I, O, R, P_OUT, Chips>(device, &acc, &mut output);
            } else {
                let mut sink = Output(&mut output.hbm);
                self.run_hbm_blocks::<R, P>(device, rows, |d, k, b, p| {
                    sink.store(d, k, (b, p));
                });
            }
            return output;
        }
        if live <= 8 {
            let (reg, act_scale) =
                load_quantized_paired_c0::<I, O, R, P, Chips, Tile, 8>(device, rows);
            if const { Passes::<I, O, R>::SIZE == 2 } {
                self.run_paired_with_reg::<R, _, 8>(device, &reg, &act_scale, slab0, |d, k, _p| {
                    store_paired_pass_dm_c0_8::<I, O, R, P_OUT, Chips>(d, k, &mut output);
                });
            } else {
                let mut acc: PairedKeptDm<I, O, R, Chips, 8> = DmTensor::new();
                self.run_paired_with_reg::<R, _, 8>(device, &reg, &act_scale, slab0, |d, k, p| {
                    k.view().to_dm_view(
                        &mut d.tdma,
                        acc.view_mut().tile::<m![{ Php<I, O, R> }], 1, m![
                            { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
                            { Symbol<C0Rows<I, O, R, 8>> } % 8,
                            O % ({ Nr<I, O, R> })
                        ]>(p),
                    );
                });
                store_paired_dm_c0_8::<I, O, R, P_OUT, Chips>(device, &acc, &mut output);
            }
        } else if live <= 32 {
            let (reg, act_scale) =
                load_quantized_paired_c0::<I, O, R, P, Chips, Tile, 32>(device, rows);
            self.finish_paired_with_reg::<R, _, P_OUT, 32>(
                device,
                &reg,
                &act_scale,
                slab0,
                &mut output,
            );
        } else if live <= 64 {
            let (reg, act_scale) =
                load_quantized_paired_c0::<I, O, R, P, Chips, Tile, 64>(device, rows);
            self.finish_paired_with_reg::<R, _, P_OUT, 64>(
                device,
                &reg,
                &act_scale,
                slab0,
                &mut output,
            );
        } else if live <= 128 {
            let (reg, act_scale) =
                load_quantized_paired_c0::<I, O, R, P, Chips, Tile, 128>(device, rows);
            self.finish_paired_with_reg::<R, _, P_OUT, 128>(
                device,
                &reg,
                &act_scale,
                slab0,
                &mut output,
            );
        } else if const { Passes::<I, O, R>::SIZE == 2 && Half::<R>::SIZE == 128 && R::SIZE == 8 * 128 }
        {
            self.run_hbm_blocks_paired_pref::<R, P>(device, rows, slab0, &mut output.hbm);
        } else if const {
            Passes::<I, O, R>::SIZE.is_multiple_of(2)
                && Half::<R>::SIZE == 128
                && R::SIZE == 8 * 128
        } {
            self.run_hbm_blocks_paired::<R, P>(device, rows, &mut output.hbm);
        } else {
            let mut sink = Output(&mut output.hbm);
            self.run_hbm_blocks::<R, P>(device, rows, |d, k, b, p| {
                sink.store(d, k, (b, p));
            });
        }
        output
    }
}

fn store_unpaired_dm<I: AxisName, O: AxisName, R: AxisName, const P_OUT: usize, Chips: M>(
    device: &mut Device,
    kept: &DmTensor<
        bf16,
        Chips,
        Cluster<R>,
        super::Kept<I, O, R>,
        m![O / ({ Np<I, O, R> }), { B<R> } % 8, O % ({ Nr<I, O, R> })],
    >,
    output: &mut DmRows<R, O, P_OUT, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    let cl0 = kept.view().cluster_tile::<Cluster<R>, 1, m![
        { B<R> } / ({ Hr<R> }) = 1 # ({ B<R> } / ({ Hr<R> }))
    ]>(0);
    // SAFETY: `DmHalf2 * DmRowGrp8 * DmLane8 == 128 == Half<R>`; Cluster 0 holds rows `0..128`.
    let dst = unsafe {
        output.dm.view_mut().reshape::<
            Chips,
            m![2],
            m![{ B<R> } % ({ Hr<R> }) % 64 / 8, O / ({ Kc<O, P_OUT> })],
            m![{ B<R> } % ({ Hr<R> }) / 64, { B<R> } % 8, O % ({ Kc<O, P_OUT> })],
        >()
    };
    cl0.to_dm_view(&mut device.tdma, dst);
}

pub(crate) fn prefetch_slab0_for<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    weight: &PackedFp8<'_, I, O, Chips, Tile>,
    live: usize,
) -> Fp8Slab<I, O, R, Chips, Tile> {
    if const { !Passes::<I, O, R>::SIZE.is_multiple_of(2) } {
        Fp8Slab {
            codes: DmTensor::new(),
        }
    } else if const { Passes::<I, O, R>::SIZE == 2 } {
        prefetch_slab0_always::<I, O, R, Chips, Tile>(device, weight)
    } else {
        prefetch_slab0::<I, O, R, Chips, Tile>(device, weight, live)
    }
}

impl<'a, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    !Op<Begin<(&'a mut Fp8Slab<In, Out, R, Chips, Tile>, usize)>>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
{
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        Begin<(&'a mut Fp8Slab<In, Out, R, Chips, Tile>, usize)>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        Begin((dst, live)): Begin<(&'a mut Fp8Slab<In, Out, R, Chips, Tile>, usize)>,
    ) {
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main),
                "Fp8Slab prefetch executes on Tdma or Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Fp8Slab prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Fp8Slab prefetch requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        if const { Passes::<In, Out, R>::SIZE.is_multiple_of(2) } {
            if const { PairedHalfPasses::<In, Out, R>::SIZE == 1 } || live <= 128 {
                // SAFETY: `Out` splits evenly into `2` cluster halves, each holding `HalfPasses` passes.
                let c_src = unsafe {
                    weight.codes.view().reshape::<Chips, m![
                        Out / ({ Pho<Out> }),
                        { Php<In, Out, R> },
                        Out % ({ Pnp<In, Out, R> }) / ({ Pb<In, Out, Tile> }),
                        In / ({ Ks<In, Out, Tile> }),
                        Out % ({ Pb<In, Out, Tile> }) / ({ Po<In, Out, Tile> }),
                        In % ({ Ks<In, Out, Tile> }) / ({ Pk<In, Out, Tile> }),
                        Out % ({ Po<In, Out, Tile> }),
                        In % ({ Pk<In, Out, Tile> })
                    ]>()
                }
                .tile::<m![{ Php<In, Out, R> }], 1, m![
                    Out / ({ Pho<Out> }),
                    { Php<In, Out, R> } = 1 # ({ Php<In, Out, R> }),
                    Out % ({ Pnp<In, Out, R> }) / ({ Pb<In, Out, Tile> }),
                    In / ({ Ks<In, Out, Tile> }),
                    Out % ({ Pb<In, Out, Tile> }) / ({ Po<In, Out, Tile> }),
                    In % ({ Ks<In, Out, Tile> }) / ({ Pk<In, Out, Tile> }),
                    Out % ({ Po<In, Out, Tile> }),
                    In % ({ Pk<In, Out, Tile> })
                ]>(0);
                // SAFETY: `PairedCluster<Out>` matches `m![2]` clusters for pass 0.
                let c_dst = unsafe {
                    dst.codes
                        .view_mut()
                        .reshape::<Chips, PairedCluster<Out>, Slices<In, Out, R>, m![
                            Out % ({ Ns<In, Out, R> }) / ({ Po<In, Out, Tile> }),
                            In % ({ Ks<In, Out, R> }) / ({ Pk<In, Out, Tile> }),
                            Out % ({ Po<In, Out, Tile> }),
                            In % ({ Pk<In, Out, Tile> })
                        ]>()
                };
                c_src.to_dm_view(&mut device.tdma, c_dst);
            }
        }
    }
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
> Module<Begin<(&'a mut Fp8Slab<In, Out, R, Chips, Tile>, usize)>, PlainEnvArg, &mut ()>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = ();

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Begin<(&'a mut Fp8Slab<In, Out, R, Chips, Tile>, usize)>,
    ) {
        Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Prefetches pass-0 FP8 weight codes (type `R` inferred from `&DmRows<R, ...>`).
impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
> !Op<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
{
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (Fp8Slab<In, Out, R, Chips, Tile>, ());

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        Begin((_, live)): Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main),
                "Fp8Slab prefetch executes on Tdma or Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Fp8Slab prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Fp8Slab prefetch requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        (
            prefetch_slab0_for::<In, Out, R, Chips, Tile>(device, &weight, live),
            (),
        )
    }
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
> Module<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>, PlainEnvArg, &mut ()>
    for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (Fp8Slab<In, Out, R, Chips, Tile>, ());

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
> !Op<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
{
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (Fp8Slab<In, Out, R, Chips, Tile>, ());

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        Begin((_, live)): Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
    ) -> (Fp8Slab<In, Out, R, Chips, Tile>, ()) {
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main),
                "Fp8Slab prefetch executes on Tdma or Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Fp8Slab prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Fp8Slab prefetch requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        (
            prefetch_slab0_for::<In, Out, R, Chips, Tile>(device, &weight, live),
            (),
        )
    }
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
> Module<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>, PlainEnvArg, &mut ()>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (Fp8Slab<In, Out, R, Chips, Tile>, ());

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
    ) -> (Fp8Slab<In, Out, R, Chips, Tile>, ()) {
        Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<'a, In: AxisName, Out: AxisName, R: AxisName, W0: AxisName, Chips: M, W, S, Tile: AxisName>
    !Op<Begin<(&'a HbmTensor<bf16, Chips, m![R, W0]>, usize)>>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
{
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        Begin<(&'a HbmTensor<bf16, Chips, m![R, W0]>, usize)>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (Fp8Slab<In, Out, R, Chips, Tile>, ());

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        Begin((_, live)): Begin<(&'a HbmTensor<bf16, Chips, m![R, W0]>, usize)>,
    ) -> (Fp8Slab<In, Out, R, Chips, Tile>, ()) {
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main),
                "Fp8Slab prefetch executes on Tdma or Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Fp8Slab prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Fp8Slab prefetch requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        (
            prefetch_slab0_for::<In, Out, R, Chips, Tile>(device, &weight, live),
            (),
        )
    }
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    W0: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
> Module<Begin<(&'a HbmTensor<bf16, Chips, m![R, W0]>, usize)>, PlainEnvArg, &mut ()>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (Fp8Slab<In, Out, R, Chips, Tile>, ());

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Begin<(&'a HbmTensor<bf16, Chips, m![R, W0]>, usize)>,
    ) -> (Fp8Slab<In, Out, R, Chips, Tile>, ()) {
        Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    !Op<(
        &'x Fp8Slab<In, Out, R, Chips, Tile>,
        &'x DmQuantized<R, In, P, Chips>,
        usize,
    )> for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
{
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            &'x DmQuantized<R, In, P, Chips>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (slab0, input, live): (
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            &'x DmQuantized<R, In, P, Chips>,
            usize,
        ),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "FP8 row projection executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "FP8 row projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "FP8 row projection requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_dm_to_hbm_pref(device, input, slab0, live, &mut output);
        output
    }
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            &'x DmQuantized<R, In, P, Chips>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            &'x DmQuantized<R, In, P, Chips>,
            usize,
        ),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// DM-resident input -> HBM output (`qkv_proj`).
impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    !Op<(&'x DmQuantized<R, In, P, Chips>, usize)>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
{
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&'x DmQuantized<R, In, P, Chips>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, live): (&'x DmQuantized<R, In, P, Chips>, usize),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "FP8 row projection executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "FP8 row projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "FP8 row projection requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut output = HbmTensor::new();
        weight.forward_dm_to_hbm(device, input, live, &mut output);
        output
    }
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
> Module<(&'x DmQuantized<R, In, P, Chips>, usize), PlainEnvArg, &mut ()>
    for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&'x DmQuantized<R, In, P, Chips>, usize),
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// DM-resident input + prefetched pass-0 codes -> `DmRows` output (`o_proj`).
impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    !Op<(
        &'x DmQuantized<R, In, P, Chips>,
        &'x Fp8Slab<In, Out, R, Chips, Tile>,
        usize,
    )> for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
{
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x DmQuantized<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = DmRows<R, Out, 32, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, slab0, live): (
            &'x DmQuantized<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "DM FP8 row projection executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "DM FP8 row projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "DM FP8 row projection requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        weight.forward_dm_to_dm_rows::<R, P, 32>(device, input, slab0, live)
    }
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &'x DmQuantized<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = DmRows<R, Out, 32, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x DmQuantized<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    !Op<(
        &'x QuantizedRows<R, In, P, Chips>,
        &'x Fp8Slab<In, Out, R, Chips, Tile>,
        usize,
    )> for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
{
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x QuantizedRows<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = DmRows<R, Out, 32, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, slab0, live): (
            &'x QuantizedRows<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "DM FP8 row projection executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "DM FP8 row projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "DM FP8 row projection requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        weight.forward_dm_down_rows::<R, P, 32>(device, input, slab0, live)
    }
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &'x QuantizedRows<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = DmRows<R, Out, 32, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x QuantizedRows<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'a,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    const MODE: usize,
>
    Op<
        Begin<(
            &'a mut Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
            SliceMode<MODE>,
        )>,
    > for Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        Begin((dst, live, _)): Begin<(
            &'a mut Fp8Slab<In, Out, R, Chips, Tile>,
            usize,
            SliceMode<MODE>,
        )>,
    ) {
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        if const { PairedHalfPasses::<In, Out, R>::SIZE == 1 } || live <= 128 {
            prefetch_slab0_into::<In, Out, R, Chips, Tile, MODE>(device, &weight, dst);
        }
    }
}

impl<
    'a,
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const P: usize,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    Guest,
    GSlab,
>
    Op<(
        &'x DmQuantized<R, In, P, Chips>,
        &'x Fp8Slab<In, Out, R, Chips, Tile>,
        &'a DmRows<R, W0, P0, Chips>,
        &'x Guest,
        usize,
    )> for Dm<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
    GSlab: Default,
    Guest: for<'s> Module<
            Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
            Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>,
            &'s mut (),
            Output = (GSlab, ()),
        > + for<'b> Op<Begin<(&'b mut GSlab, usize, SliceMode<0>)>, Output = ()>
        + for<'b> Op<Begin<(&'b mut GSlab, usize, SliceMode<1>)>, Output = ()>
        + for<'b> Op<Begin<(&'b mut GSlab, usize, SliceMode<2>)>, Output = ()>,
{
    type Output = (DmRows<R, Out, 32, Chips>, GSlab);

    fn forward(
        &self,
        device: &mut Device,
        (input, slab0, _res, guest, live): (
            &'x DmQuantized<R, In, P, Chips>,
            &'x Fp8Slab<In, Out, R, Chips, Tile>,
            &'a DmRows<R, W0, P0, Chips>,
            &'x Guest,
            usize,
        ),
    ) -> Self::Output {
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut next = GSlab::default();
        let out = weight.forward_dm_to_dm_rows_guest::<R, P, 32, GSlab>(
            device,
            input,
            slab0,
            live,
            &mut next,
            |d, s| Op::forward(guest, d, Begin((s, live, SliceMode::<0>))),
            |d, s| Op::forward(guest, d, Begin((s, live, SliceMode::<1>))),
            |d, s| Op::forward(guest, d, Begin((s, live, SliceMode::<2>))),
        );
        (out, next)
    }
}

fn prefetch_slab0_half<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const HALF: usize,
>(
    device: &mut Device,
    weight: &PackedFp8<'_, I, O, Chips, Tile>,
    dst: &mut Fp8Slab<I, O, R, Chips, Tile>,
) {
    // SAFETY: `Ns` splits into two `Hns` element halves across all 512 slices (`100%` BW).
    let c_src = unsafe {
        weight.codes.view().reshape::<Chips, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> },
            O % ({ Pnp<I, O, R> }) / ({ Ns<I, O, R> }),
            O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> }),
            O % ({ Hns<I, O, R> }) / ({ Pb<I, O, Tile> }),
            I / ({ Ks<I, O, Tile> }),
            O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ]>()
    }
    .tile::<m![{ Php<I, O, R> }], 1, m![
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> }) / ({ Ns<I, O, R> }),
        O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> }),
        O % ({ Hns<I, O, R> }) / ({ Pb<I, O, Tile> }),
        I / ({ Ks<I, O, Tile> }),
        O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(0)
    .tile::<m![O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> })], 1, m![
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> }) / ({ Ns<I, O, R> }),
        O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> }) = 1 # 2,
        O % ({ Hns<I, O, R> }) / ({ Pb<I, O, Tile> }),
        I / ({ Ks<I, O, Tile> }),
        O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(HALF);
    // SAFETY: `O % Ns / Po` splits into `[2, Hns / Po]` keeping all 512 slices active.
    let c_dst = unsafe {
        dst.codes
            .view_mut()
            .reshape::<Chips, PairedCluster<O>, Slices<I, O, R>, m![
                O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> }),
                O % ({ Hns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>()
    }
    .tile::<m![O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> })], 1, m![
        O % ({ Ns<I, O, R> }) / ({ Hns<I, O, R> }) = 1 #{!} 2,
        O % ({ Hns<I, O, R> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(HALF);
    c_src.to_dm_view(&mut device.tdma, c_dst);
}

fn prefetch_slab0_quarter<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const Q: usize,
>(
    device: &mut Device,
    weight: &PackedFp8<'_, I, O, Chips, Tile>,
    dst: &mut Fp8Slab<I, O, R, Chips, Tile>,
) {
    // SAFETY: `Ns` splits into four `Qns` element quarters across all 512 slices (`100%` BW).
    let c_src = unsafe {
        weight.codes.view().reshape::<Chips, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> },
            O % ({ Pnp<I, O, R> }) / ({ Ns<I, O, R> }),
            O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> }),
            O % ({ Qns<I, O, R> }) / ({ Pb<I, O, Tile> }),
            I / ({ Ks<I, O, Tile> }),
            O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ]>()
    }
    .tile::<m![{ Php<I, O, R> }], 1, m![
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> }) / ({ Ns<I, O, R> }),
        O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> }),
        O % ({ Qns<I, O, R> }) / ({ Pb<I, O, Tile> }),
        I / ({ Ks<I, O, Tile> }),
        O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(0)
    .tile::<m![O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> })], 1, m![
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> }) / ({ Ns<I, O, R> }),
        O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> }) = 1 # 4,
        O % ({ Qns<I, O, R> }) / ({ Pb<I, O, Tile> }),
        I / ({ Ks<I, O, Tile> }),
        O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(Q);
    // SAFETY: `O % Ns / Po` splits into `[4, Qns / Po]` keeping all 512 slices active.
    let c_dst = unsafe {
        dst.codes
            .view_mut()
            .reshape::<Chips, PairedCluster<O>, Slices<I, O, R>, m![
                O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> }),
                O % ({ Qns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>()
    }
    .tile::<m![O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> })], 1, m![
        O % ({ Ns<I, O, R> }) / ({ Qns<I, O, R> }) = 1 #{!} 4,
        O % ({ Qns<I, O, R> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(Q);
    c_src.to_dm_view(&mut device.tdma, c_dst);
}

#[inline(always)]
pub(crate) fn prefetch_slab0_into<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const MODE: usize,
>(
    device: &mut Device,
    weight: &PackedFp8<'_, I, O, Chips, Tile>,
    dst: &mut Fp8Slab<I, O, R, Chips, Tile>,
) {
    if const { MODE == 2 } {
        // SAFETY: `O` splits evenly into `2` cluster halves, each holding `HalfPasses` passes.
        let c_src = unsafe {
            weight.codes.view().reshape::<Chips, m![
                O / ({ Pho<O> }),
                { Php<I, O, R> },
                O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>()
        }
        .tile::<m![{ Php<I, O, R> }], 1, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
            O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
            I / ({ Ks<I, O, Tile> }),
            O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ]>(0);
        // SAFETY: `PairedCluster<O>` matches `m![2]` clusters for pass 0.
        let c_dst = unsafe {
            dst.codes
                .view_mut()
                .reshape::<Chips, PairedCluster<O>, Slices<I, O, R>, m![
                    O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
        };
        c_src.to_dm_view(&mut device.tdma, c_dst);
    } else if const { MODE == 0 } {
        prefetch_slab0_half::<I, O, R, Chips, Tile, 0>(device, weight, dst);
    } else if const { MODE == 1 } {
        prefetch_slab0_half::<I, O, R, Chips, Tile, 1>(device, weight, dst);
    } else if const { MODE == 3 } {
        prefetch_slab0_half::<I, O, R, Chips, Tile, 0>(device, weight, dst);
        prefetch_slab0_quarter::<I, O, R, Chips, Tile, 2>(device, weight, dst);
    } else {
        prefetch_slab0_quarter::<I, O, R, Chips, Tile, 3>(device, weight, dst);
    }
}

pub(crate) fn prefetch_slab0_always<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    weight: &PackedFp8<'_, I, O, Chips, Tile>,
) -> Fp8Slab<I, O, R, Chips, Tile> {
    assert!(<Passes<I, O, R> as AxisName>::SIZE.is_multiple_of(2));
    assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    assert!(Half::<R>::SIZE == 128);
    // SAFETY: `O` splits evenly into `2` cluster halves, each holding `HalfPasses` passes.
    let c_src = unsafe {
        weight.codes.view().reshape::<Chips, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> },
            O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
            I / ({ Ks<I, O, Tile> }),
            O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ]>()
    }
    .tile::<m![{ Php<I, O, R> }], 1, m![
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
        I / ({ Ks<I, O, Tile> }),
        O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ]>(0);
    let loaded: DmTensor<
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![
            O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ],
    > = c_src.to_dm(&mut device.tdma);
    // SAFETY: `PairedCluster<O>` matches `m![2]` clusters for pass 0.
    let codes = unsafe { loaded.reshape() };
    Fp8Slab { codes }
}

pub(crate) fn prefetch_slab0<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    weight: &PackedFp8<'_, I, O, Chips, Tile>,
    live: usize,
) -> Fp8Slab<I, O, R, Chips, Tile> {
    assert!(<Passes<I, O, R> as AxisName>::SIZE.is_multiple_of(2));
    assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    assert!(Half::<R>::SIZE == 128);
    let mut codes = DmTensor::new();
    if live <= 128 {
        // SAFETY: `O` splits evenly into `2` cluster halves, each holding `HalfPasses` passes.
        let c_src = unsafe {
            weight.codes.view().reshape::<Chips, m![
                O / ({ Pho<O> }),
                { Php<I, O, R> },
                O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>()
        }
        .tile::<m![{ Php<I, O, R> }], 1, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
            O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
            I / ({ Ks<I, O, Tile> }),
            O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ]>(0);
        // SAFETY: `PairedCluster<O>` matches `m![2]` clusters for pass 0.
        let c_dst = unsafe {
            codes
                .view_mut()
                .reshape::<Chips, PairedCluster<O>, Slices<I, O, R>, m![
                    O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
        };
        c_src.to_dm_view(&mut device.tdma, c_dst);
    }
    Fp8Slab { codes }
}

fn load_paired_scales0<I: AxisName, O: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    scales_hbm: &HbmTensor<f32, Chips, m![O]>,
) -> PairedScaleDm<I, O, R, Chips, C0> {
    // SAFETY: per-channel scales split into `[2, HalfPasses, Np]`, loading only `C0 / 8` active groups.
    unsafe {
        scales_hbm
            .view()
            .reshape::<Chips, m![O / ({ Pho<O> }), { Php<I, O, R> }, O % ({ Pnp<I, O, R> })]>()
    }
    .tile::<m![{ Php<I, O, R> }], 1, m![
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> })
    ]>(0)
    .to_dm(&mut device.tdma)
}

fn load_dm_act_scale_c0_8<I: AxisName, O: AxisName, R: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    input: &DmQuantized<R, I, P, Chips>,
) -> VrfTensor<
    f32,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, 8>,
    m![{ Symbol<C0Rows<I, O, R, 8>> } % 8],
> {
    let mut gathered: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # DmRowGrp8, { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })],
        m![{ Symbol<C0Rows<I, O, R, 8>> } % 8, 1 # 8],
    > = DmTensor::new();
    // SAFETY: for `C0 = 8`, `DmRowGrp8` holds 1 scale (`# 8` = 32 B aligned) per slice; gather into slice 0.
    unsafe {
        input
            .scales
            .view()
            .slice_tile::<m![{ Symbol<DmParts<P>> }], 1, m![
                DmRowGrp8,
                { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })
            ]>(0)
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ Symbol<C0Rows<I, O, R, 8>> } % 8, { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })],
                m![DmHalf2 = 1 # DmHalf2, 1 # 8],
            >()
    }
    .to_dm_view(&mut device.tdma, gathered.view_mut());
    let packed: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # DmRowGrp8, { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })],
        m![{ Symbol<C0Rows<I, O, R, 8>> } % 8],
    > = device
        .main
        .begin(gathered.view())
        .fetch::<m![{ Symbol<C0Rows<I, O, R, 8>> } % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<C0Rows<I, O, R, 8>> } % 8], m![1 # 8]>()
        .transpose::<m![{ Symbol<C0Rows<I, O, R, 8>> } % 8 / 2], m![{ Symbol<C0Rows<I, O, R, 8>> } % 2 # 8]>()
        .commit_trim::<m![{ Symbol<C0Rows<I, O, R, 8>> } % 2]>()
        .commit();
    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        PairedKept<I, O, R, 8>,
        m![{ Symbol<C0Rows<I, O, R, 8>> } % 8],
    > = DmTensor::new();
    packed
        .view()
        .to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let row_scales: PairedActScaleDm<I, O, R, Chips, 8> = unsafe { scales_bcast.reshape() };
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<I, O, R, 8>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<I, O, R, 8>> } % 8]>()
        .to_vrf()
}

fn load_dm_act_scale_c0<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    input: &DmQuantized<R, I, P, Chips>,
) -> VrfTensor<
    f32,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, C0>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
> {
    type Cs<const N: usize> = Symbol<Fp8C0Span<N>>;
    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    > = DmTensor::new();
    // SAFETY: slice 0 of `DmParts<P>` holds 32-B aligned `m![8]` row scales.
    let src_scales = unsafe {
        input
            .scales
            .view()
            .slice_tile::<m![{ Symbol<DmParts<P>> }], 1, m![
                DmRowGrp8,
                { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })
            ]>(0)
            .reshape::<Chips, m![2], m![
                { Symbol<C0Rows<I, O, R, C0>> } % ({ Cs<C0> }) / 8 # DmRowGrp8,
                { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })
            ], m![{ Symbol<C0Rows<I, O, R, C0>> } / ({ Cs<C0> }) # DmHalf2, { Symbol<C0Rows<I, O, R, C0>> } % 8]>(
            )
    };
    src_scales.to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let row_scales: PairedActScaleDm<I, O, R, Chips, C0> = unsafe { scales_bcast.reshape() };
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .to_vrf()
}

fn fill_dm_c0_8<I: AxisName, O: AxisName, R: AxisName, const P: usize, Chips: M, Tile: AxisName>(
    device: &mut Device,
    input: &DmQuantized<R, I, P, Chips>,
) -> PairedFp8Register<I, O, R, Chips, Tile, 8> {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    let mut coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, 8>> }, I % ({ Ks<I, O, R> })],
    > = DmTensor::new();
    // SAFETY: for `C0 = 8`, `DmRowGrp8` holds 1 row/slice (`32 KB/cl` total -> `0.3 us` `StoS`).
    let src_codes = unsafe {
        input
            .codes
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, I % ({ Kc<I, P> })]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ Symbol<C0Rows<I, O, R, 8>> } % 8, I / ({ Kc<I, P> })],
                m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, I % ({ Kc<I, P> })],
            >()
    };
    src_codes.to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let coded: DmTensor<
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, 8>> }, I % ({ Ks<I, O, R> })],
    > = unsafe { coded_bcast.reshape() };
    device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, 8>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 8>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, 8>> })
        ], m![
            { Symbol<C0Rows<I, O, R, 8>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, 8>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<I, O, R, 8>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 8>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, 8>> })
        ], m![
            { Symbol<C0Rows<I, O, R, 8>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, 8>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .to_trf()
}

fn fill_dm_c0_32<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, I, P, Chips>,
) -> PairedFp8Register<I, O, R, Chips, Tile, 32> {
    type Cs = Symbol<Fp8C0Span<32>>;
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    let mut coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, 32>> }, I % ({ Ks<I, O, R> })],
    > = DmTensor::new();
    let src_codes = unsafe {
        input.codes.view().reshape::<
            Chips,
            m![2],
            m![{ Symbol<C0Rows<I, O, R, 32>> } % ({ Cs }) / 8 # DmRowGrp8, I / ({ Kc<I, P> })],
            m![{ Symbol<C0Rows<I, O, R, 32>> } / ({ Cs }) # DmHalf2, { Symbol<C0Rows<I, O, R, 32>> } % 8, I % ({ Kc<I, P> })],
        >()
    };
    src_codes.to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let coded: DmTensor<
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, 32>> }, I % ({ Ks<I, O, R> })],
    > = unsafe { coded_bcast.reshape() };
    device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, 32>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 32>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, 32>> })
        ], m![
            { Symbol<C0Rows<I, O, R, 32>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, 32>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<I, O, R, 32>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 32>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, 32>> })
        ], m![
            { Symbol<C0Rows<I, O, R, 32>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, 32>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .to_trf()
}

/// Zero-`StoS` `sub` `Broadcast1` for `C0 = 64` (issued BEFORE `act_scale` TDMA so it overlaps `slab0`!).
fn fill_dm_bcast_64<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, I, P, Chips>,
) -> TrfTensor<
    f8e4m3,
    Chips,
    PairedCluster<O>,
    Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, 64>> } % 8],
    m![
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        { Symbol<C0Rows<I, O, R, 64>> } / 8,
        I % ({ Pk<I, O, Tile> })
    ],
> {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    let src = unsafe {
        input
            .codes
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, I % ({ Kc<I, P> })]>(0)
            .reshape::<
                Chips,
                PairedCluster<O>,
                m![{ Symbol<C0Rows<I, O, R, 64>> } / 8, I / ({ Kc<I, P> })],
                m![DmHalf2 = 1 # DmHalf2, { Symbol<C0Rows<I, O, R, 64>> } % 8, I % ({ Kc<I, P> })],
            >()
    };
    device
        .sub
        .begin(src)
        .fetch::<m![{ Symbol<C0Rows<I, O, R, 64>> } % 8, I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })], m![
            I % ({ Pk<I, O, Tile> })
        ]>()
        .switch::<Slices<I, O, R>, m![
            { Symbol<C0Rows<I, O, R, 64>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 64>> } / 8
        ]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![
            { Symbol<C0Rows<I, O, R, 64>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 64>> } / 8
        ], m![I % ({ Pk<I, O, Tile> })]>()
        .to_trf()
}

/// Zero-`StoS` `sub` `Broadcast1` for `C0 = 128` (issued BEFORE `act_scale` TDMA so it overlaps `slab0`!).
fn fill_dm_bcast_128<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, I, P, Chips>,
) -> TrfTensor<
    f8e4m3,
    Chips,
    PairedCluster<O>,
    Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, 128>> } % 8],
    m![
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        { Symbol<C0Rows<I, O, R, 128>> } / 64,
        { Symbol<C0Rows<I, O, R, 128>> } % 64 / 8,
        I % ({ Pk<I, O, Tile> })
    ],
> {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    let src = unsafe {
        input.codes.view().reshape::<
            Chips,
            PairedCluster<O>,
            m![{ Symbol<C0Rows<I, O, R, 128>> } % 64 / 8, I / ({ Kc<I, P> })],
            m![{ Symbol<C0Rows<I, O, R, 128>> } / 64, { Symbol<C0Rows<I, O, R, 128>> } % 8, I % ({ Kc<I, P> })],
        >()
    };
    device
        .sub
        .begin(src)
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, 128>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 128>> } / 64
        ], m![I % ({ Pk<I, O, Tile> })]>()
        .switch::<Slices<I, O, R>, m![
            { Symbol<C0Rows<I, O, R, 128>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 128>> } / 64,
            { Symbol<C0Rows<I, O, R, 128>> } % 64 / 8
        ]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![
            { Symbol<C0Rows<I, O, R, 128>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 128>> } / 64,
            { Symbol<C0Rows<I, O, R, 128>> } % 64 / 8
        ], m![I % ({ Pk<I, O, Tile> })]>()
        .to_trf()
}

fn contract_paired_generic<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    Tr: M,
    E: M,
    const C0: usize,
>(
    device: &mut Device,
    codes: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![
            O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ],
    >,
    scale_dm: DmTensorView<
        '_,
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![O % ({ Nr<I, O, R> })],
    >,
    register: &TrfTensor<
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        Tr,
    >,
    act_scale: &VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    >,
    kept: DmTensorViewMut<'_, bf16, Chips, PairedCluster<O>, PairedKept<I, O, R, C0>, E>,
) {
    type Wf<I0, O0, T0> = Symbol<Fp8WeightFetchOut<I0, O0, T0>>;
    type Cf<I0, O0, T0> = Symbol<Fp8CollectOut<I0, O0, T0>>;
    let weight_scale: VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    > = device
        .sub
        .begin(scale_dm)
        .fetch::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .collect::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .to_vrf();
    let sums = device
        .main
        .begin(codes)
        .fetch::<
            m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }), O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })],
            m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .collect::<
            m![(O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })), O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })],
            m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .contract_outer::<
            m![
                O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                { Symbol<C0Rows<I, O, R, C0>> } / 8
            ],
            m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![O % ({ Po<I, O, Tile> })]>()
        .contract_time::<m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), { Symbol<C0Rows<I, O, R, C0>> } / 8]>()
        .contract_lane::<C0Folded<I, O, R, Tile, C0>, m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<PairedKept<I, O, R, C0>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { Symbol<C0Rows<I, O, R, C0>> } % 8 / 4],
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .vector_final();
    super::super::kernel::Rounded::tail::<
        _,
        _,
        _,
        _,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        m![O % ({ Nr<I, O, R> }) / 4, { Symbol<C0Rows<I, O, R, C0>> } % 8],
        m![O % 4],
        _,
        _,
    >(sums, kept);
}
fn store_paired_dm_c0_8<I: AxisName, O: AxisName, R: AxisName, const P_OUT: usize, Chips: M>(
    device: &mut Device,
    paired: &PairedKeptDm<I, O, R, Chips, 8>,
    output: &mut DmRows<R, O, P_OUT, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    // SAFETY: for `C0 = 8`, `DmRowGrp8` holds 1 row/slice (`256/256` slices active for `post_norm`).
    let dst = unsafe {
        output
            .dm
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, O % ({ Kc<O, P_OUT> })]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ Symbol<C0Rows<I, O, R, 8>> } % 8, O / ({ Kc<O, P_OUT> })],
                m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, O % ({ Kc<O, P_OUT> })],
            >()
    };
    let src = unsafe {
        paired.view().reshape::<
            Chips,
            PairedCluster<O>,
            PairedKept<I, O, R, 8>,
            m![O % ({ Pho<O> }) / ({ Pnp<I, O, R> }), { Symbol<C0Rows<I, O, R, 8>> } % 8, O % ({ Nr<I, O, R> })],
        >()
    };
    src.to_dm_view(&mut device.tdma, dst);
}

fn store_paired_dm_rows<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P_OUT: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    paired: &PairedKeptDm<I, O, R, Chips, C0>,
    output: &mut DmRows<R, O, P_OUT, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cs<const N: usize> = Symbol<Fp8C0Span<N>>;
    let dst = unsafe {
        output.dm.view_mut().reshape::<
            Chips,
            m![2],
            m![{ Symbol<C0Rows<I, O, R, C0>> } % ({ Cs<C0> }) / 8 # DmRowGrp8, O / ({ Kc<O, P_OUT> })],
            m![
                { Symbol<C0Rows<I, O, R, C0>> } / ({ Cs<C0> }) # DmHalf2,
                { Symbol<C0Rows<I, O, R, C0>> } % 8,
                O % ({ Kc<O, P_OUT> })
            ],
        >()
    };
    let src = unsafe {
        paired
            .view()
            .reshape::<Chips, PairedCluster<O>, PairedKept<I, O, R, C0>, m![
                O % ({ Pho<O> }) / ({ Pnp<I, O, R> }),
                { Symbol<C0Rows<I, O, R, C0>> } % 8,
                O % ({ Nr<I, O, R> })
            ]>()
    };
    src.to_dm_view(&mut device.tdma, dst);
}

pub(crate) fn store_paired_pass_dm_c0_8<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P_OUT: usize,
    Chips: M,
>(
    device: &mut Device,
    kept: &PairedPassOut<I, O, R, Chips, 8>,
    output: &mut DmRows<R, O, P_OUT, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    // SAFETY: when `Php == 1`, `kept` holds the complete output without `acc` staging.
    let dst = unsafe {
        output
            .dm
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, O % ({ Kc<O, P_OUT> })]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ Symbol<C0Rows<I, O, R, 8>> } % 8, O / ({ Kc<O, P_OUT> })],
                m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, O % ({ Kc<O, P_OUT> })],
            >()
    };
    kept.view().to_dm_view(&mut device.tdma, dst);
}

pub(crate) fn store_paired_pass_dm_rows<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P_OUT: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    kept: &PairedPassOut<I, O, R, Chips, C0>,
    output: &mut DmRows<R, O, P_OUT, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cs<const N: usize> = Symbol<Fp8C0Span<N>>;
    // SAFETY: when `Php == 1`, `kept` holds the complete output without `acc` staging.
    let dst = unsafe {
        output.dm.view_mut().reshape::<
            Chips,
            m![2],
            m![{ Symbol<C0Rows<I, O, R, C0>> } % ({ Cs<C0> }) / 8 # DmRowGrp8, O / ({ Kc<O, P_OUT> })],
            m![
                { Symbol<C0Rows<I, O, R, C0>> } / ({ Cs<C0> }) # DmHalf2,
                { Symbol<C0Rows<I, O, R, C0>> } % 8,
                O % ({ Kc<O, P_OUT> })
            ],
        >()
    };
    kept.view().to_dm_view(&mut device.tdma, dst);
}
