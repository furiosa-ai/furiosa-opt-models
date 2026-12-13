use core::borrow::Borrow;

use furiosa_opt_std::prelude::*;

use super::{ClusterI, DmShardedActQ, DnKs, Hi, Pk, Sharded, ShardedDownSlab};
use crate::ops::linear::rows::dm::{DmHalf2, DmLane8, DmRowGrp8, DmRows};
use crate::ops::linear::rows::dm_fp8::{
    SliceMode, prefetch_slab0_always, prefetch_slab0_into, store_paired_pass_dm_c0_8,
    store_paired_pass_dm_rows,
};
use crate::ops::linear::rows::grouped::{
    C0Rows, PackedFp8, PairedCluster, PairedFillBlock, PairedFp8Register, PairedHalfPasses,
    PairedKept,
};
use crate::ops::linear::rows::{Half, KChunk, Slices};
use crate::ops::linear::{Linear, PackedTile};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::form::fp8;
use crate::tensor::form::grouped::Packets;
use crate::tensor::memory::Dm;
use crate::{Begin, Module, Op};

fn load_paired_act_scale_dm<I: AxisName, O: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    input: &DmShardedActQ<I, O, R, Chips>,
) -> VrfTensor<
    f32,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, C0>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
> {
    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    > = DmTensor::new();
    // SAFETY: `input.scales` block 0 holds `C0` identical global row scales on both clusters (intra-cluster copy).
    let src = unsafe {
        input
            .scales
            .view()
            .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), DmHalf2, DmRowGrp8, DmLane8]>(0)
            .reshape::<Chips, m![2], m![1 # 256], m![1 # (R / 128), { Symbol<C0Rows<I, O, R, C0>> } # 128]>()
    };
    src.to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let row_scales: DmTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    > = unsafe { scales_bcast.reshape() };
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .to_vrf()
}

fn fill_paired_dm_trf<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ DnKs<I, O, R> })],
    >,
) -> PairedFp8Register<I, O, R, Chips, Tile, C0> {
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let coded: DmTensor<
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ DnKs<I, O, R> })],
    > = unsafe { coded_bcast.reshape() };
    device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, C0>> } % 8,
            I % ({ DnKs<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> })
        ], m![
            { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<I, O, R, C0>> } % 8,
            I % ({ DnKs<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> })
        ], m![
            { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .to_trf()
}

fn load_paired_from_dm<I: AxisName, O: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    input: &DmShardedActQ<I, O, R, Chips>,
) -> DmTensor<
    f8e4m3,
    Chips,
    m![2],
    Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ DnKs<I, O, R> })],
> {
    #[derive(Clone, Debug)]
    struct Span<const N: usize>;
    impl<const N: usize> AxisName for Span<N> {
        const NAME: Ident = Ident::new("DownDmSpan");
        const SIZE: usize = if N >= 64 { 64 } else { N };
    }
    let mut coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ DnKs<I, O, R> })],
    > = DmTensor::new();
    // SAFETY: `C0 <= 128` rows sit in block 0 of `input.codes` across `ClusterI<I>`.
    let src = unsafe {
        input
            .codes
            .view()
            .tile::<m![R / 128], 1, m![
                R / 128 = 1 # (R / 128),
                DmHalf2,
                DmLane8,
                I % ({ DnKs<I, O, R> })
            ]>(0)
            .reshape::<Chips, ClusterI<I>, m![
                { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<Span<C0>> }) / 8 # DmRowGrp8,
                I % ({ Hi<I> }) / ({ DnKs<I, O, R> })
            ], m![
                1 # (R / 128),
                { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<Span<C0>> }) # DmHalf2,
                { Symbol<C0Rows<I, O, R, C0>> } % 8,
                I % ({ DnKs<I, O, R> })
            ]>()
    };
    src.to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    coded_bcast
}

fn fill_paired_from_dm<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    input: &DmShardedActQ<I, O, R, Chips>,
) -> PairedFp8Register<I, O, R, Chips, Tile, C0> {
    let coded_bcast = load_paired_from_dm::<I, O, R, Chips, C0>(device, input);
    fill_paired_dm_trf::<I, O, R, Chips, Tile, C0>(device, coded_bcast)
}

fn load_paired_from_hbm<I: AxisName, O: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    input: &DmShardedActQ<I, O, R, Chips>,
) -> DmTensor<
    f8e4m3,
    Chips,
    m![2],
    Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ DnKs<I, O, R> })],
> {
    type Kc<I0> = Symbol<KChunk<I0, 64>>;
    // SAFETY: block 0 holds `C0` rows per K-chunk (`KChunk<I, 64> == DnKs`) for direct 2-cluster HBM multicast.
    unsafe {
        input
            .hbm
            .codes
            .view()
            .tile::<m![R / 128], 1, m![
                R / 128 = 1 # (R / 128),
                I / ({ Kc<I> }),
                R % 128,
                I % ({ Kc<I> })
            ]>(0)
            .reshape::<Chips, m![
                1 # (R / 128),
                I / ({ DnKs<I, O, R> }),
                { Symbol<C0Rows<I, O, R, C0>> } # 128,
                I % ({ DnKs<I, O, R> })
            ]>()
    }
    .to_dm(&mut device.tdma)
}

fn fill_paired_from_hbm<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    input: &DmShardedActQ<I, O, R, Chips>,
) -> PairedFp8Register<I, O, R, Chips, Tile, C0> {
    let coded_bcast = load_paired_from_hbm::<I, O, R, Chips, C0>(device, input);
    fill_paired_dm_trf::<I, O, R, Chips, Tile, C0>(device, coded_bcast)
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
    for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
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
    for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (ShardedDownSlab<In, Out, R, Chips, Tile>, ());

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        Begin((_, _live)): Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main | Context::Sub),
                "Sharded down slab prefetch executes on Tdma, Main, or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Sharded down slab prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Sharded down slab prefetch requires Quant::Inherit or Quant::Fp8"
            );
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.0.affine.weight.0.borrow(),
            scales: self.0.0.affine.weight.1.borrow(),
        };
        (
            prefetch_slab0_always::<In, Out, R, Chips, Tile>(device, &weight),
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
    for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = (ShardedDownSlab<In, Out, R, Chips, Tile>, ());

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

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName>
    !Op<(
        &'x DmShardedActQ<In, Out, R, Chips>,
        &'x ShardedDownSlab<In, Out, R, Chips, Tile>,
        usize,
    )> for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
{
}

impl<
    'x,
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
        (
            &'x DmShardedActQ<In, Out, R, Chips>,
            &'x ShardedDownSlab<In, Out, R, Chips, Tile>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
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
            &'x DmShardedActQ<In, Out, R, Chips>,
            &'x ShardedDownSlab<In, Out, R, Chips, Tile>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Sharded down projection executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Sharded down projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Sharded down projection requires Quant::Inherit or Quant::Fp8"
            );
            assert!(Half::<R>::SIZE == 128);
            assert!(R::SIZE == 8 * 128);
            assert!(PairedHalfPasses::<In, Out, R>::SIZE == 1);
            assert!(KChunk::<In, 64>::SIZE == <DnKs<In, Out, R> as M>::SIZE);
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.0.affine.weight.0.borrow(),
            scales: self.0.0.affine.weight.1.borrow(),
        };
        let mut output = DmRows::<R, Out, 32, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        if live <= 8 {
            let reg = fill_paired_from_dm::<In, Out, R, Chips, Tile, 8>(device, input);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 8>(device, input);
            weight.run_paired_with_reg::<R, _, 8>(device, &reg, &act_sc, slab0, |d, k, _| {
                store_paired_pass_dm_c0_8::<In, Out, R, 32, Chips>(d, k, &mut output);
            });
        } else if live <= 32 {
            let reg = fill_paired_from_hbm::<In, Out, R, Chips, Tile, 32>(device, input);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 32>(device, input);
            weight.run_paired_with_reg::<R, _, 32>(device, &reg, &act_sc, slab0, |d, k, _| {
                store_paired_pass_dm_rows::<In, Out, R, 32, Chips, 32>(d, k, &mut output);
            });
        } else if live <= 64 {
            let reg = fill_paired_from_hbm::<In, Out, R, Chips, Tile, 64>(device, input);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 64>(device, input);
            weight.run_paired_with_reg::<R, _, 64>(device, &reg, &act_sc, slab0, |d, k, _| {
                store_paired_pass_dm_rows::<In, Out, R, 32, Chips, 64>(d, k, &mut output);
            });
        } else if live <= 128 {
            let reg = fill_paired_from_hbm::<In, Out, R, Chips, Tile, 128>(device, input);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 128>(device, input);
            weight.run_paired_with_reg::<R, _, 128>(device, &reg, &act_sc, slab0, |d, k, _| {
                store_paired_pass_dm_rows::<In, Out, R, 32, Chips, 128>(d, k, &mut output);
            });
        } else {
            weight.run_hbm_blocks_paired_pref::<R, 64>(device, &input.hbm, slab0, &mut output.hbm);
        }
        output
    }
}

impl<
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &'x DmShardedActQ<In, Out, R, Chips>,
            &'x ShardedDownSlab<In, Out, R, Chips, Tile>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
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
            &'x DmShardedActQ<In, Out, R, Chips>,
            &'x ShardedDownSlab<In, Out, R, Chips, Tile>,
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
            &'a mut ShardedDownSlab<In, Out, R, Chips, Tile>,
            usize,
            SliceMode<MODE>,
        )>,
    > for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, Out, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        Begin((dst, _live, _)): Begin<(
            &'a mut ShardedDownSlab<In, Out, R, Chips, Tile>,
            usize,
            SliceMode<MODE>,
        )>,
    ) {
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.0.affine.weight.0.borrow(),
            scales: self.0.0.affine.weight.1.borrow(),
        };
        prefetch_slab0_into::<In, Out, R, Chips, Tile, MODE>(device, &weight, dst);
    }
}

impl<
    'a,
    'x,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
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
        &'x DmShardedActQ<In, Out, R, Chips>,
        &'x mut ShardedDownSlab<In, Out, R, Chips, Tile>,
        &'a DmRows<R, W0, P0, Chips>,
        &'x Guest,
        usize,
    )> for Dm<Sharded<Linear<In, Out, Chips, fp8::Rows<m![In], m![Out], W, S, PackedTile<Tile>>>>>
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
            &'x DmShardedActQ<In, Out, R, Chips>,
            &'x mut ShardedDownSlab<In, Out, R, Chips, Tile>,
            &'a DmRows<R, W0, P0, Chips>,
            &'x Guest,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(Half::<R>::SIZE == 128);
            assert!(R::SIZE == 8 * 128);
            assert!(PairedHalfPasses::<In, Out, R>::SIZE == 1);
            assert!(KChunk::<In, 64>::SIZE == <DnKs<In, Out, R> as M>::SIZE);
        }
        let weight = PackedFp8::<In, Out, Chips, Tile> {
            codes: self.0.0.affine.weight.0.borrow(),
            scales: self.0.0.affine.weight.1.borrow(),
        };
        let mut output = DmRows::<R, Out, 32, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        let mut next = GSlab::default();
        if live <= 8 {
            let coded = load_paired_from_dm::<In, Out, R, Chips, 8>(device, input);
            prefetch_slab0_into::<In, Out, R, Chips, Tile, 1>(device, &weight, slab0);
            let reg = fill_paired_dm_trf::<In, Out, R, Chips, Tile, 8>(device, coded);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 8>(device, input);
            weight.run_paired_with_reg_guest::<R, _, 8>(
                device,
                &reg,
                &act_sc,
                slab0,
                |d| Op::forward(guest, d, Begin((&mut next, live, SliceMode::<0>))),
                |d, k, _| store_paired_pass_dm_c0_8::<In, Out, R, 32, Chips>(d, k, &mut output),
            );
        } else if live <= 32 {
            let coded = load_paired_from_hbm::<In, Out, R, Chips, 32>(device, input);
            prefetch_slab0_into::<In, Out, R, Chips, Tile, 1>(device, &weight, slab0);
            let reg = fill_paired_dm_trf::<In, Out, R, Chips, Tile, 32>(device, coded);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 32>(device, input);
            weight.run_paired_with_reg_guest::<R, _, 32>(
                device,
                &reg,
                &act_sc,
                slab0,
                |d| Op::forward(guest, d, Begin((&mut next, live, SliceMode::<0>))),
                |d, k, _| store_paired_pass_dm_rows::<In, Out, R, 32, Chips, 32>(d, k, &mut output),
            );
        } else if live <= 64 {
            let coded = load_paired_from_hbm::<In, Out, R, Chips, 64>(device, input);
            prefetch_slab0_into::<In, Out, R, Chips, Tile, 1>(device, &weight, slab0);
            let reg = fill_paired_dm_trf::<In, Out, R, Chips, Tile, 64>(device, coded);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 64>(device, input);
            weight.run_paired_with_reg_guest::<R, _, 64>(
                device,
                &reg,
                &act_sc,
                slab0,
                |d| Op::forward(guest, d, Begin((&mut next, live, SliceMode::<0>))),
                |d, k, _| store_paired_pass_dm_rows::<In, Out, R, 32, Chips, 64>(d, k, &mut output),
            );
        } else if live <= 128 {
            let reg = fill_paired_from_hbm::<In, Out, R, Chips, Tile, 128>(device, input);
            let act_sc = load_paired_act_scale_dm::<In, Out, R, Chips, 128>(device, input);
            weight.run_paired_with_reg_guest::<R, _, 128>(
                device,
                &reg,
                &act_sc,
                slab0,
                |d| Op::forward(guest, d, Begin((&mut next, live, SliceMode::<2>))),
                |d, k, _| {
                    store_paired_pass_dm_rows::<In, Out, R, 32, Chips, 128>(d, k, &mut output)
                },
            );
        } else {
            weight.run_hbm_blocks_paired_pref_guest::<R, 64>(
                device,
                &input.hbm,
                slab0,
                &mut output.hbm,
                |d| Op::forward(guest, d, Begin((&mut next, live, SliceMode::<2>))),
            );
        }
        if live <= 64 {
            Op::forward(guest, device, Begin((&mut next, live, SliceMode::<1>)));
        }
        (output, next)
    }
}
