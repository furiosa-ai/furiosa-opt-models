//! Chip-local partials summed in canonical FP32 order and scattered across chips, each chip
//! receiving its equal shard of vectors or rows.

use core::borrow::Borrow;
use std::marker::PhantomData;

use super::{
    C, ChipMap, Flat, Local, LocalClusters, LocalSlices, O, OutputScalar, PCIE_THRESHOLD, Passes,
    Pieces, Rows, Win, add_local, resolve_transfer, widen,
};
use crate::ops::linear::grouped_moe::stacked::{
    DownPackets, DownScaleLayout, GuPackets, GuScaleLayout, StackedFp8, StackedSwiGlu,
};
use crate::ops::linear::grouped_moe::{GroupedMoe, WithResidual};
use crate::ops::linear::{KChunk, Linear, QuantizedRows};
use crate::ops::normalization::{
    Lines as NormLines, QuantScaleDm, QuantStagedDm, Tile as NormTile, TilePart, TileParts,
    TileRows, norm_f32_tile, quantize_f32_tile, tile_feature,
};
use crate::ops::routing::Routes;
use crate::ops::vector::Zip;
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::form::{Weight, fp8, grouped::Packets};
use crate::tensor::{
    live::{Live, Small},
    parallel::{Parallel, Part, Shard},
    scalar::Value,
};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

const _: () = {
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD - 1),
        Transfer::Tdma
    ));
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD),
        Transfer::Pdma
    ));
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD - 1),
        Context::Tdma
    ));
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD),
        Context::Pdma
    ));
};

/// Sum chip-local partials in FP32 order and scatter each chip's equal share.
#[derive(DeviceSend)]
pub struct ReduceScatter<P>(PhantomData<P>);

impl<P> Default for ReduceScatter<P> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Debug)]
struct ShardRun<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ShardRun<W> {
    const NAME: Ident = Ident::new("ShardRun");
    const SIZE: usize = {
        let part = W::SIZE / TileParts::<W, 1>::SIZE;
        if part.is_multiple_of(64) {
            64
        } else if part.is_multiple_of(16) {
            16
        } else {
            8
        }
    };
}

#[derive(Clone, Debug)]
struct ShardFetch<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ShardFetch<W> {
    const NAME: Ident = Ident::new("ShardFetch");
    const SIZE: usize = {
        let part = W::SIZE / TileParts::<W, 1>::SIZE;
        if part.is_multiple_of(16) { 16 } else { 8 }
    };
}

fn sum_shard_pair_f32<S: AxisName, Width: AxisName>(
    device: &mut Device,
    s0: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
    s1: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
) -> NormTile<f32, S, Width, 1, ChipMap<2>> {
    type Sr<W> = Symbol<ShardRun<W>>;
    type Sf<W> = Symbol<ShardFetch<W>>;
    device
        .main
        .begin_interleaved::<ShardPair, _, _, _, _, _>(s0.view(), s1.view())
        .fetch::<
            m![{ TilePart<Width, 1> } / ({ Sr<Width> }), ShardPair, Width % ({ Sr<Width> }) / ({ Sf<Width> })],
            m![Width % ({ Sf<Width> })],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ TilePart<Width, 1> } / ({ Sr<Width> }), ShardPair, Width % ({ Sr<Width> }) / 8],
            m![Width % 8],
        >()
        .vector_init()
        .vector_zip::<
            ShardPair,
            m![{ TilePart<Width, 1> } / ({ Sr<Width> }), Width % ({ Sr<Width> }) / 8],
            m![{ TilePart<Width, 1> } / ({ Sr<Width> }), Width % ({ Sr<Width> }) / 4],
            m![Width % 4],
        >(FpBinaryOp::AddF)
        .vector_final()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

fn reduce_rms_gathered<S: AxisName, Width: AxisName, const EPSILON: usize>(
    device: &mut Device,
    gathered: &HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]>,
    weight_hbm: &HbmTensor<bf16, ChipMap<2>, m![Width]>,
) -> Rows<bf16, 2, S, Width> {
    let tiles = S::SIZE / 128;
    let weight = tile_feature::<S, Width, 1, ChipMap<2>>(device, weight_hbm);
    let mut output: Rows<bf16, 2, S, Width> = HbmTensor::new();

    let run_tile = |device: &mut Device,
                    s0: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
                    s1: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
                    out: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>| {
        let sum_f32 = sum_shard_pair_f32(device, s0, s1);
        norm_f32_tile::<f32, Width, S, EPSILON, ChipMap<2>>(device, &sum_f32, &weight, out);
    };

    let mut store_tile =
        |device: &mut Device, out: &NormTile<bf16, S, Width, 1, ChipMap<2>>, at: usize| {
            out.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![S / 128], 1, m![S / 128 = 1 #{!} (S / 128), S % 128, Width]>(at),
            );
        };

    let (mut a0, mut a1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());
    let (mut b0, mut b1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());
    let (mut out_a, mut out_b): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());

    load_gathered_pair(device, gathered, 0, &mut a0, &mut a1);
    if const { S::SIZE / 128 == 1 } {
        run_tile(device, &a0, &a1, &mut out_a);
        store_tile(device, &out_a, 0);
    } else if const { S::SIZE / 128 == 2 } {
        load_gathered_pair(device, gathered, 1, &mut b0, &mut b1);
        run_tile(device, &a0, &a1, &mut out_a);
        store_tile(device, &out_a, 0);
        run_tile(device, &b0, &b1, &mut out_b);
        store_tile(device, &out_b, 1);
    } else {
        load_gathered_pair(device, gathered, 1, &mut b0, &mut b1);
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            run_tile(device, &a0, &a1, &mut out_a);
            load_gathered_pair(device, gathered, (at + 2).min(tiles - 1), &mut a0, &mut a1);
            store_tile(device, &out_a, at);
            run_tile(device, &b0, &b1, &mut out_b);
            load_gathered_pair(device, gathered, (at + 3).min(tiles - 1), &mut b0, &mut b1);
            store_tile(device, &out_b, at + 1);
        }
        if const { (S::SIZE / 128) % 2 == 1 } {
            run_tile(device, &a0, &a1, &mut out_a);
            store_tile(device, &out_a, tiles - 1);
        }
    }
    output
}

fn reduce_norm_gathered<S: AxisName, Width: AxisName, const EPSILON: usize, const K: usize>(
    device: &mut Device,
    gathered: &HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]>,
    gamma: &HbmTensor<bf16, ChipMap<2>, m![Width]>,
) -> QuantizedRows<S, Width, K, ChipMap<2>> {
    type Kc<W, const K: usize> = Symbol<KChunk<W, K>>;
    let weight = tile_feature::<S, Width, 1, ChipMap<2>>(device, gamma);
    let tiles = S::SIZE / 128;
    let mut codes: HbmTensor<
        f8e4m3,
        ChipMap<2>,
        m![S / 128, Width / ({ Kc<Width, K> }), S % 128, Width % ({ Kc<Width, K> })],
    > = HbmTensor::new();
    let mut scales: HbmTensor<f32, ChipMap<2>, m![S]> = HbmTensor::new();

    let run_tile = |device: &mut Device,
                    s0: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
                    s1: &NormTile<bf16, S, Width, 1, ChipMap<2>>|
     -> (
        QuantStagedDm<S, Width, K, ChipMap<2>>,
        QuantScaleDm<S, Width, ChipMap<2>>,
    ) {
        let sum_f32 = sum_shard_pair_f32(device, s0, s1);
        quantize_f32_tile::<f32, Width, S, EPSILON, K, ChipMap<2>>(device, &sum_f32, &weight)
    };
    let mut store_tile = |device: &mut Device,
                          staged: &QuantStagedDm<S, Width, K, ChipMap<2>>,
                          packed_scales: &QuantScaleDm<S, Width, ChipMap<2>>,
                          at: usize| {
        staged.view().to_hbm_view(
            &mut device.tdma,
            codes.view_mut().tile::<m![S / 128], 1, m![
                S / 128 = 1 #{!} (S / 128),
                Width / ({ Kc<Width, K> }),
                S % 128,
                Width % ({ Kc<Width, K> })
            ]>(at),
        );
        packed_scales
            .view()
            .slice_tile::<m![Width / (Width / ({ Symbol<TileParts<Width, 1>> }))], 1, m![
                S % ({ Symbol<NormLines<Width, 1>> }) / 8 # ({ Symbol<NormLines<Width, 1>> }),
                Width / (Width / ({ Symbol<TileParts<Width, 1>> })) =
                    1 # ({ Symbol<TileParts<Width, 1>> })
            ]>(0)
            .to_hbm_view(
                &mut device.tdma,
                scales
                    .view_mut()
                    .tile::<m![S / 128], 1, m![S / 128 = 1 #{!} (S / 128), S % 128]>(at),
            );
    };

    let (mut a0, mut a1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());
    let (mut b0, mut b1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());

    load_gathered_pair(device, gathered, 0, &mut a0, &mut a1);
    if const { S::SIZE / 128 == 1 } {
        let (st_a, sc_a) = run_tile(device, &a0, &a1);
        store_tile(device, &st_a, &sc_a, 0);
    } else {
        load_gathered_pair(device, gathered, 1, &mut b0, &mut b1);
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            let (st_a, sc_a) = run_tile(device, &a0, &a1);
            load_gathered_pair(device, gathered, (at + 2).min(tiles - 1), &mut a0, &mut a1);
            store_tile(device, &st_a, &sc_a, at);
            let (st_b, sc_b) = run_tile(device, &b0, &b1);
            load_gathered_pair(device, gathered, (at + 3).min(tiles - 1), &mut b0, &mut b1);
            store_tile(device, &st_b, &sc_b, at + 1);
        }
        if const { (S::SIZE / 128) % 2 == 1 } {
            let (st_a, sc_a) = run_tile(device, &a0, &a1);
            store_tile(device, &st_a, &sc_a, tiles - 1);
        }
    }
    QuantizedRows { codes, scales }
}

impl<
    'l,
    'a,
    S: AxisName,
    Width: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    Router,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        Rows<bf16, 2, Pieces<S, 2>, Width>,
        &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
        &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
    )>
    for LinearScatter<
        WithResidual<
            GroupedMoe<
                LOCAL_EXPERTS,
                TOP_K,
                Router,
                StackedSwiGlu<
                    Pieces<S, 2>,
                    Width,
                    Intermediate,
                    Experts,
                    TopK,
                    Wave,
                    ChipMap<2>,
                    StackedFp8<
                        Experts,
                        Width,
                        Intermediate,
                        ChipMap<2>,
                        GuCodes,
                        GuScales,
                        DownCodes,
                        DownScales,
                    >,
                    LocalIds,
                    RowRanks,
                >,
            >,
        >,
        Parallel<2>,
    >
where
    Router: for<'r> Op<
            &'r HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            Output = Routes<Pieces<S, 2>, TopK, ChipMap<2>>,
        >,
    GuCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, GuPackets<Experts, Width, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, ChipMap<2>, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, DownPackets<Experts, Width, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, ChipMap<2>, DownScaleLayout<Experts, Width, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, ChipMap<2>, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, 1 # 2]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (x, logits, residual): (
            Rows<bf16, 2, Pieces<S, 2>, Width>,
            &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
        ),
    ) -> Self::Output {
        type HalfS<S> = Symbol<Part<S, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, ShardPair, { HalfS<S> }, W]>;
        const {
            assert!(S::SIZE == 128 || S::SIZE == 256);
            assert!(Width::SIZE.is_multiple_of(512) && Width::SIZE <= 32768);
        }
        let routes = self.linear.0.router.forward(&mut *device, logits);
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear.0.routed.run_halves(
            device,
            &x,
            &routes,
            Some(residual),
            |device, half, buf| {
                // SAFETY: `RowHalves == O<2>` and `Part<Pieces<S, 2>, 4> == Part<S, 2>`.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, { HalfS<S> }, Width]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        ShardPair = 1 #{!} 2,
                        { HalfS<S> },
                        Width
                    ]>(half),
                );
            },
        );
        // SAFETY: `[ShardPair, HalfS]` equals `S`, and flattening `[S, Width]` is contiguous.
        let flat = unsafe {
            gathered_raw
                .reshape::<m![{ O<2> }], m![{ Symbol<Shard<2>> }, { Symbol<Flat<S, Width>> }]>()
        };
        let reduced = ReduceScatter::<Parallel<2>>::default()
            .reduce_gathered::<bf16, Flat<S, Width>>(device, flat);
        // SAFETY: inverse of row-major flattening above.
        unsafe { reduced.reshape::<ChipMap<2>, m![S, Width]>() }
    }
}

impl<
    'l,
    'a,
    S: AxisName,
    Width: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    const EPSILON: usize,
    const K: usize,
    Router,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
    T,
>
    Op<(
        Rows<bf16, 2, Pieces<S, 2>, Width>,
        &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
        &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
    )>
    for LinearScatterNorm<
        WithResidual<
            GroupedMoe<
                LOCAL_EXPERTS,
                TOP_K,
                Router,
                StackedSwiGlu<
                    Pieces<S, 2>,
                    Width,
                    Intermediate,
                    Experts,
                    TopK,
                    Wave,
                    ChipMap<2>,
                    StackedFp8<
                        Experts,
                        Width,
                        Intermediate,
                        ChipMap<2>,
                        GuCodes,
                        GuScales,
                        DownCodes,
                        DownScales,
                    >,
                    LocalIds,
                    RowRanks,
                >,
            >,
        >,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
    >
where
    Router: for<'r> Op<
            &'r HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            Output = Routes<Pieces<S, 2>, TopK, ChipMap<2>>,
        >,
    GuCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, GuPackets<Experts, Width, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, ChipMap<2>, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, DownPackets<Experts, Width, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, ChipMap<2>, DownScaleLayout<Experts, Width, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, ChipMap<2>, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, 1 # 2]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        (x, logits, residual): (
            Rows<bf16, 2, Pieces<S, 2>, Width>,
            &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
        ),
    ) -> Self::Output {
        type HalfS<S> = Symbol<Part<S, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, ShardPair, { HalfS<S> }, W]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE == 128 || S::SIZE == 256);
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let routes = self.linear.0.router.forward(&mut *device, logits);
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear.0.routed.run_halves(
            device,
            &x,
            &routes,
            Some(residual),
            |device, half, buf| {
                // SAFETY: `RowHalves == O<2>` and `Part<Pieces<S, 2>, 4> == Part<S, 2>`.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, { HalfS<S> }, Width]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        ShardPair = 1 #{!} 2,
                        { HalfS<S> },
                        Width
                    ]>(half),
                );
            },
        );
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfS]` equals `S`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_norm_gathered::<S, Width, EPSILON, K>(device, &gathered, self.weight.tensor())
    }
}

#[derive(DeviceSend)]
pub struct LinearScatterRms<
    L,
    P,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
> {
    pub linear: L,
    pub weight: Weight<m![Width], Chips, T>,
    _placement: PhantomData<P>,
}

impl<L, P, Width: AxisName, const EPSILON: usize, Chips: M, T>
    LinearScatterRms<L, P, Width, EPSILON, Chips, T>
{
    pub fn new(linear: L, weight: Weight<m![Width], Chips, T>) -> Self {
        Self {
            linear,
            weight,
            _placement: PhantomData,
        }
    }
}

impl<'x, In: AxisName, Width: AxisName, S: AxisName, const EPSILON: usize, W, Sc, Format, T>
    Op<&'x HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, In]>>
    for LinearScatterRms<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Width,
        EPSILON,
        ChipMap<2>,
        T,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, In]>,
    ) -> Self::Output {
        type HalfW<W> = Symbol<Part<W, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, S, ShardPair, { HalfW<W> }]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(2));
        }
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear
            .forward_bf16_halves(device, input, |device, half, buf| {
                // SAFETY: `Pieces<S, 2>` splits into two contiguous `S`-row blocks, one per destination chip.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, S, { HalfW<Width> }]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        S,
                        ShardPair = 1 #{!} 2,
                        { HalfW<Width> }
                    ]>(half),
                );
            });
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfW]` equals `Width`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_rms_gathered::<S, Width, EPSILON>(device, &gathered, self.weight.tensor())
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    S: AxisName,
    const P: usize,
    const EPSILON: usize,
    W,
    Sc,
    Format,
    T,
> Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatterRms<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Width,
        EPSILON,
        ChipMap<2>,
        T,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        type HalfW<W> = Symbol<Part<W, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, S, ShardPair, { HalfW<W> }]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(2));
        }
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear
            .forward_quantized_halves(device, input, |device, half, buf| {
                // SAFETY: `Pieces<S, 2>` splits into two contiguous `S`-row blocks, one per destination chip.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, S, { HalfW<Width> }]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        S,
                        ShardPair = 1 #{!} 2,
                        { HalfW<Width> }
                    ]>(half),
                );
            });
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfW]` equals `Width`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_rms_gathered::<S, Width, EPSILON>(device, &gathered, self.weight.tensor())
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    S: AxisName,
    const P: usize,
    const EPSILON: usize,
    W,
    Sc,
    Format,
    T,
> Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatterRms<
        (
            Linear<
                In,
                Part<Width, 2>,
                ChipMap<2>,
                fp8::Rows<m![In], m![{ Symbol<Part<Width, 2>> }], W, Sc, Format>,
            >,
            Linear<
                In,
                Part<Width, 2>,
                ChipMap<2>,
                fp8::Rows<m![In], m![{ Symbol<Part<Width, 2>> }], W, Sc, Format>,
            >,
        ),
        Parallel<2>,
        Width,
        EPSILON,
        ChipMap<2>,
        T,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Part<Width, 2>>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![{ Symbol<Part<Width, 2>> }]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        type HalfW<W> = Symbol<Part<W, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, S, ShardPair, { HalfW<W> }]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(2));
        }
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear
            .0
            .forward_quantized_pair(&self.linear.1, device, input, |device, half, buf| {
                // SAFETY: `Pieces<S, 2>` splits into two contiguous `S`-row blocks, one per destination chip.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, S, { HalfW<Width> }]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        S,
                        ShardPair = 1 #{!} 2,
                        { HalfW<Width> }
                    ]>(half),
                );
            });
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfW]` equals `Width`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_rms_gathered::<S, Width, EPSILON>(device, &gathered, self.weight.tensor())
    }
}

impl<const N: usize> ReduceScatter<Parallel<N>> {
    /// Cross-chip transfer path for `payload_bytes`, switching to PDMA at `PCIE_THRESHOLD`.
    pub const fn transfer(payload_bytes: usize) -> Transfer {
        super::transfer(payload_bytes)
    }

    /// Execution context for `payload_bytes`, following [`Self::transfer`].
    pub const fn context(payload_bytes: usize) -> Context {
        super::context(payload_bytes)
    }
}

impl<P, I> !Op<I> for ReduceScatter<P> {}

impl<D: Scalar, W: AxisName, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<HbmTensor<D, m![1], m![W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for ReduceScatter<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, W::SIZE * D::BITS / 8);
        }
        input
    }
}

impl<D: Scalar, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<HbmTensor<D, m![1], m![W]>, PlainEnvArg, &mut ()> for ReduceScatter<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, m![1], m![W]>,
    ) -> HbmTensor<D, m![1], m![W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: Scalar,
    R: AxisName,
    W: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, m![1], m![R, W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for ReduceScatter<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, R::SIZE * W::SIZE * D::BITS / 8);
        }
        input
    }
}

impl<D: Scalar, R: AxisName, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<HbmTensor<D, m![1], m![R, W]>, PlainEnvArg, &mut ()>
    for ReduceScatter<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, m![1], m![R, W]>,
    ) -> HbmTensor<D, m![1], m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<X, R, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<Live<X, R>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()> for ReduceScatter<Parallel<1>>
{
    type Output = Live<X, R>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Live<X, R>,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, 0);
        }
        input
    }
}

impl<X, R, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<Live<X, R>, PlainEnvArg, &mut ()> for ReduceScatter<Parallel<1>>
{
    type Output = Live<X, R>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Live<X, R>,
    ) -> Live<X, R> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Sum each chip's vector `V` in FP32 and leave chip `c` holding shard `Part<V, N>`.
impl<
    D: OutputScalar,
    V: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, ChipMap<N>, m![V]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for ReduceScatter<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![V]>,
    ) -> Self::Output {
        type P<V, const N: usize> = Part<V, N>;
        type Gathered<D, V, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Symbol<P<V, N>> }]>;
        let use_pdma = const {
            assert!(N > 0);
            assert!(V::SIZE == P::<V, N>::SIZE * N);
            assert!(
                P::<V, N>::SIZE > 0
                    && P::<V, N>::SIZE.is_multiple_of(512)
                    && P::<V, N>::SIZE <= 32768
            );
            matches!(
                resolve_transfer(CONTEXT, TRANSFER, V::SIZE * D::BITS / 8),
                Transfer::Pdma
            )
        };
        // SAFETY: `V` splits evenly into `N` contiguous shards, one per destination chip.
        let parts = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, { Symbol<P<V, N>> }]>()
        };
        let mut gathered: Gathered<D, V, N> = HbmTensor::new();
        if use_pdma {
            parts.to_hbm_view(&mut device.pdma, gathered.view_mut());
        } else {
            parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        }
        self.reduce_gathered::<D, P<V, N>>(device, gathered)
    }
}

impl<D: OutputScalar, V: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv, const N: usize>
    crate::Module<HbmTensor<D, ChipMap<N>, m![V]>, PlainEnvArg, &mut ()>
    for ReduceScatter<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![V]>,
    ) -> HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Sum every row of `Pieces<S, N>` across chips in FP32 and leave chip `c` holding its `S` rows.
impl<
    D: OutputScalar,
    S: AxisName,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<Rows<D, N, Pieces<S, N>, W>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Rows<D, N, Pieces<S, N>, W>,
    ) -> Self::Output {
        type Gathered<D, S, W, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, S, W]>;
        let use_pdma = const {
            assert!(N > 0);
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(512) && W::SIZE <= 32768);
            matches!(
                resolve_transfer(
                    CONTEXT,
                    TRANSFER,
                    Pieces::<S, N>::SIZE * W::SIZE * D::BITS / 8
                ),
                Transfer::Pdma
            )
        };
        // SAFETY: `Pieces<S, N>` splits into `N` contiguous `S`-row blocks, one per destination chip.
        let parts = unsafe { input.view().reshape::<ChipMap<N>, m![{ O<N> }, S, W]>() };
        let mut gathered: Gathered<D, S, W, N> = HbmTensor::new();
        if use_pdma {
            parts.to_hbm_view(&mut device.pdma, gathered.view_mut());
        } else {
            parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        }

        // SAFETY: flattening `[S, W]` preserves contiguous row-major element order per chip.
        let flat = unsafe {
            gathered.reshape::<m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Symbol<Flat<S, W>> }]>()
        };
        let reduced = self.reduce_gathered::<D, Flat<S, W>>(device, flat);
        // SAFETY: inverse of the row-major flattening above.
        unsafe { reduced.reshape::<ChipMap<N>, m![S, W]>() }
    }
}

#[derive(Clone, Debug)]
struct ShardPasses<F, const N: usize>(PhantomData<F>);

impl<F: AxisName, const N: usize> AxisName for ShardPasses<F, N> {
    const NAME: Ident = Ident::new("ShardPasses");
    const SIZE: usize = N * Passes::<F>::SIZE;
}

/// Per-shard element limit where fused `Shard<N>` DM reduction beats contiguous per-shard loads.
const FUSED_SHARD_MAX_ELEMS: usize = 65_536;

impl<
    D: OutputScalar,
    S: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<Rows<D, N, Pieces<S, N>, W>, PlainEnvArg, &mut ()> for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Rows<D, N, Pieces<S, N>, W>,
    ) -> Rows<D, N, S, W> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: OutputScalar,
    S: AxisName,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (Rows<D, N, Pieces<S, N>, W>, &Value<ChipMap<N>>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (input, count): (Rows<D, N, Pieces<S, N>, W>, &Value<ChipMap<N>>),
    ) -> Self::Output {
        let live = count.extent::<m![{ Symbol<Pieces<S, N>> }]>();
        if const { S::SIZE > 8 && S::SIZE.is_multiple_of(8) } && live <= 8 {
            self.scatter_prefix::<D, S, W, 8>(device, input)
        } else if const { S::SIZE > 16 && S::SIZE.is_multiple_of(16) } && live <= 16 {
            self.scatter_prefix::<D, S, W, 16>(device, input)
        } else {
            Module::forward(self, device, method, state, input)
        }
    }
}

impl<
    D: OutputScalar,
    S: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<(Rows<D, N, Pieces<S, N>, W>, &Value<ChipMap<N>>), PlainEnvArg, &mut ()>
    for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (Rows<D, N, Pieces<S, N>, W>, &Value<ChipMap<N>>),
    ) -> Rows<D, N, S, W> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

axes![ShardPair = 2];

/// Fused cross-chip reduce-scatter, RMSNorm, and dynamic-FP8 K-blocked quantization with packed
/// scales, skipping the intermediate reduced BF16 HBM round-trip.
#[derive(DeviceSend)]
pub struct ReduceScatterNorm<
    P,
    Width: AxisName,
    const EPSILON: usize,
    const K: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
> {
    pub weight: Weight<m![Width], Chips, T>,
    _placement: PhantomData<P>,
}

impl<P, Width: AxisName, const EPSILON: usize, const K: usize, Chips: M, T>
    ReduceScatterNorm<P, Width, EPSILON, K, Chips, T>
{
    pub fn new(weight: Weight<m![Width], Chips, T>) -> Self {
        Self {
            weight,
            _placement: PhantomData,
        }
    }
}

impl<S: AxisName, Width: AxisName, const EPSILON: usize, const K: usize, const N: usize, T>
    Op<Rows<bf16, N, Pieces<S, N>, Width>>
    for ReduceScatterNorm<Parallel<N>, Width, EPSILON, K, ChipMap<N>, T>
where
    T: Borrow<HbmTensor<bf16, ChipMap<N>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<N>>;

    fn forward(
        &self,
        device: &mut Device,
        input: Rows<bf16, N, Pieces<S, N>, Width>,
    ) -> Self::Output {
        type Gathered<S, W, const N: usize> =
            HbmTensor<bf16, m![{ O<N> }], m![{ Symbol<Shard<N>> }, S, W]>;
        type Kc<W, const K: usize> = Symbol<KChunk<W, K>>;
        const {
            assert!(N == 2);
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let parts = unsafe { input.view().reshape::<ChipMap<N>, m![{ O<N> }, S, Width]>() };
        let mut gathered: Gathered<S, Width, N> = HbmTensor::new();
        parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        let gathered: HbmTensor<bf16, ChipMap<N>, m![{ Symbol<Shard<N>> }, S, Width]> =
            unsafe { gathered.reshape() };

        let tiles = S::SIZE / 128;
        let weight = tile_feature::<S, Width, 1, ChipMap<N>>(device, self.weight.tensor());
        let mut codes: HbmTensor<
            f8e4m3,
            ChipMap<N>,
            m![S / 128, Width / ({ Kc<Width, K> }), S % 128, Width % ({ Kc<Width, K> })],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, ChipMap<N>, m![S]> = HbmTensor::new();

        let load_pair = |device: &mut Device,
                         at: usize,
                         s0: &mut NormTile<bf16, S, Width, 1, ChipMap<N>>,
                         s1: &mut NormTile<bf16, S, Width, 1, ChipMap<N>>| {
            let tiled = gathered.view().tile::<m![S / 128], 1, m![
                { Symbol<Shard<N>> },
                S / 128 = 1 # (S / 128),
                S % 128,
                Width
            ]>(at);
            tiled
                .tile::<m![{ Symbol<Shard<N>> }], 1, m![
                    { Symbol<Shard<N>> } = 1 # ({ Symbol<Shard<N>> }),
                    S / 128 = 1 # (S / 128),
                    S % 128,
                    Width
                ]>(0)
                .to_dm_view(&mut device.tdma, s0.view_mut());
            tiled
                .tile::<m![{ Symbol<Shard<N>> }], 1, m![
                    { Symbol<Shard<N>> } = 1 # ({ Symbol<Shard<N>> }),
                    S / 128 = 1 # (S / 128),
                    S % 128,
                    Width
                ]>(1)
                .to_dm_view(&mut device.tdma, s1.view_mut());
        };

        let run_tile = |device: &mut Device,
                        s0: &NormTile<bf16, S, Width, 1, ChipMap<N>>,
                        s1: &NormTile<bf16, S, Width, 1, ChipMap<N>>|
         -> (
            QuantStagedDm<S, Width, K, ChipMap<N>>,
            QuantScaleDm<S, Width, ChipMap<N>>,
        ) {
            let sum_f32: NormTile<f32, S, Width, 1, ChipMap<N>> = device
                .main
                .begin_interleaved::<ShardPair, _, _, _, _, _>(s0.view(), s1.view())
                .fetch::<m![{ TilePart<Width, 1> } / 8, ShardPair], m![Width % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TilePart<Width, 1> } / 8, ShardPair], m![Width % 8]>()
                .vector_init()
                .vector_zip::<
                    ShardPair,
                    m![{ TilePart<Width, 1> } / 8],
                    m![{ TilePart<Width, 1> } / 8, Width % 8 / 4 % 2],
                    m![Width % 4],
                >(FpBinaryOp::AddF)
                .vector_final()
                .commit_trim::<m![Width % 8]>()
                .commit();
            quantize_f32_tile::<f32, Width, S, EPSILON, K, ChipMap<N>>(device, &sum_f32, &weight)
        };

        let mut store_tile = |device: &mut Device,
                              staged: &QuantStagedDm<S, Width, K, ChipMap<N>>,
                              packed_scales: &QuantScaleDm<S, Width, ChipMap<N>>,
                              at: usize| {
            staged.view().to_hbm_view(
                &mut device.tdma,
                codes.view_mut().tile::<m![S / 128], 1, m![
                    S / 128 = 1 #{!} (S / 128),
                    Width / ({ Kc<Width, K> }),
                    S % 128,
                    Width % ({ Kc<Width, K> })
                ]>(at),
            );
            packed_scales
                .view()
                .slice_tile::<m![Width / (Width / ({ Symbol<TileParts<Width, 1>> }))], 1, m![
                    S % ({ Symbol<NormLines<Width, 1>> }) / 8 # ({ Symbol<NormLines<Width, 1>> }),
                    Width / (Width / ({ Symbol<TileParts<Width, 1>> })) =
                        1 # ({ Symbol<TileParts<Width, 1>> })
                ]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    scales
                        .view_mut()
                        .tile::<m![S / 128], 1, m![S / 128 = 1 #{!} (S / 128), S % 128]>(at),
                );
        };

        let (mut a0, mut a1): (
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut b0, mut b1): (
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
        ) = (DmTensor::new(), DmTensor::new());

        load_pair(device, 0, &mut a0, &mut a1);
        if const { S::SIZE / 128 == 1 } {
            let (st_a, sc_a) = run_tile(device, &a0, &a1);
            store_tile(device, &st_a, &sc_a, 0);
        } else if const { S::SIZE / 128 == 2 } {
            load_pair(device, 1, &mut b0, &mut b1);
            let (st_a, sc_a) = run_tile(device, &a0, &a1);
            store_tile(device, &st_a, &sc_a, 0);
            let (st_b, sc_b) = run_tile(device, &b0, &b1);
            store_tile(device, &st_b, &sc_b, 1);
        } else {
            load_pair(device, 1, &mut b0, &mut b1);
            #[unroll]
            for pair in 0..tiles / 2 {
                let at = 2 * pair;
                let (st_a, sc_a) = run_tile(device, &a0, &a1);
                load_pair(device, (at + 2).min(tiles - 1), &mut a0, &mut a1);
                store_tile(device, &st_a, &sc_a, at);
                let (st_b, sc_b) = run_tile(device, &b0, &b1);
                load_pair(device, (at + 3).min(tiles - 1), &mut b0, &mut b1);
                store_tile(device, &st_b, &sc_b, at + 1);
            }
            if const { (S::SIZE / 128) % 2 == 1 } {
                let (st_a, sc_a) = run_tile(device, &a0, &a1);
                store_tile(device, &st_a, &sc_a, tiles - 1);
            }
        }
        QuantizedRows { codes, scales }
    }
}

fn load_gathered_pair<S: AxisName, Width: AxisName>(
    device: &mut Device,
    gathered: &HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]>,
    at: usize,
    s0: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
    s1: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
) {
    let tiled = gathered.view().tile::<m![S / 128], 1, m![
        { Symbol<Shard<2>> },
        S / 128 = 1 # (S / 128),
        S % 128,
        Width
    ]>(at);
    tiled
        .tile::<m![{ Symbol<Shard<2>> }], 1, m![
            { Symbol<Shard<2>> } = 1 # ({ Symbol<Shard<2>> }),
            S / 128 = 1 # (S / 128),
            S % 128,
            Width
        ]>(0)
        .to_dm_view(&mut device.tdma, s0.view_mut());
    tiled
        .tile::<m![{ Symbol<Shard<2>> }], 1, m![
            { Symbol<Shard<2>> } = 1 # ({ Symbol<Shard<2>> }),
            S / 128 = 1 # (S / 128),
            S % 128,
            Width
        ]>(1)
        .to_dm_view(&mut device.tdma, s1.view_mut());
}

pub struct Canonical;
pub struct LocalRemote<const BLOCKED: bool = false>;
pub struct LocalRemoteQuarters;

axes![ShardQuarter = 4];

fn load_local_remote_quarters<S: AxisName, Width: AxisName>(
    device: &mut Device,
    (l0, l1, l2, l3): (
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
    ),
    (p0, p1, p2, p3): (
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
        &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 4>> }]>,
    ),
    at: usize,
    s0: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
    s1: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
) {
    type QtrW<W> = Symbol<Part<W, 4>>;
    type Tp<W> = Symbol<TileParts<W, 1>>;
    const {
        assert!(TileParts::<Width, 1>::SIZE.is_multiple_of(4));
        assert!(Width::SIZE.is_multiple_of(4 * TileParts::<Width, 1>::SIZE));
    }
    let load_qtr = |device: &mut Device,
                    src: &HbmTensor<bf16, ChipMap<2>, m![S, { QtrW<Width> }]>,
                    dst: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
                    q: usize| {
        let src_tile = src.view().tile::<m![S / 128], 1, m![
            S / 128 = 1 # (S / 128),
            S % 128,
            { QtrW<Width> }
        ]>(at);
        let dst_q = unsafe {
            dst.view_mut()
                .reshape::<ChipMap<2>, m![S % 128 / ({ Symbol<NormLines<Width, 1>> })], m![
                    S % ({ Symbol<NormLines<Width, 1>> }),
                    ShardQuarter,
                    ({ QtrW<Width> }) / (Width / ({ Tp<Width> }))
                ], m![({ QtrW<Width> }) % (Width / ({ Tp<Width> }))]>()
        }
        .slice_tile::<m![ShardQuarter], 1, m![
            S % ({ Symbol<NormLines<Width, 1>> }),
            ShardQuarter = 1 #{!} 4,
            ({ QtrW<Width> }) / (Width / ({ Tp<Width> }))
        ]>(q);
        src_tile.to_dm_view(&mut device.tdma, dst_q);
    };
    load_qtr(device, l0, s0, 0);
    load_qtr(device, l1, s0, 1);
    load_qtr(device, l2, s0, 2);
    load_qtr(device, l3, s0, 3);
    load_qtr(device, p0, s1, 0);
    load_qtr(device, p1, s1, 1);
    load_qtr(device, p2, s1, 2);
    load_qtr(device, p3, s1, 3);
}

fn load_local_remote_pair<S: AxisName, Width: AxisName>(
    device: &mut Device,
    local0: &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 2>> }]>,
    local1: &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 2>> }]>,
    peer0: &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 2>> }]>,
    peer1: &HbmTensor<bf16, ChipMap<2>, m![S, { Symbol<Part<Width, 2>> }]>,
    at: usize,
    s0: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
    s1: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
) {
    type HalfW<W> = Symbol<Part<W, 2>>;
    type Tp<W> = Symbol<TileParts<W, 1>>;
    const {
        assert!(TileParts::<Width, 1>::SIZE.is_multiple_of(2));
        assert!(Width::SIZE.is_multiple_of(2 * TileParts::<Width, 1>::SIZE));
    }
    let load_half = |device: &mut Device,
                     src: &HbmTensor<bf16, ChipMap<2>, m![S, { HalfW<Width> }]>,
                     dst: &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
                     half: usize| {
        let src_tile = src.view().tile::<m![S / 128], 1, m![
            S / 128 = 1 # (S / 128),
            S % 128,
            { HalfW<Width> }
        ]>(at);
        // SAFETY: `Width / (Width / Tp)` splits evenly into `[ShardPair, HalfW / (Width / Tp)]`.
        let dst_half = unsafe {
            dst.view_mut()
                .reshape::<ChipMap<2>, m![S % 128 / ({ Symbol<NormLines<Width, 1>> })], m![
                    S % ({ Symbol<NormLines<Width, 1>> }),
                    ShardPair,
                    ({ HalfW<Width> }) / (Width / ({ Tp<Width> }))
                ], m![({ HalfW<Width> }) % (Width / ({ Tp<Width> }))]>()
        }
        .slice_tile::<m![ShardPair], 1, m![
            S % ({ Symbol<NormLines<Width, 1>> }),
            ShardPair = 1 #{!} 2,
            ({ HalfW<Width> }) / (Width / ({ Tp<Width> }))
        ]>(half);
        src_tile.to_dm_view(&mut device.tdma, dst_half);
    };
    load_half(device, local0, s0, 0);
    load_half(device, local1, s0, 1);
    load_half(device, peer0, s1, 0);
    load_half(device, peer1, s1, 1);
}

fn reduce_scatter_tiles<S: AxisName, Width: AxisName>(
    device: &mut Device,
    mut load_pair: impl FnMut(
        &mut Device,
        usize,
        &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
        &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ),
) -> Rows<bf16, 2, S, Width> {
    let tiles = S::SIZE / 128;
    let mut output: Rows<bf16, 2, S, Width> = HbmTensor::new();
    let sum_tile = |device: &mut Device,
                    s0: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
                    s1: &NormTile<bf16, S, Width, 1, ChipMap<2>>|
     -> NormTile<bf16, S, Width, 1, ChipMap<2>> {
        type Sr<W> = Symbol<ShardRun<W>>;
        type Sf<W> = Symbol<ShardFetch<W>>;
        device
            .main
            .begin_interleaved::<ShardPair, _, _, _, _, _>(s0.view(), s1.view())
            .fetch::<
                m![{ TilePart<Width, 1> } / ({ Sr<Width> }), ShardPair, Width % ({ Sr<Width> }) / ({ Sf<Width> })],
                m![Width % ({ Sf<Width> })],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![{ TilePart<Width, 1> } / ({ Sr<Width> }), ShardPair, Width % ({ Sr<Width> }) / 8],
                m![Width % 8],
            >()
            .vector_init()
            .vector_zip::<
                ShardPair,
                m![{ TilePart<Width, 1> } / ({ Sr<Width> }), Width % ({ Sr<Width> }) / 8],
                m![{ TilePart<Width, 1> } / ({ Sr<Width> }), Width % ({ Sr<Width> }) / 4],
                m![Width % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit()
    };
    let mut store_tile =
        |device: &mut Device, sum: &NormTile<bf16, S, Width, 1, ChipMap<2>>, at: usize| {
            sum.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![S / 128], 1, m![S / 128 = 1 #{!} (S / 128), S % 128, Width]>(at),
            );
        };
    let (mut a0, mut a1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());
    load_pair(device, 0, &mut a0, &mut a1);
    if const { S::SIZE / 128 == 1 } {
        let sum = sum_tile(device, &a0, &a1);
        store_tile(device, &sum, 0);
    } else {
        let (mut b0, mut b1): (
            NormTile<bf16, S, Width, 1, ChipMap<2>>,
            NormTile<bf16, S, Width, 1, ChipMap<2>>,
        ) = (DmTensor::new(), DmTensor::new());
        load_pair(device, 1, &mut b0, &mut b1);
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            let sum_a = sum_tile(device, &a0, &a1);
            load_pair(device, (at + 2).min(tiles - 1), &mut a0, &mut a1);
            store_tile(device, &sum_a, at);
            let sum_b = sum_tile(device, &b0, &b1);
            load_pair(device, (at + 3).min(tiles - 1), &mut b0, &mut b1);
            store_tile(device, &sum_b, at + 1);
        }
        if const { (S::SIZE / 128) % 2 == 1 } {
            let sum = sum_tile(device, &a0, &a1);
            store_tile(device, &sum, tiles - 1);
        }
    }
    output
}

fn reduce_scatter_norm_tiles<S: AxisName, Width: AxisName, const EPSILON: usize, const K: usize>(
    device: &mut Device,
    norm_weight: &HbmTensor<bf16, ChipMap<2>, m![Width]>,
    mut load_pair: impl FnMut(
        &mut Device,
        usize,
        &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
        &mut NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ),
) -> QuantizedRows<S, Width, K, ChipMap<2>> {
    type Kc<W, const K: usize> = Symbol<KChunk<W, K>>;
    let tiles = S::SIZE / 128;
    let weight = tile_feature::<S, Width, 1, ChipMap<2>>(device, norm_weight);
    let mut codes: HbmTensor<
        f8e4m3,
        ChipMap<2>,
        m![S / 128, Width / ({ Kc<Width, K> }), S % 128, Width % ({ Kc<Width, K> })],
    > = HbmTensor::new();
    let mut scales: HbmTensor<f32, ChipMap<2>, m![S]> = HbmTensor::new();

    let run_tile = |device: &mut Device,
                    s0: &NormTile<bf16, S, Width, 1, ChipMap<2>>,
                    s1: &NormTile<bf16, S, Width, 1, ChipMap<2>>|
     -> (
        QuantStagedDm<S, Width, K, ChipMap<2>>,
        QuantScaleDm<S, Width, ChipMap<2>>,
    ) {
        let sum_f32 = sum_shard_pair_f32(device, s0, s1);
        quantize_f32_tile::<f32, Width, S, EPSILON, K, ChipMap<2>>(device, &sum_f32, &weight)
    };
    let mut store_tile = |device: &mut Device,
                          staged: &QuantStagedDm<S, Width, K, ChipMap<2>>,
                          packed_scales: &QuantScaleDm<S, Width, ChipMap<2>>,
                          at: usize| {
        staged.view().to_hbm_view(
            &mut device.tdma,
            codes.view_mut().tile::<m![S / 128], 1, m![
                S / 128 = 1 #{!} (S / 128),
                Width / ({ Kc<Width, K> }),
                S % 128,
                Width % ({ Kc<Width, K> })
            ]>(at),
        );
        packed_scales
            .view()
            .slice_tile::<m![Width / (Width / ({ Symbol<TileParts<Width, 1>> }))], 1, m![
                S % ({ Symbol<NormLines<Width, 1>> }) / 8 # ({ Symbol<NormLines<Width, 1>> }),
                Width / (Width / ({ Symbol<TileParts<Width, 1>> })) =
                    1 # ({ Symbol<TileParts<Width, 1>> })
            ]>(0)
            .to_hbm_view(
                &mut device.tdma,
                scales
                    .view_mut()
                    .tile::<m![S / 128], 1, m![S / 128 = 1 #{!} (S / 128), S % 128]>(at),
            );
    };

    let (mut a0, mut a1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());
    let (mut b0, mut b1): (
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
        NormTile<bf16, S, Width, 1, ChipMap<2>>,
    ) = (DmTensor::new(), DmTensor::new());

    load_pair(device, 0, &mut a0, &mut a1);
    if const { S::SIZE / 128 == 1 } {
        let (st_a, sc_a) = run_tile(device, &a0, &a1);
        store_tile(device, &st_a, &sc_a, 0);
    } else {
        load_pair(device, 1, &mut b0, &mut b1);
        #[unroll]
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            let (st_a, sc_a) = run_tile(device, &a0, &a1);
            load_pair(device, (at + 2).min(tiles - 1), &mut a0, &mut a1);
            store_tile(device, &st_a, &sc_a, at);
            let (st_b, sc_b) = run_tile(device, &b0, &b1);
            load_pair(device, (at + 3).min(tiles - 1), &mut b0, &mut b1);
            store_tile(device, &st_b, &sc_b, at + 1);
        }
        if const { (S::SIZE / 128) % 2 == 1 } {
            let (st_a, sc_a) = run_tile(device, &a0, &a1);
            store_tile(device, &st_a, &sc_a, tiles - 1);
        }
    }
    QuantizedRows { codes, scales }
}

#[derive(DeviceSend)]
pub struct LinearScatter<L, P, Order = Canonical> {
    pub linear: L,
    _placement: PhantomData<(P, Order)>,
}

impl<L, P, Order> LinearScatter<L, P, Order> {
    pub fn new(linear: L) -> Self {
        Self {
            linear,
            _placement: PhantomData,
        }
    }
}

impl<'x, In: AxisName, Width: AxisName, S: AxisName, const P: usize, W, Sc, Format>
    Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatter<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Canonical,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        type HalfW<W> = Symbol<Part<W, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, S, ShardPair, { HalfW<W> }]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(2));
        }
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        let _ = self
            .linear
            .forward_quantized_halves(device, input, |device, half, buf| {
                // SAFETY: `Pieces<S, 2>` splits into two contiguous `S`-row blocks, one per destination chip.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, S, { HalfW<Width> }]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        S,
                        ShardPair = 1 #{!} 2,
                        { HalfW<Width> }
                    ]>(half),
                );
            });
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfW]` equals `Width`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_scatter_tiles(device, |device, at, s0, s1| {
            load_gathered_pair(device, &gathered, at, s0, s1);
        })
    }
}

impl<'x, In: AxisName, Width: AxisName, S: AxisName, const P: usize, W, Sc, Format>
    Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatter<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        LocalRemote<false>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE == 128);
            assert!(Width::SIZE.is_multiple_of(2));
        }
        let mut peer0 = None;
        let mut peer1 = None;
        let (local0, local1) = self.linear.forward_quantized_halves_split_cluster(
            device,
            input,
            |device, half, remote| {
                let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                if half == 0 {
                    peer0 = Some(exchanged);
                } else {
                    peer1 = Some(exchanged);
                }
            },
        );
        let peer0 = peer0.unwrap();
        let peer1 = peer1.unwrap();
        reduce_scatter_tiles(device, |device, at, s0, s1| {
            load_local_remote_pair(device, &local0, &local1, &peer0, &peer1, at, s0, s1);
        })
    }
}

impl<'x, In: AxisName, Width: AxisName, S: AxisName, const P: usize, W, Sc, Format>
    Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatter<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        LocalRemote<true>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(256));
            assert!(Width::SIZE.is_multiple_of(2));
        }
        let mut peer0 = None;
        let mut peer1 = None;
        let (local0, local1) = self.linear.forward_quantized_halves_split_block(
            device,
            input,
            |device, half, remote| {
                let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                if half == 0 {
                    peer0 = Some(exchanged);
                } else {
                    peer1 = Some(exchanged);
                }
            },
        );
        let peer0 = peer0.unwrap();
        let peer1 = peer1.unwrap();
        reduce_scatter_tiles(device, |device, at, s0, s1| {
            load_local_remote_pair(device, &local0, &local1, &peer0, &peer1, at, s0, s1);
        })
    }
}

impl<'x, In: AxisName, Width: AxisName, S: AxisName, const P: usize, W, Sc, Format>
    Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatter<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        LocalRemoteQuarters,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(4));
            assert!(TileParts::<Width, 1>::SIZE.is_multiple_of(4));
        }
        let (mut p0, mut p1, mut p2, mut p3) = (None, None, None, None);
        let [l0, l1, l2, l3] =
            self.linear
                .forward_quantized_quarters_split(device, input, |device, q, remote| {
                    let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                    if q == 0 {
                        p0 = Some(exchanged);
                    } else if q == 1 {
                        p1 = Some(exchanged);
                    } else if q == 2 {
                        p2 = Some(exchanged);
                    } else {
                        p3 = Some(exchanged);
                    }
                });
        let (p0, p1, p2, p3) = (p0.unwrap(), p1.unwrap(), p2.unwrap(), p3.unwrap());
        reduce_scatter_tiles(device, |device, at, s0, s1| {
            load_local_remote_quarters(
                device,
                (&l0, &l1, &l2, &l3),
                (&p0, &p1, &p2, &p3),
                at,
                s0,
                s1,
            );
        })
    }
}

#[derive(DeviceSend)]
pub struct LinearScatterNorm<
    L,
    P,
    Width: AxisName,
    const EPSILON: usize,
    const K: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
    Order = Canonical,
> {
    pub linear: L,
    pub weight: Weight<m![Width], Chips, T>,
    _placement: PhantomData<(P, Order)>,
}

impl<L, P, Width: AxisName, const EPSILON: usize, const K: usize, Chips: M, T, Order>
    LinearScatterNorm<L, P, Width, EPSILON, K, Chips, T, Order>
{
    pub fn new(linear: L, weight: Weight<m![Width], Chips, T>) -> Self {
        Self {
            linear,
            weight,
            _placement: PhantomData,
        }
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    S: AxisName,
    const P: usize,
    const EPSILON: usize,
    const K: usize,
    W,
    Sc,
    Format,
    T,
> Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatterNorm<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
        Canonical,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        type HalfW<W> = Symbol<Part<W, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, S, ShardPair, { HalfW<W> }]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(2));
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        let _ = self
            .linear
            .forward_quantized_halves(device, input, |device, half, buf| {
                // SAFETY: `Pieces<S, 2>` splits into two contiguous `S`-row blocks, one per destination chip.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, S, { HalfW<Width> }]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        S,
                        ShardPair = 1 #{!} 2,
                        { HalfW<Width> }
                    ]>(half),
                );
            });
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfW]` equals `Width`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_scatter_norm_tiles::<S, Width, EPSILON, K>(
            device,
            self.weight.tensor(),
            |device, at, s0, s1| {
                load_gathered_pair(device, &gathered, at, s0, s1);
            },
        )
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    S: AxisName,
    const P: usize,
    const EPSILON: usize,
    const K: usize,
    W,
    Sc,
    Format,
    T,
> Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatterNorm<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
        LocalRemote<false>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(2));
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let mut peer0 = None;
        let mut peer1 = None;
        let (local0, local1) = if const { S::SIZE == 128 } {
            self.linear.forward_quantized_halves_split_cluster(
                device,
                input,
                |device, half, remote| {
                    let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                    if half == 0 {
                        peer0 = Some(exchanged);
                    } else {
                        peer1 = Some(exchanged);
                    }
                },
            )
        } else {
            self.linear.forward_quantized_halves_split_block(
                device,
                input,
                |device, half, remote| {
                    let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                    if half == 0 {
                        peer0 = Some(exchanged);
                    } else {
                        peer1 = Some(exchanged);
                    }
                },
            )
        };
        let peer0 = peer0.unwrap();
        let peer1 = peer1.unwrap();
        reduce_scatter_norm_tiles::<S, Width, EPSILON, K>(
            device,
            self.weight.tensor(),
            |device, at, s0, s1| {
                load_local_remote_pair(device, &local0, &local1, &peer0, &peer1, at, s0, s1);
            },
        )
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    S: AxisName,
    const P: usize,
    const EPSILON: usize,
    const K: usize,
    W,
    Sc,
    Format,
    T,
> Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatterNorm<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
        LocalRemoteQuarters,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
            assert!(Width::SIZE.is_multiple_of(4));
            assert!(TileParts::<Width, 1>::SIZE.is_multiple_of(4));
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let (mut p0, mut p1, mut p2, mut p3) = (None, None, None, None);
        let [l0, l1, l2, l3] =
            self.linear
                .forward_quantized_quarters_split(device, input, |device, q, remote| {
                    let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                    if q == 0 {
                        p0 = Some(exchanged);
                    } else if q == 1 {
                        p1 = Some(exchanged);
                    } else if q == 2 {
                        p2 = Some(exchanged);
                    } else {
                        p3 = Some(exchanged);
                    }
                });
        let (p0, p1, p2, p3) = (p0.unwrap(), p1.unwrap(), p2.unwrap(), p3.unwrap());
        reduce_scatter_norm_tiles::<S, Width, EPSILON, K>(
            device,
            self.weight.tensor(),
            |device, at, s0, s1| {
                load_local_remote_quarters(
                    device,
                    (&l0, &l1, &l2, &l3),
                    (&p0, &p1, &p2, &p3),
                    at,
                    s0,
                    s1,
                );
            },
        )
    }
}

#[derive(DeviceSend)]
pub struct ReduceScatterRms<
    P,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
> {
    pub weight: Weight<m![Width], Chips, T>,
    _placement: PhantomData<P>,
}

impl<P, Width: AxisName, const EPSILON: usize, Chips: M, T>
    ReduceScatterRms<P, Width, EPSILON, Chips, T>
{
    pub fn new(weight: Weight<m![Width], Chips, T>) -> Self {
        Self {
            weight,
            _placement: PhantomData,
        }
    }
}

impl<S: AxisName, Width: AxisName, const EPSILON: usize, const N: usize, T>
    Op<Rows<bf16, N, Pieces<S, N>, Width>>
    for ReduceScatterRms<Parallel<N>, Width, EPSILON, ChipMap<N>, T>
where
    T: Borrow<HbmTensor<bf16, ChipMap<N>, m![Width]>>,
{
    type Output = Rows<bf16, N, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        input: Rows<bf16, N, Pieces<S, N>, Width>,
    ) -> Self::Output {
        type Gathered<S, W, const N: usize> =
            HbmTensor<bf16, m![{ O<N> }], m![{ Symbol<Shard<N>> }, S, W]>;
        const {
            assert!(N == 2);
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(128));
        }
        // SAFETY: `Pieces<S, N>` splits into `N` contiguous `S`-row blocks, one per destination chip.
        let parts = unsafe { input.view().reshape::<ChipMap<N>, m![{ O<N> }, S, Width]>() };
        let mut gathered: Gathered<S, Width, N> = HbmTensor::new();
        parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        // SAFETY: destination chip index `O<N>` equals `ChipMap<N>` on the owning chip.
        let gathered: HbmTensor<bf16, ChipMap<N>, m![{ Symbol<Shard<N>> }, S, Width]> =
            unsafe { gathered.reshape() };

        let tiles = S::SIZE / 128;
        let weight = tile_feature::<S, Width, 1, ChipMap<N>>(device, self.weight.tensor());
        let mut output: Rows<bf16, N, S, Width> = HbmTensor::new();

        let load_pair = |device: &mut Device,
                         at: usize,
                         s0: &mut NormTile<bf16, S, Width, 1, ChipMap<N>>,
                         s1: &mut NormTile<bf16, S, Width, 1, ChipMap<N>>| {
            let tiled = gathered.view().tile::<m![S / 128], 1, m![
                { Symbol<Shard<N>> },
                S / 128 = 1 # (S / 128),
                S % 128,
                Width
            ]>(at);
            tiled
                .tile::<m![{ Symbol<Shard<N>> }], 1, m![
                    { Symbol<Shard<N>> } = 1 # ({ Symbol<Shard<N>> }),
                    S / 128 = 1 # (S / 128),
                    S % 128,
                    Width
                ]>(0)
                .to_dm_view(&mut device.tdma, s0.view_mut());
            tiled
                .tile::<m![{ Symbol<Shard<N>> }], 1, m![
                    { Symbol<Shard<N>> } = 1 # ({ Symbol<Shard<N>> }),
                    S / 128 = 1 # (S / 128),
                    S % 128,
                    Width
                ]>(1)
                .to_dm_view(&mut device.tdma, s1.view_mut());
        };

        let run_tile = |device: &mut Device,
                        s0: &NormTile<bf16, S, Width, 1, ChipMap<N>>,
                        s1: &NormTile<bf16, S, Width, 1, ChipMap<N>>,
                        out: &mut NormTile<bf16, S, Width, 1, ChipMap<N>>| {
            let sum_f32: NormTile<f32, S, Width, 1, ChipMap<N>> = device
                .main
                .begin_interleaved::<ShardPair, _, _, _, _, _>(s0.view(), s1.view())
                .fetch::<m![{ TilePart<Width, 1> } / 8, ShardPair], m![Width % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TilePart<Width, 1> } / 8, ShardPair], m![Width % 8]>()
                .vector_init()
                .vector_zip::<
                    ShardPair,
                    m![{ TilePart<Width, 1> } / 8],
                    m![{ TilePart<Width, 1> } / 8, Width % 8 / 4 % 2],
                    m![Width % 4],
                >(FpBinaryOp::AddF)
                .vector_final()
                .commit_trim::<m![Width % 8]>()
                .commit();
            norm_f32_tile::<f32, Width, S, EPSILON, ChipMap<N>>(device, &sum_f32, &weight, out);
        };

        let mut store_tile =
            |device: &mut Device, out: &NormTile<bf16, S, Width, 1, ChipMap<N>>, at: usize| {
                out.view().to_hbm_view(
                    &mut device.tdma,
                    output.view_mut().tile::<m![S / 128], 1, m![
                        S / 128 = 1 #{!} (S / 128),
                        S % 128,
                        Width
                    ]>(at),
                );
            };

        let (mut a0, mut a1): (
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut b0, mut b1): (
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut out_a, mut out_b): (
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
            NormTile<bf16, S, Width, 1, ChipMap<N>>,
        ) = (DmTensor::new(), DmTensor::new());

        load_pair(device, 0, &mut a0, &mut a1);
        if const { S::SIZE / 128 == 1 } {
            run_tile(device, &a0, &a1, &mut out_a);
            store_tile(device, &out_a, 0);
        } else if const { S::SIZE / 128 == 2 } {
            load_pair(device, 1, &mut b0, &mut b1);
            run_tile(device, &a0, &a1, &mut out_a);
            store_tile(device, &out_a, 0);
            run_tile(device, &b0, &b1, &mut out_b);
            store_tile(device, &out_b, 1);
        } else {
            load_pair(device, 1, &mut b0, &mut b1);
            for pair in 0..tiles / 2 {
                let at = 2 * pair;
                run_tile(device, &a0, &a1, &mut out_a);
                load_pair(device, (at + 2).min(tiles - 1), &mut a0, &mut a1);
                store_tile(device, &out_a, at);
                run_tile(device, &b0, &b1, &mut out_b);
                load_pair(device, (at + 3).min(tiles - 1), &mut b0, &mut b1);
                store_tile(device, &out_b, at + 1);
            }
            if const { (S::SIZE / 128) % 2 == 1 } {
                run_tile(device, &a0, &a1, &mut out_a);
                store_tile(device, &out_a, tiles - 1);
            }
        }
        output
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    S: AxisName,
    const P: usize,
    const EPSILON: usize,
    const K: usize,
    W,
    Sc,
    Format,
    T,
> Op<&'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>>
    for LinearScatterNorm<
        Linear<In, Width, ChipMap<2>, fp8::Rows<m![In], m![Width], W, Sc, Format>>,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
        LocalRemote<true>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<Pieces<S, 2>, In, P, ChipMap<2>>,
    ) -> Self::Output {
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE.is_multiple_of(256));
            assert!(Width::SIZE.is_multiple_of(2));
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let mut peer0 = None;
        let mut peer1 = None;
        let (local0, local1) = self.linear.forward_quantized_halves_split_block(
            device,
            input,
            |device, half, remote| {
                let exchanged = remote.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
                if half == 0 {
                    peer0 = Some(exchanged);
                } else {
                    peer1 = Some(exchanged);
                }
            },
        );
        let peer0 = peer0.unwrap();
        let peer1 = peer1.unwrap();
        reduce_scatter_norm_tiles::<S, Width, EPSILON, K>(
            device,
            self.weight.tensor(),
            |device, at, s0, s1| {
                load_local_remote_pair(device, &local0, &local1, &peer0, &peer1, at, s0, s1);
            },
        )
    }
}

impl<'x, In: AxisName, Width: AxisName, P: AxisName, W, Sc, Order>
    Op<&'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>>
    for LinearScatter<
        Linear<
            In,
            Width,
            ChipMap<2>,
            fp8::Rows<
                m![In],
                m![Width],
                W,
                Sc,
                crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
            >,
        >,
        Parallel<2>,
        Order,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
    ) -> Self::Output {
        let partial = Op::forward(&self.linear, device, input).0;
        Small(Module::forward(
            &super::AllReduce::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            partial,
        ))
    }
}

impl<
    'x,
    In: AxisName,
    Width: AxisName,
    P: AxisName,
    const EPSILON: usize,
    const K: usize,
    W,
    Sc,
    T,
    Order,
> Op<&'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>>
    for LinearScatterNorm<
        Linear<
            In,
            Width,
            ChipMap<2>,
            fp8::Rows<
                m![In],
                m![Width],
                W,
                Sc,
                crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
            >,
        >,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
        Order,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
    ) -> Self::Output {
        let gathered = if const {
            P::SIZE == 8
                && crate::ops::linear::rows::Passes::<
                    In,
                    Width,
                    crate::tensor::form::grouped::DefaultTile,
                >::SIZE
                    >= 2
                && crate::ops::linear::rows::Passes::<
                    In,
                    Width,
                    crate::tensor::form::grouped::DefaultTile,
                >::SIZE
                    .is_multiple_of(2)
        } {
            self.linear.forward_small_broadcast(device, &input.0)
        } else {
            let partial = Op::forward(&self.linear, device, input).0;
            let mut g: HbmTensor<bf16, super::Broadcast<2>, m![{ Symbol<Shard<2>> }, P, Width]> =
                HbmTensor::new();
            partial.view().to_hbm_view(&mut device.tdma, g.view_mut());
            g
        };
        // SAFETY: both chips hold the identical two-shard buffer, matching `[ShardPair, P, Width]`.
        let pair: HbmTensor<bf16, ChipMap<2>, m![ShardPair, P, Width]> =
            unsafe { gathered.reshape() };
        crate::ops::normalization::RmsNorm::<Width, EPSILON, ChipMap<2>, _>::new(Weight::new(
            self.weight.tensor(),
        ))
        .forward_small_pair(device, &pair)
    }
}

impl<'x, PrevIn: AxisName, In: AxisName, Width: AxisName, P: AxisName, W, Sc, Order>
    Op<&'x crate::ops::swiglu::rows::SmallSwiGluDm<PrevIn, In, P, ChipMap<2>>>
    for LinearScatter<
        Linear<
            In,
            Width,
            ChipMap<2>,
            fp8::Rows<
                m![In],
                m![Width],
                W,
                Sc,
                crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
            >,
        >,
        Parallel<2>,
        Order,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x crate::ops::swiglu::rows::SmallSwiGluDm<PrevIn, In, P, ChipMap<2>>,
    ) -> Self::Output {
        let mut partial: HbmTensor<bf16, ChipMap<2>, m![P, Width]> = HbmTensor::new();
        self.linear.forward_small_from_dm(
            device,
            |device, in_dm| input.copy_to_dp_in_dm::<Width>(device, in_dm),
            &mut partial,
        );
        Small(Module::forward(
            &super::AllReduce::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            partial,
        ))
    }
}

impl<
    'x,
    PrevIn: AxisName,
    In: AxisName,
    Width: AxisName,
    P: AxisName,
    const EPSILON: usize,
    const K: usize,
    W,
    Sc,
    T,
    Order,
> Op<&'x crate::ops::swiglu::rows::SmallSwiGluDm<PrevIn, In, P, ChipMap<2>>>
    for LinearScatterNorm<
        Linear<
            In,
            Width,
            ChipMap<2>,
            fp8::Rows<
                m![In],
                m![Width],
                W,
                Sc,
                crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
            >,
        >,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
        Order,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x crate::ops::swiglu::rows::SmallSwiGluDm<PrevIn, In, P, ChipMap<2>>,
    ) -> Self::Output {
        let gathered = self
            .linear
            .forward_small_broadcast_from_dm::<P>(device, |device, in_dm| {
                input.copy_to_dp_in_dm::<Width>(device, in_dm)
            });
        // SAFETY: both chips hold the identical two-shard buffer, matching `[ShardPair, P, Width]`.
        let pair: HbmTensor<bf16, ChipMap<2>, m![ShardPair, P, Width]> =
            unsafe { gathered.reshape() };
        crate::ops::normalization::RmsNorm::<Width, EPSILON, ChipMap<2>, _>::new(Weight::new(
            self.weight.tensor(),
        ))
        .forward_small_pair(device, &pair)
    }
}

impl<P: AxisName, S: AxisName, W: AxisName, Env>
    Module<
        (
            crate::tensor::live::Small<HbmTensor<bf16, ChipMap<2>, m![P, W]>>,
            PhantomData<S>,
        ),
        Env,
        &mut (),
    > for ReduceScatter<Parallel<2>>
{
    type Output = HbmTensor<bf16, ChipMap<2>, m![S, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        (input, _): (
            crate::tensor::live::Small<HbmTensor<bf16, ChipMap<2>, m![P, W]>>,
            PhantomData<S>,
        ),
    ) -> Self::Output {
        type Full<S> = super::Pieces<S, 2>;
        const {
            assert!(P::SIZE <= S::SIZE && S::SIZE <= 256);
        }
        let mut full: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Full<S>> }, W]> = HbmTensor::new();
        let mut zeros: DmTensor<
            bf16,
            ChipMap<2>,
            m![{ Symbol<Full<S>> } / S],
            m![{ Symbol<Full<S>> } % S # 256],
            m![W],
        > = DmTensor::new();
        zeros
            .view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        zeros.view().to_hbm_view(&mut device.tdma, full.view_mut());
        let mut dst: HbmTensor<bf16, ChipMap<2>, m![P # ({ Symbol<Full<S>> }), W]> =
            unsafe { full.reshape() };
        input.0.view().to_hbm_view(&mut device.tdma, dst.view_mut());
        let full: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Full<S>> }, W]> =
            unsafe { dst.reshape() };
        Module::forward(self, device, (), &mut (), full)
    }
}

impl<
    'l,
    'a,
    'v,
    S: AxisName,
    Width: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    const EPSILON: usize,
    const K: usize,
    Router,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
    T,
>
    Op<(
        Rows<bf16, 2, Pieces<S, 2>, Width>,
        &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
        &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
        &'v Value<ChipMap<2>>,
    )>
    for LinearScatterNorm<
        WithResidual<
            GroupedMoe<
                LOCAL_EXPERTS,
                TOP_K,
                Router,
                StackedSwiGlu<
                    Pieces<S, 2>,
                    Width,
                    Intermediate,
                    Experts,
                    TopK,
                    Wave,
                    ChipMap<2>,
                    StackedFp8<
                        Experts,
                        Width,
                        Intermediate,
                        ChipMap<2>,
                        GuCodes,
                        GuScales,
                        DownCodes,
                        DownScales,
                    >,
                    LocalIds,
                    RowRanks,
                >,
            >,
        >,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
    >
where
    Router: for<'r> Op<
            &'r HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            Output = Routes<Pieces<S, 2>, TopK, ChipMap<2>>,
        >,
    GuCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, GuPackets<Experts, Width, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, ChipMap<2>, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, DownPackets<Experts, Width, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, ChipMap<2>, DownScaleLayout<Experts, Width, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, ChipMap<2>, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, 1 # 2]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = QuantizedRows<S, Width, K, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        (x, logits, residual, live_rows): (
            Rows<bf16, 2, Pieces<S, 2>, Width>,
            &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
            &'v Value<ChipMap<2>>,
        ),
    ) -> Self::Output {
        type HalfS<S> = Symbol<Part<S, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, ShardPair, { HalfS<S> }, W]>;
        const {
            assert!(TileRows::<Width, 1>::SIZE == 128);
            assert!(S::SIZE == 128 || S::SIZE == 256);
            assert!(Width::SIZE.is_multiple_of(K));
            assert!(K.is_multiple_of(TileParts::<Width, 1>::SIZE));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<Width, K>::SIZE.is_multiple_of(8));
        }
        let routes = self.linear.0.router.forward(&mut *device, logits);
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear.0.routed.run_halves_live(
            device,
            &x,
            &routes,
            Some(residual),
            Some(live_rows),
            |device, half, buf| {
                // SAFETY: `RowHalves == O<2>` and `Part<Pieces<S, 2>, 4> == Part<S, 2>`.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, { HalfS<S> }, Width]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        ShardPair = 1 #{!} 2,
                        { HalfS<S> },
                        Width
                    ]>(half),
                );
            },
        );
        // SAFETY: destination chip index `O<2>` equals `ChipMap<2>` and `[ShardPair, HalfS]` equals `S`.
        let gathered: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Shard<2>> }, S, Width]> =
            unsafe { gathered_raw.reshape() };
        reduce_norm_gathered::<S, Width, EPSILON, K>(device, &gathered, self.weight.tensor())
    }
}

impl<
    'l,
    'a,
    'v,
    P: AxisName,
    S: AxisName,
    Width: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    const EPSILON: usize,
    const K: usize,
    Router,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
    T,
>
    Op<(
        Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
        &'l Small<HbmTensor<bf16, ChipMap<2>, m![P, Experts]>>,
        &'a Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
        &'v Value<ChipMap<2>>,
    )>
    for LinearScatterNorm<
        WithResidual<
            GroupedMoe<
                LOCAL_EXPERTS,
                TOP_K,
                Router,
                StackedSwiGlu<
                    Pieces<S, 2>,
                    Width,
                    Intermediate,
                    Experts,
                    TopK,
                    Wave,
                    ChipMap<2>,
                    StackedFp8<
                        Experts,
                        Width,
                        Intermediate,
                        ChipMap<2>,
                        GuCodes,
                        GuScales,
                        DownCodes,
                        DownScales,
                    >,
                    LocalIds,
                    RowRanks,
                >,
            >,
        >,
        Parallel<2>,
        Width,
        EPSILON,
        K,
        ChipMap<2>,
        T,
    >
where
    Router: for<'r> Op<
            &'r HbmTensor<bf16, ChipMap<2>, m![P, Experts]>,
            Output = Routes<P, TopK, ChipMap<2>>,
        >,
    GuCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, GuPackets<Experts, Width, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, ChipMap<2>, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, DownPackets<Experts, Width, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, ChipMap<2>, DownScaleLayout<Experts, Width, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, ChipMap<2>, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, 1 # 2]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        (x, logits, residual, live_rows): (
            Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
            &'l Small<HbmTensor<bf16, ChipMap<2>, m![P, Experts]>>,
            &'a Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
            &'v Value<ChipMap<2>>,
        ),
    ) -> Self::Output {
        let routes = self.linear.0.router.forward(&mut *device, &logits.0);
        let partial = self.linear.0.routed.run_for::<P>(
            device,
            &x.0,
            &routes,
            Some(&residual.0),
            Some(live_rows),
        );
        let reduced = Small(Module::forward(
            &super::AllReduce::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            partial,
        ));
        Op::forward(
            &crate::ops::normalization::RmsNorm::<Width, EPSILON, ChipMap<2>, _>::new(Weight::new(
                self.weight.tensor(),
            )),
            device,
            &reduced,
        )
    }
}

impl<
    'l,
    'a,
    'v,
    S: AxisName,
    Width: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    Router,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        Rows<bf16, 2, Pieces<S, 2>, Width>,
        &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
        &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
        &'v Value<ChipMap<2>>,
    )>
    for LinearScatter<
        WithResidual<
            GroupedMoe<
                LOCAL_EXPERTS,
                TOP_K,
                Router,
                StackedSwiGlu<
                    Pieces<S, 2>,
                    Width,
                    Intermediate,
                    Experts,
                    TopK,
                    Wave,
                    ChipMap<2>,
                    StackedFp8<
                        Experts,
                        Width,
                        Intermediate,
                        ChipMap<2>,
                        GuCodes,
                        GuScales,
                        DownCodes,
                        DownScales,
                    >,
                    LocalIds,
                    RowRanks,
                >,
            >,
        >,
        Parallel<2>,
    >
where
    Router: for<'r> Op<
            &'r HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            Output = Routes<Pieces<S, 2>, TopK, ChipMap<2>>,
        >,
    GuCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, GuPackets<Experts, Width, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, ChipMap<2>, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, DownPackets<Experts, Width, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, ChipMap<2>, DownScaleLayout<Experts, Width, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, ChipMap<2>, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, 1 # 2]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (x, logits, residual, live_rows): (
            Rows<bf16, 2, Pieces<S, 2>, Width>,
            &'l HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Experts]>,
            &'a Rows<bf16, 2, Pieces<S, 2>, Width>,
            &'v Value<ChipMap<2>>,
        ),
    ) -> Self::Output {
        type HalfS<S> = Symbol<Part<S, 2>>;
        type Gathered<S, W> =
            HbmTensor<bf16, m![{ O<2> }], m![{ Symbol<Shard<2>> }, ShardPair, { HalfS<S> }, W]>;
        let routes = self.linear.0.router.forward(&mut *device, logits);
        let mut gathered_raw: Gathered<S, Width> = HbmTensor::new();
        self.linear.0.routed.run_halves_live(
            device,
            &x,
            &routes,
            Some(residual),
            Some(live_rows),
            |device, half, buf| {
                // SAFETY: `RowHalves == O<2>` and `Part<Pieces<S, 2>, 4> == Part<S, 2>`.
                let parts = unsafe {
                    buf.view()
                        .reshape::<ChipMap<2>, m![{ O<2> }, { HalfS<S> }, Width]>()
                };
                parts.to_hbm_view(
                    &mut device.tdma,
                    gathered_raw.view_mut().tile::<m![ShardPair], 1, m![
                        { Symbol<Shard<2>> },
                        ShardPair = 1 #{!} 2,
                        { HalfS<S> },
                        Width
                    ]>(half),
                );
            },
        );
        // SAFETY: `[ShardPair, HalfS]` equals `S`, and flattening `[S, Width]` is contiguous.
        let flat = unsafe {
            gathered_raw
                .reshape::<m![{ O<2> }], m![{ Symbol<Shard<2>> }, { Symbol<Flat<S, Width>> }]>()
        };
        let reduced = ReduceScatter::<Parallel<2>>::default()
            .reduce_gathered::<bf16, Flat<S, Width>>(device, flat);
        // SAFETY: inverse of row-major flattening above.
        unsafe { reduced.reshape::<ChipMap<2>, m![S, Width]>() }
    }
}

impl<
    'l,
    'a,
    'v,
    P: AxisName,
    S: AxisName,
    Width: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    Router,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
        &'l Small<HbmTensor<bf16, ChipMap<2>, m![P, Experts]>>,
        &'a Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
        &'v Value<ChipMap<2>>,
    )>
    for LinearScatter<
        WithResidual<
            GroupedMoe<
                LOCAL_EXPERTS,
                TOP_K,
                Router,
                StackedSwiGlu<
                    Pieces<S, 2>,
                    Width,
                    Intermediate,
                    Experts,
                    TopK,
                    Wave,
                    ChipMap<2>,
                    StackedFp8<
                        Experts,
                        Width,
                        Intermediate,
                        ChipMap<2>,
                        GuCodes,
                        GuScales,
                        DownCodes,
                        DownScales,
                    >,
                    LocalIds,
                    RowRanks,
                >,
            >,
        >,
        Parallel<2>,
    >
where
    Router: for<'r> Op<
            &'r HbmTensor<bf16, ChipMap<2>, m![P, Experts]>,
            Output = Routes<P, TopK, ChipMap<2>>,
        >,
    GuCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, GuPackets<Experts, Width, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, ChipMap<2>, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, ChipMap<2>, DownPackets<Experts, Width, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, ChipMap<2>, DownScaleLayout<Experts, Width, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, ChipMap<2>, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, 1 # 2]>>,
{
    type Output = Rows<bf16, 2, S, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (x, logits, residual, live_rows): (
            Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
            &'l Small<HbmTensor<bf16, ChipMap<2>, m![P, Experts]>>,
            &'a Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>,
            &'v Value<ChipMap<2>>,
        ),
    ) -> Self::Output {
        const {
            assert!(S::SIZE >= P::SIZE && S::SIZE.is_multiple_of(P::SIZE));
        }
        let routes = self.linear.0.router.forward(&mut *device, &logits.0);
        let partial = self.linear.0.routed.run_for::<P>(
            device,
            &x.0,
            &routes,
            Some(&residual.0),
            Some(live_rows),
        );
        let reduced = Module::forward(
            &super::AllReduce::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            partial,
        );
        let mut padded: Rows<bf16, 2, S, Width> = HbmTensor::new();
        for blk in 0..S::SIZE / P::SIZE {
            // SAFETY: `S` splits into `S / P` blocks of `P` rows; tile 0 holds the live small rows.
            let dst = unsafe {
                padded
                    .view_mut()
                    .reshape::<ChipMap<2>, m![S / P, P, Width]>()
            }
            .tile::<m![S / P], 1, m![S / P = 1 #{!} (S / P), P, Width]>(blk);
            reduced.view().to_hbm_view(&mut device.tdma, dst);
        }
        padded
    }
}

impl<'x, In: AxisName, Width: AxisName, P: AxisName, const EPSILON: usize, W, Sc, T>
    Op<&'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>>
    for LinearScatterRms<
        Linear<
            In,
            Width,
            ChipMap<2>,
            fp8::Rows<
                m![In],
                m![Width],
                W,
                Sc,
                crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
            >,
        >,
        Parallel<2>,
        Width,
        EPSILON,
        ChipMap<2>,
        T,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Width>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Width]>>,
    T: Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Width]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
    ) -> Self::Output {
        let partial = Op::forward(&self.linear, device, input);
        let reduced = Small(Module::forward(
            &super::AllReduce::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            partial.0,
        ));
        Op::forward(
            &crate::ops::normalization::RmsNorm::<Width, EPSILON, ChipMap<2>, _>::new(Weight::new(
                self.weight.tensor(),
            )),
            device,
            &reduced,
        )
    }
}

impl<const N: usize> ReduceScatter<Parallel<N>> {
    fn scatter_prefix<D: OutputScalar, S: AxisName, W: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        input: Rows<D, N, Pieces<S, N>, W>,
    ) -> Rows<D, N, S, W> {
        type Pr<const P: usize> = Symbol<super::PrefixRows<P>>;
        type Gathered<D, W, const N: usize, const P: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Pr<P> }, W]>;
        const {
            assert!(N > 0);
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(512) && W::SIZE <= 32768);
        }
        // SAFETY: `Pieces<S, N>` splits into `N` contiguous `S`-row blocks; `Pr # S` selects each block's first `P` rows.
        let parts = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, { Pr<P> } # S, W]>()
        };
        let mut gathered: Gathered<D, W, N, P> = HbmTensor::new();
        parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        // SAFETY: flattening `[P, W]` preserves contiguous row-major element order per chip.
        let flat = unsafe {
            gathered.reshape::<
                m![{ O<N> }],
                m![{ Symbol<Shard<N>> }, { Symbol<Flat<super::PrefixRows<P>, W>> }],
            >()
        };
        let reduced = self.reduce_gathered::<D, Flat<super::PrefixRows<P>, W>>(device, flat);
        let mut output: Rows<D, N, S, W> = HbmTensor::new();
        // SAFETY: inverse of the row-major flattening above.
        let reduced_rows = unsafe { reduced.reshape::<ChipMap<N>, m![{ Pr<P> }, W]>() };
        // SAFETY: padded outer `S` targets each chip's first `P` contiguous output rows.
        let dst = unsafe {
            output
                .view_mut()
                .reshape::<ChipMap<N>, m![{ Pr<P> } # S, W]>()
        };
        reduced_rows.view().to_hbm_view(&mut device.tdma, dst);
        output
    }

    /// Reduce `N` gathered shards on each destination chip using 256-byte-aligned contiguous slice
    /// windows, fusing single-pass small shards and keeping large or multi-pass loads contiguous.
    pub(super) fn reduce_gathered<D: OutputScalar, F: AxisName>(
        &self,
        device: &mut Device,
        gathered: HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, F]>,
    ) -> HbmTensor<D, ChipMap<N>, m![F]> {
        type P<F> = Symbol<Passes<F>>;
        type AllPasses<F, const N: usize> = m![{ Symbol<ShardPasses<F, N>> }];
        if const { Passes::<F>::SIZE == 1 && F::SIZE <= FUSED_SHARD_MAX_ELEMS } {
            // SAFETY: `Passes * Win == F`; selecting pass 0 views the single contiguous window.
            let all: DmTensor<
                D,
                m![{ O<N> }],
                LocalClusters<F>,
                LocalSlices<F>,
                m![{ Symbol<Shard<N>> }, { Win<F> } % ({ C<F> })],
            > = unsafe {
                gathered
                    .view()
                    .reshape::<m![{ O<N> }], m![{ Symbol<Shard<N>> }, { P<F> }, { Win<F> }]>()
            }
            .tile::<m![{ P<F> }], 1, m![
                { Symbol<Shard<N>> },
                { P<F> } = 1 # ({ P<F> }),
                { Win<F> }
            ]>(0)
            .to_dm(&mut device.tdma);
            let mut output: HbmTensor<D, m![{ O<N> }], m![F]> = HbmTensor::new();
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<m![{ O<N> }], m![{ P<F> }, { Win<F> }]>()
            };
            D::sum_shards::<m![{ O<N> }], F, N>(device, all)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    target.tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 #{!} ({ P<F> }), { Win<F> }]>(0),
                );
            // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
            return unsafe { output.reshape::<ChipMap<N>, m![F]>() };
        }

        // SAFETY: `ShardPasses` flattens `[Shard<N>, Passes<F>]` in row-major order.
        let tiled = unsafe {
            gathered
                .view()
                .reshape::<m![{ O<N> }], m![{ Symbol<ShardPasses<F, N>> }, { Win<F> }]>()
        };
        let mut output: HbmTensor<D, m![{ O<N> }], m![F]> = HbmTensor::new();
        let passes = Passes::<F>::SIZE;
        if const { N == 2 } {
            let load_pair = |device: &mut Device,
                             pass: usize,
                             s0: &mut Local<D, m![{ O<N> }], F>,
                             s1: &mut Local<D, m![{ O<N> }], F>| {
                tiled
                    .tile::<AllPasses<F, N>, 1, m![
                        { Symbol<ShardPasses<F, N>> } = 1 # ({ Symbol<ShardPasses<F, N>> }),
                        { Win<F> }
                    ]>(pass)
                    .to_dm_view(&mut device.tdma, s0.view_mut());
                tiled
                    .tile::<AllPasses<F, N>, 1, m![
                        { Symbol<ShardPasses<F, N>> } = 1 # ({ Symbol<ShardPasses<F, N>> }),
                        { Win<F> }
                    ]>(passes + pass)
                    .to_dm_view(&mut device.tdma, s1.view_mut());
            };
            let mut store_pass = |device: &mut Device,
                                  sum: &Local<D, m![{ O<N> }], F>,
                                  pass: usize| {
                // SAFETY: as for the input windows.
                let target = unsafe {
                    output
                        .view_mut()
                        .reshape::<m![{ O<N> }], m![{ P<F> }, { Win<F> }]>()
                };
                sum.view().to_hbm_view(
                    &mut device.tdma,
                    target.tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 #{!} ({ P<F> }), { Win<F> }]>(
                        pass,
                    ),
                );
            };
            let (mut a0, mut a1): (Local<D, m![{ O<N> }], F>, Local<D, m![{ O<N> }], F>) =
                (DmTensor::new(), DmTensor::new());
            load_pair(device, 0, &mut a0, &mut a1);
            if const { Passes::<F>::SIZE == 1 } {
                let sum = D::sum_pair::<m![{ O<N> }], F>(device, &a0, &a1);
                store_pass(device, &sum, 0);
            } else {
                let (mut b0, mut b1): (Local<D, m![{ O<N> }], F>, Local<D, m![{ O<N> }], F>) =
                    (DmTensor::new(), DmTensor::new());
                load_pair(device, 1, &mut b0, &mut b1);
                let pairs = passes / 2;
                #[unroll]
                for pair in 0..pairs - 1 {
                    let at = 2 * pair;
                    let sum_a = D::sum_pair::<m![{ O<N> }], F>(device, &a0, &a1);
                    load_pair(device, at + 2, &mut a0, &mut a1);
                    store_pass(device, &sum_a, at);
                    let sum_b = D::sum_pair::<m![{ O<N> }], F>(device, &b0, &b1);
                    load_pair(device, at + 3, &mut b0, &mut b1);
                    store_pass(device, &sum_b, at + 1);
                }
                let last_even = 2 * (pairs - 1);
                let sum_a = D::sum_pair::<m![{ O<N> }], F>(device, &a0, &a1);
                if const { Passes::<F>::SIZE % 2 == 1 } {
                    load_pair(device, passes - 1, &mut a0, &mut a1);
                }
                store_pass(device, &sum_a, last_even);
                let sum_b = D::sum_pair::<m![{ O<N> }], F>(device, &b0, &b1);
                store_pass(device, &sum_b, last_even + 1);
                if const { Passes::<F>::SIZE % 2 == 1 } {
                    let sum = D::sum_pair::<m![{ O<N> }], F>(device, &a0, &a1);
                    store_pass(device, &sum, passes - 1);
                }
            }
            // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
            return unsafe { output.reshape::<ChipMap<N>, m![F]>() };
        }
        for pass in 0..passes {
            let load = |device: &mut Device, src: usize| -> Local<f32, m![{ O<N> }], F> {
                let tile: Local<D, m![{ O<N> }], F> = tiled
                    .tile::<AllPasses<F, N>, 1, m![
                        { Symbol<ShardPasses<F, N>> } = 1 # ({ Symbol<ShardPasses<F, N>> }),
                        { Win<F> }
                    ]>(src * passes + pass)
                    .to_dm(&mut device.tdma);
                widen::<D, m![{ O<N> }], F>(device, tile)
            };
            let mut sum = load(device, 0);
            #[unroll]
            for src in 1..N {
                let next = load(device, src);
                sum = add_local::<m![{ O<N> }], F>(device, sum, next);
            }
            // SAFETY: as for the input windows.
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<m![{ O<N> }], m![{ P<F> }, { Win<F> }]>()
            };
            D::narrow::<m![{ O<N> }], F>(device, sum)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    target.tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 #{!} ({ P<F> }), { Win<F> }]>(
                        pass,
                    ),
                );
        }
        // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
        unsafe { output.reshape::<ChipMap<N>, m![F]>() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::collective::CollectiveMap;
    use crate::ops::index::convert::Convert;
    use crate::schedule::generated::DmAct;
    use furiosa_opt_core::{Method, is_legal_convert, is_legal_mapping};

    axes![Rows = 64, Hidden = 4096];

    type Tp4FullRows = HbmTensor<bf16, ChipMap<4>, m![{ Symbol<Pieces<Rows, 4>> }, Hidden]>;
    type Tp4ShardRows = HbmTensor<bf16, ChipMap<4>, m![Rows, Hidden]>;
    type Tp4FullVec = HbmTensor<bf16, ChipMap<4>, m![Hidden]>;
    type Tp4ShardVec = HbmTensor<bf16, ChipMap<4>, m![{ Symbol<Part<Hidden, 4>> }]>;
    type Rs4Map = CollectiveMap<ChipMap<4>, Rows, Hidden>;

    const TR_SMALL: Transfer = ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD - 1);
    const TR_LARGE: Transfer = ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD);

    /// `ReduceScatter` switches TDMA/PDMA at `PCIE_THRESHOLD` and composes over `Mapping` and `Method`.
    #[test]
    fn reduce_scatter_selects_transfer_and_typechecks_over_core() {
        assert!(is_legal_mapping::<Rs4Map>());
        assert!(is_legal_convert::<DmAct, Rs4Map>(Transfer::Pdma));
        assert_eq!(TR_SMALL, Transfer::Tdma);
        assert_eq!(TR_LARGE, Transfer::Pdma);
        assert_eq!(
            ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD - 1),
            Context::Tdma
        );
        assert_eq!(
            ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD),
            Context::Pdma
        );

        let _check: fn(&mut Device, Tp4FullRows, Tp4FullVec) -> (Tp4ShardRows, Tp4ShardVec) =
            |device, rows, vec| {
                let op = ReduceScatter::<Parallel<4>>::default();
                let convert = Convert::<DmAct, Rs4Map, { Transfer::Pdma }>::new();
                let rows = Module::forward(
                    &convert,
                    device,
                    Method::<{ Context::Pdma }, { Transfer::Pdma }>,
                    &mut (),
                    rows,
                );
                let r = Module::forward(
                    &op,
                    device,
                    Method::<{ Context::Pdma }, { TR_LARGE }>,
                    &mut (),
                    rows,
                );
                let v = Module::forward(
                    &op,
                    device,
                    Method::<{ Context::Tdma }, { TR_SMALL }>,
                    &mut (),
                    vec,
                );
                (r, v)
            };
    }
}
