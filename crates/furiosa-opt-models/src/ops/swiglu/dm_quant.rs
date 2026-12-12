//! Dual-tier DM/HBM gate/up FP8 projection + zero-TDMA SwiGLU dynamic-FP8 quantization.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::rows::quantize_kept_blocks;
use super::{GateUp, Term};
use crate::ops::linear::rows::dm::DmQuantized;
use crate::ops::linear::rows::dm_fp8::Fp8Slab;
use crate::ops::linear::rows::grouped::{
    C0RowGroupsPad, C0Rows, PackedFp8, PairedHalfPasses, PairedKeptDm, PairedPassOut,
    PairedPassOutputs,
};
use crate::ops::linear::rows::{
    Bs, Cluster, Half, KChunk, KeptDm, KeptOutputs, PassOutputs, Passes, Quantized, QuantizedRows,
    RowBlock, SliceOutputs,
};
use crate::ops::linear::{Linear, PackedTile};
use crate::ops::pointwise::SwiGlu;
use crate::ops::vector::{Silu as _, Zip};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::form::fp8;
use crate::tensor::form::grouped::Packets;
use crate::tensor::memory::Dm;
use crate::{Module, Op};

type Hr<R> = Symbol<Half<R>>;

#[derive(Clone, Debug)]
struct DmStageRows<const C0: usize>;

impl<const C0: usize> AxisName for DmStageRows<C0> {
    const NAME: Ident = Ident::new("DmSwiGluStageRows");
    const SIZE: usize = if C0 <= 32 { 8 } else { C0 / 4 };
}

#[derive(Clone, Debug)]
struct GateFeatCopy<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for GateFeatCopy<In, I, R> {
    const NAME: Ident = Ident::new("DmGateFeatCopy");
    const SIZE: usize =
        PassOutputs::<In, GateUp<I>, R>::SIZE / KeptOutputs::<In, GateUp<I>, R>::SIZE;
}

pub(crate) type HalfSlice<In, I, R, const C0: usize> = m![
    { Symbol<GateUp<I>> } % ({ Symbol<PassOutputs<In, GateUp<I>, R>> })
        / ({ Symbol<SliceOutputs<In, GateUp<I>, R>> }),
    { Symbol<GateUp<I>> } % ({ Symbol<SliceOutputs<In, GateUp<I>, R>> })
        / ({ Symbol<KeptOutputs<In, GateUp<I>, R>> }),
    { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
];

pub(crate) type HalfElem<In, I, R, const C0: usize> = m![
    { Symbol<PairedHalfPasses<In, GateUp<I>, R>> },
    { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8,
    I % ({ Symbol<KeptOutputs<In, GateUp<I>, R>> })
];

pub(crate) type HalfDm<D, In, I, R, Chips, const C0: usize> =
    DmTensor<D, Chips, m![Term = 1 # 2], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>;

pub(crate) type HalfScaleDm<In, I, R, Chips, const C0: usize> = DmTensor<
    f32,
    Chips,
    m![Term = 1 # 2],
    HalfSlice<In, I, R, C0>,
    m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
>;

pub struct DmGateUp<In: AxisName, I: AxisName, R: AxisName, Chips: M = m![1]> {
    pub(crate) paired: PairedKeptDm<In, GateUp<I>, R, Chips, 128>,
    pub(crate) up_buf: HalfDm<bf16, In, I, R, Chips, 128>,
    pub(crate) kept: KeptDm<bf16, In, GateUp<I>, R, Chips>,
}

fn store_paired_pass_c0<In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    pass_out: &PairedPassOut<In, GateUp<I>, R, Chips, C0>,
    pass: usize,
    paired: &mut PairedKeptDm<In, GateUp<I>, R, Chips, 128>,
) {
    type Php<In0, I0, R0> = Symbol<PairedHalfPasses<In0, GateUp<I0>, R0>>;
    type Nr<In0, I0, R0> = Symbol<KeptOutputs<In0, GateUp<I0>, R0>>;
    // SAFETY: `C0/8 # 16` selects the active row-group prefix of `paired`.
    let dst = unsafe {
        paired.view_mut().reshape::<
            Chips,
            crate::ops::linear::rows::grouped::PairedCluster<GateUp<I>>,
            crate::ops::linear::rows::grouped::PairedKept<In, GateUp<I>, R, C0>,
            m![
                { Php<In, I, R> },
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8,
                { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
            ],
        >()
    }
    .tile::<m![{ Php<In, I, R> }], 1, m![
        { Php<In, I, R> } = 1 #{!} ({ Php<In, I, R> }),
        { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8,
        { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
    ]>(pass);
    pass_out.view().to_dm_view(&mut device.tdma, dst);
}

fn swiglu_quant_unpaired<In: AxisName, I: AxisName, R: AxisName, const K: usize, Chips: M>(
    device: &mut Device,
    kept: &KeptDm<bf16, In, GateUp<I>, R, Chips>,
) -> QuantizedRows<R, I, K, Chips> {
    type Np<In0, I0, R0> = Symbol<PassOutputs<In0, GateUp<I0>, R0>>;
    type Nr<In0, I0, R0> = Symbol<KeptOutputs<In0, GateUp<I0>, R0>>;
    type B<R0> = Symbol<RowBlock<R0>>;
    type Kc<I0, const K0: usize> = Symbol<KChunk<I0, K0>>;
    const {
        assert!(Half::<R>::SIZE == 128);
        assert!(I::SIZE.is_multiple_of(64));
        assert!(I::SIZE.is_multiple_of(K));
        assert!(256usize.is_multiple_of(K));
        assert!(KChunk::<I, K>::SIZE.is_multiple_of(8));
    }
    let mut codes: HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, I / ({ Kc<I, K> }), R % 128, I % ({ Kc<I, K> })],
    > = HbmTensor::new();
    let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
    let blocks = <Bs<R> as M>::SIZE;
    #[unroll]
    for b in 0..blocks {
        let mut full_dm: DmTensor<
            bf16,
            Chips,
            Cluster<R>,
            m![{ B<R> } % ({ Hr<R> }) # 256],
            m![{ Symbol<GateUp<I>> }],
        > = DmTensor::new();
        kept.view()
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { Symbol<GateUp<I>> } / ({ Np<In, I, R> }),
                { B<R> } % 8,
                { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
            ]>(b)
            .to_dm_view(&mut device.tdma, full_dm.view_mut());
        // SAFETY: `GateUp<I>` is laid out as `[Term, I]` (`2 * I`).
        let split = unsafe {
            full_dm
                .view()
                .reshape::<Chips, Cluster<R>, m![{ B<R> } % ({ Hr<R> }) # 256], m![Term, I]>()
        };
        let mut gate_dm: DmTensor<
            bf16,
            Chips,
            Cluster<R>,
            m![{ B<R> } % ({ Hr<R> }) # 256],
            m![I],
        > = DmTensor::new();
        split
            .clone()
            .tile::<m![Term], 1, m![Term = 1 # Term, I]>(0)
            .to_dm_view(&mut device.tdma, gate_dm.view_mut());
        let mut up_dm: DmTensor<bf16, Chips, Cluster<R>, m![{ B<R> } % ({ Hr<R> }) # 256], m![I]> =
            DmTensor::new();
        split
            .tile::<m![Term], 1, m![Term = 1 # Term, I]>(1)
            .to_dm_view(&mut device.tdma, up_dm.view_mut());
        let activated: DmTensor<bf16, Chips, Cluster<R>, m![{ B<R> } % ({ Hr<R> }) # 256], m![I]> =
            device
                .main
                .begin(gate_dm.view())
                .fetch::<m![I / 16], m![I % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![I / 8], m![I % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![I / 4], m![I % 4]>()
                .vector_silu()
                .vector_widen_concat::<m![I / 8], m![I % 8]>()
                .vector_final()
                .cast::<bf16, m![I % 8 # 16]>()
                .commit_trim::<m![I % 8]>()
                .commit();
        let prod_f32: DmTensor<f32, Chips, Cluster<R>, m![{ B<R> } % ({ Hr<R> }) # 256], m![I]> =
            device
                .main
                .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_dm.view())
                .fetch::<m![I / 64, Term, I % 64 / 8], m![I % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![I / 64, Term, I % 64 / 8], m![I % 8]>()
                .vector_init()
                .vector_zip::<Term, m![I / 8], m![I / 4], m![I % 4]>(FpBinaryOp::MulF(
                    FpMulAlu::Mul0,
                ))
                .vector_final()
                .commit_trim::<m![I % 8]>()
                .commit();
        let row_scale: DmTensor<
            f32,
            Chips,
            Cluster<R>,
            m![{ B<R> } % ({ Hr<R> }) # 256],
            m![1 # 8],
        > = device
            .main
            .begin(prod_f32.view())
            .fetch::<m![I / 8], m![I % 8]>()
            .collect::<m![I / 8], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
            .vector_narrow_split::<m![I / 4], m![I % 4]>()
            .vector_intra_slice_reduce::<I, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_fp_div(448.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let scale_vrf: VrfTensor<
            f32,
            Chips,
            Cluster<R>,
            m![{ B<R> } % ({ Hr<R> }) # 256],
            m![1 # 8],
        > = device
            .sub
            .begin(row_scale.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let prod_f8: DmTensor<f8e4m3, Chips, Cluster<R>, m![{ B<R> } % ({ Hr<R> }) # 256], m![I]> =
            device
                .main
                .begin(prod_f32.view())
                .fetch::<m![I / 8], m![I % 8]>()
                .collect::<m![I / 8], m![I % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![I / 4], m![I % 4]>()
                .vector_fp_div(&scale_vrf)
                .vector_widen_concat::<m![I / 8], m![I % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![I % 8 # 32]>()
                .commit_trim::<m![I % 8]>()
                .commit();
        let mut staged: DmTensor<
            f8e4m3,
            Chips,
            Cluster<R>,
            m![I / ({ Kc<I, K> }) # 256],
            m![{ B<R> } % ({ Hr<R> }), I % ({ Kc<I, K> })],
        > = DmTensor::new();
        prod_f8
            .view()
            .to_dm_view(&mut device.tdma, staged.view_mut());
        // SAFETY: `R / 128 == Bs * 2` where `2 == B / Hr`.
        let c_dst = unsafe {
            codes.view_mut().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                I / ({ Kc<I, K> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Kc<I, K> })
            ]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            { B<R> } / ({ Hr<R> }),
            I / ({ Kc<I, K> }),
            { B<R> } % ({ Hr<R> }),
            I % ({ Kc<I, K> })
        ]>(b);
        staged.view().to_hbm_view(&mut device.tdma, c_dst);
        let mut gathered: DmTensor<
            f32,
            Chips,
            Cluster<R>,
            m![{ B<R> } % ({ Hr<R> }) / 8 # 256],
            m![{ B<R> } % 8, 1 # 8],
        > = DmTensor::new();
        row_scale
            .view()
            .to_dm_view(&mut device.tdma, gathered.view_mut());
        let packed_scales: DmTensor<
            f32,
            Chips,
            Cluster<R>,
            m![{ B<R> } % ({ Hr<R> }) / 8 # 256],
            m![{ B<R> } % 8],
        > = device
            .main
            .begin(gathered.view())
            .fetch::<m![{ B<R> } % 8], m![1 # 8]>()
            .collect::<m![{ B<R> } % 8], m![1 # 8]>()
            .transpose::<m![{ B<R> } % 8 / 2], m![{ B<R> } % 2 # 8]>()
            .commit_trim::<m![{ B<R> } % 2]>()
            .commit();
        let mut scales_burst: DmTensor<
            f32,
            Chips,
            Cluster<R>,
            m![1 # 256],
            m![{ B<R> } % ({ Hr<R> })],
        > = DmTensor::new();
        packed_scales
            .view()
            .to_dm_view(&mut device.tdma, scales_burst.view_mut());
        // SAFETY: `R == Bs * 2 * Hr`.
        let s_dst = unsafe {
            scales
                .view_mut()
                .reshape::<Chips, m![{ Bs<R> }, { B<R> } / ({ Hr<R> }), { B<R> } % ({ Hr<R> })]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            { B<R> } / ({ Hr<R> }),
            { B<R> } % ({ Hr<R> })
        ]>(b);
        scales_burst.view().to_hbm_view(&mut device.tdma, s_dst);
    }
    QuantizedRows { codes, scales }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, const P_IN: usize, Chips: M, W, S, Tile: AxisName>
    !Op<(
        &'x DmQuantized<R, In, P_IN, Chips>,
        &'x Fp8Slab<In, GateUp<I>, R, Chips, Tile>,
        usize,
    )>
    for Linear<
        In,
        GateUp<I>,
        Chips,
        fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
    >
{
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P_IN: usize,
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
            &'x DmQuantized<R, In, P_IN, Chips>,
            &'x Fp8Slab<In, GateUp<I>, R, Chips, Tile>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    >
    for Linear<
        In,
        GateUp<I>,
        Chips,
        fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = DmGateUp<In, I, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, slab0, live): (
            &'x DmQuantized<R, In, P_IN, Chips>,
            &'x Fp8Slab<In, GateUp<I>, R, Chips, Tile>,
            usize,
        ),
    ) -> DmGateUp<In, I, R, Chips> {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "DM FP8 gate-up projection executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "DM FP8 gate-up projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "DM FP8 gate-up projection requires Quant::Inherit or Quant::Fp8"
            );
        }
        type Nr<In0, I0, R0> = Symbol<KeptOutputs<In0, GateUp<I0>, R0>>;
        type Np<In0, I0, R0> = Symbol<PassOutputs<In0, GateUp<I0>, R0>>;
        type B<R0> = Symbol<RowBlock<R0>>;
        let weight = PackedFp8::<In, GateUp<I>, Chips, Tile> {
            codes: self.affine.weight.0.borrow(),
            scales: self.affine.weight.1.borrow(),
        };
        let mut paired: PairedKeptDm<In, GateUp<I>, R, Chips, 128> = DmTensor::new();
        let mut up_buf: HalfDm<bf16, In, I, R, Chips, 128> = DmTensor::new();
        let mut kept: KeptDm<bf16, In, GateUp<I>, R, Chips> = DmTensor::new();
        if const { !Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2) } {
            if live <= 128 {
                weight.run_dm_unpaired::<R, P_IN>(device, input, slab0, |d, k, p| {
                    k.view().to_dm_view(
                        &mut d.tdma,
                        kept.view_mut()
                            .tile::<m![{ Bs<R> }], 1, m![
                                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                                { Symbol<GateUp<I>> } / ({ Np<In, I, R> }),
                                { B<R> } % 8,
                                { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                            ]>(0)
                            .tile::<m![{ Symbol<GateUp<I>> } / ({ Np<In, I, R> })], 1, m![
                                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                                { Symbol<GateUp<I>> } / ({ Np<In, I, R> }) = 1 #{!} ({ Symbol<GateUp<I>> } / ({ Np<In, I, R> })),
                                { B<R> } % 8,
                                { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                            ]>(p),
                    );
                });
            } else {
                weight.run_hbm_blocks::<R, P_IN>(device, &input.hbm, |d, k, b, p| {
                    k.view().to_dm_view(
                        &mut d.tdma,
                        kept.view_mut()
                            .tile::<m![{ Bs<R> }], 1, m![
                                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                                { Symbol<GateUp<I>> } / ({ Np<In, I, R> }),
                                { B<R> } % 8,
                                { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                            ]>(b)
                            .tile::<m![{ Symbol<GateUp<I>> } / ({ Np<In, I, R> })], 1, m![
                                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                                { Symbol<GateUp<I>> } / ({ Np<In, I, R> }) = 1 #{!} ({ Symbol<GateUp<I>> } / ({ Np<In, I, R> })),
                                { B<R> } % 8,
                                { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                            ]>(p),
                    );
                });
            }
            return DmGateUp {
                paired,
                up_buf,
                kept,
            };
        }
        if live <= 8 {
            weight.run_dm_paired_8_pref::<R, P_IN>(device, input, slab0, |d, k, p| {
                store_paired_pass_c0::<In, I, R, Chips, 8>(d, k, p, &mut paired);
            });
            copy_up_c0::<In, I, R, Chips, 8>(device, &paired, &mut up_buf);
        } else if live <= 32 {
            weight.run_dm_paired_32_pref::<R, P_IN>(device, input, slab0, |d, k, p| {
                store_paired_pass_c0::<In, I, R, Chips, 32>(d, k, p, &mut paired);
            });
            copy_up_c0::<In, I, R, Chips, 32>(device, &paired, &mut up_buf);
        } else if live <= 64 {
            weight.run_dm_paired_64_pref::<R, P_IN>(device, input, slab0, |d, k, p| {
                store_paired_pass_c0::<In, I, R, Chips, 64>(d, k, p, &mut paired);
            });
            copy_up_c0::<In, I, R, Chips, 64>(device, &paired, &mut up_buf);
        } else if live <= 128 {
            weight.run_dm_paired_128_pref::<R, P_IN>(device, input, slab0, |d, k, p| {
                store_paired_pass_c0::<In, I, R, Chips, 128>(d, k, p, &mut paired);
            });
            copy_up_c0::<In, I, R, Chips, 128>(device, &paired, &mut up_buf);
        } else {
            weight.run_hbm_blocks::<R, P_IN>(device, &input.hbm, |d, k, b, p| {
                k.view().to_dm_view(
                    &mut d.tdma,
                    kept.view_mut()
                        .tile::<m![{ Bs<R> }], 1, m![
                            { Bs<R> } = 1 #{!} ({ Bs<R> }),
                            { Symbol<GateUp<I>> } / ({ Np<In, I, R> }),
                            { B<R> } % 8,
                            { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                        ]>(b)
                        .tile::<m![{ Symbol<GateUp<I>> } / ({ Np<In, I, R> })], 1, m![
                            { Bs<R> } = 1 #{!} ({ Bs<R> }),
                            { Symbol<GateUp<I>> } / ({ Np<In, I, R> }) = 1 #{!} ({ Symbol<GateUp<I>> } / ({ Np<In, I, R> })),
                            { B<R> } % 8,
                            { Symbol<GateUp<I>> } % ({ Nr<In, I, R> })
                        ]>(p),
                );
            });
        }
        DmGateUp {
            paired,
            up_buf,
            kept,
        }
    }
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P_IN: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &'x DmQuantized<R, In, P_IN, Chips>,
            &'x Fp8Slab<In, GateUp<I>, R, Chips, Tile>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    >
    for Linear<
        In,
        GateUp<I>,
        Chips,
        fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = DmGateUp<In, I, R, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x DmQuantized<R, In, P_IN, Chips>,
            &'x Fp8Slab<In, GateUp<I>, R, Chips, Tile>,
            usize,
        ),
    ) -> DmGateUp<In, I, R, Chips> {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, const K: usize, Chips: M>
    !Op<(&'x DmGateUp<In, I, R, Chips>, usize)> for Quantized<Dm<SwiGlu>, K>
{
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const K: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&'x DmGateUp<In, I, R, Chips>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Quantized<Dm<SwiGlu>, K>
{
    type Output = QuantizedRows<R, I, K, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, live): (&'x DmGateUp<In, I, R, Chips>, usize),
    ) -> QuantizedRows<R, I, K, Chips> {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Quantized DM SwiGlu executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Quantized DM SwiGlu requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Quantized DM SwiGlu requires Quant::Inherit or Quant::Fp8"
            );
        }
        type Kc<I0, const K0: usize> = Symbol<KChunk<I0, K0>>;
        const {
            assert!(Half::<R>::SIZE == 128);
            assert!(I::SIZE.is_multiple_of(K));
            assert!(256usize.is_multiple_of(K));
            assert!(KChunk::<I, K>::SIZE.is_multiple_of(8));
        }
        let _ = PhantomData::<Kc<I, K>>;
        if const { !Passes::<In, GateUp<I>, R>::SIZE.is_multiple_of(2) } {
            return swiglu_quant_unpaired::<In, I, R, K, Chips>(device, &input.kept);
        }
        assert!(I::SIZE.is_multiple_of(PassOutputs::<In, GateUp<I>, R>::SIZE));
        if live <= 8 {
            swiglu_quant_dm_c0::<In, I, R, K, Chips, 8>(device, &input.paired, &input.up_buf)
        } else if live <= 32 {
            swiglu_quant_dm_c0::<In, I, R, K, Chips, 32>(device, &input.paired, &input.up_buf)
        } else if live <= 64 {
            swiglu_quant_dm_c0::<In, I, R, K, Chips, 64>(device, &input.paired, &input.up_buf)
        } else if live <= 128 {
            swiglu_quant_dm_c0::<In, I, R, K, Chips, 128>(device, &input.paired, &input.up_buf)
        } else {
            quantize_kept_blocks::<In, I, R, K, Chips>(device, &input.kept, None)
        }
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, const K: usize, Chips: M, PlainEnvArg: PlainEnv>
    Module<(&'x DmGateUp<In, I, R, Chips>, usize), PlainEnvArg, &mut ()>
    for Quantized<Dm<SwiGlu>, K>
{
    type Output = QuantizedRows<R, I, K, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&'x DmGateUp<In, I, R, Chips>, usize),
    ) -> QuantizedRows<R, I, K, Chips> {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

fn copy_up_c0<In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    paired: &PairedKeptDm<In, GateUp<I>, R, Chips, 128>,
    up_buf: &mut HalfDm<bf16, In, I, R, Chips, 128>,
) {
    // SAFETY: `C0/8 # 16` selects the active row-group prefix of Cluster 1 (`Up`) into Cluster 0.
    let up_src = unsafe {
        paired
            .view()
            .reshape::<Chips, m![Term], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>()
    }
    .cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(1);
    let up_dst = unsafe {
        up_buf
            .view_mut()
            .reshape::<Chips, m![Term = 1 # 2], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>()
    };
    up_src.to_dm_view(&mut device.tdma, up_dst);
}

fn swiglu_quant_dm_c0<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const K: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    paired: &PairedKeptDm<In, GateUp<I>, R, Chips, 128>,
    up_buf: &HalfDm<bf16, In, I, R, Chips, 128>,
) -> QuantizedRows<R, I, K, Chips> {
    type Np<In0, I0, R0> = Symbol<PairedPassOutputs<In0, GateUp<I0>, R0>>;
    type Ns<In0, I0, R0> = Symbol<SliceOutputs<In0, GateUp<I0>, R0>>;
    type Nr<In0, I0, R0> = Symbol<KeptOutputs<In0, GateUp<I0>, R0>>;
    type Kc<I0, const K0: usize> = Symbol<KChunk<I0, K0>>;
    assert!(K == 64);
    assert!(GateFeatCopy::<In, I, R>::SIZE == 16);
    assert!(C0RowGroupsPad::<R>::SIZE == 16);

    // SAFETY: `C0/8 # 16` selects the active row-group prefix of Cluster 0 (`Gate`) and `up_buf`.
    let gate = unsafe {
        paired
            .view()
            .reshape::<Chips, m![Term], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>()
    }
    .cluster_tile::<m![Term], 1, m![Term = 1 # 2]>(0);
    let up_v = unsafe {
        up_buf
            .view()
            .reshape::<Chips, m![Term = 1 # 2], HalfSlice<In, I, R, C0>, HalfElem<In, I, R, C0>>()
    };

    let activated: HalfDm<bf16, In, I, R, Chips, C0> = device
        .main
        .begin(gate)
        .fetch::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 16],
            m![I % 16],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_silu()
        .vector_widen_concat::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();

    let prod_f32: HalfDm<f32, In, I, R, Chips, C0> = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up_v)
        .fetch::<
            m![
                I / ({ Np<In, I, R> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8,
                I % ({ Nr<In, I, R> }) / 64,
                Term,
                I % 64 / 8
            ],
            m![I % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![
                I / ({ Np<In, I, R> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8,
                I % ({ Nr<In, I, R> }) / 64,
                Term,
                I % 64 / 8
            ],
            m![I % 8],
        >()
        .vector_init()
        .vector_zip::<
            Term,
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .commit_trim::<m![I % 8]>()
        .commit();

    let local_max: HalfScaleDm<In, I, R, Chips, C0> = device
        .main
        .begin(prod_f32.view())
        .fetch::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .collect::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_intra_slice_reduce::<I, m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_final()
        .transpose::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8 / 2], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 2 # 8]>()
        .commit_trim::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 2]>()
        .commit();

    let scales_dm: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        m![16, { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = device
        .main
        .begin(local_max.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .switch::<
            m![16, { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })],
            m![
                I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
            ],
        >(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<
            m![
                I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> })
            ],
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![
                I % ({ Np<In, I, R> }) / ({ Ns<In, I, R> }),
                I % ({ Ns<In, I, R> }) / ({ Nr<In, I, R> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8 / 4
            ],
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 4],
        >()
        .vector_intra_slice_reduce::<
            I,
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8 / 4],
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_concat::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .commit();

    // SAFETY: `16` broadcast copies match `HalfSlice` feature dims `(8, 2)`.
    let scales_src = unsafe {
        scales_dm.view().reshape::<
            Chips,
            m![Term = 1 # 2],
            HalfSlice<In, I, R, C0>,
            m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
        >()
    };
    let inv_scales_vrf: VrfTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        HalfSlice<In, I, R, C0>,
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8],
    > = device
        .sub
        .begin(scales_src)
        .fetch::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8 / 4], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_concat::<m![1], m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8]>()
        .vector_final()
        .to_vrf();

    let prod_f8: HalfDm<f8e4m3, In, I, R, Chips, C0> = device
        .main
        .begin(prod_f32.view())
        .fetch::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .collect::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_scales_vrf)
        .vector_widen_concat::<
            m![I / ({ Np<In, I, R> }), { Symbol<C0Rows<In, GateUp<I>, R, C0>> } % 8, I % ({ Nr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![I % 8 # 32]>()
        .commit_trim::<m![I % 8]>()
        .commit();

    let mut codes: HbmTensor<
        f8e4m3,
        Chips,
        m![R / 128, I / ({ Kc<I, K> }), R % 128, I % ({ Kc<I, K> })],
    > = HbmTensor::new();
    type Sr<const N: usize> = Symbol<DmStageRows<N>>;
    // SAFETY: stage `prod_f8` (`384 B = 2 * 192 B`) into `64 x 4 = 256` slices on Cluster 0 (`Sr * 192` = 256-B HBM bursts).
    let mut staged: DmTensor<
        f8e4m3,
        Chips,
        m![Term = 1 # 2],
        m![I / ({ Kc<I, K> }) # 64, { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / ({ Sr<C0> }) # 4],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } % ({ Sr<C0> }), I % ({ Kc<I, K> })],
    > = DmTensor::new();
    prod_f8
        .view()
        .to_dm_view(&mut device.tdma, staged.view_mut());
    // SAFETY: tile 0 holds rows `0..128` per K chunk; `C0 # 128` writes rows `0..C0` in 256-B bursts.
    let codes_dst = unsafe {
        codes
            .view_mut()
            .tile::<m![R / 128], 1, m![
                R / 128 = 1 #{!} (R / 128),
                I / ({ Kc<I, K> }),
                R % 128,
                I % ({ Kc<I, K> })
            ]>(0)
            .reshape::<Chips, m![
                R / 128 = 1 #{!} (R / 128),
                I / ({ Kc<I, K> }),
                { Symbol<C0Rows<In, GateUp<I>, R, C0>> } # 128,
                I % ({ Kc<I, K> })
            ]>()
    };
    staged.view().to_hbm_view(&mut device.tdma, codes_dst);
    let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
    // SAFETY: `C0 # R` writes scales for rows `0..C0`.
    let scales_dst = unsafe {
        scales
            .view_mut()
            .reshape::<Chips, m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> } # R]>()
    };
    let mut scales_burst: DmTensor<
        f32,
        Chips,
        m![Term = 1 # 2],
        m![1 # 256],
        m![{ Symbol<C0Rows<In, GateUp<I>, R, C0>> }],
    > = DmTensor::new();
    scales_dm
        .view()
        .slice_tile::<m![16], 1, m![
            1 # 16,
            { Symbol<C0Rows<In, GateUp<I>, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
        ]>(0)
        .to_dm_view(&mut device.tdma, scales_burst.view_mut());
    scales_burst
        .view()
        .to_hbm_view(&mut device.tdma, scales_dst);
    QuantizedRows { codes, scales }
}
