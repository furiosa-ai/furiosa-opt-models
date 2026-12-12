use furiosa_opt_std::prelude::*;

use super::{
    ClusterI, DmRowGrp16, DmShardedActQ, DmShardedGateUp, DnKs, GuKept, GuNr, GuNs, Hi, Sharded,
    ShardedC0Rows,
};
use crate::ops::linear::rows::dm::{DmHalf2, DmLane8, DmRowGrp8};
use crate::ops::linear::rows::{KChunk, QuantizedRows};
use crate::ops::pointwise::SwiGlu;
use crate::ops::swiglu::Term;
use crate::ops::vector::{Silu as _, Zip};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::{Module, Op};

axes![ClPair2 = 2, Blk2 = 2, Blk4 = 4];

fn swiglu_phase1_block<In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    input: &DmShardedGateUp<In, I, R, Chips>,
    block: usize,
) -> (
    DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
    >,
    DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        m![16, { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16],
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    >,
) {
    // SAFETY: `C0 / 8 # 16` selects active rows directly from `input.gate[block]` and `input.up[block]`.
    let gate = unsafe {
        input.gate[block].view().reshape::<
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, C0>,
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
        >()
    };
    let up = unsafe {
        input.up[block].view().reshape::<
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, C0>,
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
        >()
    };
    let activated: DmTensor<
        bf16,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
    > = device
        .main
        .begin(gate)
        .fetch::<m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 16], m![I % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_silu()
        .vector_widen_concat::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8],
            m![I % 8],
        >()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit();

    // Keep product in f32 so max-scale and FP8 rounding avoid bf16 bin-boundary drift.
    let prod_f32: DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
    > = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(activated.view(), up)
        .fetch::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 64, Term, I % 64 / 8],
            m![I % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 64, Term, I % 64 / 8],
            m![I % 8],
        >()
        .vector_init()
        .vector_zip::<
            Term,
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8],
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 4],
            m![I % 4],
        >(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .commit_trim::<m![I % 8]>()
        .commit();
    drop(activated);

    let local_max: DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = device
        .main
        .begin(prod_f32.view())
        .fetch::<m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .collect::<m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 4],
            m![I % 4],
        >()
        .vector_intra_slice_reduce::<I, m![{ Symbol<ShardedC0Rows<C0>> } % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_final()
        .transpose::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8 / 2],
            m![{ Symbol<ShardedC0Rows<C0>> } % 2 # 8],
        >()
        .commit_trim::<m![{ Symbol<ShardedC0Rows<C0>> } % 2]>()
        .commit();

    let cl_scales: DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        m![16, { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16],
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = device
        .main
        .begin(local_max.view())
        .fetch::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .switch::<
            m![16, { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16],
            m![
                I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
                I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> })
            ],
        >(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<
            m![
                I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
                I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> })
            ],
            m![{ Symbol<ShardedC0Rows<C0>> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![
                I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
                I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> }),
                { Symbol<ShardedC0Rows<C0>> } % 8 / 4
            ],
            m![{ Symbol<ShardedC0Rows<C0>> } % 4],
        >()
        .vector_intra_slice_reduce::<
            I,
            m![{ Symbol<ShardedC0Rows<C0>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<C0>> } % 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_concat::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .commit();
    (prod_f32, cl_scales)
}

fn swiglu_quant_block_with_sc<
    In: AxisName,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    ScE: M,
    const C0: usize,
>(
    device: &mut Device,
    prod_f32: &DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
    >,
    global_sc: DmTensorView<'_, f32, Chips, m![2], m![1 # 256], ScE>,
    block: usize,
    output: &mut DmShardedActQ<I, O, R, Chips>,
) {
    #[derive(Clone, Debug)]
    struct Span<const N: usize>;
    impl<const N: usize> AxisName for Span<N> {
        const NAME: Ident = Ident::new("ShardedActSpan");
        const SIZE: usize = if N >= 64 { 64 } else { N };
    }
    if const { C0 <= 8 } {
        let sc_out = unsafe {
            output
                .scales
                .view_mut()
                .tile::<m![R / 128], 1, m![R / 128 = 1 #{!} (R / 128), DmHalf2, DmRowGrp8, DmLane8]>(
                    block,
                )
                .reshape::<
                    Chips,
                    m![2],
                    m![1 # 256],
                    m![1 # (R / 128), { Symbol<ShardedC0Rows<C0>> } # 128],
                >()
        };
        global_sc.clone().to_dm_view(&mut device.tdma, sc_out);
    } else if const { C0 <= 128 } {
        if block == 0 {
            let sc_out = unsafe {
                output
                    .scales
                    .view_mut()
                    .tile::<m![R / 128], 1, m![
                        R / 128 = 1 #{!} (R / 128),
                        DmHalf2,
                        DmRowGrp8,
                        DmLane8
                    ]>(0)
                    .reshape::<
                        Chips,
                        m![2],
                        m![1 # 256],
                        m![1 # (R / 128), { Symbol<ShardedC0Rows<C0>> } # 128],
                    >()
            };
            global_sc.clone().to_dm_view(&mut device.tdma, sc_out);
        }
    }

    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = DmTensor::new();
    global_sc.to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `ClusterI<I>`.
    let scales_src: DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = unsafe { scales_bcast.reshape() };
    let inv_scales_vrf: VrfTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = device
        .sub
        .begin(scales_src.view())
        .fetch::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Symbol<ShardedC0Rows<C0>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<C0>> } % 4],
        >()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_concat::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .vector_final()
        .to_vrf();

    if const { C0 <= 8 } {
        let prod_f8: DmTensor<
            f8e4m3,
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, C0>,
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
        > = device
            .main
            .begin(prod_f32.view())
            .fetch::<m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
            .collect::<
                m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8],
                m![I % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 4],
                m![I % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_scales_vrf)
            .vector_widen_concat::<
                m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> }) / 8],
                m![I % 8],
            >()
            .vector_final()
            .cast::<f8e4m3, m![I % 8 # 32]>()
            .commit_trim::<m![I % 8]>()
            .commit();

        // SAFETY: intra-cluster `192-B` contiguous copy into `output.codes[block]` (`384 = 2 * 192`).
        let dst = unsafe {
            output
                .codes
                .view_mut()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    DmHalf2,
                    DmLane8,
                    I % ({ DnKs<I, O, R> })
                ]>(block)
                .reshape::<Chips, ClusterI<I>, m![
                    { Symbol<ShardedC0Rows<C0>> } % ({ Symbol<Span<C0>> }) / 8 # DmRowGrp8,
                    I % ({ Hi<I> }) / ({ DnKs<I, O, R> })
                ], m![
                    1 # (R / 128),
                    { Symbol<ShardedC0Rows<C0>> } / ({ Symbol<Span<C0>> }) # DmHalf2,
                    { Symbol<ShardedC0Rows<C0>> } % 8,
                    I % ({ DnKs<I, O, R> })
                ]>()
        };
        prod_f8.view().to_dm_view(&mut device.tdma, dst);
    } else {
        type Kc<I0> = Symbol<KChunk<I0, 64>>;
        let prod_f8: DmTensor<
            f8e4m3,
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, C0>,
            m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<C0>> } % 8,
                I % ({ DnKs<I, O, R> })
            ],
        > = device
            .main
            .begin(prod_f32.view())
            .fetch::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<C0>> } % 8,
                I % ({ DnKs<I, O, R> }) / 8
            ], m![I % 8]>()
            .collect::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<C0>> } % 8,
                I % ({ DnKs<I, O, R> }) / 8
            ], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<C0>> } % 8,
                I % ({ DnKs<I, O, R> }) / 4
            ], m![I % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_scales_vrf)
            .vector_widen_concat::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<C0>> } % 8,
                I % ({ DnKs<I, O, R> }) / 8
            ], m![I % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![I % 8 # 32]>()
            .commit_trim::<m![I % 8]>()
            .commit();

        // SAFETY: `KChunk<I, 64> == DnKs`; each slice writes `6 x 256-B` bursts directly into `output.hbm.codes`.
        let dst = unsafe {
            output
                .hbm
                .codes
                .view_mut()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    I / ({ Kc<I> }),
                    R % 128,
                    I % ({ Kc<I> })
                ]>(block)
                .reshape::<Chips, m![
                    1 # (R / 128),
                    I / ({ Hi<I> }),
                    I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
                    I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> }),
                    I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                    { Symbol<ShardedC0Rows<C0>> } # 128,
                    I % ({ DnKs<I, O, R> })
                ]>()
        };
        prod_f8.view().to_hbm_view(&mut device.tdma, dst);
    }
}

fn swiglu_phase2_quant<
    In: AxisName,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    prod_f32: &DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
    >,
    cl_scales: &DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        m![16, { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16],
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    >,
    block: usize,
    output: &mut DmShardedActQ<I, O, R, Chips>,
) {
    let mut pair_sc: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # 256],
        m![{ Symbol<ShardedC0Rows<C0>> } / 8, ClPair2, { Symbol<ShardedC0Rows<C0>> } % 8],
    > = DmTensor::new();
    // SAFETY: slice 0 holds each cluster's `C0` row scales; gather both clusters (`<= 1 KB`) into `pair_sc`.
    let sc0 = unsafe {
        cl_scales
            .view()
            .slice_tile::<m![16], 1, m![1 # 16, { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16]>(0)
            .reshape::<
                Chips,
                m![ClPair2],
                m![1 # 16, { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16],
                m![{ Symbol<ShardedC0Rows<C0>> } % 8],
            >()
    };
    sc0.to_dm_view(&mut device.tdma, pair_sc.view_mut());
    let global_sc: DmTensor<f32, Chips, m![2], m![1 # 256], m![{ Symbol<ShardedC0Rows<C0>> }]> =
        device
            .main
            .begin(pair_sc.view())
            .fetch::<
                m![{ Symbol<ShardedC0Rows<C0>> } / 8, ClPair2],
                m![{ Symbol<ShardedC0Rows<C0>> } % 8],
            >()
            .collect::<
                m![{ Symbol<ShardedC0Rows<C0>> } / 8, ClPair2],
                m![{ Symbol<ShardedC0Rows<C0>> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<ShardedC0Rows<C0>> } / 8, ClPair2, { Symbol<ShardedC0Rows<C0>> } % 8 / 4],
                m![{ Symbol<ShardedC0Rows<C0>> } % 4],
            >()
            .vector_intra_slice_reduce::<
                ClPair2,
                m![{ Symbol<ShardedC0Rows<C0>> } / 8, { Symbol<ShardedC0Rows<C0>> } % 8 / 4],
                m![{ Symbol<ShardedC0Rows<C0>> } % 4],
            >(IntraSliceReduceOpF32::Max)
            .vector_widen_concat::<
                m![{ Symbol<ShardedC0Rows<C0>> } / 8],
                m![{ Symbol<ShardedC0Rows<C0>> } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
            .commit();
    swiglu_quant_block_with_sc::<In, I, O, R, Chips, _, C0>(
        device,
        prod_f32,
        global_sc.view(),
        block,
        output,
    );
}

#[allow(clippy::too_many_arguments)]
fn swiglu_phase2_quant2<In: AxisName, I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    prods: [DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, 128>,
        m![{ Symbol<ShardedC0Rows<128>> } % 8, I % ({ GuNr<In, I, R> })],
    >; 2],
    scales: [DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        m![16, { Symbol<ShardedC0Rows<128>> } / 8 # DmRowGrp16],
        m![{ Symbol<ShardedC0Rows<128>> } % 8],
    >; 2],
    base_block: usize,
    output: &mut DmShardedActQ<I, O, R, Chips>,
) {
    let mut pair_sc2: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # 256],
        m![Blk2, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2, { Symbol<ShardedC0Rows<128>> } % 8],
    > = DmTensor::new();
    #[unroll]
    for k in 0..2 {
        // SAFETY: batch 2 blocks of per-cluster scales into one cross-cluster sync.
        let sc_k = unsafe {
            scales[k]
                .view()
                .slice_tile::<m![16], 1, m![1 # 16, { Symbol<ShardedC0Rows<128>> } / 8 # DmRowGrp16]>(0)
                .reshape::<
                    Chips,
                    m![ClPair2],
                    m![1 # 16, { Symbol<ShardedC0Rows<128>> } / 8 # DmRowGrp16],
                    m![{ Symbol<ShardedC0Rows<128>> } % 8],
                >()
        };
        let dst_k = pair_sc2.view_mut().tile::<m![Blk2], 1, m![
            Blk2 = 1 #{!} Blk2,
            { Symbol<ShardedC0Rows<128>> } / 8,
            ClPair2,
            { Symbol<ShardedC0Rows<128>> } % 8
        ]>(k);
        sc_k.to_dm_view(&mut device.tdma, dst_k);
    }
    drop(scales);
    let global_sc2: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # 256],
        m![Blk2, { Symbol<ShardedC0Rows<128>> }],
    > = device
        .main
        .begin(pair_sc2.view())
        .fetch::<
            m![Blk2, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2],
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        >()
        .collect::<
            m![Blk2, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2],
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Blk2, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2, { Symbol<ShardedC0Rows<128>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<128>> } % 4],
        >()
        .vector_intra_slice_reduce::<
            ClPair2,
            m![Blk2, { Symbol<ShardedC0Rows<128>> } / 8, { Symbol<ShardedC0Rows<128>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<128>> } % 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_concat::<
            m![Blk2, { Symbol<ShardedC0Rows<128>> } / 8],
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        >()
        .vector_final()
        .commit_trim::<m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
        .commit();
    // Write the 256 row scales (1 KB) into `output.hbm.scales` for single-pass paired down_proj.
    let hbm_sc_dst = unsafe {
        output
            .hbm
            .scales
            .view_mut()
            .reshape::<Chips, m![R / 256, Blk2, { Symbol<ShardedC0Rows<128>> }]>()
    }
    .tile::<m![R / 256], 1, m![
        R / 256 = 1 #{!} (R / 256),
        Blk2,
        { Symbol<ShardedC0Rows<128>> }
    ]>(base_block / 2);
    global_sc2
        .view()
        .cluster_tile::<m![2], 1, m![1 # 2]>(0)
        .to_hbm_view(&mut device.tdma, hbm_sc_dst);

    let [p0, p1] = prods;
    let quant_one = |d: &mut Device,
                     p: &DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, 128>,
        m![{ Symbol<ShardedC0Rows<128>> } % 8, I % ({ GuNr<In, I, R> })],
    >,
                     k: usize,
                     out: &mut DmShardedActQ<I, O, R, Chips>| {
        // SAFETY: `1 # Blk2` selects block `k`'s 128 row scales from `global_sc2`.
        let sc_k = unsafe {
            global_sc2
                .view()
                .tile::<m![Blk2], 1, m![Blk2 = 1 # Blk2, { Symbol<ShardedC0Rows<128>> }]>(k)
                .reshape::<Chips, m![2], m![1 # 256], m![1 # Blk2, { Symbol<ShardedC0Rows<128>> }]>(
                )
        };
        swiglu_quant_block_with_sc::<In, I, O, R, Chips, _, 128>(d, p, sc_k, base_block + k, out);
    };
    quant_one(device, &p0, 0, output);
    drop(p0);
    quant_one(device, &p1, 1, output);
}

fn swiglu_phase2_quant4<In: AxisName, I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    prods: [DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, 128>,
        m![{ Symbol<ShardedC0Rows<128>> } % 8, I % ({ GuNr<In, I, R> })],
    >; 4],
    scales: [DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        m![16, { Symbol<ShardedC0Rows<128>> } / 8 # DmRowGrp16],
        m![{ Symbol<ShardedC0Rows<128>> } % 8],
    >; 4],
    base_block: usize,
    output: &mut DmShardedActQ<I, O, R, Chips>,
) {
    let mut pair_sc4: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # 256],
        m![Blk4, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2, { Symbol<ShardedC0Rows<128>> } % 8],
    > = DmTensor::new();
    #[unroll]
    for k in 0..4 {
        let sc_k = unsafe {
            scales[k]
                .view()
                .slice_tile::<m![16], 1, m![
                    1 # 16,
                    { Symbol<ShardedC0Rows<128>> } / 8 # DmRowGrp16
                ]>(0)
                .reshape::<
                    Chips,
                    m![ClPair2],
                    m![1 # 16, { Symbol<ShardedC0Rows<128>> } / 8 # DmRowGrp16],
                    m![{ Symbol<ShardedC0Rows<128>> } % 8],
                >()
        };
        let dst_k = pair_sc4.view_mut().tile::<m![Blk4], 1, m![
            Blk4 = 1 #{!} Blk4,
            { Symbol<ShardedC0Rows<128>> } / 8,
            ClPair2,
            { Symbol<ShardedC0Rows<128>> } % 8
        ]>(k);
        sc_k.to_dm_view(&mut device.tdma, dst_k);
    }
    drop(scales);
    let global_sc4: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # 256],
        m![Blk4, { Symbol<ShardedC0Rows<128>> }],
    > = device
        .main
        .begin(pair_sc4.view())
        .fetch::<
            m![Blk4, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2],
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        >()
        .collect::<
            m![Blk4, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2],
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Blk4, { Symbol<ShardedC0Rows<128>> } / 8, ClPair2, { Symbol<ShardedC0Rows<128>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<128>> } % 4],
        >()
        .vector_intra_slice_reduce::<
            ClPair2,
            m![Blk4, { Symbol<ShardedC0Rows<128>> } / 8, { Symbol<ShardedC0Rows<128>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<128>> } % 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_concat::<
            m![Blk4, { Symbol<ShardedC0Rows<128>> } / 8],
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        >()
        .vector_final()
        .commit_trim::<m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
        .commit();
    let hbm_sc_dst = unsafe {
        output
            .hbm
            .scales
            .view_mut()
            .reshape::<Chips, m![R / 512, Blk4, { Symbol<ShardedC0Rows<128>> }]>()
    }
    .tile::<m![R / 512], 1, m![
        R / 512 = 1 #{!} (R / 512),
        Blk4,
        { Symbol<ShardedC0Rows<128>> }
    ]>(base_block / 4);
    global_sc4
        .view()
        .cluster_tile::<m![2], 1, m![1 # 2]>(0)
        .to_hbm_view(&mut device.tdma, hbm_sc_dst);

    let [p0, p1, p2, p3] = prods;
    let quant_one = |d: &mut Device,
                     p: &DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, 128>,
        m![{ Symbol<ShardedC0Rows<128>> } % 8, I % ({ GuNr<In, I, R> })],
    >,
                     k: usize,
                     out: &mut DmShardedActQ<I, O, R, Chips>| {
        let sc_k = unsafe {
            global_sc4
                .view()
                .tile::<m![Blk4], 1, m![Blk4 = 1 # Blk4, { Symbol<ShardedC0Rows<128>> }]>(k)
                .reshape::<Chips, m![2], m![1 # 256], m![1 # Blk4, { Symbol<ShardedC0Rows<128>> }]>(
                )
        };
        let mut scales_bcast: DmTensor<
            f32,
            Chips,
            m![2],
            GuKept<In, I, R, 128>,
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        > = DmTensor::new();
        sc_k.to_dm_view(&mut d.tdma, scales_bcast.view_mut());
        let scales_src: DmTensor<
            f32,
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, 128>,
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        > = unsafe { scales_bcast.reshape() };
        let inv_scales_vrf: VrfTensor<
            f32,
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, 128>,
            m![{ Symbol<ShardedC0Rows<128>> } % 8],
        > = d
            .sub
            .begin(scales_src.view())
            .fetch::<m![1], m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
            .collect::<m![1], m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<ShardedC0Rows<128>> } % 8 / 4],
                m![{ Symbol<ShardedC0Rows<128>> } % 4],
            >()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_concat::<m![1], m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
            .vector_final()
            .to_vrf();
        type Kc<I0> = Symbol<KChunk<I0, 64>>;
        let prod_f8: DmTensor<
            f8e4m3,
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, 128>,
            m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<128>> } % 8,
                I % ({ DnKs<I, O, R> })
            ],
        > = d
            .main
            .begin(p.view())
            .fetch::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<128>> } % 8,
                I % ({ DnKs<I, O, R> }) / 8
            ], m![I % 8]>()
            .collect::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<128>> } % 8,
                I % ({ DnKs<I, O, R> }) / 8
            ], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<128>> } % 8,
                I % ({ DnKs<I, O, R> }) / 4
            ], m![I % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_scales_vrf)
            .vector_widen_concat::<m![
                I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                { Symbol<ShardedC0Rows<128>> } % 8,
                I % ({ DnKs<I, O, R> }) / 8
            ], m![I % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![I % 8 # 32]>()
            .commit_trim::<m![I % 8]>()
            .commit();
        let dst = unsafe {
            out.hbm
                .codes
                .view_mut()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    I / ({ Kc<I> }),
                    R % 128,
                    I % ({ Kc<I> })
                ]>(base_block + k)
                .reshape::<Chips, m![
                    1 # (R / 128),
                    I / ({ Hi<I> }),
                    I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
                    I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> }),
                    I % ({ GuNr<In, I, R> }) / ({ DnKs<I, O, R> }),
                    { Symbol<ShardedC0Rows<128>> } # 128,
                    I % ({ DnKs<I, O, R> })
                ]>()
        };
        prod_f8.view().to_hbm_view(&mut d.tdma, dst);
    };
    quant_one(device, &p0, 0, output);
    drop(p0);
    quant_one(device, &p1, 1, output);
    drop(p1);
    quant_one(device, &p2, 2, output);
    drop(p2);
    quant_one(device, &p3, 3, output);
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, Chips: M>
    !Op<(&'x DmShardedGateUp<In, I, R, Chips>, usize)> for Sharded<SwiGlu>
{
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&'x DmShardedGateUp<In, I, R, Chips>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Sharded<SwiGlu>
{
    type Output = DmShardedActQ<I, In, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, live): (&'x DmShardedGateUp<In, I, R, Chips>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Sharded SwiGlu executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Sharded SwiGlu requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Sharded SwiGlu requires Quant::Inherit or Quant::Fp8"
            );
            assert!(R::SIZE == 8 * 128);
            assert!(<GuNr<In, I, R> as M>::SIZE == 2 * <DnKs<I, In, R> as M>::SIZE);
            assert!(KChunk::<I, 64>::SIZE == <DnKs<I, In, R> as M>::SIZE);
        }
        let mut output = DmShardedActQ::<I, In, R, Chips> {
            codes: DmTensor::new(),
            hbm: QuantizedRows {
                codes: HbmTensor::new(),
                scales: HbmTensor::new(),
            },
            scales: DmTensor::new(),
        };
        if live <= 8 {
            let (p, sc) = swiglu_phase1_block::<In, I, R, Chips, 8>(device, input, 0);
            swiglu_phase2_quant::<In, I, In, R, Chips, 8>(device, &p, &sc, 0, &mut output);
        } else if live <= 32 {
            let (p, sc) = swiglu_phase1_block::<In, I, R, Chips, 32>(device, input, 0);
            swiglu_phase2_quant::<In, I, In, R, Chips, 32>(device, &p, &sc, 0, &mut output);
        } else if live <= 64 {
            let (p, sc) = swiglu_phase1_block::<In, I, R, Chips, 64>(device, input, 0);
            swiglu_phase2_quant::<In, I, In, R, Chips, 64>(device, &p, &sc, 0, &mut output);
        } else if live <= 128 {
            let (p, sc) = swiglu_phase1_block::<In, I, R, Chips, 128>(device, input, 0);
            swiglu_phase2_quant::<In, I, In, R, Chips, 128>(device, &p, &sc, 0, &mut output);
        } else {
            #[unroll]
            for half in 0..2 {
                let b = 4 * half;
                let (p0, sc0) = swiglu_phase1_block::<In, I, R, Chips, 128>(device, input, b);
                let (p1, sc1) = swiglu_phase1_block::<In, I, R, Chips, 128>(device, input, b + 1);
                let (p2, sc2) = swiglu_phase1_block::<In, I, R, Chips, 128>(device, input, b + 2);
                let (p3, sc3) = swiglu_phase1_block::<In, I, R, Chips, 128>(device, input, b + 3);
                swiglu_phase2_quant4::<In, I, In, R, Chips>(
                    device,
                    [p0, p1, p2, p3],
                    [sc0, sc1, sc2, sc3],
                    b,
                    &mut output,
                );
            }
        }
        output
    }
}

impl<'x, In: AxisName, I: AxisName, R: AxisName, Chips: M, PlainEnvArg: PlainEnv>
    Module<(&'x DmShardedGateUp<In, I, R, Chips>, usize), PlainEnvArg, &mut ()>
    for Sharded<SwiGlu>
{
    type Output = DmShardedActQ<I, In, R, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&'x DmShardedGateUp<In, I, R, Chips>, usize),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}
