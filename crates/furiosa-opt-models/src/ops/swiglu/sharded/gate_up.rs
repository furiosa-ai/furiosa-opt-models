use core::borrow::Borrow;

use furiosa_opt_std::prelude::*;

use super::{
    ClusterI, DmShardedGateUp, GuBlockSlices, GuKept, GuKs, GuNp, GuNr, GuNs, GuSlices, Hi, Pb, Pk,
    Po, Sharded, ShardedC0Rows, ShardedGateSlab, TguNs,
};
use crate::ops::linear::rows::dm::{DmHalf2, DmLane8, DmParts, DmQuantized, DmRowGrp8, DmRows};
use crate::ops::linear::rows::dm_fp8::SliceMode;
use crate::ops::linear::rows::grouped::{
    PackedFp8, PairedActScaleDm, PairedCodedDm, PairedFillBlock, load_quantized_paired_block,
};
use crate::ops::linear::rows::{
    Fp8CollectOut, Fp8WeightFetchOut, Half, KChunk, Passes, QuantizedRows,
};
use crate::ops::linear::{Linear, PackedTile};
use crate::ops::swiglu::{GateUp, Term};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::form::fp8;
use crate::tensor::form::grouped::Packets;
use crate::{Begin, Module, Op};

fn load_sharded_gu_codes<In: AxisName, I: AxisName, R: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    codes: &HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>,
    term: usize,
) -> DmTensor<
    f8e4m3,
    Chips,
    ClusterI<I>,
    GuSlices<In, I, R>,
    m![
        I % ({ GuNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        I % ({ Po<In, GateUp<I>, Tile> }),
        In % ({ Pk<In, GateUp<I>, Tile> })
    ],
> {
    // SAFETY: `GateUp<I>` splits into `[Term(2), HalfI(2), Np]` preserving packed packet order.
    unsafe {
        codes.view().reshape::<Chips, m![
            Term,
            I / ({ Hi<I> }),
            I % ({ Hi<I> }) / ({ Pb<In, GateUp<I>, Tile> }),
            In / ({ GuKs<In, I, R> }),
            I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            I % ({ Po<In, GateUp<I>, Tile> }),
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
    }
    .tile::<m![Term], 1, m![
        Term = 1 # 2,
        I / ({ Hi<I> }),
        I % ({ Hi<I> }) / ({ Pb<In, GateUp<I>, Tile> }),
        In / ({ GuKs<In, I, R> }),
        I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        I % ({ Po<In, GateUp<I>, Tile> }),
        In % ({ Pk<In, GateUp<I>, Tile> })
    ]>(term)
    .to_dm(&mut device.tdma)
}

fn load_sharded_gu_codes_third<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const THIRD: usize,
>(
    device: &mut Device,
    codes: &HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>,
    dst: &mut ShardedGateSlab<In, I, R, Chips, Tile>,
) {
    // SAFETY: `GuNs` splits into three `TguNs` element thirds across all 512 slices (`100%` BW).
    let src = unsafe {
        codes.view().reshape::<Chips, m![
            Term,
            I / ({ Hi<I> }),
            I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
            I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> }),
            I % ({ TguNs<In, I, R> }) / ({ Pb<In, GateUp<I>, Tile> }),
            In / ({ GuKs<In, I, R> }),
            I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            I % ({ Po<In, GateUp<I>, Tile> }),
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
    }
    .tile::<m![Term], 1, m![
        Term = 1 # 2,
        I / ({ Hi<I> }),
        I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
        I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> }),
        I % ({ TguNs<In, I, R> }) / ({ Pb<In, GateUp<I>, Tile> }),
        In / ({ GuKs<In, I, R> }),
        I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        I % ({ Po<In, GateUp<I>, Tile> }),
        In % ({ Pk<In, GateUp<I>, Tile> })
    ]>(0)
    .tile::<m![I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> })], 1, m![
        Term = 1 # 2,
        I / ({ Hi<I> }),
        I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
        I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> }) = 1 # 3,
        I % ({ TguNs<In, I, R> }) / ({ Pb<In, GateUp<I>, Tile> }),
        In / ({ GuKs<In, I, R> }),
        I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        I % ({ Po<In, GateUp<I>, Tile> }),
        In % ({ Pk<In, GateUp<I>, Tile> })
    ]>(THIRD);
    // SAFETY: `I % GuNs / Po` splits into `[3, TguNs / Po]` keeping all 512 slices active.
    let dst_v = unsafe {
        dst.codes
            .view_mut()
            .reshape::<Chips, ClusterI<I>, GuSlices<In, I, R>, m![
                I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> }),
                I % ({ TguNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
                In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                I % ({ Po<In, GateUp<I>, Tile> }),
                In % ({ Pk<In, GateUp<I>, Tile> })
            ]>()
    }
    .tile::<m![I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> })], 1, m![
        I % ({ GuNs<In, I, R> }) / ({ TguNs<In, I, R> }) = 1 #{!} 3,
        I % ({ TguNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        I % ({ Po<In, GateUp<I>, Tile> }),
        In % ({ Pk<In, GateUp<I>, Tile> })
    ]>(THIRD);
    src.to_dm_view(&mut device.tdma, dst_v);
}

fn load_sharded_gu_scales_into<In: AxisName, I: AxisName, R: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    scales: &HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>,
    dst: &mut ShardedGateSlab<In, I, R, Chips, Tile>,
) {
    // SAFETY: per-channel scales split into `[Term(2), HalfI(2), HalfI]`.
    unsafe {
        scales
            .view()
            .reshape::<Chips, m![Term, I / ({ Hi<I> }), I % ({ Hi<I> })]>()
    }
    .tile::<m![Term], 1, m![Term = 1 # 2, I / ({ Hi<I> }), I % ({ Hi<I> })]>(0)
    .to_dm_view(&mut device.tdma, dst.scales.view_mut());
}

fn load_sharded_gu_scales_dm<In: AxisName, I: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    scales: &HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>,
    term: usize,
) -> DmTensor<f32, Chips, ClusterI<I>, GuBlockSlices<In, I, R>, m![I % ({ GuNr<In, I, R> })]> {
    // SAFETY: per-channel scales split into `[Term(2), HalfI(2), HalfI]`.
    unsafe {
        scales
            .view()
            .reshape::<Chips, m![Term, I / ({ Hi<I> }), I % ({ Hi<I> })]>()
    }
    .tile::<m![Term], 1, m![Term = 1 # 2, I / ({ Hi<I> }), I % ({ Hi<I> })]>(term)
    .to_dm(&mut device.tdma)
}

fn sharded_gu_scales_to_vrf<In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    scales_dm: &DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuBlockSlices<In, I, R>,
        m![I % ({ GuNr<In, I, R> })],
    >,
) -> VrfTensor<f32, Chips, ClusterI<I>, GuKept<In, I, R, C0>, m![I % ({ GuNr<In, I, R> }) / 8, I % 8]>
{
    // SAFETY: `scales_dm` broadcasts identical per-channel scales across all `DmRowGrp16` groups.
    let v = unsafe {
        scales_dm
            .view()
            .reshape::<Chips, ClusterI<I>, GuKept<In, I, R, C0>, m![I % ({ GuNr<In, I, R> })]>()
    };
    device
        .sub
        .begin(v)
        .fetch::<m![I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .collect::<m![I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .to_vrf()
}

fn load_sharded_gu_scales<In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>(
    device: &mut Device,
    scales: &HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>,
    term: usize,
) -> VrfTensor<f32, Chips, ClusterI<I>, GuKept<In, I, R, C0>, m![I % ({ GuNr<In, I, R> }) / 8, I % 8]>
{
    // SAFETY: per-channel scales split into `[Term(2), HalfI(2), HalfI]`.
    let dm: DmTensor<f32, Chips, ClusterI<I>, GuKept<In, I, R, C0>, m![I % ({ GuNr<In, I, R> })]> =
        unsafe {
            scales
                .view()
                .reshape::<Chips, m![Term, I / ({ Hi<I> }), I % ({ Hi<I> })]>()
        }
        .tile::<m![Term], 1, m![Term = 1 # 2, I / ({ Hi<I> }), I % ({ Hi<I> })]>(term)
        .to_dm(&mut device.tdma);
    device
        .sub
        .begin(dm.view())
        .fetch::<m![I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .collect::<m![I % ({ GuNr<In, I, R> }) / 8], m![I % 8]>()
        .to_vrf()
}

fn contract_sharded_gu<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    Tr: M,
    const C0: usize,
>(
    device: &mut Device,
    codes: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        ClusterI<I>,
        GuSlices<In, I, R>,
        m![
            I % ({ GuNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            I % ({ Po<In, GateUp<I>, Tile> }),
            In % ({ Pk<In, GateUp<I>, Tile> })
        ],
    >,
    weight_scale: &VrfTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![I % ({ GuNr<In, I, R> }) / 8, I % 8],
    >,
    register: &TrfTensor<
        f8e4m3,
        Chips,
        ClusterI<I>,
        GuSlices<In, I, R>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
        Tr,
    >,
    act_scale: &VrfTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    >,
    kept: DmTensorViewMut<
        '_,
        bf16,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
    >,
) {
    type Wf<I0, O0, T0> = Symbol<Fp8WeightFetchOut<I0, O0, T0>>;
    type Cf<I0, O0, T0> = Symbol<Fp8CollectOut<I0, O0, T0>>;
    type Folded<In0, I0, R0, T0, const N: usize> = m![
        I0 % ({ GuNs<In0, I0, R0> }) / ({ Po<In0, GateUp<I0>, T0> }),
        { Symbol<ShardedC0Rows<N>> } / 8,
        I0 % ({ Po<In0, GateUp<I0>, T0> })
    ];
    let sums = device
        .main
        .begin(codes)
        .fetch::<
            m![
                I % ({ GuNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
                In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                I % ({ Po<In, GateUp<I>, Tile> }) / ({ Wf<In, GateUp<I>, Tile> })
            ],
            m![I % ({ Wf<In, GateUp<I>, Tile> }), In % ({ Pk<In, GateUp<I>, Tile> })],
        >()
        .collect::<
            m![
                (
                    I % ({ GuNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
                    In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> })
                ),
                I % ({ Po<In, GateUp<I>, Tile> }) / ({ Cf<In, GateUp<I>, Tile> })
            ],
            m![I % ({ Cf<In, GateUp<I>, Tile> }), In % ({ Pk<In, GateUp<I>, Tile> })],
        >()
        .contract_outer::<
            m![
                I % ({ GuNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }),
                In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                { Symbol<ShardedC0Rows<C0>> } / 8
            ],
            m![I % ({ Po<In, GateUp<I>, Tile> }), In % ({ Pk<In, GateUp<I>, Tile> })],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![I % ({ Po<In, GateUp<I>, Tile> })]>()
        .contract_time::<
            m![I % ({ GuNs<In, I, R> }) / ({ Po<In, GateUp<I>, Tile> }), { Symbol<ShardedC0Rows<C0>> } / 8],
        >()
        .contract_lane::<Folded<In, I, R, Tile, C0>, m![{ Symbol<ShardedC0Rows<C0>> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<GuKept<In, I, R, C0>, m![I % ({ GuNr<In, I, R> }) / 8, I % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![I % ({ GuNr<In, I, R> }) / 8, I % 8, { Symbol<ShardedC0Rows<C0>> } % 8 / 4],
            m![{ Symbol<ShardedC0Rows<C0>> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale)
        .vector_widen_concat::<m![I % ({ GuNr<In, I, R> }) / 8, I % 8], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .vector_final();
    crate::ops::linear::kernel::Rounded::tail::<
        _,
        _,
        _,
        _,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
        m![I % ({ GuNr<In, I, R> }) / 4, { Symbol<ShardedC0Rows<C0>> } % 8],
        m![I % 4],
        _,
        _,
    >(sums, kept);
}

fn gu_block_dst<'a, In: AxisName, I: AxisName, R: AxisName, Chips: M, const C0: usize>(
    blocks: &'a mut DmShardedGateUp<In, I, R, Chips>,
    block: usize,
    is_up: bool,
) -> DmTensorViewMut<
    'a,
    bf16,
    Chips,
    ClusterI<I>,
    GuKept<In, I, R, C0>,
    m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
> {
    let target = if is_up {
        &mut blocks.up[block]
    } else {
        &mut blocks.gate[block]
    };
    // SAFETY: `C0 / 8 # 16` selects active row groups directly into `target` (`0` copy!).
    unsafe {
        target.view_mut().reshape::<
            Chips,
            ClusterI<I>,
            GuKept<In, I, R, C0>,
            m![{ Symbol<ShardedC0Rows<C0>> } % 8, I % ({ GuNr<In, I, R> })],
        >()
    }
}

fn fill_dm_gu_c0_8<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, In, P, Chips>,
) -> TrfTensor<
    f8e4m3,
    Chips,
    ClusterI<I>,
    GuSlices<In, I, R>,
    m![{ Symbol<ShardedC0Rows<8>> } % 8],
    m![
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        { Symbol<ShardedC0Rows<8>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 8>> }),
        { Symbol<ShardedC0Rows<8>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 8>> }) / 8,
        In % ({ Pk<In, GateUp<I>, Tile> })
    ],
> {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    let mut coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        GuSlices<In, I, R>,
        m![{ Symbol<ShardedC0Rows<8>> }, In % ({ GuKs<In, I, R> })],
    > = DmTensor::new();
    // SAFETY: `C0 = 8` puts 1 row/slice in `DmRowGrp8` (half 0, lane 0).
    let src = unsafe {
        input
            .codes
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, In % ({ Kc<In, P> })]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ Symbol<ShardedC0Rows<8>> }, In / ({ GuKs<In, I, R> })],
                m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, In % ({ GuKs<In, I, R> })],
            >()
    };
    src.to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `ClusterI<I>`.
    let coded: DmTensor<
        f8e4m3,
        Chips,
        ClusterI<I>,
        GuSlices<In, I, R>,
        m![{ Symbol<ShardedC0Rows<8>> }, In % ({ GuKs<In, I, R> })],
    > = unsafe { coded_bcast.reshape() };
    device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<ShardedC0Rows<8>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<8>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 8>> })
        ], m![
            { Symbol<ShardedC0Rows<8>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 8>> }) / 8,
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
        .collect::<m![
            { Symbol<ShardedC0Rows<8>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<8>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 8>> })
        ], m![
            { Symbol<ShardedC0Rows<8>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 8>> }) / 8,
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
        .to_trf()
}

fn fill_dm_gu_c0_32<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, In, P, Chips>,
) -> TrfTensor<
    f8e4m3,
    Chips,
    ClusterI<I>,
    GuSlices<In, I, R>,
    m![{ Symbol<ShardedC0Rows<32>> } % 8],
    m![
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        { Symbol<ShardedC0Rows<32>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 32>> }),
        { Symbol<ShardedC0Rows<32>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 32>> }) / 8,
        In % ({ Pk<In, GateUp<I>, Tile> })
    ],
> {
    let mut coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        GuSlices<In, I, R>,
        m![{ Symbol<ShardedC0Rows<32>> }, In % ({ GuKs<In, I, R> })],
    > = DmTensor::new();
    // SAFETY: `C0 = 32` sits in half 0, groups `0..4`.
    let src = unsafe {
        input.codes.view().reshape::<
            Chips,
            m![2],
            m![{ Symbol<ShardedC0Rows<32>> } / 8 # DmRowGrp8, In / ({ GuKs<In, I, R> })],
            m![1 # DmHalf2, { Symbol<ShardedC0Rows<32>> } % 8, In % ({ GuKs<In, I, R> })],
        >()
    };
    src.to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `ClusterI<I>`.
    let coded: DmTensor<
        f8e4m3,
        Chips,
        ClusterI<I>,
        GuSlices<In, I, R>,
        m![{ Symbol<ShardedC0Rows<32>> }, In % ({ GuKs<In, I, R> })],
    > = unsafe { coded_bcast.reshape() };
    device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<ShardedC0Rows<32>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<32>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 32>> })
        ], m![
            { Symbol<ShardedC0Rows<32>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 32>> }) / 8,
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
        .collect::<m![
            { Symbol<ShardedC0Rows<32>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<32>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 32>> })
        ], m![
            { Symbol<ShardedC0Rows<32>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 32>> }) / 8,
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
        .to_trf()
}

fn fill_dm_gu_bcast_64<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, In, P, Chips>,
) -> TrfTensor<
    f8e4m3,
    Chips,
    ClusterI<I>,
    GuSlices<In, I, R>,
    m![{ Symbol<ShardedC0Rows<64>> } % 8],
    m![
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        { Symbol<ShardedC0Rows<64>> } / 8,
        In % ({ Pk<In, GateUp<I>, Tile> })
    ],
> {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    // SAFETY: half 0 holds 64 rows across `[8, 32]` slices for zero-TDMA `Broadcast1 { 8, 32 }`.
    let src = unsafe {
        input
            .codes
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, In % ({ Kc<In, P> })]>(0)
            .reshape::<
                Chips,
                ClusterI<I>,
                m![{ Symbol<ShardedC0Rows<64>> } / 8, In / ({ GuKs<In, I, R> })],
                m![DmHalf2 = 1 # DmHalf2, { Symbol<ShardedC0Rows<64>> } % 8, In % ({ GuKs<In, I, R> })],
            >()
    };
    device
        .sub
        .begin(src)
        .fetch::<m![{ Symbol<ShardedC0Rows<64>> } % 8, In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> })], m![
            In % ({ Pk<In, GateUp<I>, Tile> })
        ]>()
        .switch::<GuSlices<In, I, R>, m![
            { Symbol<ShardedC0Rows<64>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<64>> } / 8
        ]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![
            { Symbol<ShardedC0Rows<64>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<64>> } / 8
        ], m![In % ({ Pk<In, GateUp<I>, Tile> })]>()
        .to_trf()
}

fn fill_dm_gu_bcast_128<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &DmQuantized<R, In, P, Chips>,
) -> TrfTensor<
    f8e4m3,
    Chips,
    ClusterI<I>,
    GuSlices<In, I, R>,
    m![{ Symbol<ShardedC0Rows<128>> } % 8],
    m![
        In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
        { Symbol<ShardedC0Rows<128>> } / 64,
        { Symbol<ShardedC0Rows<128>> } % 64 / 8,
        In % ({ Pk<In, GateUp<I>, Tile> })
    ],
> {
    // SAFETY: 128 rows sit across `[8, 32]` slices for zero-TDMA `Broadcast1 { 8, 32 }`.
    let src = unsafe {
        input.codes.view().reshape::<
            Chips,
            ClusterI<I>,
            m![{ Symbol<ShardedC0Rows<128>> } % 64 / 8, In / ({ GuKs<In, I, R> })],
            m![
                { Symbol<ShardedC0Rows<128>> } / 64,
                { Symbol<ShardedC0Rows<128>> } % 8,
                In % ({ GuKs<In, I, R> })
            ],
        >()
    };
    device
        .sub
        .begin(src)
        .fetch::<m![
            { Symbol<ShardedC0Rows<128>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<128>> } / 64
        ], m![In % ({ Pk<In, GateUp<I>, Tile> })]>()
        .switch::<GuSlices<In, I, R>, m![
            { Symbol<ShardedC0Rows<128>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<128>> } / 64,
            { Symbol<ShardedC0Rows<128>> } % 64 / 8
        ]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![
            { Symbol<ShardedC0Rows<128>> } % 8,
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<128>> } / 64,
            { Symbol<ShardedC0Rows<128>> } % 64 / 8
        ], m![In % ({ Pk<In, GateUp<I>, Tile> })]>()
        .to_trf()
}

fn load_dm_gu_act_scale_c0_8<In: AxisName, I: AxisName, R: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    input: &DmQuantized<R, In, P, Chips>,
) -> VrfTensor<f32, Chips, ClusterI<I>, GuKept<In, I, R, 8>, m![{ Symbol<ShardedC0Rows<8>> } % 8]> {
    let mut gathered: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # DmRowGrp8, { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })],
        m![{ Symbol<ShardedC0Rows<8>> } % 8, 1 # 8],
    > = DmTensor::new();
    // SAFETY: `C0 = 8` puts 1 scale (`1 # 8`) per slice in `DmRowGrp8`.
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
                m![{ Symbol<ShardedC0Rows<8>> } % 8, { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })],
                m![DmHalf2 = 1 # DmHalf2, 1 # 8],
            >()
    }
    .to_dm_view(&mut device.tdma, gathered.view_mut());
    let packed: DmTensor<
        f32,
        Chips,
        m![2],
        m![1 # DmRowGrp8, { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })],
        m![{ Symbol<ShardedC0Rows<8>> } % 8],
    > = device
        .main
        .begin(gathered.view())
        .fetch::<m![{ Symbol<ShardedC0Rows<8>> } % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<ShardedC0Rows<8>> } % 8], m![1 # 8]>()
        .transpose::<m![{ Symbol<ShardedC0Rows<8>> } % 8 / 2], m![{ Symbol<ShardedC0Rows<8>> } % 2 # 8]>()
        .commit_trim::<m![{ Symbol<ShardedC0Rows<8>> } % 2]>()
        .commit();
    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        GuKept<In, I, R, 8>,
        m![{ Symbol<ShardedC0Rows<8>> } % 8],
    > = DmTensor::new();
    packed
        .view()
        .to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `ClusterI<I>`.
    let row_scales: DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, 8>,
        m![{ Symbol<ShardedC0Rows<8>> } % 8],
    > = unsafe { scales_bcast.reshape() };
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<ShardedC0Rows<8>> } % 8]>()
        .collect::<m![1], m![{ Symbol<ShardedC0Rows<8>> } % 8]>()
        .to_vrf()
}

fn load_dm_gu_act_scale<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    input: &DmQuantized<R, In, P, Chips>,
) -> VrfTensor<f32, Chips, ClusterI<I>, GuKept<In, I, R, C0>, m![{ Symbol<ShardedC0Rows<C0>> } % 8]>
{
    #[derive(Clone, Debug)]
    struct Span<const N: usize>;
    impl<const N: usize> AxisName for Span<N> {
        const NAME: Ident = Ident::new("ShardedGuScaleSpan");
        const SIZE: usize = if N >= 64 { 64 } else { N };
    }
    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = DmTensor::new();
    // SAFETY: slice 0 of `DmParts<P>` holds `C0` row scales across `[C0/Span, C0%Span/8, 8]`.
    let src = unsafe {
        input
            .scales
            .view()
            .slice_tile::<m![{ Symbol<DmParts<P>> }], 1, m![
                DmRowGrp8,
                { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })
            ]>(0)
            .reshape::<Chips, m![2], m![
                { Symbol<ShardedC0Rows<C0>> } % ({ Symbol<Span<C0>> }) / 8 # DmRowGrp8,
                { Symbol<DmParts<P>> } = 1 # ({ Symbol<DmParts<P>> })
            ], m![
                { Symbol<ShardedC0Rows<C0>> } / ({ Symbol<Span<C0>> }) # DmHalf2,
                { Symbol<ShardedC0Rows<C0>> } % 8
            ]>()
    };
    src.to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `ClusterI<I>`.
    let row_scales: DmTensor<
        f32,
        Chips,
        ClusterI<I>,
        GuKept<In, I, R, C0>,
        m![{ Symbol<ShardedC0Rows<C0>> } % 8],
    > = unsafe { scales_bcast.reshape() };
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<ShardedC0Rows<C0>> } % 8]>()
        .to_vrf()
}

fn run_sharded_gu_hbm<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    weight: &PackedFp8<'_, In, GateUp<I>, Chips, Tile>,
    rows: &QuantizedRows<R, In, P, Chips>,
    slab0: &ShardedGateSlab<In, I, R, Chips, Tile>,
    output: &mut DmShardedGateUp<In, I, R, Chips>,
    mut on_tail: impl FnMut(&mut Device),
) {
    let fill_p = |d: &mut Device,
                  c: &PairedCodedDm<In, GateUp<I>, R, Chips>|
     -> TrfTensor<
        f8e4m3,
        Chips,
        ClusterI<I>,
        GuSlices<In, I, R>,
        m![{ Symbol<ShardedC0Rows<128>> } % 8],
        m![
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
            { Symbol<ShardedC0Rows<128>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 128>> }),
            { Symbol<ShardedC0Rows<128>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 128>> }) / 8,
            In % ({ Pk<In, GateUp<I>, Tile> })
        ],
    > {
        // SAFETY: `PairedCluster<GateUp<I>>` and `ClusterI<I>` both have size 2; `Slices` matches `GuSlices`.
        let c_v = unsafe {
            c.view().reshape::<
                Chips,
                ClusterI<I>,
                GuSlices<In, I, R>,
                m![{ Symbol<ShardedC0Rows<128>> }, In % ({ GuKs<In, I, R> })],
            >()
        };
        d.sub
            .begin(c_v)
            .fetch::<m![
                { Symbol<ShardedC0Rows<128>> } % 8,
                In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                { Symbol<ShardedC0Rows<128>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 128>> })
            ], m![
                { Symbol<ShardedC0Rows<128>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 128>> }) / 8,
                In % ({ Pk<In, GateUp<I>, Tile> })
            ]>()
            .collect::<m![
                { Symbol<ShardedC0Rows<128>> } % 8,
                In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                { Symbol<ShardedC0Rows<128>> } / ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 128>> })
            ], m![
                { Symbol<ShardedC0Rows<128>> } % ({ Symbol<PairedFillBlock<In, GateUp<I>, R, Tile, 128>> }) / 8,
                In % ({ Pk<In, GateUp<I>, Tile> })
            ]>()
            .to_trf()
    };
    let scale_p = |d: &mut Device, s: &PairedActScaleDm<In, GateUp<I>, R, Chips, 128>| {
        // SAFETY: `PairedCluster` and `PairedKept` have identical cluster/slice sizes to `ClusterI` and `GuKept`.
        let s_v = unsafe {
            s.view().reshape::<
                Chips,
                ClusterI<I>,
                GuKept<In, I, R, 128>,
                m![{ Symbol<ShardedC0Rows<128>> } % 8],
            >()
        };
        d.sub
            .begin(s_v)
            .fetch::<m![1], m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
            .collect::<m![1], m![{ Symbol<ShardedC0Rows<128>> } % 8]>()
            .to_vrf()
    };
    let (mut ca, mut sa) =
        load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 0);
    let gate_codes = &slab0.codes;
    let gate_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 128>(device, &slab0.scales);
    let mut ra = fill_p(device, &ca);
    let mut aa = scale_p(device, &sa);
    let (mut cb, mut sb) =
        load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 1);
    #[unroll]
    for pair in 0..2 {
        let b = 2 * pair;
        contract_sharded_gu(
            device,
            gate_codes.view(),
            &gate_ws,
            &ra,
            &aa,
            gu_block_dst::<In, I, R, Chips, 128>(output, b, false),
        );
        let rb = fill_p(device, &cb);
        let ab = scale_p(device, &sb);
        (ca, sa) =
            load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, b + 2);
        contract_sharded_gu(
            device,
            gate_codes.view(),
            &gate_ws,
            &rb,
            &ab,
            gu_block_dst::<In, I, R, Chips, 128>(output, b + 1, false),
        );
        ra = fill_p(device, &ca);
        aa = scale_p(device, &sa);
        (cb, sb) =
            load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, b + 3);
    }
    contract_sharded_gu(
        device,
        gate_codes.view(),
        &gate_ws,
        &ra,
        &aa,
        gu_block_dst::<In, I, R, Chips, 128>(output, 4, false),
    );
    let rb = fill_p(device, &cb);
    let ab = scale_p(device, &sb);
    (ca, sa) = load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 6);
    (cb, sb) = load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 7);
    let up_scales_dm = load_sharded_gu_scales_dm::<In, I, R, Chips>(device, weight.scales, 1);
    let up_codes = load_sharded_gu_codes::<In, I, R, Chips, Tile>(device, weight.codes, 1);
    contract_sharded_gu(
        device,
        gate_codes.view(),
        &gate_ws,
        &rb,
        &ab,
        gu_block_dst::<In, I, R, Chips, 128>(output, 5, false),
    );
    ra = fill_p(device, &ca);
    aa = scale_p(device, &sa);
    (ca, sa) = load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 0);
    let rb = fill_p(device, &cb);
    let ab = scale_p(device, &sb);
    contract_sharded_gu(
        device,
        gate_codes.view(),
        &gate_ws,
        &ra,
        &aa,
        gu_block_dst::<In, I, R, Chips, 128>(output, 6, false),
    );
    drop(ra);
    drop(aa);
    contract_sharded_gu(
        device,
        gate_codes.view(),
        &gate_ws,
        &rb,
        &ab,
        gu_block_dst::<In, I, R, Chips, 128>(output, 7, false),
    );
    drop(rb);
    drop(ab);
    drop(gate_ws);
    let up_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 128>(device, &up_scales_dm);
    drop(up_scales_dm);
    ra = fill_p(device, &ca);
    aa = scale_p(device, &sa);
    (cb, sb) = load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 1);
    #[unroll]
    for pair in 0..2 {
        let b = 2 * pair;
        contract_sharded_gu(
            device,
            up_codes.view(),
            &up_ws,
            &ra,
            &aa,
            gu_block_dst::<In, I, R, Chips, 128>(output, b, true),
        );
        let rb = fill_p(device, &cb);
        let ab = scale_p(device, &sb);
        (ca, sa) =
            load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, b + 2);
        contract_sharded_gu(
            device,
            up_codes.view(),
            &up_ws,
            &rb,
            &ab,
            gu_block_dst::<In, I, R, Chips, 128>(output, b + 1, true),
        );
        ra = fill_p(device, &ca);
        aa = scale_p(device, &sa);
        (cb, sb) =
            load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, b + 3);
    }
    contract_sharded_gu(
        device,
        up_codes.view(),
        &up_ws,
        &ra,
        &aa,
        gu_block_dst::<In, I, R, Chips, 128>(output, 4, true),
    );
    let rb = fill_p(device, &cb);
    let ab = scale_p(device, &sb);
    (ca, sa) = load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 6);
    (cb, sb) = load_quantized_paired_block::<In, GateUp<I>, R, P, Chips, Tile>(device, rows, 7);
    on_tail(device);
    contract_sharded_gu(
        device,
        up_codes.view(),
        &up_ws,
        &rb,
        &ab,
        gu_block_dst::<In, I, R, Chips, 128>(output, 5, true),
    );
    ra = fill_p(device, &ca);
    aa = scale_p(device, &sa);
    let rb = fill_p(device, &cb);
    let ab = scale_p(device, &sb);
    contract_sharded_gu(
        device,
        up_codes.view(),
        &up_ws,
        &ra,
        &aa,
        gu_block_dst::<In, I, R, Chips, 128>(output, 6, true),
    );
    drop(ra);
    drop(aa);
    contract_sharded_gu(
        device,
        up_codes.view(),
        &up_ws,
        &rb,
        &ab,
        gu_block_dst::<In, I, R, Chips, 128>(output, 7, true),
    );
}

impl<
    'a,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
> !Op<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>>
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
{
}

impl<
    'a,
    In: AxisName,
    I: AxisName,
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
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = (ShardedGateSlab<In, I, R, Chips, Tile>, ());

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
                "Sharded gate-up slab prefetch executes on Tdma, Main, or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Sharded gate-up slab prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Sharded gate-up slab prefetch requires Quant::Inherit or Quant::Fp8"
            );
        }
        let codes = load_sharded_gu_codes::<In, I, R, Chips, Tile>(
            device,
            self.0.affine.weight.0.borrow(),
            0,
        );
        let scales = load_sharded_gu_scales_dm::<In, I, R, Chips>(
            device,
            self.0.affine.weight.1.borrow(),
            0,
        );
        (ShardedGateSlab { codes, scales }, ())
    }
}

impl<
    'a,
    In: AxisName,
    I: AxisName,
    R: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    W,
    S,
    Tile: AxisName,
    PlainEnvArg: PlainEnv,
> Module<Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>, PlainEnvArg, &mut ()>
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = (ShardedGateSlab<In, I, R, Chips, Tile>, ());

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

impl<'x, In: AxisName, I: AxisName, R: AxisName, const P: usize, Chips: M, W, S, Tile: AxisName>
    !Op<(
        &'x DmQuantized<R, In, P, Chips>,
        &'x ShardedGateSlab<In, I, R, Chips, Tile>,
        usize,
    )>
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
{
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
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
            &'x ShardedGateSlab<In, I, R, Chips, Tile>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    >
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = DmShardedGateUp<In, I, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, slab0, live): (
            &'x DmQuantized<R, In, P, Chips>,
            &'x ShardedGateSlab<In, I, R, Chips, Tile>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Sharded gate-up projection executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Sharded gate-up projection requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "Sharded gate-up projection requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut unit = ();
        self.run_with_guest::<R, P, ()>(
            device,
            input,
            slab0,
            live,
            &mut unit,
            |_, _| {},
            |_, _| {},
            |_, _| {},
        )
    }
}

impl<'a, In: AxisName, I: AxisName, R: AxisName, Chips: M, W, S, Tile: AxisName, const MODE: usize>
    Op<
        Begin<(
            &'a mut ShardedGateSlab<In, I, R, Chips, Tile>,
            usize,
            SliceMode<MODE>,
        )>,
    >
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        Begin((dst, _live, _)): Begin<(
            &'a mut ShardedGateSlab<In, I, R, Chips, Tile>,
            usize,
            SliceMode<MODE>,
        )>,
    ) {
        let codes = self.0.affine.weight.0.borrow();
        let scales = self.0.affine.weight.1.borrow();
        if const { MODE == 0 } {
            load_sharded_gu_codes_third::<In, I, R, Chips, Tile, 0>(device, codes, dst);
        } else if const { MODE == 1 } {
            load_sharded_gu_codes_third::<In, I, R, Chips, Tile, 1>(device, codes, dst);
            load_sharded_gu_codes_third::<In, I, R, Chips, Tile, 2>(device, codes, dst);
            load_sharded_gu_scales_into::<In, I, R, Chips, Tile>(device, scales, dst);
        } else {
            // SAFETY: `GateUp<I>` splits into `[Term(2), HalfI(2), Np]` preserving packet order.
            unsafe {
                codes.view().reshape::<Chips, m![
                    Term,
                    I / ({ Hi<I> }),
                    I % ({ Hi<I> }) / ({ Pb<In, GateUp<I>, Tile> }),
                    In / ({ GuKs<In, I, R> }),
                    I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
                    In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                    I % ({ Po<In, GateUp<I>, Tile> }),
                    In % ({ Pk<In, GateUp<I>, Tile> })
                ]>()
            }
            .tile::<m![Term], 1, m![
                Term = 1 # 2,
                I / ({ Hi<I> }),
                I % ({ Hi<I> }) / ({ Pb<In, GateUp<I>, Tile> }),
                In / ({ GuKs<In, I, R> }),
                I % ({ Pb<In, GateUp<I>, Tile> }) / ({ Po<In, GateUp<I>, Tile> }),
                In % ({ GuKs<In, I, R> }) / ({ Pk<In, GateUp<I>, Tile> }),
                I % ({ Po<In, GateUp<I>, Tile> }),
                In % ({ Pk<In, GateUp<I>, Tile> })
            ]>(0)
            .to_dm_view(&mut device.tdma, dst.codes.view_mut());
            load_sharded_gu_scales_into::<In, I, R, Chips, Tile>(device, scales, dst);
        }
    }
}

impl<In: AxisName, I: AxisName, Chips: M, W, S, Tile: AxisName>
    Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    #[allow(clippy::too_many_arguments)]
    fn run_with_guest<R: AxisName, const P: usize, St>(
        &self,
        device: &mut Device,
        input: &DmQuantized<R, In, P, Chips>,
        slab0: &ShardedGateSlab<In, I, R, Chips, Tile>,
        live: usize,
        state: &mut St,
        mut on_up_half: impl FnMut(&mut Device, &mut St),
        mut on_up_3q: impl FnMut(&mut Device, &mut St),
        mut on_tail_hbm: impl FnMut(&mut Device, &mut St),
    ) -> DmShardedGateUp<In, I, R, Chips> {
        const {
            assert!(Half::<R>::SIZE == 128);
            assert!(R::SIZE == 8 * 128);
            assert!(Passes::<In, GateUp<I>, R>::SIZE == 4);
            assert!(<GuNp<In, I, R> as M>::SIZE == I::SIZE / 2);
        }
        let weight = PackedFp8::<In, GateUp<I>, Chips, Tile> {
            codes: self.0.affine.weight.0.borrow(),
            scales: self.0.affine.weight.1.borrow(),
        };
        let mut output = DmShardedGateUp::<In, I, R, Chips> {
            gate: [
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
            ],
            up: [
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
                DmTensor::new(),
            ],
        };
        if live <= 8 {
            let up_scales_dm =
                load_sharded_gu_scales_dm::<In, I, R, Chips>(device, weight.scales, 1);
            let up_codes = load_sharded_gu_codes::<In, I, R, Chips, Tile>(device, weight.codes, 1);
            let reg = fill_dm_gu_c0_8::<In, I, R, P, Chips, Tile>(device, input);
            let act_scale = load_dm_gu_act_scale_c0_8::<In, I, R, P, Chips>(device, input);
            let gate_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 8>(device, &slab0.scales);
            contract_sharded_gu(
                device,
                slab0.codes.view(),
                &gate_ws,
                &reg,
                &act_scale,
                gu_block_dst::<In, I, R, Chips, 8>(&mut output, 0, false),
            );
            drop(gate_ws);
            let up_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 8>(device, &up_scales_dm);
            drop(up_scales_dm);
            on_up_half(device, state);
            contract_sharded_gu(
                device,
                up_codes.view(),
                &up_ws,
                &reg,
                &act_scale,
                gu_block_dst::<In, I, R, Chips, 8>(&mut output, 0, true),
            );
        } else if live <= 64 {
            let reg = fill_dm_gu_bcast_64::<In, I, R, P, Chips, Tile>(device, input);
            let act_scale = load_dm_gu_act_scale::<In, I, R, P, Chips, 64>(device, input);
            let up_scales_dm =
                load_sharded_gu_scales_dm::<In, I, R, Chips>(device, weight.scales, 1);
            let up_codes = load_sharded_gu_codes::<In, I, R, Chips, Tile>(device, weight.codes, 1);
            let gate_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 64>(device, &slab0.scales);
            contract_sharded_gu(
                device,
                slab0.codes.view(),
                &gate_ws,
                &reg,
                &act_scale,
                gu_block_dst::<In, I, R, Chips, 64>(&mut output, 0, false),
            );
            drop(gate_ws);
            let up_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 64>(device, &up_scales_dm);
            drop(up_scales_dm);
            on_up_half(device, state);
            contract_sharded_gu(
                device,
                up_codes.view(),
                &up_ws,
                &reg,
                &act_scale,
                gu_block_dst::<In, I, R, Chips, 64>(&mut output, 0, true),
            );
        } else if live <= 128 {
            let reg = fill_dm_gu_bcast_128::<In, I, R, P, Chips, Tile>(device, input);
            let act_scale = load_dm_gu_act_scale::<In, I, R, P, Chips, 128>(device, input);
            let up_scales_dm =
                load_sharded_gu_scales_dm::<In, I, R, Chips>(device, weight.scales, 1);
            let up_codes = load_sharded_gu_codes::<In, I, R, Chips, Tile>(device, weight.codes, 1);
            let gate_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 128>(device, &slab0.scales);
            contract_sharded_gu(
                device,
                slab0.codes.view(),
                &gate_ws,
                &reg,
                &act_scale,
                gu_block_dst::<In, I, R, Chips, 128>(&mut output, 0, false),
            );
            drop(gate_ws);
            let up_ws = sharded_gu_scales_to_vrf::<In, I, R, Chips, 128>(device, &up_scales_dm);
            drop(up_scales_dm);
            on_up_3q(device, state);
            contract_sharded_gu(
                device,
                up_codes.view(),
                &up_ws,
                &reg,
                &act_scale,
                gu_block_dst::<In, I, R, Chips, 128>(&mut output, 0, true),
            );
        } else {
            run_sharded_gu_hbm::<In, I, R, P, Chips, Tile>(
                device,
                &weight,
                &input.hbm,
                slab0,
                &mut output,
                |d| on_tail_hbm(d, state),
            );
        }
        output
    }
}

impl<
    'a,
    'x,
    In: AxisName,
    I: AxisName,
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
        &'x ShardedGateSlab<In, I, R, Chips, Tile>,
        &'a DmRows<R, W0, P0, Chips>,
        &'x Guest,
        usize,
    )>
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
    GSlab: Default,
    Guest: for<'s> Module<
            Begin<(&'a DmRows<R, W0, P0, Chips>, usize)>,
            Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>,
            &'s mut (),
            Output = (GSlab, ()),
        > + for<'b> Op<Begin<(&'b mut GSlab, usize, SliceMode<0>)>, Output = ()>
        + for<'b> Op<Begin<(&'b mut GSlab, usize, SliceMode<2>)>, Output = ()>,
{
    type Output = (DmShardedGateUp<In, I, R, Chips>, GSlab);

    fn forward(
        &self,
        device: &mut Device,
        (input, slab0, _res, guest, live): (
            &'x DmQuantized<R, In, P, Chips>,
            &'x ShardedGateSlab<In, I, R, Chips, Tile>,
            &'a DmRows<R, W0, P0, Chips>,
            &'x Guest,
            usize,
        ),
    ) -> Self::Output {
        let mut next = GSlab::default();
        let out = self.run_with_guest::<R, P, GSlab>(
            device,
            input,
            slab0,
            live,
            &mut next,
            |d, s| Op::forward(guest, d, Begin((s, live, SliceMode::<0>))),
            |d, s| Op::forward(guest, d, Begin((s, live, SliceMode::<2>))),
            |d, s| Op::forward(guest, d, Begin((s, live, SliceMode::<2>))),
        );
        (out, next)
    }
}

impl<
    'x,
    In: AxisName,
    I: AxisName,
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
            &'x ShardedGateSlab<In, I, R, Chips, Tile>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    >
    for Sharded<
        Linear<
            In,
            GateUp<I>,
            Chips,
            fp8::Rows<m![In], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<Tile>>,
        >,
    >
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<In, GateUp<I>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<I>> }]>>,
{
    type Output = DmShardedGateUp<In, I, R, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x DmQuantized<R, In, P, Chips>,
            &'x ShardedGateSlab<In, I, R, Chips, Tile>,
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
