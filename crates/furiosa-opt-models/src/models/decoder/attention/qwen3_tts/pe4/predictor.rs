//! Single-launch 16-step pure-BF16 Qwen3-TTS 4-PE code predictor with DM-resident layer hoisting
//! (`3` full BF16 layers resident in on-chip DM alongside 5-layer `PredKv`), DM-resident activations
//! (zero HBM activation roundtrips), dynamic `B <= 8 / 16 / 24 / 32` active-row wave dispatch,
//! fused DM `HeadNormRope`, and on-device greedy / 16-bit binary-search Top-K + Gumbel-Max / Top-P
//! sampling.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::Head;
use super::super::predictor::{PredHidden, ProjectedRows, Steps15, TopK50};
use super::super::{Codebook, EPSILON, GROUPS, Talked, Text};
use super::ops::{Half1024, SingleLinear1024Pe4};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::normalization::{Lanes, RmsNorm, Root, Scale, Squares};
use crate::ops::pointwise::add::Add;
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    HalfBatch = 32,
    Lanes8 = 8,
    NormGroups = 8,
    GateUpSplit = 2,
    QkvHeads4 = 4,
    QkvHeads3 = 3,
    OutputHalf = 2,
    PredQueries = 2048,
    PredKvWidth = 1024,
    PredQkv = 4096,
    PredInter = 3072,
    PredGateUp = 6144,
    PredKvHeads = 8,
    PredQHeads = 16,
    PredGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    Seq16 = 16,
    MaskStep = 16,
    PredLayers = 5
];

const _: () = assert!(ProjectedRows::SIZE == Talked::SIZE + (GROUPS - 1) * Codebook::SIZE);
pub type PredBatch32 = HalfBatch;

const MASKED_ATTN: f32 = -1e4;
/// Strictly below any valid 17-bit-score key (valid keys lie in `[-2^27, +2^27)`, differences in
/// `(-2^28, +2^28)`, so `(dist | MASKED_KEY) + previous` stays in `[-4.5*2^28, -2.5*2^28)` — never
/// overflowing `i32` and strictly below every valid key).
const MASKED_KEY: i32 = -(1 << 30);
const ROPE_THETA: f64 = 1_000_000.0;

pub type PredNorm = RmsNorm<PredHidden, { EPSILON }, Chip>;

// --- Single-pass cluster-local pure-BF16 projections with DM-resident activations & dynamic waves ---

type PredCluster = m![1];
type NormCluster = m![1];
type AttnCluster = m![1];

/// 1/16th of an input width (`OutBlocks=16 x InParts=16 = 256` slices/cluster).
#[derive(Clone, Debug)]
pub struct SixteenthAxis<A>(PhantomData<A>);
impl<A: AxisName> AxisName for SixteenthAxis<A> {
    const NAME: Ident = Ident::new("SixteenthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(16));
        A::SIZE / 16
    };
}
type SixteenthOf<A> = Symbol<SixteenthAxis<A>>;

type PredHidRed = m![PredHidden / 64, 1 # 16];
type PredHidElem = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredHidden % 64
];
type PredHidDm = DmTensor<bf16, Chip, PredCluster, PredHidRed, PredHidElem>;

type NormSlices = m![HalfBatch, PredHidden / 128];
type NormSlicesSplit = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredHidden / 128
];
type NormPart = m![PredHidden % 128];

type AttnSlices = m![HalfBatch, PredKvHeads];
type AttnSlicesSplit = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredKvHeads
];

type GatedRed = m![PredInter / 96, 1 # 8];
type GatedElem = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredInter % 96
];
type GatedDm = DmTensor<bf16, Chip, PredCluster, GatedRed, GatedElem>;

type PredQkvWeightDm = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128],
    m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128],
>;

type PredQkvWeightTrf = TrfTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128],
    m![PredQkv % 8],
    m![PredQkv % 128 / 8, PredHidden % 128 / 16, PredHidden % 16],
>;

type PredLmHeadWeightDm = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128],
    m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128],
>;

type PredLmHeadOutDm = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![Codebook / 64, 1 # 8],
    m![
        HalfBatch / 16,
        HalfBatch % 16 / 8,
        HalfBatch % 8,
        Codebook % 64
    ],
>;

/// 1-pass pure-BF16 QKV projection `[HalfBatch, PredHidden(1024)] -> AttnSlices [TwoHalves, PredGroups, Head]`
/// (`32` blocks of `128` x `8` input parts of `128` = `256` slices/cluster, `Broadcast1(4, 8)`,
/// output blocks packed as `[PredKvHeads, TwoHalves, PredGroups, Head]` for zero-HBM DM transpose).
#[derive(DeviceSend)]
pub struct PredDenseQkv {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredQkv / 128,
            PredHidden / 128,
            PredQkv % 8,
            PredQkv % 128 / 8,
            PredHidden % 128
        ],
    >,
}

impl PredDenseQkv {
    fn pack(cx: &mut Context<'_>, coeff: impl Fn(usize, usize) -> f32) -> Result<Self, LoadError> {
        let mut packed = Vec::with_capacity(PredQkv::SIZE * PredHidden::SIZE);
        for b in 0..(PredQkv::SIZE / 128) {
            for ch in 0..(PredHidden::SIZE / 128) {
                for lane in 0..8 {
                    for grp in 0..(128 / 8) {
                        let out = b * 128 + grp * 8 + lane;
                        for p in 0..128 {
                            packed.push(bf16::from_f32(coeff(out, ch * 128 + p)));
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        PredQkv / 128,
                        PredHidden / 128,
                        PredQkv % 8,
                        PredQkv % 128 / 8,
                        PredHidden % 128
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> PredQkvWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }

    fn load_trf(device: &mut Device, w_dm: &PredQkvWeightDm) -> PredQkvWeightTrf {
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .collect::<
                m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128 / 16],
                m![PredHidden % 16],
            >()
            .to_trf()
    }

    fn stage_trf(device: &mut Device, w_dm: PredQkvWeightDm) -> PredQkvWeightTrf {
        let w_trf = Self::load_trf(device, &w_dm);
        drop(w_dm);
        w_trf
    }

    fn run_with_trf<N, T>(
        device: &mut Device,
        w_trf: PredQkvWeightTrf,
        input_dm: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
        on_trf_free: impl FnOnce(&mut Device) -> T,
    ) -> (
        DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TwoHalves, PredGroups, Head]>,
        N,
        T,
    ) {
        type Sl = m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128];
        type SrcSl = m![PredQkv / 512, HalfBatch % 4, PredHidden / 128];
        type Red = m![PredQkv / 128, 1 # 8];

        let x_split: DmTensorView<'_, bf16, Chip, PredCluster, NormSlicesSplit, NormPart> =
            unsafe { input_dm.view().reshape() };
        let mut x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8 / 4,
                PredHidden % 128
            ],
        > = DmTensor::new();
        let mut out_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8 / 4,
                HalfBatch % 4,
                PredQkv % 128
            ],
        > = DmTensor::new();

        macro_rules! copy_qkv_x_q {
            ($h:expr, $q:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h)
                    .slice_tile::<
                        m![HalfBatch % 16 / 8],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8 = 1 # 2,
                            HalfBatch % 8,
                            PredHidden / 128
                        ],
                    >($q)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8 / 4,
                                    PredHidden % 128
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8 / 4,
                                    PredHidden % 128
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! copy_qkv_x_h {
            ($h:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src.view_mut().tile::<
                            m![HalfBatch / 16],
                            1,
                            m![
                                HalfBatch / 16 = 1 #{!} 2,
                                HalfBatch % 16 / 8,
                                HalfBatch % 8 / 4,
                                PredHidden % 128
                            ],
                        >($h),
                    );
            };
        }

        macro_rules! run_qkv_q {
            ($h:expr, $q:expr) => {
                device
                    .main
                    .begin(
                        x_src
                            .view()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8 / 4,
                                    PredHidden % 128
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8 = 1 # 2,
                                    HalfBatch % 8 / 4,
                                    PredHidden % 128
                                ],
                            >($q),
                    )
                    .fetch::<m![HalfBatch % 8 / 4, PredHidden % 128 / 16], m![PredHidden % 16]>()
                    .switch::<Sl, m![HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 8,
                        },
                    )
                    .collect::<
                        m![HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4],
                        m![PredHidden % 16],
                    >()
                    .contract_outer::<
                        m![HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4, PredQkv % 128 / 8],
                        m![PredHidden % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8]>()
                    .contract_lane::<
                        m![HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                        m![PredQkv % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![PredQkv % 8 # 16]>()
                    .commit_trim::<m![PredQkv % 8]>()
                    .commit_view(
                        out_dm
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8 / 4,
                                    HalfBatch % 4,
                                    PredQkv % 128
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8 / 4,
                                    HalfBatch % 4,
                                    PredQkv % 128
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! run_qkv_h {
            ($h:expr) => {
                device
                    .main
                    .begin(x_src.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 4,
                            PredHidden % 128
                        ],
                    >($h))
                    .fetch::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 4, PredHidden % 128 / 16],
                        m![PredHidden % 16],
                    >()
                    .switch::<
                        Sl,
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    })
                    .collect::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4],
                        m![PredHidden % 16],
                    >()
                    .contract_outer::<
                        m![
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 4,
                            PredHidden % 128 / 16,
                            HalfBatch % 4,
                            PredQkv % 128 / 8
                        ],
                        m![PredHidden % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                    >()
                    .contract_lane::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                        m![PredQkv % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![PredQkv % 8 # 16]>()
                    .commit_trim::<m![PredQkv % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 #{!} 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 4,
                            HalfBatch % 4,
                            PredQkv % 128
                        ],
                    >($h));
            };
        }

        if waves <= 1 {
            copy_qkv_x_q!(0, 0);
        } else if waves <= 2 {
            copy_qkv_x_h!(0);
        } else if waves == 3 {
            let x_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden / 128],
                NormPart,
            > = unsafe { input_dm.view().reshape() };
            let x_src_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, HalfBatch % 8 / 4, PredHidden % 128],
            > = unsafe { x_src.view_mut().reshape() };
            x_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredHidden / 128]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8 / 4, PredHidden % 128]>(0),
                );
        } else {
            x_split.to_dm_view(&mut device.tdma, x_src.view_mut());
        }

        let next = prefetch(device);

        if waves <= 1 {
            run_qkv_q!(0, 0);
        } else if waves <= 2 {
            run_qkv_h!(0);
        } else if waves == 3 {
            let x_src_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, HalfBatch % 8 / 4, PredHidden % 128],
            > = unsafe { x_src.view().reshape() };
            let out_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                Red,
                m![
                    HalfBatch / 8,
                    HalfBatch % 8 / 4,
                    HalfBatch % 4,
                    PredQkv % 128
                ],
            > = unsafe { out_dm.view_mut().reshape() };
            device
                .main
                .begin(x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8 / 4, PredHidden % 128]>(0))
                .fetch::<m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, PredHidden % 128 / 16], m![PredHidden % 16]>()
                .switch::<Sl, m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    },
                )
                .collect::<m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4], m![PredHidden % 16]>()
                .contract_outer::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4, PredQkv % 128 / 8],
                    m![PredHidden % 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8]>()
                .contract_lane::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                    m![PredQkv % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![HalfBatch / 8 = 3, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![PredQkv % 8 # 16]>()
                .commit_trim::<m![PredQkv % 8]>()
                .commit_view(out_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128]>(0));
        } else {
            device
                .main
                .begin(x_src.view())
                .fetch::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    PredHidden % 128 / 16
                ], m![PredHidden % 16]>()
                .switch::<Sl, m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    PredHidden % 128 / 16,
                    HalfBatch % 4
                ]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 8,
                })
                .collect::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    PredHidden % 128 / 16,
                    HalfBatch % 4
                ], m![PredHidden % 16]>()
                .contract_outer::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    PredHidden % 128 / 16,
                    HalfBatch % 4,
                    PredQkv % 128 / 8
                ], m![PredHidden % 16], _, _, _>(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    HalfBatch % 4,
                    PredQkv % 128 / 8
                ]>()
                .contract_lane::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    HalfBatch % 4,
                    PredQkv % 128 / 8
                ], m![PredQkv % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8 / 4,
                    HalfBatch % 4,
                    PredQkv % 128 / 8
                ]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![PredQkv % 8 # 16]>()
                .commit_trim::<m![PredQkv % 8]>()
                .commit_view(out_dm.view_mut());
        }
        drop(x_src);
        drop(w_trf);
        let trf_out = on_trf_free(device);

        let out_qkv: DmTensor<
            bf16,
            Chip,
            PredCluster,
            m![PredKvHeads, TwoHalves, PredGroups, 1 # 8],
            m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, Head],
        > = unsafe { out_dm.reshape() };
        let mut qkv_split: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlicesSplit,
            m![TwoHalves, PredGroups, Head],
        > = DmTensor::new();

        macro_rules! copy_qkv_out_q {
            ($h:expr, $q:expr) => {
                out_qkv
                    .view()
                    .tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, Head],
                    >($h)
                    .tile::<
                        m![HalfBatch % 16 / 8],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8 = 1 # 2, HalfBatch % 8, Head],
                    >($q)
                    .to_dm_view(
                        &mut device.tdma,
                        qkv_split
                            .view_mut()
                            .slice_tile::<
                                m![HalfBatch / 16],
                                1,
                                m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, HalfBatch % 8, PredKvHeads],
                            >($h)
                            .slice_tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8,
                                    PredKvHeads
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! copy_qkv_out_h {
            ($h:expr) => {
                out_qkv
                    .view()
                    .tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, Head],
                    >($h)
                    .to_dm_view(
                        &mut device.tdma,
                        qkv_split.view_mut().slice_tile::<
                            m![HalfBatch / 16],
                            1,
                            m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, HalfBatch % 8, PredKvHeads],
                        >($h),
                    );
            };
        }

        if waves <= 1 {
            copy_qkv_out_q!(0, 0);
        } else if waves <= 2 {
            copy_qkv_out_h!(0);
        } else if waves == 3 {
            let out_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                m![PredKvHeads, TwoHalves, PredGroups, 1 # 8],
                m![HalfBatch / 8, HalfBatch % 8, Head],
            > = unsafe { out_qkv.view().reshape() };
            let qkv_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                AttnCluster,
                m![HalfBatch / 8, HalfBatch % 8, PredKvHeads],
                m![TwoHalves, PredGroups, Head],
            > = unsafe { qkv_split.view_mut().reshape() };
            out_w4
                .tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, Head]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    qkv_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, PredKvHeads]>(0),
                );
        } else {
            out_qkv
                .view()
                .to_dm_view(&mut device.tdma, qkv_split.view_mut());
        }
        (unsafe { qkv_split.reshape() }, next, trf_out)
    }
}

/// 1-pass LM head weight `[Codebook / 64, PredHidden / 128, Codebook % 8, Codebook % 64 / 8, PredHidden % 128]`
/// stored directly as `HbmTensor` so `Slice<PredLmHeadWeight>` implements `DeviceSend`.
pub type PredLmHeadWeight = HbmTensor<
    bf16,
    Chip,
    m![
        Codebook / 64,
        PredHidden / 128,
        Codebook % 8,
        Codebook % 64 / 8,
        PredHidden % 128
    ],
>;

pub struct PredDenseLmHead;

impl PredDenseLmHead {
    fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<PredLmHeadWeight, LoadError> {
        let mut packed = Vec::with_capacity(Codebook::SIZE * PredHidden::SIZE);
        for b in 0..(Codebook::SIZE / 64) {
            for ch in 0..(PredHidden::SIZE / 128) {
                for lane in 0..8 {
                    for grp in 0..(64 / 8) {
                        let out = b * 64 + grp * 8 + lane;
                        for p in 0..128 {
                            packed.push(bf16::from_f32(coeff(out, ch * 128 + p)));
                        }
                    }
                }
            }
        }
        HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    Codebook / 64,
                    PredHidden / 128,
                    Codebook % 8,
                    Codebook % 64 / 8,
                    PredHidden % 128
                ],
            >::from_vec(packed),
        )
    }

    fn stage_weight(weight: &PredLmHeadWeight, device: &mut Device) -> PredLmHeadWeightDm {
        weight.to_dm(&mut device.tdma)
    }

    fn stage_trf(
        device: &mut Device,
        w_dm: PredLmHeadWeightDm,
    ) -> TrfTensor<
        bf16,
        Chip,
        PredCluster,
        m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128],
        m![Codebook % 8],
        m![Codebook % 64 / 8, PredHidden % 128 / 16, PredHidden % 16],
    > {
        let w_trf = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .collect::<
                m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128 / 16],
                m![PredHidden % 16],
            >()
            .to_trf();
        drop(w_dm);
        w_trf
    }

    fn run_with_trf(
        device: &mut Device,
        w_trf: TrfTensor<
            bf16,
            Chip,
            PredCluster,
            m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128],
            m![Codebook % 8],
            m![Codebook % 64 / 8, PredHidden % 128 / 16, PredHidden % 16],
        >,
        input_dm: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
        waves: usize,
    ) -> PredLmHeadOutDm {
        type Sl = m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128];
        type SrcSl = m![Codebook / 512, HalfBatch % 8, PredHidden / 128];
        type Red = m![Codebook / 64, 1 # 8];

        let x_split: DmTensorView<'_, bf16, Chip, PredCluster, NormSlicesSplit, NormPart> =
            unsafe { input_dm.view().reshape() };
        let mut x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![HalfBatch / 16, HalfBatch % 16 / 8, PredHidden % 128],
        > = DmTensor::new();
        let mut out_dm: PredLmHeadOutDm = DmTensor::new();

        macro_rules! run_lm_q {
            ($h:expr, $q:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h)
                    .slice_tile::<
                        m![HalfBatch % 16 / 8],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8 = 1 # 2,
                            HalfBatch % 8,
                            PredHidden / 128
                        ],
                    >($q)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, PredHidden % 128],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    PredHidden % 128
                                ],
                            >($q),
                    );
                device
                    .main
                    .begin(
                        x_src
                            .view()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, PredHidden % 128],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8 = 1 # 2,
                                    PredHidden % 128
                                ],
                            >($q),
                    )
                    .fetch::<m![PredHidden % 128 / 16], m![PredHidden % 16]>()
                    .switch::<Sl, m![PredHidden % 128 / 16, HalfBatch % 8]>(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 8,
                    })
                    .collect::<m![PredHidden % 128 / 16, HalfBatch % 8], m![PredHidden % 16]>()
                    .contract_outer::<
                        m![PredHidden % 128 / 16, HalfBatch % 8, Codebook % 64 / 8],
                        m![PredHidden % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 8, Codebook % 64 / 8]>()
                    .contract_lane::<m![HalfBatch % 8, Codebook % 64 / 8], m![Codebook % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<Red, m![HalfBatch % 8, Codebook % 64 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Codebook % 8 # 16]>()
                    .commit_trim::<m![Codebook % 8]>()
                    .commit_view(
                        out_dm
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8,
                                    Codebook % 64
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8,
                                    Codebook % 64
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! run_lm_h {
            ($h:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src.view_mut().tile::<
                            m![HalfBatch / 16],
                            1,
                            m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, PredHidden % 128],
                        >($h),
                    );
                device
                    .main
                    .begin(x_src.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, PredHidden % 128],
                    >($h))
                    .fetch::<m![HalfBatch % 16 / 8, PredHidden % 128 / 16], m![PredHidden % 16]>()
                    .switch::<Sl, m![HalfBatch % 16 / 8, PredHidden % 128 / 16, HalfBatch % 8]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 8,
                            slice0: 8,
                        },
                    )
                    .collect::<
                        m![HalfBatch % 16 / 8, PredHidden % 128 / 16, HalfBatch % 8],
                        m![PredHidden % 16],
                    >()
                    .contract_outer::<
                        m![HalfBatch % 16 / 8, PredHidden % 128 / 16, HalfBatch % 8, Codebook % 64 / 8],
                        m![PredHidden % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 16 / 8, HalfBatch % 8, Codebook % 64 / 8]>()
                    .contract_lane::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, Codebook % 64 / 8],
                        m![Codebook % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![HalfBatch % 16 / 8, HalfBatch % 8, Codebook % 64 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Codebook % 8 # 16]>()
                    .commit_trim::<m![Codebook % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 #{!} 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8,
                            Codebook % 64
                        ],
                    >($h));
            };
        }

        if waves <= 1 {
            run_lm_q!(0, 0);
        } else if waves <= 2 {
            run_lm_h!(0);
        } else if waves == 3 {
            let x_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden / 128],
                NormPart,
            > = unsafe { input_dm.view().reshape() };
            let x_src_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, PredHidden % 128],
            > = unsafe { x_src.view_mut().reshape() };
            x_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredHidden / 128]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, PredHidden % 128]>(0),
                );
            let x_src_v: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, PredHidden % 128],
            > = unsafe { x_src.view().reshape() };
            let out_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8, HalfBatch % 8, Codebook % 64],
            > = unsafe { out_dm.view_mut().reshape() };
            device
                .main
                .begin(x_src_v.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, PredHidden % 128]>(0))
                .fetch::<m![HalfBatch / 8 = 3, PredHidden % 128 / 16], m![PredHidden % 16]>()
                .switch::<Sl, m![HalfBatch / 8 = 3, PredHidden % 128 / 16, HalfBatch % 8]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 8,
                    },
                )
                .collect::<m![HalfBatch / 8 = 3, PredHidden % 128 / 16, HalfBatch % 8], m![PredHidden % 16]>()
                .contract_outer::<
                    m![HalfBatch / 8 = 3, PredHidden % 128 / 16, HalfBatch % 8, Codebook % 64 / 8],
                    m![PredHidden % 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![HalfBatch / 8 = 3, HalfBatch % 8, Codebook % 64 / 8]>()
                .contract_lane::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8, Codebook % 64 / 8],
                    m![Codebook % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![HalfBatch / 8 = 3, HalfBatch % 8, Codebook % 64 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Codebook % 8 # 16]>()
                .commit_trim::<m![Codebook % 8]>()
                .commit_view(out_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, Codebook % 64]>(0));
        } else {
            x_split.to_dm_view(&mut device.tdma, x_src.view_mut());
            device
                .main
                .begin(x_src.view())
                .fetch::<
                    m![HalfBatch / 16, HalfBatch % 16 / 8, PredHidden % 128 / 16],
                    m![PredHidden % 16],
                >()
                .switch::<
                    Sl,
                    m![HalfBatch / 16, HalfBatch % 16 / 8, PredHidden % 128 / 16, HalfBatch % 8],
                >(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 8,
                })
                .collect::<
                    m![HalfBatch / 16, HalfBatch % 16 / 8, PredHidden % 128 / 16, HalfBatch % 8],
                    m![PredHidden % 16],
                >()
                .contract_outer::<
                    m![
                        HalfBatch / 16,
                        HalfBatch % 16 / 8,
                        PredHidden % 128 / 16,
                        HalfBatch % 8,
                        Codebook % 64 / 8
                    ],
                    m![PredHidden % 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<
                    m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, Codebook % 64 / 8],
                >()
                .contract_lane::<
                    m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, Codebook % 64 / 8],
                    m![Codebook % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, Codebook % 64 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Codebook % 8 # 16]>()
                .commit_trim::<m![Codebook % 8]>()
                .commit_view(out_dm.view_mut());
        }

        out_dm
    }
}

/// 1-pass pure-BF16 residual projection `[HalfBatch, In] + residual -> PredHidDm`
/// (`16` output blocks of `64` x `16` input parts, `Broadcast1(8, 16)`, fused FP32 residual add
/// directly from DM-resident `PredHidDm`, bit-exact with trunk BF16 reduction tree).
#[derive(DeviceSend)]
pub struct PredDenseResidual<In: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredHidden / 64,
            In / ({ SixteenthOf<In> }),
            PredHidden % 8,
            PredHidden % 64 / 8,
            In % ({ SixteenthOf<In> })
        ],
    >,
}

type PredResWeightDm<In> = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })],
    m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> })],
>;

type PredResWeightTrf<In> = TrfTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })],
    m![PredHidden % 8],
    m![PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16, In % 16],
>;

type PredResGatedTrf = TrfTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredHidden / 512, PredHidden % 512 / 64, PredInter / ({ SixteenthOf<PredInter> })],
    m![PredHidden % 8],
    m![
        PredHidden % 64 / 8,
        PredInter % ({ SixteenthOf<PredInter> }) / 96,
        PredInter % 96 / 16,
        PredInter % 16
    ],
>;

impl<In: AxisName> PredDenseResidual<In> {
    fn pack(cx: &mut Context<'_>, coeff: impl Fn(usize, usize) -> f32) -> Result<Self, LoadError> {
        let part = In::SIZE / 16;
        let mut packed = Vec::with_capacity(PredHidden::SIZE * In::SIZE);
        for b in 0..(PredHidden::SIZE / 64) {
            for ch in 0..16 {
                for lane in 0..8 {
                    for grp in 0..(64 / 8) {
                        let out = b * 64 + grp * 8 + lane;
                        for p in 0..part {
                            packed.push(bf16::from_f32(coeff(out, ch * part + p)));
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        PredHidden / 64,
                        In / ({ SixteenthOf<In> }),
                        PredHidden % 8,
                        PredHidden % 64 / 8,
                        In % ({ SixteenthOf<In> })
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> PredResWeightDm<In> {
        self.weight.to_dm(&mut device.tdma)
    }

    fn load_trf(device: &mut Device, w_dm: &PredResWeightDm<In>) -> PredResWeightTrf<In> {
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16]>()
            .collect::<
                m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16],
                m![In % 16],
            >()
            .to_trf()
    }

    fn stage_trf(device: &mut Device, w_dm: PredResWeightDm<In>) -> PredResWeightTrf<In> {
        let w_trf = Self::load_trf(device, &w_dm);
        drop(w_dm);
        w_trf
    }
}

impl PredDenseResidual<PredQueries> {
    fn run_with_trf_attn<N>(
        device: &mut Device,
        w_trf: PredResWeightTrf<PredQueries>,
        attn_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups # 8, Head]>,
        residual: &PredHidDm,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (PredHidDm, N) {
        type Sl = m![
            PredHidden / 512,
            PredHidden % 512 / 64,
            PredQueries / ({ SixteenthOf<PredQueries> })
        ];
        type SrcSl = m![
            PredHidden / 512,
            HalfBatch % 8,
            PredQueries / ({ SixteenthOf<PredQueries> })
        ];
        type Red = PredHidRed;

        let x_split: DmTensorView<
            '_,
            bf16,
            Chip,
            PredCluster,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8,
                PredQueries / 256
            ],
            m![PredQueries % 256 / 128 # 8, PredQueries % 128],
        > = unsafe { attn_dm.view().reshape() };
        let mut x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![HalfBatch / 16, HalfBatch % 16 / 8, PredQueries % ({ SixteenthOf<PredQueries> })],
        > = DmTensor::new();
        let mut out_dm: PredHidDm = DmTensor::new();

        macro_rules! copy_o_x_q {
            ($h:expr, $q:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredQueries / 256],
                    >($h)
                    .slice_tile::<
                        m![HalfBatch % 16 / 8],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8 = 1 # 2,
                            HalfBatch % 8,
                            PredQueries / 256
                        ],
                    >($q)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    PredQueries % ({ SixteenthOf<PredQueries> })
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    PredQueries % ({ SixteenthOf<PredQueries> })
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! copy_o_x_h {
            ($h:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredQueries / 256],
                    >($h)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src.view_mut().tile::<
                            m![HalfBatch / 16],
                            1,
                            m![
                                HalfBatch / 16 = 1 #{!} 2,
                                HalfBatch % 16 / 8,
                                PredQueries % ({ SixteenthOf<PredQueries> })
                            ],
                        >($h),
                    );
            };
        }

        macro_rules! run_o_q {
            ($h:expr, $q:expr) => {{
                let res_vrf: VrfTensor<f32, Chip, PredCluster, Red, m![HalfBatch % 8, PredHidden % 64]> =
                    device
                        .sub
                        .begin(
                            residual
                                .view()
                                .tile::<
                                    m![HalfBatch / 16],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8,
                                        HalfBatch % 8,
                                        PredHidden % 64
                                    ],
                                >($h)
                                .tile::<
                                    m![HalfBatch % 16 / 8],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8 = 1 # 2,
                                        HalfBatch % 8,
                                        PredHidden % 64
                                    ],
                                >($q),
                        )
                        .fetch::<m![HalfBatch % 8, PredHidden % 64 / 16], m![PredHidden % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                        .to_vrf();
                device
                    .main
                    .begin(
                        x_src
                            .view()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8,
                                    PredQueries % ({ SixteenthOf<PredQueries> })
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8 = 1 # 2,
                                    PredQueries % ({ SixteenthOf<PredQueries> })
                                ],
                            >($q),
                    )
                    .fetch::<m![PredQueries % ({ SixteenthOf<PredQueries> }) / 16], m![PredQueries % 16]>()
                    .switch::<Sl, m![PredQueries % ({ SixteenthOf<PredQueries> }) / 16, HalfBatch % 8]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 8,
                            slice0: 16,
                        },
                    )
                    .collect::<
                        m![PredQueries % ({ SixteenthOf<PredQueries> }) / 16, HalfBatch % 8],
                        m![PredQueries % 16],
                    >()
                    .contract_outer::<
                        m![
                            PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                            HalfBatch % 8,
                            PredHidden % 64 / 8
                        ],
                        m![PredQueries % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 8, PredHidden % 64 / 8]>()
                    .contract_lane::<m![HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<Red, m![HalfBatch % 8, PredHidden % 64 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![HalfBatch % 8, PredHidden % 64 / 4], m![PredHidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                    .vector_widen_concat::<m![HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![PredHidden % 8 # 16]>()
                    .commit_trim::<m![PredHidden % 8]>()
                    .commit_view(
                        out_dm
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8,
                                    PredHidden % 64
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8,
                                    PredHidden % 64
                                ],
                            >($q),
                    );
            }};
        }

        macro_rules! run_o_h {
            ($h:expr) => {{
                let res_vrf: VrfTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64],
                > = device
                    .sub
                    .begin(residual.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8,
                            PredHidden % 64
                        ],
                    >($h))
                    .fetch::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 16],
                        m![PredHidden % 16],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                        m![PredHidden % 8],
                    >()
                    .to_vrf();
                device
                    .main
                    .begin(x_src.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8,
                            PredQueries % ({ SixteenthOf<PredQueries> })
                        ],
                    >($h))
                    .fetch::<
                        m![HalfBatch % 16 / 8, PredQueries % ({ SixteenthOf<PredQueries> }) / 16],
                        m![PredQueries % 16],
                    >()
                    .switch::<
                        Sl,
                        m![
                            HalfBatch % 16 / 8,
                            PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                            HalfBatch % 8
                        ],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 16,
                    })
                    .collect::<
                        m![
                            HalfBatch % 16 / 8,
                            PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                            HalfBatch % 8
                        ],
                        m![PredQueries % 16],
                    >()
                    .contract_outer::<
                        m![
                            HalfBatch % 16 / 8,
                            PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                            HalfBatch % 8,
                            PredHidden % 64 / 8
                        ],
                        m![PredQueries % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8]>()
                    .contract_lane::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                        m![PredHidden % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 4],
                        m![PredHidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                    .vector_widen_concat::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                        m![PredHidden % 8],
                    >()
                    .vector_final()
                    .cast::<bf16, m![PredHidden % 8 # 16]>()
                    .commit_trim::<m![PredHidden % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 #{!} 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8,
                            PredHidden % 64
                        ],
                    >($h));
            }};
        }

        if waves <= 1 {
            copy_o_x_q!(0, 0);
        } else if waves <= 2 {
            copy_o_x_h!(0);
        } else if waves == 3 {
            let x_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                m![HalfBatch / 8, HalfBatch % 8, PredQueries / 256],
                m![PredQueries % 256 / 128 # 8, PredQueries % 128],
            > = unsafe { attn_dm.view().reshape() };
            let x_src_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, PredQueries % ({ SixteenthOf<PredQueries> })],
            > = unsafe { x_src.view_mut().reshape() };
            x_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredQueries / 256]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, PredQueries % ({ SixteenthOf<PredQueries> })]>(0),
                );
        } else {
            x_split.to_dm_view(&mut device.tdma, x_src.view_mut());
        }

        let next = prefetch(device);

        if waves <= 1 {
            run_o_q!(0, 0);
        } else if waves <= 2 {
            run_o_h!(0);
        } else if waves == 3 {
            let res_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden % 64],
            > = unsafe { residual.view().reshape() };
            let res_vrf: VrfTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64],
            > = device
                .sub
                .begin(res_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredHidden % 64]>(0))
                .fetch::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 16], m![PredHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                .to_vrf();
            let x_src_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, PredQueries % ({ SixteenthOf<PredQueries> })],
            > = unsafe { x_src.view().reshape() };
            let out_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden % 64],
            > = unsafe { out_dm.view_mut().reshape() };
            device
                .main
                .begin(x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, PredQueries % ({ SixteenthOf<PredQueries> })]>(0))
                .fetch::<m![HalfBatch / 8 = 3, PredQueries % ({ SixteenthOf<PredQueries> }) / 16], m![PredQueries % 16]>()
                .switch::<Sl, m![HalfBatch / 8 = 3, PredQueries % ({ SixteenthOf<PredQueries> }) / 16, HalfBatch % 8]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 16,
                    },
                )
                .collect::<m![HalfBatch / 8 = 3, PredQueries % ({ SixteenthOf<PredQueries> }) / 16, HalfBatch % 8], m![PredQueries % 16]>()
                .contract_outer::<
                    m![HalfBatch / 8 = 3, PredQueries % ({ SixteenthOf<PredQueries> }) / 16, HalfBatch % 8, PredHidden % 64 / 8],
                    m![PredQueries % 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8]>()
                .contract_lane::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8],
                    m![PredHidden % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 4], m![PredHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                .vector_widen_concat::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![PredHidden % 8 # 16]>()
                .commit_trim::<m![PredHidden % 8]>()
                .commit_view(out_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, PredHidden % 64]>(0));
        } else {
            let res_vrf: VrfTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64
                ],
            > = device
                .sub
                .begin(residual.view())
                .fetch::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 16
                ], m![PredHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredHidden % 8]>()
                .to_vrf();
            device
                .main
                .begin(x_src.view())
                .fetch::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredQueries % ({ SixteenthOf<PredQueries> }) / 16
                ], m![PredQueries % 16]>()
                .switch::<Sl, m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                    HalfBatch % 8
                ]>(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 16,
                })
                .collect::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                    HalfBatch % 8
                ], m![PredQueries % 16]>()
                .contract_outer::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredQueries % ({ SixteenthOf<PredQueries> }) / 16,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredQueries % 16], _, _, _>(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ]>()
                .contract_lane::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredHidden % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 4
                ], m![PredHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                .vector_widen_concat::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![PredHidden % 8 # 16]>()
                .commit_trim::<m![PredHidden % 8]>()
                .commit_view(out_dm.view_mut());
        }

        (out_dm, next)
    }
}

impl PredDenseResidual<PredInter> {
    fn load_trf_gated(device: &mut Device, w_dm: &PredResWeightDm<PredInter>) -> PredResGatedTrf {
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![
                PredHidden % 8,
                PredHidden % 64 / 8,
                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                PredInter % 96 / 16
            ], m![PredInter % 16]>()
            .collect::<m![
                PredHidden % 8,
                PredHidden % 64 / 8,
                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                PredInter % 96 / 16
            ], m![PredInter % 16]>()
            .to_trf()
    }

    fn stage_trf_gated(device: &mut Device, w_dm: PredResWeightDm<PredInter>) -> PredResGatedTrf {
        let w_trf = Self::load_trf_gated(device, &w_dm);
        drop(w_dm);
        w_trf
    }

    fn run_with_trf_gated<N>(
        device: &mut Device,
        w_trf: PredResGatedTrf,
        gated_dm: GatedDm,
        residual: &PredHidDm,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (PredHidDm, N) {
        type Sl = m![
            PredHidden / 512,
            PredHidden % 512 / 64,
            PredInter / ({ SixteenthOf<PredInter> })
        ];
        type SrcSl = m![
            PredHidden / 512,
            HalfBatch % 8,
            PredInter / ({ SixteenthOf<PredInter> })
        ];
        type Red = PredHidRed;

        let mut x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                PredInter % 96
            ],
        > = DmTensor::new();
        let mut out_dm: PredHidDm = DmTensor::new();

        macro_rules! copy_d_x_q {
            ($h:expr, $q:expr) => {
                gated_dm
                    .view()
                    .tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96],
                    >($h)
                    .tile::<
                        m![HalfBatch % 16 / 8],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8 = 1 # 2,
                            HalfBatch % 8,
                            PredInter % 96
                        ],
                    >($q)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                                    PredInter % 96
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                                    PredInter % 96
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! copy_d_x_h {
            ($h:expr) => {
                gated_dm
                    .view()
                    .tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96],
                    >($h)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src.view_mut().tile::<
                            m![HalfBatch / 16],
                            1,
                            m![
                                HalfBatch / 16 = 1 #{!} 2,
                                HalfBatch % 16 / 8,
                                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                                PredInter % 96
                            ],
                        >($h),
                    );
            };
        }

        macro_rules! run_d_q {
            ($h:expr, $q:expr) => {{
                let res_vrf: VrfTensor<f32, Chip, PredCluster, Red, m![HalfBatch % 8, PredHidden % 64]> =
                    device
                        .sub
                        .begin(
                            residual
                                .view()
                                .tile::<
                                    m![HalfBatch / 16],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8,
                                        HalfBatch % 8,
                                        PredHidden % 64
                                    ],
                                >($h)
                                .tile::<
                                    m![HalfBatch % 16 / 8],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8 = 1 # 2,
                                        HalfBatch % 8,
                                        PredHidden % 64
                                    ],
                                >($q),
                        )
                        .fetch::<m![HalfBatch % 8, PredHidden % 64 / 16], m![PredHidden % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                        .to_vrf();
                device
                    .main
                    .begin(
                        x_src
                            .view()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8,
                                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                                    PredInter % 96
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8 = 1 # 2,
                                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                                    PredInter % 96
                                ],
                            >($q),
                    )
                    .fetch::<
                        m![PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96 / 16],
                        m![PredInter % 16],
                    >()
                    .switch::<
                        Sl,
                        m![
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16,
                            HalfBatch % 8
                        ],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 16,
                    })
                    .collect::<
                        m![
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16,
                            HalfBatch % 8
                        ],
                        m![PredInter % 16],
                    >()
                    .contract_outer::<
                        m![
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16,
                            HalfBatch % 8,
                            PredHidden % 64 / 8
                        ],
                        m![PredInter % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 8, PredHidden % 64 / 8]>()
                    .contract_lane::<m![HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<Red, m![HalfBatch % 8, PredHidden % 64 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![HalfBatch % 8, PredHidden % 64 / 4], m![PredHidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                    .vector_widen_concat::<m![HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![PredHidden % 8 # 16]>()
                    .commit_trim::<m![PredHidden % 8]>()
                    .commit_view(
                        out_dm
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8,
                                    PredHidden % 64
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8,
                                    PredHidden % 64
                                ],
                            >($q),
                    );
            }};
        }

        macro_rules! run_d_h {
            ($h:expr) => {{
                let res_vrf: VrfTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64],
                > = device
                    .sub
                    .begin(residual.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8,
                            PredHidden % 64
                        ],
                    >($h))
                    .fetch::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 16],
                        m![PredHidden % 16],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                        m![PredHidden % 8],
                    >()
                    .to_vrf();
                device
                    .main
                    .begin(x_src.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8,
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96
                        ],
                    >($h))
                    .fetch::<
                        m![
                            HalfBatch % 16 / 8,
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16
                        ],
                        m![PredInter % 16],
                    >()
                    .switch::<
                        Sl,
                        m![
                            HalfBatch % 16 / 8,
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16,
                            HalfBatch % 8
                        ],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 16,
                    })
                    .collect::<
                        m![
                            HalfBatch % 16 / 8,
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16,
                            HalfBatch % 8
                        ],
                        m![PredInter % 16],
                    >()
                    .contract_outer::<
                        m![
                            HalfBatch % 16 / 8,
                            PredInter % ({ SixteenthOf<PredInter> }) / 96,
                            PredInter % 96 / 16,
                            HalfBatch % 8,
                            PredHidden % 64 / 8
                        ],
                        m![PredInter % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8]>()
                    .contract_lane::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                        m![PredHidden % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 4],
                        m![PredHidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                    .vector_widen_concat::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64 / 8],
                        m![PredHidden % 8],
                    >()
                    .vector_final()
                    .cast::<bf16, m![PredHidden % 8 # 16]>()
                    .commit_trim::<m![PredHidden % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 #{!} 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8,
                            PredHidden % 64
                        ],
                    >($h));
            }};
        }

        if waves <= 1 {
            copy_d_x_q!(0, 0);
        } else if waves <= 2 {
            copy_d_x_h!(0);
        } else if waves == 3 {
            let g_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                GatedRed,
                m![HalfBatch / 8, HalfBatch % 8, PredInter % 96],
            > = unsafe { gated_dm.view().reshape() };
            let x_src_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, PredInter % ({ SixteenthOf<PredInter> })],
            > = unsafe { x_src.view_mut().reshape() };
            g_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredInter % 96]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, PredInter % ({ SixteenthOf<PredInter> })]>(0),
                );
        } else {
            gated_dm
                .view()
                .to_dm_view(&mut device.tdma, x_src.view_mut());
        }
        drop(gated_dm);

        let next = prefetch(device);

        if waves <= 1 {
            run_d_q!(0, 0);
        } else if waves <= 2 {
            run_d_h!(0);
        } else if waves == 3 {
            let res_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden % 64],
            > = unsafe { residual.view().reshape() };
            let res_vrf: VrfTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64],
            > = device
                .sub
                .begin(res_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredHidden % 64]>(0))
                .fetch::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 16], m![PredHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                .to_vrf();
            let x_src_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, PredInter % ({ SixteenthOf<PredInter> })],
            > = unsafe { x_src.view().reshape() };
            let out_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden % 64],
            > = unsafe { out_dm.view_mut().reshape() };
            device
                .main
                .begin(x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, PredInter % ({ SixteenthOf<PredInter> })]>(0))
                .fetch::<
                    m![HalfBatch / 8 = 3, PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96 / 16],
                    m![PredInter % 16],
                >()
                .switch::<
                    Sl,
                    m![HalfBatch / 8 = 3, PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96 / 16, HalfBatch % 8],
                >(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 16,
                })
                .collect::<
                    m![HalfBatch / 8 = 3, PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96 / 16, HalfBatch % 8],
                    m![PredInter % 16],
                >()
                .contract_outer::<
                    m![
                        HalfBatch / 8 = 3,
                        PredInter % ({ SixteenthOf<PredInter> }) / 96,
                        PredInter % 96 / 16,
                        HalfBatch % 8,
                        PredHidden % 64 / 8
                    ],
                    m![PredInter % 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8]>()
                .contract_lane::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8],
                    m![PredHidden % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 4], m![PredHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                .vector_widen_concat::<m![HalfBatch / 8 = 3, HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![PredHidden % 8 # 16]>()
                .commit_trim::<m![PredHidden % 8]>()
                .commit_view(out_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, PredHidden % 64]>(0));
        } else {
            let res_vrf: VrfTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64
                ],
            > = device
                .sub
                .begin(residual.view())
                .fetch::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 16
                ], m![PredHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredHidden % 8]>()
                .to_vrf();
            device
                .main
                .begin(x_src.view())
                .fetch::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16
                ], m![PredInter % 16]>()
                .switch::<Sl, m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16,
                    HalfBatch % 8
                ]>(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 16,
                })
                .collect::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16,
                    HalfBatch % 8
                ], m![PredInter % 16]>()
                .contract_outer::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredInter % 16], _, _, _>(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ]>()
                .contract_lane::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredHidden % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 4
                ], m![PredHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                .vector_widen_concat::<m![
                    HalfBatch / 16,
                    HalfBatch % 16 / 8,
                    HalfBatch % 8,
                    PredHidden % 64 / 8
                ], m![PredHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![PredHidden % 8 # 16]>()
                .commit_trim::<m![PredHidden % 8]>()
                .commit_view(out_dm.view_mut());
        }

        (out_dm, next)
    }

    fn run_resident_gated<N>(
        device: &mut Device,
        w_dm: &PredResWeightDm<PredInter>,
        gated_dm: GatedDm,
        residual: &PredHidDm,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (PredHidDm, N) {
        let w_trf = Self::load_trf_gated(device, w_dm);
        Self::run_with_trf_gated(device, w_trf, gated_dm, residual, waves, prefetch)
    }

    fn run_staged_gated<N>(
        device: &mut Device,
        w_dm: PredResWeightDm<PredInter>,
        gated_dm: GatedDm,
        residual: &PredHidDm,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (PredHidDm, N) {
        let w_trf = Self::stage_trf_gated(device, w_dm);
        Self::run_with_trf_gated(device, w_trf, gated_dm, residual, waves, prefetch)
    }
}

type PredSwiGluWeightDm = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128],
    m![
        PredInter % 8,
        GateUpSplit,
        PredInter % 96 / 8,
        PredHidden % 128
    ],
>;

type PredSwiGluWeightTrf = TrfTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128],
    m![PredInter % 8],
    m![
        GateUpSplit,
        PredInter % 96 / 8,
        PredHidden % 128 / 16,
        PredHidden % 16
    ],
>;

/// 1-pass pure-BF16 Gate+Up+SwiGLU `[HalfBatch, PredHidden(1024)] -> GatedDm` (`32` blocks of `96`
/// gate + `96` up x `8` input parts of `128`, `Broadcast1(2, 8)`, dynamic waves, `<= 12 KB/slice`
/// peak FP32 accumulator).
#[derive(DeviceSend)]
pub struct PredDenseSwiGlu {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredInter / 96,
            PredHidden / 128,
            PredInter % 8,
            GateUpSplit,
            PredInter % 96 / 8,
            PredHidden % 128
        ],
    >,
}

impl PredDenseSwiGlu {
    fn pack(
        cx: &mut Context<'_>,
        gate_coeff: impl Fn(usize, usize) -> f32,
        up_coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        let mut packed = Vec::with_capacity(2 * PredInter::SIZE * PredHidden::SIZE);
        for b in 0..(PredInter::SIZE / 96) {
            for ch in 0..(PredHidden::SIZE / 128) {
                for lane in 0..8 {
                    for side in 0..2 {
                        for grp in 0..(96 / 8) {
                            let out = b * 96 + grp * 8 + lane;
                            for p in 0..128 {
                                let v = if side == 0 {
                                    gate_coeff(out, ch * 128 + p)
                                } else {
                                    up_coeff(out, ch * 128 + p)
                                };
                                packed.push(bf16::from_f32(v));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        PredInter / 96,
                        PredHidden / 128,
                        PredInter % 8,
                        GateUpSplit,
                        PredInter % 96 / 8,
                        PredHidden % 128
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> PredSwiGluWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }

    fn load_trf(device: &mut Device, w_dm: &PredSwiGluWeightDm) -> PredSwiGluWeightTrf {
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![
                PredInter % 8,
                GateUpSplit,
                PredInter % 96 / 8,
                PredHidden % 128 / 16
            ], m![PredHidden % 16]>()
            .collect::<m![
                PredInter % 8,
                GateUpSplit,
                PredInter % 96 / 8,
                PredHidden % 128 / 16
            ], m![PredHidden % 16]>()
            .to_trf()
    }

    fn stage_trf(device: &mut Device, w_dm: PredSwiGluWeightDm) -> PredSwiGluWeightTrf {
        let w_trf = Self::load_trf(device, &w_dm);
        drop(w_dm);
        w_trf
    }

    fn run_with_trf<N>(
        device: &mut Device,
        w_trf: PredSwiGluWeightTrf,
        input_dm: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (GatedDm, N) {
        type Sl = m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128];
        type SrcSl = m![PredInter / 192, HalfBatch % 2, PredHidden / 128];
        type Red = GatedRed;

        let x_split: DmTensorView<'_, bf16, Chip, PredCluster, NormSlicesSplit, NormPart> =
            unsafe { input_dm.view().reshape() };
        let mut x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8 / 2,
                PredHidden % 128
            ],
        > = DmTensor::new();

        macro_rules! copy_gu_x_q {
            ($h:expr, $q:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h)
                    .slice_tile::<
                        m![HalfBatch % 16 / 8],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8 = 1 # 2,
                            HalfBatch % 8,
                            PredHidden / 128
                        ],
                    >($q)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8 / 2,
                                    PredHidden % 128
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8 / 2,
                                    PredHidden % 128
                                ],
                            >($q),
                    );
            };
        }

        macro_rules! copy_gu_x_h {
            ($h:expr) => {
                x_split
                    .slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h)
                    .to_dm_view(
                        &mut device.tdma,
                        x_src.view_mut().tile::<
                            m![HalfBatch / 16],
                            1,
                            m![
                                HalfBatch / 16 = 1 #{!} 2,
                                HalfBatch % 16 / 8,
                                HalfBatch % 8 / 2,
                                PredHidden % 128
                            ],
                        >($h),
                    );
            };
        }

        if waves <= 1 {
            copy_gu_x_q!(0, 0);
        } else if waves <= 2 {
            copy_gu_x_h!(0);
        } else if waves == 3 {
            let x_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                m![HalfBatch / 8, HalfBatch % 8, PredHidden / 128],
                NormPart,
            > = unsafe { input_dm.view().reshape() };
            let x_src_w4: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, HalfBatch % 8 / 2, PredHidden % 128],
            > = unsafe { x_src.view_mut().reshape() };
            x_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredHidden / 128]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8 / 2, PredHidden % 128]>(0),
                );
        } else {
            x_split.to_dm_view(&mut device.tdma, x_src.view_mut());
        }

        let next = prefetch(device);
        let mut gated_dm: GatedDm = DmTensor::new();

        macro_rules! run_gu_swiglu_q {
            ($h:expr, $q:expr) => {{
                let sum_q: DmTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96],
                > = device
                    .main
                    .begin(
                        x_src
                            .view()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8 / 2,
                                    PredHidden % 128
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 # 2,
                                    HalfBatch % 16 / 8 = 1 # 2,
                                    HalfBatch % 8 / 2,
                                    PredHidden % 128
                                ],
                            >($q),
                    )
                    .fetch::<m![HalfBatch % 8 / 2, PredHidden % 128 / 16], m![PredHidden % 16]>()
                    .switch::<Sl, m![HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 2,
                            slice0: 8,
                        },
                    )
                    .collect::<
                        m![HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2],
                        m![PredHidden % 16],
                    >()
                    .contract_outer::<
                        m![
                            HalfBatch % 8 / 2,
                            PredHidden % 128 / 16,
                            HalfBatch % 2,
                            GateUpSplit,
                            PredInter % 96 / 8
                        ],
                        m![PredHidden % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<
                        m![HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8],
                    >()
                    .contract_lane::<
                        m![HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8],
                        m![PredInter % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit();
                let sum_flat: DmTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 8, GateUpSplit, PredInter % 96],
                > = unsafe { sum_q.reshape() };
                let up_vrf: VrfTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 8, PredInter % 96],
                > = device
                    .sub
                    .begin(
                        sum_flat.view().tile::<
                            m![GateUpSplit],
                            1,
                            m![HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                        >(1),
                    )
                    .fetch::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .collect::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(
                        sum_flat.view().tile::<
                            m![GateUpSplit],
                            1,
                            m![HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                        >(0),
                    )
                    .fetch::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .collect::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![HalfBatch % 8, PredInter % 96 / 4], m![PredInter % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .vector_final()
                    .cast::<bf16, m![PredInter % 8 # 16]>()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit_view(
                        gated_dm
                            .view_mut()
                            .tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8,
                                    PredInter % 96
                                ],
                            >($h)
                            .tile::<
                                m![HalfBatch % 16 / 8],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8 = 1 #{!} 2,
                                    HalfBatch % 8,
                                    PredInter % 96
                                ],
                            >($q),
                    );
            }};
        }

        macro_rules! run_gu_swiglu_h {
            ($h:expr) => {{
                let sum_h: DmTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![
                        HalfBatch % 16 / 8,
                        HalfBatch % 8 / 2,
                        HalfBatch % 2,
                        GateUpSplit,
                        PredInter % 96
                    ],
                > = device
                    .main
                    .begin(x_src.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 # 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 2,
                            PredHidden % 128
                        ],
                    >($h))
                    .fetch::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 2, PredHidden % 128 / 16],
                        m![PredHidden % 16],
                    >()
                    .switch::<
                        Sl,
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 2,
                        slice0: 8,
                    })
                    .collect::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2],
                        m![PredHidden % 16],
                    >()
                    .contract_outer::<
                        m![
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 2,
                            PredHidden % 128 / 16,
                            HalfBatch % 2,
                            GateUpSplit,
                            PredInter % 96 / 8
                        ],
                        m![PredHidden % 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<
                        m![
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 2,
                            HalfBatch % 2,
                            GateUpSplit,
                            PredInter % 96 / 8
                        ],
                    >()
                    .contract_lane::<
                        m![
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 2,
                            HalfBatch % 2,
                            GateUpSplit,
                            PredInter % 96 / 8
                        ],
                        m![PredInter % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![
                            HalfBatch % 16 / 8,
                            HalfBatch % 8 / 2,
                            HalfBatch % 2,
                            GateUpSplit,
                            PredInter % 96 / 8
                        ],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit();
                let sum_flat: DmTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 16 / 8, HalfBatch % 8, GateUpSplit, PredInter % 96],
                > = unsafe { sum_h.reshape() };
                let up_vrf: VrfTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96],
                > = device
                    .sub
                    .begin(sum_flat.view().tile::<
                        m![GateUpSplit],
                        1,
                        m![HalfBatch % 16 / 8, HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                    >(1))
                    .fetch::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96 / 8],
                        m![PredInter % 8],
                    >()
                    .collect::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96 / 8],
                        m![PredInter % 8],
                    >()
                    .to_vrf();
                device
                    .main
                    .begin(sum_flat.view().tile::<
                        m![GateUpSplit],
                        1,
                        m![HalfBatch % 16 / 8, HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                    >(0))
                    .fetch::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96 / 8],
                        m![PredInter % 8],
                    >()
                    .collect::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96 / 8],
                        m![PredInter % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96 / 4],
                        m![PredInter % 4],
                    >()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<
                        m![HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96 / 8],
                        m![PredInter % 8],
                    >()
                    .vector_final()
                    .cast::<bf16, m![PredInter % 8 # 16]>()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit_view(gated_dm.view_mut().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![
                            HalfBatch / 16 = 1 #{!} 2,
                            HalfBatch % 16 / 8,
                            HalfBatch % 8,
                            PredInter % 96
                        ],
                    >($h));
            }};
        }

        if waves <= 1 {
            run_gu_swiglu_q!(0, 0);
        } else if waves <= 2 {
            run_gu_swiglu_h!(0);
        } else if waves == 3 {
            let x_src_w4: DmTensorView<
                '_,
                bf16,
                Chip,
                PredCluster,
                SrcSl,
                m![HalfBatch / 8, HalfBatch % 8 / 2, PredHidden % 128],
            > = unsafe { x_src.view().reshape() };
            let mut sum_all: DmTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![
                    HalfBatch / 8,
                    HalfBatch % 8 / 2,
                    HalfBatch % 2,
                    GateUpSplit,
                    PredInter % 96
                ],
            > = DmTensor::new();
            device
                .main
                .begin(x_src_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8 / 2, PredHidden % 128]>(0))
                .fetch::<m![HalfBatch / 8 = 3, HalfBatch % 8 / 2, PredHidden % 128 / 16], m![PredHidden % 16]>()
                .switch::<Sl, m![HalfBatch / 8 = 3, HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 2,
                        slice0: 8,
                    },
                )
                .collect::<m![HalfBatch / 8 = 3, HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2], m![PredHidden % 16]>()
                .contract_outer::<
                    m![
                        HalfBatch / 8 = 3,
                        HalfBatch % 8 / 2,
                        PredHidden % 128 / 16,
                        HalfBatch % 2,
                        GateUpSplit,
                        PredInter % 96 / 8
                    ],
                    m![PredHidden % 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8],
                >()
                .contract_lane::<
                    m![HalfBatch / 8 = 3, HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8],
                    m![PredInter % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![HalfBatch / 8 = 3, HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![PredInter % 8]>()
                .commit_view(sum_all.view_mut().tile::<
                    m![HalfBatch / 8],
                    3,
                    m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96],
                >(0));
            let sum_flat: DmTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch / 8, HalfBatch % 8, GateUpSplit, PredInter % 96],
            > = unsafe { sum_all.reshape() };
            // First 2 waves (16 rows, 6 KB `up_vrf`), then 3rd wave (8 rows, 3 KB `up_vrf`).
            {
                let gated_w4: DmTensorViewMut<
                    '_,
                    bf16,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch / 8, HalfBatch % 8, PredInter % 96],
                > = unsafe { gated_dm.view_mut().reshape() };
                let s01 = sum_flat.view().tile::<
                    m![HalfBatch / 8],
                    2,
                    m![HalfBatch / 8 = 2 # 4, HalfBatch % 8, GateUpSplit, PredInter % 96],
                >(0);
                let up_vrf: VrfTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96],
                > = device
                    .sub
                    .begin(s01.tile::<
                        m![GateUpSplit],
                        1,
                        m![HalfBatch / 8 = 2 # 4, HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                    >(1))
                    .fetch::<m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .collect::<m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(s01.tile::<
                        m![GateUpSplit],
                        1,
                        m![HalfBatch / 8 = 2 # 4, HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                    >(0))
                    .fetch::<m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .collect::<m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96 / 4], m![PredInter % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![HalfBatch / 8 = 2, HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .vector_final()
                    .cast::<bf16, m![PredInter % 8 # 16]>()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit_view(gated_w4.tile::<m![HalfBatch / 8], 2, m![HalfBatch / 8 = 2 #{!} 4, HalfBatch % 8, PredInter % 96]>(0));
            }
            {
                let gated_w4: DmTensorViewMut<
                    '_,
                    bf16,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch / 8, HalfBatch % 8, PredInter % 96],
                > = unsafe { gated_dm.view_mut().reshape() };
                let s2 = sum_flat.view().tile::<
                    m![HalfBatch / 8],
                    1,
                    m![HalfBatch / 8 = 1 # 4, HalfBatch % 8, GateUpSplit, PredInter % 96],
                >(2);
                let up_vrf: VrfTensor<
                    f32,
                    Chip,
                    PredCluster,
                    Red,
                    m![HalfBatch % 8, PredInter % 96],
                > = device
                    .sub
                    .begin(s2.tile::<
                        m![GateUpSplit],
                        1,
                        m![HalfBatch / 8 = 1 # 4, HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                    >(1))
                    .fetch::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .collect::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(s2.tile::<
                        m![GateUpSplit],
                        1,
                        m![HalfBatch / 8 = 1 # 4, HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96],
                    >(0))
                    .fetch::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .collect::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![HalfBatch % 8, PredInter % 96 / 4], m![PredInter % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>()
                    .vector_final()
                    .cast::<bf16, m![PredInter % 8 # 16]>()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit_view(gated_w4.tile::<m![HalfBatch / 8], 1, m![HalfBatch / 8 = 1 #{!} 4, HalfBatch % 8, PredInter % 96]>(2));
            }
        } else {
            run_gu_swiglu_h!(0);
            run_gu_swiglu_h!(1);
        }

        (gated_dm, next)
    }
}

struct ResidentPredLayer {
    qkv_w: PredQkvWeightDm,
    o_w: PredResWeightDm<PredQueries>,
    gu_w: PredSwiGluWeightDm,
    down_w: PredResWeightDm<PredInter>,
}

/// One transformer layer of the 5-layer pure-BF16 code predictor.
#[derive(DeviceSend)]
pub struct FastPredLayer {
    pub input_layernorm: PredNorm,
    pub qkv_proj: PredDenseQkv,
    pub qk_norm_w: HbmTensor<bf16, Chip, m![QkvHeads3, Head]>,
    pub o_proj: PredDenseResidual<PredQueries>,
    pub post_attention_layernorm: PredNorm,
    pub gate_up_proj: PredDenseSwiGlu,
    pub down_proj: PredDenseResidual<PredInter>,
}

/// Persistent dense KV cache for the 5 predictor layers (`5 * 2 * 32 * 8 * 16 * 128 * 2 B = 10 MB`),
/// kept on-chip in DM during execution (`40 KB/slice`).
#[derive(DeviceSend)]
pub struct PredKvPe4 {
    pub k: Slice<HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, Seq16, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, Seq16, Head]>>,
}

impl PredKvPe4 {
    /// Allocates and zero-initializes the 5-layer dense KV cache so unpopulated future slots
    /// (`t > step`) never hold uninitialized HBM bytes (such as NaN) during masked attention.
    pub async fn alloc(device: &mut Device) -> Result<Self, furiosa_opt_std::Error> {
        let zeros = HostTensor::<bf16, m![HalfBatch, PredKvHeads, Seq16, Head]>::from_vec(vec![
            bf16::from_f32(0.0);
            HalfBatch::SIZE * PredKvHeads::SIZE * Seq16::SIZE * Head::SIZE
        ]);
        let mut ks = Vec::with_capacity(PredLayers::SIZE);
        let mut vs = Vec::with_capacity(PredLayers::SIZE);
        for _ in 0..PredLayers::SIZE {
            ks.push(zeros.to_hbm(&mut device.pdma).await?);
            vs.push(zeros.to_hbm(&mut device.pdma).await?);
        }
        Ok(Self {
            k: Slice::from(ks),
            v: Slice::from(vs),
        })
    }
}

/// Complete single-launch pure-BF16 code predictor weights and precomputed tables.
#[derive(DeviceSend)]
pub struct FastPredictorPe4 {
    pub small_to_mtp_projection: SingleLinear1024Pe4<Text>,
    pub layers: [FastPredLayer; PredLayers::SIZE],
    pub norm: PredNorm,
    pub lm_heads: Slice<PredLmHeadWeight>,
    pub rope_low_all: HbmTensor<bf16, Chip, m![Seq16, OutputHalf, HalfHead]>,
    pub rope_high_all: HbmTensor<bf16, Chip, m![Seq16, OutputHalf, HalfHead]>,
    pub causal_masks_all: HbmTensor<bf16, Chip, m![MaskStep, Seq16]>,
    pub ranks: HbmTensor<i32, Chip, m![Codebook]>,
    pub gumbel_salts: HbmTensor<i32, Chip, m![Codebook]>,
    /// 4 KB zero `[Seq16, Head]` template used to zero-init DM-resident `k_dm_layers` / `v_dm_layers`
    /// so unpopulated future slots (`t > step`) never hold uninitialized DM bytes (such as NaN).
    pub zero_kv: HbmTensor<bf16, Chip, m![Seq16, Head]>,
}

fn load_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<FastPredLayer, LoadError> {
    let p = format!("model.layers.{idx}");
    let input_layernorm = cx.field("input_layernorm", &format!("{p}.input_layernorm"), |cx| {
        PredNorm::load(cx, from)
    })?;
    let q = cx.field("q_proj", &format!("{p}.self_attn.q_proj.weight"), |cx| {
        from.host::<bf16, m![PredQueries, PredHidden], m![PredQueries, PredHidden]>(cx)
    })?;
    let k = cx.field("k_proj", &format!("{p}.self_attn.k_proj.weight"), |cx| {
        from.host::<bf16, m![PredKvWidth, PredHidden], m![PredKvWidth, PredHidden]>(cx)
    })?;
    let v = cx.field("v_proj", &format!("{p}.self_attn.v_proj.weight"), |cx| {
        from.host::<bf16, m![PredKvWidth, PredHidden], m![PredKvWidth, PredHidden]>(cx)
    })?;
    let q_vec = q.into_vec();
    let k_vec = k.into_vec();
    let v_vec = v.into_vec();
    let qkv_proj = PredDenseQkv::pack(cx, |out, inp| {
        let b = out / Head::SIZE;
        let d = out % Head::SIZE;
        let kv_head = b / 4;
        let slot = b % 4;
        if slot < 2 {
            q_vec[((kv_head * 2 + slot) * Head::SIZE + d) * PredHidden::SIZE + inp].to_f32()
        } else if slot == 2 {
            k_vec[(kv_head * Head::SIZE + d) * PredHidden::SIZE + inp].to_f32()
        } else {
            v_vec[(kv_head * Head::SIZE + d) * PredHidden::SIZE + inp].to_f32()
        }
    })?;

    let o_w = cx
        .field("o_proj", &format!("{p}.self_attn.o_proj.weight"), |cx| {
            from.host::<bf16, m![PredHidden, PredQueries], m![PredHidden, PredQueries]>(cx)
        })?
        .into_vec();
    let o_proj = PredDenseResidual::<PredQueries>::pack(cx, |out, inp| {
        o_w[out * PredQueries::SIZE + inp].to_f32()
    })?;

    let post_attention_layernorm = cx.field(
        "post_attention_layernorm",
        &format!("{p}.post_attention_layernorm"),
        |cx| PredNorm::load(cx, from),
    )?;

    let g_vec = cx
        .field("gate_proj", &format!("{p}.mlp.gate_proj.weight"), |cx| {
            from.host::<bf16, m![PredInter, PredHidden], m![PredInter, PredHidden]>(cx)
        })?
        .into_vec();
    let u_vec = cx
        .field("up_proj", &format!("{p}.mlp.up_proj.weight"), |cx| {
            from.host::<bf16, m![PredInter, PredHidden], m![PredInter, PredHidden]>(cx)
        })?
        .into_vec();
    let gate_up_proj = PredDenseSwiGlu::pack(
        cx,
        |out, inp| g_vec[out * PredHidden::SIZE + inp].to_f32(),
        |out, inp| u_vec[out * PredHidden::SIZE + inp].to_f32(),
    )?;

    let d_vec = cx
        .field("down_proj", &format!("{p}.mlp.down_proj.weight"), |cx| {
            from.host::<bf16, m![PredHidden, PredInter], m![PredHidden, PredInter]>(cx)
        })?
        .into_vec();
    let down_proj = PredDenseResidual::<PredInter>::pack(cx, |out, inp| {
        d_vec[out * PredInter::SIZE + inp].to_f32()
    })?;

    let q_norm_vec = cx
        .field("q_norm_w", &format!("{p}.self_attn.q_norm.weight"), |cx| {
            from.host::<bf16, m![Head], m![Head]>(cx)
        })?
        .into_vec();
    let k_norm_vec = cx
        .field("k_norm_w", &format!("{p}.self_attn.k_norm.weight"), |cx| {
            from.host::<bf16, m![Head], m![Head]>(cx)
        })?
        .into_vec();
    let mut qk_norm_vec = Vec::with_capacity(QkvHeads3::SIZE * Head::SIZE);
    qk_norm_vec.extend_from_slice(&q_norm_vec);
    qk_norm_vec.extend_from_slice(&q_norm_vec);
    qk_norm_vec.extend_from_slice(&k_norm_vec);

    Ok(FastPredLayer {
        input_layernorm,
        qkv_proj,
        qk_norm_w: HbmTensor::load(
            cx,
            HostTensor::<bf16, m![QkvHeads3, Head]>::from_vec(qk_norm_vec),
        )?,
        o_proj,
        post_attention_layernorm,
        gate_up_proj,
        down_proj,
    })
}

impl<'a> Load<&'a Checkpoint> for FastPredictorPe4 {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            for unread in [
                "model.layers",
                "model.norm",
                "model.text_embedding",
                "model.codec_embedding",
                "codec_head",
                "text_projection",
            ] {
                cx.ignore(unread);
            }
            cx.config("talker_config", |cx| {
                cx.config("code_predictor_config", |cx| {
                    cx.field("", "code_predictor", |cx| {
                        cx.ignore("model.codec_embedding");
                        let mtp_w = cx
                            .field(
                                "small_to_mtp_projection.weight",
                                "small_to_mtp_projection.weight",
                                |cx| {
                                    from.host::<bf16, m![PredHidden, Text], m![PredHidden, Text]>(
                                        cx,
                                    )
                                },
                            )?
                            .into_vec();
                        let mtp_b = cx
                            .field(
                                "small_to_mtp_projection.bias",
                                "small_to_mtp_projection.bias",
                                |cx| from.host::<f32, m![PredHidden], m![PredHidden]>(cx),
                            )?
                            .into_vec();
                        let small_to_mtp_projection = SingleLinear1024Pe4::<Text>::pack(
                            cx,
                            |out, inp| mtp_w[out * Text::SIZE + inp].to_f32(),
                            |out| mtp_b[out],
                        )?;

                        let mut layers = Vec::with_capacity(PredLayers::SIZE);
                        for l in 0..PredLayers::SIZE {
                            layers.push(load_layer(cx, from, l)?);
                        }
                        let norm = cx.field("norm", "model.norm", |cx| PredNorm::load(cx, from))?;

                        let mut lm_heads = Vec::with_capacity(GROUPS);
                        for g in 0..GROUPS {
                            let name = format!("lm_head.{g}.weight");
                            let w = cx
                                .field(&name, &name, |cx| {
                                    from.host::<
                                        bf16,
                                        m![Codebook, PredHidden],
                                        m![Codebook, PredHidden],
                                    >(cx)
                                })?
                                .into_vec();
                            lm_heads.push(PredDenseLmHead::pack(cx, |out, inp| {
                                w[out * PredHidden::SIZE + inp].to_f32()
                            })?);
                        }

                        let mut low_all =
                            Vec::with_capacity(Seq16::SIZE * OutputHalf::SIZE * HalfHead::SIZE);
                        let mut high_all =
                            Vec::with_capacity(Seq16::SIZE * OutputHalf::SIZE * HalfHead::SIZE);
                        for pos in 0..Seq16::SIZE {
                            let mut cos_row = [bf16::from_f32(0.0); HalfHead::SIZE];
                            let mut sin_row = [bf16::from_f32(0.0); HalfHead::SIZE];
                            let mut neg_sin_row = [bf16::from_f32(0.0); HalfHead::SIZE];
                            for i in 0..HalfHead::SIZE {
                                let freq = ROPE_THETA.powf(-2.0 * (i as f64) / (Head::SIZE as f64));
                                let angle = (pos as f64) * freq;
                                let c = angle.cos() as f32;
                                let s = angle.sin() as f32;
                                cos_row[i] = bf16::from_f32(c);
                                sin_row[i] = bf16::from_f32(s);
                                neg_sin_row[i] = bf16::from_f32(-s);
                            }
                            // `low = [cos, sin]`, `high = [-sin, cos]` for single-pass SplitHalf RoPE.
                            low_all.extend_from_slice(&cos_row);
                            low_all.extend_from_slice(&sin_row);
                            high_all.extend_from_slice(&neg_sin_row);
                            high_all.extend_from_slice(&cos_row);
                        }
                        let rope_low_all = HbmTensor::load(
                            cx,
                            HostTensor::<bf16, m![Seq16, OutputHalf, HalfHead]>::from_vec(low_all),
                        )?;
                        let rope_high_all = HbmTensor::load(
                            cx,
                            HostTensor::<bf16, m![Seq16, OutputHalf, HalfHead]>::from_vec(high_all),
                        )?;

                        let mut masks_all = Vec::with_capacity(Seq16::SIZE * Seq16::SIZE);
                        for pos in 0..Seq16::SIZE {
                            for t in 0..Seq16::SIZE {
                                masks_all.push(bf16::from_f32(if t <= pos {
                                    0.0
                                } else {
                                    MASKED_ATTN
                                }));
                            }
                        }
                        let causal_masks_all = HbmTensor::load(
                            cx,
                            HostTensor::<bf16, m![MaskStep, Seq16]>::from_vec(masks_all),
                        )?;

                        let ranks = HbmTensor::load(
                            cx,
                            HostTensor::<i32, m![Codebook]>::from_vec(
                                (0..Codebook::SIZE)
                                    .map(|i| (Codebook::SIZE - 1 - i) as i32)
                                    .collect::<Vec<_>>(),
                            ),
                        )?;

                        let mut salt_state: u64 = 0x9e37_79b9_7f4a_7c15;
                        let mut salts_vec = Vec::with_capacity(Codebook::SIZE);
                        for _ in 0..Codebook::SIZE {
                            salt_state = salt_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                            let mut z = salt_state;
                            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                            z ^= z >> 31;
                            salts_vec.push((z & 0xffff_ffff) as u32 as i32);
                        }
                        let gumbel_salts = HbmTensor::load(
                            cx,
                            HostTensor::<i32, m![Codebook]>::from_vec(salts_vec),
                        )?;
                        let zero_kv = HbmTensor::load(
                            cx,
                            HostTensor::<bf16, m![Seq16, Head]>::from_vec(vec![
                                bf16::from_f32(0.0);
                                Seq16::SIZE
                                    * Head::SIZE
                            ]),
                        )?;

                        let layers: [FastPredLayer; PredLayers::SIZE] = layers
                            .try_into()
                            .unwrap_or_else(|_| unreachable!("5 predictor layers"));
                        Ok(Self {
                            small_to_mtp_projection,
                            layers,
                            norm,
                            lm_heads: Slice::from(lm_heads),
                            rope_low_all,
                            rope_high_all,
                            causal_masks_all,
                            ranks,
                            gumbel_salts,
                            zero_kv,
                        })
                    })
                })
            })
        })
    }
}

// ============================================================================
// Device Ops for FastPredictor
// ============================================================================

type NormLanes = Lanes<
    m![PredHidden % 128 / 8],
    m![PredHidden % 8],
    m![PredHidden % 128 / 8, PredHidden % 8 / 4 % 2],
    m![PredHidden % 4],
>;

fn hid_to_norm_dm(
    device: &mut Device,
    input: &PredHidDm,
    waves: usize,
) -> DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart> {
    let mut x_split: DmTensor<bf16, Chip, NormCluster, NormSlicesSplit, NormPart> = DmTensor::new();
    macro_rules! copy_q {
        ($h:expr, $q:expr) => {
            input
                .view()
                .tile::<
                    m![HalfBatch / 16],
                    1,
                    m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64],
                >($h)
                .tile::<
                    m![HalfBatch % 16 / 8],
                    1,
                    m![
                        HalfBatch / 16 = 1 # 2,
                        HalfBatch % 16 / 8 = 1 # 2,
                        HalfBatch % 8,
                        PredHidden % 64
                    ],
                >($q)
                .to_dm_view(
                    &mut device.tdma,
                    x_split
                        .view_mut()
                        .slice_tile::<
                            m![HalfBatch / 16],
                            1,
                            m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                        >($h)
                        .slice_tile::<
                            m![HalfBatch % 16 / 8],
                            1,
                            m![
                                HalfBatch / 16 = 1 #{!} 2,
                                HalfBatch % 16 / 8 = 1 #{!} 2,
                                HalfBatch % 8,
                                PredHidden / 128
                            ],
                        >($q),
                );
        };
    }
    macro_rules! copy_h {
        ($h:expr) => {
            input
                .view()
                .tile::<
                    m![HalfBatch / 16],
                    1,
                    m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden % 64],
                >($h)
                .to_dm_view(
                    &mut device.tdma,
                    x_split.view_mut().slice_tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, HalfBatch % 8, PredHidden / 128],
                    >($h),
                );
        };
    }

    if waves <= 1 {
        copy_q!(0, 0);
    } else if waves <= 2 {
        copy_h!(0);
    } else if waves == 3 {
        let in_w4: DmTensorView<
            '_,
            bf16,
            Chip,
            PredCluster,
            PredHidRed,
            m![HalfBatch / 8, HalfBatch % 8, PredHidden % 64],
        > = unsafe { input.view().reshape() };
        let xs_w4: DmTensorViewMut<
            '_,
            bf16,
            Chip,
            NormCluster,
            m![HalfBatch / 8, HalfBatch % 8, PredHidden / 128],
            NormPart,
        > = unsafe { x_split.view_mut().reshape() };
        in_w4
            .tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, PredHidden % 64]>(0)
            .to_dm_view(
                &mut device.tdma,
                xs_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, PredHidden / 128]>(0),
            );
    } else {
        input
            .view()
            .to_dm_view(&mut device.tdma, x_split.view_mut());
    }
    unsafe { x_split.reshape() }
}

/// 256/256-slice DM-resident per-row RmsNorm over `[HalfBatch=32, PredHidden=1024]`,
/// bit-exact with trunk `rms_norm_64` and zero HBM activation traffic.
fn rms_norm_64_dm_with_sub<R>(
    device: &mut Device,
    input: &PredHidDm,
    w_dm: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
    waves: usize,
    on_sub_free: impl FnOnce(&mut Device) -> R,
) -> (DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>, R) {
    let x_dm = hid_to_norm_dm(device, input, waves);
    let mean: DmTensor<f32, Chip, NormCluster, m![HalfBatch, NormGroups], m![1 # 8]> =
        Squares::<NormLanes, PredHidden, m![1], m![PredHidden / 128], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_inter_slice_reduce::<m![HalfBatch, NormGroups], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: Every slice of a row holds the same reduced row mean square.
    let mean: DmTensor<f32, Chip, NormCluster, NormSlices, m![1 # 8]> = unsafe { mean.reshape() };
    let inv: VrfTensor<f32, Chip, NormCluster, NormSlices, m![1 # 8]> =
        Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    let w_vrf: VrfTensor<f32, Chip, NormCluster, NormSlices, NormPart> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![PredHidden % 128 / 16], m![PredHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![PredHidden % 128 / 8], m![PredHidden % 8]>()
        .to_vrf();
    let sub_out = on_sub_free(device);
    let normed = Scale::<NormLanes>::of(&mut device.main, x_dm.view(), &inv, &w_vrf).commit();
    (normed, sub_out)
}

/// Step-0 (`pos = 0`, where `cos = 1, sin = 0`, so RoPE is exact identity) per-head RmsNorm
/// committing directly into `k_slot[0]` (`0` RoPE passes, `0` `write_head_view_to_slot` passes).
fn head_norm_only_to_slot<X: M, W: M>(
    device: &mut Device,
    x_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, X>,
    w_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, W>,
    k_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
) {
    type HeadNormLanes1 = Lanes<
        m![1, Head / 8],
        m![Head % 8],
        m![1, Head / 4],
        m![Head % 4],
        m![1, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![1, 1 # 8]> =
        Squares::<HeadNormLanes1, Head, m![1], m![1], EPSILON>::of(&mut device.main, x_dm.clone())
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![1, 1 # 8]> =
        Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();
    let w_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![1, Head]> = device
        .sub
        .begin(w_dm)
        .fetch::<m![1, Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![1, Head / 8], m![Head % 8]>()
        .to_vrf();
    Scale::<HeadNormLanes1>::of(&mut device.main, x_dm, &inv_rms_vrf, &w_vrf).commit_view(
        k_slot
            .view_mut()
            .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(0),
    );
}

/// Fused 3-head (`Q0, Q1, K`, dropping wasted `V` head) per-head RmsNorm + single-pass SplitHalf
/// RoPE via `begin_interleaved::<OutputHalf>` + `vector_intra_slice_unzip::<TwoHalves>` (`100%`
/// bit-exact with 3-pass SplitHalf RoPE, `1 main + 2 sub` instead of `3 main + 4 sub`, zero TDMA).
fn head_norm_rope_3_dm(
    device: &mut Device,
    x_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3 # 4, Head]>,
    w_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]>,
    low_dm: DmTensorView<
        '_,
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![Seq16 = 1 # 16, OutputHalf, HalfHead],
    >,
    high_dm: DmTensorView<
        '_,
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![Seq16 = 1 # 16, OutputHalf, HalfHead],
    >,
) -> DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]> {
    type HeadNormLanes3 = Lanes<
        m![QkvHeads3, Head / 8],
        m![Head % 8],
        m![QkvHeads3, Head / 4],
        m![Head % 4],
        m![QkvHeads3, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![QkvHeads3, 1 # 8]> =
        Squares::<HeadNormLanes3, Head, m![QkvHeads3], m![1], EPSILON>::of(
            &mut device.main,
            x_dm.clone(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![QkvHeads3, 1 # 8]> =
        Root::<m![QkvHeads3], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
            .to_vrf();

    let w_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]> = device
        .sub
        .begin(w_dm)
        .fetch::<m![QkvHeads3, Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![QkvHeads3, Head / 8], m![Head % 8]>()
        .to_vrf();

    let xn_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]> =
        Scale::<HeadNormLanes3>::of(&mut device.main, x_dm, &inv_rms_vrf, &w_vrf).commit();
    drop(inv_rms_vrf);
    drop(w_vrf);

    // SAFETY: `Head == TwoHalves * HalfHead` (128 == 2 * 64).
    let xn_halves: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![QkvHeads3, TwoHalves, HalfHead],
    > = unsafe { xn_dm.reshape() };

    let low_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![OutputHalf, HalfHead]> = device
        .sub
        .begin(low_dm)
        .fetch::<m![OutputHalf, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![OutputHalf, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();
    let high_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![OutputHalf, HalfHead]> = device
        .sub
        .begin(high_dm)
        .fetch::<m![OutputHalf, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![OutputHalf, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let out_halves: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![QkvHeads3, OutputHalf, HalfHead],
    > = device
        .main
        .begin_interleaved::<OutputHalf, _, _, _, _, _>(xn_halves.view(), xn_halves.view())
        .fetch::<m![QkvHeads3, OutputHalf, TwoHalves, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![QkvHeads3, OutputHalf, TwoHalves, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<TwoHalves, m![QkvHeads3, OutputHalf, HalfHead / 8]>()
        .vector_narrow_split::<m![QkvHeads3, OutputHalf, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &low_vrf, ())
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &high_vrf)
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![QkvHeads3, OutputHalf, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .cast::<bf16, m![HalfHead % 8 # 16]>()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();

    // SAFETY: `OutputHalf * HalfHead == Head`.
    unsafe { out_halves.reshape() }
}

/// Direct per-(batch, kv_head) attention over DM-resident `[Seq16, Head]` cached keys/values
/// (zero HBM KV traffic, `40 KB/slice` across all 5 layers), returning DM-resident
/// `[PredGroups # 8, Head]` directly via Pass-5 BF16 Commit-Sequencer time-transpose (`5` main
/// dispatches instead of `6`, direct `row_max` VE->VRF store, and `on_sub_free` callback to
/// overlap `o_proj` `StoTrf` with Pass 5).
fn pred_attend_dm_with_sub<R>(
    device: &mut Device,
    q_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![PredGroups # 3, Head]>,
    k_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
    v_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
    mask_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![MaskStep = 1 # 16, Seq16]>,
    on_sub_free: impl FnOnce(&mut Device) -> R,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups # 8, Head]>,
    R,
) {
    let k_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![Seq16 % 8],
        m![Seq16 / 8, Head / 16, Head % 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![Seq16 % 8, Seq16 / 8, Head / 16], m![Head % 16]>()
        .collect::<m![Seq16 % 8, Seq16 / 8, Head / 16], m![Head % 16]>()
        .to_trf();

    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![Seq16]> = device
        .sub
        .begin(mask_dm)
        .fetch::<m![Seq16 / 16], m![Seq16 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Seq16 / 8], m![Seq16 % 8]>()
        .to_vrf();

    const ATTN_SCALE: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)
    let scores: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, Seq16]> = device
        .main
        .begin(q_dm)
        .fetch::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16]>()
        .collect::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16]>()
        .contract_outer::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![PredGroups, Seq16 / 8]>()
        .contract_lane::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PredGroups, Seq16 / 8, Seq16 % 8 / 4], m![Seq16 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .vector_final()
        .commit_trim::<m![Seq16 % 8]>()
        .commit();
    drop(k_trf);
    drop(mask_vrf);

    let row_max: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .collect::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PredGroups, Seq16 / 4], m![Seq16 % 4]>()
        .vector_intra_slice_reduce::<Seq16, m![PredGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let probs: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups, Seq16]> = device
        .main
        .begin(scores.view())
        .fetch::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .collect::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PredGroups, Seq16 / 4], m![Seq16 % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &row_max)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .vector_final()
        .cast::<bf16, m![Seq16 % 8 # 16]>()
        .commit_trim::<m![Seq16 % 8]>()
        .commit();
    drop(row_max);

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![PredGroups # 8],
        m![Seq16 / 16, Seq16 % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![PredGroups # 8, Seq16 / 16], m![Seq16 % 16]>()
        .collect::<m![PredGroups # 8, Seq16 / 16], m![Seq16 % 16]>()
        .to_trf();

    let mass_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![PredGroups, Seq16 / 16], m![Seq16 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PredGroups, Seq16 / 4], m![Seq16 % 4]>()
        .vector_intra_slice_reduce::<Seq16, m![PredGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups # 8, 1 # 8]> = device
        .sub
        .begin(mass_dm.view())
        .fetch::<m![PredGroups # 8], m![1 # 8]>()
        .collect::<m![PredGroups # 8], m![1 # 8]>()
        .to_vrf();
    let sub_out = on_sub_free(device);

    // Direct Pass-5 BF16 Commit-Sequencer time-transpose `[Head / 32, PredGroups # 8, Head % 32 / 8]`
    // -> `[PredGroups # 8, Head]`, eliminating Pass 6 completely (`-75` main dispatches/launch).
    let out: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups # 8, Head]> = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Head / 32, Seq16], m![Head % 32]>()
        .collect::<m![Head / 32, Seq16, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, Seq16], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, PredGroups # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 32, PredGroups # 8, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_div(&mass)
        .vector_widen_concat::<m![Head / 32, PredGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();

    (out, sub_out)
}

type SampleCluster = m![1];
type SampleSlices = m![HalfBatch # 256];
type SampleSlices256 = m![HalfBatch, Codebook / 256];
type SampleSlices256Split = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    Codebook / 256
];
type SamplePart256 = m![Codebook % 256];
type SampleRedAll = m![HalfBatch, NormGroups];
type SampleRedOne = m![HalfBatch, 1 # 8];

/// Writes a single DM-resident `[Head]` view into `slot[step]` via `device.main` (`commit_view`),
/// keeping `device.tdma` 100% free to overlap `gate_up` weight DMA with K/Q RoPE and attention.
fn write_head_view_to_slot(
    device: &mut Device,
    src: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3 = 1 # 3, Head]>,
    slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
    step: usize,
) {
    device
        .main
        .begin(src)
        .fetch::<m![Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(
            slot.view_mut()
                .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(step),
        );
}

/// 256/256-slice parallel greedy (`k_steps == 1`) or exact Top-K (`k_steps > 1, apply_top_p == 0`)
/// Gumbel-Max sampler (`32 rows x 8 slices/row = 256 slices`, `256` elements/slice), using hoisted
/// DM-resident `ranks`, `salts`, `k_steps`, and `inv_temp` with ZERO TDMA operations inside.
#[allow(clippy::too_many_arguments)]
fn sample_topk50_256(
    device: &mut Device,
    logits_dm: &DmTensor<bf16, Chip, SampleCluster, SampleSlices256, SamplePart256>,
    u_dm: DmTensorView<
        '_,
        i32,
        Chip,
        SampleCluster,
        SampleSlices256,
        m![Steps15 = 1 # 15, Codebook % 8],
    >,
    k_steps_val: usize,
    k_dm: &DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]>,
    inv_t_dm: &DmTensor<f32, Chip, SampleCluster, SampleSlices256, m![1 # 8]>,
    ranks_dm: &DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256>,
    salts_dm: &DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256>,
) -> DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> {
    use BitReq::{Ignore, One, Zero};

    let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);

    let ranks_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
        .sub
        .begin(ranks_dm.view())
        .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
        .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
        .to_vrf();
    let keys: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
        .main
        .begin(logits_dm.view())
        .fetch::<m![Codebook % 256 / 16], m![Codebook % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_0000))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
        .vector_fxp(FxpBinaryOp::ArithRightShift, 4)
        .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
        .vector_final()
        .commit_trim::<m![Codebook % 8]>()
        .commit();

    let picked_key: DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> = if k_steps_val > 1
    {
        let ge = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

        let lo_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = if k_steps_val
            == TopK50::SIZE
        {
            // Exact 16-bit BF16 threshold via Radix-3 packed 2-count search (`21` 256-elem
            // passes + `20` 1-elem passes, 0 intermediate `StoVrf`, 100% bit-exact for all
            // 65,536 BF16 keys). Every VRF binding is immutable (`let` + explicit `drop`).
            const UNIT: i32 = 1i32 << 12;
            const LO_INIT: i32 = -0x0800_0000i32;
            const K50: i32 = TopK50::SIZE as i32;
            const K50_HI: i32 = K50 << 12;
            let ge2_cmp = TagGuard::matches([Zero, Zero, Ignore, Ignore]);
            let ge1_only_cmp = TagGuard::matches([Zero, One, Ignore, Ignore]);
            let ge2_code = TagGuard::matches([Ignore, Zero, Ignore, Ignore]);
            let ge1_only_code = TagGuard::matches([Zero, One, Ignore, Ignore]);

            // Iter 0 (`W = 65536 -> 21846`) runs directly on `keys` with zero `diff_dm` pass.
            const T1_0: i32 = LO_INIT + 21_846 * UNIT;
            const T2_0: i32 = LO_INIT + 43_692 * UNIT;
            let cnt0_red: DmTensor<i32, Chip, SampleCluster, SampleRedAll, m![1 # 8]> = device
                .main
                .begin(keys.view())
                .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(T1_0),
                    Cmp::Less(T2_0),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(
                    FxpBinaryOp::AddFxp,
                    Branched::imm(ge2_cmp, 4097i32).imm(ge1_only_cmp, 1i32),
                )
                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<SampleRedAll, m![1]>(InterSliceReduceOpI32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let cnt0_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> =
                unsafe { cnt0_red.reshape() };
            let code0_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
                .main
                .begin(cnt0_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(K50_HI),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fffi32)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(ge, 0x1000i32))
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let lo_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
                .main
                .begin(code0_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(K50),
                    Cmp::Less(4096i32),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(
                    FxpBinaryOp::AddFxp,
                    Branched::imm(ge2_code, T2_0)
                        .imm(ge1_only_code, T1_0)
                        .imm(TagGuard::all(), LO_INIT),
                )
                .vector_final()
                .to_vrf(&mut device.sub);

            macro_rules! bsearch_r3_256 {
                    ($prev:ident, $t1:expr, $t2:expr) => {{
                        const T1: i32 = ($t1) * UNIT;
                        const T2: i32 = ($t2) * UNIT;
                        let diff_dm: DmTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            SamplePart256,
                        > = device
                            .main
                            .begin(keys.view())
                            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxp, &$prev)
                            .vector_final()
                            .commit_trim::<m![Codebook % 8]>()
                            .commit();
                        let cnt_red: DmTensor<i32, Chip, SampleCluster, SampleRedAll, m![1 # 8]> =
                            device
                                .main
                                .begin(diff_dm.view())
                                .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                                .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Comparison([
                                    Cmp::Less(T1),
                                    Cmp::Less(T2),
                                    Cmp::False,
                                    Cmp::False,
                                ]))
                                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                                .vector_fxp(
                                    FxpBinaryOp::AddFxp,
                                    Branched::imm(ge2_cmp, 4097i32).imm(ge1_only_cmp, 1i32),
                                )
                                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
                                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                                    IntraSliceReduceOpI32::AddSat,
                                )
                                .vector_widen_pad::<m![1 # 8]>()
                                .vector_inter_slice_reduce::<SampleRedAll, m![1]>(
                                    InterSliceReduceOpI32::Add,
                                )
                                .vector_final()
                                .commit_trim::<m![1 # 8]>()
                                .commit();
                        let cnt_dm: DmTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            m![1 # 8],
                        > = unsafe { cnt_red.reshape() };
                        let code_dm: DmTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            m![1 # 8],
                        > = device
                            .main
                            .begin(cnt_dm.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Comparison([
                                Cmp::Less(K50_HI),
                                Cmp::False,
                                Cmp::False,
                                Cmp::False,
                            ]))
                            .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fffi32)
                            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(ge, 0x1000i32))
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                        let next_lo: VrfTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            m![1 # 8],
                        > = device
                            .main
                            .begin(code_dm.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Comparison([
                                Cmp::Less(K50),
                                Cmp::Less(4096i32),
                                Cmp::False,
                                Cmp::False,
                            ]))
                            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                            .vector_fxp(FxpBinaryOp::AddFxp, &$prev)
                            .vector_clip(
                                ClipBinaryOpI32::AddFxp,
                                Branched::imm(ge2_code, T2).imm(ge1_only_code, T1),
                            )
                            .vector_final()
                            .to_vrf(&mut device.sub);
                        drop($prev);
                        next_lo
                    }};
                }
            let lo_vrf = bsearch_r3_256!(lo_vrf, 7_282, 14_564);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 2_428, 4_856);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 810, 1_620);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 270, 540);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 90, 180);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 30, 60);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 10, 20);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 4, 8);
            let lo_vrf = bsearch_r3_256!(lo_vrf, 1, 3);

            // Final radix-2 step (`W = 2 -> 1`, `STEP = 1 << 12`), committing `lo_dm`.
            let diff_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> =
                device
                    .main
                    .begin(keys.view())
                    .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                    .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf)
                    .vector_final()
                    .commit_trim::<m![Codebook % 8]>()
                    .commit();
            let cnt_red: DmTensor<i32, Chip, SampleCluster, SampleRedAll, m![1 # 8]> = device
                .main
                .begin(diff_dm.view())
                .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(UNIT),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(ge, 1i32))
                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<SampleRedAll, m![1]>(InterSliceReduceOpI32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let cnt_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> =
                unsafe { cnt_red.reshape() };
            let out_dm = device
                .main
                .begin(cnt_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(K50),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
                .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge, UNIT))
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(lo_vrf);
            out_dm
        } else {
            // Exact 16-bit Radix-2 fallback for arbitrary `k_steps_val != 50`.
            let k_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
                .sub
                .begin(k_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let lo_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
                .main
                .begin(k_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, -0x0800_0000i32)
                .vector_final()
                .to_vrf(&mut device.sub);

            macro_rules! bsearch_step_256 {
                    ($prev:ident, $step:expr) => {{
                        const STEP: i32 = $step;
                        let diff_dm: DmTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            SamplePart256,
                        > = device
                            .main
                            .begin(keys.view())
                            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxp, &$prev)
                            .vector_final()
                            .commit_trim::<m![Codebook % 8]>()
                            .commit();
                        let cnt_red: DmTensor<i32, Chip, SampleCluster, SampleRedAll, m![1 # 8]> =
                            device
                                .main
                                .begin(diff_dm.view())
                                .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                                .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Comparison([
                                    Cmp::Less(STEP),
                                    Cmp::False,
                                    Cmp::False,
                                    Cmp::False,
                                ]))
                                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(ge, 1i32))
                                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
                                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                                    IntraSliceReduceOpI32::AddSat,
                                )
                                .vector_widen_pad::<m![1 # 8]>()
                                .vector_inter_slice_reduce::<SampleRedAll, m![1]>(
                                    InterSliceReduceOpI32::Add,
                                )
                                .vector_final()
                                .commit_trim::<m![1 # 8]>()
                                .commit();
                        let cnt_dm: DmTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            m![1 # 8],
                        > = unsafe { cnt_red.reshape() };
                        let cnt_diff: DmTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            m![1 # 8],
                        > = device
                            .main
                            .begin(cnt_dm.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxp, &k_vrf)
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                        let next_lo: VrfTensor<
                            i32,
                            Chip,
                            SampleCluster,
                            SampleSlices256,
                            m![1 # 8],
                        > = device
                            .main
                            .begin(cnt_diff.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Comparison([
                                Cmp::Less(0),
                                Cmp::False,
                                Cmp::False,
                                Cmp::False,
                            ]))
                            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                            .vector_fxp(FxpBinaryOp::AddFxp, &$prev)
                            .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge, STEP))
                            .vector_final()
                            .to_vrf(&mut device.sub);
                        drop($prev);
                        next_lo
                    }};
                }
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 27);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 26);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 25);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 24);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 23);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 22);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 21);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 20);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 19);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 18);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 17);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 16);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 15);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 14);
            let lo_vrf = bsearch_step_256!(lo_vrf, 1i32 << 13);
            const LAST_STEP: i32 = 1i32 << 12;
            let diff_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> =
                device
                    .main
                    .begin(keys.view())
                    .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                    .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf)
                    .vector_final()
                    .commit_trim::<m![Codebook % 8]>()
                    .commit();
            let cnt_red: DmTensor<i32, Chip, SampleCluster, SampleRedAll, m![1 # 8]> = device
                .main
                .begin(diff_dm.view())
                .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(LAST_STEP),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(ge, 1i32))
                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<SampleRedAll, m![1]>(InterSliceReduceOpI32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let cnt_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> =
                unsafe { cnt_red.reshape() };
            let cnt_diff: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
                .main
                .begin(cnt_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxp, &k_vrf)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let out_dm = device
                .main
                .begin(cnt_diff.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
                .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge, LAST_STEP))
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(lo_vrf);
            out_dm
        };

        let lo_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
            .sub
            .begin(lo_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let mask_diff: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
            .main
            .begin(keys.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf)
            .vector_final()
            .commit_trim::<m![Codebook % 8]>()
            .commit();
        drop(lo_vrf);
        let mask_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
            .main
            .begin(mask_diff.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1e30f32))
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let seed_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices256, m![Codebook % 8]> =
            device
                .sub
                .begin(u_dm)
                .fetch::<m![1], m![Codebook % 8]>()
                .collect::<m![1], m![Codebook % 8]>()
                .to_vrf();

        // Full-avalanche 32-bit Murmur3-style hash using `vector_stash` + `MulInt`, fused directly
        // into `-ln(u_i)` (3 passes total instead of 15 passes).
        let h1_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
            .main
            .begin(salts_dm.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitXor, &seed_vrf)
            .vector_fxp(FxpBinaryOp::MulInt, 0x27d4_eb2du32 as i32)
            .vector_fxp(FxpBinaryOp::AddFxp, 0x1656_67b1u32 as i32)
            .vector_final()
            .commit_trim::<m![Codebook % 8]>()
            .commit();
        drop(seed_vrf);
        let h2_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
            .main
            .begin(h1_dm.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_stash()
            .vector_logic(LogicBinaryOpI32::LogicRightShift, 15)
            .vector_logic(LogicBinaryOpI32::BitXor, Stash)
            .vector_fxp(FxpBinaryOp::MulInt, 0x85eb_ca6bu32 as i32)
            .vector_final()
            .commit_trim::<m![Codebook % 8]>()
            .commit();
        let neg_ln_u: DmTensor<f32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
            .main
            .begin(h2_dm.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_stash()
            .vector_logic(LogicBinaryOpI32::LogicRightShift, 16)
            .vector_logic(LogicBinaryOpI32::BitXor, Stash)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0x007f_fff0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, 0x3f80_0008i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1e-7f32)
            .vector_final()
            .commit_trim::<m![Codebook % 8]>()
            .commit();
        let gumbel_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices256, SamplePart256> =
            device
                .main
                .begin(neg_ln_u.view())
                .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
                .vector_final()
                .to_vrf(&mut device.sub);

        let inv_t_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> = device
            .sub
            .begin(inv_t_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let perturbed: DmTensor<f32, Chip, SampleCluster, SampleSlices256, SamplePart256> = device
            .main
            .begin(logits_dm.view())
            .fetch::<m![Codebook % 256 / 16], m![Codebook % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_t_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &gumbel_vrf)
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
            .vector_final()
            .commit_trim::<m![Codebook % 8]>()
            .commit();
        drop(gumbel_vrf);
        drop(mask_vrf);
        drop(inv_t_vrf);

        // Fused order-preserving float->i32 + rank packing + max argmax reduction (1 pass).
        device
            .main
            .begin(perturbed.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0f32),
                Cmp::Equal(0.0f32),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_ffff))
            .vector_logic(
                LogicBinaryOpI32::BitAnd,
                Branched::imm(zero, 0i32).imm(TagGuard::all(), -2048i32),
            )
            .vector_fxp(FxpBinaryOp::AddFxp, &ranks_vrf)
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<SampleRedOne, m![1]>(InterSliceReduceOpI32::Max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    } else {
        device
            .main
            .begin(keys.view())
            .fetch::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .collect::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<SampleRedOne, m![1]>(InterSliceReduceOpI32::Max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };

    // Extract token index: `2047 - (picked_key & 2047)` on `SampleRedOne` (`32` slices, direct store).
    device
        .main
        .begin(picked_key.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 2047i32)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { Codebook::SIZE as i32 - 1 },
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// On-device greedy / Top-K (`K <= 50`) + temperature sampling across all 64 batch items:
/// - `k_steps == 1`: 1-pass exact greedy argmax.
/// - `k_steps > 1 && apply_top_p == 0`: exact 16-bit binary search for the K-th BF16 threshold
///   followed by 1-pass Gumbel-Max draw (mathematically equivalent to Top-K temperature softmax,
///   eliminating the 49-pass selection + 50-step prefix-sum loops).
/// - `k_steps > 1 && apply_top_p != 0`: exact Top-K + Top-P inverse-CDF draw.
#[derive(Default, Clone, Copy, DeviceSend)]
struct SampleTopK50;

impl<'x>
    Op<(
        &'x HbmTensor<bf16, Chip, m![HalfBatch, Codebook]>,
        &'x HbmTensor<f32, Chip, m![HalfBatch]>,
        &'x HbmTensor<f32, Chip, m![1]>,
        &'x HbmTensor<f32, Chip, m![1]>,
        &'x HbmTensor<i32, Chip, m![1]>,
        &'x HbmTensor<i32, Chip, m![1]>,
        &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
        &'x HbmTensor<i32, Chip, m![Codebook]>,
        &'x HbmTensor<i32, Chip, m![Codebook]>,
    )> for SampleTopK50
{
    type Output = HbmTensor<i32, Chip, m![HalfBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        (logits, uniforms, inv_temp, top_p, k_steps_t, apply_top_p_t, k_mask, ranks, gumbel_salts): (
            &'x HbmTensor<bf16, Chip, m![HalfBatch, Codebook]>,
            &'x HbmTensor<f32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x HbmTensor<i32, Chip, m![Codebook]>,
            &'x HbmTensor<i32, Chip, m![Codebook]>,
        ),
    ) -> Self::Output {
        use BitReq::{Ignore, One, Zero};

        let logits_dm: DmTensor<bf16, Chip, SampleCluster, SampleSlices, m![Codebook]> =
            logits.to_dm(&mut device.tdma);
        let ranks_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
            ranks.to_dm(&mut device.tdma);
        let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);
        // BF16 -> FP32 has bits [15:0] == 0, so BitXor + BitAnd + ArithRightShift(4) leaves bits
        // [11:0] == 0 directly in ONE pass (valid keys in `[-2^27, +2^27)`).
        let keys: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> = {
            let ranks_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> = device
                .sub
                .begin(ranks_dm.view())
                .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                .collect::<m![Codebook / 8], m![Codebook % 8]>()
                .to_vrf();
            device
                .main
                .begin(logits_dm.view())
                .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Codebook / 8], m![Codebook % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0f32),
                    Cmp::Equal(0.0f32),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_0000))
                .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
                .vector_fxp(FxpBinaryOp::ArithRightShift, 4)
                .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
                .vector_final()
                .commit_trim::<m![Codebook % 8]>()
                .commit()
        };

        let k_steps = k_steps_t.extent::<m![51]>();
        let apply_top_p = apply_top_p_t.extent::<m![2]>();

        let mut picked_key: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
            .main
            .begin(keys.view())
            .fetch::<m![Codebook / 8], m![Codebook % 8]>()
            .collect::<m![Codebook / 8], m![Codebook % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
            .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        if k_steps > 1 {
            let ge = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
            if apply_top_p == 0 {
                // Fast exact Top-K + temperature Gumbel-Max path (Qwen3-TTS default `top_p=1.0`).
                let k_pad: HbmTensor<i32, Chip, m![1 # 8]> = k_steps_t.to_hbm(&mut device.tdma);
                let k_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    k_pad.to_dm(&mut device.tdma);
                let k_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .sub
                    .begin(k_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();

                // Initialize `lo = -2^27` (`-0x0800_0000`) and binary search bits 27..=12 for the
                // largest BF16-aligned threshold with `count(keys >= lo) >= k_steps`.
                let mut lo_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .main
                    .begin(picked_key.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                    .vector_fxp(FxpBinaryOp::AddFxp, -0x0800_0000i32)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();

                macro_rules! bsearch_step {
                    ($step:expr) => {{
                        const STEP: i32 = $step;
                        let mid_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                            device
                                .main
                                .begin(lo_dm.view())
                                .fetch::<m![1], m![1 # 8]>()
                                .collect::<m![1], m![1 # 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Zero)
                                .vector_fxp(FxpBinaryOp::AddFxp, STEP)
                                .vector_final()
                                .commit_trim::<m![1 # 8]>()
                                .commit();
                        let mid_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                            device
                                .sub
                                .begin(mid_dm.view())
                                .fetch::<m![1], m![1 # 8]>()
                                .collect::<m![1], m![1 # 8]>()
                                .to_vrf();
                        let diff_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                            device
                                .main
                                .begin(keys.view())
                                .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                                .collect::<m![Codebook / 8], m![Codebook % 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Zero)
                                .vector_fxp(FxpBinaryOp::SubFxp, &mid_vrf)
                                .vector_final()
                                .commit_trim::<m![Codebook % 8]>()
                                .commit();
                        let cnt_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                            device
                                .main
                                .begin(diff_dm.view())
                                .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                                .collect::<m![Codebook / 8], m![Codebook % 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Comparison([
                                    Cmp::Less(0),
                                    Cmp::False,
                                    Cmp::False,
                                    Cmp::False,
                                ]))
                                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(ge, 1i32))
                                .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                                    IntraSliceReduceOpI32::AddSat,
                                )
                                .vector_widen_pad::<m![1 # 8]>()
                                .vector_final()
                                .commit_trim::<m![1 # 8]>()
                                .commit();
                        let cnt_diff: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                            device
                                .main
                                .begin(cnt_dm.view())
                                .fetch::<m![1], m![1 # 8]>()
                                .collect::<m![1], m![1 # 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Zero)
                                .vector_fxp(FxpBinaryOp::SubFxp, &k_vrf)
                                .vector_final()
                                .commit_trim::<m![1 # 8]>()
                                .commit();
                        let lo_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                            device
                                .sub
                                .begin(lo_dm.view())
                                .fetch::<m![1], m![1 # 8]>()
                                .collect::<m![1], m![1 # 8]>()
                                .to_vrf();
                        lo_dm = device
                            .main
                            .begin(cnt_diff.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Comparison([
                                Cmp::Less(0),
                                Cmp::False,
                                Cmp::False,
                                Cmp::False,
                            ]))
                            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                            .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
                            .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge, STEP))
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                    }};
                }
                bsearch_step!(1i32 << 27);
                bsearch_step!(1i32 << 26);
                bsearch_step!(1i32 << 25);
                bsearch_step!(1i32 << 24);
                bsearch_step!(1i32 << 23);
                bsearch_step!(1i32 << 22);
                bsearch_step!(1i32 << 21);
                bsearch_step!(1i32 << 20);
                bsearch_step!(1i32 << 19);
                bsearch_step!(1i32 << 18);
                bsearch_step!(1i32 << 17);
                bsearch_step!(1i32 << 16);
                bsearch_step!(1i32 << 15);
                bsearch_step!(1i32 << 14);
                bsearch_step!(1i32 << 13);
                bsearch_step!(1i32 << 12);

                // Build Top-K mask bias (`0.0` where `keys >= lo`, `-1e30` elsewhere).
                let lo_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .sub
                    .begin(lo_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let mask_diff: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .main
                        .begin(keys.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                let mask_bias: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .main
                        .begin(mask_diff.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Less(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                        .vector_reinterpret::<f32>()
                        .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1e30f32))
                        .vector_widen_concat::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();

                // Derive 2048 independent `u_i in [2^-23, 1 - 2^-23]` per row via 2-round
                // xorshift32 over `salts[i] + bits(uniforms[row])`, then `g_i = -ln(-ln(u_i))`.
                let u_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    uniforms.to_dm(&mut device.tdma);
                let seed_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .main
                    .begin(u_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_reinterpret::<i32>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let seed_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .sub
                    .begin(seed_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let salts_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    gumbel_salts.to_dm(&mut device.tdma);
                let mut h_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .main
                        .begin(salts_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::AddFxp, &seed_vrf)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();

                #[unroll]
                for _ in 0..2usize {
                    let s1: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::LeftShift, 13)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                    let s1_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                        device
                            .sub
                            .begin(s1.view())
                            .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                            .collect::<m![Codebook / 8], m![Codebook % 8]>()
                            .to_vrf();
                    h_dm = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_logic(LogicBinaryOpI32::BitXor, &s1_vrf)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();

                    let s2: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::LogicRightShift, 17)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                    let s2_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                        device
                            .sub
                            .begin(s2.view())
                            .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                            .collect::<m![Codebook / 8], m![Codebook % 8]>()
                            .to_vrf();
                    h_dm = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_logic(LogicBinaryOpI32::BitXor, &s2_vrf)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();

                    let s3: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::LeftShift, 5)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                    let s3_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                        device
                            .sub
                            .begin(s3.view())
                            .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                            .collect::<m![Codebook / 8], m![Codebook % 8]>()
                            .to_vrf();
                    h_dm = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_logic(LogicBinaryOpI32::BitXor, &s3_vrf)
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                }

                // `u_i = float((h & 0x007f_fffe) | 0x3f80_0001) - 1.0`, `ln_u = ln(u_i) < 0`.
                let ln_u: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![Codebook]> = device
                    .main
                    .begin(h_dm.view())
                    .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                    .collect::<m![Codebook / 8], m![Codebook % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0x007f_fffei32)
                    .vector_logic(LogicBinaryOpI32::BitOr, 0x3f80_0001i32)
                    .vector_reinterpret::<f32>()
                    .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
                    .vector_fp_unary(FpUnaryOp::Log)
                    .vector_widen_concat::<m![Codebook / 8], m![Codebook % 8]>()
                    .vector_final()
                    .commit_trim::<m![Codebook % 8]>()
                    .commit();
                let ln_neg_ln_u: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .main
                        .begin(ln_u.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                        .vector_fp_unary(FpUnaryOp::Log)
                        .vector_widen_concat::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                let gumbel_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .main
                        .begin(ln_neg_ln_u.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                        .vector_widen_concat::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();

                let inv_t_pad: HbmTensor<f32, Chip, m![1 # 8]> = inv_temp.to_hbm(&mut device.tdma);
                let inv_t_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    inv_t_pad.to_dm(&mut device.tdma);
                let inv_t_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(inv_t_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                let scaled_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .main
                        .begin(logits_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_t_vrf)
                        .vector_widen_concat::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_final()
                        .commit_trim::<m![Codebook % 8]>()
                        .commit();
                let sum1 = Op::forward(&Add, &mut *device, (scaled_dm.view(), gumbel_dm.view()));
                let perturbed = Op::forward(&Add, &mut *device, (sum1.view(), mask_bias.view()));

                // Convert FP32 perturbed scores to order-preserving i32 keys keeping top 21 bits
                // (sign + 8-bit exp + 12 mantissa bits) and packing `(2047 - idx)` in `[10:0]`.
                let p_ord: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> = device
                    .main
                    .begin(perturbed.view())
                    .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                    .collect::<m![Codebook / 8], m![Codebook % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0.0f32),
                        Cmp::Equal(0.0f32),
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_ffff))
                    .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
                    .vector_final()
                    .commit_trim::<m![Codebook % 8]>()
                    .commit();
                let ranks_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                    device
                        .sub
                        .begin(ranks_dm.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .to_vrf();
                picked_key = device
                    .main
                    .begin(p_ord.view())
                    .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                    .collect::<m![Codebook / 8], m![Codebook % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, -2048i32)
                    .vector_fxp(FxpBinaryOp::AddFxp, &ranks_vrf)
                    .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                    .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            } else {
                // Exact Top-K + Top-P inverse-CDF path.
                let mut chosen: DmTensor<
                    i32,
                    Chip,
                    SampleCluster,
                    SampleSlices,
                    m![TopK50, 1 # 2],
                > = DmTensor::new();
                device
                    .main
                    .begin(picked_key.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        chosen
                            .view_mut()
                            .tile::<m![TopK50], 1, m![TopK50 = 1 #{!} 50, 1 # 2]>(0),
                    );

                let at_or_above = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
                for at in 0..(TopK50::SIZE - 1) {
                    let previous: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .sub
                            .begin(
                                chosen
                                    .view()
                                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 2]>(at),
                            )
                            .fetch::<m![1], m![1 # 2]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                    let dist: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![Codebook]> =
                        device
                            .main
                            .begin(keys.view())
                            .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                            .collect::<m![Codebook / 8], m![Codebook % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxp, &previous)
                            .vector_final()
                            .commit_trim::<m![Codebook % 8]>()
                            .commit();
                    device
                        .main
                        .begin(dist.view())
                        .fetch::<m![Codebook / 8], m![Codebook % 8]>()
                        .collect::<m![Codebook / 8], m![Codebook % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Less(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(at_or_above, MASKED_KEY),
                        )
                        .vector_fxp(FxpBinaryOp::AddFxp, &previous)
                        .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                        .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 2]>()
                        .commit_view(
                            chosen
                                .view_mut()
                                .tile::<m![TopK50], 1, m![TopK50 = 1 #{!} 50, 1 # 2]>(at + 1),
                        );
                }

                let max_s_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .main
                    .begin(
                        chosen
                            .view()
                            .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 2]>(0),
                    )
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, -2048i32)
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x07ff_f000))
                    .vector_fxp(FxpBinaryOp::LeftShift, 4)
                    .vector_reinterpret::<f32>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let max_s_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(max_s_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();

                let inv_t_pad: HbmTensor<f32, Chip, m![1 # 8]> = inv_temp.to_hbm(&mut device.tdma);
                let inv_t_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    inv_t_pad.to_dm(&mut device.tdma);
                let inv_t_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(inv_t_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();

                let k_mask_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![TopK50, 1 # 8]> =
                    k_mask.to_dm(&mut device.tdma);
                let k_mask_vrf: VrfTensor<
                    f32,
                    Chip,
                    SampleCluster,
                    SampleSlices,
                    m![TopK50, 1 # 8],
                > = device
                    .sub
                    .begin(k_mask_dm.view())
                    .fetch::<m![TopK50], m![1 # 8]>()
                    .collect::<m![TopK50], m![1 # 8]>()
                    .to_vrf();

                let u_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    uniforms.to_dm(&mut device.tdma);
                let u_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .sub
                    .begin(u_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();

                let exp_weights: DmTensor<
                    f32,
                    Chip,
                    SampleCluster,
                    SampleSlices,
                    m![TopK50, 1 # 8],
                > = device
                    .main
                    .begin(chosen.view())
                    .fetch::<m![TopK50], m![1 # 2]>()
                    .collect::<m![TopK50], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, -2048i32)
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x07ff_f000))
                    .vector_fxp(FxpBinaryOp::LeftShift, 4)
                    .vector_reinterpret::<f32>()
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, &max_s_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &inv_t_vrf)
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let weights: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![TopK50, 1 # 8]> =
                    device
                        .main
                        .begin(exp_weights.view())
                        .fetch::<m![TopK50], m![1 # 8]>()
                        .collect::<m![TopK50], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_trim::<m![1 # 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &k_mask_vrf)
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();

                let mut cumsums: DmTensor<
                    f32,
                    Chip,
                    SampleCluster,
                    SampleSlices,
                    m![TopK50, 1 # 8],
                > = DmTensor::new();
                let mut run_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    DmTensor::new();
                for k in 0..TopK50::SIZE {
                    let w_view = weights
                        .view()
                        .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k);
                    run_dm = if k == 0 {
                        device
                            .main
                            .begin(w_view)
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit()
                    } else {
                        let prev_run: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                            device
                                .sub
                                .begin(run_dm.view())
                                .fetch::<m![1], m![1 # 8]>()
                                .collect::<m![1], m![1 # 8]>()
                                .to_vrf();
                        device
                            .main
                            .begin(w_view)
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_trim::<m![1 # 4]>()
                            .vector_fp_binary(FpBinaryOp::AddF, &prev_run)
                            .vector_widen_pad::<m![1 # 8]>()
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit()
                    };
                    run_dm.view().to_dm_view(
                        &mut device.tdma,
                        cumsums
                            .view_mut()
                            .tile::<m![TopK50], 1, m![TopK50 = 1 #{!} 50, 1 # 8]>(k),
                    );
                }

                let mut eff_total_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    run_dm;
                let reached = TagGuard::matches([One, Ignore, Ignore, Ignore]);
                let not_reached = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
                let top_p_pad: HbmTensor<f32, Chip, m![1 # 8]> = top_p.to_hbm(&mut device.tdma);
                let top_p_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    top_p_pad.to_dm(&mut device.tdma);
                let top_p_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(top_p_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                let p_cutoff_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .main
                        .begin(eff_total_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_trim::<m![1 # 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &top_p_vrf)
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                let p_cutoff_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(p_cutoff_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                for rev in 0..(TopK50::SIZE - 1) {
                    let k = (TopK50::SIZE - 2) - rev;
                    let diff_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .main
                            .begin(
                                cumsums
                                    .view()
                                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k),
                            )
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_trim::<m![1 # 4]>()
                            .vector_fp_binary(FpBinaryOp::SubF, &p_cutoff_vrf)
                            .vector_widen_pad::<m![1 # 8]>()
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                    let c_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .sub
                            .begin(
                                cumsums
                                    .view()
                                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k),
                            )
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                    let cur_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .sub
                            .begin(eff_total_dm.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                    eff_total_dm = device
                        .main
                        .begin(diff_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Less(0.0f32),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
                        .vector_narrow_trim::<m![1 # 4]>()
                        .vector_fp_binary(FpBinaryOp::AddF, Branched::rf(not_reached, &c_vrf))
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_clip(ClipBinaryOpF32::Add, Branched::rf(reached, &cur_vrf))
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                }

                let target_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
                    .main
                    .begin(eff_total_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u_vrf)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let target_vrf: VrfTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(target_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();

                picked_key = device
                    .main
                    .begin(
                        chosen
                            .view()
                            .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 2]>(TopK50::SIZE - 1),
                    )
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();

                for rev in 0..(TopK50::SIZE - 1) {
                    let k = (TopK50::SIZE - 2) - rev;
                    let diff_dm: DmTensor<f32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .main
                            .begin(
                                cumsums
                                    .view()
                                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k),
                            )
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_trim::<m![1 # 4]>()
                            .vector_fp_binary(FpBinaryOp::SubF, &target_vrf)
                            .vector_widen_pad::<m![1 # 8]>()
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                    let cand_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .sub
                            .begin(
                                chosen
                                    .view()
                                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 2]>(k),
                            )
                            .fetch::<m![1], m![1 # 2]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                    let cur_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
                        device
                            .sub
                            .begin(picked_key.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                    picked_key = device
                        .main
                        .begin(diff_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Greater(0.0f32),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_reinterpret::<i32>()
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(reached, &cand_vrf))
                        .vector_clip(ClipBinaryOpI32::AddFxp, Branched::rf(not_reached, &cur_vrf))
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                }
            }
        }

        // Extract token index: `2047 - (picked_key & 2047)`.
        let code_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
            .main
            .begin(picked_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 2047i32)
            .vector_fxp_with_mode(
                FxpBinaryOp::SubFxp,
                BinaryArgMode::Mode10,
                const { Codebook::SIZE as i32 - 1 },
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        code_dm.to_hbm(&mut device.tdma)
    }
}

/// Runs all 16 autoregressive steps of the 5-layer pure-BF16 code predictor (`pos 0..=15`) in ONE
/// single device launch with 3 full BF16 layers resident in on-chip DM (`layers[0, 2, 4]`),
/// 2 interleaved streamed layers (`layers[1, 3]`), DM-resident activations, dynamic
/// `B <= 8 / 16 / 24 / 32` active-row waves, fused DM `HeadNormRope`, and on-device sampling.
#[derive(DeviceSend)]
pub struct FastPredictorPe4Launch<'a>(pub &'a FastPredictorPe4);

impl<X> !Op<X> for FastPredictorPe4Launch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>,
            &'x HbmTensor<bf16, Chip, m![HalfBatch, Text]>,
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch, Lanes8]>,
        ),
        E,
        &mut (),
    > for FastPredictorPe4Launch<'_>
{
    type Output = HbmTensor<i32, Chip, m![Steps15, HalfBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (
            projected_table,
            talker_hidden,
            firsts,
            uniforms,
            inv_temp,
            top_p,
            live_waves,
            k_steps,
            apply_top_p,
            k_mask,
            uniforms_vec8,
        ): (
            &'x HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>,
            &'x HbmTensor<bf16, Chip, m![HalfBatch, Text]>,
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch, Lanes8]>,
        ),
    ) -> Self::Output {
        let pred = self.0;
        let waves = live_waves.extent::<m![5]>();

        // Keep entire 5-layer predictor KV cache resident in on-chip DM (`40 KB/slice`).
        let zero_kv_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]> =
            pred.zero_kv.to_dm(&mut device.tdma);
        let mut k_dm_layers: [DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>;
            PredLayers::SIZE] = [
            DmTensor::new(),
            DmTensor::new(),
            DmTensor::new(),
            DmTensor::new(),
            DmTensor::new(),
        ];
        let mut v_dm_layers: [DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>;
            PredLayers::SIZE] = [
            DmTensor::new(),
            DmTensor::new(),
            DmTensor::new(),
            DmTensor::new(),
            DmTensor::new(),
        ];
        #[unroll]
        for l in 0..PredLayers::SIZE {
            zero_kv_dm
                .view()
                .to_dm_view(&mut device.tdma, k_dm_layers[l].view_mut());
            zero_kv_dm
                .view()
                .to_dm_view(&mut device.tdma, v_dm_layers[l].view_mut());
        }
        drop(zero_kv_dm);

        // Hoist per-layer Q/K head-norm weights, RMSNorm weights, RoPE tables, and causal masks ONCE.
        let qk_norm_dm = [
            pred.layers[0].qk_norm_w.to_dm(&mut device.tdma),
            pred.layers[1].qk_norm_w.to_dm(&mut device.tdma),
            pred.layers[2].qk_norm_w.to_dm(&mut device.tdma),
            pred.layers[3].qk_norm_w.to_dm(&mut device.tdma),
            pred.layers[4].qk_norm_w.to_dm(&mut device.tdma),
        ];
        let in_norm_dm: [DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>;
            PredLayers::SIZE] = [
            pred.layers[0]
                .input_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[1]
                .input_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[2]
                .input_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[3]
                .input_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[4]
                .input_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
        ];
        let post_norm_dm: [DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>;
            PredLayers::SIZE] = [
            pred.layers[0]
                .post_attention_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[1]
                .post_attention_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[2]
                .post_attention_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[3]
                .post_attention_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
            pred.layers[4]
                .post_attention_layernorm
                .weight()
                .tensor()
                .to_dm(&mut device.tdma),
        ];
        let final_norm_w: DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart> =
            pred.norm.weight().tensor().to_dm(&mut device.tdma);
        let rope_low_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlices,
            m![Seq16, OutputHalf, HalfHead],
        > = pred.rope_low_all.to_dm(&mut device.tdma);
        let rope_high_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlices,
            m![Seq16, OutputHalf, HalfHead],
        > = pred.rope_high_all.to_dm(&mut device.tdma);
        let causal_masks_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlices,
            m![MaskStep, Seq16],
        > = pred.causal_masks_all.to_dm(&mut device.tdma);

        // Hoist 3 full pure-BF16 layers (`layers[0, 2, 4]`, `3 * 120 = 360 KB/slice`) ONCE across
        // all 16 steps, interleaved with 2 streamed layers (`layers[1, 3]`) so each streamed layer
        // overlaps its `qkv_w` prefetch with the preceding resident layer's MLP.
        let stage_resident = |device: &mut Device, layer: &FastPredLayer| ResidentPredLayer {
            qkv_w: layer.qkv_proj.stage_weight(device),
            o_w: layer.o_proj.stage_weight(device),
            gu_w: layer.gate_up_proj.stage_weight(device),
            down_w: layer.down_proj.stage_weight(device),
        };
        let res_l0 = stage_resident(device, &pred.layers[0]);
        let res_l2 = stage_resident(device, &pred.layers[2]);
        let res_l4 = stage_resident(device, &pred.layers[4]);

        // ---- Step 0: project 32 talker hidden rows and populate DM KV slot 0 across 5 layers ----
        let x_proj: HbmTensor<bf16, Chip, m![HalfBatch, Half1024]> =
            pred.small_to_mtp_projection.run(device, talker_hidden);
        // SAFETY: `Half1024 == PredHidden == 1024`.
        let x_hbm: HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]> = unsafe { x_proj.reshape() };
        let x_dm: PredHidDm = x_hbm.to_dm(&mut device.tdma);
        drop(x_hbm);

        #[allow(clippy::too_many_arguments)]
        fn run_step0_resident<N1, N2>(
            device: &mut Device,
            layer: &ResidentPredLayer,
            k_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            v_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            x_dm: PredHidDm,
            in_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            post_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            qk_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]>,
            waves: usize,
            prefetch_gu: impl FnOnce(&mut Device) -> N1,
            prefetch_down: impl FnOnce(&mut Device) -> N2,
        ) -> (PredHidDm, N1, N2) {
            let (normed, qkv_w_trf) =
                rms_norm_64_dm_with_sub(device, &x_dm, in_norm_w, waves, |d| {
                    PredDenseQkv::load_trf(d, &layer.qkv_w)
                });
            let (qkv_dm, (), o_w_trf) = PredDenseQkv::run_with_trf(
                device,
                qkv_w_trf,
                &normed,
                waves,
                |_| (),
                |d| PredDenseResidual::<PredQueries>::load_trf(d, &layer.o_w),
            );
            drop(normed);
            let v_view = qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(1);
            v_view.clone().to_dm_view(
                &mut device.tdma,
                v_slot
                    .view_mut()
                    .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(0),
            );
            let mut attn_lanes: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Lanes8, Head]> =
                DmTensor::new();
            #[unroll]
            for g in 0..PredGroups::SIZE {
                v_view.clone().to_dm_view(
                    &mut device.tdma,
                    attn_lanes
                        .view_mut()
                        .tile::<m![Lanes8], 1, m![Lanes8 = 1 #{!} 8, Head]>(g),
                );
            }
            // SAFETY: `PredGroups # 8` and `Lanes8` both occupy 8 `[Head]` rows in DM.
            let attn_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups # 8, Head]> =
                unsafe { attn_lanes.reshape() };
            let k_view = qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(0);
            let k_norm_view = qk_norm_w
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            head_norm_only_to_slot(device, k_view, k_norm_view, k_slot);
            drop(qkv_dm);

            let (x_mid, ()) = PredDenseResidual::<PredQueries>::run_with_trf_attn(
                device,
                o_w_trf,
                &attn_dm,
                &x_dm,
                waves,
                |_| (),
            );
            drop(attn_dm);
            drop(x_dm);
            let (normed2, gu_w_trf) =
                rms_norm_64_dm_with_sub(device, &x_mid, post_norm_w, waves, |d| {
                    PredDenseSwiGlu::load_trf(d, &layer.gu_w)
                });
            let (gated, n1) =
                PredDenseSwiGlu::run_with_trf(device, gu_w_trf, &normed2, waves, prefetch_gu);
            drop(normed2);
            let (out, n2) = PredDenseResidual::<PredInter>::run_resident_gated(
                device,
                &layer.down_w,
                gated,
                &x_mid,
                waves,
                prefetch_down,
            );
            (out, n1, n2)
        }

        #[allow(clippy::too_many_arguments)]
        fn run_step0_streamed<N>(
            device: &mut Device,
            layer: &FastPredLayer,
            k_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            v_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            x_dm: PredHidDm,
            qkv_w: PredQkvWeightDm,
            o_w: PredResWeightDm<PredQueries>,
            in_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            post_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            qk_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]>,
            waves: usize,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (PredHidDm, N) {
            let (normed, qkv_w_trf) =
                rms_norm_64_dm_with_sub(device, &x_dm, in_norm_w, waves, |d| {
                    PredDenseQkv::stage_trf(d, qkv_w)
                });
            let (qkv_dm, (), o_w_trf) = PredDenseQkv::run_with_trf(
                device,
                qkv_w_trf,
                &normed,
                waves,
                |_| (),
                |d| PredDenseResidual::<PredQueries>::stage_trf(d, o_w),
            );
            drop(normed);

            let v_view = qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(1);
            v_view.clone().to_dm_view(
                &mut device.tdma,
                v_slot
                    .view_mut()
                    .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(0),
            );
            let mut attn_lanes: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Lanes8, Head]> =
                DmTensor::new();
            #[unroll]
            for g in 0..PredGroups::SIZE {
                v_view.clone().to_dm_view(
                    &mut device.tdma,
                    attn_lanes
                        .view_mut()
                        .tile::<m![Lanes8], 1, m![Lanes8 = 1 #{!} 8, Head]>(g),
                );
            }
            // SAFETY: `PredGroups # 8` and `Lanes8` both occupy 8 `[Head]` rows in DM.
            let attn_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups # 8, Head]> =
                unsafe { attn_lanes.reshape() };

            // Overlap `gate_up` weight DMA (`12 MB`) with Step-0 K norm (zero TDMA).
            let gu_w = layer.gate_up_proj.stage_weight(device);
            let k_view = qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(0);
            let k_norm_view = qk_norm_w
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            head_norm_only_to_slot(device, k_view, k_norm_view, k_slot);
            drop(qkv_dm);

            let (x_mid, ()) = PredDenseResidual::<PredQueries>::run_with_trf_attn(
                device,
                o_w_trf,
                &attn_dm,
                &x_dm,
                waves,
                |_| (),
            );
            drop(attn_dm);
            drop(x_dm);
            let (normed2, gu_w_trf) =
                rms_norm_64_dm_with_sub(device, &x_mid, post_norm_w, waves, |d| {
                    PredDenseSwiGlu::stage_trf(d, gu_w)
                });
            let (gated, down_w) =
                PredDenseSwiGlu::run_with_trf(device, gu_w_trf, &normed2, waves, |d| {
                    layer.down_proj.stage_weight(d)
                });
            drop(normed2);
            PredDenseResidual::<PredInter>::run_staged_gated(
                device,
                down_w,
                gated,
                &x_mid,
                waves,
                prefetch_next,
            )
        }

        let (x_dm, l1_qkv_w, l1_o_w) = run_step0_resident(
            device,
            &res_l0,
            &mut k_dm_layers[0],
            &mut v_dm_layers[0],
            x_dm,
            &in_norm_dm[0],
            &post_norm_dm[0],
            &qk_norm_dm[0],
            waves,
            |d| pred.layers[1].qkv_proj.stage_weight(d),
            |d| pred.layers[1].o_proj.stage_weight(d),
        );
        let (x_dm, ()) = run_step0_streamed(
            device,
            &pred.layers[1],
            &mut k_dm_layers[1],
            &mut v_dm_layers[1],
            x_dm,
            l1_qkv_w,
            l1_o_w,
            &in_norm_dm[1],
            &post_norm_dm[1],
            &qk_norm_dm[1],
            waves,
            |_| (),
        );
        let (x_dm, l3_qkv_w, l3_o_w) = run_step0_resident(
            device,
            &res_l2,
            &mut k_dm_layers[2],
            &mut v_dm_layers[2],
            x_dm,
            &in_norm_dm[2],
            &post_norm_dm[2],
            &qk_norm_dm[2],
            waves,
            |d| pred.layers[3].qkv_proj.stage_weight(d),
            |d| pred.layers[3].o_proj.stage_weight(d),
        );
        let (x_dm, ()) = run_step0_streamed(
            device,
            &pred.layers[3],
            &mut k_dm_layers[3],
            &mut v_dm_layers[3],
            x_dm,
            l3_qkv_w,
            l3_o_w,
            &in_norm_dm[3],
            &post_norm_dm[3],
            &qk_norm_dm[3],
            waves,
            |_| (),
        );
        // Step 0, layer 4: only populate K/V slot 0 (`x_last0` is unused, so skip o_proj + post_norm + MLP).
        {
            let (normed, qkv_w_trf) =
                rms_norm_64_dm_with_sub(device, &x_dm, &in_norm_dm[4], waves, |d| {
                    PredDenseQkv::load_trf(d, &res_l4.qkv_w)
                });
            let (qkv_dm, (), ()) =
                PredDenseQkv::run_with_trf(device, qkv_w_trf, &normed, waves, |_| (), |_| ());
            drop(normed);
            drop(x_dm);
            qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(1)
                .to_dm_view(
                    &mut device.tdma,
                    v_dm_layers[4]
                        .view_mut()
                        .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(0),
                );
            let k_view = qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(0);
            let k_norm_view = qk_norm_dm[4]
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            head_norm_only_to_slot(device, k_view, k_norm_view, &mut k_dm_layers[4]);
            drop(qkv_dm);
        }

        // ---- Steps 1..=15: SPM gather -> 5 interleaved DM/streamed layers -> head -> sample ----
        let mut out_codes_dm: DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![Steps15, 1 # 8]> =
            DmTensor::new();

        // Hoist 256-slice sampler tables, scalars, and all `[15, 32]` uniforms ONCE across all 15 steps.
        let ranks_dm256: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> =
            pred.ranks.to_dm(&mut device.tdma);
        let salts_dm256: DmTensor<i32, Chip, SampleCluster, SampleSlices256, SamplePart256> =
            pred.gumbel_salts.to_dm(&mut device.tdma);
        let k_pad_hbm: HbmTensor<i32, Chip, m![1 # 8]> = k_steps.to_hbm(&mut device.tdma);
        let k_dm256: DmTensor<i32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> =
            k_pad_hbm.to_dm(&mut device.tdma);
        let inv_t_pad_hbm: HbmTensor<f32, Chip, m![1 # 8]> = inv_temp.to_hbm(&mut device.tdma);
        let inv_t_dm256: DmTensor<f32, Chip, SampleCluster, SampleSlices256, m![1 # 8]> =
            inv_t_pad_hbm.to_dm(&mut device.tdma);
        let uniforms_all_dm: DmTensor<
            f32,
            Chip,
            SampleCluster,
            SampleSlices256,
            m![Steps15, Lanes8],
        > = uniforms_vec8.to_dm(&mut device.tdma);
        let uniforms_i32_l8: DmTensor<
            i32,
            Chip,
            SampleCluster,
            SampleSlices256,
            m![Steps15, Lanes8],
        > = device
            .main
            .begin(uniforms_all_dm.view())
            .fetch::<m![Steps15], m![Lanes8]>()
            .collect::<m![Steps15], m![Lanes8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_reinterpret::<i32>()
            .vector_final()
            .commit_trim::<m![Lanes8]>()
            .commit();
        drop(uniforms_all_dm);
        // SAFETY: `Lanes8 == Codebook % 8 == 8` with identical uniform bits across all 8 lanes.
        let uniforms_i32_all_dm: DmTensor<
            i32,
            Chip,
            SampleCluster,
            SampleSlices256,
            m![Steps15, Codebook % 8],
        > = unsafe { uniforms_i32_l8.reshape() };
        let k_steps_val = k_steps.extent::<m![51]>();
        let apply_top_p_val = apply_top_p.extent::<m![2]>();

        let firsts_dm: DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> =
            firsts.to_dm(&mut device.tdma);
        let mut next_pos_spm: SpmTensor<i32, Chip, SampleCluster, m![1 # 4], m![HalfBatch]> =
            firsts_dm.to_spm(&mut device.tdma);
        let mut base_dm: DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> = device
            .main
            .begin(firsts_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_fxp(FxpBinaryOp::AddFxp, const { Talked::SIZE as i32 })
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        #[allow(clippy::too_many_arguments)]
        fn run_decode_resident<N1, N2>(
            device: &mut Device,
            layer: &ResidentPredLayer,
            k_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            v_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            step: usize,
            h_dm: PredHidDm,
            in_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            post_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            qk_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]>,
            low_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![Seq16 = 1 # 16, OutputHalf, HalfHead],
            >,
            high_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![Seq16 = 1 # 16, OutputHalf, HalfHead],
            >,
            mask_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![MaskStep = 1 # 16, Seq16],
            >,
            waves: usize,
            prefetch_gu: impl FnOnce(&mut Device) -> N1,
            prefetch_down: impl FnOnce(&mut Device) -> N2,
        ) -> (PredHidDm, N1, N2) {
            let (normed, qkv_w_trf) =
                rms_norm_64_dm_with_sub(device, &h_dm, in_norm_w, waves, |d| {
                    PredDenseQkv::load_trf(d, &layer.qkv_w)
                });
            let (qkv_dm, (), ()) =
                PredDenseQkv::run_with_trf(device, qkv_w_trf, &normed, waves, |_| (), |_| ());
            drop(normed);
            qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(1)
                .to_dm_view(
                    &mut device.tdma,
                    v_slot
                        .view_mut()
                        .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(step),
                );
            let qkv_flat_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![QkvHeads4, Head],
            > = unsafe { qkv_dm.view().reshape() };
            // SAFETY: first 3 heads `[Q0, Q1, K]` of `[QkvHeads4, Head]` match `[QkvHeads3 # 4, Head]`.
            let qkv3_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![QkvHeads3 # 4, Head],
            > = unsafe {
                qkv_flat_view
                    .tile::<m![QkvHeads4], 3, m![QkvHeads4 = 3 # 4, Head]>(0)
                    .reshape()
            };
            let qk_rot_dm =
                head_norm_rope_3_dm(device, qkv3_view, qk_norm_w.view(), low_view, high_view);
            drop(qkv_dm);
            // Resident layers have idle TDMA during attention; write K slot directly via TDMA (0 VE passes).
            qk_rot_dm
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2)
                .to_dm_view(
                    &mut device.tdma,
                    k_slot
                        .view_mut()
                        .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(step),
                );
            // SAFETY: first 2 heads `[Q0, Q1]` of `[QkvHeads3, Head]` match `[PredGroups # 3, Head]`.
            let q_rot_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![PredGroups # 3, Head],
            > = unsafe {
                qk_rot_dm
                    .view()
                    .tile::<m![QkvHeads3], 2, m![QkvHeads3 = 2 # 3, Head]>(0)
                    .reshape()
            };
            let (attn_dm, o_w_trf) =
                pred_attend_dm_with_sub(device, q_rot_view, k_slot, v_slot, mask_view, |d| {
                    PredDenseResidual::<PredQueries>::load_trf(d, &layer.o_w)
                });
            drop(qk_rot_dm);

            let (h_mid, ()) = PredDenseResidual::<PredQueries>::run_with_trf_attn(
                device,
                o_w_trf,
                &attn_dm,
                &h_dm,
                waves,
                |_| (),
            );
            drop(attn_dm);
            drop(h_dm);
            let (normed2, gu_w_trf) =
                rms_norm_64_dm_with_sub(device, &h_mid, post_norm_w, waves, |d| {
                    PredDenseSwiGlu::load_trf(d, &layer.gu_w)
                });
            let (gated, n1) =
                PredDenseSwiGlu::run_with_trf(device, gu_w_trf, &normed2, waves, prefetch_gu);
            drop(normed2);
            let (out, n2) = PredDenseResidual::<PredInter>::run_resident_gated(
                device,
                &layer.down_w,
                gated,
                &h_mid,
                waves,
                prefetch_down,
            );
            (out, n1, n2)
        }

        #[allow(clippy::too_many_arguments)]
        fn run_decode_streamed<N>(
            device: &mut Device,
            layer: &FastPredLayer,
            k_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            v_slot: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]>,
            step: usize,
            h_dm: PredHidDm,
            qkv_w: PredQkvWeightDm,
            o_w: PredResWeightDm<PredQueries>,
            in_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            post_norm_w: &DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart>,
            qk_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![QkvHeads3, Head]>,
            low_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![Seq16 = 1 # 16, OutputHalf, HalfHead],
            >,
            high_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![Seq16 = 1 # 16, OutputHalf, HalfHead],
            >,
            mask_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![MaskStep = 1 # 16, Seq16],
            >,
            waves: usize,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (PredHidDm, N) {
            let (normed, qkv_w_trf) =
                rms_norm_64_dm_with_sub(device, &h_dm, in_norm_w, waves, |d| {
                    PredDenseQkv::stage_trf(d, qkv_w)
                });
            // Stage `o_w` -> `o_w_trf` right after `qkv_w_trf` drops, overlapping with `copy_qkv_out`
            // and freeing `o_w` (`16 KB`) before `gate_up` DMA (`48 KB`) starts!
            let (qkv_dm, (), o_w_trf) = PredDenseQkv::run_with_trf(
                device,
                qkv_w_trf,
                &normed,
                waves,
                |_| (),
                |d| PredDenseResidual::<PredQueries>::stage_trf(d, o_w),
            );
            drop(normed);

            qkv_dm
                .view()
                .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>(1)
                .to_dm_view(
                    &mut device.tdma,
                    v_slot
                        .view_mut()
                        .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(step),
                );
            // Launch `gate_up` weight DMA (`12 MB`) NOW, overlapped 100% with Q/K RoPE + DM attention!
            let gu_w = layer.gate_up_proj.stage_weight(device);

            let qkv_flat_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![QkvHeads4, Head],
            > = unsafe { qkv_dm.view().reshape() };
            let qkv3_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![QkvHeads3 # 4, Head],
            > = unsafe {
                qkv_flat_view
                    .tile::<m![QkvHeads4], 3, m![QkvHeads4 = 3 # 4, Head]>(0)
                    .reshape()
            };
            let qk_rot_dm =
                head_norm_rope_3_dm(device, qkv3_view, qk_norm_w.view(), low_view, high_view);
            drop(qkv_dm);
            let k_rot_view = qk_rot_dm
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            write_head_view_to_slot(device, k_rot_view, k_slot, step);
            let q_rot_view: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                AttnSlices,
                m![PredGroups # 3, Head],
            > = unsafe {
                qk_rot_dm
                    .view()
                    .tile::<m![QkvHeads3], 2, m![QkvHeads3 = 2 # 3, Head]>(0)
                    .reshape()
            };
            let (attn_dm, ()) =
                pred_attend_dm_with_sub(device, q_rot_view, k_slot, v_slot, mask_view, |_| ());
            drop(qk_rot_dm);

            let (h_mid, ()) = PredDenseResidual::<PredQueries>::run_with_trf_attn(
                device,
                o_w_trf,
                &attn_dm,
                &h_dm,
                waves,
                |_| (),
            );
            drop(attn_dm);
            drop(h_dm);
            let (normed2, gu_w_trf) =
                rms_norm_64_dm_with_sub(device, &h_mid, post_norm_w, waves, |d| {
                    PredDenseSwiGlu::stage_trf(d, gu_w)
                });
            let (gated, down_w) =
                PredDenseSwiGlu::run_with_trf(device, gu_w_trf, &normed2, waves, |d| {
                    layer.down_proj.stage_weight(d)
                });
            drop(normed2);
            PredDenseResidual::<PredInter>::run_staged_gated(
                device,
                down_w,
                gated,
                &h_mid,
                waves,
                prefetch_next,
            )
        }

        for step in 1..Seq16::SIZE {
            let h_gather_dm: DmTensor<
                bf16,
                Chip,
                SampleCluster,
                m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, 1 # 8],
                m![PredHidden],
            > = projected_table
                .gather::<m![ProjectedRows], m![PredHidden]>()
                .by_positions::<m![HalfBatch]>(&next_pos_spm)
                .to_dm(&mut device.tdma);
            let mut h_dm: PredHidDm = DmTensor::new();

            macro_rules! copy_gather_q {
                ($h:expr, $q:expr) => {
                    h_gather_dm
                        .view()
                        .slice_tile::<
                            m![HalfBatch / 16],
                            1,
                            m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, 1 # 8],
                        >($h)
                        .slice_tile::<
                            m![HalfBatch % 16 / 8],
                            1,
                            m![
                                HalfBatch / 16 = 1 # 2,
                                HalfBatch % 16 / 8 = 1 # 2,
                                HalfBatch % 8,
                                1 # 8
                            ],
                        >($q)
                        .to_dm_view(
                            &mut device.tdma,
                            h_dm.view_mut()
                                .tile::<
                                    m![HalfBatch / 16],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 #{!} 2,
                                        HalfBatch % 16 / 8,
                                        HalfBatch % 8,
                                        PredHidden % 64
                                    ],
                                >($h)
                                .tile::<
                                    m![HalfBatch % 16 / 8],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 #{!} 2,
                                        HalfBatch % 16 / 8 = 1 #{!} 2,
                                        HalfBatch % 8,
                                        PredHidden % 64
                                    ],
                                >($q),
                        );
                };
            }
            macro_rules! copy_gather_h {
                ($h:expr) => {
                    h_gather_dm
                        .view()
                        .slice_tile::<
                            m![HalfBatch / 16],
                            1,
                            m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8, 1 # 8],
                        >($h)
                        .to_dm_view(
                            &mut device.tdma,
                            h_dm.view_mut().tile::<
                                m![HalfBatch / 16],
                                1,
                                m![
                                    HalfBatch / 16 = 1 #{!} 2,
                                    HalfBatch % 16 / 8,
                                    HalfBatch % 8,
                                    PredHidden % 64
                                ],
                            >($h),
                        );
                };
            }

            if waves <= 1 {
                copy_gather_q!(0, 0);
            } else if waves <= 2 {
                copy_gather_h!(0);
            } else if waves == 3 {
                let g_w4: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    SampleCluster,
                    m![HalfBatch / 8, HalfBatch % 8, 1 # 8],
                    m![PredHidden],
                > = unsafe { h_gather_dm.view().reshape() };
                let h_w4: DmTensorViewMut<
                    '_,
                    bf16,
                    Chip,
                    PredCluster,
                    PredHidRed,
                    m![HalfBatch / 8, HalfBatch % 8, PredHidden % 64],
                > = unsafe { h_dm.view_mut().reshape() };
                g_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, 1 # 8]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        h_w4.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, PredHidden % 64]>(0),
                    );
            } else {
                h_gather_dm
                    .view()
                    .to_dm_view(&mut device.tdma, h_dm.view_mut());
            }
            drop(h_gather_dm);

            let low_view = rope_low_all_dm
                .view()
                .tile::<m![Seq16], 1, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>(step);
            let high_view = rope_high_all_dm
                .view()
                .tile::<m![Seq16], 1, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>(step);
            let mask_view = causal_masks_all_dm
                .view()
                .tile::<m![MaskStep], 1, m![MaskStep = 1 # 16, Seq16]>(step);

            let (h_dm, l1_qkv_w, l1_o_w) = run_decode_resident(
                device,
                &res_l0,
                &mut k_dm_layers[0],
                &mut v_dm_layers[0],
                step,
                h_dm,
                &in_norm_dm[0],
                &post_norm_dm[0],
                &qk_norm_dm[0],
                low_view.clone(),
                high_view.clone(),
                mask_view.clone(),
                waves,
                |d| pred.layers[1].qkv_proj.stage_weight(d),
                |d| pred.layers[1].o_proj.stage_weight(d),
            );
            let (h_dm, ()) = run_decode_streamed(
                device,
                &pred.layers[1],
                &mut k_dm_layers[1],
                &mut v_dm_layers[1],
                step,
                h_dm,
                l1_qkv_w,
                l1_o_w,
                &in_norm_dm[1],
                &post_norm_dm[1],
                &qk_norm_dm[1],
                low_view.clone(),
                high_view.clone(),
                mask_view.clone(),
                waves,
                |_| (),
            );
            let (h_dm, l3_qkv_w, l3_o_w) = run_decode_resident(
                device,
                &res_l2,
                &mut k_dm_layers[2],
                &mut v_dm_layers[2],
                step,
                h_dm,
                &in_norm_dm[2],
                &post_norm_dm[2],
                &qk_norm_dm[2],
                low_view.clone(),
                high_view.clone(),
                mask_view.clone(),
                waves,
                |d| pred.layers[3].qkv_proj.stage_weight(d),
                |d| pred.layers[3].o_proj.stage_weight(d),
            );
            let (h_dm, ()) = run_decode_streamed(
                device,
                &pred.layers[3],
                &mut k_dm_layers[3],
                &mut v_dm_layers[3],
                step,
                h_dm,
                l3_qkv_w,
                l3_o_w,
                &in_norm_dm[3],
                &post_norm_dm[3],
                &qk_norm_dm[3],
                low_view.clone(),
                high_view.clone(),
                mask_view.clone(),
                waves,
                |_| (),
            );
            let (h_last, head_w, ()) = run_decode_resident(
                device,
                &res_l4,
                &mut k_dm_layers[4],
                &mut v_dm_layers[4],
                step,
                h_dm,
                &in_norm_dm[4],
                &post_norm_dm[4],
                &qk_norm_dm[4],
                low_view,
                high_view,
                mask_view,
                waves,
                |d| PredDenseLmHead::stage_weight(&pred.lm_heads[step - 1], d),
                |_| (),
            );

            let (h_final_dm, head_w_trf) =
                rms_norm_64_dm_with_sub(device, &h_last, &final_norm_w, waves, |d| {
                    PredDenseLmHead::stage_trf(d, head_w)
                });
            drop(h_last);
            let logits_out_dm =
                PredDenseLmHead::run_with_trf(device, head_w_trf, &h_final_dm, waves);
            drop(h_final_dm);

            let code_dm: DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> =
                if apply_top_p_val == 0 {
                    let mut logits_split: DmTensor<
                        bf16,
                        Chip,
                        SampleCluster,
                        SampleSlices256Split,
                        SamplePart256,
                    > = DmTensor::new();

                    macro_rules! copy_logits_q {
                        ($h:expr, $q:expr) => {
                            logits_out_dm
                                .view()
                                .tile::<
                                    m![HalfBatch / 16],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8,
                                        HalfBatch % 8,
                                        Codebook % 64
                                    ],
                                >($h)
                                .tile::<
                                    m![HalfBatch % 16 / 8],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8 = 1 # 2,
                                        HalfBatch % 8,
                                        Codebook % 64
                                    ],
                                >($q)
                                .to_dm_view(
                                    &mut device.tdma,
                                    logits_split
                                        .view_mut()
                                        .slice_tile::<
                                            m![HalfBatch / 16],
                                            1,
                                            m![
                                                HalfBatch / 16 = 1 #{!} 2,
                                                HalfBatch % 16 / 8,
                                                HalfBatch % 8,
                                                Codebook / 256
                                            ],
                                        >($h)
                                        .slice_tile::<
                                            m![HalfBatch % 16 / 8],
                                            1,
                                            m![
                                                HalfBatch / 16 = 1 #{!} 2,
                                                HalfBatch % 16 / 8 = 1 #{!} 2,
                                                HalfBatch % 8,
                                                Codebook / 256
                                            ],
                                        >($q),
                                );
                        };
                    }
                    macro_rules! copy_logits_h {
                        ($h:expr) => {
                            logits_out_dm
                                .view()
                                .tile::<
                                    m![HalfBatch / 16],
                                    1,
                                    m![
                                        HalfBatch / 16 = 1 # 2,
                                        HalfBatch % 16 / 8,
                                        HalfBatch % 8,
                                        Codebook % 64
                                    ],
                                >($h)
                                .to_dm_view(
                                    &mut device.tdma,
                                    logits_split.view_mut().slice_tile::<
                                        m![HalfBatch / 16],
                                        1,
                                        m![
                                            HalfBatch / 16 = 1 #{!} 2,
                                            HalfBatch % 16 / 8,
                                            HalfBatch % 8,
                                            Codebook / 256
                                        ],
                                    >($h),
                                );
                        };
                    }

                    if waves <= 1 {
                        copy_logits_q!(0, 0);
                    } else if waves <= 2 {
                        copy_logits_h!(0);
                    } else if waves == 3 {
                        let lo_w4: DmTensorView<
                            '_,
                            bf16,
                            Chip,
                            PredCluster,
                            m![Codebook / 64, 1 # 8],
                            m![HalfBatch / 8, HalfBatch % 8, Codebook % 64],
                        > = unsafe { logits_out_dm.view().reshape() };
                        let ls_w4: DmTensorViewMut<
                            '_,
                            bf16,
                            Chip,
                            SampleCluster,
                            m![HalfBatch / 8, HalfBatch % 8, Codebook / 256],
                            SamplePart256,
                        > = unsafe { logits_split.view_mut().reshape() };
                        lo_w4
                            .tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, HalfBatch % 8, Codebook % 64]>(0)
                            .to_dm_view(
                                &mut device.tdma,
                                ls_w4.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8, Codebook / 256]>(0),
                            );
                    } else {
                        logits_out_dm
                            .view()
                            .to_dm_view(&mut device.tdma, logits_split.view_mut());
                    }
                    drop(logits_out_dm);
                    let logits_dm: DmTensor<
                        bf16,
                        Chip,
                        SampleCluster,
                        SampleSlices256,
                        SamplePart256,
                    > = unsafe { logits_split.reshape() };
                    let u_step_view = uniforms_i32_all_dm
                        .view()
                        .tile::<m![Steps15], 1, m![Steps15 = 1 # 15, Codebook % 8]>(step - 1);
                    sample_topk50_256(
                        device,
                        &logits_dm,
                        u_step_view,
                        k_steps_val,
                        &k_dm256,
                        &inv_t_dm256,
                        &ranks_dm256,
                        &salts_dm256,
                    )
                } else {
                    let logits64: HbmTensor<bf16, Chip, m![HalfBatch, Codebook]> =
                        logits_out_dm.to_hbm(&mut device.tdma);
                    let mut u64: HbmTensor<f32, Chip, m![HalfBatch]> = HbmTensor::new();
                    uniforms
                        .view()
                        .tile::<m![Steps15], 1, m![Steps15 = 1 # 15, HalfBatch]>(step - 1)
                        .to_hbm_view(&mut device.tdma, u64.view_mut());
                    let sampled_hbm = Op::forward(
                        &SampleTopK50,
                        &mut *device,
                        (
                            &logits64,
                            &u64,
                            inv_temp,
                            top_p,
                            k_steps,
                            apply_top_p,
                            k_mask,
                            &pred.ranks,
                            &pred.gumbel_salts,
                        ),
                    );
                    sampled_hbm.to_dm(&mut device.tdma)
                };

            code_dm.view().to_dm_view(
                &mut device.tdma,
                out_codes_dm
                    .view_mut()
                    .tile::<m![Steps15], 1, m![Steps15 = 1 #{!} 15, 1 # 8]>(step - 1),
            );
            if step + 1 < Seq16::SIZE {
                let base_vrf: VrfTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> = device
                    .sub
                    .begin(base_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let pos_dm: DmTensor<i32, Chip, SampleCluster, SampleRedOne, m![1 # 8]> = device
                    .main
                    .begin(code_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                next_pos_spm = pos_dm.to_spm(&mut device.tdma);
                base_dm = device
                    .main
                    .begin(base_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, const { Codebook::SIZE as i32 })
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            }
        }
        drop(res_l0);
        drop(res_l2);
        drop(res_l4);

        out_codes_dm.to_hbm(&mut device.tdma)
    }
}

/// 1-cluster `small_to_mtp_projection` launch for pre-projecting `128`-row blocks of `codecs`.
#[derive(DeviceSend)]
pub struct ProjectTablePe4Launch<'a>(pub &'a SingleLinear1024Pe4<Text>);

impl<X> !Op<X> for ProjectTablePe4Launch<'_> {}

impl<'x, R: AxisName, E> Module<&'x HbmTensor<bf16, Chip, m![R, Text]>, E, &mut ()>
    for ProjectTablePe4Launch<'_>
{
    type Output = HbmTensor<bf16, Chip, m![R, PredHidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![R, Text]>,
    ) -> Self::Output {
        let out: HbmTensor<bf16, Chip, m![R, Half1024]> = self.0.run(device, input);
        // SAFETY: `Half1024 == PredHidden == 1024`.
        unsafe { out.reshape() }
    }
}
