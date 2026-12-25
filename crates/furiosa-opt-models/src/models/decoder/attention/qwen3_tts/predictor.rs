//! Single-launch 16-step Qwen3-TTS code predictor with 1-pass `CausalDense1`/`CausalDense1Residual`/
//! `CausalDense1SwiGlu` projections (256/256 slices, zero cluster sync), 256-slice `rms_norm_64`,
//! fused DM `HeadNormRope`, contiguous `[HalfBatch, PredKvHeads, Seq16, Head]` dense KV cache,
//! and on-device greedy / 16-bit binary-search Top-K + Gumbel-Max / Top-P sampling.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::Head;
use super::codec::{CausalConv, CausalDense1};
use super::{Codebook, EPSILON, GROUPS, Talked, Text};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::index::gather::Gather;
use crate::ops::normalization::{Lanes, RmsNorm, Root, Scale, Squares};
use crate::ops::pointwise::add::Add;
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    PredBatch = 128,
    HalfBatch = 64,
    BatchHalves = 2,
    Tile32 = 32,
    Tap1 = 1,
    NormGroups = 8,
    GateUpSplit = 2,
    RowHalves = 2,
    PredHidden = 1024,
    PredQueries = 2048,
    PredKvWidth = 1024,
    PredQkv = 4096,
    QkvQuarters = 4,
    PredInter = 3072,
    PredGateUp = 6144,
    PredKvHeads = 8,
    PredQHeads = 16,
    PredGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    Seq16 = 16,
    Steps15 = 15,
    PredLayers = 5,
    ProjectedRows = 31744,
    TopK50 = 50
];

const _: () = assert!(ProjectedRows::SIZE == Talked::SIZE + (GROUPS - 1) * Codebook::SIZE);
const _: () = assert!(PredBatch::SIZE == BatchHalves::SIZE * HalfBatch::SIZE);

const MASKED_ATTN: f32 = -1e4;
/// Strictly below any valid 17-bit-score key (valid keys lie in `[-2^27, +2^27)`, differences in
/// `(-2^28, +2^28)`, so `(dist | MASKED_KEY) + previous` stays in `[-4.5*2^28, -2.5*2^28)` — never
/// overflowing `i32` and strictly below every valid key).
const MASKED_KEY: i32 = -(1 << 30);
const ROPE_THETA: f64 = 1_000_000.0;

pub type PredNorm = RmsNorm<PredHidden, { EPSILON }, Chip>;

// --- Single-pass cluster-local BF16 projections with Broadcast1 + pipelined weight DMA prefetch ---

type PredCluster = m![HalfBatch / 32];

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

/// Block-contiguous QKV output `[HalfBatch / 32, PredQkv / 128, HalfBatch % 32, PredQkv % 128]`
/// (`32` slices x `8 KB` linear stores, `PredQkv % 128 == Head`).
type QkvBlk = m![HalfBatch / 32, PredQkv / 128, HalfBatch % 32, PredQkv % 128];

/// Block-contiguous gated MLP output `[HalfBatch / 32, PredInter / 96, HalfBatch % 32, PredInter % 96]`
/// (`32` slices x `6 KB` linear stores, eliminating `8.8 us` strided writes).
type GatedBlk = m![
    HalfBatch / 32,
    PredInter / 96,
    HalfBatch % 32,
    PredInter % 96
];

type PredQkvWeightDm = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128],
    m![PredQkv % 128, PredHidden % 128],
>;

type PredLmHeadWeightDm = DmTensor<
    bf16,
    Chip,
    PredCluster,
    m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128],
    m![Codebook % 64, PredHidden % 128],
>;

/// 1-pass QKV projection `[HalfBatch, PredHidden(1024)] -> QkvBlk` (`32` blocks of `128` x `8`
/// input parts of `128` = `256` slices/cluster, `Broadcast1(4, 8)` -> `InnerTime=64`, zero bias,
/// 8-way fused reduce, contiguous 8 KB block output).
#[derive(DeviceSend)]
pub struct PredDenseQkv {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredQkv / 128,
            PredHidden / 128,
            PredQkv % 128,
            PredHidden % 128
        ],
    >,
}

impl PredDenseQkv {
    fn pack(cx: &mut Context<'_>, coeff: impl Fn(usize, usize) -> f32) -> Result<Self, LoadError> {
        let mut packed = Vec::with_capacity(PredQkv::SIZE * PredHidden::SIZE);
        for b in 0..(PredQkv::SIZE / 128) {
            for ch in 0..(PredHidden::SIZE / 128) {
                for w in 0..128 {
                    let out = b * 128 + w;
                    for p in 0..128 {
                        packed.push(bf16::from_f32(coeff(out, ch * 128 + p)));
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
                        PredQkv % 128,
                        PredHidden % 128
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> PredQkvWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }

    fn run_staged<N>(
        &self,
        device: &mut Device,
        w_dm: PredQkvWeightDm,
        input: &HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, QkvBlk>, N) {
        type Sl = m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128];
        type SrcSl = m![PredQkv / 512, HalfBatch % 32 % 4, PredHidden / 128];
        type Red = m![PredQkv / 128, 1 # 8];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            PredCluster,
            Sl,
            m![PredQkv % 8],
            m![PredQkv % 128 / 8, PredHidden % 128 / 16, PredHidden % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .collect::<
                m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128 / 16],
                m![PredHidden % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        let x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![HalfBatch % 32 / 4, PredHidden % 128],
        > = input.to_dm(&mut device.tdma);
        let next = prefetch(device);

        let out_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 4, HalfBatch % 32 % 4, PredQkv % 128],
        > = device
            .main
            .begin(x_src.view())
            .fetch::<m![HalfBatch % 32 / 4, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .switch::<Sl, m![HalfBatch % 32 / 4, PredHidden % 128 / 16, HalfBatch % 32 % 4]>(
                SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 8,
                },
            )
            .collect::<
                m![HalfBatch % 32 / 4, PredHidden % 128 / 16, HalfBatch % 32 % 4],
                m![PredHidden % 16 # 16],
            >()
            .contract_outer::<
                m![
                    HalfBatch % 32 / 4,
                    PredHidden % 128 / 16,
                    HalfBatch % 32 % 4,
                    PredQkv % 128 / 8
                ],
                m![PredHidden % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![HalfBatch % 32 / 4, HalfBatch % 32 % 4, PredQkv % 128 / 8]>()
            .contract_lane::<
                m![HalfBatch % 32 / 4, HalfBatch % 32 % 4, PredQkv % 128 / 8],
                m![PredQkv % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Red,
                m![HalfBatch % 32 / 4, HalfBatch % 32 % 4, PredQkv % 128 / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![PredQkv % 8 # 16]>()
            .commit_trim::<m![PredQkv % 8]>()
            .commit();

        (out_dm.to_hbm(&mut device.tdma), next)
    }
}

/// 1-pass LM head weight `[Codebook / 64, PredHidden / 128, Codebook % 64, PredHidden % 128]`
/// stored directly as `HbmTensor` so `Slice<PredLmHeadWeight>` implements `DeviceSend`.
pub type PredLmHeadWeight = HbmTensor<
    bf16,
    Chip,
    m![
        Codebook / 64,
        PredHidden / 128,
        Codebook % 64,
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
                for w in 0..64 {
                    let out = b * 64 + w;
                    for p in 0..128 {
                        packed.push(bf16::from_f32(coeff(out, ch * 128 + p)));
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
                    Codebook % 64,
                    PredHidden % 128
                ],
            >::from_vec(packed),
        )
    }

    fn stage_weight(weight: &PredLmHeadWeight, device: &mut Device) -> PredLmHeadWeightDm {
        weight.to_dm(&mut device.tdma)
    }

    fn run_staged(
        device: &mut Device,
        w_dm: PredLmHeadWeightDm,
        input: &HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
    ) -> HbmTensor<bf16, Chip, m![HalfBatch, Codebook]> {
        type Sl = m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128];
        type SrcSl = m![Codebook / 512, HalfBatch % 32 % 8, PredHidden / 128];
        type Red = m![Codebook / 64, 1 # 8];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            PredCluster,
            Sl,
            m![Codebook % 8],
            m![Codebook % 64 / 8, PredHidden % 128 / 16, PredHidden % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .collect::<
                m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128 / 16],
                m![PredHidden % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        let x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![HalfBatch % 32 / 8, PredHidden % 128],
        > = input.to_dm(&mut device.tdma);

        let out_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, Codebook % 64],
        > = device
            .main
            .begin(x_src.view())
            .fetch::<m![HalfBatch % 32 / 8, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .switch::<Sl, m![HalfBatch % 32 / 8, PredHidden % 128 / 16, HalfBatch % 32 % 8]>(
                SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 8,
                },
            )
            .collect::<
                m![HalfBatch % 32 / 8, PredHidden % 128 / 16, HalfBatch % 32 % 8],
                m![PredHidden % 16 # 16],
            >()
            .contract_outer::<
                m![
                    HalfBatch % 32 / 8,
                    PredHidden % 128 / 16,
                    HalfBatch % 32 % 8,
                    Codebook % 64 / 8
                ],
                m![PredHidden % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, Codebook % 64 / 8]>()
            .contract_lane::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, Codebook % 64 / 8],
                m![Codebook % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Red,
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, Codebook % 64 / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Codebook % 8 # 16]>()
            .commit_trim::<m![Codebook % 8]>()
            .commit();

        out_dm.to_hbm(&mut device.tdma)
    }
}

/// 1-pass residual projection `[HalfBatch, In] + residual -> [HalfBatch, PredHidden(1024)]`
/// (`16` output blocks of `64` x `16` input parts, `Broadcast1(8, 16)` -> `InnerTime=64`, zero
/// bias, fused single-pass FP32 residual add directly from `res_vrf`, 1 TuExec instead of 5).
#[derive(DeviceSend)]
pub struct PredDenseResidual<In: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![PredHidden / 64, In / ({ SixteenthOf<In> }), PredHidden % 64, In % ({ SixteenthOf<In> })],
    >,
}

impl<In: AxisName> PredDenseResidual<In> {
    fn pack(cx: &mut Context<'_>, coeff: impl Fn(usize, usize) -> f32) -> Result<Self, LoadError> {
        let part = In::SIZE / 16;
        let mut packed = Vec::with_capacity(PredHidden::SIZE * In::SIZE);
        for b in 0..(PredHidden::SIZE / 64) {
            for ch in 0..16 {
                for w in 0..64 {
                    let out = b * 64 + w;
                    for p in 0..part {
                        packed.push(bf16::from_f32(coeff(out, ch * part + p)));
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
                        PredHidden % 64,
                        In % ({ SixteenthOf<In> })
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(
        &self,
        device: &mut Device,
    ) -> DmTensor<
        bf16,
        Chip,
        PredCluster,
        m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })],
        m![PredHidden % 64, In % ({ SixteenthOf<In> })],
    > {
        self.weight.to_dm(&mut device.tdma)
    }

    fn run_staged_rowmajor<N>(
        &self,
        device: &mut Device,
        w_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })],
            m![PredHidden % 64, In % ({ SixteenthOf<In> })],
        >,
        input: &HbmTensor<bf16, Chip, m![HalfBatch, In]>,
        residual: &HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>, N) {
        type Sl<In> = m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })];
        type SrcSl<In> = m![PredHidden / 512, HalfBatch % 32 % 8, In / ({ SixteenthOf<In> })];
        type Red = m![PredHidden / 64, 1 # 16];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            PredCluster,
            Sl<In>,
            m![PredHidden % 8],
            m![PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16]>()
            .collect::<
                m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16],
                m![In % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        let res_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64],
        > = residual.to_dm(&mut device.tdma);
        let x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl<In>,
            m![HalfBatch % 32 / 8, In % ({ SixteenthOf<In> })],
        > = input.to_dm(&mut device.tdma);
        let next = prefetch(device);

        let res_vrf: VrfTensor<
            f32,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64],
        > = device
            .sub
            .begin(res_dm.view())
            .fetch::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 16], m![PredHidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
            .to_vrf();

        let out_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64],
        > = device
            .main
            .begin(x_src.view())
            .fetch::<m![HalfBatch % 32 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16]>()
            .switch::<Sl<In>, m![HalfBatch % 32 / 8, In % ({ SixteenthOf<In> }) / 16, HalfBatch % 32 % 8]>(
                SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 16,
                },
            )
            .collect::<
                m![HalfBatch % 32 / 8, In % ({ SixteenthOf<In> }) / 16, HalfBatch % 32 % 8],
                m![In % 16 # 16],
            >()
            .contract_outer::<
                m![
                    HalfBatch % 32 / 8,
                    In % ({ SixteenthOf<In> }) / 16,
                    HalfBatch % 32 % 8,
                    PredHidden % 64 / 8
                ],
                m![In % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8]>()
            .contract_lane::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8],
                m![PredHidden % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Red,
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 4],
                m![PredHidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
            .vector_widen_concat::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8],
                m![PredHidden % 8],
            >()
            .vector_final()
            .cast::<bf16, m![PredHidden % 8 # 16]>()
            .commit_trim::<m![PredHidden % 8]>()
            .commit();

        (out_dm.to_hbm(&mut device.tdma), next)
    }
}

impl PredDenseResidual<PredInter> {
    fn run_staged_gated<N>(
        &self,
        device: &mut Device,
        w_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            m![PredHidden / 512, PredHidden % 512 / 64, PredInter / ({ SixteenthOf<PredInter> })],
            m![PredHidden % 64, PredInter % ({ SixteenthOf<PredInter> })],
        >,
        input: &HbmTensor<bf16, Chip, GatedBlk>,
        residual: &HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>, N) {
        type Sl = m![
            PredHidden / 512,
            PredHidden % 512 / 64,
            PredInter / ({ SixteenthOf<PredInter> })
        ];
        type SrcSl = m![
            PredHidden / 512,
            HalfBatch % 32 % 8,
            PredInter / ({ SixteenthOf<PredInter> })
        ];
        type Red = m![PredHidden / 64, 1 # 16];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            PredCluster,
            Sl,
            m![PredHidden % 8],
            m![
                PredHidden % 64 / 8,
                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                PredInter % 96 / 16,
                PredInter % 16 # 16
            ],
        > = device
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
            ], m![PredInter % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        let res_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64],
        > = residual.to_dm(&mut device.tdma);
        let x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![PredInter % ({ SixteenthOf<PredInter> }) / 96, HalfBatch % 32 / 8, PredInter % 96],
        > = input.to_dm(&mut device.tdma);
        let next = prefetch(device);

        let res_vrf: VrfTensor<
            f32,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64],
        > = device
            .sub
            .begin(res_dm.view())
            .fetch::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 16], m![PredHidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
            .to_vrf();

        let out_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64],
        > = device
            .main
            .begin(x_src.view())
            .fetch::<
                m![
                    HalfBatch % 32 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16
                ],
                m![PredInter % 16],
            >()
            .switch::<
                Sl,
                m![
                    HalfBatch % 32 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16,
                    HalfBatch % 32 % 8
                ],
            >(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 16,
            })
            .collect::<
                m![
                    HalfBatch % 32 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16,
                    HalfBatch % 32 % 8
                ],
                m![PredInter % 16 # 16],
            >()
            .contract_outer::<
                m![
                    HalfBatch % 32 / 8,
                    PredInter % ({ SixteenthOf<PredInter> }) / 96,
                    PredInter % 96 / 16,
                    HalfBatch % 32 % 8,
                    PredHidden % 64 / 8
                ],
                m![PredInter % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8]>()
            .contract_lane::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8],
                m![PredHidden % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Red,
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 4],
                m![PredHidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
            .vector_widen_concat::<
                m![HalfBatch % 32 / 8, HalfBatch % 32 % 8, PredHidden % 64 / 8],
                m![PredHidden % 8],
            >()
            .vector_final()
            .cast::<bf16, m![PredHidden % 8 # 16]>()
            .commit_trim::<m![PredHidden % 8]>()
            .commit();

        (out_dm.to_hbm(&mut device.tdma), next)
    }
}

/// 1-pass Gate+Up+SwiGLU `[HalfBatch, PredHidden(1024)] -> GatedBlk` (`32` blocks of `96` gate +
/// `96` up x `8` input parts of `128`, `Broadcast1(2, 8)` -> `InnerTime=48`, 8-way fused reduce,
/// 2-half SwiGLU instead of 8-split, contiguous 6 KB block output).
#[derive(DeviceSend)]
pub struct PredDenseSwiGlu {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredInter / 96,
            PredHidden / 128,
            GateUpSplit,
            PredInter % 96,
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
                for side in 0..2 {
                    for w in 0..96 {
                        let out = b * 96 + w;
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
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        PredInter / 96,
                        PredHidden / 128,
                        GateUpSplit,
                        PredInter % 96,
                        PredHidden % 128
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(
        &self,
        device: &mut Device,
    ) -> DmTensor<
        bf16,
        Chip,
        PredCluster,
        m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128],
        m![GateUpSplit, PredInter % 96, PredHidden % 128],
    > {
        self.weight.to_dm(&mut device.tdma)
    }

    fn run_staged<N>(
        &self,
        device: &mut Device,
        w_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128],
            m![GateUpSplit, PredInter % 96, PredHidden % 128],
        >,
        input: &HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, GatedBlk>, N) {
        type Sl = m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128];
        type SrcSl = m![PredInter / 192, HalfBatch % 32 % 2, PredHidden / 128];
        type Red = m![PredInter / 96, 1 # 8];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            PredCluster,
            Sl,
            m![PredInter % 8],
            m![GateUpSplit, PredInter % 96 / 8, PredHidden % 128 / 16, PredHidden % 16 # 16],
        > = device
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
            ], m![PredHidden % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        let x_src: DmTensor<
            bf16,
            Chip,
            PredCluster,
            SrcSl,
            m![HalfBatch % 32 / 2, PredHidden % 128],
        > = input.to_dm(&mut device.tdma);
        let next = prefetch(device);

        let sum_dm: DmTensor<
            f32,
            Chip,
            PredCluster,
            Red,
            m![
                HalfBatch % 32 / 16,
                HalfBatch % 32 % 16 / 2,
                HalfBatch % 32 % 2,
                GateUpSplit,
                PredInter % 96
            ],
        > = device
            .main
            .begin(x_src.view())
            .fetch::<m![HalfBatch % 32 / 2, PredHidden % 128 / 16], m![PredHidden % 16]>()
            .switch::<Sl, m![
                HalfBatch % 32 / 2,
                PredHidden % 128 / 16,
                HalfBatch % 32 % 2
            ]>(SwitchConfig::Broadcast1 {
                slice1: 2,
                slice0: 8,
            })
            .collect::<m![
                HalfBatch % 32 / 2,
                PredHidden % 128 / 16,
                HalfBatch % 32 % 2
            ], m![PredHidden % 16 # 16]>()
            .contract_outer::<m![
                HalfBatch % 32 / 2,
                PredHidden % 128 / 16,
                HalfBatch % 32 % 2,
                GateUpSplit,
                PredInter % 96 / 8
            ], m![PredHidden % 16 # 16], _, _, _>(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![
                HalfBatch % 32 / 16,
                HalfBatch % 32 % 16 / 2,
                HalfBatch % 32 % 2,
                GateUpSplit,
                PredInter % 96 / 8
            ]>()
            .contract_lane::<m![
                HalfBatch % 32 / 16,
                HalfBatch % 32 % 16 / 2,
                HalfBatch % 32 % 2,
                GateUpSplit,
                PredInter % 96 / 8
            ], m![PredInter % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<Red, m![
                HalfBatch % 32 / 16,
                HalfBatch % 32 % 16 / 2,
                HalfBatch % 32 % 2,
                GateUpSplit,
                PredInter % 96 / 8
            ]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![PredInter % 8]>()
            .commit();

        let mut out_dm: DmTensor<
            bf16,
            Chip,
            PredCluster,
            Red,
            m![
                HalfBatch % 32 / 16,
                HalfBatch % 32 % 16 / 2,
                HalfBatch % 32 % 2,
                PredInter % 96
            ],
        > = DmTensor::new();
        #[unroll]
        for half in 0..RowHalves::SIZE {
            let up_vrf: VrfTensor<
                f32,
                Chip,
                PredCluster,
                Red,
                m![HalfBatch % 32 % 16 / 2, HalfBatch % 32 % 2, PredInter % 96],
            > = device
                .sub
                .begin(
                    sum_dm
                        .view()
                        .tile::<m![HalfBatch % 32 / 16], 1, m![
                            HalfBatch % 32 / 16 = 1 # 2,
                            HalfBatch % 32 % 16 / 2,
                            HalfBatch % 32 % 2,
                            GateUpSplit,
                            PredInter % 96
                        ]>(half)
                        .tile::<m![GateUpSplit], 1, m![
                            HalfBatch % 32 / 16 = 1 # 2,
                            HalfBatch % 32 % 16 / 2,
                            HalfBatch % 32 % 2,
                            GateUpSplit = 1 # 2,
                            PredInter % 96
                        ]>(1),
                )
                .fetch::<m![
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96 / 8
                ], m![PredInter % 8]>()
                .collect::<m![
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96 / 8
                ], m![PredInter % 8]>()
                .to_vrf();
            device
                .main
                .begin(
                    sum_dm
                        .view()
                        .tile::<m![HalfBatch % 32 / 16], 1, m![
                            HalfBatch % 32 / 16 = 1 # 2,
                            HalfBatch % 32 % 16 / 2,
                            HalfBatch % 32 % 2,
                            GateUpSplit,
                            PredInter % 96
                        ]>(half)
                        .tile::<m![GateUpSplit], 1, m![
                            HalfBatch % 32 / 16 = 1 # 2,
                            HalfBatch % 32 % 16 / 2,
                            HalfBatch % 32 % 2,
                            GateUpSplit = 1 # 2,
                            PredInter % 96
                        ]>(0),
                )
                .fetch::<m![
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96 / 8
                ], m![PredInter % 8]>()
                .collect::<m![
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96 / 8
                ], m![PredInter % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96 / 4
                ], m![PredInter % 4]>()
                .vector_silu()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                .vector_widen_concat::<m![
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96 / 8
                ], m![PredInter % 8]>()
                .vector_final()
                .cast::<bf16, m![PredInter % 8 # 16]>()
                .commit_trim::<m![PredInter % 8]>()
                .commit_view(out_dm.view_mut().tile::<m![HalfBatch % 32 / 16], 1, m![
                    HalfBatch % 32 / 16 = 1 #{!} 2,
                    HalfBatch % 32 % 16 / 2,
                    HalfBatch % 32 % 2,
                    PredInter % 96
                ]>(half));
        }

        (out_dm.to_hbm(&mut device.tdma), next)
    }
}

/// One transformer layer of the 5-layer code predictor.
#[derive(DeviceSend)]
pub struct FastPredLayer {
    pub input_layernorm: PredNorm,
    pub qkv_proj: PredDenseQkv,
    pub q_norm_w: HbmTensor<bf16, Chip, m![Head]>,
    pub k_norm_w: HbmTensor<bf16, Chip, m![Head]>,
    pub o_proj: PredDenseResidual<PredQueries>,
    pub post_attention_layernorm: PredNorm,
    pub gate_up_proj: PredDenseSwiGlu,
    pub down_proj: PredDenseResidual<PredInter>,
}

/// Persistent dense KV cache for the 5 predictor layers (`5 * 2 * 64 * 8 * 16 * 128 * 2 B = 20 MB`),
/// stored `[HalfBatch, PredKvHeads, Seq16, Head]` so each `(batch, kv_head)` slice reads all 16
/// cached steps in ONE contiguous 4 KB HBM burst.
#[derive(DeviceSend)]
pub struct PredKv {
    pub k: Slice<HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, Seq16, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, Seq16, Head]>>,
}

impl PredKv {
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

/// Complete single-launch code predictor weights and precomputed tables.
#[derive(DeviceSend)]
pub struct FastPredictor {
    pub small_to_mtp_projection: CausalConv<Text, PredHidden, Tap1>,
    pub layers: [FastPredLayer; PredLayers::SIZE],
    pub norm: PredNorm,
    pub lm_heads: Slice<PredLmHeadWeight>,
    pub rope_cos: Slice<HbmTensor<bf16, Chip, m![HalfHead]>>,
    pub rope_sin: Slice<HbmTensor<bf16, Chip, m![HalfHead]>>,
    pub causal_masks: Slice<HbmTensor<bf16, Chip, m![Seq16]>>,
    pub ranks: HbmTensor<i32, Chip, m![Codebook]>,
    pub gumbel_salts: HbmTensor<i32, Chip, m![Codebook]>,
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
        if out < PredQueries::SIZE {
            q_vec[out * PredHidden::SIZE + inp].to_f32()
        } else if out < PredQueries::SIZE + PredKvWidth::SIZE {
            k_vec[(out - PredQueries::SIZE) * PredHidden::SIZE + inp].to_f32()
        } else {
            v_vec[(out - PredQueries::SIZE - PredKvWidth::SIZE) * PredHidden::SIZE + inp].to_f32()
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

    Ok(FastPredLayer {
        input_layernorm,
        qkv_proj,
        q_norm_w: cx.field("q_norm_w", &format!("{p}.self_attn.q_norm.weight"), |cx| {
            HbmTensor::load(cx, from)
        })?,
        k_norm_w: cx.field("k_norm_w", &format!("{p}.self_attn.k_norm.weight"), |cx| {
            HbmTensor::load(cx, from)
        })?,
        o_proj,
        post_attention_layernorm,
        gate_up_proj,
        down_proj,
    })
}

impl<'a> Load<&'a Checkpoint> for FastPredictor {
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
                        let small_to_mtp_projection = CausalConv::<Text, PredHidden, Tap1>::pack(
                            cx,
                            |out, _, inp| mtp_w[out * Text::SIZE + inp].to_f32(),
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

                        let mut rope_cos = Vec::with_capacity(Seq16::SIZE);
                        let mut rope_sin = Vec::with_capacity(Seq16::SIZE);
                        for pos in 0..Seq16::SIZE {
                            let mut c = Vec::with_capacity(HalfHead::SIZE);
                            let mut s = Vec::with_capacity(HalfHead::SIZE);
                            for i in 0..HalfHead::SIZE {
                                let freq = ROPE_THETA.powf(-2.0 * (i as f64) / (Head::SIZE as f64));
                                let angle = (pos as f64) * freq;
                                c.push(bf16::from_f32(angle.cos() as f32));
                                s.push(bf16::from_f32(angle.sin() as f32));
                            }
                            rope_cos.push(HbmTensor::load(
                                cx,
                                HostTensor::<bf16, m![HalfHead]>::from_vec(c),
                            )?);
                            rope_sin.push(HbmTensor::load(
                                cx,
                                HostTensor::<bf16, m![HalfHead]>::from_vec(s),
                            )?);
                        }

                        let mut causal_masks = Vec::with_capacity(Seq16::SIZE);
                        for pos in 0..Seq16::SIZE {
                            let m: Vec<bf16> = (0..Seq16::SIZE)
                                .map(|t| bf16::from_f32(if t <= pos { 0.0 } else { MASKED_ATTN }))
                                .collect();
                            causal_masks.push(HbmTensor::load(
                                cx,
                                HostTensor::<bf16, m![Seq16]>::from_vec(m),
                            )?);
                        }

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

                        let layers: [FastPredLayer; PredLayers::SIZE] = layers
                            .try_into()
                            .unwrap_or_else(|_| unreachable!("5 predictor layers"));
                        Ok(Self {
                            small_to_mtp_projection,
                            layers,
                            norm,
                            lm_heads: Slice::from(lm_heads),
                            rope_cos: Slice::from(rope_cos),
                            rope_sin: Slice::from(rope_sin),
                            causal_masks: Slice::from(causal_masks),
                            ranks,
                            gumbel_salts,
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

/// Slice the first `HalfBatch = 64` rows out of a `PredBatch = 128`-row tensor.
fn first_half<W: AxisName>(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![PredBatch, W]>,
) -> HbmTensor<bf16, Chip, m![HalfBatch, W]> {
    // SAFETY: `PredBatch == BatchHalves * HalfBatch` (128 == 2 * 64).
    let split: HbmTensorView<'_, bf16, Chip, m![BatchHalves, HalfBatch, W]> =
        unsafe { x.view().reshape() };
    let mut out: HbmTensor<bf16, Chip, m![HalfBatch, W]> = HbmTensor::new();
    split
        .tile::<m![BatchHalves], 1, m![BatchHalves = 1 # 2, HalfBatch, W]>(0)
        .to_hbm_view(&mut device.tdma, out.view_mut());
    out
}

type NormCluster = m![HalfBatch / 32];
type NormSlices = m![HalfBatch % 32, PredHidden / 128];
type NormPart = m![PredHidden % 128];
type NormLanes = Lanes<
    m![PredHidden % 128 / 8],
    m![PredHidden % 8],
    m![PredHidden % 128 / 8, PredHidden % 8 / 4 % 2],
    m![PredHidden % 4],
>;

/// 256/256-slice per-row RmsNorm over `[HalfBatch=64, PredHidden=1024]` across both clusters
/// (`32 rows * 8 slices/row = 256 slices/cluster`, 128 contiguous features per slice, 8-way reduce).
fn rms_norm_64(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
    norm: &PredNorm,
) -> HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]> {
    let x_dm: DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart> =
        input.to_dm(&mut device.tdma);
    let mean: DmTensor<f32, Chip, NormCluster, m![HalfBatch % 32, NormGroups], m![1 # 8]> =
        Squares::<NormLanes, PredHidden, m![1], m![PredHidden / 128], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_inter_slice_reduce::<m![HalfBatch % 32, NormGroups], m![1]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: Every slice of a row holds the same reduced row mean square.
    let mean: DmTensor<f32, Chip, NormCluster, NormSlices, m![1 # 8]> = unsafe { mean.reshape() };
    let inv: VrfTensor<f32, Chip, NormCluster, NormSlices, m![1 # 8]> =
        Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    let w_dm: DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart> =
        norm.weight().tensor().to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, NormCluster, NormSlices, NormPart> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![PredHidden % 128 / 16], m![PredHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![PredHidden % 128 / 8], m![PredHidden % 8]>()
        .to_vrf();
    let out_dm: DmTensor<bf16, Chip, NormCluster, NormSlices, NormPart> =
        Scale::<NormLanes>::of(&mut device.main, x_dm.view(), &inv, &w_vrf).commit();
    out_dm.to_hbm(&mut device.tdma)
}

type AttnCluster = m![PredKvHeads / 4];
type AttnSlices = m![[PredKvHeads % 4, HalfBatch] # 256];

/// Fused per-head RmsNorm + SplitHalf RoPE entirely in on-chip DM in `AttnCluster/AttnSlices`
/// layout (`256/256` slices active for both Q and K), keeping Q DM-resident into `PredAttend`
/// and writing K directly into `PredKv`.
fn head_norm_rope_dm<Outer: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![{ Outer }, Head]>,
    w_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    cos_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    sin_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
) -> DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![{ Outer }, Head]> {
    type HeadNormLanes<O> = Lanes<
        m![{ O }, Head / 8],
        m![Head % 8],
        m![{ O }, Head / 4],
        m![Head % 4],
        m![{ O }, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![{ Outer }, 1 # 8]> =
        Squares::<HeadNormLanes<Outer>, Head, Outer, m![1], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![{ Outer }, 1 # 8]> =
        Root::<Outer, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();

    let w_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![Head]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();

    let xn_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![{ Outer }, Head]> =
        Scale::<HeadNormLanes<Outer>>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf)
            .commit();

    // SAFETY: `Head == TwoHalves * HalfHead` (128 == 2 * 64).
    let xn_halves: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![{ Outer }, TwoHalves, HalfHead],
    > = unsafe { xn_dm.reshape() };

    let cos_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![HalfHead]> = device
        .sub
        .begin(cos_dm.view())
        .fetch::<m![HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let sin_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![HalfHead]> = device
        .sub
        .begin(sin_dm.view())
        .fetch::<m![HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let hi_sin_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![{ Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(1),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    let hi_sin_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(hi_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let lo_sin_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![{ Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(0),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    let lo_sin_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(lo_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![{ Outer }, TwoHalves, HalfHead],
    > = DmTensor::new();

    // out_lo = lo * cos - hi * sin
    device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(0),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
        .vector_fp_binary(FpBinaryOp::SubF, &hi_sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .cast::<bf16, m![HalfHead % 8 # 16]>()
        .commit_trim::<m![HalfHead % 8]>()
        .commit_view(
            out_dm
                .view_mut()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 #{!} 2, HalfHead]>(0),
        );

    // out_hi = hi * cos + lo * sin
    device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(1),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &lo_sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .cast::<bf16, m![HalfHead % 8 # 16]>()
        .commit_trim::<m![HalfHead % 8]>()
        .commit_view(
            out_dm
                .view_mut()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 #{!} 2, HalfHead]>(1),
        );

    // SAFETY: `TwoHalves * HalfHead == Head`.
    unsafe { out_dm.reshape() }
}

/// Direct per-(batch, kv_head) attention over contiguous `[HalfBatch, PredKvHeads, Seq16, Head]`
/// cached keys/values taking DM-resident Q and hoisted `mask_dm`, overlapping `prefetch` (`o_proj`
/// weight DMA) with the V contraction and DM transpose.
fn pred_attend<N>(
    device: &mut Device,
    q_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups, Head]>,
    k: &HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, Seq16, Head]>,
    v: &HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, Seq16, Head]>,
    mask_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16]>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<bf16, Chip, m![HalfBatch, PredKvHeads, PredGroups, Head]>,
    N,
) {
    let k_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]> =
        k.to_dm(&mut device.tdma);
    let v_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16, Head]> =
        v.to_dm(&mut device.tdma);
    let next = prefetch(device);

    let k_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![Seq16 % 8],
        m![Seq16 / 8, Head / 16, Head % 16 # 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![Seq16 % 8, Seq16 / 8, Head / 16], m![Head % 16]>()
        .collect::<m![Seq16 % 8, Seq16 / 8, Head / 16], m![Head % 16 # 16]>()
        .to_trf();

    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![Seq16]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![Seq16 / 8], m![Seq16 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Seq16 / 8], m![Seq16 % 8]>()
        .to_vrf();

    const ATTN_SCALE: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)
    let scores: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, Seq16]> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16]>()
        .collect::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16 # 16]>()
        .contract_outer::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16 # 16], _, _, _>(&k_trf)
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

    let row_max_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, 1 # 8]> = device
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
        .commit_trim::<m![1 # 8]>()
        .commit();
    let row_max: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, 1 # 8]> = device
        .sub
        .begin(row_max_dm.view())
        .fetch::<m![PredGroups], m![1 # 8]>()
        .collect::<m![PredGroups], m![1 # 8]>()
        .to_vrf();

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

    let mass_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![PredGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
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

    let out_f32: DmTensor<
        f32,
        Chip,
        AttnCluster,
        AttnSlices,
        m![Head / 32, PredGroups # 8, Head % 32],
    > = device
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
        .commit_trim::<m![Head % 8]>()
        .commit();

    // Transpose `[Head / 32, PredGroups # 8, Head % 32]` -> contiguous `[PredGroups, Head]` in
    // DM before HBM store so TDMA issues contiguous 512 B bursts instead of strided 64 B writes.
    let out_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups, Head]> = device
        .main
        .begin(out_f32.view())
        .fetch::<m![PredGroups, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![PredGroups, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();

    (out_dm.to_hbm(&mut device.tdma), next)
}

/// Converts `codes: [HalfBatch]` into byte offsets `[HalfBatch]` for `Gather` into
/// `projected_table` (`(base_row + code) << 11`, since `PredHidden * 2 == 2048 == 1 << 11`).
#[derive(Default, Clone, Copy, DeviceSend)]
struct CodeOffsets;

type SampleCluster = m![HalfBatch / 32];
type SampleSlices = m![HalfBatch % 32 # 256];

impl<'x>
    Op<(
        &'x HbmTensor<i32, Chip, m![HalfBatch]>,
        &'x HbmTensor<i32, Chip, m![1]>,
    )> for CodeOffsets
{
    type Output = HbmTensor<i32, Chip, m![HalfBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        (codes, base_row): (
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let codes_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
            codes.to_dm(&mut device.tdma);
        let base_pad: HbmTensor<i32, Chip, m![1 # 8]> = base_row.to_hbm(&mut device.tdma);
        let base_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> =
            base_pad.to_dm(&mut device.tdma);
        let base_vrf: VrfTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
            .sub
            .begin(base_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let off_dm: DmTensor<i32, Chip, SampleCluster, SampleSlices, m![1 # 8]> = device
            .main
            .begin(codes_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf)
            .vector_fxp(FxpBinaryOp::LeftShift, 11)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        off_dm.to_hbm(&mut device.tdma)
    }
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

/// Runs all 16 autoregressive steps of the 5-layer code predictor (`pos 0..=15`) in ONE single
/// device launch with 1-pass `CausalDense1*` projections, contiguous `PredKv`, fused DM
/// `HeadNormRope`, and fast on-device Top-K sampling.
#[derive(DeviceSend)]
pub struct FastPredictorLaunch<'a>(pub &'a FastPredictor);

impl<X> !Op<X> for FastPredictorLaunch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>,
            &'x HbmTensor<bf16, Chip, m![PredBatch, Text]>,
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
        ),
        E,
        &'x mut PredKv,
    > for FastPredictorLaunch<'_>
{
    type Output = HbmTensor<i32, Chip, m![Steps15, HalfBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &'x mut PredKv,
        (
            projected_table,
            talker_hidden,
            firsts,
            uniforms,
            inv_temp,
            top_p,
            _live_count,
            k_steps,
            apply_top_p,
            k_mask,
            step_bases,
        ): (
            &'x HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>,
            &'x HbmTensor<bf16, Chip, m![PredBatch, Text]>,
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
        ),
    ) -> Self::Output {
        let pred = self.0;

        // Hoist per-layer Q/K head-norm weights ONCE across all 16 steps (`10 * 256 B = 2.5 KB/slice`),
        // eliminating 150 redundant 512-slice HBM broadcasts.
        let k_norm_dm = [
            pred.layers[0].k_norm_w.to_dm(&mut device.tdma),
            pred.layers[1].k_norm_w.to_dm(&mut device.tdma),
            pred.layers[2].k_norm_w.to_dm(&mut device.tdma),
            pred.layers[3].k_norm_w.to_dm(&mut device.tdma),
            pred.layers[4].k_norm_w.to_dm(&mut device.tdma),
        ];
        let q_norm_dm = [
            pred.layers[0].q_norm_w.to_dm(&mut device.tdma),
            pred.layers[1].q_norm_w.to_dm(&mut device.tdma),
            pred.layers[2].q_norm_w.to_dm(&mut device.tdma),
            pred.layers[3].q_norm_w.to_dm(&mut device.tdma),
            pred.layers[4].q_norm_w.to_dm(&mut device.tdma),
        ];

        // ---- Step 0: project 64 talker hidden rows and populate KV slot 0 across all 5 layers ----
        let x_in: HbmTensor<bf16, Chip, m![HalfBatch, Text]> =
            first_half(&mut *device, talker_hidden);
        let mut x: HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]> = Op::forward(
            &CausalDense1::<_, _, _, Tile32, 2> {
                conv: &pred.small_to_mtp_projection,
                tile: PhantomData,
            },
            &mut *device,
            &x_in,
        );
        let cos0_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
            pred.rope_cos[0].to_dm(&mut device.tdma);
        let sin0_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
            pred.rope_sin[0].to_dm(&mut device.tdma);

        #[allow(clippy::too_many_arguments)]
        fn run_step0_layer<N>(
            pred: &FastPredictor,
            device: &mut Device,
            kv: &mut PredKv,
            l: usize,
            x: HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
            qkv_w: PredQkvWeightDm,
            k_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
            cos0_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
            sin0_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>, N) {
            let layer = &pred.layers[l];
            let normed = rms_norm_64(&mut *device, &x, &layer.input_layernorm);
            let (qkv, ()) = layer.qkv_proj.run_staged(device, qkv_w, &normed, |_| ());
            // SAFETY: `QkvBlk == [HalfBatch/32, QkvQuarters(4), PredKvHeads(8), HalfBatch%32, Head(128)]`.
            let qkv_q: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    HalfBatch / 32,
                    QkvQuarters,
                    PredKvHeads,
                    HalfBatch % 32,
                    Head
                ],
            > = unsafe { qkv.view().reshape() };
            let k_dm_1d: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> = qkv_q
                .tile::<
                    m![QkvQuarters],
                    1,
                    m![HalfBatch / 32, QkvQuarters = 1 # 4, PredKvHeads, HalfBatch % 32, Head],
                >(2)
                .to_dm(&mut device.tdma);
            let k_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![1, Head]> =
                unsafe { k_dm_1d.reshape() };
            let k_rot_dm =
                head_norm_rope_dm::<m![1]>(&mut *device, k_dm_in, k_norm_w, cos0_dm, sin0_dm);
            let k_rot_flat: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> =
                unsafe { k_rot_dm.reshape() };
            k_rot_flat.view().to_hbm_view(
                &mut device.tdma,
                kv.k[l]
                    .view_mut()
                    .tile::<m![Seq16], 1, m![HalfBatch, PredKvHeads, Seq16 = 1 #{!} 16, Head]>(0),
            );

            let v_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> = qkv_q
                .tile::<
                    m![QkvQuarters],
                    1,
                    m![HalfBatch / 32, QkvQuarters = 1 # 4, PredKvHeads, HalfBatch % 32, Head],
                >(3)
                .to_dm(&mut device.tdma);
            v_dm.view().to_hbm_view(
                &mut device.tdma,
                kv.v[l]
                    .view_mut()
                    .tile::<m![Seq16], 1, m![HalfBatch, PredKvHeads, Seq16 = 1 #{!} 16, Head]>(0),
            );

            // Attention of 1 token against itself = V repeated across GQA groups directly from DM.
            let mut attn64_heads: HbmTensor<
                bf16,
                Chip,
                m![HalfBatch, PredKvHeads, PredGroups, Head],
            > = HbmTensor::new();
            #[unroll]
            for g in 0..PredGroups::SIZE {
                v_dm.view().to_hbm_view(
                    &mut device.tdma,
                    attn64_heads
                        .view_mut()
                        .tile::<
                            m![PredGroups],
                            1,
                            m![HalfBatch, PredKvHeads, PredGroups = 1 #{!} 2, Head],
                        >(g),
                );
            }
            let o_w = layer.o_proj.stage_weight(device);
            // SAFETY: `PredKvHeads * PredGroups * Head == PredQueries`.
            let attn64: HbmTensor<bf16, Chip, m![HalfBatch, PredQueries]> =
                unsafe { attn64_heads.reshape() };
            let (x_mid, gu_w) = layer
                .o_proj
                .run_staged_rowmajor(device, o_w, &attn64, &x, |d| {
                    layer.gate_up_proj.stage_weight(d)
                });
            let normed2 = rms_norm_64(&mut *device, &x_mid, &layer.post_attention_layernorm);
            let (gated, down_w) = layer
                .gate_up_proj
                .run_staged(device, gu_w, &normed2, |d| layer.down_proj.stage_weight(d));
            layer
                .down_proj
                .run_staged_gated(device, down_w, &gated, &x_mid, prefetch_next)
        }

        let mut qkv_w0 = pred.layers[0].qkv_proj.stage_weight(device);
        #[unroll]
        for l in 0..PredLayers::SIZE - 1 {
            let (x_next, next_qkv_w) = run_step0_layer(
                pred,
                device,
                kv,
                l,
                x,
                qkv_w0,
                &k_norm_dm[l],
                &cos0_dm,
                &sin0_dm,
                |d| pred.layers[l + 1].qkv_proj.stage_weight(d),
            );
            x = x_next;
            qkv_w0 = next_qkv_w;
        }
        let (_x_last, ()) = run_step0_layer(
            pred,
            device,
            kv,
            PredLayers::SIZE - 1,
            x,
            qkv_w0,
            &k_norm_dm[PredLayers::SIZE - 1],
            &cos0_dm,
            &sin0_dm,
            |_| (),
        );
        drop(cos0_dm);
        drop(sin0_dm);

        // ---- Steps 1..=15: gather prev code -> 5 pipelined layers -> head -> on-device sample ----
        let mut out_codes: HbmTensor<i32, Chip, m![Steps15, HalfBatch]> = HbmTensor::new();
        let mut prev_codes: HbmTensor<i32, Chip, m![HalfBatch]> = HbmTensor::new();
        firsts
            .view()
            .to_hbm_view(&mut device.tdma, prev_codes.view_mut());

        #[allow(clippy::too_many_arguments)]
        fn run_decode_layer<N>(
            pred: &FastPredictor,
            device: &mut Device,
            kv: &mut PredKv,
            step: usize,
            l: usize,
            h: HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>,
            qkv_w: PredQkvWeightDm,
            q_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
            k_norm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
            cos_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
            sin_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
            mask_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16]>,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]>, N) {
            let layer = &pred.layers[l];
            let normed = rms_norm_64(&mut *device, &h, &layer.input_layernorm);
            let (qkv, ()) = layer.qkv_proj.run_staged(device, qkv_w, &normed, |_| ());

            // SAFETY: `QkvBlk == [HalfBatch/32, TwoHalves(2), PredKvHeads(8), PredGroups(2), HalfBatch%32, Head(128)]`.
            let qkv_h: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    HalfBatch / 32,
                    TwoHalves,
                    PredKvHeads,
                    PredGroups,
                    HalfBatch % 32,
                    Head
                ],
            > = unsafe { qkv.view().reshape() };
            let q_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![PredGroups, Head]> =
                qkv_h
                    .tile::<m![TwoHalves], 1, m![
                        HalfBatch / 32,
                        TwoHalves = 1 # 2,
                        PredKvHeads,
                        PredGroups,
                        HalfBatch % 32,
                        Head
                    ]>(0)
                    .to_dm(&mut device.tdma);
            let q_rot_dm = head_norm_rope_dm::<m![PredGroups]>(
                &mut *device,
                q_dm_in,
                q_norm_w,
                cos_dm,
                sin_dm,
            );

            let qkv_q: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    HalfBatch / 32,
                    QkvQuarters,
                    PredKvHeads,
                    HalfBatch % 32,
                    Head
                ],
            > = unsafe { qkv.view().reshape() };
            let k_dm_1d: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> = qkv_q
                .tile::<
                    m![QkvQuarters],
                    1,
                    m![HalfBatch / 32, QkvQuarters = 1 # 4, PredKvHeads, HalfBatch % 32, Head],
                >(2)
                .to_dm(&mut device.tdma);
            let k_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![1, Head]> =
                unsafe { k_dm_1d.reshape() };
            let k_rot_dm =
                head_norm_rope_dm::<m![1]>(&mut *device, k_dm_in, k_norm_w, cos_dm, sin_dm);
            let k_rot_flat: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> =
                unsafe { k_rot_dm.reshape() };
            k_rot_flat.view().to_hbm_view(
                &mut device.tdma,
                kv.k[l]
                    .view_mut()
                    .tile::<m![Seq16], 1, m![HalfBatch, PredKvHeads, Seq16 = 1 #{!} 16, Head]>(
                        step,
                    ),
            );

            let v_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> = qkv_q
                .tile::<
                    m![QkvQuarters],
                    1,
                    m![HalfBatch / 32, QkvQuarters = 1 # 4, PredKvHeads, HalfBatch % 32, Head],
                >(3)
                .to_dm(&mut device.tdma);
            v_dm.view().to_hbm_view(
                &mut device.tdma,
                kv.v[l]
                    .view_mut()
                    .tile::<m![Seq16], 1, m![HalfBatch, PredKvHeads, Seq16 = 1 #{!} 16, Head]>(
                        step,
                    ),
            );

            // Attend against slots 0..=step via causal mask with DM-resident Q and prefetched o_proj.
            let (attn64_heads, o_w) =
                pred_attend(device, q_rot_dm, &kv.k[l], &kv.v[l], mask_dm, |d| {
                    layer.o_proj.stage_weight(d)
                });
            let attn64: HbmTensor<bf16, Chip, m![HalfBatch, PredQueries]> =
                unsafe { attn64_heads.reshape() };
            let (h_mid, gu_w) = layer
                .o_proj
                .run_staged_rowmajor(device, o_w, &attn64, &h, |d| {
                    layer.gate_up_proj.stage_weight(d)
                });
            let normed2 = rms_norm_64(&mut *device, &h_mid, &layer.post_attention_layernorm);
            let (gated, down_w) = layer
                .gate_up_proj
                .run_staged(device, gu_w, &normed2, |d| layer.down_proj.stage_weight(d));
            layer
                .down_proj
                .run_staged_gated(device, down_w, &gated, &h_mid, prefetch_next)
        }

        for step in 1..Seq16::SIZE {
            let offsets = Op::forward(
                &CodeOffsets,
                &mut *device,
                (&prev_codes, &step_bases[step - 1]),
            );
            let mut h: HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]> =
                Op::forward(&Gather, &mut *device, (projected_table, &offsets));
            let cos_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
                pred.rope_cos[step].to_dm(&mut device.tdma);
            let sin_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
                pred.rope_sin[step].to_dm(&mut device.tdma);
            let mask_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Seq16]> =
                pred.causal_masks[step].to_dm(&mut device.tdma);
            let mut qkv_w = pred.layers[0].qkv_proj.stage_weight(device);

            #[unroll]
            for l in 0..PredLayers::SIZE - 1 {
                let (h_next, next_qkv_w) = run_decode_layer(
                    pred,
                    device,
                    kv,
                    step,
                    l,
                    h,
                    qkv_w,
                    &q_norm_dm[l],
                    &k_norm_dm[l],
                    &cos_dm,
                    &sin_dm,
                    &mask_dm,
                    |d| pred.layers[l + 1].qkv_proj.stage_weight(d),
                );
                h = h_next;
                qkv_w = next_qkv_w;
            }
            let (h_last, head_w) = run_decode_layer(
                pred,
                device,
                kv,
                step,
                PredLayers::SIZE - 1,
                h,
                qkv_w,
                &q_norm_dm[PredLayers::SIZE - 1],
                &k_norm_dm[PredLayers::SIZE - 1],
                &cos_dm,
                &sin_dm,
                &mask_dm,
                |d| PredDenseLmHead::stage_weight(&pred.lm_heads[step - 1], d),
            );
            drop(cos_dm);
            drop(sin_dm);
            drop(mask_dm);

            let h_final = rms_norm_64(&mut *device, &h_last, &pred.norm);
            let logits64 = PredDenseLmHead::run_staged(device, head_w, &h_final);

            // Slice step's uniform draws `[HalfBatch]`.
            let mut u64: HbmTensor<f32, Chip, m![HalfBatch]> = HbmTensor::new();
            uniforms
                .view()
                .tile::<m![Steps15], 1, m![Steps15 = 1 # 15, HalfBatch]>(step - 1)
                .to_hbm_view(&mut device.tdma, u64.view_mut());

            prev_codes = Op::forward(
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
            prev_codes.view().to_hbm_view(
                &mut device.tdma,
                out_codes
                    .view_mut()
                    .tile::<m![Steps15], 1, m![Steps15 = 1 #{!} 15, HalfBatch]>(step - 1),
            );
        }

        out_codes
    }
}
