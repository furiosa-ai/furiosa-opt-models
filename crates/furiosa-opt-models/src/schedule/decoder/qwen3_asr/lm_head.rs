//! Fused streaming LM head + exact greedy argmax (`2048 -> 151,936 -> i32`, zero logit HBM writes).

use furiosa_opt_std::prelude::*;

use crate::load::{Context, Load, LoadError};
use crate::tensor::parallel::Chip;

use super::{
    ARGMAX_SCALE, AsrBatch, AsrFourWaves, AsrVocab, AsrWave8, AsrWaves8, Blk, LM_PAD_BIAS,
    LmClusters, LmInPart, LmInParts, LmOutBlocks, LmPartBlocks4, LmPassVocab, LmPasses, LmVocabPad,
    TalkHidden, TwoHalvesW,
};

type LmCl = m![LmClusters];
type LmSl = m![LmOutBlocks, LmInParts];
type LmRed = m![LmOutBlocks, 1 # 8];
type LmDm<T, Sl, E> = DmTensor<T, Chip, LmCl, Sl, E>;
pub(crate) type LmWeightDm = LmDm<bf16, LmSl, m![LmPassVocab, LmInPart]>;

/// Slice-contiguous dual-cluster streaming LM head + exact first-index greedy argmax over
/// `151,936` vocabulary tokens padded to `153,600 = 15 passes x 2 clusters x 32 blocks x 160 rows`.
///
/// Activations (`[B, 2048]`) are loaded into TRF once; each pass streams a single contiguous
/// `41.94 MB` slice-contiguous weight slab (`80 KB/slice`) from HBM to DM with double-buffered
/// prefetch while contracting and reducing the previous pass directly in DM/VRF.
#[derive(DeviceSend)]
pub struct DualDenseLmHeadArgmax {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            LmPasses,
            LmClusters,
            LmOutBlocks,
            LmInParts,
            LmPassVocab,
            LmInPart
        ],
    >,
    /// Pre-scaled exact reverse token ranks `(LmVocabPad - 1 - token_id) as f32`,
    /// where `token_id = (((pass * 2 + cl) * 32 + blk) * 160) + row`.
    pub ranks_q31: HbmTensor<f32, Chip, m![LmPasses, LmClusters, LmOutBlocks, LmPassVocab]>,
    /// Bias applied ONLY on the final pass (`pass == 14`): `0.0` for valid tokens `< 151,936` and
    /// `-1e30` for padding rows `>= 151,936`.
    pub last_pad_bias: HbmTensor<f32, Chip, m![LmClusters, LmOutBlocks, LmPassVocab]>,
}

impl DualDenseLmHeadArgmax {
    pub fn pack(cx: &mut Context<'_>, embed_w: &[bf16]) -> Result<Self, LoadError> {
        assert_eq!(
            embed_w.len(),
            AsrVocab::SIZE * TalkHidden::SIZE,
            "embed_tokens shape must be [151936, 2048]"
        );
        let mut packed = vec![bf16::from_f32(0.0); LmVocabPad::SIZE * TalkHidden::SIZE];
        let mut ranks_f32 = Vec::with_capacity(LmVocabPad::SIZE);
        let mut last_pad_bias =
            Vec::with_capacity(LmClusters::SIZE * LmOutBlocks::SIZE * LmPassVocab::SIZE);

        let mut dst = 0usize;
        for pass in 0..LmPasses::SIZE {
            for cl in 0..LmClusters::SIZE {
                for blk in 0..LmOutBlocks::SIZE {
                    let base_tok = ((pass * LmClusters::SIZE + cl) * LmOutBlocks::SIZE + blk)
                        * LmPassVocab::SIZE;
                    for row in 0..LmPassVocab::SIZE {
                        let tok = base_tok + row;
                        ranks_f32.push((LmVocabPad::SIZE - 1 - tok) as f32);
                        if pass + 1 == LmPasses::SIZE {
                            last_pad_bias.push(if tok < AsrVocab::SIZE {
                                0.0
                            } else {
                                LM_PAD_BIAS
                            });
                        }
                    }
                    for part in 0..LmInParts::SIZE {
                        let col_base = part * LmInPart::SIZE;
                        for row in 0..LmPassVocab::SIZE {
                            let tok = base_tok + row;
                            if tok < AsrVocab::SIZE {
                                let src_row = &embed_w[tok * TalkHidden::SIZE + col_base
                                    ..tok * TalkHidden::SIZE + col_base + LmInPart::SIZE];
                                packed[dst..dst + LmInPart::SIZE].copy_from_slice(src_row);
                            }
                            dst += LmInPart::SIZE;
                        }
                    }
                }
            }
        }

        let weight = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    LmPasses,
                    LmClusters,
                    LmOutBlocks,
                    LmInParts,
                    LmPassVocab,
                    LmInPart
                ],
            >::from_vec(packed),
        )?;
        let ranks_q31 = HbmTensor::load(
            cx,
            HostTensor::<f32, m![LmPasses, LmClusters, LmOutBlocks, LmPassVocab]>::from_vec(
                ranks_f32,
            ),
        )?;
        let last_pad_bias = HbmTensor::load(
            cx,
            HostTensor::<f32, m![LmClusters, LmOutBlocks, LmPassVocab]>::from_vec(last_pad_bias),
        )?;
        Ok(Self {
            weight,
            ranks_q31,
            last_pad_bias,
        })
    }

    fn pass_view(
        &self,
        pass: usize,
    ) -> HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            LmPasses = 1 # 15,
            LmClusters,
            LmOutBlocks,
            LmInParts,
            LmPassVocab,
            LmInPart
        ],
    > {
        self.weight.view().tile::<m![LmPasses], 1, m![
            LmPasses = 1 # 15,
            LmClusters,
            LmOutBlocks,
            LmInParts,
            LmPassVocab,
            LmInPart
        ]>(pass)
    }

    pub(crate) fn stage_pass(&self, device: &mut Device, pass: usize) -> LmWeightDm {
        self.pass_view(pass).to_dm(&mut device.tdma)
    }

    fn stage_pass_into(&self, device: &mut Device, pass: usize, dst: &mut LmWeightDm) {
        self.pass_view(pass)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    }

    /// Run streaming LM head + exact greedy argmax over the first `WAVES` (`1, 2, 4, 8`)
    /// waves of `h_norm_blk` (`Blk<AsrBatch, TalkHidden>`), returning `[AsrBatch]` `i32` tokens
    /// (with valid outputs in `0..WAVES * 8`). `pass0_w` may be prefetched earlier.
    pub(crate) fn run_waves_staged<const WAVES: usize>(
        &self,
        device: &mut Device,
        pass0_w: LmWeightDm,
        h_norm_blk: &HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>>,
    ) -> HbmTensor<i32, Chip, m![AsrBatch]> {
        // SAFETY: `Tiles64<AsrBatch> == 1`, `TalkHidden / 64 == LmInParts * LmPartBlocks4`,
        // `Tile64 == AsrWaves8 * AsrWave8`.
        let h_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                LmInParts,
                LmPartBlocks4,
                AsrWaves8,
                AsrWave8,
                TalkHidden % 64
            ],
        > = unsafe { h_norm_blk.view().reshape() };

        let ranks_dm: LmDm<f32, LmRed, m![LmPasses, LmPassVocab]> =
            self.ranks_q31.to_dm(&mut device.tdma);
        let pad_bias_dm: LmDm<f32, LmRed, m![LmPassVocab]> =
            self.last_pad_bias.to_dm(&mut device.tdma);

        let mut out_2d: HbmTensor<i32, Chip, m![AsrWaves8, AsrWave8]> = HbmTensor::new();

        macro_rules! lm_reduce_max {
            ($dev:expr, $src:expr, [$($w_ax:tt)+], $red_ax:ty) => {
                $dev.main
                    .begin($src)
                    .fetch::<m![$($w_ax)+, $red_ax], m![AsrWave8]>()
                    .collect::<m![$($w_ax)+, $red_ax], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![$($w_ax)+, $red_ax, AsrWave8 / 4], m![AsrWave8 % 4]>()
                    .vector_intra_slice_reduce::<$red_ax, m![$($w_ax)+, AsrWave8 / 4], m![AsrWave8 % 4]>(
                        IntraSliceReduceOpF32::Max,
                    )
                    .vector_widen_concat::<m![$($w_ax)+], m![AsrWave8]>()
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
            };
        }

        macro_rules! lm_shift_from_max {
            ($dev:expr, $src:expr, $max_vrf:expr, $outer:ty, [$($w_ax:tt)+]) => {
                $dev.main
                    .begin($src)
                    .fetch::<m![$outer, $($w_ax)+], m![AsrWave8]>()
                    .collect::<m![$outer, $($w_ax)+], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![$outer, $($w_ax)+, AsrWave8 / 4], m![AsrWave8 % 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, $max_vrf)
                    .vector_widen_concat::<m![$outer, $($w_ax)+], m![AsrWave8]>()
                    .vector_clip(ClipBinaryOpF32::Add, 0.0f32)
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit()
            };
        }

        macro_rules! lm_select_rank {
            ($dev:expr, $ranks_src:expr, $shifted_src:expr, [$($w_ax:tt)+], $red_ax:ty) => {{
                let ranks_vrf: VrfTensor<i32, Chip, LmCl, _, m![$($w_ax)+, $red_ax, AsrWave8]> = $dev
                    .sub
                    .begin($ranks_src)
                    .fetch::<m![$($w_ax)+, $red_ax], m![AsrWave8]>()
                    .collect::<m![$($w_ax)+, $red_ax], m![AsrWave8]>()
                    .to_vrf();
                $dev.main
                    .begin($shifted_src)
                    .fetch::<m![$($w_ax)+, $red_ax], m![AsrWave8]>()
                    .collect::<m![$($w_ax)+, $red_ax], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_reinterpret::<i32>()
                    .vector_fxp(FxpBinaryOp::AddFxpSat, &ranks_vrf)
                    .vector_narrow_split::<m![$($w_ax)+, $red_ax, AsrWave8 / 4], m![AsrWave8 % 4]>()
                    .vector_intra_slice_reduce::<$red_ax, m![$($w_ax)+, AsrWave8 / 4], m![AsrWave8 % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![$($w_ax)+], m![AsrWave8]>()
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
            }};
        }

        macro_rules! lm_vrf_waves {
            ($dev:expr, $ty:ty, $sl:ty, $src:expr, $w:literal) => {{
                let v: VrfTensor<$ty, Chip, LmCl, $sl, m![AsrWaves8 = $w, AsrWave8]> = $dev
                    .sub
                    .begin($src)
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .to_vrf();
                v
            }};
        }

        macro_rules! lm_cluster_max {
            ($dev:expr, $ty:ty, $op:expr, $val:expr, $w:literal) => {{
                let other: LmDm<$ty, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> =
                    $val.view().cluster_swap().to_dm(&mut $dev.tdma);
                let other_vrf = lm_vrf_waves!($dev, $ty, m![1 # 256], other.view(), $w);
                let res: LmDm<$ty, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> = $dev
                    .main
                    .begin($val.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip($op, &other_vrf)
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();
                res
            }};
        }

        macro_rules! select_cl_rank {
            (true, $w:literal, $device:expr, $gathered_rank:expr, $shifted_blks:expr) => {{
                // Split 8 waves into 2 halves of 4 waves so `granks_vrf` stays 4 KB (<= VRF).
                // SAFETY: `AsrWaves8 == TwoHalvesW * AsrFourWaves` (`8 == 2 * 4`).
                let grank_split: DmTensorView<
                    '_,
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, TwoHalvesW, AsrFourWaves, AsrWave8],
                > = unsafe { $gathered_rank.view().reshape() };
                // SAFETY: `AsrWaves8 == TwoHalvesW * AsrFourWaves` (`8 == 2 * 4`).
                let sblk_split: DmTensorView<
                    '_,
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, TwoHalvesW, AsrFourWaves, AsrWave8],
                > = unsafe { $shifted_blks.view().reshape() };
                let mut out_rank_split: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![TwoHalvesW, AsrFourWaves, AsrWave8],
                > = DmTensor::new();
                #[unroll]
                for half in 0..TwoHalvesW::SIZE {
                    lm_select_rank!(
                        $device,
                        grank_split.clone().tile::<
                            m![TwoHalvesW],
                            1,
                            m![LmOutBlocks, TwoHalvesW = 1 # 2, AsrFourWaves, AsrWave8],
                        >(half),
                        sblk_split.clone().tile::<
                            m![TwoHalvesW],
                            1,
                            m![LmOutBlocks, TwoHalvesW = 1 # 2, AsrFourWaves, AsrWave8],
                        >(half),
                        [AsrFourWaves],
                        LmOutBlocks
                    )
                    .commit_view(out_rank_split.view_mut().tile::<
                        m![TwoHalvesW],
                        1,
                        m![TwoHalvesW = 1 #{!} 2, AsrFourWaves, AsrWave8],
                    >(half));
                }
                // SAFETY: `TwoHalvesW * AsrFourWaves == AsrWaves8`.
                unsafe { out_rank_split.reshape() }
            }};
            (false, $w:literal, $device:expr, $gathered_rank:expr, $shifted_blks:expr) => {{
                lm_select_rank!(
                    $device,
                    $gathered_rank.view(),
                    $shifted_blks.view(),
                    [AsrWaves8 = $w],
                    LmOutBlocks
                )
                .commit()
            }};
        }

        macro_rules! run_lm_waves {
            ($w:literal, $w_pad:literal, $split_blocks:tt) => {{
                let h_dm: DmTensor<
                    bf16,
                    Chip,
                    LmCl,
                    LmSl,
                    m![LmPartBlocks4, AsrWaves8 = $w, AsrWave8, TalkHidden % 64],
                > = h_view
                    .tile::<m![AsrWaves8], $w, m![
                        LmInParts,
                        LmPartBlocks4,
                        AsrWaves8 = $w # 8,
                        AsrWave8,
                        TalkHidden % 64
                    ]>(0)
                    .to_dm(&mut device.tdma);

                let h_trf: TrfTensor<
                    bf16,
                    Chip,
                    LmCl,
                    LmSl,
                    m![AsrWave8],
                    m![AsrWaves8 = $w, LmPartBlocks4, TalkHidden % 64 / 16, TalkHidden % 16 # 16],
                > = device
                    .sub
                    .begin(h_dm.view())
                    .fetch::<
                        m![AsrWave8, AsrWaves8 = $w, LmPartBlocks4, TalkHidden % 64 / 16],
                        m![TalkHidden % 16],
                    >()
                    .collect::<
                        m![AsrWave8, AsrWaves8 = $w, LmPartBlocks4, TalkHidden % 64 / 16],
                        m![TalkHidden % 16 # 16],
                    >()
                    .to_trf();
                drop(h_dm);

                let mut pass_maxes: LmDm<f32, LmRed, m![LmPasses, AsrWaves8 = $w, AsrWave8]> =
                    DmTensor::new();
                let mut pass_ranks: LmDm<i32, LmRed, m![LmPasses, AsrWaves8 = $w, AsrWave8]> =
                    DmTensor::new();

                let mut cur_w = pass0_w;
                #[unroll]
                for pass in 0..LmPasses::SIZE {
                    let mut next_w: LmWeightDm = DmTensor::new();
                    if pass + 1 < LmPasses::SIZE {
                        self.stage_pass_into(device, pass + 1, &mut next_w);
                    }
                    // SAFETY: `LmInPart == LmPartBlocks4 * (TalkHidden % 64)` (`256 == 4 * 64`).
                    let cur_w_3d: DmTensorView<
                        '_,
                        bf16,
                        Chip,
                        LmCl,
                        LmSl,
                        m![LmPassVocab, LmPartBlocks4, TalkHidden % 64],
                    > = unsafe { cur_w.view().reshape() };

                    macro_rules! contract_pass_base {
                        () => {
                            device
                                .main
                                .begin(cur_w_3d)
                                .fetch::<
                                    m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16],
                                    m![TalkHidden % 16],
                                >()
                                .collect::<
                                    m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16],
                                    m![TalkHidden % 16 # 16],
                                >()
                                .contract_outer::<
                                    m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16, AsrWaves8 = $w],
                                    m![TalkHidden % 16 # 16],
                                    _,
                                    _,
                                    _,
                                >(&h_trf)
                                .contract_packet::<m![1]>()
                                .contract_time::<m![LmPassVocab, AsrWaves8 = $w]>()
                                .contract_lane::<m![LmPassVocab, AsrWaves8 = $w], m![AsrWave8]>(
                                    LaneMode::Interleaved,
                                )
                                .vector_init()
                                .vector_inter_slice_reduce::<LmRed, m![LmPassVocab, AsrWaves8 = $w]>(
                                    InterSliceReduceOpF32::Add,
                                )
                                .vector_intra_slice_tag(TagMode::Zero)
                        };
                    }

                    let logits: DmTensor<
                        f32,
                        Chip,
                        LmCl,
                        LmRed,
                        m![LmPassVocab, AsrWaves8 = $w # $w_pad, AsrWave8],
                    > = if pass + 1 == LmPasses::SIZE {
                        let pad_vrf: VrfTensor<f32, Chip, LmCl, LmRed, m![LmPassVocab]> = device
                            .sub
                            .begin(pad_bias_dm.view())
                            .fetch::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                            .collect::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                            .to_vrf();
                        contract_pass_base!()
                            .vector_narrow_split::<
                                m![LmPassVocab, AsrWaves8 = $w, AsrWave8 / 4],
                                m![AsrWave8 % 4],
                            >()
                            .vector_fp_binary(FpBinaryOp::AddF, &pad_vrf)
                            .vector_widen_concat::<m![LmPassVocab, AsrWaves8 = $w], m![AsrWave8]>()
                            .vector_final()
                            .commit_trim::<m![AsrWave8]>()
                            .commit()
                    } else {
                        contract_pass_base!()
                            .vector_final()
                            .commit_trim::<m![AsrWave8]>()
                            .commit()
                    };

                    // Reduce pass max over `LmPassVocab = 160` per row.
                    lm_reduce_max!(device, logits.view(), [AsrWaves8 = $w], LmPassVocab)
                        .commit_view(pass_maxes.view_mut().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 #{!} 15, AsrWaves8 = $w, AsrWave8],
                        >(pass));

                    let pmax_vrf = lm_vrf_waves!(
                        device,
                        f32,
                        LmRed,
                        pass_maxes.view().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 # 15, AsrWaves8 = $w, AsrWave8],
                        >(pass),
                        $w
                    );

                    let ranks_vrf: VrfTensor<f32, Chip, LmCl, LmRed, m![LmPassVocab]> = device
                        .sub
                        .begin(ranks_dm.view().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 # 15, LmPassVocab],
                        >(pass))
                        .fetch::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                        .collect::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                        .to_vrf();

                    // Select largest reverse rank (lowest token ID) among exact maxima in this pass.
                    device
                        .main
                        .begin(logits.view())
                        .fetch::<m![AsrWaves8 = $w, LmPassVocab], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w, LmPassVocab], m![AsrWave8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![AsrWaves8 = $w, LmPassVocab, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::SubF, &pmax_vrf)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ARGMAX_SCALE)
                        .vector_fp_unary(FpUnaryOp::Exp)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ranks_vrf)
                        .vector_intra_slice_reduce::<
                            LmPassVocab,
                            m![AsrWaves8 = $w, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >(IntraSliceReduceOpF32::Max)
                        .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .vector_fp_to_fxp(31)
                        .vector_final()
                        .commit_trim::<m![AsrWave8]>()
                        .commit_view(pass_ranks.view_mut().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 #{!} 15, AsrWaves8 = $w, AsrWave8],
                        >(pass));

                    cur_w = next_w;
                }
                drop(cur_w);
                drop(h_trf);

                // Step A: reduce across `LmPasses = 15` within each of the 32 blocks per cluster.
                let blk_max: LmDm<f32, LmRed, m![AsrWaves8 = $w, AsrWave8]> =
                    lm_reduce_max!(device, pass_maxes.view(), [AsrWaves8 = $w], LmPasses).commit();
                let blk_max_vrf = lm_vrf_waves!(device, f32, LmRed, blk_max.view(), $w);
                let shifted_passes: LmDm<f32, LmRed, m![LmPasses, AsrWaves8 = $w, AsrWave8]> =
                    lm_shift_from_max!(device, pass_maxes.view(), &blk_max_vrf, LmPasses, [AsrWaves8 = $w]);
                let blk_rank: LmDm<i32, LmRed, m![AsrWaves8 = $w, AsrWave8]> =
                    lm_select_rank!(device, pass_ranks.view(), shifted_passes.view(), [AsrWaves8 = $w], LmPasses)
                        .commit();

                // Step B: gather all 32 blocks into slice 0 of each cluster.
                let mut gathered_max: LmDm<f32, m![1 # 256], m![LmOutBlocks, AsrWaves8 = $w, AsrWave8]> =
                    DmTensor::new();
                blk_max.view().to_dm_view(&mut device.tdma, gathered_max.view_mut());
                let mut gathered_rank: LmDm<i32, m![1 # 256], m![LmOutBlocks, AsrWaves8 = $w, AsrWave8]> =
                    DmTensor::new();
                blk_rank.view().to_dm_view(&mut device.tdma, gathered_rank.view_mut());

                let cl_max: LmDm<f32, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> =
                    lm_reduce_max!(device, gathered_max.view(), [AsrWaves8 = $w], LmOutBlocks)
                        .commit();
                let global_max = lm_cluster_max!(device, f32, ClipBinaryOpF32::Max, cl_max, $w);

                // Step C: select winning rank among blocks achieving `global_max` in each cluster.
                let gmax_vrf = lm_vrf_waves!(device, f32, m![1 # 256], global_max.view(), $w);
                let shifted_blks: LmDm<f32, m![1 # 256], m![LmOutBlocks, AsrWaves8 = $w, AsrWave8]> =
                    lm_shift_from_max!(device, gathered_max.view(), &gmax_vrf, LmOutBlocks, [AsrWaves8 = $w]);
                let cl_rank: LmDm<i32, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> =
                    select_cl_rank!($split_blocks, $w, device, gathered_rank, shifted_blks);

                // Step D: cross-cluster rank max and recover `token_id = (LmVocabPad - 1) - rank`.
                let best_rank = lm_cluster_max!(device, i32, ClipBinaryOpI32::Max, cl_rank, $w);
                let tokens_dm: LmDm<i32, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> = device
                    .main
                    .begin(best_rank.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp_with_mode(
                        FxpBinaryOp::SubFxp,
                        BinaryArgMode::Mode10,
                        (LmVocabPad::SIZE - 1) as i32,
                    )
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();
                // SAFETY: both clusters hold identical tokens after symmetric `cluster_swap`.
                let tokens_c0: DmTensor<
                    i32,
                    Chip,
                    m![1 # 2],
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = unsafe { tokens_dm.reshape() };
                tokens_c0.view().to_hbm_view(
                    &mut device.tdma,
                    out_2d.view_mut().tile::<
                        m![AsrWaves8],
                        $w,
                        m![AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            }};
        }

        if const { WAVES <= 1 } {
            run_lm_waves!(1, 1, false);
        } else if const { WAVES <= 2 } {
            run_lm_waves!(2, 3, false);
        } else if const { WAVES <= 4 } {
            run_lm_waves!(4, 5, false);
        } else {
            run_lm_waves!(8, 9, true);
        }

        // SAFETY: `AsrWaves8 * AsrWave8 == AsrBatch`.
        unsafe { out_2d.reshape() }
    }
}
