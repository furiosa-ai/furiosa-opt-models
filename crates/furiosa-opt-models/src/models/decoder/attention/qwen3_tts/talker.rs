//! Single-launch 28-layer Qwen3-TTS 1.7B Talker with dual-cluster output-partitioned BF16 GEMMs
//! (`1x` HBM weight traffic at ~1.2 TB/s via slice-contiguous packing, 0-hop or 1-hop inter-slice
//! reduction, full 6144-wide single-rounding SwiGLU), 256-slice `rms_norm`, fused DM
//! `HeadNormRope`, and dense chunked KV cache (`cap = 2304 = 36 * 64`, supporting full
//! `max_new_tokens = 2048` with online-softmax FlashAttention reading only
//! `ceil((max_pos + 1) / 64)` chunks).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::Head;
use super::{CODEBOOK, EPSILON, Talked};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::index::gather::Gather;
use crate::ops::normalization::{Lanes, Root, Scale, Squares};
use crate::ops::pointwise::add::Add;
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    TalkBatch = 64,
    PrefillQBatch = 64,
    PrefillRows = 128,
    PrefillHalves = 2,
    PrefillRows256 = 256,
    PrefillQuads = 4,
    Tile64 = 64,
    RowQuarters = 4,
    Row16 = 16,
    NormGroups = 8,
    NormGroups32 = 32,
    TalkHidden = 2048,
    TalkMlpThird = 2048,
    TalkQueries = 2048,
    TalkKvWidth = 1024,
    TalkQkv = 4096,
    TalkedPad = 4096,
    QkvHalves = 2,
    QkvQuarters = 4,
    GateUpSplit = 2,
    TalkInter = 6144,
    MlpThirds = 3,
    TalkKvHeads = 8,
    TalkGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    TalkLayers = 28,
    KvChunk = 64,
    MaxKvChunks = 36,
    TalkKvCap = 2304,
    TalkKvSlots = 1_179_648
];

const _: () = assert!(TalkKvCap::SIZE == MaxKvChunks::SIZE * KvChunk::SIZE);
const _: () = assert!(TalkKvSlots::SIZE == TalkKvHeads::SIZE * TalkBatch::SIZE * TalkKvCap::SIZE);
const _: () = assert!(TalkInter::SIZE == MlpThirds::SIZE * TalkMlpThird::SIZE);
const _: () = assert!(PrefillRows::SIZE == PrefillHalves::SIZE * TalkBatch::SIZE);
const _: () = assert!(PrefillRows::SIZE == PrefillHalves::SIZE * PrefillQBatch::SIZE);
const _: () = assert!(PrefillRows256::SIZE == PrefillQuads::SIZE * TalkBatch::SIZE);
const _: () = assert!(PrefillRows256::SIZE == PrefillQuads::SIZE * PrefillQBatch::SIZE);
const _: () = assert!(TalkQkv::SIZE == QkvHalves::SIZE * TalkQueries::SIZE);
const _: () = assert!(TalkedPad::SIZE >= Talked::SIZE);
const _: () = assert!(Tile64::SIZE == RowQuarters::SIZE * Row16::SIZE);

const ROPE_THETA: f64 = 1_000_000.0;
const ATTN_SCALE: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)
const MASKED_ATTN: f32 = -1e4;

// --- Dual-cluster output-partitioned dense projections (1x HBM traffic, 128B row writes) ---

/// Half of an output width (2 clusters).
#[derive(Clone, Debug)]
pub struct HalfAxis<A>(PhantomData<A>);
impl<A: AxisName> AxisName for HalfAxis<A> {
    const NAME: Ident = Ident::new("HalfAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(2));
        A::SIZE / 2
    };
}

/// 1/8th of an input width (`OutBlocks=32 x InParts=8 = 256` slices/cluster).
#[derive(Clone, Debug)]
pub struct EighthAxis<A>(PhantomData<A>);
impl<A: AxisName> AxisName for EighthAxis<A> {
    const NAME: Ident = Ident::new("EighthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(8));
        A::SIZE / 8
    };
}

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

/// Number of 64-row tiles in `R`.
#[derive(Clone, Debug)]
pub struct RowTiles64<R>(PhantomData<R>);
impl<R: AxisName> AxisName for RowTiles64<R> {
    const NAME: Ident = Ident::new("RowTiles64");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Tile64::SIZE));
        R::SIZE / Tile64::SIZE
    };
}

type HalfOf<A> = Symbol<HalfAxis<A>>;
type EighthOf<A> = Symbol<EighthAxis<A>>;
type SixteenthOf<A> = Symbol<SixteenthAxis<A>>;
type Tiles64<R> = Symbol<RowTiles64<R>>;
/// Block-contiguous HBM activation layout `[Tiles64<R>, A / 64, Tile64, A % 64]` so every
/// 64-feature output slice writes and reads ONE contiguous `8 KB` linear burst instead of 64
/// strided `128 B` transactions (`18.8 us -> ~0.7 us` per projection).
type Blk<R, A> = m![{ Tiles64<R> }, A / 64, Tile64, A % 64];

/// Compile-time tile iterator separating prefix tiles (`0..N-1`) from the final tile (`N-1`)
/// without emitting an empty `0..0` VISA loop when `R == 64`.
trait RowTiles: AxisName {
    const LAST_TILE: usize;
    fn for_each_prefix_tile(f: impl FnMut(usize));
}

impl RowTiles for TalkBatch {
    const LAST_TILE: usize = 0;
    fn for_each_prefix_tile(_f: impl FnMut(usize)) {}
}

impl RowTiles for PrefillQBatch {
    const LAST_TILE: usize = 0;
    fn for_each_prefix_tile(_f: impl FnMut(usize)) {}
}

impl RowTiles for PrefillRows {
    const LAST_TILE: usize = 1;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        f(0);
    }
}

impl RowTiles for PrefillRows256 {
    const LAST_TILE: usize = 3;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..3 {
            f(tile);
        }
    }
}

/// Dual-cluster dense projection `[R, In(2048)] -> [R, Out(4096)]`: `2` clusters x `32` output
/// blocks (`Within = 64` = 128B rows) x `8` input parts (`Part = 256`), full `32 KB` TRF weights
/// hoisted across all 64-row tiles, 1x HBM weight traffic.
#[derive(DeviceSend)]
pub struct DualDenseOut32In8<In: AxisName, Out: AxisName, const HAS_BIAS: bool> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Out / ({ HalfOf<Out> }),
            Out % ({ HalfOf<Out> }) / 64,
            In / ({ EighthOf<In> }),
            Out % 64,
            In % ({ EighthOf<In> })
        ],
    >,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName, const HAS_BIAS: bool> DualDenseOut32In8<In, Out, HAS_BIAS> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(Out::SIZE == 4096, "DualDenseOut32In8 requires Out == 4096");
            assert!(In::SIZE.is_multiple_of(128) && 64 * (In::SIZE / 8) <= 32768);
        };
        let part = In::SIZE / 8;
        let blocks = Out::SIZE / 64;
        let mut packed = Vec::with_capacity(Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..8 {
                for w in 0..64 {
                    let out = b * 64 + w;
                    for p in 0..part {
                        packed.push(bf16::from_f32(coeff(out, ch * part + p)));
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Out::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        Out / ({ HalfOf<Out> }),
                        Out % ({ HalfOf<Out> }) / 64,
                        In / ({ EighthOf<In> }),
                        Out % 64,
                        In % ({ EighthOf<In> })
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(biases))?,
        })
    }

    fn stage_weight(
        &self,
        device: &mut Device,
    ) -> DmTensor<
        bf16,
        Chip,
        m![Out / ({ HalfOf<Out> })],
        m![
            Out % ({ HalfOf<Out> }) / 512,
            Out % 512 / 64,
            In / ({ EighthOf<In> })
        ],
        m![Out % 64, In % ({ EighthOf<In> })],
    > {
        self.weight.to_dm(&mut device.tdma)
    }

    #[allow(dead_code)]
    fn run<R: RowTiles>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, Blk<R, In>>,
    ) -> HbmTensor<bf16, Chip, Blk<R, Out>> {
        let w_dm = self.stage_weight(device);
        let (out, ()) = self.run_staged(device, w_dm, input, |_| ());
        out
    }

    fn run_staged<R: RowTiles, N>(
        &self,
        device: &mut Device,
        w_dm: DmTensor<
            bf16,
            Chip,
            m![Out / ({ HalfOf<Out> })],
            m![
                Out % ({ HalfOf<Out> }) / 512,
                Out % 512 / 64,
                In / ({ EighthOf<In> })
            ],
            m![Out % 64, In % ({ EighthOf<In> })],
        >,
        input: &HbmTensor<bf16, Chip, Blk<R, In>>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk<R, Out>>, N) {
        type Cl<Out> = m![Out / ({ HalfOf<Out> })];
        type Sl<In, Out> = m![
            Out % ({ HalfOf<Out> }) / 512,
            Out % 512 / 64,
            In / ({ EighthOf<In> })
        ];
        // Put `Tile64 % 8` on `SrcSl` and `Tile64 / 8` in DM so `Broadcast1` appends `Tile64 % 8`
        // AFTER `Tile64 / 8`, producing un-transposed `m![Tile64 / 8, Tile64 % 8, Out % 64]`
        // (`== m![Tile64, Out % 64]`) for contiguous 8 KB `Blk<R, Out>` HBM stores.
        type SrcSl<In, Out> = m![
            Out % ({ HalfOf<Out> }) / 512,
            Tile64 % 8,
            In / ({ EighthOf<In> })
        ];
        type Red<Out> = m![Out % ({ HalfOf<Out> }) / 64, 1 # 8];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            Cl<Out>,
            Sl<In, Out>,
            m![Out % 8],
            m![Out % 64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out % 8, Out % 64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16], m![In % 16]>()
            .collect::<
                m![Out % 8, Out % 64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16],
                m![In % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        let bias_vrf: Option<VrfTensor<f32, Chip, Cl<Out>, Red<Out>, m![Out % 64]>> = if HAS_BIAS {
            let b_dm: DmTensor<f32, Chip, Cl<Out>, Red<Out>, m![Out % 64]> =
                self.bias.to_dm(&mut device.tdma);
            Some(
                device
                    .sub
                    .begin(b_dm.view())
                    .fetch::<m![Out % 64 / 8], m![Out % 8]>()
                    .collect::<m![Out % 64 / 8], m![Out % 8]>()
                    .to_vrf(),
            )
        } else {
            None
        };

        let x_tiled = input.view();
        let mut out_tiled: HbmTensor<bf16, Chip, Blk<R, Out>> = HbmTensor::new();

        let run_tile = |device: &mut Device,
                        x_src: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            SrcSl<In, Out>,
            m![In % ({ EighthOf<In> }) / 64, Tile64 / 8, In % 64],
        >,
                        out_tiled: &mut HbmTensor<bf16, Chip, Blk<R, Out>>,
                        tile: usize| {
            let out_dm: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                Red<Out>,
                m![Tile64 / 8, Tile64 % 8, Out % 64],
            > = if let Some(ref b_vrf) = bias_vrf {
                device
                    .main
                    .begin(x_src.view())
                    .fetch::<m![Tile64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16], m![In % 16]>()
                    .switch::<
                        Sl<In, Out>,
                        m![Tile64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Tile64 % 8],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 8,
                    })
                    .collect::<
                        m![Tile64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Tile64 % 8],
                        m![In % 16 # 16],
                    >()
                    .contract_outer::<
                        m![
                            Tile64 / 8,
                            In % ({ EighthOf<In> }) / 64,
                            In % 64 / 16,
                            Tile64 % 8,
                            Out % 64 / 8
                        ],
                        m![In % 16 # 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Tile64 / 8, Tile64 % 8, Out % 64 / 8]>()
                    .contract_lane::<m![Tile64 / 8, Tile64 % 8, Out % 64 / 8], m![Out % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<Red<Out>, m![Tile64 / 8, Tile64 % 8, Out % 64 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Tile64 / 8, Tile64 % 8, Out % 64 / 4], m![Out % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, b_vrf)
                    .vector_widen_concat::<m![Tile64 / 8, Tile64 % 8, Out % 64 / 8], m![Out % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            } else {
                device
                    .main
                    .begin(x_src.view())
                    .fetch::<m![Tile64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16], m![In % 16]>()
                    .switch::<
                        Sl<In, Out>,
                        m![Tile64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Tile64 % 8],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 8,
                    })
                    .collect::<
                        m![Tile64 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Tile64 % 8],
                        m![In % 16 # 16],
                    >()
                    .contract_outer::<
                        m![
                            Tile64 / 8,
                            In % ({ EighthOf<In> }) / 64,
                            In % 64 / 16,
                            Tile64 % 8,
                            Out % 64 / 8
                        ],
                        m![In % 16 # 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Tile64 / 8, Tile64 % 8, Out % 64 / 8]>()
                    .contract_lane::<m![Tile64 / 8, Tile64 % 8, Out % 64 / 8], m![Out % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<Red<Out>, m![Tile64 / 8, Tile64 % 8, Out % 64 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            };
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                out_tiled.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                    Out / 64,
                    Tile64,
                    Out % 64
                ]>(tile),
            );
        };

        R::for_each_prefix_tile(|tile| {
            let x_src: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                SrcSl<In, Out>,
                m![In % ({ EighthOf<In> }) / 64, Tile64 / 8, In % 64],
            > = x_tiled
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    In / 64,
                    Tile64,
                    In % 64
                ]>(tile)
                .to_dm(&mut device.tdma);
            run_tile(device, x_src, &mut out_tiled, tile);
        });
        let last = R::LAST_TILE;
        // Load `x_src` BEFORE prefetching `next_w_dm` so `device.main` starts immediately while
        // `device.tdma` streams `next_w_dm` concurrently.
        let x_last: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            SrcSl<In, Out>,
            m![In % ({ EighthOf<In> }) / 64, Tile64 / 8, In % 64],
        > = x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                In / 64,
                Tile64,
                In % 64
            ]>(last)
            .to_dm(&mut device.tdma);
        let next = prefetch(device);
        run_tile(device, x_last, &mut out_tiled, last);
        (out_tiled, next)
    }
}

/// Dual-cluster dense projection with fused FP32 residual add: `[R, In] -> [R, Out(2048)]` +
/// `residual` (`2` clusters x `16` output blocks of `64` = 128B rows x `16` input parts, 1x HBM
/// weight traffic, full TRF hoist across 64-row tiles, single BF16 rounding).
#[derive(DeviceSend)]
pub struct DualDenseOut16In16Residual<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Out / ({ HalfOf<Out> }),
            Out % ({ HalfOf<Out> }) / 64,
            In / ({ SixteenthOf<In> }),
            Out % 64,
            In % ({ SixteenthOf<In> })
        ],
    >,
}

impl<In: AxisName, Out: AxisName> DualDenseOut16In16Residual<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(
                Out::SIZE == 2048,
                "DualDenseOut16In16Residual requires Out == 2048"
            );
            assert!(In::SIZE.is_multiple_of(256) && 64 * (In::SIZE / 16) <= 32768);
        };
        let part = In::SIZE / 16;
        let blocks = Out::SIZE / 64;
        let mut packed = Vec::with_capacity(Out::SIZE * In::SIZE);
        for b in 0..blocks {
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
                        Out / ({ HalfOf<Out> }),
                        Out % ({ HalfOf<Out> }) / 64,
                        In / ({ SixteenthOf<In> }),
                        Out % 64,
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
        m![Out / ({ HalfOf<Out> })],
        m![
            Out % ({ HalfOf<Out> }) / 512,
            Out % 512 / 64,
            In / ({ SixteenthOf<In> })
        ],
        m![Out % 64, In % ({ SixteenthOf<In> })],
    > {
        self.weight.to_dm(&mut device.tdma)
    }

    fn run_staged<R: RowTiles, N>(
        &self,
        device: &mut Device,
        w_dm: DmTensor<
            bf16,
            Chip,
            m![Out / ({ HalfOf<Out> })],
            m![
                Out % ({ HalfOf<Out> }) / 512,
                Out % 512 / 64,
                In / ({ SixteenthOf<In> })
            ],
            m![Out % 64, In % ({ SixteenthOf<In> })],
        >,
        input: &HbmTensor<bf16, Chip, Blk<R, In>>,
        residual: &HbmTensor<bf16, Chip, Blk<R, Out>>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk<R, Out>>, N) {
        type Cl<Out> = m![Out / ({ HalfOf<Out> })];
        type Sl<In, Out> = m![
            Out % ({ HalfOf<Out> }) / 512,
            Out % 512 / 64,
            In / ({ SixteenthOf<In> })
        ];
        type SrcSl<In, Out> = m![
            Out % ({ HalfOf<Out> }) / 512,
            Tile64 / 8,
            In / ({ SixteenthOf<In> })
        ];
        type Red<Out> = m![Out % ({ HalfOf<Out> }) / 64, 1 # 16];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            Cl<Out>,
            Sl<In, Out>,
            m![Out % 8],
            m![Out % 64 / 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out % 8, Out % 64 / 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16], m![In % 16]>()
            .collect::<
                m![Out % 8, Out % 64 / 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16],
                m![In % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        let x_tiled = input.view();
        let res_tiled = residual.view();
        let mut out_tiled: HbmTensor<bf16, Chip, Blk<R, Out>> = HbmTensor::new();

        let run_tile = |device: &mut Device,
                        x_src: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            SrcSl<In, Out>,
            m![In % ({ SixteenthOf<In> }) / 64, Tile64 % 8, In % 64],
        >,
                        res_dm: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            Red<Out>,
            m![Tile64 / 16, Tile64 % 16 / 8, Tile64 % 8, Out % 64],
        >,
                        out_tiled: &mut HbmTensor<bf16, Chip, Blk<R, Out>>,
                        tile: usize| {
            let proj_f32: DmTensor<
                f32,
                Chip,
                Cl<Out>,
                Red<Out>,
                m![Tile64 % 8, Tile64 / 16, Tile64 % 16 / 8, Out % 64],
            > = device
                .main
                .begin(x_src.view())
                .fetch::<m![Tile64 % 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16], m![In % 16]>()
                .switch::<
                    Sl<In, Out>,
                    m![Tile64 % 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Tile64 / 8],
                >(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 16,
                })
                .collect::<
                    m![Tile64 % 8, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Tile64 / 8],
                    m![In % 16 # 16],
                >()
                .contract_outer::<
                    m![
                        Tile64 % 8,
                        In % ({ SixteenthOf<In> }) / 64,
                        In % 64 / 16,
                        Tile64 / 8,
                        Out % 64 / 8
                    ],
                    m![In % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Tile64 % 8, Tile64 / 16, Tile64 % 16 / 8, Out % 64 / 8]>()
                .contract_lane::<
                    m![Tile64 % 8, Tile64 / 16, Tile64 % 16 / 8, Out % 64 / 8],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red<Out>,
                    m![Tile64 % 8, Tile64 / 16, Tile64 % 16 / 8, Out % 64 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();

            // Un-transpose `[Tile64 % 8, Tile64 / 16, Tile64 % 16 / 8, Out % 64]` into natural
            // contiguous `[Tile64 / 16, Tile64 % 16 / 8, Tile64 % 8, Out % 64]` (`== [Tile64, 64]`)
            // during the 4-quarter residual add so `out_dm.to_hbm` writes 8 KB linear bursts.
            let mut out_dm: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                Red<Out>,
                m![Tile64 / 16, Tile64 % 16 / 8, Tile64 % 8, Out % 64],
            > = DmTensor::new();
            for q in 0..RowQuarters::SIZE {
                let res_vrf: VrfTensor<
                    f32,
                    Chip,
                    Cl<Out>,
                    Red<Out>,
                    m![Tile64 % 16 / 8, Tile64 % 8, Out % 64],
                > = device
                    .sub
                    .begin(res_dm.view().tile::<
                        m![Tile64 / 16],
                        1,
                        m![Tile64 / 16 = 1 # 4, Tile64 % 16 / 8, Tile64 % 8, Out % 64],
                    >(q))
                    .fetch::<m![Tile64 % 16 / 8, Tile64 % 8, Out % 64 / 16], m![Out % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Tile64 % 16 / 8, Tile64 % 8, Out % 64 / 8], m![Out % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(proj_f32.view().tile::<
                        m![Tile64 / 16],
                        1,
                        m![Tile64 % 8, Tile64 / 16 = 1 # 4, Tile64 % 16 / 8, Out % 64],
                    >(q))
                    .fetch::<m![Tile64 % 16 / 8, Tile64 % 8, Out % 64 / 8], m![Out % 8]>()
                    .collect::<m![Tile64 % 16 / 8, Tile64 % 8, Out % 64 / 8], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Tile64 % 16 / 8, Tile64 % 8, Out % 64 / 4],
                        m![Out % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                    .vector_widen_concat::<
                        m![Tile64 % 16 / 8, Tile64 % 8, Out % 64 / 8],
                        m![Out % 8],
                    >()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![Tile64 / 16],
                        1,
                        m![Tile64 / 16 = 1 #{!} 4, Tile64 % 16 / 8, Tile64 % 8, Out % 64],
                    >(q));
            }
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                out_tiled.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                    Out / 64,
                    Tile64,
                    Out % 64
                ]>(tile),
            );
        };

        R::for_each_prefix_tile(|tile| {
            let x_src: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                SrcSl<In, Out>,
                m![In % ({ SixteenthOf<In> }) / 64, Tile64 % 8, In % 64],
            > = x_tiled
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    In / 64,
                    Tile64,
                    In % 64
                ]>(tile)
                .to_dm(&mut device.tdma);
            let res_dm: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                Red<Out>,
                m![Tile64 / 16, Tile64 % 16 / 8, Tile64 % 8, Out % 64],
            > = res_tiled
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    Out / 64,
                    Tile64,
                    Out % 64
                ]>(tile)
                .to_dm(&mut device.tdma);
            run_tile(device, x_src, res_dm, &mut out_tiled, tile);
        });
        let last = R::LAST_TILE;
        // Load BOTH `x_src` and `res_dm` BEFORE `prefetch(device)` so `device.main` runs the
        // entire contraction + 4x residual epilogue concurrently with `next_w_dm` on `device.tdma`.
        let x_last: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            SrcSl<In, Out>,
            m![In % ({ SixteenthOf<In> }) / 64, Tile64 % 8, In % 64],
        > = x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                In / 64,
                Tile64,
                In % 64
            ]>(last)
            .to_dm(&mut device.tdma);
        let res_last: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            Red<Out>,
            m![Tile64 / 16, Tile64 % 16 / 8, Tile64 % 8, Out % 64],
        > = res_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                Out / 64,
                Tile64,
                Out % 64
            ]>(last)
            .to_dm(&mut device.tdma);
        let next = prefetch(device);
        run_tile(device, x_last, res_last, &mut out_tiled, last);
        (out_tiled, next)
    }
}

/// Dual-cluster fused Gate+Up+SwiGLU projection: `[R, In(2048)] -> [R, Out(2048)]` (`2` clusters x
/// `16` output blocks of `64` = 128B rows x `16` input parts of `128`, full `32 KB` gate+up TRF).
#[derive(DeviceSend)]
pub struct DualDenseOut16In16SwiGlu<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Out / ({ HalfOf<Out> }),
            Out % ({ HalfOf<Out> }) / 64,
            In / ({ SixteenthOf<In> }),
            GateUpSplit,
            Out % 64,
            In % ({ SixteenthOf<In> })
        ],
    >,
}

impl<In: AxisName, Out: AxisName> DualDenseOut16In16SwiGlu<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        gate_coeff: impl Fn(usize, usize) -> f32,
        up_coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(
                Out::SIZE == 2048,
                "DualDenseOut16In16SwiGlu requires Out == 2048"
            );
            assert!(In::SIZE.is_multiple_of(256) && 2 * 64 * (In::SIZE / 16) <= 32768);
        };
        let part = In::SIZE / 16;
        let blocks = Out::SIZE / 64;
        let mut packed = Vec::with_capacity(2 * Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..16 {
                for side in 0..2 {
                    for w in 0..64 {
                        let out = b * 64 + w;
                        for p in 0..part {
                            let v = if side == 0 {
                                gate_coeff(out, ch * part + p)
                            } else {
                                up_coeff(out, ch * part + p)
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
                        Out / ({ HalfOf<Out> }),
                        Out % ({ HalfOf<Out> }) / 64,
                        In / ({ SixteenthOf<In> }),
                        GateUpSplit,
                        Out % 64,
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
        m![Out / ({ HalfOf<Out> })],
        m![
            Out % ({ HalfOf<Out> }) / 256,
            Out % 256 / 64,
            In / ({ SixteenthOf<In> })
        ],
        m![GateUpSplit, Out % 64, In % ({ SixteenthOf<In> })],
    > {
        self.weight.to_dm(&mut device.tdma)
    }

    fn run_into_third_staged<R: RowTiles, N>(
        &self,
        device: &mut Device,
        w_dm: DmTensor<
            bf16,
            Chip,
            m![Out / ({ HalfOf<Out> })],
            m![
                Out % ({ HalfOf<Out> }) / 256,
                Out % 256 / 64,
                In / ({ SixteenthOf<In> })
            ],
            m![GateUpSplit, Out % 64, In % ({ SixteenthOf<In> })],
        >,
        input: &HbmTensor<bf16, Chip, Blk<R, In>>,
        out_3d: &mut HbmTensor<
            bf16,
            Chip,
            m![{ Tiles64<R> }, MlpThirds, Out / 64, Tile64, Out % 64],
        >,
        third: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> N {
        type Cl<Out> = m![Out / ({ HalfOf<Out> })];
        type Sl<In, Out> = m![
            Out % ({ HalfOf<Out> }) / 256,
            Out % 256 / 64,
            In / ({ SixteenthOf<In> })
        ];
        type SrcSl<In, Out> = m![
            Out % ({ HalfOf<Out> }) / 256,
            Tile64 / 16,
            In / ({ SixteenthOf<In> })
        ];
        type Red<Out> = m![Out % ({ HalfOf<Out> }) / 64, 1 # 16];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            Cl<Out>,
            Sl<In, Out>,
            m![Out % 8],
            m![
                GateUpSplit,
                Out % 64 / 8,
                In % ({ SixteenthOf<In> }) / 64,
                In % 64 / 16,
                In % 16 # 16
            ],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![
                Out % 8,
                GateUpSplit,
                Out % 64 / 8,
                In % ({ SixteenthOf<In> }) / 64,
                In % 64 / 16
            ], m![In % 16]>()
            .collect::<m![
                Out % 8,
                GateUpSplit,
                Out % 64 / 8,
                In % ({ SixteenthOf<In> }) / 64,
                In % 64 / 16
            ], m![In % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        let x_tiled = input.view();

        let run_tile = |device: &mut Device,
                        x_src: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            SrcSl<In, Out>,
            m![In % ({ SixteenthOf<In> }) / 64, Tile64 % 16, In % 64],
        >,
                        out_3d: &mut HbmTensor<
            bf16,
            Chip,
            m![{ Tiles64<R> }, MlpThirds, Out / 64, Tile64, Out % 64],
        >,
                        tile: usize| {
            let sum_dm: DmTensor<
                f32,
                Chip,
                Cl<Out>,
                Red<Out>,
                m![Tile64 % 16, Tile64 / 16, GateUpSplit, Out % 64],
            > = device
                .main
                .begin(x_src.view())
                .fetch::<m![Tile64 % 16, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16], m![In % 16]>()
                .switch::<
                    Sl<In, Out>,
                    m![Tile64 % 16, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Tile64 / 16],
                >(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 16,
                })
                .collect::<
                    m![Tile64 % 16, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Tile64 / 16],
                    m![In % 16 # 16],
                >()
                .contract_outer::<
                    m![
                        Tile64 % 16,
                        In % ({ SixteenthOf<In> }) / 64,
                        In % 64 / 16,
                        Tile64 / 16,
                        GateUpSplit,
                        Out % 64 / 8
                    ],
                    m![In % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Tile64 % 16, Tile64 / 16, GateUpSplit, Out % 64 / 8]>()
                .contract_lane::<
                    m![Tile64 % 16, Tile64 / 16, GateUpSplit, Out % 64 / 8],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red<Out>,
                    m![Tile64 % 16, Tile64 / 16, GateUpSplit, Out % 64 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();

            // Write natural contiguous `[Tile64 / 16, Tile64 % 16, Out % 64]` (`== [Tile64, 64]`)
            // so `out_dm.to_hbm` streams 32 contiguous 8 KB linear bursts into `out_3d`.
            let mut out_dm: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                Red<Out>,
                m![Tile64 / 16, Tile64 % 16, Out % 64],
            > = DmTensor::new();
            for q in 0..RowQuarters::SIZE {
                let up_vrf: VrfTensor<f32, Chip, Cl<Out>, Red<Out>, m![Tile64 % 16, Out % 64]> =
                    device
                        .sub
                        .begin(
                            sum_dm
                                .view()
                                .tile::<
                                    m![Tile64 / 16],
                                    1,
                                    m![Tile64 % 16, Tile64 / 16 = 1 # 4, GateUpSplit, Out % 64],
                                >(q)
                                .tile::<
                                    m![GateUpSplit],
                                    1,
                                    m![
                                        Tile64 % 16,
                                        Tile64 / 16 = 1 # 4,
                                        GateUpSplit = 1 # 2,
                                        Out % 64
                                    ],
                                >(1),
                        )
                        .fetch::<m![Tile64 % 16, Out % 64 / 8], m![Out % 8]>()
                        .collect::<m![Tile64 % 16, Out % 64 / 8], m![Out % 8]>()
                        .to_vrf();
                device
                    .main
                    .begin(
                        sum_dm
                            .view()
                            .tile::<
                                m![Tile64 / 16],
                                1,
                                m![Tile64 % 16, Tile64 / 16 = 1 # 4, GateUpSplit, Out % 64],
                            >(q)
                            .tile::<
                                m![GateUpSplit],
                                1,
                                m![
                                    Tile64 % 16,
                                    Tile64 / 16 = 1 # 4,
                                    GateUpSplit = 1 # 2,
                                    Out % 64
                                ],
                            >(0),
                    )
                    .fetch::<m![Tile64 % 16, Out % 64 / 8], m![Out % 8]>()
                    .collect::<m![Tile64 % 16, Out % 64 / 8], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Tile64 % 16, Out % 64 / 4], m![Out % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![Tile64 % 16, Out % 64 / 8], m![Out % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![Tile64 / 16],
                        1,
                        m![Tile64 / 16 = 1 #{!} 4, Tile64 % 16, Out % 64],
                    >(q));
            }
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                out_3d
                    .view_mut()
                    .tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                        MlpThirds,
                        Out / 64,
                        Tile64,
                        Out % 64
                    ]>(tile)
                    .tile::<m![MlpThirds], 1, m![
                        { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                        MlpThirds = 1 #{!} 3,
                        Out / 64,
                        Tile64,
                        Out % 64
                    ]>(third),
            );
        };

        R::for_each_prefix_tile(|tile| {
            let x_src: DmTensor<
                bf16,
                Chip,
                Cl<Out>,
                SrcSl<In, Out>,
                m![In % ({ SixteenthOf<In> }) / 64, Tile64 % 16, In % 64],
            > = x_tiled
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    In / 64,
                    Tile64,
                    In % 64
                ]>(tile)
                .to_dm(&mut device.tdma);
            run_tile(device, x_src, out_3d, tile);
        });
        let last = R::LAST_TILE;
        // Load `x_src` BEFORE `prefetch(device)` so `device.main` runs contraction + 4x SwiGLU
        // concurrently with `next_w_dm` streaming on `device.tdma`.
        let x_last: DmTensor<
            bf16,
            Chip,
            Cl<Out>,
            SrcSl<In, Out>,
            m![In % ({ SixteenthOf<In> }) / 64, Tile64 % 16, In % 64],
        > = x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                In / 64,
                Tile64,
                In % 64
            ]>(last)
            .to_dm(&mut device.tdma);
        let next = prefetch(device);
        run_tile(device, x_last, out_3d, last);
        next
    }
}

/// One transformer layer of the 28-layer Qwen3-TTS 1.7B Talker.
#[derive(DeviceSend)]
pub struct FastTalkerLayer {
    pub input_layernorm: HbmTensor<bf16, Chip, m![TalkHidden]>,
    pub qkv_proj: DualDenseOut32In8<TalkHidden, TalkQkv, false>,
    pub q_norm_w: HbmTensor<bf16, Chip, m![Head]>,
    pub k_norm_w: HbmTensor<bf16, Chip, m![Head]>,
    pub o_proj: DualDenseOut16In16Residual<TalkQueries, TalkHidden>,
    pub post_attention_layernorm: HbmTensor<bf16, Chip, m![TalkHidden]>,
    pub gate_up: [DualDenseOut16In16SwiGlu<TalkHidden, TalkMlpThird>; MlpThirds::SIZE],
    pub down_proj: DualDenseOut16In16Residual<TalkInter, TalkHidden>,
}

/// Persistent dense chunked KV cache for all 28 Talker layers (`16.91 GiB` HBM):
/// `[TalkKvHeads=8, TalkBatch=64, MaxKvChunks=36, KvChunk=64, Head=128]` (`cap = 2304`).
#[derive(DeviceSend)]
pub struct TalkKv {
    pub k: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, Head]>>,
}

/// Complete single-launch 28-layer Qwen3-TTS Talker weights and precomputed RoPE tables.
#[derive(DeviceSend)]
pub struct FastTalker {
    pub layers: [FastTalkerLayer; TalkLayers::SIZE],
    pub norm: HbmTensor<bf16, Chip, m![TalkHidden]>,
    pub codec_head: DualDenseOut32In8<TalkHidden, TalkedPad, true>,
    pub rope_cos: HbmTensor<bf16, Chip, m![TalkKvCap, HalfHead]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![TalkKvCap, HalfHead]>,
    pub chunk_offsets: HbmTensor<i32, Chip, m![KvChunk]>,
    pub init_max: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_sum: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_acc: HbmTensor<f32, Chip, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

fn load_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<FastTalkerLayer, LoadError> {
    let p = format!("model.layers.{idx}");
    let input_layernorm = cx.field(
        "input_layernorm",
        &format!("{p}.input_layernorm.weight"),
        |cx| HbmTensor::load(cx, from),
    )?;
    let q_vec = cx
        .field("q_proj", &format!("{p}.self_attn.q_proj.weight"), |cx| {
            from.host::<bf16, m![TalkQueries, TalkHidden], m![TalkQueries, TalkHidden]>(cx)
        })?
        .into_vec();
    let k_vec = cx
        .field("k_proj", &format!("{p}.self_attn.k_proj.weight"), |cx| {
            from.host::<bf16, m![TalkKvWidth, TalkHidden], m![TalkKvWidth, TalkHidden]>(cx)
        })?
        .into_vec();
    let v_vec = cx
        .field("v_proj", &format!("{p}.self_attn.v_proj.weight"), |cx| {
            from.host::<bf16, m![TalkKvWidth, TalkHidden], m![TalkKvWidth, TalkHidden]>(cx)
        })?
        .into_vec();
    let qkv_proj = DualDenseOut32In8::<TalkHidden, TalkQkv, false>::pack(
        cx,
        |out, inp| {
            if out < TalkQueries::SIZE {
                q_vec[out * TalkHidden::SIZE + inp].to_f32()
            } else if out < TalkQueries::SIZE + TalkKvWidth::SIZE {
                k_vec[(out - TalkQueries::SIZE) * TalkHidden::SIZE + inp].to_f32()
            } else {
                v_vec[(out - TalkQueries::SIZE - TalkKvWidth::SIZE) * TalkHidden::SIZE + inp]
                    .to_f32()
            }
        },
        |_| 0.0,
    )?;

    let q_norm_w = cx.field("q_norm_w", &format!("{p}.self_attn.q_norm.weight"), |cx| {
        HbmTensor::load(cx, from)
    })?;
    let k_norm_w = cx.field("k_norm_w", &format!("{p}.self_attn.k_norm.weight"), |cx| {
        HbmTensor::load(cx, from)
    })?;

    let o_vec = cx
        .field("o_proj", &format!("{p}.self_attn.o_proj.weight"), |cx| {
            from.host::<bf16, m![TalkHidden, TalkQueries], m![TalkHidden, TalkQueries]>(cx)
        })?
        .into_vec();
    let o_proj = DualDenseOut16In16Residual::<TalkQueries, TalkHidden>::pack(cx, |out, inp| {
        o_vec[out * TalkQueries::SIZE + inp].to_f32()
    })?;

    let post_attention_layernorm = cx.field(
        "post_attention_layernorm",
        &format!("{p}.post_attention_layernorm.weight"),
        |cx| HbmTensor::load(cx, from),
    )?;

    let g_vec = cx
        .field("gate_proj", &format!("{p}.mlp.gate_proj.weight"), |cx| {
            from.host::<bf16, m![TalkInter, TalkHidden], m![TalkInter, TalkHidden]>(cx)
        })?
        .into_vec();
    let u_vec = cx
        .field("up_proj", &format!("{p}.mlp.up_proj.weight"), |cx| {
            from.host::<bf16, m![TalkInter, TalkHidden], m![TalkInter, TalkHidden]>(cx)
        })?
        .into_vec();
    let d_vec = cx
        .field("down_proj", &format!("{p}.mlp.down_proj.weight"), |cx| {
            from.host::<bf16, m![TalkHidden, TalkInter], m![TalkHidden, TalkInter]>(cx)
        })?
        .into_vec();

    let mut gate_up_v = Vec::with_capacity(MlpThirds::SIZE);
    for third in 0..MlpThirds::SIZE {
        let base = third * TalkMlpThird::SIZE;
        gate_up_v.push(DualDenseOut16In16SwiGlu::<TalkHidden, TalkMlpThird>::pack(
            cx,
            |out, inp| g_vec[(base + out) * TalkHidden::SIZE + inp].to_f32(),
            |out, inp| u_vec[(base + out) * TalkHidden::SIZE + inp].to_f32(),
        )?);
    }
    let down_proj = DualDenseOut16In16Residual::<TalkInter, TalkHidden>::pack(cx, |out, inp| {
        d_vec[out * TalkInter::SIZE + inp].to_f32()
    })?;

    Ok(FastTalkerLayer {
        input_layernorm,
        qkv_proj,
        q_norm_w,
        k_norm_w,
        o_proj,
        post_attention_layernorm,
        gate_up: gate_up_v
            .try_into()
            .unwrap_or_else(|_| unreachable!("exactly 3 MLP thirds")),
        down_proj,
    })
}

impl<'a> Load<&'a Checkpoint> for FastTalker {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let mut layers = Vec::with_capacity(TalkLayers::SIZE);
        for idx in 0..TalkLayers::SIZE {
            layers.push(load_layer(context, from, idx)?);
        }
        let norm = context.field("norm", "model.norm.weight", |cx| HbmTensor::load(cx, from))?;
        let head_w = context
            .field("codec_head", "codec_head.weight", |cx| {
                from.host::<bf16, m![Talked, TalkHidden], m![Talked, TalkHidden]>(cx)
            })?
            .into_vec();
        let (_, eos) = context.config_number(from, "talker_config.codec_eos_token_id")?;
        let eos = eos as usize;
        // Suppress non-EOS control tokens `[2048..3072)` and padding `[3072..4096)` identically to `Conditional::load`.
        let codec_head = DualDenseOut32In8::<TalkHidden, TalkedPad, true>::pack(
            context,
            |out, inp| {
                if out < Talked::SIZE {
                    head_w[out * TalkHidden::SIZE + inp].to_f32()
                } else {
                    0.0
                }
            },
            |out| {
                if out < CODEBOOK || out == eos {
                    0.0
                } else {
                    -1e30
                }
            },
        )?;

        let mut cos_vec = Vec::with_capacity(TalkKvCap::SIZE * HalfHead::SIZE);
        let mut sin_vec = Vec::with_capacity(TalkKvCap::SIZE * HalfHead::SIZE);
        for pos in 0..TalkKvCap::SIZE {
            for k in 0..HalfHead::SIZE {
                let freq = 1.0 / ROPE_THETA.powf((2 * k) as f64 / Head::SIZE as f64);
                let angle = (pos as f64) * freq;
                cos_vec.push(bf16::from_f32(angle.cos() as f32));
                sin_vec.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let rope_cos = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkKvCap, HalfHead]>::from_vec(cos_vec),
        )?;
        let rope_sin = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkKvCap, HalfHead]>::from_vec(sin_vec),
        )?;
        let offsets: Vec<i32> = (0..KvChunk::SIZE as i32).collect();
        let chunk_offsets =
            HbmTensor::load(context, HostTensor::<i32, m![KvChunk]>::from_vec(offsets))?;
        let init_max = HbmTensor::load(
            context,
            HostTensor::<f32, m![TalkGroups, 1 # 8]>::from_vec(vec![
                -1e20f32;
                TalkGroups::SIZE * 8
            ]),
        )?;
        let init_sum = HbmTensor::load(
            context,
            HostTensor::<f32, m![TalkGroups, 1 # 8]>::from_vec(vec![0.0f32; TalkGroups::SIZE * 8]),
        )?;
        let init_acc = HbmTensor::load(
            context,
            HostTensor::<f32, m![Head / 32, TalkGroups # 8, Head % 32]>::from_vec(vec![
                0.0f32;
                4 * 8 * 32
            ]),
        )?;

        Ok(Self {
            layers: layers
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 28 talker layers")),
            norm,
            codec_head,
            rope_cos,
            rope_sin,
            chunk_offsets,
            init_max,
            init_sum,
            init_acc,
        })
    }
}

// --- 256-slice zero-HBM-roundtrip RmsNorm over block-contiguous `Blk<R, TalkHidden>` ---

type BlkNormCluster = m![Tile64 / 32];
type BlkNormSlices = m![[Tile64 % 32 / 4, TalkHidden / 64] # 256];
type BlkNormReduced = m![[Tile64 % 32 / 4, NormGroups32] # 256];
type BlkNormLanes = Lanes<
    m![Tile64 % 4, TalkHidden % 64 / 8],
    m![TalkHidden % 8],
    m![Tile64 % 4, TalkHidden % 64 / 4],
    m![TalkHidden % 4],
    m![Tile64 % 4, TalkHidden % 64 / 16],
    m![TalkHidden % 16],
>;

/// Convert row-major `[R, TalkHidden]` once at launch entry to block-contiguous `Blk<R, TalkHidden>`.
fn rowmajor_to_blk<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<R, TalkHidden>> {
    // SAFETY: `R == Tiles64<R> * Tile64`.
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, Tile64, TalkHidden]> =
        unsafe { input.view().reshape() };
    let mut out: HbmTensor<bf16, Chip, Blk<R, TalkHidden>> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles64::<R>::SIZE {
        let dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                Tile64,
                TalkHidden
            ]>(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile),
        );
    }
    out
}

/// Convert block-contiguous `Blk<TalkBatch, TalkHidden>` once at decode exit to row-major `[64, 2048]`.
fn blk_to_rowmajor_hidden(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<TalkBatch, TalkHidden>>,
) -> HbmTensor<bf16, Chip, m![TalkBatch, TalkHidden]> {
    let dm: DmTensor<bf16, Chip, BlkNormCluster, BlkNormSlices, m![Tile64 % 4, TalkHidden % 64]> =
        input
            .view()
            .tile::<m![{ Tiles64<TalkBatch> }], 1, m![
                { Tiles64<TalkBatch> } = 1 # ({ Tiles64<TalkBatch> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(0)
            .to_dm(&mut device.tdma);
    let out_t: HbmTensor<bf16, Chip, m![Tile64, TalkHidden]> = dm.to_hbm(&mut device.tdma);
    // SAFETY: `Tile64 == TalkBatch`.
    unsafe { out_t.reshape() }
}

/// Convert block-contiguous `Blk<TalkBatch, TalkedPad>` once at decode exit to row-major `[64, 4096]`.
fn blk_to_rowmajor_logits(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<TalkBatch, TalkedPad>>,
) -> HbmTensor<bf16, Chip, m![TalkBatch, TalkedPad]> {
    type LogitSlices = m![[Tile64 % 32 / 8, TalkedPad / 64] # 256];
    let dm: DmTensor<bf16, Chip, BlkNormCluster, LogitSlices, m![Tile64 % 8, TalkedPad % 64]> =
        input
            .view()
            .tile::<m![{ Tiles64<TalkBatch> }], 1, m![
                { Tiles64<TalkBatch> } = 1 # ({ Tiles64<TalkBatch> }),
                TalkedPad / 64,
                Tile64,
                TalkedPad % 64
            ]>(0)
            .to_dm(&mut device.tdma);
    let out_t: HbmTensor<bf16, Chip, m![Tile64, TalkedPad]> = dm.to_hbm(&mut device.tdma);
    // SAFETY: `Tile64 == TalkBatch`.
    unsafe { out_t.reshape() }
}

/// 256-slice per-row RmsNorm over block-contiguous `Blk<R, TalkHidden>` using an in-DM 32-way
/// all-reduce (zero HBM mean roundtrip, 512 B contiguous reads/writes per slice).
fn rms_norm_blk<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<R, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<R, TalkHidden>> {
    let w_dm: DmTensor<bf16, Chip, BlkNormCluster, BlkNormSlices, m![TalkHidden % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, BlkNormCluster, BlkNormSlices, m![TalkHidden % 64]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![TalkHidden % 64 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 64 / 8], m![TalkHidden % 8]>()
        .to_vrf();
    let mut out: HbmTensor<bf16, Chip, Blk<R, TalkHidden>> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles64::<R>::SIZE {
        let x_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = input
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile)
            .to_dm(&mut device.tdma);
        let mean: DmTensor<f32, Chip, BlkNormCluster, BlkNormReduced, m![Tile64 % 4, 1 # 8]> =
            Squares::<BlkNormLanes, TalkHidden, m![Tile64 % 4], m![TalkHidden / 64], EPSILON>::of(
                &mut device.main,
                x_dm.view(),
            )
            .vector_inter_slice_reduce::<BlkNormReduced, m![Tile64 % 4]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: Every slice of a row holds the same all-reduced row mean square.
        let mean: DmTensor<f32, Chip, BlkNormCluster, BlkNormSlices, m![Tile64 % 4, 1 # 8]> =
            unsafe { mean.reshape() };
        let inv_rms_vrf: VrfTensor<
            f32,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, 1 # 8],
        > = Root::<m![Tile64 % 4], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
        let y_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = Scale::<BlkNormLanes>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf).commit();
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile),
        );
    }
    out
}

// --- Fused DM HeadNorm + RoPE + Online-Softmax Chunked Attention (`KvChunk = 64`) ---

type AttnCluster = m![TalkKvHeads / 4];
type AttnSlices = m![[TalkKvHeads % 4, TalkBatch] # 256];
type PrefillAttnSlices = m![[TalkKvHeads % 4, PrefillQBatch] # 256];

fn head_norm_rope_dm<Outer: M, S: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]>,
    norm_w: &HbmTensor<bf16, Chip, m![Head]>,
    cos_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![HalfHead]>,
    sin_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![HalfHead]>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]> {
    type HeadNormLanes<O> = Lanes<
        m![{ O }, Head / 8],
        m![Head % 8],
        m![{ O }, Head / 4],
        m![Head % 4],
        m![{ O }, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, 1 # 8]> =
        Squares::<HeadNormLanes<Outer>, Head, Outer, m![1], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, 1 # 8]> =
        Root::<Outer, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();

    let w_dm: DmTensor<bf16, Chip, AttnCluster, S, m![Head]> = norm_w.to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![Head]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();

    let xn_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]> =
        Scale::<HeadNormLanes<Outer>>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf)
            .commit();

    // SAFETY: `Head == TwoHalves * HalfHead`.
    let xn_halves: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, TwoHalves, HalfHead]> =
        unsafe { xn_dm.reshape() };

    let cos_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]> = device
        .sub
        .begin(cos_dm.view())
        .fetch::<m![HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]> = device
        .sub
        .begin(sin_dm.view())
        .fetch::<m![HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let hi_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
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
    let hi_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(hi_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let lo_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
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
    let lo_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(lo_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, TwoHalves, HalfHead]> =
        DmTensor::new();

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

/// Online-softmax step over one 64-token KV chunk (`k_dm` and `v_dm` loaded back-to-back so
/// `v_dm` DMA overlaps with QK^T and softmax compute; peak DM ~40 KB/slice out of 512 KB).
#[allow(clippy::too_many_arguments)]
fn attend_chunk<S: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    v_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    pos_dm: &DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]>,
    chunk_base_dm: &DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]>,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
    running_max: &mut DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    running_sum: &mut DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    acc: &mut DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) {
    use BitReq::{Ignore, One};

    let base_vrf: VrfTensor<i32, Chip, AttnCluster, S, m![1 # 8]> = device
        .sub
        .begin(chunk_base_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let rel_pos_dm: DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]> = device
        .main
        .begin(pos_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &base_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let rel_pos_vrf: VrfTensor<i32, Chip, AttnCluster, S, m![1 # 8]> = device
        .sub
        .begin(rel_pos_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(offsets_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &rel_pos_vrf)
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .to_vrf();

    let scores: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> = {
        let k_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            S,
            m![KvChunk % 8],
            m![KvChunk / 8, Head / 16, Head % 16 # 16],
        > = device
            .sub
            .begin(k_dm.view())
            .fetch::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16]>()
            .collect::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
            .to_trf();
        device
            .main
            .begin(q_dm.view())
            .fetch::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16]>()
            .collect::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
            .contract_outer::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16], _, _, _>(
                &k_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![TalkGroups, KvChunk / 8]>()
            .contract_lane::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TalkGroups, KvChunk / 8, KvChunk % 8 / 4], m![KvChunk % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
            .vector_final()
            .commit_trim::<m![KvChunk % 8]>()
            .commit()
    };

    let c_max_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let prev_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    let new_max_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(c_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &prev_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(new_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let alpha_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let alpha_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let probs: DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> = device
        .main
        .begin(scores.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .cast::<bf16, m![KvChunk % 8 # 16]>()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();

    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let scaled_sum: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    *running_sum = Op::forward(&Add, &mut *device, (scaled_sum.view(), c_sum_dm.view()));
    *running_max = new_max_dm;

    let alpha_pad_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups # 8], m![1 # 8]>()
        .collect::<m![TalkGroups # 8], m![1 # 8]>()
        .to_vrf();
    let scaled_acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(acc.view())
            .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_pad_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();

    let chunk_out: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(v_dm.view())
            .fetch::<m![Head / 32, KvChunk], m![Head % 32]>()
            .collect::<m![Head / 32, KvChunk, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32]>()
            .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();

    *acc = Op::forward(&Add, &mut *device, (scaled_acc.view(), chunk_out.view()));
}

fn finalize_attend_dm<S: M>(
    device: &mut Device,
    running_sum: &DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    acc: &DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]> {
    let mass_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, 1 # 8]> = device
        .sub
        .begin(mass_dm.view())
        .fetch::<m![TalkGroups # 8], m![1 # 8]>()
        .collect::<m![TalkGroups # 8], m![1 # 8]>()
        .to_vrf();

    let normed_f32: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(acc.view())
            .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_div(&mass_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();

    device
        .main
        .begin(normed_f32.view())
        .fetch::<m![TalkGroups, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![TalkGroups, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit()
}

fn finalize_attend(
    device: &mut Device,
    running_sum: &DmTensor<f32, Chip, AttnCluster, AttnSlices, m![TalkGroups, 1 # 8]>,
    acc: &DmTensor<f32, Chip, AttnCluster, AttnSlices, m![Head / 32, TalkGroups # 8, Head % 32]>,
) -> HbmTensor<bf16, Chip, Blk<TalkBatch, TalkQueries>> {
    let out_dm = finalize_attend_dm(device, running_sum, acc);
    // SAFETY: `Head == TwoHalves * HalfHead` (`128 == 2 * 64`).
    let out_split: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![TalkGroups, TwoHalves, HalfHead],
    > = unsafe { out_dm.reshape() };
    let out_blk: HbmTensor<
        bf16,
        Chip,
        m![TalkKvHeads, TalkGroups, TwoHalves, TalkBatch, HalfHead],
    > = out_split.to_hbm(&mut device.tdma);
    // SAFETY: `Tiles64<TalkBatch> == 1`, `TalkKvHeads * TalkGroups * TwoHalves == TalkQueries / 64`,
    // `TalkBatch == Tile64`, `HalfHead == TalkQueries % 64`.
    unsafe { out_blk.reshape() }
}

fn init_attend_state<S: M>(
    model: &FastTalker,
    device: &mut Device,
    pos_dm: &DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]>,
) -> (
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
    DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]>,
) {
    let chunk_base_dm: DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]> = device
        .main
        .begin(pos_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let running_max: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> =
        model.init_max.to_dm(&mut device.tdma);
    let running_sum: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> =
        model.init_sum.to_dm(&mut device.tdma);
    let acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        model.init_acc.to_dm(&mut device.tdma);
    (running_max, running_sum, acc, chunk_base_dm)
}

fn step_chunk_base<S: M>(
    device: &mut Device,
    chunk_base_dm: &DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]>,
) -> DmTensor<i32, Chip, AttnCluster, S, m![1 # 8]> {
    device
        .main
        .begin(chunk_base_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, KvChunk::SIZE as i32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// Device-side zero-initializer for one layer's KV tensor (`0.4 ms/layer`, `11 ms` for all 28).
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct ZeroTalkKvLayer;

impl<E>
    Module<
        &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
        E,
        &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, Head]>,
    > for ZeroTalkKvLayer
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, Head]>,
        zero_chunk: &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
    ) {
        let z_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KvChunk, Head]> =
            zero_chunk.to_dm(&mut device.tdma);
        for c in 0..MaxKvChunks::SIZE {
            z_dm.view().to_hbm_view(
                &mut device.tdma,
                kv.view_mut().tile::<m![MaxKvChunks], 1, m![
                    TalkKvHeads,
                    TalkBatch,
                    MaxKvChunks = 1 #{!} 36,
                    KvChunk,
                    Head
                ]>(c),
            );
        }
    }
}

/// Single-launch 28-layer Talker decode for `B <= 64` streams (slots `0..64` in dense `TalkKv`).
#[derive(DeviceSend)]
pub struct FastTalkerDecodeLaunch<'a> {
    pub model: &'a FastTalker,
}

impl<X> !Op<X> for FastTalkerDecodeLaunch<'_> {}

type QkvWeightDm = DmTensor<
    bf16,
    Chip,
    m![TalkQkv / ({ HalfOf<TalkQkv> })],
    m![
        TalkQkv % ({ HalfOf<TalkQkv> }) / 512,
        TalkQkv % 512 / 64,
        TalkHidden / ({ EighthOf<TalkHidden> })
    ],
    m![TalkQkv % 64, TalkHidden % ({ EighthOf<TalkHidden> })],
>;

#[allow(clippy::too_many_arguments)]
fn run_decode_layer<N>(
    model: &FastTalker,
    device: &mut Device,
    kv: &mut TalkKv,
    l: usize,
    h: HbmTensor<bf16, Chip, Blk<TalkBatch, TalkHidden>>,
    qkv_w: QkvWeightDm,
    cos_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    sin_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    pos_dm: &DmTensor<i32, Chip, AttnCluster, AttnSlices, m![1 # 8]>,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, AttnSlices, m![KvChunk]>,
    kv_write_offsets: &HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch]>,
    active_chunks: usize,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk<TalkBatch, TalkHidden>>, N) {
    let layer = &model.layers[l];
    let normed = rms_norm_blk(device, &h, &layer.input_layernorm);
    let (qkv, ()) = layer.qkv_proj.run_staged(device, qkv_w, &normed, |_| ());

    // SAFETY: `Blk<TalkBatch, TalkQkv> == [1, 64, 64, 64]` ==
    // `[QkvHalves(2), TalkKvHeads(8), TalkGroups(2), TwoHalves(2), TalkBatch(64), HalfHead(64)]` ==
    // `[QkvQuarters(4), TalkKvHeads(8), TwoHalves(2), TalkBatch(64), HalfHead(64)]`.
    let qkv_q: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            QkvHalves,
            TalkKvHeads,
            TalkGroups,
            TwoHalves,
            TalkBatch,
            HalfHead
        ],
    > = unsafe { qkv.view().reshape() };
    let qkv_kv: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![QkvQuarters, TalkKvHeads, TwoHalves, TalkBatch, HalfHead],
    > = unsafe { qkv.view().reshape() };

    let q_dm_split: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlices,
        m![TalkGroups, TwoHalves, HalfHead],
    > = qkv_q
        .tile::<m![QkvHalves], 1, m![
            QkvHalves = 1 # 2,
            TalkKvHeads,
            TalkGroups,
            TwoHalves,
            TalkBatch,
            HalfHead
        ]>(0)
        .to_dm(&mut device.tdma);
    let q_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]> =
        unsafe { q_dm_split.reshape() };
    let q_dm = head_norm_rope_dm::<m![TalkGroups], AttnSlices>(
        device,
        q_dm_in,
        &layer.q_norm_w,
        cos_dm,
        sin_dm,
    );
    let k_dm_split: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TwoHalves, HalfHead]> = qkv_kv
        .tile::<m![QkvQuarters], 1, m![
            QkvQuarters = 1 # 4,
            TalkKvHeads,
            TwoHalves,
            TalkBatch,
            HalfHead
        ]>(2)
        .to_dm(&mut device.tdma);
    let k_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![1, Head]> =
        unsafe { k_dm_split.reshape() };
    let k_dm =
        head_norm_rope_dm::<m![1], AttnSlices>(device, k_dm_in, &layer.k_norm_w, cos_dm, sin_dm);
    let v_dm_split: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TwoHalves, HalfHead]> = qkv_kv
        .tile::<m![QkvQuarters], 1, m![
            QkvQuarters = 1 # 4,
            TalkKvHeads,
            TwoHalves,
            TalkBatch,
            HalfHead
        ]>(3)
        .to_dm(&mut device.tdma);
    let v_dm_1d: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]> =
        unsafe { v_dm_split.reshape() };

    {
        let k_layer = &mut kv.k[l];
        let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
            unsafe { k_layer.view_mut().reshape() };
        let k_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> =
            unsafe { k_dm.view().reshape() };
        k_flat
            .scatter::<m![TalkKvSlots], m![Head]>()
            .by_byte_offsets(kv_write_offsets.view())
            .from_dm_view(&mut device.tdma, k_dm_1d);
    }
    {
        let v_layer = &mut kv.v[l];
        let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
            unsafe { v_layer.view_mut().reshape() };
        v_flat
            .scatter::<m![TalkKvSlots], m![Head]>()
            .by_byte_offsets(kv_write_offsets.view())
            .from_dm_view(&mut device.tdma, v_dm_1d.view());
    }

    let (mut r_max, mut r_sum, mut acc, mut chunk_base_dm) =
        init_attend_state(model, device, pos_dm);
    for c in 0..active_chunks {
        let k_chunk: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KvChunk, Head]> = kv.k[l]
            .view()
            .tile::<m![MaxKvChunks], 1, m![
                TalkKvHeads,
                TalkBatch,
                MaxKvChunks = 1 # 36,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut device.tdma);
        let v_chunk: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KvChunk, Head]> = kv.v[l]
            .view()
            .tile::<m![MaxKvChunks], 1, m![
                TalkKvHeads,
                TalkBatch,
                MaxKvChunks = 1 # 36,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut device.tdma);
        attend_chunk(
            device,
            &q_dm,
            k_chunk,
            v_chunk,
            pos_dm,
            &chunk_base_dm,
            offsets_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        chunk_base_dm = step_chunk_base(device, &chunk_base_dm);
    }
    let o_w = layer.o_proj.stage_weight(device);
    let attn_out = finalize_attend(device, &r_sum, &acc);

    let (h_mid, g0_w) = layer.o_proj.run_staged(device, o_w, &attn_out, &h, |d| {
        layer.gate_up[0].stage_weight(d)
    });
    let normed2 = rms_norm_blk(device, &h_mid, &layer.post_attention_layernorm);
    let mut act_3d: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles64<TalkBatch> }, MlpThirds, TalkMlpThird / 64, Tile64, TalkMlpThird % 64],
    > = HbmTensor::new();
    let g1_w =
        layer.gate_up[0].run_into_third_staged(device, g0_w, &normed2, &mut act_3d, 0, |d| {
            layer.gate_up[1].stage_weight(d)
        });
    let g2_w =
        layer.gate_up[1].run_into_third_staged(device, g1_w, &normed2, &mut act_3d, 1, |d| {
            layer.gate_up[2].stage_weight(d)
        });
    let down_w =
        layer.gate_up[2].run_into_third_staged(device, g2_w, &normed2, &mut act_3d, 2, |d| {
            layer.down_proj.stage_weight(d)
        });
    // SAFETY: `MlpThirds * (TalkMlpThird / 64) == TalkInter / 64`, `TalkMlpThird % 64 == TalkInter % 64`.
    let act: HbmTensor<bf16, Chip, Blk<TalkBatch, TalkInter>> = unsafe { act_3d.reshape() };
    layer
        .down_proj
        .run_staged(device, down_w, &act, &h_mid, prefetch_next)
}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![TalkBatch, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKv,
    > for FastTalkerDecodeLaunch<'_>
{
    type Output = (
        HbmTensor<bf16, Chip, m![TalkBatch, TalkHidden]>,
        HbmTensor<bf16, Chip, m![TalkBatch, TalkedPad]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKv,
        (input, positions, rope_offsets, kv_write_offsets, active_chunks_t): (
            &'x HbmTensor<bf16, Chip, m![TalkBatch, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let cos_rows: HbmTensor<bf16, Chip, m![TalkBatch, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_cos, rope_offsets));
        let sin_rows: HbmTensor<bf16, Chip, m![TalkBatch, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_sin, rope_offsets));
        let cos_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
            cos_rows.to_dm(&mut device.tdma);
        let sin_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
            sin_rows.to_dm(&mut device.tdma);
        let pos_dm: DmTensor<i32, Chip, AttnCluster, AttnSlices, m![1 # 8]> =
            positions.to_dm(&mut device.tdma);
        let offsets_dm: DmTensor<i32, Chip, AttnCluster, AttnSlices, m![KvChunk]> =
            self.model.chunk_offsets.to_dm(&mut device.tdma);
        let active_chunks = active_chunks_t.extent::<m![MaxKvChunks]>();

        let mut h = rowmajor_to_blk(device, input);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_decode_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_dm,
                &sin_dm,
                &pos_dm,
                &offsets_dm,
                kv_write_offsets,
                active_chunks,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (h_last, codec_w) = run_decode_layer(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_dm,
            &sin_dm,
            &pos_dm,
            &offsets_dm,
            kv_write_offsets,
            active_chunks,
            |d| self.model.codec_head.stage_weight(d),
        );

        let h_norm_blk = rms_norm_blk(device, &h_last, &self.model.norm);
        let (logits_blk, ()) =
            self.model
                .codec_head
                .run_staged(device, codec_w, &h_norm_blk, |_| ());
        let h_norm = blk_to_rowmajor_hidden(device, &h_norm_blk);
        let logits = blk_to_rowmajor_logits(device, &logits_blk);
        (h_norm, logits)
    }
}

/// Attend one 64-row prefill query block `q_dm` against `TalkKv[slot][0..active_chunks]`.
#[allow(clippy::too_many_arguments)]
fn attend_prefill_slot(
    model: &FastTalker,
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, Head]>,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]>,
    pos_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]>,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]>,
    slot: usize,
    active_chunks: usize,
) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]> {
    let k_slot = k_layer.view().tile::<m![TalkBatch], 1, m![
        TalkKvHeads,
        TalkBatch = 1 # 64,
        MaxKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let v_slot = v_layer.view().tile::<m![TalkBatch], 1, m![
        TalkKvHeads,
        TalkBatch = 1 # 64,
        MaxKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let (mut r_max, mut r_sum, mut acc, mut base) = init_attend_state(model, device, pos_dm);
    for c in 0..active_chunks {
        let k_chunk: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk, Head]> =
            k_slot
                .tile::<m![MaxKvChunks], 1, m![
                    TalkKvHeads,
                    TalkBatch = 1 # 64,
                    MaxKvChunks = 1 # 36,
                    KvChunk,
                    Head
                ]>(c)
                .to_dm(&mut device.tdma);
        let v_chunk: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk, Head]> =
            v_slot
                .tile::<m![MaxKvChunks], 1, m![
                    TalkKvHeads,
                    TalkBatch = 1 # 64,
                    MaxKvChunks = 1 # 36,
                    KvChunk,
                    Head
                ]>(c)
                .to_dm(&mut device.tdma);
        attend_chunk(
            device, q_dm, k_chunk, v_chunk, pos_dm, &base, offsets_dm, &mut r_max, &mut r_sum,
            &mut acc,
        );
        base = step_chunk_base(device, &base);
    }
    finalize_attend_dm(device, &r_sum, &acc)
}

/// Single-launch 28-layer Talker prefill for one `<= 64`-token block into dense `TalkKv[slot]`.
#[derive(DeviceSend)]
pub struct FastTalkerPrefill64Launch<'a> {
    pub model: &'a FastTalker,
}

impl<X> !Op<X> for FastTalkerPrefill64Launch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![PrefillQBatch, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKv,
    > for FastTalkerPrefill64Launch<'_>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKv,
        (input, positions, rope_offsets, kv_write, slot_t, active_chunks_t): (
            &'x HbmTensor<bf16, Chip, m![PrefillQBatch, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) {
        let cos_all: HbmTensor<bf16, Chip, m![PrefillQBatch, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_cos, rope_offsets));
        let sin_all: HbmTensor<bf16, Chip, m![PrefillQBatch, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_sin, rope_offsets));
        let cos_dm: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> =
            cos_all.to_dm(&mut device.tdma);
        let sin_dm: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> =
            sin_all.to_dm(&mut device.tdma);
        let pos_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> =
            positions.to_dm(&mut device.tdma);
        let offsets_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]> =
            self.model.chunk_offsets.to_dm(&mut device.tdma);

        let slot = slot_t.extent::<m![TalkBatch]>();
        let active_chunks = active_chunks_t.extent::<m![MaxKvChunks]>();

        let mut h = rowmajor_to_blk(device, input);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        #[allow(clippy::too_many_arguments)]
        fn run_layer<N>(
            model: &FastTalker,
            device: &mut Device,
            kv: &mut TalkKv,
            l: usize,
            h: HbmTensor<bf16, Chip, Blk<PrefillQBatch, TalkHidden>>,
            qkv_w: QkvWeightDm,
            cos_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]>,
            sin_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]>,
            pos_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]>,
            offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]>,
            kv_write: &HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            slot: usize,
            active_chunks: usize,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, Blk<PrefillQBatch, TalkHidden>>, N) {
            let layer = &model.layers[l];
            let normed = rms_norm_blk(device, &h, &layer.input_layernorm);
            let (qkv, ()) = layer.qkv_proj.run_staged(device, qkv_w, &normed, |_| ());

            let qkv_q: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    QkvHalves,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = unsafe { qkv.view().reshape() };
            let qkv_kv: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![QkvQuarters, TalkKvHeads, TwoHalves, PrefillQBatch, HalfHead],
            > = unsafe { qkv.view().reshape() };

            let q_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkGroups, TwoHalves, HalfHead],
            > = qkv_q
                .tile::<m![QkvHalves], 1, m![
                    QkvHalves = 1 # 2,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(0)
                .to_dm(&mut device.tdma);
            let q_in: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]> =
                unsafe { q_split.reshape() };
            let q_dm = head_norm_rope_dm::<m![TalkGroups], PrefillAttnSlices>(
                device,
                q_in,
                &layer.q_norm_w,
                cos_dm,
                sin_dm,
            );
            let k_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TwoHalves, HalfHead],
            > = qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    QkvQuarters = 1 # 4,
                    TalkKvHeads,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(2)
                .to_dm(&mut device.tdma);
            let k_in: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![1, Head]> =
                unsafe { k_split.reshape() };
            let k_dm = head_norm_rope_dm::<m![1], PrefillAttnSlices>(
                device,
                k_in,
                &layer.k_norm_w,
                cos_dm,
                sin_dm,
            );
            let v_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TwoHalves, HalfHead],
            > = qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    QkvQuarters = 1 # 4,
                    TalkKvHeads,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(3)
                .to_dm(&mut device.tdma);
            let v_dm_1d: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![Head]> =
                unsafe { v_split.reshape() };
            {
                let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
                    unsafe { kv.k[l].view_mut().reshape() };
                let k_dm_1d: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![Head],
                > = unsafe { k_dm.view().reshape() };
                k_flat
                    .scatter::<m![TalkKvSlots], m![Head]>()
                    .by_byte_offsets(kv_write.view())
                    .from_dm_view(&mut device.tdma, k_dm_1d);
            }
            {
                let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
                    unsafe { kv.v[l].view_mut().reshape() };
                v_flat
                    .scatter::<m![TalkKvSlots], m![Head]>()
                    .by_byte_offsets(kv_write.view())
                    .from_dm_view(&mut device.tdma, v_dm_1d.view());
            }

            let out_dm = attend_prefill_slot(
                model,
                device,
                &kv.k[l],
                &kv.v[l],
                &q_dm,
                pos_dm,
                offsets_dm,
                slot,
                active_chunks,
            );
            drop(q_dm);
            let o_w = layer.o_proj.stage_weight(device);
            let out_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkGroups, TwoHalves, HalfHead],
            > = unsafe { out_dm.reshape() };
            let attn_blk: HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, TalkGroups, TwoHalves, PrefillQBatch, HalfHead],
            > = out_split.to_hbm(&mut device.tdma);
            let attn_out: HbmTensor<bf16, Chip, Blk<PrefillQBatch, TalkQueries>> =
                unsafe { attn_blk.reshape() };

            let (h_mid, g0_w) = layer.o_proj.run_staged(device, o_w, &attn_out, &h, |d| {
                layer.gate_up[0].stage_weight(d)
            });
            let normed2 = rms_norm_blk(device, &h_mid, &layer.post_attention_layernorm);
            let mut act_3d: HbmTensor<
                bf16,
                Chip,
                m![
                    { Tiles64<PrefillQBatch> },
                    MlpThirds,
                    TalkMlpThird / 64,
                    Tile64,
                    TalkMlpThird % 64
                ],
            > = HbmTensor::new();
            let g1_w = layer.gate_up[0].run_into_third_staged(
                device,
                g0_w,
                &normed2,
                &mut act_3d,
                0,
                |d| layer.gate_up[1].stage_weight(d),
            );
            let g2_w = layer.gate_up[1].run_into_third_staged(
                device,
                g1_w,
                &normed2,
                &mut act_3d,
                1,
                |d| layer.gate_up[2].stage_weight(d),
            );
            let down_w = layer.gate_up[2].run_into_third_staged(
                device,
                g2_w,
                &normed2,
                &mut act_3d,
                2,
                |d| layer.down_proj.stage_weight(d),
            );
            let act: HbmTensor<bf16, Chip, Blk<PrefillQBatch, TalkInter>> =
                unsafe { act_3d.reshape() };
            layer
                .down_proj
                .run_staged(device, down_w, &act, &h_mid, prefetch_next)
        }

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_dm,
                &sin_dm,
                &pos_dm,
                &offsets_dm,
                kv_write,
                slot,
                active_chunks,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (_h_last, ()) = run_layer(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_dm,
            &sin_dm,
            &pos_dm,
            &offsets_dm,
            kv_write,
            slot,
            active_chunks,
            |_| (),
        );
    }
}

/// Single-launch 28-layer Talker prefill for two 64-token blocks (one `<= 128`-tok prompt or two
/// independent `<= 64`-tok prompts packed in one weight pass).
#[derive(DeviceSend)]
pub struct FastTalkerPrefillLaunch<'a> {
    pub model: &'a FastTalker,
}

impl<X> !Op<X> for FastTalkerPrefillLaunch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![PrefillRows, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKv,
    > for FastTalkerPrefillLaunch<'_>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKv,
        (
            input,
            positions,
            rope_offsets,
            kv_write_lo,
            kv_write_hi,
            slot_lo_t,
            slot_hi_t,
            chunks_lo_t,
            chunks_hi_t,
        ): (
            &'x HbmTensor<bf16, Chip, m![PrefillRows, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) {
        let cos_all: HbmTensor<bf16, Chip, m![PrefillRows, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_cos, rope_offsets));
        let sin_all: HbmTensor<bf16, Chip, m![PrefillRows, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_sin, rope_offsets));
        let cos_2: HbmTensorView<'_, bf16, Chip, m![PrefillHalves, PrefillQBatch, HalfHead]> =
            unsafe { cos_all.view().reshape() };
        let sin_2: HbmTensorView<'_, bf16, Chip, m![PrefillHalves, PrefillQBatch, HalfHead]> =
            unsafe { sin_all.view().reshape() };
        let cos_lo: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> = cos_2
            .tile::<m![PrefillHalves], 1, m![PrefillHalves = 1 # 2, PrefillQBatch, HalfHead]>(0)
            .to_dm(&mut device.tdma);
        let cos_hi: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> = cos_2
            .tile::<m![PrefillHalves], 1, m![PrefillHalves = 1 # 2, PrefillQBatch, HalfHead]>(1)
            .to_dm(&mut device.tdma);
        let sin_lo: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> = sin_2
            .tile::<m![PrefillHalves], 1, m![PrefillHalves = 1 # 2, PrefillQBatch, HalfHead]>(0)
            .to_dm(&mut device.tdma);
        let sin_hi: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> = sin_2
            .tile::<m![PrefillHalves], 1, m![PrefillHalves = 1 # 2, PrefillQBatch, HalfHead]>(1)
            .to_dm(&mut device.tdma);

        let pos_2: HbmTensorView<'_, i32, Chip, m![PrefillHalves, PrefillQBatch]> =
            unsafe { positions.view().reshape() };
        let pos_lo_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = pos_2
            .tile::<m![PrefillHalves], 1, m![PrefillHalves = 1 # 2, PrefillQBatch]>(0)
            .to_dm(&mut device.tdma);
        let pos_hi_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = pos_2
            .tile::<m![PrefillHalves], 1, m![PrefillHalves = 1 # 2, PrefillQBatch]>(1)
            .to_dm(&mut device.tdma);
        let offsets_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]> =
            self.model.chunk_offsets.to_dm(&mut device.tdma);

        let slot_lo = slot_lo_t.extent::<m![TalkBatch]>();
        let slot_hi = slot_hi_t.extent::<m![TalkBatch]>();
        let chunks_lo = chunks_lo_t.extent::<m![MaxKvChunks]>();
        let chunks_hi = chunks_hi_t.extent::<m![MaxKvChunks]>();

        let mut h = rowmajor_to_blk(device, input);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        #[allow(clippy::too_many_arguments)]
        fn run_layer<N>(
            model: &FastTalker,
            device: &mut Device,
            kv: &mut TalkKv,
            l: usize,
            h: HbmTensor<bf16, Chip, Blk<PrefillRows, TalkHidden>>,
            qkv_w: QkvWeightDm,
            cos_lo: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]>,
            cos_hi: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]>,
            sin_lo: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]>,
            sin_hi: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]>,
            pos_lo_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]>,
            pos_hi_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]>,
            offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]>,
            kv_write_lo: &HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            kv_write_hi: &HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>,
            slot_lo: usize,
            slot_hi: usize,
            chunks_lo: usize,
            chunks_hi: usize,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, Blk<PrefillRows, TalkHidden>>, N) {
            let layer = &model.layers[l];
            let normed = rms_norm_blk(device, &h, &layer.input_layernorm);
            let (qkv, ()) = layer.qkv_proj.run_staged(device, qkv_w, &normed, |_| ());

            let qkv_q: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    PrefillHalves,
                    QkvHalves,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = unsafe { qkv.view().reshape() };
            let qkv_kv: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    PrefillHalves,
                    QkvQuarters,
                    TalkKvHeads,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = unsafe { qkv.view().reshape() };

            let mut extract_and_scatter = |dev: &mut Device,
                                           half: usize,
                                           c_r: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![HalfHead],
            >,
                                           s_r: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![HalfHead],
            >,
                                           kv_off: &HbmTensor<
                i32,
                Chip,
                m![TalkKvHeads, PrefillQBatch],
            >|
             -> DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkGroups, Head],
            > {
                let q_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, TwoHalves, HalfHead],
                > = qkv_q
                    .tile::<m![PrefillHalves], 1, m![
                        PrefillHalves = 1 # 2,
                        QkvHalves,
                        TalkKvHeads,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(half)
                    .tile::<m![QkvHalves], 1, m![
                        PrefillHalves = 1 # 2,
                        QkvHalves = 1 # 2,
                        TalkKvHeads,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(0)
                    .to_dm(&mut dev.tdma);
                let q_in: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, Head],
                > = unsafe { q_split.reshape() };
                let q_dm = head_norm_rope_dm::<m![TalkGroups], PrefillAttnSlices>(
                    dev,
                    q_in,
                    &layer.q_norm_w,
                    c_r,
                    s_r,
                );
                let k_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TwoHalves, HalfHead],
                > = qkv_kv
                    .tile::<m![PrefillHalves], 1, m![
                        PrefillHalves = 1 # 2,
                        QkvQuarters,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(half)
                    .tile::<m![QkvQuarters], 1, m![
                        PrefillHalves = 1 # 2,
                        QkvQuarters = 1 # 4,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(2)
                    .to_dm(&mut dev.tdma);
                let k_in: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![1, Head]> =
                    unsafe { k_split.reshape() };
                let k_dm = head_norm_rope_dm::<m![1], PrefillAttnSlices>(
                    dev,
                    k_in,
                    &layer.k_norm_w,
                    c_r,
                    s_r,
                );
                let v_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TwoHalves, HalfHead],
                > = qkv_kv
                    .tile::<m![PrefillHalves], 1, m![
                        PrefillHalves = 1 # 2,
                        QkvQuarters,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(half)
                    .tile::<m![QkvQuarters], 1, m![
                        PrefillHalves = 1 # 2,
                        QkvQuarters = 1 # 4,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(3)
                    .to_dm(&mut dev.tdma);
                let v_dm_1d: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![Head]> =
                    unsafe { v_split.reshape() };
                {
                    let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
                        unsafe { kv.k[l].view_mut().reshape() };
                    let k_dm_1d: DmTensorView<
                        '_,
                        bf16,
                        Chip,
                        AttnCluster,
                        PrefillAttnSlices,
                        m![Head],
                    > = unsafe { k_dm.view().reshape() };
                    k_flat
                        .scatter::<m![TalkKvSlots], m![Head]>()
                        .by_byte_offsets(kv_off.view())
                        .from_dm_view(&mut dev.tdma, k_dm_1d);
                }
                {
                    let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
                        unsafe { kv.v[l].view_mut().reshape() };
                    v_flat
                        .scatter::<m![TalkKvSlots], m![Head]>()
                        .by_byte_offsets(kv_off.view())
                        .from_dm_view(&mut dev.tdma, v_dm_1d.view());
                }
                q_dm
            };
            let q_lo = extract_and_scatter(device, 0, cos_lo, sin_lo, kv_write_lo);
            let q_hi = extract_and_scatter(device, 1, cos_hi, sin_hi, kv_write_hi);

            let mut attn_2: HbmTensor<
                bf16,
                Chip,
                m![
                    PrefillHalves,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = HbmTensor::new();
            let out_lo = attend_prefill_slot(
                model, device, &kv.k[l], &kv.v[l], &q_lo, pos_lo_dm, offsets_dm, slot_lo, chunks_lo,
            );
            drop(q_lo);
            let out_hi = attend_prefill_slot(
                model, device, &kv.k[l], &kv.v[l], &q_hi, pos_hi_dm, offsets_dm, slot_hi, chunks_hi,
            );
            drop(q_hi);
            let out_lo_s: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkGroups, TwoHalves, HalfHead],
            > = unsafe { out_lo.reshape() };
            let out_hi_s: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkGroups, TwoHalves, HalfHead],
            > = unsafe { out_hi.reshape() };
            out_lo_s.view().to_hbm_view(
                &mut device.tdma,
                attn_2.view_mut().tile::<m![PrefillHalves], 1, m![
                    PrefillHalves = 1 #{!} 2,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(0),
            );
            out_hi_s.view().to_hbm_view(
                &mut device.tdma,
                attn_2.view_mut().tile::<m![PrefillHalves], 1, m![
                    PrefillHalves = 1 #{!} 2,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(1),
            );
            let o_w = layer.o_proj.stage_weight(device);
            let attn_out: HbmTensor<bf16, Chip, Blk<PrefillRows, TalkQueries>> =
                unsafe { attn_2.reshape() };

            let (h_mid, g0_w) = layer.o_proj.run_staged(device, o_w, &attn_out, &h, |d| {
                layer.gate_up[0].stage_weight(d)
            });
            let normed2 = rms_norm_blk(device, &h_mid, &layer.post_attention_layernorm);
            let mut act_3d: HbmTensor<
                bf16,
                Chip,
                m![
                    { Tiles64<PrefillRows> },
                    MlpThirds,
                    TalkMlpThird / 64,
                    Tile64,
                    TalkMlpThird % 64
                ],
            > = HbmTensor::new();
            let g1_w = layer.gate_up[0].run_into_third_staged(
                device,
                g0_w,
                &normed2,
                &mut act_3d,
                0,
                |d| layer.gate_up[1].stage_weight(d),
            );
            let g2_w = layer.gate_up[1].run_into_third_staged(
                device,
                g1_w,
                &normed2,
                &mut act_3d,
                1,
                |d| layer.gate_up[2].stage_weight(d),
            );
            let down_w = layer.gate_up[2].run_into_third_staged(
                device,
                g2_w,
                &normed2,
                &mut act_3d,
                2,
                |d| layer.down_proj.stage_weight(d),
            );
            let act: HbmTensor<bf16, Chip, Blk<PrefillRows, TalkInter>> =
                unsafe { act_3d.reshape() };
            layer
                .down_proj
                .run_staged(device, down_w, &act, &h_mid, prefetch_next)
        }

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_lo,
                &cos_hi,
                &sin_lo,
                &sin_hi,
                &pos_lo_dm,
                &pos_hi_dm,
                &offsets_dm,
                kv_write_lo,
                kv_write_hi,
                slot_lo,
                slot_hi,
                chunks_lo,
                chunks_hi,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (_h_last, ()) = run_layer(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_lo,
            &cos_hi,
            &sin_lo,
            &sin_hi,
            &pos_lo_dm,
            &pos_hi_dm,
            &offsets_dm,
            kv_write_lo,
            kv_write_hi,
            slot_lo,
            slot_hi,
            chunks_lo,
            chunks_hi,
            |_| (),
        );
    }
}

/// Single-launch 28-layer Talker prefill for four 64-token blocks (up to 4 prompts of `<= 64`
/// tokens or 2 prompts of `<= 128` tokens sharing ONE `2.69 GB` weight load across all 28 layers).
#[derive(DeviceSend)]
pub struct FastTalkerPrefill256Launch<'a> {
    pub model: &'a FastTalker,
}

impl<X> !Op<X> for FastTalkerPrefill256Launch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![PrefillRows256, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows256]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows256]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
        ),
        E,
        &mut TalkKv,
    > for FastTalkerPrefill256Launch<'_>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKv,
        (input, positions, rope_offsets, kv_writes, slot_ts, chunk_ts): (
            &'x HbmTensor<bf16, Chip, m![PrefillRows256, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows256]>,
            &'x HbmTensor<i32, Chip, m![PrefillRows256]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
        ),
    ) {
        let cos_all: HbmTensor<bf16, Chip, m![PrefillRows256, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_cos, rope_offsets));
        let sin_all: HbmTensor<bf16, Chip, m![PrefillRows256, HalfHead]> =
            Op::forward(&Gather, &mut *device, (&self.model.rope_sin, rope_offsets));
        let cos_4: HbmTensorView<'_, bf16, Chip, m![PrefillQuads, PrefillQBatch, HalfHead]> =
            unsafe { cos_all.view().reshape() };
        let sin_4: HbmTensorView<'_, bf16, Chip, m![PrefillQuads, PrefillQBatch, HalfHead]> =
            unsafe { sin_all.view().reshape() };
        let pos_4: HbmTensorView<'_, i32, Chip, m![PrefillQuads, PrefillQBatch]> =
            unsafe { positions.view().reshape() };
        let offsets_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]> =
            self.model.chunk_offsets.to_dm(&mut device.tdma);

        let mut h = rowmajor_to_blk(device, input);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        #[allow(clippy::too_many_arguments)]
        fn run_layer<N>(
            model: &FastTalker,
            device: &mut Device,
            kv: &mut TalkKv,
            l: usize,
            h: HbmTensor<bf16, Chip, Blk<PrefillRows256, TalkHidden>>,
            qkv_w: QkvWeightDm,
            cos_4: &HbmTensorView<'_, bf16, Chip, m![PrefillQuads, PrefillQBatch, HalfHead]>,
            sin_4: &HbmTensorView<'_, bf16, Chip, m![PrefillQuads, PrefillQBatch, HalfHead]>,
            pos_4: &HbmTensorView<'_, i32, Chip, m![PrefillQuads, PrefillQBatch]>,
            offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]>,
            kv_writes: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            slot_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            chunk_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, Blk<PrefillRows256, TalkHidden>>, N) {
            let layer = &model.layers[l];
            let normed = rms_norm_blk(device, &h, &layer.input_layernorm);
            let (qkv, ()) = layer.qkv_proj.run_staged(device, qkv_w, &normed, |_| ());

            let qkv_q: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    PrefillQuads,
                    QkvHalves,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = unsafe { qkv.view().reshape() };
            let qkv_kv: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    PrefillQuads,
                    QkvQuarters,
                    TalkKvHeads,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = unsafe { qkv.view().reshape() };

            // Scatter all 4 blocks' K/V before attending so blocks belonging to the same prompt
            // see full causal KV within the batch; store rotated Q in HBM (`4 * 256 KB = 1 MB`)
            // to keep slice DM tiny during the 4 sequential attention passes.
            let mut q_rot_4: HbmTensor<
                bf16,
                Chip,
                m![PrefillQuads, PrefillQBatch, TalkKvHeads, TalkGroups, Head],
            > = HbmTensor::new();
            for b in 0..PrefillQuads::SIZE {
                let c_r: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> = cos_4
                    .tile::<m![PrefillQuads], 1, m![PrefillQuads = 1 # 4, PrefillQBatch, HalfHead]>(
                        b,
                    )
                    .to_dm(&mut device.tdma);
                let s_r: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![HalfHead]> = sin_4
                    .tile::<m![PrefillQuads], 1, m![PrefillQuads = 1 # 4, PrefillQBatch, HalfHead]>(
                        b,
                    )
                    .to_dm(&mut device.tdma);
                let q_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, TwoHalves, HalfHead],
                > = qkv_q
                    .tile::<m![PrefillQuads], 1, m![
                        PrefillQuads = 1 # 4,
                        QkvHalves,
                        TalkKvHeads,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(b)
                    .tile::<m![QkvHalves], 1, m![
                        PrefillQuads = 1 # 4,
                        QkvHalves = 1 # 2,
                        TalkKvHeads,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(0)
                    .to_dm(&mut device.tdma);
                let q_in: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, Head],
                > = unsafe { q_split.reshape() };
                let q_dm = head_norm_rope_dm::<m![TalkGroups], PrefillAttnSlices>(
                    device,
                    q_in,
                    &layer.q_norm_w,
                    &c_r,
                    &s_r,
                );
                q_dm.view().to_hbm_view(
                    &mut device.tdma,
                    q_rot_4.view_mut().tile::<m![PrefillQuads], 1, m![
                        PrefillQuads = 1 #{!} 4,
                        PrefillQBatch,
                        TalkKvHeads,
                        TalkGroups,
                        Head
                    ]>(b),
                );
                let k_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TwoHalves, HalfHead],
                > = qkv_kv
                    .tile::<m![PrefillQuads], 1, m![
                        PrefillQuads = 1 # 4,
                        QkvQuarters,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(b)
                    .tile::<m![QkvQuarters], 1, m![
                        PrefillQuads = 1 # 4,
                        QkvQuarters = 1 # 4,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(2)
                    .to_dm(&mut device.tdma);
                let k_in: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![1, Head]> =
                    unsafe { k_split.reshape() };
                let k_dm = head_norm_rope_dm::<m![1], PrefillAttnSlices>(
                    device,
                    k_in,
                    &layer.k_norm_w,
                    &c_r,
                    &s_r,
                );
                let v_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TwoHalves, HalfHead],
                > = qkv_kv
                    .tile::<m![PrefillQuads], 1, m![
                        PrefillQuads = 1 # 4,
                        QkvQuarters,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(b)
                    .tile::<m![QkvQuarters], 1, m![
                        PrefillQuads = 1 # 4,
                        QkvQuarters = 1 # 4,
                        TalkKvHeads,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(3)
                    .to_dm(&mut device.tdma);
                let v_dm_1d: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![Head]> =
                    unsafe { v_split.reshape() };
                {
                    let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
                        unsafe { kv.k[l].view_mut().reshape() };
                    let k_dm_1d: DmTensorView<
                        '_,
                        bf16,
                        Chip,
                        AttnCluster,
                        PrefillAttnSlices,
                        m![Head],
                    > = unsafe { k_dm.view().reshape() };
                    k_flat
                        .scatter::<m![TalkKvSlots], m![Head]>()
                        .by_byte_offsets(kv_writes[b].view())
                        .from_dm_view(&mut device.tdma, k_dm_1d);
                }
                {
                    let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots, Head]> =
                        unsafe { kv.v[l].view_mut().reshape() };
                    v_flat
                        .scatter::<m![TalkKvSlots], m![Head]>()
                        .by_byte_offsets(kv_writes[b].view())
                        .from_dm_view(&mut device.tdma, v_dm_1d.view());
                }
            }

            let mut attn_4: HbmTensor<
                bf16,
                Chip,
                m![
                    PrefillQuads,
                    TalkKvHeads,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ],
            > = HbmTensor::new();
            for b in 0..PrefillQuads::SIZE {
                let q_dm: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, Head],
                > = q_rot_4
                    .view()
                    .tile::<m![PrefillQuads], 1, m![
                        PrefillQuads = 1 # 4,
                        PrefillQBatch,
                        TalkKvHeads,
                        TalkGroups,
                        Head
                    ]>(b)
                    .to_dm(&mut device.tdma);
                let pos_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = pos_4
                    .tile::<m![PrefillQuads], 1, m![PrefillQuads = 1 # 4, PrefillQBatch]>(b)
                    .to_dm(&mut device.tdma);
                let slot = slot_ts[b].extent::<m![TalkBatch]>();
                let active_chunks = chunk_ts[b].extent::<m![MaxKvChunks]>();
                let out_dm = attend_prefill_slot(
                    model,
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &q_dm,
                    &pos_dm,
                    offsets_dm,
                    slot,
                    active_chunks,
                );
                let out_s: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, TwoHalves, HalfHead],
                > = unsafe { out_dm.reshape() };
                out_s.view().to_hbm_view(
                    &mut device.tdma,
                    attn_4.view_mut().tile::<m![PrefillQuads], 1, m![
                        PrefillQuads = 1 #{!} 4,
                        TalkKvHeads,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(b),
                );
            }
            let o_w = layer.o_proj.stage_weight(device);
            let attn_out: HbmTensor<bf16, Chip, Blk<PrefillRows256, TalkQueries>> =
                unsafe { attn_4.reshape() };

            let (h_mid, g0_w) = layer.o_proj.run_staged(device, o_w, &attn_out, &h, |d| {
                layer.gate_up[0].stage_weight(d)
            });
            let normed2 = rms_norm_blk(device, &h_mid, &layer.post_attention_layernorm);
            let mut act_3d: HbmTensor<
                bf16,
                Chip,
                m![
                    { Tiles64<PrefillRows256> },
                    MlpThirds,
                    TalkMlpThird / 64,
                    Tile64,
                    TalkMlpThird % 64
                ],
            > = HbmTensor::new();
            let g1_w = layer.gate_up[0].run_into_third_staged(
                device,
                g0_w,
                &normed2,
                &mut act_3d,
                0,
                |d| layer.gate_up[1].stage_weight(d),
            );
            let g2_w = layer.gate_up[1].run_into_third_staged(
                device,
                g1_w,
                &normed2,
                &mut act_3d,
                1,
                |d| layer.gate_up[2].stage_weight(d),
            );
            let down_w = layer.gate_up[2].run_into_third_staged(
                device,
                g2_w,
                &normed2,
                &mut act_3d,
                2,
                |d| layer.down_proj.stage_weight(d),
            );
            let act: HbmTensor<bf16, Chip, Blk<PrefillRows256, TalkInter>> =
                unsafe { act_3d.reshape() };
            layer
                .down_proj
                .run_staged(device, down_w, &act, &h_mid, prefetch_next)
        }

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_4,
                &sin_4,
                &pos_4,
                &offsets_dm,
                kv_writes,
                slot_ts,
                chunk_ts,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (_h_last, ()) = run_layer(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_4,
            &sin_4,
            &pos_4,
            &offsets_dm,
            kv_writes,
            slot_ts,
            chunk_ts,
            |_| (),
        );
    }
}
