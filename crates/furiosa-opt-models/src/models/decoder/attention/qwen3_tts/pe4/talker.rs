//! Single-launch 28-layer Qwen3-TTS 1.7B Talker for 4-PE half-chip (`#[device(chip = 1, pe = 4)]`,
//! 1 cluster = 256 slices, `B = 32` streams, `Tile32 = 32` prefill blocks, `cap = 2304`,
//! `8.45 GiB` dense chunked KV cache per replica).
//!
//! Uses 1-cluster `Broadcast1` BF16 GEMMs (`InnerTime = 64`), single-pass `8 KB` VRF fused
//! residual (`SingleDenseHalfResidual`) and SwiGLU (`SingleDenseSwiGlu`), block-contiguous
//! `Blk64`/`Blk128` activations (`4 KB`/`8 KB` linear stores), zero-HBM-roundtrip 32-way in-DM
//! `rms_norm_blk32`, hoisted attention constants, and cross-layer weight DMA prefetch.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::Head;
use super::super::{CODEBOOK, EPSILON, Talked};
use super::ops::{GatherPe4, RowTiles32Axis, SixteenthOf, Tile32, Tiles32};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::normalization::{Lanes, Root, Scale, Squares};
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    TalkBatch32 = 32,
    PrefillQBatch32 = 32,
    Waves4 = 4,
    Wave8 = 8,
    PrefillRows64 = 64,
    PrefillRows96 = 96,
    PrefillRows128 = 128,
    PrefillRows160 = 160,
    PrefillRows192 = 192,
    NormGroups32 = 32,
    TalkHidden = 2048,
    TalkHalfHidden = 1024,
    OutHalves = 2,
    TalkMlpThird = 2048,
    MlpThirds = 3,
    TalkQueries = 2048,
    TalkKvWidth = 1024,
    TalkQkv = 4096,
    QkvHalves = 2,
    QkvQuarters = 4,
    GateUpSplit = 2,
    TalkInter = 6144,
    TalkKvHeads = 8,
    TalkGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    TalkLayers = 28,
    KvChunk = 64,
    MaxKvChunks = 36,
    TalkKvCap = 2304,
    TalkKvSlots32 = 589_824
];

pub type TalkedPad = Talked;

const _: () = assert!(TalkKvCap::SIZE == MaxKvChunks::SIZE * KvChunk::SIZE);
const _: () =
    assert!(TalkKvSlots32::SIZE == TalkKvHeads::SIZE * TalkBatch32::SIZE * TalkKvCap::SIZE);
const _: () = assert!(TalkInter::SIZE == MlpThirds::SIZE * TalkMlpThird::SIZE);
const _: () = assert!(TalkHidden::SIZE == OutHalves::SIZE * TalkHalfHidden::SIZE);
const _: () = assert!(TalkQkv::SIZE == QkvHalves::SIZE * TalkQueries::SIZE);
const _: () = assert!(Talked::SIZE == 3072 && TalkedPad::SIZE == Talked::SIZE);
const _: () = assert!(TalkBatch32::SIZE == Tile32::SIZE);
const _: () = assert!(PrefillQBatch32::SIZE == Tile32::SIZE);
const _: () = assert!(Tile32::SIZE == Waves4::SIZE * Wave8::SIZE);
const _: () = assert!(TalkBatch32::SIZE == Waves4::SIZE * Wave8::SIZE);

const ROPE_THETA: f64 = 1_000_000.0;
const ATTN_SCALE: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)
const MASKED_ATTN: f32 = -1e4;

/// 1/8th of an input width (`OutBlocks=32 x InParts=8 = 256` slices on 1 cluster).
#[derive(Clone, Debug)]
pub struct EighthAxis<A>(PhantomData<A>);
impl<A: AxisName> AxisName for EighthAxis<A> {
    const NAME: Ident = Ident::new("EighthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(8));
        A::SIZE / 8
    };
}
type EighthOf<A> = Symbol<EighthAxis<A>>;

/// Block-contiguous 64-wide activation `[Tiles32<R>, A / 64, Tile32, A % 64]` (`4 KB` bursts).
type Blk64<R, A> = m![{ Tiles32<R> }, A / 64, Tile32, A % 64];

/// Block-contiguous 128-wide activation `[Tiles32<R>, A / 128, Tile32, A % 128]` (`8 KB` bursts,
/// head-aligned for QKV and logits).
type Blk128<R, A> = m![{ Tiles32<R> }, A / 128, Tile32, A % 128];

/// Compile-time tile iterator separating prefix (`0..LAST_TILE`), middle (`1..LAST_TILE`),
/// tail (`1..NUM_TILES`), and final (`LAST_TILE`) tiles without emitting empty VISA loops.
pub trait RowTiles32: AxisName {
    const LAST_TILE: usize;
    const NUM_TILES: usize = Self::LAST_TILE + 1;
    fn for_each_prefix_tile(f: impl FnMut(usize));
    fn for_each_tail_tile(f: impl FnMut(usize));
    fn for_each_middle_tile(f: impl FnMut(usize));
}

impl RowTiles32 for TalkBatch32 {
    const LAST_TILE: usize = 0;
    fn for_each_prefix_tile(_f: impl FnMut(usize)) {}
    fn for_each_tail_tile(_f: impl FnMut(usize)) {}
    fn for_each_middle_tile(_f: impl FnMut(usize)) {}
}

impl RowTiles32 for PrefillQBatch32 {
    const LAST_TILE: usize = 0;
    fn for_each_prefix_tile(_f: impl FnMut(usize)) {}
    fn for_each_tail_tile(_f: impl FnMut(usize)) {}
    fn for_each_middle_tile(_f: impl FnMut(usize)) {}
}

impl RowTiles32 for PrefillRows64 {
    const LAST_TILE: usize = 1;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        f(0);
    }
    fn for_each_tail_tile(mut f: impl FnMut(usize)) {
        f(1);
    }
    fn for_each_middle_tile(_f: impl FnMut(usize)) {}
}

impl RowTiles32 for PrefillRows96 {
    const LAST_TILE: usize = 2;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..2 {
            f(tile);
        }
    }
    fn for_each_tail_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..3 {
            f(tile);
        }
    }
    fn for_each_middle_tile(mut f: impl FnMut(usize)) {
        f(1);
    }
}

impl RowTiles32 for PrefillRows128 {
    const LAST_TILE: usize = 3;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..3 {
            f(tile);
        }
    }
    fn for_each_tail_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..4 {
            f(tile);
        }
    }
    fn for_each_middle_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..3 {
            f(tile);
        }
    }
}

impl RowTiles32 for PrefillRows160 {
    const LAST_TILE: usize = 4;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..4 {
            f(tile);
        }
    }
    fn for_each_tail_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..5 {
            f(tile);
        }
    }
    fn for_each_middle_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..4 {
            f(tile);
        }
    }
}

impl RowTiles32 for PrefillRows192 {
    const LAST_TILE: usize = 5;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..5 {
            f(tile);
        }
    }
    fn for_each_tail_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..6 {
            f(tile);
        }
    }
    fn for_each_middle_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 1..5 {
            f(tile);
        }
    }
}

/// Row counts valid for `FastTalkerPe4MixedLaunch` (tile `0` = decode `32`, tiles `1..` = prefill).
pub trait MixedRowTiles32: RowTiles32 {
    /// Iterates prefill block index `p` in `0..(NUM_TILES - 1)` corresponding to `tile = p + 1`.
    fn for_each_prefill_block(f: impl FnMut(usize));
}

impl MixedRowTiles32 for PrefillRows64 {
    fn for_each_prefill_block(mut f: impl FnMut(usize)) {
        f(0);
    }
}

impl MixedRowTiles32 for PrefillRows96 {
    fn for_each_prefill_block(mut f: impl FnMut(usize)) {
        #[unroll]
        for p in 0..2 {
            f(p);
        }
    }
}

impl MixedRowTiles32 for PrefillRows128 {
    fn for_each_prefill_block(mut f: impl FnMut(usize)) {
        #[unroll]
        for p in 0..3 {
            f(p);
        }
    }
}

impl MixedRowTiles32 for PrefillRows160 {
    fn for_each_prefill_block(mut f: impl FnMut(usize)) {
        #[unroll]
        for p in 0..4 {
            f(p);
        }
    }
}

impl MixedRowTiles32 for PrefillRows192 {
    fn for_each_prefill_block(mut f: impl FnMut(usize)) {
        #[unroll]
        for p in 0..5 {
            f(p);
        }
    }
}

// ============================================================================
// 1-Cluster (`m![1]`, 256-slice) BF16 Projections with Broadcast1 + Prefetch
// ============================================================================

type QkvWeightDm32<In, Out> = DmTensor<
    bf16,
    Chip,
    m![1],
    m![Out / 512, Out % 512 / 128, In / ({ EighthOf<In> })],
    m![Out % 128, In % ({ EighthOf<In> })],
>;

/// 1-cluster dense projection `Blk64<R, In(2048)> -> Blk128<R, Out(4096)>`:
/// `32` output blocks of `128` x `8` input parts of `256` (`TRF = 32768 bf16 = 64 KB`),
/// `Broadcast1(4, 8)` (`InnerTime = 4 * 16 = 64`), 1x weight HBM traffic, 1-pass `1/2/3/4`-wave
/// execution on tile `0` and `R::LAST_TILE`.
#[derive(DeviceSend)]
pub struct SingleDenseQkv<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![Out / 128, In / ({ EighthOf<In> }), Out % 128, In % ({ EighthOf<In> })],
    >,
}

impl<In: AxisName, Out: AxisName> SingleDenseQkv<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(Out::SIZE == 4096, "SingleDenseQkv requires Out == 4096");
            assert!(In::SIZE.is_multiple_of(512) && 128 * (In::SIZE / 8) <= 32768);
        };
        let part = In::SIZE / 8;
        let blocks = Out::SIZE / 128;
        let mut packed = Vec::with_capacity(Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..8 {
                for w in 0..128 {
                    let out = b * 128 + w;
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
                    m![Out / 128, In / ({ EighthOf<In> }), Out % 128, In % ({ EighthOf<In> })],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> QkvWeightDm32<In, Out> {
        self.weight.to_dm(&mut device.tdma)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_staged_impl<R: RowTiles32, const TILE0_DYNAMIC: bool, const LAST_DYNAMIC: bool, N>(
        &self,
        device: &mut Device,
        w_dm: QkvWeightDm32<In, Out>,
        input: &HbmTensor<bf16, Chip, Blk64<R, In>>,
        tile0_waves: usize,
        last_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk128<R, Out>>, N) {
        type Sl<In, Out> = m![Out / 512, Out % 512 / 128, In / ({ EighthOf<In> })];
        type SrcSlW<In, Out> = m![Out / 512, Wave8 % 4, In / ({ EighthOf<In> })];
        type Red<Out> = m![Out / 128, 1 # 8];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            m![1],
            Sl<In, Out>,
            m![Out % 8],
            m![Out % 128 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<
                m![Out % 8, Out % 128 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16],
                m![In % 16],
            >()
            .collect::<
                m![Out % 8, Out % 128 / 8, In % ({ EighthOf<In> }) / 64, In % 64 / 16],
                m![In % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        // SAFETY: `Tile32 == Waves4 * Wave8`.
        let x_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, In / 64, Waves4, Wave8, In % 64],
        > = unsafe { input.view().reshape() };
        // Wave-slice single-tile decode loads in 1 TDMA descriptor; keep multi-tile loads as 1
        // bulk contiguous descriptor to avoid per-tile TDMA descriptor fragmentation.
        let x_all: DmTensor<
            bf16,
            Chip,
            m![1],
            SrcSlW<In, Out>,
            m![{ Tiles32<R> }, In % ({ EighthOf<In> }) / 64, Waves4, Wave8 / 4, In % 64],
        > = if const { TILE0_DYNAMIC && !LAST_DYNAMIC } {
            let mut x_all: DmTensor<
                bf16,
                Chip,
                m![1],
                SrcSlW<In, Out>,
                m![{ Tiles32<R> }, In % ({ EighthOf<In> }) / 64, Waves4, Wave8 / 4, In % 64],
            > = DmTensor::new();
            macro_rules! load_qkv_x_w {
                ($device:expr, $x_all:expr, $w:literal) => {
                    x_view
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In / 64,
                            Waves4,
                            Wave8,
                            In % 64
                        ]>(0)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In / 64,
                            Waves4 = $w # 4,
                            Wave8,
                            In % 64
                        ]>(0)
                        .to_dm_view(
                            &mut $device.tdma,
                            $x_all
                                .view_mut()
                                .tile::<m![{ Tiles32<R> }], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    In % ({ EighthOf<In> }) / 64,
                                    Waves4,
                                    Wave8 / 4,
                                    In % 64
                                ]>(0)
                                .tile::<m![Waves4], $w, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    In % ({ EighthOf<In> }) / 64,
                                    Waves4 = $w #{!} 4,
                                    Wave8 / 4,
                                    In % 64
                                ]>(0),
                        );
                };
            }
            if tile0_waves <= 1 {
                load_qkv_x_w!(device, x_all, 1);
            } else if tile0_waves == 2 {
                load_qkv_x_w!(device, x_all, 2);
            } else if tile0_waves == 3 {
                load_qkv_x_w!(device, x_all, 3);
            } else {
                x_view
                    .tile::<m![{ Tiles32<R> }], 1, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        In / 64,
                        Waves4,
                        Wave8,
                        In % 64
                    ]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        x_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            In % ({ EighthOf<In> }) / 64,
                            Waves4,
                            Wave8 / 4,
                            In % 64
                        ]>(0),
                    );
            }
            x_all
        } else {
            x_view.to_dm(&mut device.tdma)
        };
        let next = prefetch(device);

        let mut out_tiled: HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, Out / 128, Waves4, Wave8, Out % 128],
        > = HbmTensor::new();

        let run_full_tile = |device: &mut Device,
                             out_tiled: &mut HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, Out / 128, Waves4, Wave8, Out % 128],
        >,
                             tile: usize| {
            let x_t = x_all.view().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                In % ({ EighthOf<In> }) / 64,
                Waves4,
                Wave8 / 4,
                In % 64
            ]>(tile);
            let out_dm: DmTensor<
                bf16,
                Chip,
                m![1],
                Red<Out>,
                m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128],
            > = device
                .main
                .begin(x_t)
                .fetch::<
                    m![Waves4, Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16],
                    m![In % 16],
                >()
                .switch::<
                    Sl<In, Out>,
                    m![
                        Waves4,
                        Wave8 / 4,
                        In % ({ EighthOf<In> }) / 64,
                        In % 64 / 16,
                        Wave8 % 4
                    ],
                >(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 8,
                })
                .collect::<
                    m![
                        Waves4,
                        Wave8 / 4,
                        In % ({ EighthOf<In> }) / 64,
                        In % 64 / 16,
                        Wave8 % 4
                    ],
                    m![In % 16 # 16],
                >()
                .contract_outer::<
                    m![
                        Waves4,
                        Wave8 / 4,
                        In % ({ EighthOf<In> }) / 64,
                        In % 64 / 16,
                        Wave8 % 4,
                        Out % 128 / 8
                    ],
                    m![In % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128 / 8]>()
                .contract_lane::<m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128 / 8], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red<Out>,
                    m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            // SAFETY: `(Wave8 / 4) * (Wave8 % 4) == Wave8`.
            let out_dm_w: DmTensor<bf16, Chip, m![1], Red<Out>, m![Waves4, Wave8, Out % 128]> =
                unsafe { out_dm.reshape() };
            out_dm_w.view().to_hbm_view(
                &mut device.tdma,
                out_tiled.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                    Out / 128,
                    Waves4,
                    Wave8,
                    Out % 128
                ]>(tile),
            );
        };

        macro_rules! run_partial_qkv_w {
            ($device:expr, $out_tiled:expr, $tile:expr, $w:literal) => {{
                let x_t = x_all
                    .view()
                    .tile::<m![{ Tiles32<R> }], 1, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        In % ({ EighthOf<In> }) / 64,
                        Waves4,
                        Wave8 / 4,
                        In % 64
                    ]>($tile)
                    .tile::<m![Waves4], $w, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        In % ({ EighthOf<In> }) / 64,
                        Waves4 = $w # 4,
                        Wave8 / 4,
                        In % 64
                    ]>(0);
                let mut out_dm: DmTensor<
                    bf16,
                    Chip,
                    m![1],
                    Red<Out>,
                    m![Waves4, Wave8 / 4, Wave8 % 4, Out % 128],
                > = DmTensor::new();
                $device
                    .main
                    .begin(x_t)
                    .fetch::<
                        m![Waves4 = $w, Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16],
                        m![In % 16],
                    >()
                    .switch::<
                        Sl<In, Out>,
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            In % ({ EighthOf<In> }) / 64,
                            In % 64 / 16,
                            Wave8 % 4
                        ],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    })
                    .collect::<
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            In % ({ EighthOf<In> }) / 64,
                            In % 64 / 16,
                            Wave8 % 4
                        ],
                        m![In % 16 # 16],
                    >()
                    .contract_outer::<
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            In % ({ EighthOf<In> }) / 64,
                            In % 64 / 16,
                            Wave8 % 4,
                            Out % 128 / 8
                        ],
                        m![In % 16 # 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Out % 128 / 8]>()
                    .contract_lane::<
                        m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Out % 128 / 8],
                        m![Out % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red<Out>,
                        m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Out % 128 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![Waves4],
                        $w,
                        m![Waves4 = $w #{!} 4, Wave8 / 4, Wave8 % 4, Out % 128],
                    >(0));
                // SAFETY: `(Wave8 / 4) * (Wave8 % 4) == Wave8`.
                let out_dm_w: DmTensor<bf16, Chip, m![1], Red<Out>, m![Waves4, Wave8, Out % 128]> =
                    unsafe { out_dm.reshape() };
                out_dm_w
                    .view()
                    .tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8, Out % 128]>(0)
                    .to_hbm_view(
                        &mut $device.tdma,
                        $out_tiled
                            .view_mut()
                            .tile::<m![{ Tiles32<R> }], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                Out / 128,
                                Waves4,
                                Wave8,
                                Out % 128
                            ]>($tile)
                            .tile::<m![Waves4], $w, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                Out / 128,
                                Waves4 = $w #{!} 4,
                                Wave8,
                                Out % 128
                            ]>(0),
                    );
            }};
        }

        let run_tile_waves = |device: &mut Device,
                              out_tiled: &mut HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, Out / 128, Waves4, Wave8, Out % 128],
        >,
                              tile: usize,
                              waves: usize| {
            if waves <= 1 {
                let x_t = x_all
                    .view()
                    .tile::<m![{ Tiles32<R> }], 1, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        In % ({ EighthOf<In> }) / 64,
                        Waves4,
                        Wave8 / 4,
                        In % 64
                    ]>(tile)
                    .tile::<m![Waves4], 1, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        In % ({ EighthOf<In> }) / 64,
                        Waves4 = 1 # 4,
                        Wave8 / 4,
                        In % 64
                    ]>(0);
                let out_dm: DmTensor<
                    bf16,
                    Chip,
                    m![1],
                    Red<Out>,
                    m![Wave8 / 4, Wave8 % 4, Out % 128],
                > = device
                    .main
                    .begin(x_t)
                    .fetch::<
                        m![Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16],
                        m![In % 16],
                    >()
                    .switch::<
                        Sl<In, Out>,
                        m![Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Wave8 % 4],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    })
                    .collect::<
                        m![Wave8 / 4, In % ({ EighthOf<In> }) / 64, In % 64 / 16, Wave8 % 4],
                        m![In % 16 # 16],
                    >()
                    .contract_outer::<
                        m![
                            Wave8 / 4,
                            In % ({ EighthOf<In> }) / 64,
                            In % 64 / 16,
                            Wave8 % 4,
                            Out % 128 / 8
                        ],
                        m![In % 16 # 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Wave8 / 4, Wave8 % 4, Out % 128 / 8]>()
                    .contract_lane::<m![Wave8 / 4, Wave8 % 4, Out % 128 / 8], m![Out % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red<Out>,
                        m![Wave8 / 4, Wave8 % 4, Out % 128 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit();
                // SAFETY: `(Wave8 / 4) * (Wave8 % 4) == Wave8`.
                let out_dm_8: DmTensor<bf16, Chip, m![1], Red<Out>, m![Wave8, Out % 128]> =
                    unsafe { out_dm.reshape() };
                out_dm_8.view().to_hbm_view(
                    &mut device.tdma,
                    out_tiled
                        .view_mut()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            Out / 128,
                            Waves4,
                            Wave8,
                            Out % 128
                        ]>(tile)
                        .tile::<m![Waves4], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            Out / 128,
                            Waves4 = 1 #{!} 4,
                            Wave8,
                            Out % 128
                        ]>(0),
                );
            } else if waves == 2 {
                run_partial_qkv_w!(device, out_tiled, tile, 2);
            } else if waves == 3 {
                run_partial_qkv_w!(device, out_tiled, tile, 3);
            } else {
                run_full_tile(device, out_tiled, tile);
            }
        };

        if TILE0_DYNAMIC && LAST_DYNAMIC {
            run_tile_waves(device, &mut out_tiled, 0, tile0_waves);
            R::for_each_middle_tile(|tile| {
                run_full_tile(device, &mut out_tiled, tile);
            });
            run_tile_waves(device, &mut out_tiled, R::LAST_TILE, last_waves);
        } else if TILE0_DYNAMIC {
            run_tile_waves(device, &mut out_tiled, 0, tile0_waves);
            R::for_each_tail_tile(|tile| {
                run_full_tile(device, &mut out_tiled, tile);
            });
        } else if LAST_DYNAMIC {
            R::for_each_prefix_tile(|tile| {
                run_full_tile(device, &mut out_tiled, tile);
            });
            run_tile_waves(device, &mut out_tiled, R::LAST_TILE, last_waves);
        } else {
            run_full_tile(device, &mut out_tiled, 0);
            R::for_each_tail_tile(|tile| {
                run_full_tile(device, &mut out_tiled, tile);
            });
        }
        // SAFETY: `Waves4 * Wave8 == Tile32`.
        let out: HbmTensor<bf16, Chip, Blk128<R, Out>> = unsafe { out_tiled.reshape() };
        (out, next)
    }

    fn run_staged_prefill<R: RowTiles32, N>(
        &self,
        device: &mut Device,
        w_dm: QkvWeightDm32<In, Out>,
        input: &HbmTensor<bf16, Chip, Blk64<R, In>>,
        last_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk128<R, Out>>, N) {
        self.run_staged_impl::<R, false, true, N>(
            device,
            w_dm,
            input,
            Waves4::SIZE,
            last_waves,
            prefetch,
        )
    }

    fn run_staged_waves<N>(
        &self,
        device: &mut Device,
        w_dm: QkvWeightDm32<In, Out>,
        input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, In>>,
        active_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk128<TalkBatch32, Out>>, N) {
        self.run_staged_impl::<TalkBatch32, true, false, N>(
            device,
            w_dm,
            input,
            active_waves,
            Waves4::SIZE,
            prefetch,
        )
    }

    fn run_staged_mixed<R: MixedRowTiles32, N>(
        &self,
        device: &mut Device,
        w_dm: QkvWeightDm32<In, Out>,
        input: &HbmTensor<bf16, Chip, Blk64<R, In>>,
        decode_waves: usize,
        last_pf_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk128<R, Out>>, N) {
        self.run_staged_impl::<R, true, true, N>(
            device,
            w_dm,
            input,
            decode_waves,
            last_pf_waves,
            prefetch,
        )
    }
}

type CodecHeadWeightDm32 = DmTensor<
    bf16,
    Chip,
    m![1],
    m![Talked / 384, Talked % 384 / 96, TalkHidden / ({ EighthOf<TalkHidden> })],
    m![Talked % 96, TalkHidden % ({ EighthOf<TalkHidden> })],
>;

/// 1-cluster exact-vocab `codec_head` projection `Blk64<TalkBatch32, 2048> -> [32, 3072]`:
/// `32` output blocks of `96` x `8` input parts of `256` (`12 MiB` exact HBM weight vs `16 MiB`
/// padded, `TRF = 48 KB/slice`), `Broadcast1(4, 8)`, 1-pass `1/2/3/4`-wave execution, and direct
/// in-DM transpose to row-major `[TalkBatch32, Talked]` (eliminating intermediate HBM roundtrip).
#[derive(DeviceSend)]
pub struct SingleDenseCodecHead {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Talked / 96,
            TalkHidden / ({ EighthOf<TalkHidden> }),
            Talked % 96,
            TalkHidden % ({ EighthOf<TalkHidden> })
        ],
    >,
    pub bias: HbmTensor<f32, Chip, m![Talked]>,
}

impl SingleDenseCodecHead {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let part = TalkHidden::SIZE / 8;
        let blocks = Talked::SIZE / 96;
        let mut packed = Vec::with_capacity(Talked::SIZE * TalkHidden::SIZE);
        for b in 0..blocks {
            for ch in 0..8 {
                for w in 0..96 {
                    let out = b * 96 + w;
                    for p in 0..part {
                        packed.push(bf16::from_f32(coeff(out, ch * part + p)));
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Talked::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        Talked / 96,
                        TalkHidden / ({ EighthOf<TalkHidden> }),
                        Talked % 96,
                        TalkHidden % ({ EighthOf<TalkHidden> })
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Talked]>::from_vec(biases))?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> CodecHeadWeightDm32 {
        self.weight.to_dm(&mut device.tdma)
    }

    fn run_staged_waves(
        &self,
        device: &mut Device,
        w_dm: CodecHeadWeightDm32,
        input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
        active_waves: usize,
    ) -> HbmTensor<bf16, Chip, m![TalkBatch32, Talked]> {
        type Sl = m![Talked / 384, Talked % 384 / 96, TalkHidden / ({ EighthOf<TalkHidden> })];
        type SrcSlW = m![Talked / 384, Wave8 % 4, TalkHidden / ({ EighthOf<TalkHidden> })];
        type Red = m![Talked / 96, 1 # 8];
        type LogitSlicesW = m![Waves4, Wave8 / 4, Talked / 96];

        let w_trf: TrfTensor<
            bf16,
            Chip,
            m![1],
            Sl,
            m![Talked % 8],
            m![
                Talked % 96 / 8,
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                TalkHidden % 64 / 16,
                TalkHidden % 16 # 16
            ],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![
                Talked % 8,
                Talked % 96 / 8,
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                TalkHidden % 64 / 16
            ], m![TalkHidden % 16]>()
            .collect::<m![
                Talked % 8,
                Talked % 96 / 8,
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                TalkHidden % 64 / 16
            ], m![TalkHidden % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        let b_dm: DmTensor<f32, Chip, m![1], Red, m![Talked % 96]> =
            self.bias.to_dm(&mut device.tdma);
        let bias_vrf: VrfTensor<f32, Chip, m![1], Red, m![Talked % 96]> = device
            .sub
            .begin(b_dm.view())
            .fetch::<m![Talked % 96 / 8], m![Talked % 8]>()
            .collect::<m![Talked % 96 / 8], m![Talked % 8]>()
            .to_vrf();

        // SAFETY: `Tiles32<TalkBatch32> == 1`, `Tile32 == Waves4 * Wave8`.
        let x_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
        > = unsafe { input.view().reshape() };
        let mut x_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            SrcSlW,
            m![TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64],
        > = DmTensor::new();
        macro_rules! load_head_x_w {
            ($w:literal) => {
                x_view
                    .tile::<m![Waves4], $w, m![TalkHidden / 64, Waves4 = $w # 4, Wave8, TalkHidden % 64]>(
                        0,
                    )
                    .to_dm_view(
                        &mut device.tdma,
                        x_dm.view_mut().tile::<m![Waves4], $w, m![
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            Waves4 = $w #{!} 4,
                            Wave8 / 4,
                            TalkHidden % 64
                        ]>(0),
                    );
            };
        }
        if active_waves <= 1 {
            load_head_x_w!(1);
        } else if active_waves == 2 {
            load_head_x_w!(2);
        } else if active_waves == 3 {
            load_head_x_w!(3);
        } else {
            x_view.to_dm_view(&mut device.tdma, x_dm.view_mut());
        }

        let mut out_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            Red,
            m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96],
        > = DmTensor::new();
        let mut rm_dm: DmTensor<bf16, Chip, m![1], LogitSlicesW, m![Wave8 % 4, Talked % 96]> =
            DmTensor::new();
        let mut out_hbm: HbmTensor<bf16, Chip, m![Waves4, Wave8, Talked]> = HbmTensor::new();

        macro_rules! run_head_w {
            ($w:literal) => {{
                let x_w = x_dm.view().tile::<m![Waves4], $w, m![
                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                    Waves4 = $w # 4,
                    Wave8 / 4,
                    TalkHidden % 64
                ]>(0);
                device
                    .main
                    .begin(x_w)
                    .fetch::<
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            TalkHidden % 64 / 16
                        ],
                        m![TalkHidden % 16],
                    >()
                    .switch::<
                        Sl,
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            TalkHidden % 64 / 16,
                            Wave8 % 4
                        ],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    })
                    .collect::<
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            TalkHidden % 64 / 16,
                            Wave8 % 4
                        ],
                        m![TalkHidden % 16 # 16],
                    >()
                    .contract_outer::<
                        m![
                            Waves4 = $w,
                            Wave8 / 4,
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            TalkHidden % 64 / 16,
                            Wave8 % 4,
                            Talked % 96 / 8
                        ],
                        m![TalkHidden % 16 # 16],
                        _,
                        _,
                        _,
                    >(&w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Talked % 96 / 8]>()
                    .contract_lane::<
                        m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Talked % 96 / 8],
                        m![Talked % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Red,
                        m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Talked % 96 / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Talked % 96 / 4],
                        m![Talked % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                    .vector_widen_concat::<
                        m![Waves4 = $w, Wave8 / 4, Wave8 % 4, Talked % 96 / 8],
                        m![Talked % 8],
                    >()
                    .vector_final()
                    .cast::<bf16, m![Talked % 8 # 16]>()
                    .commit_trim::<m![Talked % 8]>()
                    .commit_view(out_dm.view_mut().tile::<
                        m![Waves4],
                        $w,
                        m![Waves4 = $w #{!} 4, Wave8 / 4, Wave8 % 4, Talked % 96],
                    >(0));
                out_dm
                    .view()
                    .tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, Wave8 % 4, Talked % 96]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        rm_dm.view_mut().slice_tile::<
                            m![Waves4],
                            $w,
                            m![Waves4 = $w #{!} 4, Wave8 / 4, Talked / 96],
                        >(0),
                    );
                rm_dm
                    .view()
                    .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, Talked / 96]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        out_hbm.view_mut().tile::<
                            m![Waves4],
                            $w,
                            m![Waves4 = $w #{!} 4, Wave8, Talked],
                        >(0),
                    );
            }};
        }

        if active_waves <= 1 {
            let x_w = x_dm.view().tile::<m![Waves4], 1, m![
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                Waves4 = 1 # 4,
                Wave8 / 4,
                TalkHidden % 64
            ]>(0);
            device
                .main
                .begin(x_w)
                .fetch::<
                    m![Wave8 / 4, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, TalkHidden % 64 / 16],
                    m![TalkHidden % 16],
                >()
                .switch::<
                    Sl,
                    m![
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4
                    ],
                >(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 8,
                })
                .collect::<
                    m![
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4
                    ],
                    m![TalkHidden % 16 # 16],
                >()
                .contract_outer::<
                    m![
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4,
                        Talked % 96 / 8
                    ],
                    m![TalkHidden % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Wave8 / 4, Wave8 % 4, Talked % 96 / 8]>()
                .contract_lane::<m![Wave8 / 4, Wave8 % 4, Talked % 96 / 8], m![Talked % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![Wave8 / 4, Wave8 % 4, Talked % 96 / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Wave8 / 4, Wave8 % 4, Talked % 96 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                .vector_widen_concat::<m![Wave8 / 4, Wave8 % 4, Talked % 96 / 8], m![Talked % 8]>()
                .vector_final()
                .cast::<bf16, m![Talked % 8 # 16]>()
                .commit_trim::<m![Talked % 8]>()
                .commit_view(out_dm.view_mut().tile::<
                    m![Waves4],
                    1,
                    m![Waves4 = 1 #{!} 4, Wave8 / 4, Wave8 % 4, Talked % 96],
                >(0));
            out_dm
                .view()
                .tile::<m![Waves4], 1, m![Waves4 = 1 # 4, Wave8 / 4, Wave8 % 4, Talked % 96]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    rm_dm
                        .view_mut()
                        .slice_tile::<m![Waves4], 1, m![Waves4 = 1 #{!} 4, Wave8 / 4, Talked / 96]>(
                            0,
                        ),
                );
            rm_dm
                .view()
                .slice_tile::<m![Waves4], 1, m![Waves4 = 1 # 4, Wave8 / 4, Talked / 96]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    out_hbm
                        .view_mut()
                        .tile::<m![Waves4], 1, m![Waves4 = 1 #{!} 4, Wave8, Talked]>(0),
                );
        } else if active_waves == 2 {
            run_head_w!(2);
        } else if active_waves == 3 {
            run_head_w!(3);
        } else {
            device
                .main
                .begin(x_dm.view())
                .fetch::<
                    m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16
                    ],
                    m![TalkHidden % 16],
                >()
                .switch::<
                    Sl,
                    m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4
                    ],
                >(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 8,
                })
                .collect::<
                    m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4
                    ],
                    m![TalkHidden % 16 # 16],
                >()
                .contract_outer::<
                    m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4,
                        Talked % 96 / 8
                    ],
                    m![TalkHidden % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96 / 8]>()
                .contract_lane::<m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96 / 8], m![Talked % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red,
                    m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96 / 4],
                    m![Talked % 4],
                >()
                .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                .vector_widen_concat::<
                    m![Waves4, Wave8 / 4, Wave8 % 4, Talked % 96 / 8],
                    m![Talked % 8],
                >()
                .vector_final()
                .cast::<bf16, m![Talked % 8 # 16]>()
                .commit_trim::<m![Talked % 8]>()
                .commit_view(out_dm.view_mut());
            out_dm.view().to_dm_view(&mut device.tdma, rm_dm.view_mut());
            rm_dm
                .view()
                .to_hbm_view(&mut device.tdma, out_hbm.view_mut());
        }
        // SAFETY: `Waves4 * Wave8 == TalkBatch32`.
        unsafe { out_hbm.reshape() }
    }
}

type HalfResWeightDm32<In> = DmTensor<
    bf16,
    Chip,
    m![1],
    m![TalkHalfHidden / 512, TalkHalfHidden % 512 / 64, In / ({ SixteenthOf<In> })],
    m![TalkHalfHidden % 64, In % ({ SixteenthOf<In> })],
>;

/// 1-cluster 2-half residual projection `Blk64<R, In> + Blk64<R, 2048> -> Blk64<R, 2048>`
/// (`o_proj: In=2048` and `down_proj: In=6144`): each half computes `16` blocks of `64` x `16`
/// input parts of `In / 16` (`256` slices), `Broadcast1(8, 16)` (`InnerTime = 64`), single-pass
/// `8 KB` `res_vrf` fused residual add (`32 * 64 = 2048` FP32 — zero row split), `4 KB` linear
/// stores, pipelining half 0 -> half 1 -> `prefetch_next`.
#[derive(DeviceSend)]
pub struct SingleDenseHalfResidual<In: AxisName> {
    pub weight0: HbmTensor<
        bf16,
        Chip,
        m![
            TalkHalfHidden / 64,
            In / ({ SixteenthOf<In> }),
            TalkHalfHidden % 64,
            In % ({ SixteenthOf<In> })
        ],
    >,
    pub weight1: HbmTensor<
        bf16,
        Chip,
        m![
            TalkHalfHidden / 64,
            In / ({ SixteenthOf<In> }),
            TalkHalfHidden % 64,
            In % ({ SixteenthOf<In> })
        ],
    >,
}

impl<In: AxisName> SingleDenseHalfResidual<In> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(In::SIZE.is_multiple_of(1024) && 64 * (In::SIZE / 16) <= 32768);
        };
        let part = In::SIZE / 16;
        let blocks = TalkHalfHidden::SIZE / 64;
        let pack_half = |cx: &mut Context<'_>, base: usize| -> Result<_, LoadError> {
            let mut packed = Vec::with_capacity(TalkHalfHidden::SIZE * In::SIZE);
            for b in 0..blocks {
                for ch in 0..16 {
                    for w in 0..64 {
                        let out = base + b * 64 + w;
                        for p in 0..part {
                            packed.push(bf16::from_f32(coeff(out, ch * part + p)));
                        }
                    }
                }
            }
            HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        TalkHalfHidden / 64,
                        In / ({ SixteenthOf<In> }),
                        TalkHalfHidden % 64,
                        In % ({ SixteenthOf<In> })
                    ],
                >::from_vec(packed),
            )
        };
        Ok(Self {
            weight0: pack_half(cx, 0)?,
            weight1: pack_half(cx, TalkHalfHidden::SIZE)?,
        })
    }

    fn stage_weight0(&self, device: &mut Device) -> HalfResWeightDm32<In> {
        self.weight0.to_dm(&mut device.tdma)
    }

    fn stage_weight1(&self, device: &mut Device) -> HalfResWeightDm32<In> {
        self.weight1.to_dm(&mut device.tdma)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_halves_impl<
        R: RowTiles32,
        const TILE0_DYNAMIC: bool,
        const LAST_DYNAMIC: bool,
        const PRELOAD_RES1: bool,
        N0,
        N1,
    >(
        &self,
        device: &mut Device,
        w0_dm: HalfResWeightDm32<In>,
        input: &HbmTensor<bf16, Chip, Blk64<R, In>>,
        residual: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
        tile0_waves: usize,
        last_waves: usize,
        before_half0: impl FnOnce(&mut Device) -> (HalfResWeightDm32<In>, N0),
        before_half1: impl FnOnce(&mut Device) -> N1,
    ) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N0, N1) {
        type Sl<In> =
            m![TalkHalfHidden / 512, TalkHalfHidden % 512 / 64, In / ({ SixteenthOf<In> })];
        type SrcSlW<In> = m![TalkHalfHidden / 512, Wave8, In / ({ SixteenthOf<In> })];
        type Red = m![TalkHalfHidden / 64, 1 # 16];

        // SAFETY: `OutHalves * (TalkHalfHidden / 64) == TalkHidden / 64`, `Tile32 == Waves4 * Wave8`.
        let res_halves: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
        > = unsafe { residual.view().reshape() };
        let mut out_halves: HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
        > = HbmTensor::new();

        fn load_trf<In: AxisName>(
            device: &mut Device,
            w_dm: HalfResWeightDm32<In>,
        ) -> TrfTensor<
            bf16,
            Chip,
            m![1],
            m![TalkHalfHidden / 512, TalkHalfHidden % 512 / 64, In / ({ SixteenthOf<In> })],
            m![TalkHalfHidden % 8],
            m![
                TalkHalfHidden % 64 / 8,
                In % ({ SixteenthOf<In> }) / 64,
                In % 64 / 16,
                In % 16 # 16
            ],
        > {
            let w_trf = device
                .sub
                .begin(w_dm.view())
                .fetch::<m![
                    TalkHalfHidden % 8,
                    TalkHalfHidden % 64 / 8,
                    In % ({ SixteenthOf<In> }) / 64,
                    In % 64 / 16
                ], m![In % 16]>()
                .collect::<m![
                    TalkHalfHidden % 8,
                    TalkHalfHidden % 64 / 8,
                    In % ({ SixteenthOf<In> }) / 64,
                    In % 64 / 16
                ], m![In % 16 # 16]>()
                .to_trf();
            drop(w_dm);
            w_trf
        }

        let exec_half = |device: &mut Device,
                         w_trf: &TrfTensor<
            bf16,
            Chip,
            m![1],
            Sl<In>,
            m![TalkHalfHidden % 8],
            m![
                TalkHalfHidden % 64 / 8,
                In % ({ SixteenthOf<In> }) / 64,
                In % 64 / 16,
                In % 16 # 16
            ],
        >,
                         x_all: &DmTensor<
            bf16,
            Chip,
            m![1],
            SrcSlW<In>,
            m![{ Tiles32<R> }, In % ({ SixteenthOf<In> }) / 64, Waves4, In % 64],
        >,
                         res_all: DmTensor<
            bf16,
            Chip,
            m![1],
            Red,
            m![{ Tiles32<R> }, Waves4, Wave8, TalkHalfHidden % 64],
        >,
                         out_halves: &mut HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
        >,
                         half: usize| {
            let run_full = |device: &mut Device,
                            out_halves: &mut HbmTensor<
                bf16,
                Chip,
                m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
            >,
                            tile: usize| {
                let x_t = x_all.view().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    In % ({ SixteenthOf<In> }) / 64,
                    Waves4,
                    In % 64
                ]>(tile);
                let r_t = res_all.view().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    Waves4,
                    Wave8,
                    TalkHalfHidden % 64
                ]>(tile);
                let res_vrf: VrfTensor<
                    f32,
                    Chip,
                    m![1],
                    Red,
                    m![Waves4, Wave8, TalkHalfHidden % 64],
                > = device
                    .sub
                    .begin(r_t)
                    .fetch::<m![Waves4, Wave8, TalkHalfHidden % 64 / 16], m![TalkHalfHidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Waves4, Wave8, TalkHalfHidden % 64 / 8], m![TalkHalfHidden % 8]>()
                    .to_vrf();
                let out_dm: DmTensor<
                    bf16,
                    Chip,
                    m![1],
                    Red,
                    m![Waves4, Wave8, TalkHalfHidden % 64],
                > = device
                    .main
                    .begin(x_t)
                    .fetch::<
                        m![Waves4, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16],
                        m![In % 16],
                    >()
                    .switch::<
                        Sl<In>,
                        m![Waves4, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 16,
                    })
                    .collect::<
                        m![Waves4, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8],
                        m![In % 16 # 16],
                    >()
                    .contract_outer::<
                        m![
                            Waves4,
                            In % ({ SixteenthOf<In> }) / 64,
                            In % 64 / 16,
                            Wave8,
                            TalkHalfHidden % 64 / 8
                        ],
                        m![In % 16 # 16],
                        _,
                        _,
                        _,
                    >(w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Waves4, Wave8, TalkHalfHidden % 64 / 8]>()
                    .contract_lane::<
                        m![Waves4, Wave8, TalkHalfHidden % 64 / 8],
                        m![TalkHalfHidden % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<Red, m![Waves4, Wave8, TalkHalfHidden % 64 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Waves4, Wave8, TalkHalfHidden % 64 / 4],
                        m![TalkHalfHidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                    .vector_widen_concat::<
                        m![Waves4, Wave8, TalkHalfHidden % 64 / 8],
                        m![TalkHalfHidden % 8],
                    >()
                    .vector_final()
                    .cast::<bf16, m![TalkHalfHidden % 8 # 16]>()
                    .commit_trim::<m![TalkHalfHidden % 8]>()
                    .commit();
                out_dm.view().to_hbm_view(
                    &mut device.tdma,
                    out_halves
                        .view_mut()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            OutHalves,
                            TalkHalfHidden / 64,
                            Waves4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>(tile)
                        .tile::<m![OutHalves], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            OutHalves = 1 #{!} 2,
                            TalkHalfHidden / 64,
                            Waves4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>(half),
                );
            };

            macro_rules! run_partial_res_w {
                ($device:expr, $out_halves:expr, $tile:expr, $w:literal) => {{
                    let x_w = x_all
                        .view()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In % ({ SixteenthOf<In> }) / 64,
                            Waves4,
                            In % 64
                        ]>($tile)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In % ({ SixteenthOf<In> }) / 64,
                            Waves4 = $w # 4,
                            In % 64
                        ]>(0);
                    let r_w = res_all
                        .view()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            Waves4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>($tile)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            Waves4 = $w # 4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>(0);
                    let res_vrf: VrfTensor<
                        f32,
                        Chip,
                        m![1],
                        Red,
                        m![Waves4 = $w, Wave8, TalkHalfHidden % 64],
                    > = $device
                        .sub
                        .begin(r_w)
                        .fetch::<
                            m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 16],
                            m![TalkHalfHidden % 16],
                        >()
                        .fetch_cast::<f32>()
                        .collect::<
                            m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 8],
                            m![TalkHalfHidden % 8],
                        >()
                        .to_vrf();
                    let mut out_dm: DmTensor<
                        bf16,
                        Chip,
                        m![1],
                        Red,
                        m![Waves4, Wave8, TalkHalfHidden % 64],
                    > = DmTensor::new();
                    $device
                        .main
                        .begin(x_w)
                        .fetch::<
                            m![Waves4 = $w, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16],
                            m![In % 16],
                        >()
                        .switch::<
                            Sl<In>,
                            m![Waves4 = $w, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8],
                        >(SwitchConfig::Broadcast1 {
                            slice1: 8,
                            slice0: 16,
                        })
                        .collect::<
                            m![Waves4 = $w, In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8],
                            m![In % 16 # 16],
                        >()
                        .contract_outer::<
                            m![
                                Waves4 = $w,
                                In % ({ SixteenthOf<In> }) / 64,
                                In % 64 / 16,
                                Wave8,
                                TalkHalfHidden % 64 / 8
                            ],
                            m![In % 16 # 16],
                            _,
                            _,
                            _,
                        >(w_trf)
                        .contract_packet::<m![1]>()
                        .contract_time::<m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 8]>()
                        .contract_lane::<
                            m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 8],
                            m![TalkHalfHidden % 8],
                        >(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<
                            Red,
                            m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 8],
                        >(InterSliceReduceOpF32::Add)
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 4],
                            m![TalkHalfHidden % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                        .vector_widen_concat::<
                            m![Waves4 = $w, Wave8, TalkHalfHidden % 64 / 8],
                            m![TalkHalfHidden % 8],
                        >()
                        .vector_final()
                        .cast::<bf16, m![TalkHalfHidden % 8 # 16]>()
                        .commit_trim::<m![TalkHalfHidden % 8]>()
                        .commit_view(out_dm.view_mut().tile::<
                            m![Waves4],
                            $w,
                            m![Waves4 = $w #{!} 4, Wave8, TalkHalfHidden % 64],
                        >(0));
                    out_dm
                        .view()
                        .tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8, TalkHalfHidden % 64]>(0)
                        .to_hbm_view(
                            &mut $device.tdma,
                            $out_halves
                                .view_mut()
                                .tile::<m![{ Tiles32<R> }], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    OutHalves,
                                    TalkHalfHidden / 64,
                                    Waves4,
                                    Wave8,
                                    TalkHalfHidden % 64
                                ]>($tile)
                                .tile::<m![OutHalves], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    OutHalves = 1 #{!} 2,
                                    TalkHalfHidden / 64,
                                    Waves4,
                                    Wave8,
                                    TalkHalfHidden % 64
                                ]>(half)
                                .tile::<m![Waves4], $w, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    OutHalves = 1 #{!} 2,
                                    TalkHalfHidden / 64,
                                    Waves4 = $w #{!} 4,
                                    Wave8,
                                    TalkHalfHidden % 64
                                ]>(0),
                        );
                }};
            }

            let run_tile_waves = |device: &mut Device,
                                  out_halves: &mut HbmTensor<
                bf16,
                Chip,
                m![{ Tiles32<R> }, OutHalves, TalkHalfHidden / 64, Waves4, Wave8, TalkHalfHidden % 64],
            >,
                                  tile: usize,
                                  waves: usize| {
                if waves <= 1 {
                    let x_w = x_all
                        .view()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In % ({ SixteenthOf<In> }) / 64,
                            Waves4,
                            In % 64
                        ]>(tile)
                        .tile::<m![Waves4], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In % ({ SixteenthOf<In> }) / 64,
                            Waves4 = 1 # 4,
                            In % 64
                        ]>(0);
                    let r_w = res_all
                        .view()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            Waves4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>(tile)
                        .tile::<m![Waves4], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            Waves4 = 1 # 4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>(0);
                    let res_vrf: VrfTensor<f32, Chip, m![1], Red, m![Wave8, TalkHalfHidden % 64]> =
                        device
                            .sub
                            .begin(r_w)
                            .fetch::<m![Wave8, TalkHalfHidden % 64 / 16], m![TalkHalfHidden % 16]>()
                            .fetch_cast::<f32>()
                            .collect::<m![Wave8, TalkHalfHidden % 64 / 8], m![TalkHalfHidden % 8]>()
                            .to_vrf();
                    let out_dm: DmTensor<bf16, Chip, m![1], Red, m![Wave8, TalkHalfHidden % 64]> =
                        device
                            .main
                            .begin(x_w)
                            .fetch::<
                                m![In % ({ SixteenthOf<In> }) / 64, In % 64 / 16],
                                m![In % 16],
                            >()
                            .switch::<
                                Sl<In>,
                                m![In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8],
                            >(SwitchConfig::Broadcast1 {
                                slice1: 8,
                                slice0: 16,
                            })
                            .collect::<
                                m![In % ({ SixteenthOf<In> }) / 64, In % 64 / 16, Wave8],
                                m![In % 16 # 16],
                            >()
                            .contract_outer::<
                                m![
                                    In % ({ SixteenthOf<In> }) / 64,
                                    In % 64 / 16,
                                    Wave8,
                                    TalkHalfHidden % 64 / 8
                                ],
                                m![In % 16 # 16],
                                _,
                                _,
                                _,
                            >(w_trf)
                            .contract_packet::<m![1]>()
                            .contract_time::<m![Wave8, TalkHalfHidden % 64 / 8]>()
                            .contract_lane::<
                                m![Wave8, TalkHalfHidden % 64 / 8],
                                m![TalkHalfHidden % 8],
                            >(LaneMode::Interleaved)
                            .vector_init()
                            .vector_inter_slice_reduce::<Red, m![Wave8, TalkHalfHidden % 64 / 8]>(
                                InterSliceReduceOpF32::Add,
                            )
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<
                                m![Wave8, TalkHalfHidden % 64 / 4],
                                m![TalkHalfHidden % 4],
                            >()
                            .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
                            .vector_widen_concat::<
                                m![Wave8, TalkHalfHidden % 64 / 8],
                                m![TalkHalfHidden % 8],
                            >()
                            .vector_final()
                            .cast::<bf16, m![TalkHalfHidden % 8 # 16]>()
                            .commit_trim::<m![TalkHalfHidden % 8]>()
                            .commit();
                    out_dm.view().to_hbm_view(
                        &mut device.tdma,
                        out_halves
                            .view_mut()
                            .tile::<m![{ Tiles32<R> }], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                OutHalves,
                                TalkHalfHidden / 64,
                                Waves4,
                                Wave8,
                                TalkHalfHidden % 64
                            ]>(tile)
                            .tile::<m![OutHalves], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                OutHalves = 1 #{!} 2,
                                TalkHalfHidden / 64,
                                Waves4,
                                Wave8,
                                TalkHalfHidden % 64
                            ]>(half)
                            .tile::<m![Waves4], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                OutHalves = 1 #{!} 2,
                                TalkHalfHidden / 64,
                                Waves4 = 1 #{!} 4,
                                Wave8,
                                TalkHalfHidden % 64
                            ]>(0),
                    );
                } else if waves == 2 {
                    run_partial_res_w!(device, out_halves, tile, 2);
                } else if waves == 3 {
                    run_partial_res_w!(device, out_halves, tile, 3);
                } else {
                    run_full(device, out_halves, tile);
                }
            };

            if TILE0_DYNAMIC && LAST_DYNAMIC {
                run_tile_waves(device, out_halves, 0, tile0_waves);
                R::for_each_middle_tile(|tile| {
                    run_full(device, out_halves, tile);
                });
                run_tile_waves(device, out_halves, R::LAST_TILE, last_waves);
            } else if TILE0_DYNAMIC {
                run_tile_waves(device, out_halves, 0, tile0_waves);
                R::for_each_tail_tile(|tile| {
                    run_full(device, out_halves, tile);
                });
            } else if LAST_DYNAMIC {
                R::for_each_prefix_tile(|tile| {
                    run_full(device, out_halves, tile);
                });
                run_tile_waves(device, out_halves, R::LAST_TILE, last_waves);
            } else {
                run_full(device, out_halves, 0);
                R::for_each_tail_tile(|tile| {
                    run_full(device, out_halves, tile);
                });
            }
        };

        let load_res = |device: &mut Device,
                        half: usize|
         -> DmTensor<
            bf16,
            Chip,
            m![1],
            Red,
            m![{ Tiles32<R> }, Waves4, Wave8, TalkHalfHidden % 64],
        > {
            let res_h = res_halves.tile::<m![OutHalves], 1, m![
                { Tiles32<R> },
                OutHalves = 1 # 2,
                TalkHalfHidden / 64,
                Waves4,
                Wave8,
                TalkHalfHidden % 64
            ]>(half);
            if const { TILE0_DYNAMIC && !LAST_DYNAMIC } {
                let mut res_all: DmTensor<
                    bf16,
                    Chip,
                    m![1],
                    Red,
                    m![{ Tiles32<R> }, Waves4, Wave8, TalkHalfHidden % 64],
                > = DmTensor::new();
                macro_rules! load_r_w {
                    ($device:expr, $res_all:expr, $w:literal) => {
                        res_h
                            .tile::<m![{ Tiles32<R> }], 1, m![
                                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                                OutHalves = 1 # 2,
                                TalkHalfHidden / 64,
                                Waves4,
                                Wave8,
                                TalkHalfHidden % 64
                            ]>(0)
                            .tile::<m![Waves4], $w, m![
                                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                                OutHalves = 1 # 2,
                                TalkHalfHidden / 64,
                                Waves4 = $w # 4,
                                Wave8,
                                TalkHalfHidden % 64
                            ]>(0)
                            .to_dm_view(
                                &mut $device.tdma,
                                $res_all
                                    .view_mut()
                                    .tile::<m![{ Tiles32<R> }], 1, m![
                                        { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                        Waves4,
                                        Wave8,
                                        TalkHalfHidden % 64
                                    ]>(0)
                                    .tile::<m![Waves4], $w, m![
                                        { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                        Waves4 = $w #{!} 4,
                                        Wave8,
                                        TalkHalfHidden % 64
                                    ]>(0),
                            );
                    };
                }
                if tile0_waves <= 1 {
                    load_r_w!(device, res_all, 1);
                } else if tile0_waves == 2 {
                    load_r_w!(device, res_all, 2);
                } else if tile0_waves == 3 {
                    load_r_w!(device, res_all, 3);
                } else {
                    res_h
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            OutHalves = 1 # 2,
                            TalkHalfHidden / 64,
                            Waves4,
                            Wave8,
                            TalkHalfHidden % 64
                        ]>(0)
                        .to_dm_view(
                            &mut device.tdma,
                            res_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                Waves4,
                                Wave8,
                                TalkHalfHidden % 64
                            ]>(0),
                        );
                }
                res_all
            } else {
                res_h.to_dm(&mut device.tdma)
            }
        };

        let w0_trf = load_trf(device, w0_dm);
        // SAFETY: `Tile32 == Waves4 * Wave8`.
        let x_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, In / 64, Waves4, Wave8, In % 64],
        > = unsafe { input.view().reshape() };
        let x_all: DmTensor<
            bf16,
            Chip,
            m![1],
            SrcSlW<In>,
            m![{ Tiles32<R> }, In % ({ SixteenthOf<In> }) / 64, Waves4, In % 64],
        > = if const { TILE0_DYNAMIC && !LAST_DYNAMIC } {
            let mut x_all: DmTensor<
                bf16,
                Chip,
                m![1],
                SrcSlW<In>,
                m![{ Tiles32<R> }, In % ({ SixteenthOf<In> }) / 64, Waves4, In % 64],
            > = DmTensor::new();
            macro_rules! load_res_x_w {
                ($device:expr, $x_all:expr, $w:literal) => {
                    x_view
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In / 64,
                            Waves4,
                            Wave8,
                            In % 64
                        ]>(0)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            In / 64,
                            Waves4 = $w # 4,
                            Wave8,
                            In % 64
                        ]>(0)
                        .to_dm_view(
                            &mut $device.tdma,
                            $x_all
                                .view_mut()
                                .tile::<m![{ Tiles32<R> }], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    In % ({ SixteenthOf<In> }) / 64,
                                    Waves4,
                                    In % 64
                                ]>(0)
                                .tile::<m![Waves4], $w, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    In % ({ SixteenthOf<In> }) / 64,
                                    Waves4 = $w #{!} 4,
                                    In % 64
                                ]>(0),
                        );
                };
            }
            if tile0_waves <= 1 {
                load_res_x_w!(device, x_all, 1);
            } else if tile0_waves == 2 {
                load_res_x_w!(device, x_all, 2);
            } else if tile0_waves == 3 {
                load_res_x_w!(device, x_all, 3);
            } else {
                x_view
                    .tile::<m![{ Tiles32<R> }], 1, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        In / 64,
                        Waves4,
                        Wave8,
                        In % 64
                    ]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        x_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            In % ({ SixteenthOf<In> }) / 64,
                            Waves4,
                            In % 64
                        ]>(0),
                    );
            }
            x_all
        } else {
            x_view.to_dm(&mut device.tdma)
        };
        let res0_all = load_res(device, 0);
        let (n0, n1) = if const { PRELOAD_RES1 } {
            let res1_all = load_res(device, 1);
            let (w1_dm, n0) = before_half0(device);
            exec_half(device, &w0_trf, &x_all, res0_all, &mut out_halves, 0);
            drop(w0_trf);

            let w1_trf = load_trf(device, w1_dm);
            let n1 = before_half1(device);
            exec_half(device, &w1_trf, &x_all, res1_all, &mut out_halves, 1);
            (n0, n1)
        } else {
            let (w1_dm, n0) = before_half0(device);
            exec_half(device, &w0_trf, &x_all, res0_all, &mut out_halves, 0);
            drop(w0_trf);

            let w1_trf = load_trf(device, w1_dm);
            let res1_all = load_res(device, 1);
            let n1 = before_half1(device);
            exec_half(device, &w1_trf, &x_all, res1_all, &mut out_halves, 1);
            (n0, n1)
        };
        // SAFETY: inverse of `OutHalves * (TalkHalfHidden / 64) == TalkHidden / 64`, `Waves4 * Wave8 == Tile32`.
        let out: HbmTensor<bf16, Chip, Blk64<R, TalkHidden>> = unsafe { out_halves.reshape() };
        (out, n0, n1)
    }

    fn run_one_staged_prefill<R: RowTiles32, N>(
        &self,
        device: &mut Device,
        w0_dm: HalfResWeightDm32<In>,
        input: &HbmTensor<bf16, Chip, Blk64<R, In>>,
        residual: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
        last_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
        let (out, (), next) = self.run_halves_impl::<R, false, true, false, (), N>(
            device,
            w0_dm,
            input,
            residual,
            Waves4::SIZE,
            last_waves,
            |d| (self.stage_weight1(d), ()),
            prefetch,
        );
        (out, next)
    }

    fn run_one_staged_single_waves<N>(
        &self,
        device: &mut Device,
        w0_dm: HalfResWeightDm32<In>,
        input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, In>>,
        residual: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
        active_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>, N) {
        let (out, (), next) = self.run_halves_impl::<TalkBatch32, true, false, false, (), N>(
            device,
            w0_dm,
            input,
            residual,
            active_waves,
            Waves4::SIZE,
            |d| (self.stage_weight1(d), ()),
            prefetch,
        );
        (out, next)
    }

    fn run_one_staged_mixed<R: MixedRowTiles32, N>(
        &self,
        device: &mut Device,
        w0_dm: HalfResWeightDm32<In>,
        input: &HbmTensor<bf16, Chip, Blk64<R, In>>,
        residual: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
        decode_waves: usize,
        last_pf_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
        let (out, (), next) = self.run_halves_impl::<R, true, true, false, (), N>(
            device,
            w0_dm,
            input,
            residual,
            decode_waves,
            last_pf_waves,
            |d| (self.stage_weight1(d), ()),
            prefetch,
        );
        (out, next)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_two_staged_single_waves<N>(
        &self,
        device: &mut Device,
        w0_dm: HalfResWeightDm32<In>,
        w1_dm: HalfResWeightDm32<In>,
        input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, In>>,
        residual: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
        active_waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>, N) {
        let (out, next, ()) = self.run_halves_impl::<TalkBatch32, true, false, true, N, ()>(
            device,
            w0_dm,
            input,
            residual,
            active_waves,
            Waves4::SIZE,
            |d| (w1_dm, prefetch(d)),
            |_| (),
        );
        (out, next)
    }
}

type SwiGluWeightDm32 = DmTensor<
    bf16,
    Chip,
    m![1],
    m![TalkMlpThird / 256, TalkMlpThird % 256 / 64, TalkHidden / ({ EighthOf<TalkHidden> })],
    m![GateUpSplit, TalkMlpThird % 64, TalkHidden % ({ EighthOf<TalkHidden> })],
>;

/// 1-cluster fused Gate+Up+SwiGLU for one third of Talker MLP (`2048 -> 2 * 2048 -> 2048`):
/// `32` blocks of `64` gate + `64` up x `8` input parts of `256` (`TRF = 32768 bf16 = 64 KB`),
/// `Broadcast1(4, 8)` (`InnerTime = 4 * 2 * 8 = 64`), single-pass `8 KB` `up_vrf` SwiGLU (zero
/// loop), `4 KB` contiguous `act_3d` stores.
#[derive(DeviceSend)]
pub struct SingleDenseSwiGlu {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            TalkMlpThird / 64,
            TalkHidden / ({ EighthOf<TalkHidden> }),
            GateUpSplit,
            TalkMlpThird % 64,
            TalkHidden % ({ EighthOf<TalkHidden> })
        ],
    >,
}

impl SingleDenseSwiGlu {
    pub fn pack(
        cx: &mut Context<'_>,
        gate_coeff: impl Fn(usize, usize) -> f32,
        up_coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        let part = TalkHidden::SIZE / 8;
        let blocks = TalkMlpThird::SIZE / 64;
        let mut packed = Vec::with_capacity(2 * TalkMlpThird::SIZE * TalkHidden::SIZE);
        for b in 0..blocks {
            for ch in 0..8 {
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
                        TalkMlpThird / 64,
                        TalkHidden / ({ EighthOf<TalkHidden> }),
                        GateUpSplit,
                        TalkMlpThird % 64,
                        TalkHidden % ({ EighthOf<TalkHidden> })
                    ],
                >::from_vec(packed),
            )?,
        })
    }

    fn stage_weight(&self, device: &mut Device) -> SwiGluWeightDm32 {
        self.weight.to_dm(&mut device.tdma)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_thirds_impl<
        R: RowTiles32,
        const TILE0_DYNAMIC: bool,
        const LAST_DYNAMIC: bool,
        N0,
        N1,
        N2,
    >(
        device: &mut Device,
        w0_dm: SwiGluWeightDm32,
        input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
        tile0_waves: usize,
        last_waves: usize,
        before_third0: impl FnOnce(&mut Device) -> (SwiGluWeightDm32, N0),
        before_third1: impl FnOnce(&mut Device) -> (SwiGluWeightDm32, N1),
        before_third2: impl FnOnce(&mut Device) -> N2,
    ) -> (HbmTensor<bf16, Chip, Blk64<R, TalkInter>>, N0, N1, N2) {
        type Sl = m![
            TalkMlpThird / 256,
            TalkMlpThird % 256 / 64,
            TalkHidden / ({ EighthOf<TalkHidden> })
        ];
        type SrcSlW = m![TalkMlpThird / 256, Wave8 % 4, TalkHidden / ({ EighthOf<TalkHidden> })];
        type Red = m![TalkMlpThird / 64, 1 # 8];

        let mut out_3d: HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64],
        > = HbmTensor::new();

        let load_trf = |device: &mut Device,
                        w_dm: SwiGluWeightDm32|
         -> TrfTensor<
            bf16,
            Chip,
            m![1],
            Sl,
            m![TalkMlpThird % 8],
            m![
                GateUpSplit,
                TalkMlpThird % 64 / 8,
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                TalkHidden % 64 / 16,
                TalkHidden % 16 # 16
            ],
        > {
            let w_trf = device
                .sub
                .begin(w_dm.view())
                .fetch::<m![
                    TalkMlpThird % 8,
                    GateUpSplit,
                    TalkMlpThird % 64 / 8,
                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                    TalkHidden % 64 / 16
                ], m![TalkHidden % 16]>()
                .collect::<m![
                    TalkMlpThird % 8,
                    GateUpSplit,
                    TalkMlpThird % 64 / 8,
                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                    TalkHidden % 64 / 16
                ], m![TalkHidden % 16 # 16]>()
                .to_trf();
            drop(w_dm);
            w_trf
        };

        let exec_third = |device: &mut Device,
                          w_trf: &TrfTensor<
            bf16,
            Chip,
            m![1],
            Sl,
            m![TalkMlpThird % 8],
            m![
                GateUpSplit,
                TalkMlpThird % 64 / 8,
                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                TalkHidden % 64 / 16,
                TalkHidden % 16 # 16
            ],
        >,
                          x_all: &DmTensor<
            bf16,
            Chip,
            m![1],
            SrcSlW,
            m![{ Tiles32<R> }, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64],
        >,
                          out_3d: &mut HbmTensor<
            bf16,
            Chip,
            m![{ Tiles32<R> }, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64],
        >,
                          third: usize| {
            // `vector_silu()` stashes the narrowed stream in VRF (`vrf_cache`), so `up_vrf` +
            // `vrf_cache` fits 8 KB/slice up to 16 rows (`Waves4 = 2`: `4 KB + 4 KB = 8 KB`).
            macro_rules! swiglu_pair {
                ($device:expr, $sum_dm:expr, $out_dm:expr, $wave_off:expr) => {{
                    let sum_p = $sum_dm.view().tile::<
                        m![Waves4],
                        2,
                        m![Waves4 = 2 # 4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64],
                    >($wave_off);
                    let up_vrf: VrfTensor<
                        f32,
                        Chip,
                        m![1],
                        Red,
                        m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                    > = $device
                        .sub
                        .begin(sum_p.tile::<
                            m![GateUpSplit],
                            1,
                            m![
                                Waves4 = 2 # 4,
                                Wave8 / 4,
                                Wave8 % 4,
                                GateUpSplit = 1 # 2,
                                TalkMlpThird % 64
                            ],
                        >(1))
                        .fetch::<
                            m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .collect::<
                            m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .to_vrf();
                    $device
                        .main
                        .begin(sum_p.tile::<
                            m![GateUpSplit],
                            1,
                            m![
                                Waves4 = 2 # 4,
                                Wave8 / 4,
                                Wave8 % 4,
                                GateUpSplit = 1 # 2,
                                TalkMlpThird % 64
                            ],
                        >(0))
                        .fetch::<
                            m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .collect::<
                            m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 4],
                            m![TalkMlpThird % 4],
                        >()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<
                            m![Waves4 = 2, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .vector_final()
                        .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
                        .commit_trim::<m![TalkMlpThird % 8]>()
                        .commit_view($out_dm.view_mut().tile::<
                            m![Waves4],
                            2,
                            m![Waves4 = 2 #{!} 4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                        >($wave_off));
                }};
            }

            macro_rules! swiglu_one {
                ($device:expr, $sum_dm:expr, $out_dm:expr, $wave_idx:expr) => {{
                    let sum_1 = $sum_dm.view().tile::<
                        m![Waves4],
                        1,
                        m![Waves4 = 1 # 4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64],
                    >($wave_idx);
                    let up_vrf: VrfTensor<
                        f32,
                        Chip,
                        m![1],
                        Red,
                        m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                    > = $device
                        .sub
                        .begin(sum_1.tile::<
                            m![GateUpSplit],
                            1,
                            m![
                                Waves4 = 1 # 4,
                                Wave8 / 4,
                                Wave8 % 4,
                                GateUpSplit = 1 # 2,
                                TalkMlpThird % 64
                            ],
                        >(1))
                        .fetch::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .collect::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .to_vrf();
                    $device
                        .main
                        .begin(sum_1.tile::<
                            m![GateUpSplit],
                            1,
                            m![
                                Waves4 = 1 # 4,
                                Wave8 / 4,
                                Wave8 % 4,
                                GateUpSplit = 1 # 2,
                                TalkMlpThird % 64
                            ],
                        >(0))
                        .fetch::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .collect::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 4],
                            m![TalkMlpThird % 4],
                        >()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .vector_final()
                        .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
                        .commit_trim::<m![TalkMlpThird % 8]>()
                        .commit_view($out_dm.view_mut().tile::<
                            m![Waves4],
                            1,
                            m![Waves4 = 1 #{!} 4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                        >($wave_idx));
                }};
            }

            let run_full = |device: &mut Device,
                            out_3d: &mut HbmTensor<
                bf16,
                Chip,
                m![{ Tiles32<R> }, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64],
            >,
                            tile: usize| {
                let x_t = x_all.view().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                    Waves4,
                    Wave8 / 4,
                    TalkHidden % 64
                ]>(tile);
                let sum_dm: DmTensor<
                    f32,
                    Chip,
                    m![1],
                    Red,
                    m![Waves4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64],
                > = device
                    .main
                    .begin(x_t)
                    .fetch::<m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16
                    ], m![TalkHidden % 16]>()
                    .switch::<Sl, m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4
                    ]>(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    })
                    .collect::<m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4
                    ], m![TalkHidden % 16 # 16]>()
                    .contract_outer::<m![
                        Waves4,
                        Wave8 / 4,
                        TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                        TalkHidden % 64 / 16,
                        Wave8 % 4,
                        GateUpSplit,
                        TalkMlpThird % 64 / 8
                    ], m![TalkHidden % 16 # 16], _, _, _>(w_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![
                        Waves4,
                        Wave8 / 4,
                        Wave8 % 4,
                        GateUpSplit,
                        TalkMlpThird % 64 / 8
                    ]>()
                    .contract_lane::<m![
                        Waves4,
                        Wave8 / 4,
                        Wave8 % 4,
                        GateUpSplit,
                        TalkMlpThird % 64 / 8
                    ], m![TalkMlpThird % 8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<Red, m![
                        Waves4,
                        Wave8 / 4,
                        Wave8 % 4,
                        GateUpSplit,
                        TalkMlpThird % 64 / 8
                    ]>(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![TalkMlpThird % 8]>()
                    .commit();

                let mut out_dm: DmTensor<
                    bf16,
                    Chip,
                    m![1],
                    Red,
                    m![Waves4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                > = DmTensor::new();
                swiglu_pair!(device, sum_dm, out_dm, 0);
                swiglu_pair!(device, sum_dm, out_dm, 2);
                // SAFETY: `(Wave8 / 4) * (Wave8 % 4) == Wave8`.
                let out_dm_w: DmTensor<
                    bf16,
                    Chip,
                    m![1],
                    Red,
                    m![Waves4, Wave8, TalkMlpThird % 64],
                > = unsafe { out_dm.reshape() };
                out_dm_w.view().to_hbm_view(
                    &mut device.tdma,
                    out_3d
                        .view_mut()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            MlpThirds,
                            TalkMlpThird / 64,
                            Waves4,
                            Wave8,
                            TalkMlpThird % 64
                        ]>(tile)
                        .tile::<m![MlpThirds], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            MlpThirds = 1 #{!} 3,
                            TalkMlpThird / 64,
                            Waves4,
                            Wave8,
                            TalkMlpThird % 64
                        ]>(third),
                );
            };

            macro_rules! run_partial_swiglu_w {
                ($device:expr, $out_3d:expr, $tile:expr, $w:literal, $has_third:expr) => {{
                    let x_w = x_all
                        .view()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            Waves4,
                            Wave8 / 4,
                            TalkHidden % 64
                        ]>($tile)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            Waves4 = $w # 4,
                            Wave8 / 4,
                            TalkHidden % 64
                        ]>(0);
                    let mut sum_dm: DmTensor<
                        f32,
                        Chip,
                        m![1],
                        Red,
                        m![Waves4, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64],
                    > = DmTensor::new();
                    $device
                        .main
                        .begin(x_w)
                        .fetch::<
                            m![
                                Waves4 = $w,
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16
                            ],
                            m![TalkHidden % 16],
                        >()
                        .switch::<
                            Sl,
                            m![
                                Waves4 = $w,
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16,
                                Wave8 % 4
                            ],
                        >(SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 8,
                        })
                        .collect::<
                            m![
                                Waves4 = $w,
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16,
                                Wave8 % 4
                            ],
                            m![TalkHidden % 16 # 16],
                        >()
                        .contract_outer::<
                            m![
                                Waves4 = $w,
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16,
                                Wave8 % 4,
                                GateUpSplit,
                                TalkMlpThird % 64 / 8
                            ],
                            m![TalkHidden % 16 # 16],
                            _,
                            _,
                            _,
                        >(w_trf)
                        .contract_packet::<m![1]>()
                        .contract_time::<
                            m![Waves4 = $w, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8],
                        >()
                        .contract_lane::<
                            m![Waves4 = $w, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<
                            Red,
                            m![Waves4 = $w, Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8],
                        >(InterSliceReduceOpF32::Add)
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_final()
                        .commit_trim::<m![TalkMlpThird % 8]>()
                        .commit_view(sum_dm.view_mut().tile::<
                            m![Waves4],
                            $w,
                            m![
                                Waves4 = $w #{!} 4,
                                Wave8 / 4,
                                Wave8 % 4,
                                GateUpSplit,
                                TalkMlpThird % 64
                            ],
                        >(0));

                    let mut out_dm: DmTensor<
                        bf16,
                        Chip,
                        m![1],
                        Red,
                        m![Waves4, Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                    > = DmTensor::new();
                    swiglu_pair!($device, sum_dm, out_dm, 0);
                    if $has_third {
                        swiglu_one!($device, sum_dm, out_dm, 2);
                    }
                    // SAFETY: `(Wave8 / 4) * (Wave8 % 4) == Wave8`.
                    let out_dm_w: DmTensor<
                        bf16,
                        Chip,
                        m![1],
                        Red,
                        m![Waves4, Wave8, TalkMlpThird % 64],
                    > = unsafe { out_dm.reshape() };
                    out_dm_w
                        .view()
                        .tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8, TalkMlpThird % 64]>(0)
                        .to_hbm_view(
                            &mut $device.tdma,
                            $out_3d
                                .view_mut()
                                .tile::<m![{ Tiles32<R> }], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    MlpThirds,
                                    TalkMlpThird / 64,
                                    Waves4,
                                    Wave8,
                                    TalkMlpThird % 64
                                ]>($tile)
                                .tile::<m![MlpThirds], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    MlpThirds = 1 #{!} 3,
                                    TalkMlpThird / 64,
                                    Waves4,
                                    Wave8,
                                    TalkMlpThird % 64
                                ]>(third)
                                .tile::<m![Waves4], $w, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    MlpThirds = 1 #{!} 3,
                                    TalkMlpThird / 64,
                                    Waves4 = $w #{!} 4,
                                    Wave8,
                                    TalkMlpThird % 64
                                ]>(0),
                        );
                }};
            }

            let run_tile_waves = |device: &mut Device,
                                  out_3d: &mut HbmTensor<
                bf16,
                Chip,
                m![{ Tiles32<R> }, MlpThirds, TalkMlpThird / 64, Waves4, Wave8, TalkMlpThird % 64],
            >,
                                  tile: usize,
                                  waves: usize| {
                if waves <= 1 {
                    let x_w = x_all
                        .view()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            Waves4,
                            Wave8 / 4,
                            TalkHidden % 64
                        ]>(tile)
                        .tile::<m![Waves4], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            Waves4 = 1 # 4,
                            Wave8 / 4,
                            TalkHidden % 64
                        ]>(0);
                    let sum_dm: DmTensor<
                        f32,
                        Chip,
                        m![1],
                        Red,
                        m![Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64],
                    > = device
                        .main
                        .begin(x_w)
                        .fetch::<
                            m![
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16
                            ],
                            m![TalkHidden % 16],
                        >()
                        .switch::<
                            Sl,
                            m![
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16,
                                Wave8 % 4
                            ],
                        >(SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 8,
                        })
                        .collect::<
                            m![
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16,
                                Wave8 % 4
                            ],
                            m![TalkHidden % 16 # 16],
                        >()
                        .contract_outer::<
                            m![
                                Wave8 / 4,
                                TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                TalkHidden % 64 / 16,
                                Wave8 % 4,
                                GateUpSplit,
                                TalkMlpThird % 64 / 8
                            ],
                            m![TalkHidden % 16 # 16],
                            _,
                            _,
                            _,
                        >(w_trf)
                        .contract_packet::<m![1]>()
                        .contract_time::<
                            m![Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8],
                        >()
                        .contract_lane::<
                            m![Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<
                            Red,
                            m![Wave8 / 4, Wave8 % 4, GateUpSplit, TalkMlpThird % 64 / 8],
                        >(InterSliceReduceOpF32::Add)
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_final()
                        .commit_trim::<m![TalkMlpThird % 8]>()
                        .commit();

                    let up_vrf: VrfTensor<
                        f32,
                        Chip,
                        m![1],
                        Red,
                        m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                    > = device
                        .sub
                        .begin(sum_dm.view().tile::<
                            m![GateUpSplit],
                            1,
                            m![Wave8 / 4, Wave8 % 4, GateUpSplit = 1 # 2, TalkMlpThird % 64],
                        >(1))
                        .fetch::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .collect::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .to_vrf();
                    let out_dm: DmTensor<
                        bf16,
                        Chip,
                        m![1],
                        Red,
                        m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64],
                    > = device
                        .main
                        .begin(sum_dm.view().tile::<
                            m![GateUpSplit],
                            1,
                            m![Wave8 / 4, Wave8 % 4, GateUpSplit = 1 # 2, TalkMlpThird % 64],
                        >(0))
                        .fetch::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .collect::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 4],
                            m![TalkMlpThird % 4],
                        >()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<
                            m![Wave8 / 4, Wave8 % 4, TalkMlpThird % 64 / 8],
                            m![TalkMlpThird % 8],
                        >()
                        .vector_final()
                        .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
                        .commit_trim::<m![TalkMlpThird % 8]>()
                        .commit();
                    // SAFETY: `(Wave8 / 4) * (Wave8 % 4) == Wave8`.
                    let out_dm_8: DmTensor<bf16, Chip, m![1], Red, m![Wave8, TalkMlpThird % 64]> =
                        unsafe { out_dm.reshape() };
                    out_dm_8.view().to_hbm_view(
                        &mut device.tdma,
                        out_3d
                            .view_mut()
                            .tile::<m![{ Tiles32<R> }], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                MlpThirds,
                                TalkMlpThird / 64,
                                Waves4,
                                Wave8,
                                TalkMlpThird % 64
                            ]>(tile)
                            .tile::<m![MlpThirds], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                MlpThirds = 1 #{!} 3,
                                TalkMlpThird / 64,
                                Waves4,
                                Wave8,
                                TalkMlpThird % 64
                            ]>(third)
                            .tile::<m![Waves4], 1, m![
                                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                MlpThirds = 1 #{!} 3,
                                TalkMlpThird / 64,
                                Waves4 = 1 #{!} 4,
                                Wave8,
                                TalkMlpThird % 64
                            ]>(0),
                    );
                } else if waves == 2 {
                    run_partial_swiglu_w!(device, out_3d, tile, 2, false);
                } else if waves == 3 {
                    run_partial_swiglu_w!(device, out_3d, tile, 3, true);
                } else {
                    run_full(device, out_3d, tile);
                }
            };

            if TILE0_DYNAMIC && LAST_DYNAMIC {
                run_tile_waves(device, out_3d, 0, tile0_waves);
                R::for_each_middle_tile(|tile| {
                    run_full(device, out_3d, tile);
                });
                run_tile_waves(device, out_3d, R::LAST_TILE, last_waves);
            } else if TILE0_DYNAMIC {
                run_tile_waves(device, out_3d, 0, tile0_waves);
                R::for_each_tail_tile(|tile| {
                    run_full(device, out_3d, tile);
                });
            } else if LAST_DYNAMIC {
                R::for_each_prefix_tile(|tile| {
                    run_full(device, out_3d, tile);
                });
                run_tile_waves(device, out_3d, R::LAST_TILE, last_waves);
            } else {
                run_full(device, out_3d, 0);
                R::for_each_tail_tile(|tile| {
                    run_full(device, out_3d, tile);
                });
            }
        };

        let w0_trf = load_trf(device, w0_dm);
        // SAFETY: `Tile32 == Waves4 * Wave8`.
        let x_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
        > = unsafe { input.view().reshape() };
        let x_all: DmTensor<
            bf16,
            Chip,
            m![1],
            SrcSlW,
            m![{ Tiles32<R> }, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64],
        > = if const { TILE0_DYNAMIC && !LAST_DYNAMIC } {
            let mut x_all: DmTensor<
                bf16,
                Chip,
                m![1],
                SrcSlW,
                m![{ Tiles32<R> }, TalkHidden % ({ EighthOf<TalkHidden> }) / 64, Waves4, Wave8 / 4, TalkHidden % 64],
            > = DmTensor::new();
            macro_rules! load_sw_x_w {
                ($device:expr, $x_all:expr, $w:literal) => {
                    x_view
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            TalkHidden / 64,
                            Waves4,
                            Wave8,
                            TalkHidden % 64
                        ]>(0)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                            TalkHidden / 64,
                            Waves4 = $w # 4,
                            Wave8,
                            TalkHidden % 64
                        ]>(0)
                        .to_dm_view(
                            &mut $device.tdma,
                            $x_all
                                .view_mut()
                                .tile::<m![{ Tiles32<R> }], 1, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                    Waves4,
                                    Wave8 / 4,
                                    TalkHidden % 64
                                ]>(0)
                                .tile::<m![Waves4], $w, m![
                                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                                    TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                                    Waves4 = $w #{!} 4,
                                    Wave8 / 4,
                                    TalkHidden % 64
                                ]>(0),
                        );
                };
            }
            if tile0_waves <= 1 {
                load_sw_x_w!(device, x_all, 1);
            } else if tile0_waves == 2 {
                load_sw_x_w!(device, x_all, 2);
            } else if tile0_waves == 3 {
                load_sw_x_w!(device, x_all, 3);
            } else {
                x_view
                    .tile::<m![{ Tiles32<R> }], 1, m![
                        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                        TalkHidden / 64,
                        Waves4,
                        Wave8,
                        TalkHidden % 64
                    ]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        x_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkHidden % ({ EighthOf<TalkHidden> }) / 64,
                            Waves4,
                            Wave8 / 4,
                            TalkHidden % 64
                        ]>(0),
                    );
            }
            x_all
        } else {
            x_view.to_dm(&mut device.tdma)
        };
        let (w1_dm, n0) = before_third0(device);
        exec_third(device, &w0_trf, &x_all, &mut out_3d, 0);
        drop(w0_trf);

        let w1_trf = load_trf(device, w1_dm);
        let (w2_dm, n1) = before_third1(device);
        exec_third(device, &w1_trf, &x_all, &mut out_3d, 1);
        drop(w1_trf);

        let w2_trf = load_trf(device, w2_dm);
        let n2 = before_third2(device);
        exec_third(device, &w2_trf, &x_all, &mut out_3d, 2);
        // SAFETY: `MlpThirds * (TalkMlpThird / 64) == TalkInter / 64`, `Waves4 * Wave8 == Tile32`.
        let act: HbmTensor<bf16, Chip, Blk64<R, TalkInter>> = unsafe { out_3d.reshape() };
        (act, n0, n1, n2)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_three_staged_waves<N0, N1>(
        device: &mut Device,
        w0_dm: SwiGluWeightDm32,
        w1_dm: SwiGluWeightDm32,
        w2_dm: SwiGluWeightDm32,
        input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
        active_waves: usize,
        prefetch0: impl FnOnce(&mut Device) -> N0,
        prefetch1: impl FnOnce(&mut Device) -> N1,
    ) -> (HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkInter>>, N0, N1) {
        let (act, n0, n1, ()) = Self::run_thirds_impl::<TalkBatch32, true, false, N0, N1, ()>(
            device,
            w0_dm,
            input,
            active_waves,
            Waves4::SIZE,
            |d| (w1_dm, prefetch0(d)),
            |d| (w2_dm, prefetch1(d)),
            |_| (),
        );
        (act, n0, n1)
    }

    fn run_three_thirds_prefill<R: RowTiles32, N>(
        thirds: &[Self; MlpThirds::SIZE],
        device: &mut Device,
        w0_dm: SwiGluWeightDm32,
        input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
        last_waves: usize,
        prefetch_after: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<R, TalkInter>>, N) {
        let (act, (), (), next) = Self::run_thirds_impl::<R, false, true, (), (), N>(
            device,
            w0_dm,
            input,
            Waves4::SIZE,
            last_waves,
            |d| (thirds[1].stage_weight(d), ()),
            |d| (thirds[2].stage_weight(d), ()),
            prefetch_after,
        );
        (act, next)
    }

    fn run_three_thirds_waves<N>(
        thirds: &[Self; MlpThirds::SIZE],
        device: &mut Device,
        w0_dm: SwiGluWeightDm32,
        input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
        active_waves: usize,
        prefetch_after: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkInter>>, N) {
        let (act, (), (), next) = Self::run_thirds_impl::<TalkBatch32, true, false, (), (), N>(
            device,
            w0_dm,
            input,
            active_waves,
            Waves4::SIZE,
            |d| (thirds[1].stage_weight(d), ()),
            |d| (thirds[2].stage_weight(d), ()),
            prefetch_after,
        );
        (act, next)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_three_thirds_mixed<R: MixedRowTiles32, N>(
        thirds: &[Self; MlpThirds::SIZE],
        device: &mut Device,
        w0_dm: SwiGluWeightDm32,
        input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
        decode_waves: usize,
        last_pf_waves: usize,
        prefetch_after: impl FnOnce(&mut Device) -> N,
    ) -> (HbmTensor<bf16, Chip, Blk64<R, TalkInter>>, N) {
        let (act, (), (), next) = Self::run_thirds_impl::<R, true, true, (), (), N>(
            device,
            w0_dm,
            input,
            decode_waves,
            last_pf_waves,
            |d| (thirds[1].stage_weight(d), ()),
            |d| (thirds[2].stage_weight(d), ()),
            prefetch_after,
        );
        (act, next)
    }
}

// ============================================================================
// Model Tree & Checkpoint Loader
// ============================================================================

#[derive(DeviceSend)]
pub struct FastTalkerPe4Layer {
    pub qkv_proj: SingleDenseQkv<TalkHidden, TalkQkv>,
    pub o_proj: SingleDenseHalfResidual<TalkQueries>,
    pub gate_up: [SingleDenseSwiGlu; MlpThirds::SIZE],
    pub down_proj: SingleDenseHalfResidual<TalkInter>,
}

/// Persistent dense chunked KV cache for all 28 Talker layers on 4-PE (`8.45 GiB` HBM):
/// `[TalkKvHeads=8, TalkBatch32=32, MaxKvChunks=36, KvChunk=64, Head=128]` (`cap = 2304`).
#[derive(DeviceSend)]
pub struct TalkKvPe4 {
    pub k: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>>,
}

#[derive(DeviceSend)]
pub struct FastTalkerPe4 {
    pub layers: [FastTalkerPe4Layer; TalkLayers::SIZE],
    pub in_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, TalkHidden]>,
    pub post_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, TalkHidden]>,
    pub q_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, Head]>,
    pub k_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, Head]>,
    pub norm: HbmTensor<bf16, Chip, m![TalkHidden]>,
    pub codec_head: SingleDenseCodecHead,
    pub rope_cos: HbmTensor<bf16, Chip, m![TalkKvCap, HalfHead]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![TalkKvCap, HalfHead]>,
    pub chunk_offsets: HbmTensor<i32, Chip, m![KvChunk]>,
    pub init_max: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_sum: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_acc: HbmTensor<f32, Chip, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

struct LoadedLayerNorms {
    in_norm: Vec<bf16>,
    post_norm: Vec<bf16>,
    q_norm: Vec<bf16>,
    k_norm: Vec<bf16>,
}

fn load_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<(FastTalkerPe4Layer, LoadedLayerNorms), LoadError> {
    let p = format!("model.layers.{idx}");
    let in_norm = cx
        .field(
            "input_layernorm",
            &format!("{p}.input_layernorm.weight"),
            |cx| from.host::<bf16, m![TalkHidden], m![TalkHidden]>(cx),
        )?
        .into_vec();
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
    let qkv_proj = SingleDenseQkv::<TalkHidden, TalkQkv>::pack(cx, |out, inp| {
        if out < TalkQueries::SIZE {
            q_vec[out * TalkHidden::SIZE + inp].to_f32()
        } else if out < TalkQueries::SIZE + TalkKvWidth::SIZE {
            k_vec[(out - TalkQueries::SIZE) * TalkHidden::SIZE + inp].to_f32()
        } else {
            v_vec[(out - TalkQueries::SIZE - TalkKvWidth::SIZE) * TalkHidden::SIZE + inp].to_f32()
        }
    })?;

    let q_norm = cx
        .field("q_norm_w", &format!("{p}.self_attn.q_norm.weight"), |cx| {
            from.host::<bf16, m![Head], m![Head]>(cx)
        })?
        .into_vec();
    let k_norm = cx
        .field("k_norm_w", &format!("{p}.self_attn.k_norm.weight"), |cx| {
            from.host::<bf16, m![Head], m![Head]>(cx)
        })?
        .into_vec();

    let o_vec = cx
        .field("o_proj", &format!("{p}.self_attn.o_proj.weight"), |cx| {
            from.host::<bf16, m![TalkHidden, TalkQueries], m![TalkHidden, TalkQueries]>(cx)
        })?
        .into_vec();
    let o_proj = SingleDenseHalfResidual::<TalkQueries>::pack(cx, |out, inp| {
        o_vec[out * TalkQueries::SIZE + inp].to_f32()
    })?;

    let post_norm = cx
        .field(
            "post_attention_layernorm",
            &format!("{p}.post_attention_layernorm.weight"),
            |cx| from.host::<bf16, m![TalkHidden], m![TalkHidden]>(cx),
        )?
        .into_vec();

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
        gate_up_v.push(SingleDenseSwiGlu::pack(
            cx,
            |out, inp| g_vec[(base + out) * TalkHidden::SIZE + inp].to_f32(),
            |out, inp| u_vec[(base + out) * TalkHidden::SIZE + inp].to_f32(),
        )?);
    }
    let down_proj = SingleDenseHalfResidual::<TalkInter>::pack(cx, |out, inp| {
        d_vec[out * TalkInter::SIZE + inp].to_f32()
    })?;

    Ok((
        FastTalkerPe4Layer {
            qkv_proj,
            o_proj,
            gate_up: gate_up_v
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 3 MLP thirds")),
            down_proj,
        },
        LoadedLayerNorms {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
        },
    ))
}

impl<'a> Load<&'a Checkpoint> for FastTalkerPe4 {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let mut layers = Vec::with_capacity(TalkLayers::SIZE);
        let mut in_norm_vec = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut post_norm_vec = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut q_norm_vec = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        let mut k_norm_vec = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        for idx in 0..TalkLayers::SIZE {
            let (layer, norms) = load_layer(context, from, idx)?;
            layers.push(layer);
            in_norm_vec.extend_from_slice(&norms.in_norm);
            post_norm_vec.extend_from_slice(&norms.post_norm);
            q_norm_vec.extend_from_slice(&norms.q_norm);
            k_norm_vec.extend_from_slice(&norms.k_norm);
        }
        let in_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, TalkHidden]>::from_vec(in_norm_vec),
        )?;
        let post_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, TalkHidden]>::from_vec(post_norm_vec),
        )?;
        let q_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, Head]>::from_vec(q_norm_vec),
        )?;
        let k_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, Head]>::from_vec(k_norm_vec),
        )?;
        let norm = context.field("norm", "model.norm.weight", |cx| HbmTensor::load(cx, from))?;
        let head_w = context
            .field("codec_head", "codec_head.weight", |cx| {
                from.host::<bf16, m![Talked, TalkHidden], m![Talked, TalkHidden]>(cx)
            })?
            .into_vec();
        let (_, eos) = context.config_number(from, "talker_config.codec_eos_token_id")?;
        let eos = eos as usize;
        let codec_head = SingleDenseCodecHead::pack(
            context,
            |out, inp| head_w[out * TalkHidden::SIZE + inp].to_f32(),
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
            in_norm_all,
            post_norm_all,
            q_norm_all,
            k_norm_all,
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

// ============================================================================
// 256-Slice Zero-HBM-Roundtrip RmsNorm & Layout Converters
// ============================================================================

type BlkNormSlices32 = m![[Tile32 / 4, TalkHidden / 64] # 256];
type BlkNormSlicesW = m![Waves4, Wave8 / 4, TalkHidden / 64];
type BlkNormReducedW = m![Waves4, Wave8 / 4, NormGroups32];
type BlkNormLanesW = Lanes<
    m![Wave8 % 4, TalkHidden % 64 / 8],
    m![TalkHidden % 8],
    m![Wave8 % 4, TalkHidden % 64 / 4],
    m![TalkHidden % 4],
    m![Wave8 % 4, TalkHidden % 64 / 16],
    m![TalkHidden % 16],
>;

fn rowmajor_to_blk32_impl<R: RowTiles32, const TILE0_DYNAMIC: bool, const LAST_DYNAMIC: bool>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, TalkHidden]>,
    tile0_waves: usize,
    last_waves: usize,
) -> HbmTensor<bf16, Chip, Blk64<R, TalkHidden>> {
    // SAFETY: `R == Tiles32<R> * Waves4 * Wave8`.
    let x_w: HbmTensorView<'_, bf16, Chip, m![{ Tiles32<R> }, Waves4, Wave8, TalkHidden]> =
        unsafe { input.view().reshape() };
    let mut out_w: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    > = HbmTensor::new();
    let copy_full = |device: &mut Device,
                     out_w: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    >,
                     tile: usize| {
        let dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> = x_w
            .tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                Waves4,
                Wave8,
                TalkHidden
            ]>(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            out_w.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                TalkHidden / 64,
                Waves4,
                Wave8,
                TalkHidden % 64
            ]>(tile),
        );
    };
    macro_rules! copy_partial_w {
        ($device:expr, $out_w:expr, $tile:expr, $w:literal) => {{
            let mut dm: DmTensor<
                bf16,
                Chip,
                m![1],
                BlkNormSlicesW,
                m![Wave8 % 4, TalkHidden % 64],
            > = DmTensor::new();
            x_w.tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                Waves4,
                Wave8,
                TalkHidden
            ]>($tile)
            .tile::<m![Waves4], $w, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                Waves4 = $w # 4,
                Wave8,
                TalkHidden
            ]>(0)
            .to_dm_view(
                &mut $device.tdma,
                dm.view_mut().slice_tile::<
                    m![Waves4],
                    $w,
                    m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64],
                >(0),
            );
            dm.view()
                .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(
                    &mut $device.tdma,
                    $out_w
                        .view_mut()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkHidden / 64,
                            Waves4,
                            Wave8,
                            TalkHidden % 64
                        ]>($tile)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkHidden / 64,
                            Waves4 = $w #{!} 4,
                            Wave8,
                            TalkHidden % 64
                        ]>(0),
                );
        }};
    }
    let copy_waves = |device: &mut Device,
                      out_w: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    >,
                      tile: usize,
                      waves: usize| {
        if waves <= 1 {
            copy_partial_w!(device, out_w, tile, 1);
        } else if waves == 2 {
            copy_partial_w!(device, out_w, tile, 2);
        } else if waves == 3 {
            copy_partial_w!(device, out_w, tile, 3);
        } else {
            copy_full(device, out_w, tile);
        }
    };
    if TILE0_DYNAMIC && LAST_DYNAMIC {
        copy_waves(device, &mut out_w, 0, tile0_waves);
        R::for_each_middle_tile(|tile| copy_full(device, &mut out_w, tile));
        copy_waves(device, &mut out_w, R::LAST_TILE, last_waves);
    } else if TILE0_DYNAMIC {
        copy_waves(device, &mut out_w, 0, tile0_waves);
        R::for_each_tail_tile(|tile| copy_full(device, &mut out_w, tile));
    } else if LAST_DYNAMIC {
        R::for_each_prefix_tile(|tile| copy_full(device, &mut out_w, tile));
        copy_waves(device, &mut out_w, R::LAST_TILE, last_waves);
    } else {
        copy_full(device, &mut out_w, 0);
        R::for_each_tail_tile(|tile| copy_full(device, &mut out_w, tile));
    }
    // SAFETY: `Waves4 * Wave8 == Tile32`.
    unsafe { out_w.reshape() }
}

fn rowmajor_to_blk32_waves(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
    active_waves: usize,
) -> HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>> {
    rowmajor_to_blk32_impl::<TalkBatch32, true, false>(device, input, active_waves, Waves4::SIZE)
}

fn rowmajor_to_blk32_prefill<R: RowTiles32>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, TalkHidden]>,
    last_waves: usize,
) -> HbmTensor<bf16, Chip, Blk64<R, TalkHidden>> {
    rowmajor_to_blk32_impl::<R, false, true>(device, input, Waves4::SIZE, last_waves)
}

fn rowmajor_to_blk32_mixed<R: MixedRowTiles32>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, TalkHidden]>,
    decode_waves: usize,
    last_pf_waves: usize,
) -> HbmTensor<bf16, Chip, Blk64<R, TalkHidden>> {
    rowmajor_to_blk32_impl::<R, true, true>(device, input, decode_waves, last_pf_waves)
}

fn blk64_to_rowmajor_hidden_r<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
) -> HbmTensor<bf16, Chip, m![R, TalkHidden]> {
    let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles32<R> }, Tile32, TalkHidden]> =
        HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles32Axis::<R>::SIZE {
        let dm: DmTensor<bf16, Chip, m![1], BlkNormSlices32, m![Tile32 % 4, TalkHidden % 64]> =
            input
                .view()
                .tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    TalkHidden / 64,
                    Tile32,
                    TalkHidden % 64
                ]>(tile)
                .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                Tile32,
                TalkHidden
            ]>(tile),
        );
    }
    // SAFETY: `Tiles32<R> * Tile32 == R`.
    unsafe { out_tiled.reshape() }
}

fn blk64_to_rowmajor_hidden_waves(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
    active_waves: usize,
) -> HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]> {
    // SAFETY: `Tiles32<TalkBatch32> == 1`, `Tile32 == Waves4 * Wave8`.
    let x_w: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
        unsafe { input.view().reshape() };
    let mut out_w: HbmTensor<bf16, Chip, m![Waves4, Wave8, TalkHidden]> = HbmTensor::new();
    let mut dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> =
        DmTensor::new();
    macro_rules! copy_rm_w {
        ($w:literal) => {{
            x_w.tile::<m![Waves4], $w, m![TalkHidden / 64, Waves4 = $w # 4, Wave8, TalkHidden % 64]>(
                0,
            )
            .to_dm_view(
                &mut device.tdma,
                dm.view_mut().slice_tile::<
                    m![Waves4],
                    $w,
                    m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64],
                >(0),
            );
            dm.view()
                .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    out_w
                        .view_mut()
                        .tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8, TalkHidden]>(0),
                );
        }};
    }
    if active_waves <= 1 {
        copy_rm_w!(1);
    } else if active_waves == 2 {
        copy_rm_w!(2);
    } else if active_waves == 3 {
        copy_rm_w!(3);
    } else {
        x_w.to_dm_view(&mut device.tdma, dm.view_mut());
        dm.view().to_hbm_view(&mut device.tdma, out_w.view_mut());
    }
    // SAFETY: `Waves4 * Wave8 == TalkBatch32`.
    unsafe { out_w.reshape() }
}

struct HoistedNorms<S: M> {
    in_norm_all_dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    post_norm_all_dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    q_norm_all_dm: DmTensor<bf16, Chip, m![1], S, m![TalkLayers, Head]>,
    k_norm_all_dm: DmTensor<bf16, Chip, m![1], S, m![TalkLayers, Head]>,
}

impl<S: M> HoistedNorms<S> {
    fn load(model: &FastTalkerPe4, device: &mut Device) -> Self {
        Self {
            in_norm_all_dm: model.in_norm_all.to_dm(&mut device.tdma),
            post_norm_all_dm: model.post_norm_all.to_dm(&mut device.tdma),
            q_norm_all_dm: model.q_norm_all.to_dm(&mut device.tdma),
            k_norm_all_dm: model.k_norm_all.to_dm(&mut device.tdma),
        }
    }

    fn q_view(
        &self,
        l: usize,
    ) -> DmTensorView<'_, bf16, Chip, m![1], S, m![TalkLayers = 1 # 28, Head]> {
        self.q_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }

    fn k_view(
        &self,
        l: usize,
    ) -> DmTensorView<'_, bf16, Chip, m![1], S, m![TalkLayers = 1 # 28, Head]> {
        self.k_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }
}

fn load_blk_norm_vrf_layer(
    device: &mut Device,
    norm_all_dm: &DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    l: usize,
) -> VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]> {
    device
        .sub
        .begin(
            norm_all_dm
                .view()
                .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, TalkHidden % 64]>(l),
        )
        .fetch::<m![TalkHidden % 64 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 64 / 8], m![TalkHidden % 8]>()
        .to_vrf()
}

fn load_blk_norm_vrf_hbm(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]> {
    let w_dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]> =
        weight.to_dm(&mut device.tdma);
    device
        .sub
        .begin(w_dm.view())
        .fetch::<m![TalkHidden % 64 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 64 / 8], m![TalkHidden % 8]>()
        .to_vrf()
}

#[allow(clippy::too_many_arguments)]
fn rms_norm_blk32_impl<R: RowTiles32, const TILE0_DYNAMIC: bool, const LAST_DYNAMIC: bool, N>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
    w_vrf: &VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]>,
    tile0_waves: usize,
    last_waves: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
    // SAFETY: `Tile32 == Waves4 * Wave8`.
    let x_w: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    > = unsafe { input.view().reshape() };
    let mut x_all: DmTensor<
        bf16,
        Chip,
        m![1],
        BlkNormSlicesW,
        m![{ Tiles32<R> }, Wave8 % 4, TalkHidden % 64],
    > = DmTensor::new();
    let mut out_w: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    > = HbmTensor::new();

    let load_full = |device: &mut Device,
                     x_all: &mut DmTensor<
        bf16,
        Chip,
        m![1],
        BlkNormSlicesW,
        m![{ Tiles32<R> }, Wave8 % 4, TalkHidden % 64],
    >,
                     tile: usize| {
        x_w.tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            TalkHidden / 64,
            Waves4,
            Wave8,
            TalkHidden % 64
        ]>(tile)
            .to_dm_view(
                &mut device.tdma,
                x_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                    Wave8 % 4,
                    TalkHidden % 64
                ]>(tile),
            );
    };

    macro_rules! load_norm_partial_w {
        ($device:expr, $x_all:expr, $tile:expr, $w:literal) => {
            x_w.tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                TalkHidden / 64,
                Waves4,
                Wave8,
                TalkHidden % 64
            ]>($tile)
            .tile::<m![Waves4], $w, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                TalkHidden / 64,
                Waves4 = $w # 4,
                Wave8,
                TalkHidden % 64
            ]>(0)
            .to_dm_view(
                &mut $device.tdma,
                $x_all
                    .view_mut()
                    .tile::<m![{ Tiles32<R> }], 1, m![
                        { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                        Wave8 % 4,
                        TalkHidden % 64
                    ]>($tile)
                    .slice_tile::<
                        m![Waves4],
                        $w,
                        m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64],
                    >(0),
            );
        };
    }

    let load_tile_waves = |device: &mut Device,
                           x_all: &mut DmTensor<
        bf16,
        Chip,
        m![1],
        BlkNormSlicesW,
        m![{ Tiles32<R> }, Wave8 % 4, TalkHidden % 64],
    >,
                           tile: usize,
                           waves: usize| {
        if waves <= 1 {
            load_norm_partial_w!(device, x_all, tile, 1);
        } else if waves == 2 {
            load_norm_partial_w!(device, x_all, tile, 2);
        } else if waves == 3 {
            load_norm_partial_w!(device, x_all, tile, 3);
        } else {
            load_full(device, x_all, tile);
        }
    };

    if TILE0_DYNAMIC && LAST_DYNAMIC {
        load_tile_waves(device, &mut x_all, 0, tile0_waves);
        R::for_each_middle_tile(|tile| load_full(device, &mut x_all, tile));
        load_tile_waves(device, &mut x_all, R::LAST_TILE, last_waves);
    } else if TILE0_DYNAMIC {
        load_tile_waves(device, &mut x_all, 0, tile0_waves);
        R::for_each_tail_tile(|tile| load_full(device, &mut x_all, tile));
    } else if LAST_DYNAMIC {
        R::for_each_prefix_tile(|tile| load_full(device, &mut x_all, tile));
        load_tile_waves(device, &mut x_all, R::LAST_TILE, last_waves);
    } else {
        load_full(device, &mut x_all, 0);
        R::for_each_tail_tile(|tile| load_full(device, &mut x_all, tile));
    }

    // All inputs are now in DM (`0.5..3 KiB/slice`), so launch the overlapped weight prefetch
    // before running the TU/VE normalization passes across all tiles.
    let prefetched = prefetch(device);

    let norm_tile =
        |device: &mut Device,
         tile: usize|
         -> DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> {
            let x_t = x_all.view().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                Wave8 % 4,
                TalkHidden % 64
            ]>(tile);
            let mean: DmTensor<f32, Chip, m![1], BlkNormReducedW, m![Wave8 % 4, 1 # 8]> =
            Squares::<BlkNormLanesW, TalkHidden, m![Wave8 % 4], m![TalkHidden / 64], EPSILON>::of(
                &mut device.main,
                x_t.clone(),
            )
            .vector_inter_slice_reduce::<BlkNormReducedW, m![Wave8 % 4]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
            // SAFETY: Every slice of a row holds the same all-reduced row mean square.
            let mean: DmTensor<f32, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, 1 # 8]> =
                unsafe { mean.reshape() };
            let inv_rms_vrf: VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, 1 # 8]> =
                Root::<m![Wave8 % 4], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
            Scale::<BlkNormLanesW>::of(&mut device.main, x_t, &inv_rms_vrf, w_vrf).commit()
        };

    let run_full = |device: &mut Device,
                    out_w: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    >,
                    tile: usize| {
        let y_dm = norm_tile(device, tile);
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out_w.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                TalkHidden / 64,
                Waves4,
                Wave8,
                TalkHidden % 64
            ]>(tile),
        );
    };

    macro_rules! store_norm_partial_w {
        ($device:expr, $out_w:expr, $tile:expr, $y_dm:expr, $w:literal) => {
            $y_dm
                .view()
                .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(
                    &mut $device.tdma,
                    $out_w
                        .view_mut()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkHidden / 64,
                            Waves4,
                            Wave8,
                            TalkHidden % 64
                        ]>($tile)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkHidden / 64,
                            Waves4 = $w #{!} 4,
                            Wave8,
                            TalkHidden % 64
                        ]>(0),
                );
        };
    }

    let run_tile_waves = |device: &mut Device,
                          out_w: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    >,
                          tile: usize,
                          waves: usize| {
        let y_dm = norm_tile(device, tile);
        if waves <= 1 {
            store_norm_partial_w!(device, out_w, tile, y_dm, 1);
        } else if waves == 2 {
            store_norm_partial_w!(device, out_w, tile, y_dm, 2);
        } else if waves == 3 {
            store_norm_partial_w!(device, out_w, tile, y_dm, 3);
        } else {
            y_dm.view().to_hbm_view(
                &mut device.tdma,
                out_w.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                    TalkHidden / 64,
                    Waves4,
                    Wave8,
                    TalkHidden % 64
                ]>(tile),
            );
        }
    };

    if TILE0_DYNAMIC && LAST_DYNAMIC {
        run_tile_waves(device, &mut out_w, 0, tile0_waves);
        R::for_each_middle_tile(|tile| {
            run_full(device, &mut out_w, tile);
        });
        run_tile_waves(device, &mut out_w, R::LAST_TILE, last_waves);
    } else if TILE0_DYNAMIC {
        run_tile_waves(device, &mut out_w, 0, tile0_waves);
        R::for_each_tail_tile(|tile| {
            run_full(device, &mut out_w, tile);
        });
    } else if LAST_DYNAMIC {
        R::for_each_prefix_tile(|tile| {
            run_full(device, &mut out_w, tile);
        });
        run_tile_waves(device, &mut out_w, R::LAST_TILE, last_waves);
    } else {
        run_full(device, &mut out_w, 0);
        R::for_each_tail_tile(|tile| {
            run_full(device, &mut out_w, tile);
        });
    }
    // SAFETY: `Waves4 * Wave8 == Tile32`.
    (unsafe { out_w.reshape() }, prefetched)
}

fn rms_norm_blk32_waves<N>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
    w_vrf: &VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]>,
    active_waves: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>, N) {
    rms_norm_blk32_impl::<TalkBatch32, true, false, N>(
        device,
        input,
        w_vrf,
        active_waves,
        Waves4::SIZE,
        prefetch,
    )
}

fn rms_norm_blk32_prefill<R: RowTiles32, N>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
    w_vrf: &VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]>,
    last_waves: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
    rms_norm_blk32_impl::<R, false, true, N>(
        device,
        input,
        w_vrf,
        Waves4::SIZE,
        last_waves,
        prefetch,
    )
}

fn rms_norm_blk32_mixed<R: MixedRowTiles32, N>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
    w_vrf: &VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]>,
    decode_waves: usize,
    last_pf_waves: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
    rms_norm_blk32_impl::<R, true, true, N>(
        device,
        input,
        w_vrf,
        decode_waves,
        last_pf_waves,
        prefetch,
    )
}

fn rms_norm_blk32_tile0_waves<R: RowTiles32>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
    active_waves: usize,
) -> HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>> {
    let w_dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![TalkHidden % 64]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![TalkHidden % 64 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 64 / 8], m![TalkHidden % 8]>()
        .to_vrf();
    // SAFETY: `Tile32 == Waves4 * Wave8`.
    let x_w: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64],
    > = unsafe { input.view().reshape() };
    let x_tile0 = x_w.tile::<m![{ Tiles32<R> }], 1, m![
        { Tiles32<R> } = 1 # ({ Tiles32<R> }),
        TalkHidden / 64,
        Waves4,
        Wave8,
        TalkHidden % 64
    ]>(0);
    let mut x_dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> =
        DmTensor::new();
    let mut out_w: HbmTensor<bf16, Chip, m![TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
        HbmTensor::new();
    macro_rules! load_x_t0 {
        ($w:literal) => {
            x_tile0
                .tile::<m![Waves4], $w, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    TalkHidden / 64,
                    Waves4 = $w # 4,
                    Wave8,
                    TalkHidden % 64
                ]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    x_dm.view_mut().slice_tile::<
                        m![Waves4],
                        $w,
                        m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64],
                    >(0),
                );
        };
    }
    if active_waves <= 1 {
        load_x_t0!(1);
    } else if active_waves == 2 {
        load_x_t0!(2);
    } else if active_waves == 3 {
        load_x_t0!(3);
    } else {
        x_tile0.to_dm_view(&mut device.tdma, x_dm.view_mut());
    }
    let mean: DmTensor<f32, Chip, m![1], BlkNormReducedW, m![Wave8 % 4, 1 # 8]> =
        Squares::<BlkNormLanesW, TalkHidden, m![Wave8 % 4], m![TalkHidden / 64], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_inter_slice_reduce::<BlkNormReducedW, m![Wave8 % 4]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mean: DmTensor<f32, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, 1 # 8]> =
        unsafe { mean.reshape() };
    let inv_rms_vrf: VrfTensor<f32, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, 1 # 8]> =
        Root::<m![Wave8 % 4], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    let y_dm: DmTensor<bf16, Chip, m![1], BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> =
        Scale::<BlkNormLanesW>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf).commit();
    macro_rules! store_y_t0 {
        ($w:literal) => {
            y_dm.view()
                .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    out_w.view_mut().tile::<
                        m![Waves4],
                        $w,
                        m![TalkHidden / 64, Waves4 = $w #{!} 4, Wave8, TalkHidden % 64],
                    >(0),
                );
        };
    }
    if active_waves <= 1 {
        store_y_t0!(1);
    } else if active_waves == 2 {
        store_y_t0!(2);
    } else if active_waves == 3 {
        store_y_t0!(3);
    } else {
        y_dm.view().to_hbm_view(&mut device.tdma, out_w.view_mut());
    }
    // SAFETY: `Tiles32<TalkBatch32> == 1`, `Waves4 * Wave8 == Tile32`.
    unsafe { out_w.reshape() }
}

// ============================================================================
// Fused DM HeadNorm + RoPE + Online-Softmax Chunked Attention (`m![1]`, 256 slices)
// ============================================================================

type AttnSlices32 = m![[TalkKvHeads, TalkBatch32] # 256];
type AttnSlicesW = m![TalkKvHeads, Waves4, Wave8];
type PrefillAttnSlices32 = m![[TalkKvHeads, PrefillQBatch32] # 256];

fn load_rope_vrf<S: M>(
    device: &mut Device,
    rope_dm: &DmTensor<bf16, Chip, m![1], S, m![HalfHead]>,
) -> VrfTensor<f32, Chip, m![1], S, m![HalfHead]> {
    device
        .sub
        .begin(rope_dm.view())
        .fetch::<m![HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf()
}

fn load_rope_vrf_tile<R: AxisName>(
    device: &mut Device,
    rope_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    b: usize,
) -> VrfTensor<f32, Chip, m![1], PrefillAttnSlices32, m![HalfHead]> {
    device
        .sub
        .begin(rope_all_dm.view().tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            HalfHead
        ]>(b))
        .fetch::<m![HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf()
}

fn hoist_pos_blocks<R: AxisName>(
    device: &mut Device,
    pos_blocks: &HbmTensorView<'_, i32, Chip, m![{ Tiles32<R> }, PrefillQBatch32]>,
) -> DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]> {
    let mut pos_all_dm: DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]> =
        DmTensor::new();
    #[unroll]
    for b in 0..RowTiles32Axis::<R>::SIZE {
        let p_b: DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![1 # 8]> = pos_blocks
            .tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                PrefillQBatch32
            ]>(b)
            .to_dm(&mut device.tdma);
        device
            .main
            .begin(p_b.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(pos_all_dm.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                1 # 8
            ]>(b));
    }
    pos_all_dm
}

fn extract_pos_tile<R: AxisName>(
    device: &mut Device,
    pos_all_dm: &DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    b: usize,
) -> DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![1 # 8]> {
    device
        .main
        .begin(pos_all_dm.view().tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            1 # 8
        ]>(b))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn head_norm_rope_dm<Outer: M, S: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, m![1], S, m![{ Outer }, Head]>,
    w_dm: &DmTensorView<'_, bf16, Chip, m![1], S, m![TalkLayers = 1 # 28, Head]>,
    cos_vrf: &VrfTensor<f32, Chip, m![1], S, m![HalfHead]>,
    sin_vrf: &VrfTensor<f32, Chip, m![1], S, m![HalfHead]>,
) -> DmTensor<bf16, Chip, m![1], S, m![{ Outer }, Head]> {
    type HeadNormLanes<O> = Lanes<
        m![{ O }, Head / 8],
        m![Head % 8],
        m![{ O }, Head / 4],
        m![Head % 4],
        m![{ O }, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, m![1], S, m![{ Outer }, 1 # 8]> =
        Squares::<HeadNormLanes<Outer>, Head, Outer, m![1], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, m![1], S, m![{ Outer }, 1 # 8]> =
        Root::<Outer, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();

    let w_vrf: VrfTensor<f32, Chip, m![1], S, m![Head]> = device
        .sub
        .begin(w_dm.clone())
        .fetch::<m![Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();

    let xn_dm: DmTensor<bf16, Chip, m![1], S, m![{ Outer }, Head]> =
        Scale::<HeadNormLanes<Outer>>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf)
            .commit();

    // SAFETY: `Head == TwoHalves * HalfHead` (`128 == 2 * 64`).
    let xn_halves: DmTensor<bf16, Chip, m![1], S, m![{ Outer }, TwoHalves, HalfHead]> =
        unsafe { xn_dm.reshape() };

    let hi_sin_dm: DmTensor<f32, Chip, m![1], S, m![{ Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(1),
        )
        .fetch::<m![{ Outer }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    let hi_sin_vrf: VrfTensor<f32, Chip, m![1], S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(hi_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let lo_sin_dm: DmTensor<f32, Chip, m![1], S, m![{ Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(0),
        )
        .fetch::<m![{ Outer }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    let lo_sin_vrf: VrfTensor<f32, Chip, m![1], S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(lo_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<bf16, Chip, m![1], S, m![{ Outer }, TwoHalves, HalfHead]> =
        DmTensor::new();
    device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(0),
        )
        .fetch::<m![{ Outer }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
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
        .fetch::<m![{ Outer }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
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

#[allow(clippy::too_many_arguments)]
fn attend_chunk<S: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, m![1], S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, m![1], S, m![KvChunk, Head]>,
    v_dm: DmTensor<bf16, Chip, m![1], S, m![KvChunk, Head]>,
    pos_dm: &DmTensor<i32, Chip, m![1], S, m![1 # 8]>,
    chunk_base_dm: &DmTensor<i32, Chip, m![1], S, m![1 # 8]>,
    offsets_dm: &DmTensor<i32, Chip, m![1], S, m![KvChunk]>,
    running_max: &mut DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
    running_sum: &mut DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
    acc: &mut DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) {
    use BitReq::{Ignore, One};

    let base_vrf: VrfTensor<i32, Chip, m![1], S, m![1 # 8]> = device
        .sub
        .begin(chunk_base_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let rel_pos_dm: DmTensor<i32, Chip, m![1], S, m![1 # 8]> = device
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
    let rel_pos_vrf: VrfTensor<i32, Chip, m![1], S, m![1 # 8]> = device
        .sub
        .begin(rel_pos_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chip, m![1], S, m![KvChunk]> = device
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
    let masked = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, m![1], S, m![KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(masked, MASKED_ATTN))
        .vector_widen_concat::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let mask_vrf: VrfTensor<f32, Chip, m![1], S, m![KvChunk]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .to_vrf();

    let k_trf: TrfTensor<
        bf16,
        Chip,
        m![1],
        S,
        m![KvChunk % 8],
        m![KvChunk / 8, Head / 16, Head % 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16]>()
        .collect::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16]>()
        .to_trf();

    let scores: DmTensor<f32, Chip, m![1], S, m![TalkGroups, KvChunk]> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![TalkGroups, Head / 16], m![Head % 16]>()
        .collect::<m![TalkGroups, Head / 16], m![Head % 16]>()
        .contract_outer::<m![TalkGroups, Head / 16, KvChunk / 8], m![Head % 16], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![TalkGroups, KvChunk / 8]>()
        .contract_lane::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();

    let c_max_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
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

    let old_max_vrf: VrfTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    let new_max_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(c_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &old_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_vrf: VrfTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(new_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let alpha_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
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
    let alpha_vrf: VrfTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let probs: DmTensor<bf16, Chip, m![1], S, m![TalkGroups, KvChunk]> = device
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

    let c_sum_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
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
    let scaled_sum: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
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
    let c_sum_vrf: VrfTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(c_sum_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(scaled_sum.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &c_sum_vrf)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(running_sum.view_mut());
    new_max_dm
        .view()
        .to_dm_view(&mut device.tdma, running_max.view_mut());

    let alpha_pad_vrf: VrfTensor<f32, Chip, m![1], S, m![TalkGroups # 8, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups # 8], m![1 # 8]>()
        .collect::<m![TalkGroups # 8], m![1 # 8]>()
        .to_vrf();
    let scaled_acc: DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]> =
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
        m![1],
        S,
        m![TalkGroups # 8],
        m![KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();

    let chunk_out: DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]> = device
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

    let chunk_out_vrf: VrfTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .sub
            .begin(chunk_out.view())
            .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .to_vrf();
    device
        .main
        .begin(scaled_acc.view())
        .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &chunk_out_vrf)
        .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit_view(acc.view_mut());
}

fn finalize_attend_dm<S: M>(
    device: &mut Device,
    running_sum: &DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
    acc: &DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) -> DmTensor<bf16, Chip, m![1], S, m![TalkGroups, Head]> {
    let mass_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = device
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
    let mass_vrf: VrfTensor<f32, Chip, m![1], S, m![TalkGroups # 8, 1 # 8]> = device
        .sub
        .begin(mass_dm.view())
        .fetch::<m![TalkGroups # 8], m![1 # 8]>()
        .collect::<m![TalkGroups # 8], m![1 # 8]>()
        .to_vrf();

    let normed_f32: DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]> =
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

fn finalize_attend_waves(
    device: &mut Device,
    running_sum: &DmTensor<f32, Chip, m![1], AttnSlices32, m![TalkGroups, 1 # 8]>,
    acc: &DmTensor<f32, Chip, m![1], AttnSlices32, m![Head / 32, TalkGroups # 8, Head % 32]>,
    active_waves: usize,
) -> HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkQueries>> {
    let out_dm = finalize_attend_dm(device, running_sum, acc);
    // SAFETY: `Head == TwoHalves * HalfHead`, `TalkBatch32 == Waves4 * Wave8`.
    let out_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![TalkGroups, TwoHalves, HalfHead]> =
        unsafe { out_dm.reshape() };
    let mut out_blk: HbmTensor<
        bf16,
        Chip,
        m![TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    > = HbmTensor::new();
    macro_rules! store_dec_attn_w {
        ($w:literal) => {
            out_w
                .view()
                .slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    out_blk.view_mut().tile::<
                        m![Waves4],
                        $w,
                        m![TalkKvHeads, TalkGroups, TwoHalves, Waves4 = $w #{!} 4, Wave8, HalfHead],
                    >(0),
                );
        };
    }
    if active_waves <= 1 {
        store_dec_attn_w!(1);
    } else if active_waves == 2 {
        store_dec_attn_w!(2);
    } else if active_waves == 3 {
        store_dec_attn_w!(3);
    } else {
        out_w
            .view()
            .to_hbm_view(&mut device.tdma, out_blk.view_mut());
    }
    // SAFETY: `Tiles32<TalkBatch32> == 1`, `TalkKvHeads * TalkGroups * TwoHalves == TalkQueries / 64`, `Waves4 * Wave8 == Tile32`.
    unsafe { out_blk.reshape() }
}

struct HoistedAttnConsts<S: M> {
    offsets_dm: DmTensor<i32, Chip, m![1], S, m![KvChunk]>,
    init_max_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
    init_sum_dm: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
    init_acc_dm: DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

impl<S: M> HoistedAttnConsts<S> {
    fn load(model: &FastTalkerPe4, device: &mut Device) -> Self {
        Self {
            offsets_dm: model.chunk_offsets.to_dm(&mut device.tdma),
            init_max_dm: model.init_max.to_dm(&mut device.tdma),
            init_sum_dm: model.init_sum.to_dm(&mut device.tdma),
            init_acc_dm: model.init_acc.to_dm(&mut device.tdma),
        }
    }

    fn init_state(
        &self,
        device: &mut Device,
        pos_dm: &DmTensor<i32, Chip, m![1], S, m![1 # 8]>,
    ) -> (
        DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
        DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]>,
        DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]>,
        DmTensor<i32, Chip, m![1], S, m![1 # 8]>,
    ) {
        let chunk_base_dm: DmTensor<i32, Chip, m![1], S, m![1 # 8]> = device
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
        let mut r_max: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = DmTensor::new();
        self.init_max_dm
            .view()
            .to_dm_view(&mut device.tdma, r_max.view_mut());
        let mut r_sum: DmTensor<f32, Chip, m![1], S, m![TalkGroups, 1 # 8]> = DmTensor::new();
        self.init_sum_dm
            .view()
            .to_dm_view(&mut device.tdma, r_sum.view_mut());
        let mut acc: DmTensor<f32, Chip, m![1], S, m![Head / 32, TalkGroups # 8, Head % 32]> =
            DmTensor::new();
        self.init_acc_dm
            .view()
            .to_dm_view(&mut device.tdma, acc.view_mut());
        (r_max, r_sum, acc, chunk_base_dm)
    }
}

fn step_chunk_base_in_place<S: M>(
    device: &mut Device,
    chunk_base_dm: &mut DmTensor<i32, Chip, m![1], S, m![1 # 8]>,
) {
    let next: DmTensor<i32, Chip, m![1], S, m![1 # 8]> = device
        .main
        .begin(chunk_base_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, KvChunk::SIZE as i32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    next.view()
        .to_dm_view(&mut device.tdma, chunk_base_dm.view_mut());
}

/// Device-side zero-initializer for one layer's 4-PE KV tensor.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct ZeroTalkKvPe4Layer;

impl<E>
    Module<
        &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
        E,
        &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    > for ZeroTalkKvPe4Layer
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
        zero_chunk: &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
    ) {
        let z_dm: DmTensor<bf16, Chip, m![1], AttnSlices32, m![KvChunk, Head]> =
            zero_chunk.to_dm(&mut device.tdma);
        for c in 0..MaxKvChunks::SIZE {
            z_dm.view().to_hbm_view(
                &mut device.tdma,
                kv.view_mut().tile::<m![MaxKvChunks], 1, m![
                    TalkKvHeads,
                    TalkBatch32,
                    MaxKvChunks = 1 #{!} 36,
                    KvChunk,
                    Head
                ]>(c),
            );
        }
    }
}

// ============================================================================
// Single-Launch 28-Layer Decode (`B <= 32`, Dynamic 8-Row Waves)
// ============================================================================

/// Wave-sliced KV scatter byte offsets prepared once before the 28-layer loop, eliminating
/// `27..54` redundant per-layer HBM `idx` copies when `active_waves < 4`.
struct PreparedKvOffsets<'a, B: AxisName> {
    idx1: HbmTensor<i32, Chip, m![TalkKvHeads, Waves4 = 1, Wave8]>,
    idx2: HbmTensor<i32, Chip, m![TalkKvHeads, Waves4 = 2, Wave8]>,
    idx3: HbmTensor<i32, Chip, m![TalkKvHeads, Waves4 = 3, Wave8]>,
    full: &'a HbmTensor<i32, Chip, m![TalkKvHeads, B]>,
}

impl<'a, B: AxisName> PreparedKvOffsets<'a, B> {
    fn prepare(
        device: &mut Device,
        kv_write_offsets: &'a HbmTensor<i32, Chip, m![TalkKvHeads, B]>,
        active_waves: usize,
    ) -> Self {
        let mut idx1: HbmTensor<i32, Chip, m![TalkKvHeads, Waves4 = 1, Wave8]> = HbmTensor::new();
        let mut idx2: HbmTensor<i32, Chip, m![TalkKvHeads, Waves4 = 2, Wave8]> = HbmTensor::new();
        let mut idx3: HbmTensor<i32, Chip, m![TalkKvHeads, Waves4 = 3, Wave8]> = HbmTensor::new();
        let off_w: HbmTensorView<'_, i32, Chip, m![TalkKvHeads, Waves4, Wave8]> =
            unsafe { kv_write_offsets.view().reshape() };
        if active_waves <= 1 {
            off_w
                .tile::<m![Waves4], 1, m![TalkKvHeads, Waves4 = 1 # 4, Wave8]>(0)
                .to_hbm_view(&mut device.tdma, idx1.view_mut());
        } else if active_waves == 2 {
            off_w
                .tile::<m![Waves4], 2, m![TalkKvHeads, Waves4 = 2 # 4, Wave8]>(0)
                .to_hbm_view(&mut device.tdma, idx2.view_mut());
        } else if active_waves == 3 {
            off_w
                .tile::<m![Waves4], 3, m![TalkKvHeads, Waves4 = 3 # 4, Wave8]>(0)
                .to_hbm_view(&mut device.tdma, idx3.view_mut());
        }
        Self {
            idx1,
            idx2,
            idx3,
            full: kv_write_offsets,
        }
    }
}

fn scatter_kv_pair_prepared<B: AxisName>(
    device: &mut Device,
    k_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    v_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    k_dm: DmTensorView<'_, bf16, Chip, m![1], m![[TalkKvHeads, B] # 256], m![Head]>,
    v_dm: DmTensorView<'_, bf16, Chip, m![1], m![[TalkKvHeads, B] # 256], m![Head]>,
    prepared: &PreparedKvOffsets<'_, B>,
    active_waves: usize,
) {
    let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots32, Head]> =
        unsafe { k_layer.view_mut().reshape() };
    let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots32, Head]> =
        unsafe { v_layer.view_mut().reshape() };
    macro_rules! scatter_pair_w {
        ($w:literal, $idx:expr) => {{
            let k_w: DmTensorView<'_, bf16, Chip, m![1], AttnSlicesW, m![Head]> =
                unsafe { k_dm.reshape() };
            let v_w: DmTensorView<'_, bf16, Chip, m![1], AttnSlicesW, m![Head]> =
                unsafe { v_dm.reshape() };
            k_flat
                .scatter::<m![TalkKvSlots32], m![Head]>()
                .by_byte_offsets($idx.view())
                .from_dm_view(
                    &mut device.tdma,
                    k_w.slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0),
                );
            v_flat
                .scatter::<m![TalkKvSlots32], m![Head]>()
                .by_byte_offsets($idx.view())
                .from_dm_view(
                    &mut device.tdma,
                    v_w.slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0),
                );
        }};
    }
    if active_waves <= 1 {
        scatter_pair_w!(1, prepared.idx1);
    } else if active_waves == 2 {
        scatter_pair_w!(2, prepared.idx2);
    } else if active_waves == 3 {
        scatter_pair_w!(3, prepared.idx3);
    } else {
        k_flat
            .scatter::<m![TalkKvSlots32], m![Head]>()
            .by_byte_offsets(prepared.full.view())
            .from_dm_view(&mut device.tdma, k_dm);
        v_flat
            .scatter::<m![TalkKvSlots32], m![Head]>()
            .by_byte_offsets(prepared.full.view())
            .from_dm_view(&mut device.tdma, v_dm);
    }
}

fn load_q_tile_waves<R: AxisName, S: M>(
    device: &mut Device,
    qkv_q: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head],
    >,
    tile: usize,
    active_waves: usize,
) -> DmTensor<bf16, Chip, m![1], S, m![TalkGroups, Head]> {
    let q_tile = qkv_q
        .tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvHalves,
            TalkKvHeads,
            TalkGroups,
            Waves4,
            Wave8,
            Head
        ]>(tile)
        .tile::<m![QkvHalves], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvHalves = 1 # 2,
            TalkKvHeads,
            TalkGroups,
            Waves4,
            Wave8,
            Head
        ]>(0);
    let mut q_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![TalkGroups, Head]> = DmTensor::new();
    macro_rules! load_q_w {
        ($w:literal) => {
            q_tile
                .tile::<m![Waves4], $w, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    QkvHalves = 1 # 2,
                    TalkKvHeads,
                    TalkGroups,
                    Waves4 = $w # 4,
                    Wave8,
                    Head
                ]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    q_w.view_mut()
                        .slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w #{!} 4, Wave8]>(
                            0,
                        ),
                );
        };
    }
    if active_waves <= 1 {
        load_q_w!(1);
    } else if active_waves == 2 {
        load_q_w!(2);
    } else if active_waves == 3 {
        load_q_w!(3);
    } else {
        q_tile.to_dm_view(&mut device.tdma, q_w.view_mut());
    }
    // SAFETY: `AttnSlicesW == [TalkKvHeads, Waves4, Wave8]` (`256` slices).
    unsafe { q_w.reshape() }
}

fn load_kv_tile_waves<R: AxisName, S: M>(
    device: &mut Device,
    qkv_kv: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head],
    >,
    tile: usize,
    quarter: usize,
    active_waves: usize,
) -> DmTensor<bf16, Chip, m![1], S, m![Head]> {
    let kv_tile = qkv_kv
        .tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvQuarters,
            TalkKvHeads,
            Waves4,
            Wave8,
            Head
        ]>(tile)
        .tile::<m![QkvQuarters], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvQuarters = 1 # 4,
            TalkKvHeads,
            Waves4,
            Wave8,
            Head
        ]>(quarter);
    let mut kv_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![Head]> = DmTensor::new();
    macro_rules! load_kv_w {
        ($w:literal) => {
            kv_tile
                .tile::<m![Waves4], $w, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    QkvQuarters = 1 # 4,
                    TalkKvHeads,
                    Waves4 = $w # 4,
                    Wave8,
                    Head
                ]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    kv_w.view_mut()
                        .slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w #{!} 4, Wave8]>(
                            0,
                        ),
                );
        };
    }
    if active_waves <= 1 {
        load_kv_w!(1);
    } else if active_waves == 2 {
        load_kv_w!(2);
    } else if active_waves == 3 {
        load_kv_w!(3);
    } else {
        kv_tile.to_dm_view(&mut device.tdma, kv_w.view_mut());
    }
    // SAFETY: `AttnSlicesW == [TalkKvHeads, Waves4, Wave8]` (`256` slices).
    unsafe { kv_w.reshape() }
}

fn store_attn_tile_waves<R: AxisName>(
    device: &mut Device,
    out_dm: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![TalkGroups, Head]>,
    attn_all: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    >,
    tile: usize,
    active_waves: usize,
) {
    // SAFETY: `PrefillQBatch32 == Waves4 * Wave8`, `Head == TwoHalves * HalfHead`.
    let out_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![TalkGroups, TwoHalves, HalfHead]> =
        unsafe { out_dm.reshape() };
    macro_rules! store_tile_w {
        ($w:literal) => {
            out_w
                .view()
                .slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    attn_all
                        .view_mut()
                        .tile::<m![{ Tiles32<R> }], 1, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkKvHeads,
                            TalkGroups,
                            TwoHalves,
                            Waves4,
                            Wave8,
                            HalfHead
                        ]>(tile)
                        .tile::<m![Waves4], $w, m![
                            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                            TalkKvHeads,
                            TalkGroups,
                            TwoHalves,
                            Waves4 = $w #{!} 4,
                            Wave8,
                            HalfHead
                        ]>(0),
                );
        };
    }
    if active_waves <= 1 {
        store_tile_w!(1);
    } else if active_waves == 2 {
        store_tile_w!(2);
    } else if active_waves == 3 {
        store_tile_w!(3);
    } else {
        out_w.view().to_hbm_view(
            &mut device.tdma,
            attn_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                TalkKvHeads,
                TalkGroups,
                TwoHalves,
                Waves4,
                Wave8,
                HalfHead
            ]>(tile),
        );
    }
}

fn load_decode_kv_chunk_waves(
    device: &mut Device,
    kv_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    chunk: usize,
    active_waves: usize,
) -> DmTensor<bf16, Chip, m![1], AttnSlices32, m![KvChunk, Head]> {
    let kv_w: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkKvHeads, Waves4, Wave8, MaxKvChunks, KvChunk, Head],
    > = unsafe { kv_layer.view().reshape() };
    let mut dst_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![KvChunk, Head]> = DmTensor::new();
    if active_waves <= 1 {
        kv_w.tile::<m![Waves4], 1, m![TalkKvHeads, Waves4 = 1 # 4, Wave8, MaxKvChunks, KvChunk, Head]>(
            0,
        )
        .tile::<
            m![MaxKvChunks],
            1,
            m![TalkKvHeads, Waves4 = 1 # 4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head],
        >(chunk)
        .to_dm_view(
            &mut device.tdma,
            dst_w
                .view_mut()
                .slice_tile::<m![Waves4], 1, m![TalkKvHeads, Waves4 = 1 #{!} 4, Wave8]>(0),
        );
    } else if active_waves <= 2 {
        kv_w.tile::<m![Waves4], 2, m![TalkKvHeads, Waves4 = 2 # 4, Wave8, MaxKvChunks, KvChunk, Head]>(
            0,
        )
        .tile::<
            m![MaxKvChunks],
            1,
            m![TalkKvHeads, Waves4 = 2 # 4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head],
        >(chunk)
        .to_dm_view(
            &mut device.tdma,
            dst_w
                .view_mut()
                .slice_tile::<m![Waves4], 2, m![TalkKvHeads, Waves4 = 2 #{!} 4, Wave8]>(0),
        );
    } else if active_waves <= 3 {
        kv_w.tile::<m![Waves4], 3, m![TalkKvHeads, Waves4 = 3 # 4, Wave8, MaxKvChunks, KvChunk, Head]>(
            0,
        )
        .tile::<
            m![MaxKvChunks],
            1,
            m![TalkKvHeads, Waves4 = 3 # 4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head],
        >(chunk)
        .to_dm_view(
            &mut device.tdma,
            dst_w
                .view_mut()
                .slice_tile::<m![Waves4], 3, m![TalkKvHeads, Waves4 = 3 #{!} 4, Wave8]>(0),
        );
    } else {
        kv_w.tile::<
            m![MaxKvChunks],
            1,
            m![TalkKvHeads, Waves4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head],
        >(chunk)
        .to_dm_view(&mut device.tdma, dst_w.view_mut());
    }
    // SAFETY: `Waves4 * Wave8 == TalkBatch32`.
    unsafe { dst_w.reshape() }
}

#[derive(DeviceSend)]
pub struct FastTalkerPe4DecodeLaunch<'a> {
    pub model: &'a FastTalkerPe4,
}

impl<X> !Op<X> for FastTalkerPe4DecodeLaunch<'_> {}

#[allow(clippy::too_many_arguments)]
fn run_decode_layer<const DMA_BOUND: bool, N>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    l: usize,
    h: HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>,
    qkv_w: QkvWeightDm32<TalkHidden, TalkQkv>,
    cos_dm: &DmTensor<bf16, Chip, m![1], AttnSlices32, m![HalfHead]>,
    sin_dm: &DmTensor<bf16, Chip, m![1], AttnSlices32, m![HalfHead]>,
    pos_dm: &DmTensor<i32, Chip, m![1], AttnSlices32, m![1 # 8]>,
    consts: &HoistedAttnConsts<AttnSlices32>,
    norms: &HoistedNorms<AttnSlices32>,
    kv_offsets: &PreparedKvOffsets<'_, TalkBatch32>,
    active_chunks: usize,
    active_waves: usize,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<TalkBatch32, TalkHidden>>, N) {
    let layer = &model.layers[l];
    let in_w_vrf = load_blk_norm_vrf_layer(device, &norms.in_norm_all_dm, l);
    let (normed, o_w0) = rms_norm_blk32_waves(device, &h, &in_w_vrf, active_waves, |d| {
        layer.o_proj.stage_weight0(d)
    });
    drop(in_w_vrf);
    let (qkv, o_w1) = layer
        .qkv_proj
        .run_staged_waves(device, qkv_w, &normed, active_waves, |d| {
            layer.o_proj.stage_weight1(d)
        });

    // SAFETY: `Blk128<TalkBatch32, TalkQkv> == [1, 32, 32, 128]`, `Tile32 == Waves4 * Wave8`.
    let qkv_q: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<TalkBatch32> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head],
    > = unsafe { qkv.view().reshape() };
    let qkv_kv: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<TalkBatch32> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head],
    > = unsafe { qkv.view().reshape() };

    let q_w_dm = norms.q_view(l);
    let k_w_dm = norms.k_view(l);
    let cos_vrf = load_rope_vrf(device, cos_dm);
    let sin_vrf = load_rope_vrf(device, sin_dm);

    let q_in = load_q_tile_waves::<TalkBatch32, AttnSlices32>(device, &qkv_q, 0, active_waves);
    let q_dm = head_norm_rope_dm::<m![TalkGroups], AttnSlices32>(
        device, q_in, &q_w_dm, &cos_vrf, &sin_vrf,
    );

    let k_1d = load_kv_tile_waves::<TalkBatch32, AttnSlices32>(device, &qkv_kv, 0, 2, active_waves);
    let k_in: DmTensor<bf16, Chip, m![1], AttnSlices32, m![1, Head]> = unsafe { k_1d.reshape() };
    let k_dm = head_norm_rope_dm::<m![1], AttnSlices32>(device, k_in, &k_w_dm, &cos_vrf, &sin_vrf);
    drop(cos_vrf);
    drop(sin_vrf);

    let v_dm_1d =
        load_kv_tile_waves::<TalkBatch32, AttnSlices32>(device, &qkv_kv, 0, 3, active_waves);

    let k_dm_1d: DmTensorView<'_, bf16, Chip, m![1], AttnSlices32, m![Head]> =
        unsafe { k_dm.view().reshape() };
    scatter_kv_pair_prepared::<TalkBatch32>(
        device,
        &mut kv.k[l],
        &mut kv.v[l],
        k_dm_1d,
        v_dm_1d.view(),
        kv_offsets,
        active_waves,
    );

    let (mut r_max, mut r_sum, mut acc, mut chunk_base_dm) = consts.init_state(device, pos_dm);
    let last_c = active_chunks - 1;
    for c in 0..last_c {
        let k_chunk = load_decode_kv_chunk_waves(device, &kv.k[l], c, active_waves);
        let v_chunk = load_decode_kv_chunk_waves(device, &kv.v[l], c, active_waves);
        attend_chunk(
            device,
            &q_dm,
            k_chunk,
            v_chunk,
            pos_dm,
            &chunk_base_dm,
            &consts.offsets_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        step_chunk_base_in_place(device, &mut chunk_base_dm);
    }
    let k_last = load_decode_kv_chunk_waves(device, &kv.k[l], last_c, active_waves);
    let v_last = load_decode_kv_chunk_waves(device, &kv.v[l], last_c, active_waves);

    if const { DMA_BOUND } {
        // `B <= 16` (1-2 waves): DMA-bound regime — overlap `g0_w` with last attend chunk,
        // `g1_w` with `o_proj`, `g2_w` with `post_attention_layernorm`, `down_w0/w1` with `gate_up`.
        let g0_w = layer.gate_up[0].stage_weight(device);
        attend_chunk(
            device,
            &q_dm,
            k_last,
            v_last,
            pos_dm,
            &chunk_base_dm,
            &consts.offsets_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        let attn_out = finalize_attend_waves(device, &r_sum, &acc, active_waves);

        let (h_mid, g1_w) = layer.o_proj.run_two_staged_single_waves(
            device,
            o_w0,
            o_w1,
            &attn_out,
            &h,
            active_waves,
            |d| layer.gate_up[1].stage_weight(d),
        );
        let post_w_vrf = load_blk_norm_vrf_layer(device, &norms.post_norm_all_dm, l);
        let (normed2, g2_w) =
            rms_norm_blk32_waves(device, &h_mid, &post_w_vrf, active_waves, |d| {
                layer.gate_up[2].stage_weight(d)
            });
        drop(post_w_vrf);
        let (act, down_w0, down_w1) = SingleDenseSwiGlu::run_three_staged_waves(
            device,
            g0_w,
            g1_w,
            g2_w,
            &normed2,
            active_waves,
            |d| layer.down_proj.stage_weight0(d),
            |d| layer.down_proj.stage_weight1(d),
        );
        layer.down_proj.run_two_staged_single_waves(
            device,
            down_w0,
            down_w1,
            &act,
            &h_mid,
            active_waves,
            prefetch_next,
        )
    } else {
        // `B > 16` (3-4 waves): TU-balanced regime — keep 1 weight DMA per `gate_up` third and
        // per `down_proj` half so large-wave TU is never exposed, while still overlapping `o_w0`
        // in `input_layernorm` and `g0_w` across both halves of `o_proj`.
        attend_chunk(
            device,
            &q_dm,
            k_last,
            v_last,
            pos_dm,
            &chunk_base_dm,
            &consts.offsets_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        let attn_out = finalize_attend_waves(device, &r_sum, &acc, active_waves);

        let (h_mid, g0_w) = layer.o_proj.run_two_staged_single_waves(
            device,
            o_w0,
            o_w1,
            &attn_out,
            &h,
            active_waves,
            |d| layer.gate_up[0].stage_weight(d),
        );
        let post_w_vrf = load_blk_norm_vrf_layer(device, &norms.post_norm_all_dm, l);
        let (normed2, ()) = rms_norm_blk32_waves(device, &h_mid, &post_w_vrf, active_waves, |_| ());
        drop(post_w_vrf);
        let (act, down_w0) = SingleDenseSwiGlu::run_three_thirds_waves(
            &layer.gate_up,
            device,
            g0_w,
            &normed2,
            active_waves,
            |d| layer.down_proj.stage_weight0(d),
        );
        layer.down_proj.run_one_staged_single_waves(
            device,
            down_w0,
            &act,
            &h_mid,
            active_waves,
            prefetch_next,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_decode_all<const DMA_BOUND: bool>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    input: &HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
    cos_dm: &DmTensor<bf16, Chip, m![1], AttnSlices32, m![HalfHead]>,
    sin_dm: &DmTensor<bf16, Chip, m![1], AttnSlices32, m![HalfHead]>,
    pos_dm: &DmTensor<i32, Chip, m![1], AttnSlices32, m![1 # 8]>,
    consts: &HoistedAttnConsts<AttnSlices32>,
    norms: &HoistedNorms<AttnSlices32>,
    kv_offsets: &PreparedKvOffsets<'_, TalkBatch32>,
    active_chunks: usize,
    active_waves: usize,
) -> (
    HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
    HbmTensor<bf16, Chip, m![TalkBatch32, TalkedPad]>,
) {
    let mut h = rowmajor_to_blk32_waves(device, input, active_waves);
    let mut qkv_w = model.layers[0].qkv_proj.stage_weight(device);

    for l in 0..TalkLayers::SIZE - 1 {
        let (h_next, next_qkv_w) = run_decode_layer::<DMA_BOUND, _>(
            model,
            device,
            kv,
            l,
            h,
            qkv_w,
            cos_dm,
            sin_dm,
            pos_dm,
            consts,
            norms,
            kv_offsets,
            active_chunks,
            active_waves,
            |d| model.layers[l + 1].qkv_proj.stage_weight(d),
        );
        h = h_next;
        qkv_w = next_qkv_w;
    }
    let (h_last, codec_w) = run_decode_layer::<DMA_BOUND, _>(
        model,
        device,
        kv,
        TalkLayers::SIZE - 1,
        h,
        qkv_w,
        cos_dm,
        sin_dm,
        pos_dm,
        consts,
        norms,
        kv_offsets,
        active_chunks,
        active_waves,
        |d| model.codec_head.stage_weight(d),
    );

    let final_w_vrf = load_blk_norm_vrf_hbm(device, &model.norm);
    let (h_norm_blk, ()) =
        rms_norm_blk32_waves(device, &h_last, &final_w_vrf, active_waves, |_| ());
    drop(final_w_vrf);
    let logits = model
        .codec_head
        .run_staged_waves(device, codec_w, &h_norm_blk, active_waves);
    let h_norm = blk64_to_rowmajor_hidden_waves(device, &h_norm_blk, active_waves);
    (h_norm, logits)
}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKvPe4,
    > for FastTalkerPe4DecodeLaunch<'_>
{
    type Output = (
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkedPad]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKvPe4,
        (input, positions, rope_offsets, kv_write_offsets, active_chunks_t, active_waves_t): (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let cos_rows: HbmTensor<bf16, Chip, m![TalkBatch32, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_cos, rope_offsets),
        );
        let sin_rows: HbmTensor<bf16, Chip, m![TalkBatch32, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_sin, rope_offsets),
        );
        let cos_dm: DmTensor<bf16, Chip, m![1], AttnSlices32, m![HalfHead]> =
            cos_rows.to_dm(&mut device.tdma);
        let sin_dm: DmTensor<bf16, Chip, m![1], AttnSlices32, m![HalfHead]> =
            sin_rows.to_dm(&mut device.tdma);
        let pos_dm: DmTensor<i32, Chip, m![1], AttnSlices32, m![1 # 8]> =
            positions.to_dm(&mut device.tdma);
        let consts = HoistedAttnConsts::<AttnSlices32>::load(self.model, device);
        let norms = HoistedNorms::<AttnSlices32>::load(self.model, device);
        let active_chunks = active_chunks_t.extent::<m![MaxKvChunks]>();
        let active_waves = active_waves_t.extent::<m![5]>();
        let kv_offsets = PreparedKvOffsets::prepare(device, kv_write_offsets, active_waves);

        if active_waves <= 3 {
            run_decode_all::<true>(
                self.model,
                device,
                kv,
                input,
                &cos_dm,
                &sin_dm,
                &pos_dm,
                &consts,
                &norms,
                &kv_offsets,
                active_chunks,
                active_waves,
            )
        } else {
            run_decode_all::<false>(
                self.model,
                device,
                kv,
                input,
                &cos_dm,
                &sin_dm,
                &pos_dm,
                &consts,
                &norms,
                &kv_offsets,
                active_chunks,
                active_waves,
            )
        }
    }
}

// ============================================================================
// Generic Multi-Block Single-Launch 28-Layer Prefill (`R = 32..=192`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn attend_prefill_slot(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    q_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![TalkGroups, Head]>,
    pos_dm: &DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![1 # 8]>,
    consts: &HoistedAttnConsts<PrefillAttnSlices32>,
    slot: usize,
    active_chunks: usize,
) -> DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![TalkGroups, Head]> {
    let k_slot = k_layer.view().tile::<m![TalkBatch32], 1, m![
        TalkKvHeads,
        TalkBatch32 = 1 # 32,
        MaxKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let v_slot = v_layer.view().tile::<m![TalkBatch32], 1, m![
        TalkKvHeads,
        TalkBatch32 = 1 # 32,
        MaxKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let (mut r_max, mut r_sum, mut acc, mut base) = consts.init_state(device, pos_dm);
    for c in 0..active_chunks {
        let k_chunk: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![KvChunk, Head]> = k_slot
            .tile::<m![MaxKvChunks], 1, m![
                TalkKvHeads,
                TalkBatch32 = 1 # 32,
                MaxKvChunks = 1 # 36,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut device.tdma);
        let v_chunk: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![KvChunk, Head]> = v_slot
            .tile::<m![MaxKvChunks], 1, m![
                TalkKvHeads,
                TalkBatch32 = 1 # 32,
                MaxKvChunks = 1 # 36,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut device.tdma);
        attend_chunk(
            device,
            q_dm,
            k_chunk,
            v_chunk,
            pos_dm,
            &base,
            &consts.offsets_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        step_chunk_base_in_place(device, &mut base);
    }
    finalize_attend_dm(device, &r_sum, &acc)
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_attn_tile_full<R: AxisName>(
    device: &mut Device,
    k_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    v_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    qkv_q: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head],
    >,
    qkv_kv: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head],
    >,
    q_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![TalkLayers = 1 # 28, Head],
    >,
    k_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![TalkLayers = 1 # 28, Head],
    >,
    cos_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    sin_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pos_all_dm: &DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    consts: &HoistedAttnConsts<PrefillAttnSlices32>,
    kv_write: &HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>,
    slot: usize,
    active_chunks: usize,
    tile: usize,
    attn_all: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    >,
) {
    let cos_vrf = load_rope_vrf_tile(device, cos_all_dm, tile);
    let sin_vrf = load_rope_vrf_tile(device, sin_all_dm, tile);
    let q_in_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![TalkGroups, Head]> = qkv_q
        .tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvHalves,
            TalkKvHeads,
            TalkGroups,
            Waves4,
            Wave8,
            Head
        ]>(tile)
        .tile::<m![QkvHalves], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvHalves = 1 # 2,
            TalkKvHeads,
            TalkGroups,
            Waves4,
            Wave8,
            Head
        ]>(0)
        .to_dm(&mut device.tdma);
    let q_in: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![TalkGroups, Head]> =
        unsafe { q_in_w.reshape() };
    let q_dm = head_norm_rope_dm::<m![TalkGroups], PrefillAttnSlices32>(
        device, q_in, q_w_dm, &cos_vrf, &sin_vrf,
    );

    let k_1d_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![Head]> = qkv_kv
        .tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvQuarters,
            TalkKvHeads,
            Waves4,
            Wave8,
            Head
        ]>(tile)
        .tile::<m![QkvQuarters], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvQuarters = 1 # 4,
            TalkKvHeads,
            Waves4,
            Wave8,
            Head
        ]>(2)
        .to_dm(&mut device.tdma);
    let k_in: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![1, Head]> =
        unsafe { k_1d_w.reshape() };
    let k_dm =
        head_norm_rope_dm::<m![1], PrefillAttnSlices32>(device, k_in, k_w_dm, &cos_vrf, &sin_vrf);
    drop(cos_vrf);
    drop(sin_vrf);

    let v_dm_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![Head]> = qkv_kv
        .tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvQuarters,
            TalkKvHeads,
            Waves4,
            Wave8,
            Head
        ]>(tile)
        .tile::<m![QkvQuarters], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            QkvQuarters = 1 # 4,
            TalkKvHeads,
            Waves4,
            Wave8,
            Head
        ]>(3)
        .to_dm(&mut device.tdma);
    let v_dm_1d: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![Head]> =
        unsafe { v_dm_w.reshape() };

    {
        let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots32, Head]> =
            unsafe { k_layer.view_mut().reshape() };
        let k_dm_1d: DmTensorView<'_, bf16, Chip, m![1], PrefillAttnSlices32, m![Head]> =
            unsafe { k_dm.view().reshape() };
        k_flat
            .scatter::<m![TalkKvSlots32], m![Head]>()
            .by_byte_offsets(kv_write.view())
            .from_dm_view(&mut device.tdma, k_dm_1d);
    }
    {
        let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvSlots32, Head]> =
            unsafe { v_layer.view_mut().reshape() };
        v_flat
            .scatter::<m![TalkKvSlots32], m![Head]>()
            .by_byte_offsets(kv_write.view())
            .from_dm_view(&mut device.tdma, v_dm_1d.view());
    }

    let pos_dm = extract_pos_tile(device, pos_all_dm, tile);
    let out_dm = attend_prefill_slot(
        device,
        k_layer,
        v_layer,
        &q_dm,
        &pos_dm,
        consts,
        slot,
        active_chunks,
    );
    let out_w: DmTensor<bf16, Chip, m![1], AttnSlicesW, m![TalkGroups, TwoHalves, HalfHead]> =
        unsafe { out_dm.reshape() };
    out_w.view().to_hbm_view(
        &mut device.tdma,
        attn_all.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
            TalkKvHeads,
            TalkGroups,
            TwoHalves,
            Waves4,
            Wave8,
            HalfHead
        ]>(tile),
    );
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_attn_tile_waves<R: AxisName>(
    device: &mut Device,
    k_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    v_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    qkv_q: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head],
    >,
    qkv_kv: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head],
    >,
    q_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![TalkLayers = 1 # 28, Head],
    >,
    k_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![TalkLayers = 1 # 28, Head],
    >,
    cos_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    sin_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pos_all_dm: &DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    consts: &HoistedAttnConsts<PrefillAttnSlices32>,
    kv_offsets: &PreparedKvOffsets<'_, PrefillQBatch32>,
    slot: usize,
    active_chunks: usize,
    tile: usize,
    active_waves: usize,
    attn_all: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    >,
) {
    let cos_vrf = load_rope_vrf_tile(device, cos_all_dm, tile);
    let sin_vrf = load_rope_vrf_tile(device, sin_all_dm, tile);
    let q_in = load_q_tile_waves::<R, PrefillAttnSlices32>(device, qkv_q, tile, active_waves);
    let q_dm = head_norm_rope_dm::<m![TalkGroups], PrefillAttnSlices32>(
        device, q_in, q_w_dm, &cos_vrf, &sin_vrf,
    );

    let k_1d = load_kv_tile_waves::<R, PrefillAttnSlices32>(device, qkv_kv, tile, 2, active_waves);
    let k_in: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![1, Head]> =
        unsafe { k_1d.reshape() };
    let k_dm =
        head_norm_rope_dm::<m![1], PrefillAttnSlices32>(device, k_in, k_w_dm, &cos_vrf, &sin_vrf);
    drop(cos_vrf);
    drop(sin_vrf);

    let v_dm_1d =
        load_kv_tile_waves::<R, PrefillAttnSlices32>(device, qkv_kv, tile, 3, active_waves);

    let k_dm_1d: DmTensorView<'_, bf16, Chip, m![1], PrefillAttnSlices32, m![Head]> =
        unsafe { k_dm.view().reshape() };
    scatter_kv_pair_prepared::<PrefillQBatch32>(
        device,
        k_layer,
        v_layer,
        k_dm_1d,
        v_dm_1d.view(),
        kv_offsets,
        active_waves,
    );

    let pos_dm = extract_pos_tile(device, pos_all_dm, tile);
    let out_dm = attend_prefill_slot(
        device,
        k_layer,
        v_layer,
        &q_dm,
        &pos_dm,
        consts,
        slot,
        active_chunks,
    );
    store_attn_tile_waves(device, out_dm, attn_all, tile, active_waves);
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_layer<R: RowTiles32, N>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    l: usize,
    h: HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
    qkv_w: QkvWeightDm32<TalkHidden, TalkQkv>,
    cos_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    sin_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pos_all_dm: &DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    consts: &HoistedAttnConsts<PrefillAttnSlices32>,
    norms: &HoistedNorms<PrefillAttnSlices32>,
    kv_writes: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
    last_kv_offsets: &PreparedKvOffsets<'_, PrefillQBatch32>,
    slot_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
    chunk_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
    last_pf_waves: usize,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
    let layer = &model.layers[l];
    let in_w_vrf = load_blk_norm_vrf_layer(device, &norms.in_norm_all_dm, l);
    let (normed, ()) = rms_norm_blk32_prefill(device, &h, &in_w_vrf, last_pf_waves, |_| ());
    drop(in_w_vrf);
    let (qkv, o_w0) =
        layer
            .qkv_proj
            .run_staged_prefill(device, qkv_w, &normed, last_pf_waves, |d| {
                layer.o_proj.stage_weight0(d)
            });

    // SAFETY: `Blk128<R, TalkQkv> == [Tiles32<R>, 32, 32, 128]`, `Tile32 == Waves4 * Wave8`.
    let qkv_q: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head],
    > = unsafe { qkv.view().reshape() };
    let qkv_kv: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head],
    > = unsafe { qkv.view().reshape() };

    let q_w_dm = norms.q_view(l);
    let k_w_dm = norms.k_view(l);

    let mut attn_all: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    > = HbmTensor::new();

    R::for_each_prefix_tile(|b| {
        let slot = slot_ts[b].extent::<m![TalkBatch32]>();
        let active_chunks = chunk_ts[b].extent::<m![MaxKvChunks]>();
        run_prefill_attn_tile_full(
            device,
            &mut kv.k[l],
            &mut kv.v[l],
            &qkv_q,
            &qkv_kv,
            &q_w_dm,
            &k_w_dm,
            cos_all_dm,
            sin_all_dm,
            pos_all_dm,
            consts,
            &kv_writes[b],
            slot,
            active_chunks,
            b,
            &mut attn_all,
        );
    });
    {
        let b = R::LAST_TILE;
        let slot = slot_ts[b].extent::<m![TalkBatch32]>();
        let active_chunks = chunk_ts[b].extent::<m![MaxKvChunks]>();
        run_prefill_attn_tile_waves(
            device,
            &mut kv.k[l],
            &mut kv.v[l],
            &qkv_q,
            &qkv_kv,
            &q_w_dm,
            &k_w_dm,
            cos_all_dm,
            sin_all_dm,
            pos_all_dm,
            consts,
            last_kv_offsets,
            slot,
            active_chunks,
            b,
            last_pf_waves,
            &mut attn_all,
        );
    }

    // SAFETY: `TalkKvHeads * TalkGroups * TwoHalves == TalkQueries / 64`, `Waves4 * Wave8 == Tile32`.
    let attn_out: HbmTensor<bf16, Chip, Blk64<R, TalkQueries>> = unsafe { attn_all.reshape() };

    let (h_mid, g0_w) =
        layer
            .o_proj
            .run_one_staged_prefill(device, o_w0, &attn_out, &h, last_pf_waves, |d| {
                layer.gate_up[0].stage_weight(d)
            });
    let post_w_vrf = load_blk_norm_vrf_layer(device, &norms.post_norm_all_dm, l);
    let (normed2, ()) = rms_norm_blk32_prefill(device, &h_mid, &post_w_vrf, last_pf_waves, |_| ());
    drop(post_w_vrf);
    let (act, down_w0) = SingleDenseSwiGlu::run_three_thirds_prefill(
        &layer.gate_up,
        device,
        g0_w,
        &normed2,
        last_pf_waves,
        |d| layer.down_proj.stage_weight0(d),
    );
    layer.down_proj.run_one_staged_prefill(
        device,
        down_w0,
        &act,
        &h_mid,
        last_pf_waves,
        prefetch_next,
    )
}

/// Generic single-launch 28-layer Talker prefill for `R / 32` blocks (`R = 32..=192`) with
/// dynamic `1/2/3/4`-wave tail execution on `R::LAST_TILE`.
#[derive(DeviceSend)]
pub struct FastTalkerPe4PrefillLaunch<'a, R: RowTiles32> {
    pub model: &'a FastTalkerPe4,
    pub rows: PhantomData<R>,
}

impl<X, R: RowTiles32> !Op<X> for FastTalkerPe4PrefillLaunch<'_, R> {}

impl<'x, R: RowTiles32, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKvPe4,
    > for FastTalkerPe4PrefillLaunch<'_, R>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKvPe4,
        (input, positions, rope_offsets, kv_writes, slot_ts, chunk_ts, last_pf_waves_t): (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) {
        let cos_all: HbmTensor<bf16, Chip, m![R, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_cos, rope_offsets),
        );
        let sin_all: HbmTensor<bf16, Chip, m![R, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_sin, rope_offsets),
        );
        // SAFETY: `R == Tiles32<R> * PrefillQBatch32`.
        let cos_blocks: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, PrefillQBatch32, HalfHead],
        > = unsafe { cos_all.view().reshape() };
        let sin_blocks: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, PrefillQBatch32, HalfHead],
        > = unsafe { sin_all.view().reshape() };
        let pos_blocks: HbmTensorView<'_, i32, Chip, m![{ Tiles32<R> }, PrefillQBatch32]> =
            unsafe { positions.view().reshape() };
        let cos_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            PrefillAttnSlices32,
            m![{ Tiles32<R> }, HalfHead],
        > = cos_blocks.to_dm(&mut device.tdma);
        let sin_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            PrefillAttnSlices32,
            m![{ Tiles32<R> }, HalfHead],
        > = sin_blocks.to_dm(&mut device.tdma);
        let pos_all_dm = hoist_pos_blocks::<R>(device, &pos_blocks);
        let consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(self.model, device);
        let norms = HoistedNorms::<PrefillAttnSlices32>::load(self.model, device);
        let last_pf_waves = last_pf_waves_t.extent::<m![5]>();
        let last_kv_offsets =
            PreparedKvOffsets::prepare(device, &kv_writes[R::LAST_TILE], last_pf_waves);

        let mut h = rowmajor_to_blk32_prefill(device, input, last_pf_waves);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_prefill_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_all_dm,
                &sin_all_dm,
                &pos_all_dm,
                &consts,
                &norms,
                kv_writes,
                &last_kv_offsets,
                slot_ts,
                chunk_ts,
                last_pf_waves,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (_h_last, ()) = run_prefill_layer(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_all_dm,
            &sin_all_dm,
            &pos_all_dm,
            &consts,
            &norms,
            kv_writes,
            &last_kv_offsets,
            slot_ts,
            chunk_ts,
            last_pf_waves,
            |_| (),
        );
    }
}

// ============================================================================
// Fused Single-Launch 28-Layer Prefill + Final Norm + Codec Head (`R = 32..=192`)
// ============================================================================

/// Single-launch 28-layer Talker prefill that gathers up to 32 completing prompt rows directly
/// from layer 27's hidden state and emits `(h_norm, logits)` without a second 28-layer pass.
#[derive(DeviceSend)]
pub struct FastTalkerPe4PrefillHeadLaunch<'a, R: RowTiles32> {
    pub model: &'a FastTalkerPe4,
    pub rows: PhantomData<R>,
}

impl<X, R: RowTiles32> !Op<X> for FastTalkerPe4PrefillHeadLaunch<'_, R> {}

impl<'x, R: RowTiles32, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKvPe4,
    > for FastTalkerPe4PrefillHeadLaunch<'_, R>
{
    type Output = (
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkedPad]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKvPe4,
        (
            input,
            positions,
            rope_offsets,
            kv_writes,
            slot_ts,
            chunk_ts,
            head_offsets,
            head_waves_t,
            last_pf_waves_t,
        ): (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let cos_all: HbmTensor<bf16, Chip, m![R, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_cos, rope_offsets),
        );
        let sin_all: HbmTensor<bf16, Chip, m![R, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_sin, rope_offsets),
        );
        let cos_blocks: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, PrefillQBatch32, HalfHead],
        > = unsafe { cos_all.view().reshape() };
        let sin_blocks: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, PrefillQBatch32, HalfHead],
        > = unsafe { sin_all.view().reshape() };
        let pos_blocks: HbmTensorView<'_, i32, Chip, m![{ Tiles32<R> }, PrefillQBatch32]> =
            unsafe { positions.view().reshape() };
        let cos_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            PrefillAttnSlices32,
            m![{ Tiles32<R> }, HalfHead],
        > = cos_blocks.to_dm(&mut device.tdma);
        let sin_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            PrefillAttnSlices32,
            m![{ Tiles32<R> }, HalfHead],
        > = sin_blocks.to_dm(&mut device.tdma);
        let pos_all_dm = hoist_pos_blocks::<R>(device, &pos_blocks);
        let consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(self.model, device);
        let norms = HoistedNorms::<PrefillAttnSlices32>::load(self.model, device);
        let head_waves = head_waves_t.extent::<m![5]>();
        let last_pf_waves = last_pf_waves_t.extent::<m![5]>();
        let last_kv_offsets =
            PreparedKvOffsets::prepare(device, &kv_writes[R::LAST_TILE], last_pf_waves);

        let mut h = rowmajor_to_blk32_prefill(device, input, last_pf_waves);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_prefill_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_all_dm,
                &sin_all_dm,
                &pos_all_dm,
                &consts,
                &norms,
                kv_writes,
                &last_kv_offsets,
                slot_ts,
                chunk_ts,
                last_pf_waves,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (h_last, codec_w) = run_prefill_layer(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_all_dm,
            &sin_all_dm,
            &pos_all_dm,
            &consts,
            &norms,
            kv_writes,
            &last_kv_offsets,
            slot_ts,
            chunk_ts,
            last_pf_waves,
            |d| self.model.codec_head.stage_weight(d),
        );

        let h_rm = blk64_to_rowmajor_hidden_r(device, &h_last);
        let h_sel: HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]> =
            Op::forward(&GatherPe4, &mut *device, (&h_rm, head_offsets));
        let h_sel_blk = rowmajor_to_blk32_waves(device, &h_sel, head_waves);
        let final_w_vrf = load_blk_norm_vrf_hbm(device, &self.model.norm);
        let (h_norm_blk, ()) =
            rms_norm_blk32_waves(device, &h_sel_blk, &final_w_vrf, head_waves, |_| ());
        drop(final_w_vrf);
        let logits =
            self.model
                .codec_head
                .run_staged_waves(device, codec_w, &h_norm_blk, head_waves);
        let h_norm = blk64_to_rowmajor_hidden_waves(device, &h_norm_blk, head_waves);
        (h_norm, logits)
    }
}

// ============================================================================
// Fused Single-Launch 28-Layer Mixed Decode (Tile 0) + Prefill (Tiles 1..)
// ============================================================================

/// Single-launch 28-layer Talker packing up to `32` active decode rows (tile `0`, dynamic
/// `decode_waves`) + `32 / 64 / 96 / 128 / 160` prefill rows (tiles `1..`, dynamic
/// `last_pf_waves` on `R::LAST_TILE`) into ONE BF16 weight read.
/// Prefill tiles scatter and attend before decode tile `0` in every layer, so a completing
/// prompt's final token in tile `0` sees its own prefill KV immediately.
#[derive(DeviceSend)]
pub struct FastTalkerPe4MixedLaunch<'a, R: MixedRowTiles32> {
    pub model: &'a FastTalkerPe4,
    pub rows: PhantomData<R>,
}

impl<X, R: MixedRowTiles32> !Op<X> for FastTalkerPe4MixedLaunch<'_, R> {}

#[allow(clippy::too_many_arguments)]
fn run_mixed_layer<R: MixedRowTiles32, const FINAL_LAYER: bool, N>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    l: usize,
    h: HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>,
    qkv_w: QkvWeightDm32<TalkHidden, TalkQkv>,
    cos_blocks: &HbmTensorView<'_, bf16, Chip, m![{ Tiles32<R> }, PrefillQBatch32, HalfHead]>,
    sin_blocks: &HbmTensorView<'_, bf16, Chip, m![{ Tiles32<R> }, PrefillQBatch32, HalfHead]>,
    pos_blocks: &HbmTensorView<'_, i32, Chip, m![{ Tiles32<R> }, PrefillQBatch32]>,
    cos_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    sin_all_dm: &DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pos_all_dm: &DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    pf_consts: &HoistedAttnConsts<PrefillAttnSlices32>,
    norms: &HoistedNorms<PrefillAttnSlices32>,
    dec_kv_offsets: &PreparedKvOffsets<'_, TalkBatch32>,
    dec_active_chunks: usize,
    dec_active_waves: usize,
    pf_kv_writes: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
    last_pf_kv_offsets: &PreparedKvOffsets<'_, PrefillQBatch32>,
    pf_slot_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
    pf_chunk_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
    last_pf_waves: usize,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
    let layer = &model.layers[l];
    let in_w_vrf = load_blk_norm_vrf_layer(device, &norms.in_norm_all_dm, l);
    let (normed, ()) = rms_norm_blk32_mixed(
        device,
        &h,
        &in_w_vrf,
        dec_active_waves,
        last_pf_waves,
        |_| (),
    );
    drop(in_w_vrf);
    let (qkv, o_w0) = layer.qkv_proj.run_staged_mixed(
        device,
        qkv_w,
        &normed,
        dec_active_waves,
        last_pf_waves,
        |d| layer.o_proj.stage_weight0(d),
    );

    let qkv_q: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head],
    > = unsafe { qkv.view().reshape() };
    let qkv_kv: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Tiles32<R> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head],
    > = unsafe { qkv.view().reshape() };

    let q_w_pf = norms.q_view(l);
    let k_w_pf = norms.k_view(l);

    let mut attn_all: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    > = HbmTensor::new();

    // 1) Prefill tiles (1..=LAST_TILE) FIRST so completing prompts' KV is live for decode tile 0.
    R::for_each_middle_tile(|b| {
        let p = b - 1;
        let slot = pf_slot_ts[p].extent::<m![TalkBatch32]>();
        let active_chunks = pf_chunk_ts[p].extent::<m![MaxKvChunks]>();
        run_prefill_attn_tile_full(
            device,
            &mut kv.k[l],
            &mut kv.v[l],
            &qkv_q,
            &qkv_kv,
            &q_w_pf,
            &k_w_pf,
            cos_all_dm,
            sin_all_dm,
            pos_all_dm,
            pf_consts,
            &pf_kv_writes[p],
            slot,
            active_chunks,
            b,
            &mut attn_all,
        );
    });
    {
        let b = R::LAST_TILE;
        let p = b - 1;
        let slot = pf_slot_ts[p].extent::<m![TalkBatch32]>();
        let active_chunks = pf_chunk_ts[p].extent::<m![MaxKvChunks]>();
        run_prefill_attn_tile_waves(
            device,
            &mut kv.k[l],
            &mut kv.v[l],
            &qkv_q,
            &qkv_kv,
            &q_w_pf,
            &k_w_pf,
            cos_all_dm,
            sin_all_dm,
            pos_all_dm,
            pf_consts,
            last_pf_kv_offsets,
            slot,
            active_chunks,
            b,
            last_pf_waves,
            &mut attn_all,
        );
    }

    // 2) Decode tile 0 SECOND (sees freshly scattered prefill KV from step 1), then O-proj + MLP.
    // On the unrolled final layer (`FINAL_LAYER`), reload the small attention constants, norms,
    // and tile-0 RoPE/pos from HBM after prefill attention so hoisted DM tensors whose lifetime
    // ends at layer 27 cannot be reclaimed across the prefill chunk loop.
    let finish_decode_and_mlp = |device: &mut Device,
                                 kv: &mut TalkKvPe4,
                                 mut attn_all: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead],
    >,
                                 dec_consts: &HoistedAttnConsts<PrefillAttnSlices32>,
                                 dec_norms: &HoistedNorms<PrefillAttnSlices32>,
                                 cos_vrf: VrfTensor<
        f32,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![HalfHead],
    >,
                                 sin_vrf: VrfTensor<
        f32,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![HalfHead],
    >,
                                 dec_pos_dm: DmTensor<
        i32,
        Chip,
        m![1],
        PrefillAttnSlices32,
        m![1 # 8],
    >|
     -> (HbmTensor<bf16, Chip, Blk64<R, TalkHidden>>, N) {
        let q_w_dec = dec_norms.q_view(l);
        let k_w_dec = dec_norms.k_view(l);
        let q_in = load_q_tile_waves::<R, PrefillAttnSlices32>(device, &qkv_q, 0, dec_active_waves);
        let q_dm = head_norm_rope_dm::<m![TalkGroups], PrefillAttnSlices32>(
            device, q_in, &q_w_dec, &cos_vrf, &sin_vrf,
        );

        let k_1d =
            load_kv_tile_waves::<R, PrefillAttnSlices32>(device, &qkv_kv, 0, 2, dec_active_waves);
        let k_in: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![1, Head]> =
            unsafe { k_1d.reshape() };
        let k_dm = head_norm_rope_dm::<m![1], PrefillAttnSlices32>(
            device, k_in, &k_w_dec, &cos_vrf, &sin_vrf,
        );
        drop(cos_vrf);
        drop(sin_vrf);

        let v_dm_1d =
            load_kv_tile_waves::<R, PrefillAttnSlices32>(device, &qkv_kv, 0, 3, dec_active_waves);

        // SAFETY: `PrefillQBatch32 == TalkBatch32`.
        let k_dm_dec: DmTensorView<'_, bf16, Chip, m![1], AttnSlices32, m![Head]> =
            unsafe { k_dm.view().reshape() };
        let v_dm_dec: DmTensorView<'_, bf16, Chip, m![1], AttnSlices32, m![Head]> =
            unsafe { v_dm_1d.view().reshape() };
        scatter_kv_pair_prepared::<TalkBatch32>(
            device,
            &mut kv.k[l],
            &mut kv.v[l],
            k_dm_dec,
            v_dm_dec,
            dec_kv_offsets,
            dec_active_waves,
        );

        let (mut r_max, mut r_sum, mut acc, mut chunk_base_dm) =
            dec_consts.init_state(device, &dec_pos_dm);
        for c in 0..dec_active_chunks {
            let k_chunk: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![KvChunk, Head]> = unsafe {
                load_decode_kv_chunk_waves(device, &kv.k[l], c, dec_active_waves).reshape()
            };
            let v_chunk: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![KvChunk, Head]> = unsafe {
                load_decode_kv_chunk_waves(device, &kv.v[l], c, dec_active_waves).reshape()
            };
            attend_chunk(
                device,
                &q_dm,
                k_chunk,
                v_chunk,
                &dec_pos_dm,
                &chunk_base_dm,
                &dec_consts.offsets_dm,
                &mut r_max,
                &mut r_sum,
                &mut acc,
            );
            step_chunk_base_in_place(device, &mut chunk_base_dm);
        }
        let out_dm = finalize_attend_dm(device, &r_sum, &acc);
        store_attn_tile_waves(device, out_dm, &mut attn_all, 0, dec_active_waves);

        let attn_out: HbmTensor<bf16, Chip, Blk64<R, TalkQueries>> = unsafe { attn_all.reshape() };
        let (h_mid, g0_w) = layer.o_proj.run_one_staged_mixed(
            device,
            o_w0,
            &attn_out,
            &h,
            dec_active_waves,
            last_pf_waves,
            |d| layer.gate_up[0].stage_weight(d),
        );
        let post_w_vrf = load_blk_norm_vrf_layer(device, &dec_norms.post_norm_all_dm, l);
        let (normed2, ()) = rms_norm_blk32_mixed(
            device,
            &h_mid,
            &post_w_vrf,
            dec_active_waves,
            last_pf_waves,
            |_| (),
        );
        drop(post_w_vrf);
        let (act, down_w0) = SingleDenseSwiGlu::run_three_thirds_mixed(
            &layer.gate_up,
            device,
            g0_w,
            &normed2,
            dec_active_waves,
            last_pf_waves,
            |d| layer.down_proj.stage_weight0(d),
        );
        layer.down_proj.run_one_staged_mixed(
            device,
            down_w0,
            &act,
            &h_mid,
            dec_active_waves,
            last_pf_waves,
            prefetch_next,
        )
    };

    if const { FINAL_LAYER } {
        let l27_consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(model, device);
        let l27_norms = HoistedNorms::<PrefillAttnSlices32>::load(model, device);
        let cos0_dm: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![HalfHead]> = cos_blocks
            .tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                PrefillQBatch32,
                HalfHead
            ]>(0)
            .to_dm(&mut device.tdma);
        let sin0_dm: DmTensor<bf16, Chip, m![1], PrefillAttnSlices32, m![HalfHead]> = sin_blocks
            .tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                PrefillQBatch32,
                HalfHead
            ]>(0)
            .to_dm(&mut device.tdma);
        let pos0_dm: DmTensor<i32, Chip, m![1], PrefillAttnSlices32, m![1 # 8]> = pos_blocks
            .tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                PrefillQBatch32
            ]>(0)
            .to_dm(&mut device.tdma);
        let cos_vrf = load_rope_vrf(device, &cos0_dm);
        let sin_vrf = load_rope_vrf(device, &sin0_dm);
        finish_decode_and_mlp(
            device,
            kv,
            attn_all,
            &l27_consts,
            &l27_norms,
            cos_vrf,
            sin_vrf,
            pos0_dm,
        )
    } else {
        let cos_vrf = load_rope_vrf_tile(device, cos_all_dm, 0);
        let sin_vrf = load_rope_vrf_tile(device, sin_all_dm, 0);
        let dec_pos_dm = extract_pos_tile(device, pos_all_dm, 0);
        finish_decode_and_mlp(
            device, kv, attn_all, pf_consts, norms, cos_vrf, sin_vrf, dec_pos_dm,
        )
    }
}

impl<'x, R: MixedRowTiles32, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKvPe4,
    > for FastTalkerPe4MixedLaunch<'_, R>
{
    type Output = (
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkedPad]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKvPe4,
        (
            input,
            positions,
            rope_offsets,
            dec_kv_write_offsets,
            dec_active_chunks_t,
            dec_active_waves_t,
            pf_kv_writes,
            pf_slot_ts,
            pf_chunk_ts,
            last_pf_waves_t,
        ): (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let cos_all: HbmTensor<bf16, Chip, m![R, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_cos, rope_offsets),
        );
        let sin_all: HbmTensor<bf16, Chip, m![R, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_sin, rope_offsets),
        );
        let cos_blocks: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, PrefillQBatch32, HalfHead],
        > = unsafe { cos_all.view().reshape() };
        let sin_blocks: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Tiles32<R> }, PrefillQBatch32, HalfHead],
        > = unsafe { sin_all.view().reshape() };
        let pos_blocks: HbmTensorView<'_, i32, Chip, m![{ Tiles32<R> }, PrefillQBatch32]> =
            unsafe { positions.view().reshape() };
        let cos_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            PrefillAttnSlices32,
            m![{ Tiles32<R> }, HalfHead],
        > = cos_blocks.clone().to_dm(&mut device.tdma);
        let sin_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            PrefillAttnSlices32,
            m![{ Tiles32<R> }, HalfHead],
        > = sin_blocks.clone().to_dm(&mut device.tdma);
        let pos_all_dm = hoist_pos_blocks::<R>(device, &pos_blocks);

        let pf_consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(self.model, device);
        let norms = HoistedNorms::<PrefillAttnSlices32>::load(self.model, device);
        let dec_active_chunks = dec_active_chunks_t.extent::<m![MaxKvChunks]>();
        let dec_active_waves = dec_active_waves_t.extent::<m![5]>();
        let last_pf_waves = last_pf_waves_t.extent::<m![5]>();
        let dec_kv_offsets =
            PreparedKvOffsets::prepare(device, dec_kv_write_offsets, dec_active_waves);
        let last_pf_kv_offsets =
            PreparedKvOffsets::prepare(device, &pf_kv_writes[R::LAST_TILE - 1], last_pf_waves);

        let mut h = rowmajor_to_blk32_mixed(device, input, dec_active_waves, last_pf_waves);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) = run_mixed_layer::<R, false, _>(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_blocks,
                &sin_blocks,
                &pos_blocks,
                &cos_all_dm,
                &sin_all_dm,
                &pos_all_dm,
                &pf_consts,
                &norms,
                &dec_kv_offsets,
                dec_active_chunks,
                dec_active_waves,
                pf_kv_writes,
                &last_pf_kv_offsets,
                pf_slot_ts,
                pf_chunk_ts,
                last_pf_waves,
                |d| self.model.layers[l + 1].qkv_proj.stage_weight(d),
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (h_last, codec_w) = run_mixed_layer::<R, true, _>(
            self.model,
            device,
            kv,
            TalkLayers::SIZE - 1,
            h,
            qkv_w,
            &cos_blocks,
            &sin_blocks,
            &pos_blocks,
            &cos_all_dm,
            &sin_all_dm,
            &pos_all_dm,
            &pf_consts,
            &norms,
            &dec_kv_offsets,
            dec_active_chunks,
            dec_active_waves,
            pf_kv_writes,
            &last_pf_kv_offsets,
            pf_slot_ts,
            pf_chunk_ts,
            last_pf_waves,
            |d| self.model.codec_head.stage_weight(d),
        );

        let h_norm_blk =
            rms_norm_blk32_tile0_waves(device, &h_last, &self.model.norm, dec_active_waves);
        let logits =
            self.model
                .codec_head
                .run_staged_waves(device, codec_w, &h_norm_blk, dec_active_waves);
        let h_norm = blk64_to_rowmajor_hidden_waves(device, &h_norm_blk, dec_active_waves);
        (h_norm, logits)
    }
}
