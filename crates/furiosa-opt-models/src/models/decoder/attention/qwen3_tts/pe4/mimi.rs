//! 4-PE half-chip (`m![1]`, 256 slices) dedicated Mimi speech encoder + in-device 16-codebook RVQ.
//!
//! - [`MimiPe4`]: standalone 4-PE model tree implementing `Load<&Checkpoint>` with native-stride
//!   zero-bloat SEANet weights, hoisted single-TRF causal convolutions, zero-bias transformer
//!   projections (`0.5` baked into `fc2` for fused 1-pass `Gelu2x`), pre-zeroed framed scratch
//!   buffers, and packed 16-codebook RVQ tables.
//! - [`SeanetWeightsPe4`] / [`SlidingConvPe4`] / [`StageUnitExpandPe4`]: all 14 SEANet
//!   convolutions with fused 1-pass in-DM ELU and single-TRF DM-sliding taps in ONE 4-PE launch.
//! - [`MimiTransformerPe4`]: all 8 transformer layers in ONE 4-PE launch (256-slice `Chunk64`
//!   zero-HBM all-reduce `LayerNorm`, zero-bias hoisted `Q/K/V/O/FC1/FC2`, 256-slice SplitHalf
//!   RoPE, and 256-slice `Chunk64` causal online-softmax attention skipping the upper triangle).
//! - [`DownsamplePe4`] / [`DownsampleRvqPe4`]: replicate-pad + downsample + 16-codebook in-device
//!   FP32-residual RVQ with 1-pass FP32 order-preserving `i32` argmax and 1-pass 16-slice gather.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::codec::encoder::{
    Code, EncTap1, EncTap2, EncTap3, Entries, FIRST, GROUPS, HEAD, HalfHead32, Head64, Heads,
    Heads8, Hidden, HiddenOut, Inner, LAST, LAYERS, SAMPLES_A_FRAME, Stored, TwoHalves, UNIT,
    Wide1,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::axis;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    Raw16 = 16,
    C32 = 32,
    C64 = 64,
    C128 = 128,
    C256 = 256,
    C512 = 512,
    C1024 = 1024,
    D256 = 256,
    D640 = 640,
    D1536 = 1536,
    D4096 = 4096,
    FramePair = 1024,
    Part16 = 16,
    Part32 = 32,
    Part64 = 64,
    Part80 = 80,
    Part96 = 96,
    Part128 = 128,
    Part512 = 512,
    Blk32 = 32,
    Blk64 = 64,
    Blk128 = 128,
    Tile16 = 16,
    Tile32 = 32,
    Tile64 = 64,
    Tile128 = 128,
    Tile256 = 256,
    Tile512 = 512,
    Tile1024 = 1024,
    Tile1280 = 1280,
    Tile1536 = 1536,
    Tile3072 = 3072,
    Tile6144 = 6144,
    Chunk64 = 64,
    Key128 = 128,
    Key192 = 192,
    Key256 = 256,
    QRow4 = 4,
    QRow6 = 6,
    QRow8 = 8,
    MaxChunks64 = 4,
    Frames256 = 256,
    LnGroups4 = 4,
    RvqTile16 = 16,
    Groups16 = 16
];

type Pe4Cluster = m![1];

const MASKED: f32 = -30000.0;
const EPS: f32 = 1e-5_f32;
const REGISTER: usize = 32768;

/// Maximum 4-PE span (`ShortPe4`: 10.24 s, 256 frames, 245,760 samples).
pub const MAX_SAMPLES_PE4: usize = 256 * SAMPLES_A_FRAME;

const T0_MAX: usize = 960 * 256;
const T1_MAX: usize = 240 * 256;
const T2_MAX: usize = 48 * 256;
const T3_MAX: usize = 8 * 256;
const F_MAX: usize = 256;

pub const LEAD_S1: usize = 16;
pub const LEAD_S1_DOWN: usize = 4;
pub const LEAD_S2: usize = 2;
pub const LEAD_S2_DOWN: usize = 5;
pub const LEAD_S3: usize = 2;
pub const LEAD_S3_DOWN: usize = 6;
pub const LEAD_S4: usize = 2;
pub const LEAD_S4_DOWN: usize = 8;
pub const LEAD_LAST: usize = 2;

/// 4-PE Mimi span: all stage row axes, transformer frame axis, and coded frame axis.
pub trait MimiPe4Span: Send + Sync + 'static {
    type RawRows: AxisName + Send + Sync;
    type T0: AxisName + Send + Sync;
    type T1: AxisName + Send + Sync;
    type T2: AxisName + Send + Sync;
    type T3: AxisName + Send + Sync;
    type Frames: MimiChunk64Span;
    type Coded: AxisName + Send + Sync;

    const SAMPLES: usize = <Self::Frames as AxisName>::SIZE * SAMPLES_A_FRAME;

    fn halo_offsets(
        down: &DownsampleWeightsPe4,
    ) -> &HbmTensor<i32, Chip, m![{ Symbol<Self::Frames> }]>;
}

/// 5.12 s (`F = 128`, `122,880` samples, `C = 64` coded frames).
pub struct MiniPe4;
/// 7.68 s (`F = 192`, `184,320` samples, `C = 96` coded frames).
pub struct MidPe4;
/// 10.24 s (`F = 256`, `245,760` samples, `C = 128` coded frames).
pub struct ShortPe4;

impl MimiPe4Span for MiniPe4 {
    type RawRows = axis::Rows<7680>;
    type T0 = axis::Rows<122880>;
    type T1 = axis::Rows<30720>;
    type T2 = axis::Rows<6144>;
    type T3 = axis::Rows<1024>;
    type Frames = axis::Rows<128>;
    type Coded = axis::Rows<64>;

    fn halo_offsets(
        down: &DownsampleWeightsPe4,
    ) -> &HbmTensor<i32, Chip, m![{ Symbol<Self::Frames> }]> {
        &down.halo_128
    }
}

impl MimiPe4Span for MidPe4 {
    type RawRows = axis::Rows<11520>;
    type T0 = axis::Rows<184320>;
    type T1 = axis::Rows<46080>;
    type T2 = axis::Rows<9216>;
    type T3 = axis::Rows<1536>;
    type Frames = axis::Rows<192>;
    type Coded = axis::Rows<96>;

    fn halo_offsets(
        down: &DownsampleWeightsPe4,
    ) -> &HbmTensor<i32, Chip, m![{ Symbol<Self::Frames> }]> {
        &down.halo_192
    }
}

impl MimiPe4Span for ShortPe4 {
    type RawRows = axis::Rows<15360>;
    type T0 = axis::Rows<245760>;
    type T1 = axis::Rows<61440>;
    type T2 = axis::Rows<12288>;
    type T3 = axis::Rows<2048>;
    type Frames = axis::Rows<256>;
    type Coded = axis::Rows<128>;

    fn halo_offsets(
        down: &DownsampleWeightsPe4,
    ) -> &HbmTensor<i32, Chip, m![{ Symbol<Self::Frames> }]> {
        &down.halo_256
    }
}

/// Span metadata for `MimiTransformerPe4` (single-pass full-sequence causal attention).
pub trait MimiChunk64Span: AxisName + Send + Sync {
    type Key: AxisName + Send + Sync;
    type QRow: AxisName + Send + Sync;

    fn causal_mask(
        tr: &TransformerWeightsPe4,
    ) -> &HbmTensor<bf16, Chip, m![Self, { Symbol<Self::Key> }]>;
}

impl MimiChunk64Span for axis::Rows<128> {
    type Key = Key128;
    type QRow = QRow4;

    fn causal_mask(
        tr: &TransformerWeightsPe4,
    ) -> &HbmTensor<bf16, Chip, m![Self, { Symbol<Self::Key> }]> {
        &tr.causal_128
    }
}

impl MimiChunk64Span for axis::Rows<192> {
    type Key = Key192;
    type QRow = QRow6;

    fn causal_mask(
        tr: &TransformerWeightsPe4,
    ) -> &HbmTensor<bf16, Chip, m![Self, { Symbol<Self::Key> }]> {
        &tr.causal_192
    }
}

impl MimiChunk64Span for axis::Rows<256> {
    type Key = Key256;
    type QRow = QRow8;

    fn causal_mask(
        tr: &TransformerWeightsPe4,
    ) -> &HbmTensor<bf16, Chip, m![Self, { Symbol<Self::Key> }]> {
        &tr.causal_256
    }
}

/// Number of sequential `Tile`-row tiles in `R` on a single 4-PE cluster.
#[derive(Clone, Debug)]
struct TilesPe4<R, Tile>(PhantomData<(R, Tile)>);

impl<R: AxisName, Tile: AxisName> AxisName for TilesPe4<R, Tile> {
    const NAME: Ident = Ident::new("TilesPe4");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        R::SIZE / Tile::SIZE
    };
}

/// Rows computed per slice for a 4-PE packed convolution.
#[derive(Clone, Debug)]
struct MimiRg<In, Out, Part, Blk, Tile>(PhantomData<(In, Out, Part, Blk, Tile)>);

impl<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName, Tile: AxisName> AxisName
    for MimiRg<In, Out, Part, Blk, Tile>
{
    const NAME: Ident = Ident::new("MimiRg");
    const SIZE: usize = {
        let chunks = In::SIZE / Part::SIZE;
        let blocks = Out::SIZE / Blk::SIZE;
        assert!(In::SIZE.is_multiple_of(Part::SIZE) && chunks.is_power_of_two());
        assert!(Out::SIZE.is_multiple_of(Blk::SIZE) && blocks.is_power_of_two());
        assert!(blocks * chunks <= 256);
        let groups = 256 / (blocks * chunks);
        assert!(Tile::SIZE.is_multiple_of(groups));
        Tile::SIZE / groups
    };
}

/// Extended per-slice DM row axis holding `H` halo rows followed by `RW` body rows.
#[derive(Clone, Debug)]
struct ExtAxis<const H: usize, const RW: usize>;

impl<const H: usize, const RW: usize> AxisName for ExtAxis<H, RW> {
    const NAME: Ident = Ident::new("Ext");
    const SIZE: usize = H + RW;
}

type Ext<const H: usize, const RW: usize> = Symbol<ExtAxis<H, RW>>;

type PChunks<In, Part> = m![In / ({ Symbol<Part> })];
type PPartIn<In, Part> = m![In % ({ Symbol<Part> })];
type PSubK<In, Part> = m![In % ({ Symbol<Part> }) / 16];
type PFlitIn<In> = m![In % 16];
type PFlitPad<In> = m![In % 16 # 16];
type PBlocks<Out, Blk> = m![Out / ({ Symbol<Blk> })];
type PWithin<Out, Blk> = m![Out % ({ Symbol<Blk> })];
type PLanes<Out, Blk> = m![Out % ({ Symbol<Blk> }) / 8];
type PRows<In, Out, Part, Blk, Tile> = Symbol<MimiRg<In, Out, Part, Blk, Tile>>;
type PRow<In, Out, Part, Blk, Tile> = m![Tile % ({ PRows<In, Out, Part, Blk, Tile> })];
type PSlices<In, Out, Part, Blk, Tile> = m![[
    Tile / ({ PRows<In, Out, Part, Blk, Tile> }),
    { PBlocks<Out, Blk> },
    { PChunks<In, Part> }
] # 256];
type PReduced<In, Out, Part, Blk, Tile> = m![[
    Tile / ({ PRows<In, Out, Part, Blk, Tile> }),
    { PBlocks<Out, Blk> },
    1 # ({ PChunks<In, Part> })
] # 256];
type PTimeTap<In, Out, Tap, Part, Blk, Tile> = m![
    { PRow<In, Out, Part, Blk, Tile> },
    { PLanes<Out, Blk> },
    Tap,
    { PSubK<In, Part> }
];
type PTime1<In, Out, Part, Blk, Tile> =
    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, { PSubK<In, Part> }];

/// Pre-packed single-TRF causal convolution weights (`[Blocks, Chunks, Within, Tap, PartIn]`) + FP32 bias.
#[derive(DeviceSend)]
pub struct PackedConvPe4<In: AxisName, Out: AxisName, Tap: AxisName, Part: AxisName, Blk: AxisName>
{
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            { PBlocks<Out, Blk> },
            { PChunks<In, Part> },
            { PWithin<Out, Blk> },
            Tap,
            { PPartIn<In, Part> }
        ],
    >,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName, Tap: AxisName, Part: AxisName, Blk: AxisName>
    PackedConvPe4<In, Out, Tap, Part, Blk>
{
    fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(In::SIZE.is_multiple_of(Part::SIZE));
            assert!(Part::SIZE.is_multiple_of(16));
            assert!(Out::SIZE.is_multiple_of(Blk::SIZE));
            assert!(Blk::SIZE.is_multiple_of(8));
            assert!(
                Tap::SIZE * Blk::SIZE * Part::SIZE <= REGISTER,
                "all taps must fit in one TRF register"
            );
        };
        let (part, blk) = (Part::SIZE, Blk::SIZE);
        let (chunks, blocks) = (In::SIZE / part, Out::SIZE / blk);
        let mut packed = Vec::with_capacity(Tap::SIZE * Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..chunks {
                for w in 0..blk {
                    let out = b * blk + w;
                    for t in 0..Tap::SIZE {
                        for p in 0..part {
                            packed.push(bf16::from_f32(coeff(out, t, ch * part + p)));
                        }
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
                        { PBlocks<Out, Blk> },
                        { PChunks<In, Part> },
                        { PWithin<Out, Blk> },
                        Tap,
                        { PPartIn<In, Part> }
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(biases))?,
        })
    }
}

/// Pre-packed zero-bias single-TRF 1-tap dense projection (`[Blocks, Chunks, Within, PartIn]`).
#[derive(DeviceSend)]
pub struct PackedDensePe4<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            { PBlocks<Out, Blk> },
            { PChunks<In, Part> },
            { PWithin<Out, Blk> },
            { PPartIn<In, Part> }
        ],
    >,
}

impl<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName>
    PackedDensePe4<In, Out, Part, Blk>
{
    fn pack(cx: &mut Context<'_>, coeff: impl Fn(usize, usize) -> f32) -> Result<Self, LoadError> {
        const {
            assert!(In::SIZE.is_multiple_of(Part::SIZE));
            assert!(Part::SIZE.is_multiple_of(16));
            assert!(Out::SIZE.is_multiple_of(Blk::SIZE));
            assert!(Blk::SIZE.is_multiple_of(8));
            assert!(Blk::SIZE * Part::SIZE <= REGISTER);
        };
        let (part, blk) = (Part::SIZE, Blk::SIZE);
        let (chunks, blocks) = (In::SIZE / part, Out::SIZE / blk);
        let mut packed = Vec::with_capacity(Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..chunks {
                for w in 0..blk {
                    let out = b * blk + w;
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
                        { PBlocks<Out, Blk> },
                        { PChunks<In, Part> },
                        { PWithin<Out, Blk> },
                        { PPartIn<In, Part> }
                    ],
                >::from_vec(packed),
            )?,
        })
    }
}

#[derive(DeviceSend)]
pub struct StagePe4<
    C: AxisName,
    H: AxisName,
    DownIn: AxisName,
    DownOut: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    DownPart: AxisName,
    DownBlk: AxisName,
> {
    pub unit: PackedConvPe4<C, H, EncTap3, UnitPart, UnitBlk>,
    pub expand: PackedConvPe4<H, C, EncTap1, ExpPart, ExpBlk>,
    pub down: PackedConvPe4<DownIn, DownOut, EncTap2, DownPart, DownBlk>,
}

#[derive(DeviceSend)]
pub struct SeanetWeightsPe4 {
    pub first: PackedConvPe4<Raw16, Wide1, EncTap2, Part16, Blk128>,
    pub stage1: StagePe4<C64, C32, D256, C128, Part64, Blk32, Part32, Blk64, Part128, Blk128>,
    pub stage2: StagePe4<C128, C64, D640, C256, Part128, Blk64, Part64, Blk128, Part80, Blk128>,
    pub stage3: StagePe4<C256, C128, D1536, C512, Part64, Blk128, Part128, Blk128, Part96, Blk128>,
    pub stage4:
        StagePe4<C512, C256, D4096, C1024, Part64, Blk128, Part128, Blk128, Part128, Blk128>,
    pub last: PackedConvPe4<C1024, Hidden, EncTap3, Part64, Blk128>,
}

#[derive(DeviceSend)]
pub struct NormPe4 {
    pub weight: HbmTensor<bf16, Chip, m![Hidden]>,
    pub bias: HbmTensor<bf16, Chip, m![Hidden]>,
}

#[derive(DeviceSend)]
pub struct MimiLayerPe4 {
    pub input_layernorm: NormPe4,
    pub q: PackedDensePe4<Hidden, Heads, Part64, Blk64>,
    pub k: PackedDensePe4<Hidden, Heads, Part64, Blk64>,
    pub v: PackedDensePe4<Hidden, Heads, Part64, Blk64>,
    pub o_proj: PackedDensePe4<Heads, Hidden, Part64, Blk64>,
    pub post_attention_layernorm: NormPe4,
    pub fc1: PackedDensePe4<Hidden, Inner, Part128, Blk64>,
    /// Pre-scaled by `0.5 * mlp_layer_scale` to pair with fused 1-pass `Gelu2x`.
    pub fc2: PackedDensePe4<Inner, Hidden, Part128, Blk64>,
}

#[derive(DeviceSend)]
pub struct TransformerWeightsPe4 {
    pub layers: [MimiLayerPe4; LAYERS],
    pub rope_cos: HbmTensor<bf16, Chip, m![Frames256, HalfHead32]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![Frames256, HalfHead32]>,
    pub causal_128: HbmTensor<bf16, Chip, m![{ Symbol<axis::Rows<128>> }, Key128]>,
    pub causal_192: HbmTensor<bf16, Chip, m![{ Symbol<axis::Rows<192>> }, Key192]>,
    pub causal_256: HbmTensor<bf16, Chip, m![{ Symbol<axis::Rows<256>> }, Key256]>,
}

#[derive(DeviceSend)]
pub struct DownsampleWeightsPe4 {
    pub conv: PackedConvPe4<FramePair, HiddenOut, EncTap2, Part64, Blk128>,
    pub halo_128: HbmTensor<i32, Chip, m![{ Symbol<axis::Rows<128>> }]>,
    pub halo_192: HbmTensor<i32, Chip, m![{ Symbol<axis::Rows<192>> }]>,
    pub halo_256: HbmTensor<i32, Chip, m![{ Symbol<axis::Rows<256>> }]>,
}

#[derive(DeviceSend)]
pub struct RvqWeightsPe4 {
    pub sem_proj: PackedDensePe4<HiddenOut, Code, Part32, Blk32>,
    pub ac_proj: PackedDensePe4<HiddenOut, Code, Part32, Blk32>,
    pub codebook_weights:
        HbmTensor<bf16, Chip, m![Groups16, Entries / 64, Code / 32, Entries % 64, Code % 32]>,
    pub codebook_biases: HbmTensor<f32, Chip, m![Groups16, Entries / 64, Entries % 64, 1 # 8]>,
    pub entries: HbmTensor<bf16, Chip, m![Stored, Code]>,
    pub ranks: HbmTensor<i32, Chip, m![Entries / 64, Entries % 64, 1 # 8]>,
    pub group_bases: HbmTensor<i32, Chip, m![Groups16, 1 # 8]>,
}

/// Pre-zeroed framed scratch HBM buffers owned by [`MimiPe4`] (sized for `ShortPe4`).
#[derive(DeviceSend)]
pub struct MimiFramedPe4 {
    pub s1: HbmBuffer,
    pub s1_down: HbmBuffer,
    pub s2: HbmBuffer,
    pub s2_down: HbmBuffer,
    pub s3: HbmBuffer,
    pub s3_down: HbmBuffer,
    pub s4: HbmBuffer,
    pub s4_down: HbmBuffer,
    pub last: HbmBuffer,
}

/// Aliased mutable SEANet scratch buffers are managed as host-aliased typed `HbmTensor` windows.
/// Dedicated 4-PE Mimi speech encoder + 16-codebook in-device RVQ.
#[derive(DeviceSend)]
pub struct MimiPe4 {
    pub seanet: SeanetWeightsPe4,
    pub transformer: TransformerWeightsPe4,
    pub downsample: DownsampleWeightsPe4,
    pub rvq: RvqWeightsPe4,
    pub framed: MimiFramedPe4,
}

impl<'a> Load<&'a Checkpoint> for MimiPe4 {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.ignore("decoder");
            cx.field("", "encoder", |cx| Self::read(cx, from))
        })
    }
}

fn floats(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    path: &str,
    shape: &[usize],
) -> Result<Vec<f32>, LoadError> {
    fn below(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        path: &[&str],
        shape: &[usize],
    ) -> Result<Vec<f32>, LoadError> {
        match path {
            [] => cx.floats(from, shape),
            [first, rest @ ..] => cx.field(first, first, |cx| below(cx, from, rest, shape)),
        }
    }
    below(cx, from, &path.split('.').collect::<Vec<_>>(), shape)
}

fn zeros<R: AxisName, W: AxisName>(cx: &mut Context<'_>) -> Result<HbmBuffer, LoadError> {
    let vals = vec![bf16::from_f32(0.0); R::SIZE * W::SIZE];
    let tensor: HbmTensor<bf16, Chip, m![R, W]> =
        HbmTensor::load(cx, HostTensor::<bf16, m![R, W]>::from_vec(vals))?;
    Ok(tensor.into_buffer())
}

fn row_tap(
    weight: &[f32],
    (outputs, inputs, taps): (usize, usize, usize),
    (phases, stride): (usize, usize),
    before: usize,
    out: usize,
    input: usize,
) -> Option<f32> {
    let (sample, channel) = (out / outputs, out % outputs);
    let (at, from) = (input / inputs, input % inputs);
    if sample >= phases / stride || at >= phases {
        return None;
    }
    let k = (at + taps) as isize - (phases * before + stride * (sample + 1)) as isize;
    (0..taps as isize)
        .contains(&k)
        .then(|| weight[(channel * inputs + from) * taps + k as usize])
}

fn read_stage<
    C: AxisName,
    H: AxisName,
    DownIn: AxisName,
    DownOut: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    DownPart: AxisName,
    DownBlk: AxisName,
>(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    stride: usize,
    (unit_idx, down_idx): (usize, usize),
) -> Result<
    StagePe4<C, H, DownIn, DownOut, UnitPart, UnitBlk, ExpPart, ExpBlk, DownPart, DownBlk>,
    LoadError,
> {
    let (c, h, d_out) = (C::SIZE, H::SIZE, DownOut::SIZE);
    let path = format!("encoder.layers.{unit_idx}.block");
    let w = floats(cx, from, &format!("{path}.1.conv.weight"), &[h, c, UNIT])?;
    let b = floats(cx, from, &format!("{path}.1.conv.bias"), &[h])?;
    let unit = PackedConvPe4::<C, H, EncTap3, UnitPart, UnitBlk>::pack(
        cx,
        |out, tap, inp| w[(out * c + inp) * UNIT + tap],
        |out| b[out],
    )?;

    let w = floats(cx, from, &format!("{path}.3.conv.weight"), &[c, h, 1])?;
    let b = floats(cx, from, &format!("{path}.3.conv.bias"), &[c])?;
    let expand = PackedConvPe4::<H, C, EncTap1, ExpPart, ExpBlk>::pack(
        cx,
        |out, _, inp| w[out * h + inp],
        |out| b[out],
    )?;

    let k_down = 2 * stride;
    let w = floats(
        cx,
        from,
        &format!("encoder.layers.{down_idx}.conv.weight"),
        &[d_out, c, k_down],
    )?;
    let b = floats(
        cx,
        from,
        &format!("encoder.layers.{down_idx}.conv.bias"),
        &[d_out],
    )?;
    let down = PackedConvPe4::<DownIn, DownOut, EncTap2, DownPart, DownBlk>::pack(
        cx,
        |out, tap, inp| {
            let (phase, from_ch) = (inp / c, inp % c);
            w[(out * c + from_ch) * k_down + tap * stride + phase]
        },
        |out| b[out],
    )?;
    Ok(StagePe4 { unit, expand, down })
}

fn read_norm(cx: &mut Context<'_>, from: &Checkpoint, path: &str) -> Result<NormPe4, LoadError> {
    let w = floats(cx, from, &format!("{path}.weight"), &[Hidden::SIZE])?;
    let b = floats(cx, from, &format!("{path}.bias"), &[Hidden::SIZE])?;
    let to_bf16 = |v: &[f32]| {
        HostTensor::<bf16, m![Hidden]>::from_vec(
            v.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>(),
        )
    };
    Ok(NormPe4 {
        weight: HbmTensor::load(cx, to_bf16(&w))?,
        bias: HbmTensor::load(cx, to_bf16(&b))?,
    })
}

fn read_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    at: &str,
) -> Result<MimiLayerPe4, LoadError> {
    let (hidden, heads, inner) = (Hidden::SIZE, Heads::SIZE, Inner::SIZE);
    let input_layernorm = read_norm(cx, from, &format!("{at}.input_layernorm"))?;
    let q_scale = 1.0 / (HEAD as f32).sqrt();
    let q_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.q_proj.weight"),
        &[heads, hidden],
    )?;
    let q = PackedDensePe4::<Hidden, Heads, Part64, Blk64>::pack(cx, |o, i| {
        q_scale * q_w[o * hidden + i]
    })?;
    let k_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.k_proj.weight"),
        &[heads, hidden],
    )?;
    let k = PackedDensePe4::<Hidden, Heads, Part64, Blk64>::pack(cx, |o, i| k_w[o * hidden + i])?;
    let v_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.v_proj.weight"),
        &[heads, hidden],
    )?;
    let v = PackedDensePe4::<Hidden, Heads, Part64, Blk64>::pack(cx, |o, i| v_w[o * hidden + i])?;
    let scale = floats(
        cx,
        from,
        &format!("{at}.self_attn_layer_scale.scale"),
        &[hidden],
    )?;
    let o_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.o_proj.weight"),
        &[hidden, heads],
    )?;
    let o_proj = PackedDensePe4::<Heads, Hidden, Part64, Blk64>::pack(cx, |o, i| {
        scale[o] * o_w[o * heads + i]
    })?;
    let post_attention_layernorm = read_norm(cx, from, &format!("{at}.post_attention_layernorm"))?;
    let fc1_w = floats(cx, from, &format!("{at}.mlp.fc1.weight"), &[inner, hidden])?;
    let fc1 =
        PackedDensePe4::<Hidden, Inner, Part128, Blk64>::pack(cx, |o, i| fc1_w[o * hidden + i])?;
    let mlp_scale = floats(cx, from, &format!("{at}.mlp_layer_scale.scale"), &[hidden])?;
    let fc2_w = floats(cx, from, &format!("{at}.mlp.fc2.weight"), &[hidden, inner])?;
    let fc2 = PackedDensePe4::<Inner, Hidden, Part128, Blk64>::pack(cx, |o, i| {
        0.5 * mlp_scale[o] * fc2_w[o * inner + i]
    })?;
    Ok(MimiLayerPe4 {
        input_layernorm,
        q,
        k,
        v,
        o_proj,
        post_attention_layernorm,
        fc1,
        fc2,
    })
}

impl MimiPe4 {
    fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let w0 = floats(cx, from, "encoder.layers.0.conv.weight", &[64, 1, FIRST])?;
        let b0 = floats(cx, from, "encoder.layers.0.conv.bias", &[64])?;
        let first = PackedConvPe4::<Raw16, Wide1, EncTap2, Part16, Blk128>::pack(
            cx,
            |out, tap, inp| row_tap(&w0, (64, 1, FIRST), (16, 1), 1 - tap, out, inp).unwrap_or(0.0),
            |out| b0[out % 64],
        )?;
        let stage1 = read_stage(cx, from, 4, (1, 3))?;
        let stage2 = read_stage(cx, from, 5, (4, 6))?;
        let stage3 = read_stage(cx, from, 6, (7, 9))?;
        let stage4 = read_stage(cx, from, 8, (10, 12))?;

        let (wide, hidden) = (C1024::SIZE, Hidden::SIZE);
        let wl = floats(
            cx,
            from,
            "encoder.layers.14.conv.weight",
            &[hidden, wide, LAST],
        )?;
        let bl = floats(cx, from, "encoder.layers.14.conv.bias", &[hidden])?;
        let last = PackedConvPe4::<C1024, Hidden, EncTap3, Part64, Blk128>::pack(
            cx,
            |out, tap, inp| wl[(out * wide + inp) * LAST + tap],
            |out| bl[out],
        )?;
        let seanet = SeanetWeightsPe4 {
            first,
            stage1,
            stage2,
            stage3,
            stage4,
            last,
        };

        let mut layers = Vec::with_capacity(LAYERS);
        for idx in 0..LAYERS {
            layers.push(read_layer(
                cx,
                from,
                &format!("encoder_transformer.layers.{idx}"),
            )?);
        }
        let half_head = HalfHead32::SIZE;
        let angle = |frame: usize, pair: usize| -> f64 {
            frame as f64 * 10000f64.powf(-2.0 * pair as f64 / HEAD as f64)
        };
        let rope_table = |turn: fn(f64) -> f64| {
            let values: Vec<bf16> = (0..Frames256::SIZE * half_head)
                .map(|at| bf16::from_f32(turn(angle(at / half_head, at % half_head)) as f32))
                .collect();
            HostTensor::<bf16, m![Frames256, HalfHead32]>::from_vec(values)
        };
        let rope_cos = HbmTensor::load(cx, rope_table(f64::cos))?;
        let rope_sin = HbmTensor::load(cx, rope_table(f64::sin))?;
        let causal_vec = |n: usize| -> Vec<bf16> {
            (0..n * n)
                .map(|at| {
                    let (row, key) = (at / n, at % n);
                    bf16::from_f32(if key <= row { 0.0 } else { MASKED })
                })
                .collect()
        };
        let causal_128 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![{ Symbol<axis::Rows<128>> }, Key128]>::from_vec(causal_vec(128)),
        )?;
        let causal_192 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![{ Symbol<axis::Rows<192>> }, Key192]>::from_vec(causal_vec(192)),
        )?;
        let causal_256 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![{ Symbol<axis::Rows<256>> }, Key256]>::from_vec(causal_vec(256)),
        )?;
        let transformer = TransformerWeightsPe4 {
            layers: layers
                .try_into()
                .unwrap_or_else(|_| unreachable!("8 transformer layers")),
            rope_cos,
            rope_sin,
            causal_128,
            causal_192,
            causal_256,
        };

        let wd = floats(cx, from, "downsample.conv.weight", &[hidden, hidden, 4])?;
        let frame_bytes = (hidden * size_of::<bf16>()) as i32;
        let load_halo = |n: usize| -> Vec<i32> {
            (0..n)
                .map(|i| {
                    if i < 2 {
                        0
                    } else {
                        (i as i32 - 2) * frame_bytes
                    }
                })
                .collect()
        };
        let downsample = DownsampleWeightsPe4 {
            conv: PackedConvPe4::<FramePair, HiddenOut, EncTap2, Part64, Blk128>::pack(
                cx,
                |out, half, inp| {
                    let (frame, channel) = (inp / hidden, inp % hidden);
                    wd[(out * hidden + channel) * 4 + 2 * half + frame]
                },
                |_| 0.0,
            )?,
            halo_128: HbmTensor::load(
                cx,
                HostTensor::<i32, m![{ Symbol<axis::Rows<128>> }]>::from_vec(load_halo(128)),
            )?,
            halo_192: HbmTensor::load(
                cx,
                HostTensor::<i32, m![{ Symbol<axis::Rows<192>> }]>::from_vec(load_halo(192)),
            )?,
            halo_256: HbmTensor::load(
                cx,
                HostTensor::<i32, m![{ Symbol<axis::Rows<256>> }]>::from_vec(load_halo(256)),
            )?,
        };

        let at = "quantizer";
        let load_proj = |cx: &mut Context<'_>, name: &str| -> Result<_, LoadError> {
            let w = floats(
                cx,
                from,
                &format!("{at}.{name}_residual_vector_quantizer.input_proj.weight"),
                &[Code::SIZE, hidden, 1],
            )?;
            PackedDensePe4::<HiddenOut, Code, Part32, Blk32>::pack(cx, |o, i| w[o * hidden + i])
        };
        let sem_proj = load_proj(cx, "semantic")?;
        let ac_proj = load_proj(cx, "acoustic")?;
        for name in ["semantic", "acoustic"] {
            cx.ignore(&format!(
                "{at}.{name}_residual_vector_quantizer.output_proj"
            ));
        }

        let code = Code::SIZE;
        let mut cb_weights = Vec::with_capacity(GROUPS * Entries::SIZE * code);
        let mut cb_biases = Vec::with_capacity(GROUPS * Entries::SIZE * 8);
        let mut entries = Vec::with_capacity(GROUPS * Entries::SIZE * code);
        for group in 0..GROUPS {
            let path = match group {
                0 => format!("{at}.semantic_residual_vector_quantizer.layers.0.codebook"),
                _ => format!(
                    "{at}.acoustic_residual_vector_quantizer.layers.{}.codebook",
                    group - 1
                ),
            };
            let usage = floats(cx, from, &format!("{path}.cluster_usage"), &[Entries::SIZE])?;
            let sums = floats(
                cx,
                from,
                &format!("{path}.embed_sum"),
                &[Entries::SIZE, code],
            )?;
            cx.ignore(&format!("{path}.initialized"));
            let entry: Vec<f32> = (0..Entries::SIZE * code)
                .map(|idx| sums[idx] / usage[idx / code].max(1e-5))
                .collect();
            for out in 0..Entries::SIZE {
                let row = &entry[out * code..(out + 1) * code];
                let bias = -0.5 * row.iter().map(|&v| v * v).sum::<f32>();
                for _ in 0..8 {
                    cb_biases.push(bias);
                }
                for &v in row {
                    entries.push(bf16::from_f32(v));
                }
            }
            for eb in 0..(Entries::SIZE / 64) {
                for kb in 0..(code / 32) {
                    for ei in 0..64 {
                        let e = eb * 64 + ei;
                        for ki in 0..32 {
                            cb_weights.push(bf16::from_f32(entry[e * code + kb * 32 + ki]));
                        }
                    }
                }
            }
        }
        for layer in GROUPS - 1..31 {
            cx.ignore(&format!(
                "{at}.acoustic_residual_vector_quantizer.layers.{layer}"
            ));
        }
        let codebook_weights = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Groups16, Entries / 64, Code / 32, Entries % 64, Code % 32]>::from_vec(
                cb_weights,
            ),
        )?;
        let codebook_biases = HbmTensor::load(
            cx,
            HostTensor::<f32, m![Groups16, Entries / 64, Entries % 64, 1 # 8]>::from_vec(cb_biases),
        )?;
        let entries = HbmTensor::load(cx, HostTensor::<bf16, m![Stored, Code]>::from_vec(entries))?;
        let mut ranks_vec = Vec::with_capacity(Entries::SIZE * 8);
        for i in 0..Entries::SIZE {
            let r = (Entries::SIZE - 1 - i) as i32;
            for _ in 0..8 {
                ranks_vec.push(r);
            }
        }
        let ranks = HbmTensor::load(
            cx,
            HostTensor::<i32, m![Entries / 64, Entries % 64, 1 # 8]>::from_vec(ranks_vec),
        )?;
        let mut group_bases_vec = Vec::with_capacity(GROUPS * 8);
        for g in 0..GROUPS {
            let b = (g * Entries::SIZE) as i32;
            for _ in 0..8 {
                group_bases_vec.push(b);
            }
        }
        let group_bases = HbmTensor::load(
            cx,
            HostTensor::<i32, m![Groups16, 1 # 8]>::from_vec(group_bases_vec),
        )?;
        let rvq = RvqWeightsPe4 {
            sem_proj,
            ac_proj,
            codebook_weights,
            codebook_biases,
            entries,
            ranks,
            group_bases,
        };

        let framed = MimiFramedPe4 {
            s1: zeros::<axis::Rows<{ LEAD_S1 + T0_MAX }>, C64>(cx)?,
            s1_down: zeros::<axis::Rows<{ LEAD_S1_DOWN + T0_MAX }>, C64>(cx)?,
            s2: zeros::<axis::Rows<{ LEAD_S2 + T1_MAX }>, C128>(cx)?,
            s2_down: zeros::<axis::Rows<{ LEAD_S2_DOWN + T1_MAX }>, C128>(cx)?,
            s3: zeros::<axis::Rows<{ LEAD_S3 + T2_MAX }>, C256>(cx)?,
            s3_down: zeros::<axis::Rows<{ LEAD_S3_DOWN + T2_MAX }>, C256>(cx)?,
            s4: zeros::<axis::Rows<{ LEAD_S4 + T3_MAX }>, C512>(cx)?,
            s4_down: zeros::<axis::Rows<{ LEAD_S4_DOWN + T3_MAX }>, C512>(cx)?,
            last: zeros::<axis::Rows<{ LEAD_LAST + F_MAX }>, C1024>(cx)?,
        };

        Ok(Self {
            seanet,
            transformer,
            downsample,
            rvq,
            framed,
        })
    }
}

// ============================================================================
// Single-TRF DM-Sliding Causal Convolution + 1-Pass In-DM ELU Kernels
// ============================================================================

/// Writes `N` rows of `src` (`bf16`) into `dst[offset..offset + N]`, applying 1-pass exact
/// `ELU(x)` in-DM when `APPLY_ELU` is true, else a pure DM->DM copy.
fn copy_or_elu_into_ext<
    In: AxisName,
    Part: AxisName,
    Sl: M,
    const H: usize,
    const RW: usize,
    const N: usize,
    const APPLY_ELU: bool,
>(
    device: &mut Device,
    src: &DmTensor<bf16, Chip, Pe4Cluster, Sl, m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> }]>,
    dst: &mut DmTensor<bf16, Chip, Pe4Cluster, Sl, m![{ Ext<H, RW> }, { PPartIn<In, Part> }]>,
    offset: usize,
) {
    if const { APPLY_ELU } {
        use BitReq::{Ignore, One};
        let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        device
            .main
            .begin(src.view())
            .fetch::<m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0f32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_narrow_split::<
                m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8, In % 8 / 4],
                m![In % 4],
            >()
            .vector_fp_unary((neg, FpUnaryOp::Exp))
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1.0f32))
            .vector_widen_concat::<
                m![{ Ext<H, RW> } = { N }, { PPartIn<In, Part> } / 8],
                m![In % 8],
            >()
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(dst.view_mut().tile::<
                Ext<H, RW>,
                N,
                m![{ Ext<H, RW> } = { N } #{!} ({ Ext<H, RW> }), { PPartIn<In, Part> }],
            >(offset));
    } else {
        device
            .main
            .begin(src.view())
            .fetch::<m![{ Ext<H, RW> } = { N }, { PSubK<In, Part> }], PFlitIn<In>>()
            .collect::<m![{ Ext<H, RW> } = { N }, { PSubK<In, Part> }], PFlitIn<In>>()
            .commit_trim::<PFlitIn<In>>()
            .commit_view(dst.view_mut().tile::<
                Ext<H, RW>,
                N,
                m![{ Ext<H, RW> } = { N } #{!} ({ Ext<H, RW> }), { PPartIn<In, Part> }],
            >(offset));
    }
}

/// 1-pass exact `ELU(x)` converting `f32` DM tensor `[Row, Within]` to `bf16` DM tensor.
fn elu_f32_to_bf16<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName, Tile: AxisName>(
    device: &mut Device,
    src: &DmTensor<
        f32,
        Chip,
        Pe4Cluster,
        PReduced<In, Out, Part, Blk, Tile>,
        m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
    >,
) -> DmTensor<
    bf16,
    Chip,
    Pe4Cluster,
    PReduced<In, Out, Part, Blk, Tile>,
    m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
> {
    use BitReq::{Ignore, One};
    let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    device
        .main
        .begin(src.view())
        .fetch::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
        .collect::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_narrow_split::<
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, Out % 8 / 4],
            m![Out % 4],
        >()
        .vector_fp_unary((neg, FpUnaryOp::Exp))
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1.0f32))
        .vector_widen_concat::<
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
            m![Out % 8],
        >()
        .vector_final()
        .cast::<bf16, m![Out % 8 # 16]>()
        .commit_trim::<m![Out % 8]>()
        .commit()
}

/// Hoisted single-TRF DM-sliding causal convolution over typed `(&body, &halo)` HBM tensors.
fn run_sliding_conv_pe4<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
>(
    device: &mut Device,
    conv: &PackedConvPe4<In, Out, Tap, Part, Blk>,
    body: HbmTensorView<'_, bf16, Chip, m![R, In]>,
    halo: HbmTensorView<'_, bf16, Chip, m![R, In]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Tap::SIZE == TAPS && H + 1 == TAPS);
        assert!(RW == MimiRg::<In, Out, Part, Blk, Tile>::SIZE);
        assert!(RW.is_multiple_of(H) && H < RW);
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
    };
    type Count<R, Tile> = Symbol<TilesPe4<R, Tile>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        Pe4Cluster,
        PReduced<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<
        f32,
        Chip,
        Pe4Cluster,
        PReduced<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }],
    > = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![{ PLanes<Out, Blk> }], m![Out % 8]>()
        .collect::<m![{ PLanes<Out, Blk> }], m![Out % 8]>()
        .to_vrf();
    drop(bias_dm);

    let w_dm: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        PSlices<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }, Tap, { PPartIn<In, Part> }],
    > = conv.weight.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        PSlices<In, Out, Part, Blk, Tile>,
        m![Out % 8],
        m![{ PLanes<Out, Blk> }, Tap, { PSubK<In, Part> }, { PFlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { PLanes<Out, Blk> }, Tap, { PSubK<In, Part> }], PFlitIn<In>>()
        .collect::<m![Out % 8, { PLanes<Out, Blk> }, Tap, { PSubK<In, Part> }], PFlitPad<In>>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == TilesPe4 * Tile`.
    let body_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, Tile, In]> =
        unsafe { body.reshape() };
    let halo_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, Tile, In]> =
        unsafe { halo.reshape() };
    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, Tile, Out]> = HbmTensor::new();

    for at in 0..TilesPe4::<R, Tile>::SIZE {
        let h_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![Tile % ({ PRows<In, Out, Part, Blk, Tile> }) = { H }, { PPartIn<In, Part> }],
        > = halo_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                Tile,
                In
            ]>(at)
            .tile::<PRow<In, Out, Part, Blk, Tile>, H, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                Tile / ({ PRows<In, Out, Part, Blk, Tile> }),
                Tile % ({ PRows<In, Out, Part, Blk, Tile> }) = { H } # ({ PRows<In, Out, Part, Blk, Tile> }),
                In
            ]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: same slice ownership and contiguous `H * Part` elements.
        let h_ext: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ Ext<H, RW> } = { H }, { PPartIn<In, Part> }],
        > = unsafe { h_dm.reshape() };

        let body_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = body_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);
        // SAFETY: same slice ownership and contiguous `RW * Part` elements.
        let b_ext: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ Ext<H, RW> } = { RW }, { PPartIn<In, Part> }],
        > = unsafe { body_dm.reshape() };

        let mut act_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ Ext<H, RW> }, { PPartIn<In, Part> }],
        > = DmTensor::new();
        copy_or_elu_into_ext::<In, Part, PSlices<In, Out, Part, Blk, Tile>, H, RW, H, PRE_ELU>(
            device,
            &h_ext,
            &mut act_dm,
            0,
        );
        drop(h_ext);
        copy_or_elu_into_ext::<In, Part, PSlices<In, Out, Part, Blk, Tile>, H, RW, RW, PRE_ELU>(
            device,
            &b_ext,
            &mut act_dm,
            H,
        );
        drop(b_ext);

        let mut col_ext: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![Tap, { Ext<H, RW> } = { RW }, { PPartIn<In, Part> }],
        > = DmTensor::new();
        #[unroll]
        for t in 0..TAPS {
            device
                .main
                .begin(act_dm.view().tile::<
                    Ext<H, RW>,
                    RW,
                    m![{ Ext<H, RW> } = { RW } # ({ Ext<H, RW> }), { PPartIn<In, Part> }],
                >(t))
                .fetch::<m![{ Ext<H, RW> } = { RW }, { PSubK<In, Part> }], PFlitIn<In>>()
                .collect::<m![{ Ext<H, RW> } = { RW }, { PSubK<In, Part> }], PFlitIn<In>>()
                .commit_trim::<PFlitIn<In>>()
                .commit_view(col_ext.view_mut().tile::<m![Tap], 1, m![
                    Tap = 1 #{!} Tap,
                    { Ext<H, RW> } = { RW },
                    { PPartIn<In, Part> }
                ]>(t));
        }
        drop(act_dm);

        // SAFETY: same slice ownership and contiguous `Tap * RW * Part` elements.
        let col: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![Tap, { PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = unsafe { col_ext.reshape() };

        let base_ve = device
            .main
            .begin(col.view())
            .fetch::<PTimeTap<In, Out, Tap, Part, Blk, Tile>, PFlitIn<In>>()
            .collect::<PTimeTap<In, Out, Tap, Part, Blk, Tile>, PFlitPad<In>>()
            .contract_outer::<PTimeTap<In, Out, Tap, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
            .contract_lane::<
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                m![Out % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);

        let result: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = if const { POST_ELU } {
            let biased: DmTensor<
                f32,
                Chip,
                Pe4Cluster,
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
            > = if const { HAS_BIAS } {
                base_ve
                    .vector_clip(ClipBinaryOpF32::Add, &bias)
                    .vector_final()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
            } else {
                base_ve.vector_final().commit_trim::<m![Out % 8]>().commit()
            };
            drop(col);
            elu_f32_to_bf16::<In, Out, Part, Blk, Tile>(device, &biased)
        } else if const { HAS_BIAS } {
            let out = base_ve
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col);
            out
        } else {
            let out = base_ve
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col);
            out
        };

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                Tile,
                Out
            ]>(at),
        );
    }

    // SAFETY: `TilesPe4 * Tile == R`.
    unsafe { output.reshape() }
}

/// 1-tap residual expand (`conv(hidden) + bias + res` in 1 VE pass, then 1-pass in-DM ELU).
fn run_expand_elu_pe4<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
>(
    device: &mut Device,
    conv: &PackedConvPe4<In, Out, EncTap1, Part, Blk>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    residual: &HbmTensor<bf16, Chip, m![R, Out]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        assert!(
            MimiRg::<In, Out, Part, Blk, Tile>::SIZE * Blk::SIZE + Blk::SIZE <= 2048,
            "res_vrf + bias must fit 2048 FP32 VRF slots"
        );
    };
    type Count<R, Tile> = Symbol<TilesPe4<R, Tile>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        Pe4Cluster,
        PReduced<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<
        f32,
        Chip,
        Pe4Cluster,
        PReduced<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }],
    > = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![{ PLanes<Out, Blk> }], m![Out % 8]>()
        .collect::<m![{ PLanes<Out, Blk> }], m![Out % 8]>()
        .to_vrf();
    drop(bias_dm);

    let w_dm: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        PSlices<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }, { PPartIn<In, Part> }],
    > = conv
        .weight
        .view()
        .tile::<m![EncTap1], 1, m![
            { PBlocks<Out, Blk> },
            { PChunks<In, Part> },
            { PWithin<Out, Blk> },
            EncTap1 = 1 # 1,
            { PPartIn<In, Part> }
        ]>(0)
        .to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        PSlices<In, Out, Part, Blk, Tile>,
        m![Out % 8],
        m![{ PLanes<Out, Blk> }, { PSubK<In, Part> }, { PFlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { PLanes<Out, Blk> }, { PSubK<In, Part> }], PFlitIn<In>>()
        .collect::<m![Out % 8, { PLanes<Out, Blk> }, { PSubK<In, Part> }], PFlitPad<In>>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == TilesPe4 * Tile`.
    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, Tile, In]> =
        unsafe { input.view().reshape() };
    let res_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, Tile, Out]> =
        unsafe { residual.view().reshape() };
    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, Tile, Out]> = HbmTensor::new();

    for at in 0..TilesPe4::<R, Tile>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = in_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);

        let res_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = res_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                Tile,
                Out
            ]>(at)
            .to_dm(&mut device.tdma);
        let res_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = device
            .sub
            .begin(res_dm.view())
            .fetch::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
            .to_vrf();
        drop(res_dm);

        let sum_f32: DmTensor<
            f32,
            Chip,
            Pe4Cluster,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = device
            .main
            .begin(col_dm.view())
            .fetch::<PTime1<In, Out, Part, Blk, Tile>, PFlitIn<In>>()
            .collect::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>>()
            .contract_outer::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
            .contract_lane::<
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                m![Out % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, Out % 8 / 4],
                m![Out % 4],
            >()
            .vector_fp_binary(FpBinaryOp::AddF, &bias)
            .vector_widen_concat::<
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                m![Out % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col_dm);
        drop(res_vrf);

        let result = elu_f32_to_bf16::<In, Out, Part, Blk, Tile>(device, &sum_f32);
        drop(sum_f32);

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                Tile,
                Out
            ]>(at),
        );
    }

    // SAFETY: `TilesPe4 * Tile == R`.
    unsafe { output.reshape() }
}

/// 4-PE launch wrapper for a single-TRF DM-sliding causal convolution `(&body, &halo) -> [R, Out]`.
#[derive(DeviceSend)]
pub struct SlidingConvPe4<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
> {
    pub conv: &'a PackedConvPe4<In, Out, Tap, Part, Blk>,
    pub tile: PhantomData<Tile>,
}

impl<
    X,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
> !Op<X>
    for SlidingConvPe4<'_, In, Out, Tap, Part, Blk, Tile, TAPS, H, RW, PRE_ELU, POST_ELU, HAS_BIAS>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const TAPS: usize,
    const H: usize,
    const RW: usize,
    const PRE_ELU: bool,
    const POST_ELU: bool,
    const HAS_BIAS: bool,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    >
    for SlidingConvPe4<'_, In, Out, Tap, Part, Blk, Tile, TAPS, H, RW, PRE_ELU, POST_ELU, HAS_BIAS>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        run_sliding_conv_pe4::<
            R,
            In,
            Out,
            Tap,
            Part,
            Blk,
            Tile,
            TAPS,
            H,
            RW,
            PRE_ELU,
            POST_ELU,
            HAS_BIAS,
        >(device, self.conv, body.view(), halo.view())
    }
}

/// Fused SEANet residual unit (`pre-ELU -> unit(Tap=3) -> post-ELU -> expand(+res) -> post-ELU`)
/// in ONE 4-PE launch.
#[derive(DeviceSend)]
pub struct StageUnitExpandPe4<
    'a,
    C: AxisName,
    HCh: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    UnitTile: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    ExpTile: AxisName,
    const RW_U: usize,
> {
    pub unit: &'a PackedConvPe4<C, HCh, EncTap3, UnitPart, UnitBlk>,
    pub expand: &'a PackedConvPe4<HCh, C, EncTap1, ExpPart, ExpBlk>,
    pub tiles: PhantomData<(UnitTile, ExpTile)>,
}

impl<
    X,
    C: AxisName,
    HCh: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    UnitTile: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    ExpTile: AxisName,
    const RW_U: usize,
> !Op<X>
    for StageUnitExpandPe4<'_, C, HCh, UnitPart, UnitBlk, UnitTile, ExpPart, ExpBlk, ExpTile, RW_U>
{
}

impl<
    'x,
    R: AxisName,
    C: AxisName,
    HCh: AxisName,
    UnitPart: AxisName,
    UnitBlk: AxisName,
    UnitTile: AxisName,
    ExpPart: AxisName,
    ExpBlk: AxisName,
    ExpTile: AxisName,
    const RW_U: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, C]>,
            &'x HbmTensor<bf16, Chip, m![R, C]>,
        ),
        E,
        &mut (),
    >
    for StageUnitExpandPe4<'_, C, HCh, UnitPart, UnitBlk, UnitTile, ExpPart, ExpBlk, ExpTile, RW_U>
{
    type Output = HbmTensor<bf16, Chip, m![R, C]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, C]>,
            &'x HbmTensor<bf16, Chip, m![R, C]>,
        ),
    ) -> Self::Output {
        let hidden = run_sliding_conv_pe4::<
            R,
            C,
            HCh,
            EncTap3,
            UnitPart,
            UnitBlk,
            UnitTile,
            3,
            2,
            RW_U,
            true,
            true,
            true,
        >(device, self.unit, body.view(), halo.view());
        run_expand_elu_pe4::<R, HCh, C, ExpPart, ExpBlk, ExpTile>(
            device,
            self.expand,
            &hidden,
            body,
        )
    }
}

// ============================================================================
// Optimized 256-Slice Chunk64 MimiTransformerPe4 (8 Layers, 1 Launch)
// ============================================================================

#[derive(Clone, Debug)]
struct Chunks64Pe4<F>(PhantomData<F>);

impl<F: AxisName> AxisName for Chunks64Pe4<F> {
    const NAME: Ident = Ident::new("Chunks64Pe4");
    const SIZE: usize = {
        assert!(F::SIZE.is_multiple_of(Chunk64::SIZE));
        F::SIZE / Chunk64::SIZE
    };
}
type ChunksF64<F> = Symbol<Chunks64Pe4<F>>;

type LnSlices64 = m![Chunk64, Hidden / 128];
type LnAllRed64 = m![Chunk64, LnGroups4];
type LnPart128 = m![Hidden % 128];

/// 256-slice `Chunk64` `LayerNorm` (`64 rows x 4 parts of 128`), zero-HBM all-reduce.
fn layer_norm_chunk64<F: AxisName>(
    device: &mut Device,
    norm: &NormPe4,
    input: &HbmTensor<bf16, Chip, m![F, Hidden]>,
) -> HbmTensor<bf16, Chip, m![F, Hidden]> {
    const N_F32: f32 = Hidden::SIZE as f32;

    let w_dm: DmTensor<bf16, Chip, Pe4Cluster, LnSlices64, LnPart128> =
        norm.weight.to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, Pe4Cluster, LnSlices64, LnPart128> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .to_vrf();
    drop(w_dm);

    let b_dm: DmTensor<bf16, Chip, Pe4Cluster, LnSlices64, LnPart128> =
        norm.bias.to_dm(&mut device.tdma);
    let b_vrf: VrfTensor<f32, Chip, Pe4Cluster, LnSlices64, LnPart128> = device
        .sub
        .begin(b_dm.view())
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .to_vrf();
    drop(b_dm);

    // SAFETY: `F == ChunksF64<F> * Chunk64`.
    let x_chunks: HbmTensorView<'_, bf16, Chip, m![{ ChunksF64<F> }, Chunk64, Hidden]> =
        unsafe { input.view().reshape() };
    let mut out_chunks: HbmTensor<bf16, Chip, m![{ ChunksF64<F> }, Chunk64, Hidden]> =
        HbmTensor::new();

    for chunk in 0..Chunks64Pe4::<F>::SIZE {
        let x_dm: DmTensor<bf16, Chip, Pe4Cluster, LnSlices64, LnPart128> = x_chunks
            .tile::<m![{ ChunksF64<F> }], 1, m![
                { ChunksF64<F> } = 1 # ({ ChunksF64<F> }),
                Chunk64,
                Hidden
            ]>(chunk)
            .to_dm(&mut device.tdma);

        let mean_red: DmTensor<f32, Chip, Pe4Cluster, LnAllRed64, m![1 # 8]> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
            .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(N_F32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<LnAllRed64, m![1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: `LnGroups4 == Hidden / 128 == 4`; every slice of a row holds the all-reduced mean.
        let mean_dm: DmTensor<f32, Chip, Pe4Cluster, LnSlices64, m![1 # 8]> =
            unsafe { mean_red.reshape() };
        let mean_vrf: VrfTensor<f32, Chip, Pe4Cluster, LnSlices64, m![1 # 8]> = device
            .sub
            .begin(mean_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(mean_dm);

        let var_red: DmTensor<f32, Chip, Pe4Cluster, LnAllRed64, m![1 # 8]> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(N_F32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<LnAllRed64, m![1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: every slice of a row holds the all-reduced variance.
        let var_dm: DmTensor<f32, Chip, Pe4Cluster, LnSlices64, m![1 # 8]> =
            unsafe { var_red.reshape() };
        let rstd_vrf: VrfTensor<f32, Chip, Pe4Cluster, LnSlices64, m![1 # 8]> = device
            .sub
            .begin(var_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(var_dm);

        let out_dm: DmTensor<bf16, Chip, Pe4Cluster, LnSlices64, LnPart128> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
            .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        drop(x_dm);
        drop(mean_vrf);
        drop(rstd_vrf);

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_chunks.view_mut().tile::<m![{ ChunksF64<F> }], 1, m![
                { ChunksF64<F> } = 1 #{!} ({ ChunksF64<F> }),
                Chunk64,
                Hidden
            ]>(chunk),
        );
    }
    // SAFETY: `ChunksF64<F> * Chunk64 == F`.
    unsafe { out_chunks.reshape() }
}

/// Zero-bias hoisted 1-pass dense projection (`Chunks == 1` or `Chunks > 1`), with optional fused
/// 1-pass VRF residual add (`RES`) or fused 1-pass `Gelu2x` (`GELU2X`).
fn run_dense_pe4<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const GELU2X: bool,
>(
    device: &mut Device,
    proj: &PackedDensePe4<In, Out, Part, Blk>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    residual: Option<&HbmTensor<bf16, Chip, m![R, Out]>>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        assert!(MimiRg::<In, Out, Part, Blk, Tile>::SIZE * Blk::SIZE <= 2048);
    };
    type Count<R, Tile> = Symbol<TilesPe4<R, Tile>>;

    let w_dm: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        PSlices<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }, { PPartIn<In, Part> }],
    > = proj.weight.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        PSlices<In, Out, Part, Blk, Tile>,
        m![Out % 8],
        m![{ PLanes<Out, Blk> }, { PSubK<In, Part> }, { PFlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { PLanes<Out, Blk> }, { PSubK<In, Part> }], PFlitIn<In>>()
        .collect::<m![Out % 8, { PLanes<Out, Blk> }, { PSubK<In, Part> }], PFlitPad<In>>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == TilesPe4 * Tile`.
    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, Tile, In]> =
        unsafe { input.view().reshape() };
    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, Tile, Out]> = HbmTensor::new();

    for at in 0..TilesPe4::<R, Tile>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = in_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);

        let result: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = if let Some(res) = residual {
            // SAFETY: `R == TilesPe4 * Tile`.
            let res_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, Tile, Out]> =
                unsafe { res.view().reshape() };
            let res_dm: DmTensor<
                bf16,
                Chip,
                Pe4Cluster,
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
            > = res_view
                .tile::<Count<R, Tile>, 1, m![
                    { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                    Tile,
                    Out
                ]>(at)
                .to_dm(&mut device.tdma);
            let res_vrf: VrfTensor<
                f32,
                Chip,
                Pe4Cluster,
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
            > = device
                .sub
                .begin(res_dm.view())
                .fetch::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
                .to_vrf();
            drop(res_dm);

            let out = device
                .main
                .begin(col_dm.view())
                .fetch::<PTime1<In, Out, Part, Blk, Tile>, PFlitIn<In>>()
                .collect::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>>()
                .contract_outer::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
                .contract_lane::<
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    PReduced<In, Out, Part, Blk, Tile>,
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(res_vrf);
            out
        } else if const { GELU2X } {
            device
                .main
                .begin(col_dm.view())
                .fetch::<PTime1<In, Out, Part, Blk, Tile>, PFlitIn<In>>()
                .collect::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>>()
                .contract_outer::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
                .contract_lane::<
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    PReduced<In, Out, Part, Blk, Tile>,
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, Out % 8 / 4],
                    m![Out % 4],
                >()
                .vector_stash()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    core::f32::consts::FRAC_1_SQRT_2,
                )
                .vector_fp_unary(FpUnaryOp::Erf)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul1),
                    BinaryArgMode::Mode10,
                    Stash,
                )
                .vector_widen_concat::<
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                    m![Out % 8],
                >()
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit()
        } else {
            device
                .main
                .begin(col_dm.view())
                .fetch::<PTime1<In, Out, Part, Blk, Tile>, PFlitIn<In>>()
                .collect::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>>()
                .contract_outer::<PTime1<In, Out, Part, Blk, Tile>, PFlitPad<In>, _, _, _>(&reg)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }]>()
                .contract_lane::<
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    PReduced<In, Out, Part, Blk, Tile>,
                    m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit()
        };
        drop(col_dm);

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                Tile,
                Out
            ]>(at),
        );
    }

    // SAFETY: `TilesPe4 * Tile == R`.
    unsafe { output.reshape() }
}

type RopeSlices64 = m![[Heads8, Chunk64 / 2] # 256];

/// 256-slice `Chunk64` SplitHalf RoPE rotating `(q, k)` together per chunk so `cos`/`sin` VRF
/// tables are loaded once instead of twice per layer.
fn mimi_qk_rope_chunk64<F: AxisName>(
    device: &mut Device,
    q: &HbmTensor<bf16, Chip, m![F, Heads8, Head64]>,
    k: &HbmTensor<bf16, Chip, m![F, Heads8, Head64]>,
    cos: &HbmTensor<bf16, Chip, m![Frames256, HalfHead32]>,
    sin: &HbmTensor<bf16, Chip, m![Frames256, HalfHead32]>,
) -> (
    HbmTensor<bf16, Chip, m![F, Heads8, Head64]>,
    HbmTensor<bf16, Chip, m![F, Heads8, Head64]>,
) {
    // SAFETY: `F == ChunksF64<F> * Chunk64` and `Frames256 == MaxChunks64 * Chunk64`.
    let q_chunks: HbmTensorView<'_, bf16, Chip, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> =
        unsafe { q.view().reshape() };
    let k_chunks: HbmTensorView<'_, bf16, Chip, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> =
        unsafe { k.view().reshape() };
    let cos_chunks: HbmTensorView<'_, bf16, Chip, m![MaxChunks64, Chunk64, HalfHead32]> =
        unsafe { cos.view().reshape() };
    let sin_chunks: HbmTensorView<'_, bf16, Chip, m![MaxChunks64, Chunk64, HalfHead32]> =
        unsafe { sin.view().reshape() };
    let mut q_out: HbmTensor<bf16, Chip, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> =
        HbmTensor::new();
    let mut k_out: HbmTensor<bf16, Chip, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> =
        HbmTensor::new();

    let rotate_chunk = |device: &mut Device,
                        in_chunks: &HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ ChunksF64<F> }, Chunk64, Heads8, Head64],
    >,
                        out_chunks: &mut HbmTensor<
        bf16,
        Chip,
        m![{ ChunksF64<F> }, Chunk64, Heads8, Head64],
    >,
                        chunk: usize,
                        cos_vrf: &VrfTensor<
        f32,
        Chip,
        Pe4Cluster,
        RopeSlices64,
        m![Chunk64 % 2, HalfHead32],
    >,
                        sin_vrf: &VrfTensor<
        f32,
        Chip,
        Pe4Cluster,
        RopeSlices64,
        m![Chunk64 % 2, HalfHead32],
    >| {
        let x_dm: DmTensor<bf16, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, Head64]> =
            in_chunks
                .tile::<m![{ ChunksF64<F> }], 1, m![
                    { ChunksF64<F> } = 1 # ({ ChunksF64<F> }),
                    Chunk64,
                    Heads8,
                    Head64
                ]>(chunk)
                .to_dm(&mut device.tdma);
        // SAFETY: `Head64 == TwoHalves * HalfHead32`.
        let x_halves: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            RopeSlices64,
            m![Chunk64 % 2, TwoHalves, HalfHead32],
        > = unsafe { x_dm.reshape() };

        let hi_sin_dm: DmTensor<f32, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, HalfHead32]> =
            device
                .main
                .begin(x_halves.view().tile::<m![TwoHalves], 1, m![
                    Chunk64 % 2,
                    TwoHalves = 1 # 2,
                    HalfHead32
                ]>(1))
                .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Chunk64 % 2, HalfHead32 / 4], m![HalfHead32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
                .vector_widen_concat::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_final()
                .commit_trim::<m![HalfHead32 % 8]>()
                .commit();
        let hi_sin_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            RopeSlices64,
            m![Chunk64 % 2, HalfHead32],
        > = device
            .sub
            .begin(hi_sin_dm.view())
            .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .to_vrf();
        drop(hi_sin_dm);

        let lo_sin_dm: DmTensor<f32, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, HalfHead32]> =
            device
                .main
                .begin(x_halves.view().tile::<m![TwoHalves], 1, m![
                    Chunk64 % 2,
                    TwoHalves = 1 # 2,
                    HalfHead32
                ]>(0))
                .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Chunk64 % 2, HalfHead32 / 4], m![HalfHead32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
                .vector_widen_concat::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_final()
                .commit_trim::<m![HalfHead32 % 8]>()
                .commit();
        let lo_sin_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            RopeSlices64,
            m![Chunk64 % 2, HalfHead32],
        > = device
            .sub
            .begin(lo_sin_dm.view())
            .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .to_vrf();
        drop(lo_sin_dm);

        let mut out_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            RopeSlices64,
            m![Chunk64 % 2, TwoHalves, HalfHead32],
        > = DmTensor::new();

        device
            .main
            .begin(x_halves.view().tile::<m![TwoHalves], 1, m![
                Chunk64 % 2,
                TwoHalves = 1 # 2,
                HalfHead32
            ]>(0))
            .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Chunk64 % 2, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
            .vector_fp_binary(FpBinaryOp::SubF, &hi_sin_vrf)
            .vector_widen_concat::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(out_dm.view_mut().tile::<m![TwoHalves], 1, m![
                Chunk64 % 2,
                TwoHalves = 1 #{!} 2,
                HalfHead32
            ]>(0));

        device
            .main
            .begin(x_halves.view().tile::<m![TwoHalves], 1, m![
                Chunk64 % 2,
                TwoHalves = 1 # 2,
                HalfHead32
            ]>(1))
            .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Chunk64 % 2, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &lo_sin_vrf)
            .vector_widen_concat::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(out_dm.view_mut().tile::<m![TwoHalves], 1, m![
                Chunk64 % 2,
                TwoHalves = 1 #{!} 2,
                HalfHead32
            ]>(1));

        drop(x_halves);
        drop(hi_sin_vrf);
        drop(lo_sin_vrf);

        // SAFETY: `TwoHalves * HalfHead32 == Head64`.
        let out_flat: DmTensor<bf16, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, Head64]> =
            unsafe { out_dm.reshape() };
        out_flat.view().to_hbm_view(
            &mut device.tdma,
            out_chunks.view_mut().tile::<m![{ ChunksF64<F> }], 1, m![
                { ChunksF64<F> } = 1 #{!} ({ ChunksF64<F> }),
                Chunk64,
                Heads8,
                Head64
            ]>(chunk),
        );
    };

    for chunk in 0..Chunks64Pe4::<F>::SIZE {
        let cos_dm: DmTensor<bf16, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, HalfHead32]> =
            cos_chunks
                .tile::<m![MaxChunks64], 1, m![MaxChunks64 = 1 # 4, Chunk64, HalfHead32]>(chunk)
                .to_dm(&mut device.tdma);
        let cos_vrf: VrfTensor<f32, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, HalfHead32]> =
            device
                .sub
                .begin(cos_dm.view())
                .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf();
        drop(cos_dm);

        let sin_dm: DmTensor<bf16, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, HalfHead32]> =
            sin_chunks
                .tile::<m![MaxChunks64], 1, m![MaxChunks64 = 1 # 4, Chunk64, HalfHead32]>(chunk)
                .to_dm(&mut device.tdma);
        let sin_vrf: VrfTensor<f32, Chip, Pe4Cluster, RopeSlices64, m![Chunk64 % 2, HalfHead32]> =
            device
                .sub
                .begin(sin_dm.view())
                .fetch::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Chunk64 % 2, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf();
        drop(sin_dm);

        rotate_chunk(device, &q_chunks, &mut q_out, chunk, &cos_vrf, &sin_vrf);
        rotate_chunk(device, &k_chunks, &mut k_out, chunk, &cos_vrf, &sin_vrf);
        drop(cos_vrf);
        drop(sin_vrf);
    }

    // SAFETY: `ChunksF64<F> * Chunk64 == F`.
    unsafe { (q_out.reshape(), k_out.reshape()) }
}

type AttnSlicesFull<F> = m![[Heads / 64, F / ({ Symbol<<F as MimiChunk64Span>::QRow> })] # 256];
type AttnQRow<F> = m![F % ({ Symbol<<F as MimiChunk64Span>::QRow> })];
type AttnQRow8<F> = m![F % ({ Symbol<<F as MimiChunk64Span>::QRow> }) # 8];
type AttnKey<F> = Symbol<<F as MimiChunk64Span>::Key>;

/// Single-pass 256-slice full-sequence causal attention (`8 heads x 32 query groups`), eliminating
/// all Chunk64 online-softmax merges and reloading `K`/`V` only once per layer.
fn mimi_causal_attention_1pass<F: MimiChunk64Span>(
    device: &mut Device,
    q: &HbmTensor<bf16, Chip, m![F, Heads]>,
    k: &HbmTensor<bf16, Chip, m![F, Heads]>,
    v: &HbmTensor<bf16, Chip, m![F, Heads]>,
    causal: &HbmTensor<bf16, Chip, m![F, { AttnKey<F> }]>,
) -> HbmTensor<bf16, Chip, m![F, Heads]> {
    // SAFETY: `F::Key::SIZE == F::SIZE`.
    let k_key: HbmTensorView<'_, bf16, Chip, m![{ AttnKey<F> }, Heads]> =
        unsafe { k.view().reshape() };
    let v_key: HbmTensorView<'_, bf16, Chip, m![{ AttnKey<F> }, Heads]> =
        unsafe { v.view().reshape() };

    let mask_dm: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![{ AttnQRow<F> }, { AttnKey<F> }],
    > = causal.to_dm(&mut device.tdma);
    let mask_vrf: VrfTensor<
        f32,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![{ AttnQRow<F> }, { AttnKey<F> }],
    > = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
        .to_vrf();
    drop(mask_dm);

    let k_dm: DmTensor<bf16, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnKey<F> }, Heads % 64]> =
        k_key.to_dm(&mut device.tdma);
    let k_trf: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![{ AttnKey<F> } % 8],
        m![{ AttnKey<F> } / 8, Heads % 64 / 16, Heads % 16 # 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![{ AttnKey<F> } % 8, { AttnKey<F> } / 8, Heads % 64 / 16], m![Heads % 16]>()
        .collect::<m![{ AttnKey<F> } % 8, { AttnKey<F> } / 8, Heads % 64 / 16], m![Heads % 16 # 16]>()
        .to_trf();
    drop(k_dm);

    let q_dm: DmTensor<bf16, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnQRow<F> }, Heads % 64]> =
        q.to_dm(&mut device.tdma);

    let scores: DmTensor<f32, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnQRow<F> }, { AttnKey<F> }]> =
        device
            .main
            .begin(q_dm.view())
            .fetch::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8, Heads % 64 / 16], m![Heads % 16]>()
            .collect::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8, Heads % 64 / 16], m![Heads % 16 # 16]>()
            .contract_outer::<
                m![{ AttnQRow<F> }, { AttnKey<F> } / 8, Heads % 64 / 16],
                m![Heads % 16 # 16],
                _,
                _,
                _,
            >(&k_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8]>()
            .contract_lane::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
            .vector_final()
            .commit_trim::<m![{ AttnKey<F> } % 8]>()
            .commit();
    drop(q_dm);
    drop(k_trf);
    drop(mask_vrf);

    let max_dm: DmTensor<f32, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnQRow<F> }, 1 # 8]> =
        device
            .main
            .begin(scores.view())
            .fetch::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
            .collect::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ AttnQRow<F> }, { AttnKey<F> } / 4], m![{ AttnKey<F> } % 4]>(
            )
            .vector_intra_slice_reduce::<F::Key, m![{ AttnQRow<F> }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    let max_vrf: VrfTensor<f32, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnQRow<F> }, 1 # 8]> =
        device
            .sub
            .begin(max_dm.view())
            .fetch::<m![{ AttnQRow<F> }], m![1 # 8]>()
            .collect::<m![{ AttnQRow<F> }], m![1 # 8]>()
            .to_vrf();
    drop(max_dm);

    let probs: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![{ AttnQRow<F> }, { AttnKey<F> }],
    > = device
        .main
        .begin(scores.view())
        .fetch::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
        .collect::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ AttnQRow<F> }, { AttnKey<F> } / 4], m![{ AttnKey<F> } % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ AttnKey<F> } % 8 # 16]>()
        .commit_trim::<m![{ AttnKey<F> } % 8]>()
        .commit();
    drop(scores);
    drop(max_vrf);

    let mass_dm: DmTensor<f32, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnQRow<F> }, 1 # 8]> =
        device
            .main
            .begin(probs.view())
            .fetch::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ AttnQRow<F> }, { AttnKey<F> } / 8], m![{ AttnKey<F> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ AttnQRow<F> }, { AttnKey<F> } / 4], m![{ AttnKey<F> } % 4]>(
            )
            .vector_intra_slice_reduce::<F::Key, m![{ AttnQRow<F> }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6_f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    let mass_vrf: VrfTensor<f32, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnQRow8<F> }, 1 # 8]> =
        device
            .sub
            .begin(mass_dm.view())
            .fetch::<m![{ AttnQRow8<F> }], m![1 # 8]>()
            .collect::<m![{ AttnQRow8<F> }], m![1 # 8]>()
            .to_vrf();
    drop(mass_dm);

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![{ AttnQRow8<F> }],
        m![{ AttnKey<F> } / 16, { AttnKey<F> } % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![{ AttnQRow8<F> }, { AttnKey<F> } / 16], m![{ AttnKey<F> } % 16]>()
        .collect::<m![{ AttnQRow8<F> }, { AttnKey<F> } / 16], m![{ AttnKey<F> } % 16]>()
        .to_trf();
    drop(probs);

    let v_dm: DmTensor<bf16, Chip, Pe4Cluster, AttnSlicesFull<F>, m![{ AttnKey<F> }, Heads % 64]> =
        v_key.to_dm(&mut device.tdma);
    let norm_f32: DmTensor<
        f32,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![Heads % 64 / 32, { AttnQRow8<F> }, Heads % 32],
    > = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Heads % 64 / 32, { AttnKey<F> }], m![Heads % 32]>()
        .collect::<m![Heads % 64 / 32, { AttnKey<F> }, Heads % 32 / 16], m![Heads % 16]>()
        .contract_outer::<m![Heads % 64 / 32, { AttnKey<F> }], m![Heads % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Heads % 32]>()
        .contract_time::<m![Heads % 64 / 32]>()
        .contract_lane::<
            m![Heads % 64 / 32, { AttnQRow8<F> }, Heads % 32 / 8],
            m![Heads % 8],
        >(LaneMode::Sequential)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Heads % 64 / 32, { AttnQRow8<F> }, Heads % 32 / 4],
            m![Heads % 4],
        >()
        .vector_fp_div(&mass_vrf)
        .vector_widen_concat::<
            m![Heads % 64 / 32, { AttnQRow8<F> }, Heads % 32 / 8],
            m![Heads % 8],
        >()
        .vector_final()
        .commit_trim::<m![Heads % 8]>()
        .commit();
    drop(v_dm);
    drop(probs_trf);
    drop(mass_vrf);

    let out_dm: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        AttnSlicesFull<F>,
        m![{ AttnQRow<F> }, Heads % 64],
    > = device
        .main
        .begin(norm_f32.view())
        .fetch::<m![{ AttnQRow<F> }, Heads % 64 / 32, Heads % 32 / 8], m![Heads % 8]>()
        .collect::<m![{ AttnQRow<F> }, Heads % 64 / 32, Heads % 32 / 8], m![Heads % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Heads % 8 # 16]>()
        .commit_trim::<m![Heads % 8]>()
        .commit();
    drop(norm_f32);
    out_dm.to_hbm(&mut device.tdma)
}

fn run_mimi_layer_pe4<F: MimiChunk64Span>(
    device: &mut Device,
    tr: &TransformerWeightsPe4,
    layer: &MimiLayerPe4,
    x: &HbmTensor<bf16, Chip, m![F, Hidden]>,
) -> HbmTensor<bf16, Chip, m![F, Hidden]> {
    let normed = layer_norm_chunk64::<F>(device, &layer.input_layernorm, x);
    let q_raw = run_dense_pe4::<F, Hidden, Heads, Part64, Blk64, Chunk64, false>(
        device, &layer.q, &normed, None,
    );
    let k_raw = run_dense_pe4::<F, Hidden, Heads, Part64, Blk64, Chunk64, false>(
        device, &layer.k, &normed, None,
    );
    let v = run_dense_pe4::<F, Hidden, Heads, Part64, Blk64, Chunk64, false>(
        device, &layer.v, &normed, None,
    );
    drop(normed);

    // SAFETY: `Heads8 * Head64 == Heads`.
    let q_h: HbmTensor<bf16, Chip, m![F, Heads8, Head64]> = unsafe { q_raw.reshape() };
    let k_h: HbmTensor<bf16, Chip, m![F, Heads8, Head64]> = unsafe { k_raw.reshape() };
    let (q_rot, k_rot) = mimi_qk_rope_chunk64::<F>(device, &q_h, &k_h, &tr.rope_cos, &tr.rope_sin);
    let q: HbmTensor<bf16, Chip, m![F, Heads]> = unsafe { q_rot.reshape() };
    let k: HbmTensor<bf16, Chip, m![F, Heads]> = unsafe { k_rot.reshape() };
    drop(q_h);
    drop(k_h);

    let attended = mimi_causal_attention_1pass::<F>(device, &q, &k, &v, F::causal_mask(tr));
    drop(q);
    drop(k);
    drop(v);
    let x_mid = run_dense_pe4::<F, Heads, Hidden, Part64, Blk64, Chunk64, false>(
        device,
        &layer.o_proj,
        &attended,
        Some(x),
    );
    drop(attended);

    let normed2 = layer_norm_chunk64::<F>(device, &layer.post_attention_layernorm, &x_mid);
    let act = run_dense_pe4::<F, Hidden, Inner, Part128, Blk64, Chunk64, true>(
        device, &layer.fc1, &normed2, None,
    );
    drop(normed2);
    run_dense_pe4::<F, Inner, Hidden, Part128, Blk64, Chunk64, false>(
        device,
        &layer.fc2,
        &act,
        Some(&x_mid),
    )
}

/// All 8 `MimiLayerPe4`s in ONE single 4-PE launch over `F` (`128`, `192`, or `256`) frames.
#[derive(DeviceSend)]
pub struct MimiTransformerPe4<'a, F: MimiChunk64Span> {
    pub weights: &'a TransformerWeightsPe4,
    pub frames: PhantomData<F>,
}

impl<F: MimiChunk64Span, X> !Op<X> for MimiTransformerPe4<'_, F> {}

impl<'x, F: MimiChunk64Span, E> Module<&'x HbmTensor<bf16, Chip, m![F, Hidden]>, E, &mut ()>
    for MimiTransformerPe4<'_, F>
{
    type Output = HbmTensor<bf16, Chip, m![F, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![F, Hidden]>,
    ) -> Self::Output {
        let tr = self.weights;
        let mut x = run_mimi_layer_pe4::<F>(device, tr, &tr.layers[0], input);
        #[unroll]
        for idx in 1..LAYERS {
            x = run_mimi_layer_pe4::<F>(device, tr, &tr.layers[idx], &x);
        }
        x
    }
}

// ============================================================================
// Downsample + In-Device 16-Codebook RVQ (`RvqPe4`)
// ============================================================================

/// Projects `[C, HiddenOut(512)] -> ([C, Code(256)] f32, [C, Code(256)] bf16)` in 1 pass per tile.
fn run_ac_proj_pe4<C: AxisName>(
    device: &mut Device,
    proj: &PackedDensePe4<HiddenOut, Code, Part32, Blk32>,
    latents: &HbmTensor<bf16, Chip, m![C, HiddenOut]>,
) -> (
    HbmTensor<f32, Chip, m![C, Code]>,
    HbmTensor<bf16, Chip, m![C, Code]>,
) {
    type Count<C> = Symbol<TilesPe4<C, Tile32>>;
    type Sl = PSlices<HiddenOut, Code, Part32, Blk32, Tile32>;
    type Red = PReduced<HiddenOut, Code, Part32, Blk32, Tile32>;
    type Row = PRow<HiddenOut, Code, Part32, Blk32, Tile32>;
    type Time = PTime1<HiddenOut, Code, Part32, Blk32, Tile32>;

    let w_dm: DmTensor<
        bf16,
        Chip,
        Pe4Cluster,
        Sl,
        m![{ PWithin<Code, Blk32> }, { PPartIn<HiddenOut, Part32> }],
    > = proj.weight.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        Sl,
        m![Code % 8],
        m![{ PLanes<Code, Blk32> }, { PSubK<HiddenOut, Part32> }, { PFlitPad<HiddenOut> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Code % 8, { PLanes<Code, Blk32> }, { PSubK<HiddenOut, Part32> }], PFlitIn<HiddenOut>>()
        .collect::<m![Code % 8, { PLanes<Code, Blk32> }, { PSubK<HiddenOut, Part32> }], PFlitPad<HiddenOut>>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `C == TilesPe4<C, Tile32> * Tile32`.
    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<C> }, Tile32, HiddenOut]> =
        unsafe { latents.view().reshape() };
    let mut out_f32: HbmTensor<f32, Chip, m![{ Count<C> }, Tile32, Code]> = HbmTensor::new();
    let mut out_bf16: HbmTensor<bf16, Chip, m![{ Count<C> }, Tile32, Code]> = HbmTensor::new();

    for at in 0..TilesPe4::<C, Tile32>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            Sl,
            m![{ Row }, { PPartIn<HiddenOut, Part32> }],
        > = in_view
            .tile::<Count<C>, 1, m![{ Count<C> } = 1 # ({ Count<C> }), Tile32, HiddenOut]>(at)
            .to_dm(&mut device.tdma);
        let f32_dm: DmTensor<f32, Chip, Pe4Cluster, Red, m![{ Row }, { PWithin<Code, Blk32> }]> =
            device
                .main
                .begin(col_dm.view())
                .fetch::<Time, PFlitIn<HiddenOut>>()
                .collect::<Time, PFlitPad<HiddenOut>>()
                .contract_outer::<Time, PFlitPad<HiddenOut>, _, _, _>(&reg)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row }, { PLanes<Code, Blk32> }]>()
                .contract_lane::<m![{ Row }, { PLanes<Code, Blk32> }], m![Code % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![{ Row }, { PLanes<Code, Blk32> }]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Code % 8]>()
                .commit();
        drop(col_dm);
        f32_dm.view().to_hbm_view(
            &mut device.tdma,
            out_f32
                .view_mut()
                .tile::<Count<C>, 1, m![{ Count<C> } = 1 #{!} ({ Count<C> }), Tile32, Code]>(at),
        );
        let bf16_dm: DmTensor<bf16, Chip, Pe4Cluster, Red, m![{ Row }, { PWithin<Code, Blk32> }]> =
            device
                .main
                .begin(f32_dm.view())
                .fetch::<m![{ Row }, { PLanes<Code, Blk32> }], m![Code % 8]>()
                .collect::<m![{ Row }, { PLanes<Code, Blk32> }], m![Code % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Code % 8 # 16]>()
                .commit_trim::<m![Code % 8]>()
                .commit();
        drop(f32_dm);
        bf16_dm.view().to_hbm_view(
            &mut device.tdma,
            out_bf16
                .view_mut()
                .tile::<Count<C>, 1, m![{ Count<C> } = 1 #{!} ({ Count<C> }), Tile32, Code]>(at),
        );
    }
    // SAFETY: `TilesPe4<C, Tile32> * Tile32 == C`.
    unsafe { (out_f32.reshape(), out_bf16.reshape()) }
}

type RvqSlices = m![Entries / 64, Code / 32];
type RvqScoreSlices = m![Entries / 64, 1 # 8];
type RvqOutSlices<C> = m![C / 8 # 256];

/// Scores `[C, 256] @ [256, 2048] + bias` with 1x zero-replicated codebook weights across all 256
/// slices and performs 2-stage intra-slice FP32 order-preserving `i32` argmax across all `C` frames.
fn score_and_argmax_all<C: AxisName>(
    device: &mut Device,
    rvq: &RvqWeightsPe4,
    group: usize,
    x_hbm: &HbmTensor<bf16, Chip, m![C, Code]>,
    ranks_vrf: &VrfTensor<i32, Chip, Pe4Cluster, RvqScoreSlices, m![Entries % 64, 1 # 8]>,
) -> DmTensor<i32, Chip, Pe4Cluster, RvqOutSlices<C>, m![C % 8]> {
    use BitReq::{Ignore, One, Zero};
    let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);
    let not_zero = TagGuard::matches([Ignore, Zero, Ignore, Ignore]);

    let x_dm: DmTensor<bf16, Chip, Pe4Cluster, RvqSlices, m![C, Code % 32]> =
        x_hbm.to_dm(&mut device.tdma);
    let x_trf: TrfTensor<
        bf16,
        Chip,
        Pe4Cluster,
        RvqSlices,
        m![C % 8],
        m![C / 8, Code % 32 / 16, Code % 16 # 16],
    > = device
        .sub
        .begin(x_dm.view())
        .fetch::<m![C % 8, C / 8, Code % 32 / 16], m![Code % 16]>()
        .collect::<m![C % 8, C / 8, Code % 32 / 16], m![Code % 16 # 16]>()
        .to_trf();
    drop(x_dm);

    let w_dm: DmTensor<bf16, Chip, Pe4Cluster, RvqSlices, m![Entries % 64, Code % 32]> = rvq
        .codebook_weights
        .view()
        .tile::<m![Groups16], 1, m![
            Groups16 = 1 # 16,
            Entries / 64,
            Code / 32,
            Entries % 64,
            Code % 32
        ]>(group)
        .to_dm(&mut device.tdma);

    let b_dm: DmTensor<f32, Chip, Pe4Cluster, RvqScoreSlices, m![Entries % 64, 1 # 8]> = rvq
        .codebook_biases
        .view()
        .tile::<m![Groups16], 1, m![Groups16 = 1 # 16, Entries / 64, Entries % 64, 1 # 8]>(group)
        .to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4Cluster, RvqScoreSlices, m![Entries % 64, 1 # 8]> =
        device
            .sub
            .begin(b_dm.view())
            .fetch::<m![Entries % 64], m![1 # 8]>()
            .collect::<m![Entries % 64], m![1 # 8]>()
            .to_vrf();
    drop(b_dm);

    let scores: DmTensor<f32, Chip, Pe4Cluster, RvqScoreSlices, m![Entries % 64, C]> = device
        .main
        .begin(w_dm.view())
        .fetch::<m![Entries % 64, C / 8, Code % 32 / 16], m![Code % 16]>()
        .collect::<m![Entries % 64, C / 8, Code % 32 / 16], m![Code % 16 # 16]>()
        .contract_outer::<m![Entries % 64, C / 8, Code % 32 / 16], m![Code % 16 # 16], _, _, _>(
            &x_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Entries % 64, C / 8]>()
        .contract_lane::<m![Entries % 64, C / 8], m![C % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<RvqScoreSlices, m![Entries % 64, C / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Entries % 64, C / 8, C % 8 / 4], m![C % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
        .vector_widen_concat::<m![Entries % 64, C / 8], m![C % 8]>()
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit();
    drop(w_dm);
    drop(x_trf);
    drop(bias_vrf);

    let local_max: DmTensor<i32, Chip, Pe4Cluster, RvqScoreSlices, m![C]> = device
        .main
        .begin(scores.view())
        .fetch::<m![C / 8, Entries % 64], m![C % 8]>()
        .collect::<m![C / 8, Entries % 64], m![C % 8]>()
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
            Branched::imm(zero, 0i32).imm(not_zero, -2048i32),
        )
        .vector_fxp(FxpBinaryOp::AddFxp, ranks_vrf)
        .vector_narrow_split::<m![C / 8, Entries % 64, C % 8 / 4], m![C % 4]>()
        .vector_intra_slice_reduce::<Entries, m![C / 4], m![C % 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_concat::<m![C / 8], m![C % 8]>()
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit();
    drop(scores);

    let local_hbm: HbmTensor<i32, Chip, m![Entries / 64, C]> = local_max.to_hbm(&mut device.tdma);
    let local_dm: DmTensor<i32, Chip, Pe4Cluster, RvqOutSlices<C>, m![Entries / 64, C % 8]> =
        local_hbm.to_dm(&mut device.tdma);
    drop(local_hbm);

    let picked_key: DmTensor<i32, Chip, Pe4Cluster, RvqOutSlices<C>, m![C % 8]> = device
        .main
        .begin(local_dm.view())
        .fetch::<m![Entries / 64], m![C % 8]>()
        .collect::<m![Entries / 64], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Entries / 64, C % 8 / 4], m![C % 4]>()
        .vector_intra_slice_reduce::<Entries, m![C % 8 / 4], m![C % 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_concat::<m![1], m![C % 8]>()
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit();
    drop(local_dm);

    device
        .main
        .begin(picked_key.view())
        .fetch::<m![1], m![C % 8]>()
        .collect::<m![1], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 2047i32)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { Entries::SIZE as i32 - 1 },
        )
        .vector_final()
        .commit_trim::<m![C % 8]>()
        .commit()
}

/// Runs all 16 RVQ codebooks in-device on `latents: [C, 512]` -> `[Groups16, C]` i32, keeping FP32
/// residuals DM-resident across all 15 acoustic codebooks and doing ONE `C`-slice gather per group.
fn run_rvq_pe4<C: AxisName>(
    device: &mut Device,
    rvq: &RvqWeightsPe4,
    latents: &HbmTensor<bf16, Chip, m![C, HiddenOut]>,
) -> HbmTensor<i32, Chip, m![Groups16, C]> {
    type FrameSlices<C> = m![C # 256];

    let mut out_codes: HbmTensor<i32, Chip, m![Groups16, C]> = HbmTensor::new();

    let ranks_dm: DmTensor<i32, Chip, Pe4Cluster, RvqScoreSlices, m![Entries % 64, 1 # 8]> =
        rvq.ranks.to_dm(&mut device.tdma);
    let ranks_vrf: VrfTensor<i32, Chip, Pe4Cluster, RvqScoreSlices, m![Entries % 64, 1 # 8]> =
        device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Entries % 64], m![1 # 8]>()
            .collect::<m![Entries % 64], m![1 # 8]>()
            .to_vrf();
    drop(ranks_dm);

    // Group 0 (semantic): sem_proj -> codebook[0]
    {
        let sem_x = run_dense_pe4::<C, HiddenOut, Code, Part32, Blk32, Tile32, false>(
            device,
            &rvq.sem_proj,
            latents,
            None,
        );
        let code_dm = score_and_argmax_all::<C>(device, rvq, 0, &sem_x, &ranks_vrf);
        drop(sem_x);
        code_dm.view().to_hbm_view(
            &mut device.tdma,
            out_codes
                .view_mut()
                .tile::<m![Groups16], 1, m![Groups16 = 1 #{!} 16, C]>(0),
        );
    }

    // Groups 1..16 (acoustic): ac_proj -> DM-resident FP32 residual (`1 KB/slice` on `C` slices).
    let (res_f32_hbm, res_bf16_flat) = run_ac_proj_pe4::<C>(device, &rvq.ac_proj, latents);
    let mut res_f32_dm: DmTensor<f32, Chip, Pe4Cluster, FrameSlices<C>, m![Code]> =
        res_f32_hbm.to_dm(&mut device.tdma);
    drop(res_f32_hbm);
    let mut res_bf16_hbm: HbmTensor<bf16, Chip, m![C, Code]> = res_bf16_flat;

    for g in 1..GROUPS - 1 {
        let code_dm = score_and_argmax_all::<C>(device, rvq, g, &res_bf16_hbm, &ranks_vrf);
        code_dm.view().to_hbm_view(
            &mut device.tdma,
            out_codes
                .view_mut()
                .tile::<m![Groups16], 1, m![Groups16 = 1 #{!} 16, C]>(g),
        );

        let base_dm: DmTensor<i32, Chip, Pe4Cluster, RvqOutSlices<C>, m![1 # 8]> = rvq
            .group_bases
            .view()
            .tile::<m![Groups16], 1, m![Groups16 = 1 # 16, 1 # 8]>(g)
            .to_dm(&mut device.tdma);
        let base_vrf: VrfTensor<i32, Chip, Pe4Cluster, RvqOutSlices<C>, m![1 # 8]> = device
            .sub
            .begin(base_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(base_dm);

        let off_dm: DmTensor<i32, Chip, Pe4Cluster, RvqOutSlices<C>, m![C % 8]> = device
            .main
            .begin(code_dm.view())
            .fetch::<m![1], m![C % 8]>()
            .collect::<m![1], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf)
            .vector_fxp(FxpBinaryOp::LeftShift, 9)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        drop(base_vrf);
        drop(code_dm);

        let offsets_flat: HbmTensor<i32, Chip, m![C]> = off_dm.to_hbm(&mut device.tdma);
        let gathered_dm: DmTensor<bf16, Chip, Pe4Cluster, FrameSlices<C>, m![Code]> = rvq
            .entries
            .gather::<m![Stored], m![Code]>()
            .by_byte_offsets(&offsets_flat)
            .to_dm(&mut device.tdma);
        drop(offsets_flat);
        let ent_vrf: VrfTensor<f32, Chip, Pe4Cluster, FrameSlices<C>, m![Code]> = device
            .sub
            .begin(gathered_dm.view())
            .fetch::<m![Code / 8], m![Code % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Code / 8], m![Code % 8]>()
            .to_vrf();
        drop(gathered_dm);

        res_f32_dm = device
            .main
            .begin(res_f32_dm.view())
            .fetch::<m![Code / 8], m![Code % 8]>()
            .collect::<m![Code / 8], m![Code % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Code / 4], m![Code % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &ent_vrf)
            .vector_widen_concat::<m![Code / 8], m![Code % 8]>()
            .vector_final()
            .commit_trim::<m![Code % 8]>()
            .commit();
        drop(ent_vrf);

        let next_bf16_dm: DmTensor<bf16, Chip, Pe4Cluster, FrameSlices<C>, m![Code]> = device
            .main
            .begin(res_f32_dm.view())
            .fetch::<m![Code / 8], m![Code % 8]>()
            .collect::<m![Code / 8], m![Code % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Code % 8 # 16]>()
            .commit_trim::<m![Code % 8]>()
            .commit();
        res_bf16_hbm = next_bf16_dm.to_hbm(&mut device.tdma);
    }
    drop(res_f32_dm);

    // Last codebook (g = 15): score + argmax only.
    {
        let g = GROUPS - 1;
        let code_dm = score_and_argmax_all::<C>(device, rvq, g, &res_bf16_hbm, &ranks_vrf);
        code_dm.view().to_hbm_view(
            &mut device.tdma,
            out_codes
                .view_mut()
                .tile::<m![Groups16], 1, m![Groups16 = 1 #{!} 16, C]>(g),
        );
    }

    out_codes
}

fn run_downsample_pe4<S: MimiPe4Span>(
    device: &mut Device,
    down: &DownsampleWeightsPe4,
    x: &HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>,
) -> HbmTensor<bf16, Chip, m![{ Symbol<S::Coded> }, HiddenOut]> {
    let halo_dm: DmTensor<bf16, Chip, Pe4Cluster, m![{ Symbol<S::Frames> } # 256], m![Hidden]> = x
        .gather::<m![{ Symbol<S::Frames> }], m![Hidden]>()
        .by_byte_offsets(S::halo_offsets(down))
        .to_dm(&mut device.tdma);
    let halo_frames: HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]> =
        halo_dm.to_hbm(&mut device.tdma);
    // SAFETY: `S::Frames * Hidden == S::Coded * FramePair`.
    let body_view: HbmTensorView<'_, bf16, Chip, m![{ Symbol<S::Coded> }, FramePair]> =
        unsafe { x.view().reshape() };
    let halo: HbmTensor<bf16, Chip, m![{ Symbol<S::Coded> }, FramePair]> =
        unsafe { halo_frames.reshape() };
    run_sliding_conv_pe4::<
        S::Coded,
        FramePair,
        HiddenOut,
        EncTap2,
        Part64,
        Blk128,
        Tile32,
        2,
        1,
        8,
        false,
        false,
        false,
    >(device, &down.conv, body_view, halo.view())
}

/// Downsample `[F, Hidden] -> [C, 512]` with in-device replicate pad in ONE 4-PE launch.
#[derive(DeviceSend)]
pub struct DownsamplePe4<'a, S: MimiPe4Span> {
    pub downsample: &'a DownsampleWeightsPe4,
    pub span: PhantomData<S>,
}

impl<S: MimiPe4Span, X> !Op<X> for DownsamplePe4<'_, S> {}

impl<'x, S: MimiPe4Span, E>
    Module<&'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>, E, &mut ()>
    for DownsamplePe4<'_, S>
{
    type Output = HbmTensor<bf16, Chip, m![{ Symbol<S::Coded> }, HiddenOut]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>,
    ) -> Self::Output {
        run_downsample_pe4::<S>(device, self.downsample, x)
    }
}

/// Downsample + 16-codebook RVQ `[F, Hidden] -> [Groups16, C]` i32 in ONE 4-PE launch.
#[derive(DeviceSend)]
pub struct DownsampleRvqPe4<'a, S: MimiPe4Span> {
    pub downsample: &'a DownsampleWeightsPe4,
    pub rvq: &'a RvqWeightsPe4,
    pub span: PhantomData<S>,
}

impl<S: MimiPe4Span, X> !Op<X> for DownsampleRvqPe4<'_, S> {}

impl<'x, S: MimiPe4Span, E>
    Module<&'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>, E, &mut ()>
    for DownsampleRvqPe4<'_, S>
{
    type Output = HbmTensor<i32, Chip, m![Groups16, { Symbol<S::Coded> }]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Hidden]>,
    ) -> Self::Output {
        let latents = run_downsample_pe4::<S>(device, self.downsample, x);
        run_rvq_pe4::<S::Coded>(device, self.rvq, &latents)
    }
}
