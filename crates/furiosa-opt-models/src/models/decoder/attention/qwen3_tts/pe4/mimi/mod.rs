//! 4-PE half-chip (`m![1]`, 256 slices) dedicated Mimi speech encoder + in-device 16-codebook RVQ.
//!
//! - [`MimiPe4`]: standalone 4-PE model tree implementing `Load<&Checkpoint>` with native-stride
//!   zero-bloat SEANet weights, hoisted single-TRF causal convolutions, zero-bias transformer
//!   projections (`0.5` baked into `fc2` for fused 1-pass `Gelu2x`), pre-zeroed framed scratch
//!   buffers, and packed 16-codebook RVQ tables.
//! - `seanet`: all 14 SEANet convolutions with fused 1-pass in-DM ELU and single-TRF DM-sliding taps.
//! - `transformer` / `attention`: all 8 transformer layers in one 4-PE launch.
//! - `rvq`: replicate-pad + downsample + 16-codebook in-device FP32-residual RVQ.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::codec::encoder::{
    Code, Entries, FIRST, GROUPS, HEAD, HalfHead32, Hidden, LAST, LAYERS, SAMPLES_A_FRAME, Wide1,
};
use super::super::codec::floats;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::axis;
use crate::tensor::parallel::Chip;

pub use rvq::{DownsamplePe4, DownsampleRvqPe4, DownsampleWeightsPe4, RvqWeightsPe4};
pub use seanet::{SeanetWeightsPe4, SlidingConvPe4, StagePe4, StageUnitExpandPe4};
pub use transformer::{MimiLayerPe4, MimiTransformerPe4, NormPe4, TransformerWeightsPe4};

use seanet::read_stage;
use transformer::read_layer;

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
type Dm<T, S, E> = DmTensor<T, Chip, Pe4Cluster, S, E>;
type Vrf<T, S, E> = VrfTensor<T, Chip, Pe4Cluster, S, E>;
type Trf<T, S, L, E> = TrfTensor<T, Chip, Pe4Cluster, S, L, E>;
type Hbm<T, E> = HbmTensor<T, Chip, E>;
type HbmV<'a, T, E> = HbmTensorView<'a, T, Chip, E>;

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

macro_rules! impl_mimi_span {
    ($name:ident, $raw:literal, $t0:literal, $t1:literal, $t2:literal, $t3:literal, $f:literal, $c:literal, $halo:ident) => {
        impl MimiPe4Span for $name {
            type RawRows = axis::Rows<$raw>;
            type T0 = axis::Rows<$t0>;
            type T1 = axis::Rows<$t1>;
            type T2 = axis::Rows<$t2>;
            type T3 = axis::Rows<$t3>;
            type Frames = axis::Rows<$f>;
            type Coded = axis::Rows<$c>;
            fn halo_offsets(
                down: &DownsampleWeightsPe4,
            ) -> &HbmTensor<i32, Chip, m![{ Symbol<Self::Frames> }]> {
                &down.$halo
            }
        }
    };
}

impl_mimi_span!(MiniPe4, 7680, 122880, 30720, 6144, 1024, 128, 64, halo_128);
impl_mimi_span!(MidPe4, 11520, 184320, 46080, 9216, 1536, 192, 96, halo_192);
impl_mimi_span!(
    ShortPe4, 15360, 245760, 61440, 12288, 2048, 256, 128, halo_256
);

/// Span metadata for `MimiTransformerPe4` (single-pass full-sequence causal attention).
pub trait MimiChunk64Span: AxisName + Send + Sync {
    type Key: AxisName + Send + Sync;
    type QRow: AxisName + Send + Sync;

    fn causal_mask(
        tr: &TransformerWeightsPe4,
    ) -> &HbmTensor<bf16, Chip, m![Self, { Symbol<Self::Key> }]>;
}

macro_rules! impl_chunk64_span {
    ($f:literal, $key:ty, $qrow:ty, $mask:ident) => {
        impl MimiChunk64Span for axis::Rows<$f> {
            type Key = $key;
            type QRow = $qrow;
            fn causal_mask(
                tr: &TransformerWeightsPe4,
            ) -> &HbmTensor<bf16, Chip, m![Self, { Symbol<Self::Key> }]> {
                &tr.$mask
            }
        }
    };
}

impl_chunk64_span!(128, Key128, QRow4, causal_128);
impl_chunk64_span!(192, Key192, QRow6, causal_192);
impl_chunk64_span!(256, Key256, QRow8, causal_256);

#[derive(Clone, Debug)]
struct TilesPe4<R, Tile>(PhantomData<(R, Tile)>);
impl<R: AxisName, Tile: AxisName> AxisName for TilesPe4<R, Tile> {
    const NAME: Ident = Ident::new("TilesPe4");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        R::SIZE / Tile::SIZE
    };
}

#[derive(Clone, Debug)]
struct MimiRg<In, Out, Part, Blk, Tile>(PhantomData<(In, Out, Part, Blk, Tile)>);
impl<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName, Tile: AxisName> AxisName
    for MimiRg<In, Out, Part, Blk, Tile>
{
    const NAME: Ident = Ident::new("MimiRg");
    const SIZE: usize = {
        let (chunks, blocks) = (In::SIZE / Part::SIZE, Out::SIZE / Blk::SIZE);
        assert!(In::SIZE.is_multiple_of(Part::SIZE) && chunks.is_power_of_two());
        assert!(Out::SIZE.is_multiple_of(Blk::SIZE) && blocks.is_power_of_two());
        assert!(blocks * chunks <= 256);
        let groups = 256 / (blocks * chunks);
        assert!(Tile::SIZE.is_multiple_of(groups));
        Tile::SIZE / groups
    };
}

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
            assert!(In::SIZE.is_multiple_of(Part::SIZE) && Part::SIZE.is_multiple_of(16));
            assert!(Out::SIZE.is_multiple_of(Blk::SIZE) && Blk::SIZE.is_multiple_of(8));
            assert!(Tap::SIZE * Blk::SIZE * Part::SIZE <= REGISTER);
        };
        let packed = pack_tiled_bf16(Out::SIZE, In::SIZE, Tap::SIZE, Blk::SIZE, Part::SIZE, coeff);
        Ok(Self {
            weight: load_t(cx, packed)?,
            bias: load_t(cx, (0..Out::SIZE).map(bias_fn).collect())?,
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
            assert!(In::SIZE.is_multiple_of(Part::SIZE) && Part::SIZE.is_multiple_of(16));
            assert!(Out::SIZE.is_multiple_of(Blk::SIZE) && Blk::SIZE.is_multiple_of(8));
            assert!(Blk::SIZE * Part::SIZE <= REGISTER);
        };
        let packed = pack_tiled_bf16(Out::SIZE, In::SIZE, 1, Blk::SIZE, Part::SIZE, |o, _, i| {
            coeff(o, i)
        });
        Ok(Self {
            weight: load_t(cx, packed)?,
        })
    }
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

impl MimiPe4 {
    fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let w0 = floats(cx, from, "encoder.layers.0.conv.weight", &[64, 1, FIRST])?;
        let b0 = floats(cx, from, "encoder.layers.0.conv.bias", &[64])?;
        let (wide, hidden, code) = (C1024::SIZE, Hidden::SIZE, Code::SIZE);
        let wl = floats(
            cx,
            from,
            "encoder.layers.14.conv.weight",
            &[hidden, wide, LAST],
        )?;
        let bl = floats(cx, from, "encoder.layers.14.conv.bias", &[hidden])?;
        let seanet = SeanetWeightsPe4 {
            first: PackedConvPe4::pack(
                cx,
                |o, t, i| row_tap(&w0, (64, 1, FIRST), (16, 1), 1 - t, o, i).unwrap_or(0.0),
                |o| b0[o % 64],
            )?,
            stage1: read_stage(cx, from, 4, (1, 3))?,
            stage2: read_stage(cx, from, 5, (4, 6))?,
            stage3: read_stage(cx, from, 6, (7, 9))?,
            stage4: read_stage(cx, from, 8, (10, 12))?,
            last: PackedConvPe4::pack(cx, |o, t, i| wl[(o * wide + i) * LAST + t], |o| bl[o])?,
        };

        let layers: [MimiLayerPe4; LAYERS] = (0..LAYERS)
            .map(|i| read_layer(cx, from, &format!("encoder_transformer.layers.{i}")))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .unwrap_or_else(|_| unreachable!("8 transformer layers"));
        let half = HalfHead32::SIZE;
        let rope_vec = |turn: fn(f64) -> f64| -> Vec<bf16> {
            (0..Frames256::SIZE * half)
                .map(|at| {
                    let a =
                        (at / half) as f64 * 10000f64.powf(-2.0 * (at % half) as f64 / HEAD as f64);
                    bf16::from_f32(turn(a) as f32)
                })
                .collect()
        };
        let causal_vec = |n: usize| -> Vec<bf16> {
            (0..n * n)
                .map(|at| bf16::from_f32(if at % n <= at / n { 0.0 } else { MASKED }))
                .collect()
        };
        let transformer = TransformerWeightsPe4 {
            layers,
            rope_cos: load_t(cx, rope_vec(f64::cos))?,
            rope_sin: load_t(cx, rope_vec(f64::sin))?,
            causal_128: load_t(cx, causal_vec(128))?,
            causal_192: load_t(cx, causal_vec(192))?,
            causal_256: load_t(cx, causal_vec(256))?,
        };

        let wd = floats(cx, from, "downsample.conv.weight", &[hidden, hidden, 4])?;
        let fb = (hidden * size_of::<bf16>()) as i32;
        let halo_vec = |n: usize| -> Vec<i32> {
            (0..n)
                .map(|i| if i < 2 { 0 } else { (i as i32 - 2) * fb })
                .collect()
        };
        let downsample = DownsampleWeightsPe4 {
            conv: PackedConvPe4::pack(
                cx,
                |o, half, i| wd[(o * hidden + i % hidden) * 4 + 2 * half + i / hidden],
                |_| 0.0,
            )?,
            halo_128: load_t(cx, halo_vec(128))?,
            halo_192: load_t(cx, halo_vec(192))?,
            halo_256: load_t(cx, halo_vec(256))?,
        };

        let at = "quantizer";
        let load_proj = |cx: &mut Context<'_>, name: &str| {
            let w = floats(
                cx,
                from,
                &format!("{at}.{name}_residual_vector_quantizer.input_proj.weight"),
                &[code, hidden, 1],
            )?;
            PackedDensePe4::pack(cx, |o, i| w[o * hidden + i])
        };
        let sem_proj = load_proj(cx, "semantic")?;
        let ac_proj = load_proj(cx, "acoustic")?;
        for name in ["semantic", "acoustic"] {
            cx.ignore(&format!(
                "{at}.{name}_residual_vector_quantizer.output_proj"
            ));
        }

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
            for row in entry.chunks_exact(code) {
                let bias = -0.5 * row.iter().map(|&v| v * v).sum::<f32>();
                cb_biases.extend([bias; 8]);
                entries.extend(row.iter().map(|&v| bf16::from_f32(v)));
            }
            cb_weights.extend(pack_tiled_bf16(
                Entries::SIZE,
                code,
                1,
                64,
                32,
                |e, _, k| entry[e * code + k],
            ));
        }
        for layer in GROUPS - 1..31 {
            cx.ignore(&format!(
                "{at}.acoustic_residual_vector_quantizer.layers.{layer}"
            ));
        }
        let rvq = RvqWeightsPe4 {
            sem_proj,
            ac_proj,
            codebook_weights: load_t(cx, cb_weights)?,
            codebook_biases: load_t(cx, cb_biases)?,
            entries: load_t(cx, entries)?,
            ranks: load_t(
                cx,
                (0..Entries::SIZE)
                    .flat_map(|i| [(Entries::SIZE - 1 - i) as i32; 8])
                    .collect(),
            )?,
            group_bases: load_t(
                cx,
                (0..GROUPS)
                    .flat_map(|g| [(g * Entries::SIZE) as i32; 8])
                    .collect(),
            )?,
        };

        let framed = MimiFramedPe4 {
            s1: zeros_buf::<axis::Rows<{ LEAD_S1 + T0_MAX }>, C64>(cx)?,
            s1_down: zeros_buf::<axis::Rows<{ LEAD_S1_DOWN + T0_MAX }>, C64>(cx)?,
            s2: zeros_buf::<axis::Rows<{ LEAD_S2 + T1_MAX }>, C128>(cx)?,
            s2_down: zeros_buf::<axis::Rows<{ LEAD_S2_DOWN + T1_MAX }>, C128>(cx)?,
            s3: zeros_buf::<axis::Rows<{ LEAD_S3 + T2_MAX }>, C256>(cx)?,
            s3_down: zeros_buf::<axis::Rows<{ LEAD_S3_DOWN + T2_MAX }>, C256>(cx)?,
            s4: zeros_buf::<axis::Rows<{ LEAD_S4 + T3_MAX }>, C512>(cx)?,
            s4_down: zeros_buf::<axis::Rows<{ LEAD_S4_DOWN + T3_MAX }>, C512>(cx)?,
            last: zeros_buf::<axis::Rows<{ LEAD_LAST + F_MAX }>, C1024>(cx)?,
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
type TileCnt<R, Tile> = Symbol<TilesPe4<R, Tile>>;
macro_rules! tile_cnt {
    ($v:expr, $at:expr, $r:ident, $t:ident, $ch:ident) => {
        ($v).tile::<TileCnt<$r, $t>, 1, m![{ TileCnt<$r, $t> } = 1 # ({ TileCnt<$r, $t> }), $t, $ch]>($at)
    };
    (mut $v:expr, $at:expr, $r:ident, $t:ident, $ch:ident) => {
        ($v).tile::<TileCnt<$r, $t>, 1, m![{ TileCnt<$r, $t> } = 1 #{!} ({ TileCnt<$r, $t> }), $t, $ch]>($at)
    };
}

macro_rules! dense_contract_ve {
    ($dev:expr, $col:expr, $reg:expr, $in:ident, $out:ident, $part:ident, $blk:ident, $tile:ident) => {
        $dev.main
            .begin($col.view())
            .fetch::<PTime1<$in, $out, $part, $blk, $tile>, PFlitIn<$in>>()
            .collect::<PTime1<$in, $out, $part, $blk, $tile>, PFlitPad<$in>>()
            .contract_outer::<PTime1<$in, $out, $part, $blk, $tile>, PFlitPad<$in>, _, _, _>(&$reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ PRow<$in, $out, $part, $blk, $tile> }, { PLanes<$out, $blk> }]>()
            .contract_lane::<m![{ PRow<$in, $out, $part, $blk, $tile> }, { PLanes<$out, $blk> }], m![$out % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<PReduced<$in, $out, $part, $blk, $tile>, m![{ PRow<$in, $out, $part, $blk, $tile> }, { PLanes<$out, $blk> }]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
    };
}

mod attention;
mod rvq;
mod seanet;
mod transformer;

fn load_t<T: MaterializableScalar, E: M + 'static>(
    cx: &mut Context<'_>,
    v: Vec<T>,
) -> Result<HbmTensor<T, Chip, E>, LoadError> {
    HbmTensor::load(cx, HostTensor::<T, E>::from_vec(v))
}

fn pack_tiled_bf16(
    out_n: usize,
    in_n: usize,
    taps: usize,
    blk: usize,
    part: usize,
    coeff: impl Fn(usize, usize, usize) -> f32,
) -> Vec<bf16> {
    let mut packed = Vec::with_capacity(taps * out_n * in_n);
    for b in 0..(out_n / blk) {
        for ch in 0..(in_n / part) {
            for w in 0..blk {
                let out = b * blk + w;
                for t in 0..taps {
                    for p in 0..part {
                        packed.push(bf16::from_f32(coeff(out, t, ch * part + p)));
                    }
                }
            }
        }
    }
    packed
}

fn zeros_buf<R: AxisName, W: AxisName>(cx: &mut Context<'_>) -> Result<HbmBuffer, LoadError> {
    let t: HbmTensor<bf16, Chip, m![R, W]> =
        load_t(cx, vec![bf16::from_f32(0.0); R::SIZE * W::SIZE])?;
    Ok(t.into_buffer())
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

fn load_bias_vrf<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName, Tile: AxisName>(
    device: &mut Device,
    bias: &Hbm<f32, m![Out]>,
) -> Vrf<f32, PReduced<In, Out, Part, Blk, Tile>, m![{ PWithin<Out, Blk> }]> {
    let dm: Dm<f32, PReduced<In, Out, Part, Blk, Tile>, m![{ PWithin<Out, Blk> }]> =
        bias.to_dm(&mut device.tdma);
    device
        .sub
        .begin(dm.view())
        .fetch::<m![{ PLanes<Out, Blk> }], m![Out % 8]>()
        .collect::<m![{ PLanes<Out, Blk> }], m![Out % 8]>()
        .to_vrf()
}

fn load_dense_trf<In: AxisName, Out: AxisName, Part: AxisName, Blk: AxisName, Tile: AxisName>(
    device: &mut Device,
    w_dm: Dm<
        bf16,
        PSlices<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }, { PPartIn<In, Part> }],
    >,
) -> Trf<
    bf16,
    PSlices<In, Out, Part, Blk, Tile>,
    m![Out % 8],
    m![{ PLanes<Out, Blk> }, { PSubK<In, Part> }, { PFlitPad<In> }],
> {
    device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { PLanes<Out, Blk> }, { PSubK<In, Part> }], PFlitIn<In>>()
        .collect::<m![Out % 8, { PLanes<Out, Blk> }, { PSubK<In, Part> }], PFlitPad<In>>()
        .to_trf()
}
