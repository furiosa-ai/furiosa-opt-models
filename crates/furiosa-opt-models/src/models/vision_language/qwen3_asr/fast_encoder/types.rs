//! Axes, constants, and HBM/DM tensor type aliases for the 8-PE fused Qwen3-ASR audio encoder.

use furiosa_opt_std::prelude::*;

pub use crate::ops::attention::asr_window::{
    Head8, Head64, HeadCl, Inner, QGroups4, QGroups8, QGroups16, Qkv3, Qkv3072, Tile8, Tile16,
    Tile32, Tile64, WinKeys,
};
pub use crate::ops::convolution::asr_conv::{
    Chunk4, Chunk8, ChunkGroups8, ConvCh, ConvIn, Flat, FlatIn, Freq16, Freq32, Freq64, FreqPair,
    Mel, Mel100, Mel102, PackedConv2dT4, Pair2, Pairs20, Pairs32, Patch16, Phases16, Row32, Row64,
    Row128, STORED_CH, T16, T40, T50, T51, T64, Tap3, Tap9, TimeTap,
};
use crate::tensor::parallel::Chip;

use super::span::WindowSpan;

axes![
    // Chunk counts (all multiples of 8)
    Chunks8 = 8,
    Chunks16 = 16,
    Chunks32 = 32,
    Chunks64 = 64,
    // Tower + Projector axes
    WinHalves = 2,
    WinQuads = 4,
    WinPair2 = 2,
    WinQuad4 = 4,
    Width = 1024,
    Projected = 1024,
    Intermediate = 4096,
    Text = 2048,
    Layers24 = 24,
    LnGroups32 = 32,
    Ln4 = 4,
    // Window / row counts
    Wins1 = 1,
    Wins2 = 2,
    Wins4 = 4,
    Wins8 = 8,
    Rows128 = 128,
    Rows256 = 256,
    Rows512 = 512,
    Rows1024 = 1024
];

pub const LAYERS: usize = 24;
pub const CHUNK_FRAMES: usize = 100;
pub const CHUNK_OUT_ROWS: usize = 13;
pub const WINDOW_CHUNKS: usize = 8;
pub const WINDOW_FRAMES: usize = WINDOW_CHUNKS * CHUNK_FRAMES;
pub const WINDOW_ROWS: usize = 128;
pub(super) const LN_EPS: f32 = 1e-5_f32;

const _: () = assert!(Layers24::SIZE == LAYERS);
const _: () = assert!(Width::SIZE == HeadCl::SIZE * Head8::SIZE * Head64::SIZE);
const _: () = assert!(WinKeys::SIZE == WinQuads::SIZE * Tile32::SIZE);

/// Bank-conflict-free block-contiguous hidden state: `[W::Wins, Width/32, WinKeys, Width%32]`.
pub type Hidden32<W> =
    HbmTensor<bf16, Chip, m![{ Symbol<<W as WindowSpan>::Wins> }, Width / 32, WinKeys, Width % 32]>;

pub(super) type Proj32<W> = HbmTensor<
    bf16,
    Chip,
    m![{ Symbol<<W as WindowSpan>::Wins> }, Projected / 32, WinKeys, Projected % 32],
>;

pub(super) type Ffn32<W> = HbmTensor<
    bf16,
    Chip,
    m![{ Symbol<<W as WindowSpan>::Wins> }, Intermediate / 32, WinKeys, Intermediate % 32],
>;

pub type Qkv3Hbm<W> = HbmTensor<
    bf16,
    Chip,
    m![Qkv3072 / Head64, { Symbol<<W as WindowSpan>::Wins> }, WinKeys, Qkv3072 % Head64],
>;

pub type HeadMajor32<W, A> =
    HbmTensor<bf16, Chip, m![A / 32, { Symbol<<W as WindowSpan>::Wins> }, WinKeys, A % 32]>;

macro_rules! def_dm_bf16_aliases {
    ($($name:ident = ($cl:ty, $sl:ty, $in_sl:ty);)+) => {
        $(pub type $name = DmTensor<bf16, Chip, $cl, $sl, $in_sl>;)+
    };
}

def_dm_bf16_aliases! {
    ConvOut1WeightDm = (m![Width / 512], m![Width % 512 / 256, Flat / 64], m![Width % 256, Flat % 64]);
    ConvOut2WeightDm = (m![Width / 512], m![WinPair2, Flat / 64], m![Width % 512, Flat % 64]);
    Qkv1WeightDm = (m![Qkv3072 / 1536], m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, Width / 32], m![Qkv3072 % 192, Width % 32]);
    Qkv2WeightDm = (m![Qkv3072 / 1536], m![WinPair2, Qkv3072 % 1536 / 384, Width / 32], m![Qkv3072 % 384, Width % 32]);
    Qkv2InDm = (m![Qkv3072 / 1536], m![WinPair2, Qkv3072 % 1536 / 384, Width / 32], m![WinKeys, Width % 32]);
    OutProj1WeightDm = (m![Width / 512], m![WinHalves, Width % 512 / 256, Width % 256 / 128, Inner / 32], m![Width % 128, Inner % 32]);
    OutProj4WeightDm = (m![Width / 512], m![WinQuad4, Width % 512 / 256, Inner / 32], m![Width % 256, Inner % 32]);
    OutProj8WeightDm = (m![Width / 512], m![Wins8, Inner / 32], m![Width % 512, Inner % 32]);
    OutProj1ResDm = (m![Width / 512], m![WinHalves, Width % 512 / 256, Width % 256 / 128, Width % 128 / 32, Tile64 / 8], m![Tile64 % 8, Width % 32]);
    OutProj2ResDm = (m![Width / 512], m![WinPair2, WinHalves, Width % 512 / 256, Width % 256 / 64, Tile64 / 8], m![Width % 64 / 32, Tile64 % 8, Width % 32]);
    OutProj4ResDm = (m![Width / 512], m![WinQuad4, Width % 512 / 256, Width % 256 / 128, WinKeys / 8], m![Width % 128 / 32, WinKeys % 8, Width % 32]);
    OutProj8ResDm = (m![Width / 512], m![Wins8, Width % 512 / 256, WinKeys / 8], m![Width % 256 / 32, WinKeys % 8, Width % 32]);
    Linear11WeightDm = (m![Projected / 512], m![Projected % 512 / 256, Projected % 256 / 64, Width / 32], m![Projected % 64, Width % 32]);
    Linear12WeightDm = (m![Projected / 512], m![WinPair2, Projected % 512 / 256, Projected % 256 / 128, Width / 32], m![Projected % 128, Width % 32]);
    Linear14WeightDm = (m![Projected / 512], m![WinQuad4, Projected % 512 / 256, Width / 32], m![Projected % 256, Width % 32]);
    Linear21WeightDm = (m![Text / 1024], m![1 # 2, Text % 1024 / 512, Text % 512 / 256, Projected / 32], m![Text % 256, Projected % 32]);
    Linear22WeightDm = (m![Text / 1024], m![WinPair2, Text % 1024 / 512, Text % 512 / 256, Projected / 32], m![Text % 256, Projected % 32]);
    Linear24WeightDm = (m![Text / 1024], m![WinQuad4, Text % 1024 / 512, Projected / 32], m![Text % 512, Projected % 32]);
    Fc11WeightDm = (m![Intermediate / 2048], m![Intermediate % 2048 / 512, Intermediate % 512 / 256, Width / 32], m![Intermediate % 256, Width % 32]);
    Fc12WeightDm = (m![Intermediate / 2048], m![WinPair2, Intermediate % 2048 / 512, Width / 32], m![Intermediate % 512, Width % 32]);
    Fc12InDm = (m![Intermediate / 2048], m![WinPair2, Intermediate % 2048 / 512, Width / 32], m![WinKeys, Width % 32]);
    Fc21WeightDm = (m![Width / 512], m![Width % 512 / 256, Intermediate / 32], m![Width % 256, Intermediate % 32]);
    Fc22WeightDm = (m![Width / 512], m![WinPair2, Intermediate / 32], m![Width % 512, Intermediate % 32]);
    Qkv1BiasLayersDm = (m![Qkv3072 / 1536], m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, 1 # 2, WinKeys / 8], m![Layers24, Qkv3072 % 192]);
    Qkv2BiasLayersDm = (m![Qkv3072 / 1536], m![WinPair2, Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, WinKeys / 8], m![Layers24, Qkv3072 % 192]);
    Out1BiasLayersDm = (m![Width / 512], m![WinHalves, Width % 512 / 256, Width % 256 / 128, Width % 128 / 32, Tile64 / 8], m![Layers24, Width % 32]);
    Out2BiasLayersDm = (m![Width / 512], m![WinPair2, WinHalves, Width % 512 / 256, Width % 256 / 64, Tile64 / 8], m![Width % 64 / 32, Layers24, Width % 32]);
    Out4BiasLayersDm = (m![Width / 512], m![WinQuad4, Width % 512 / 256, Width % 256 / 128, WinKeys / 8], m![Width % 128 / 32, Layers24, Width % 32]);
    Out8BiasLayersDm = (m![Width / 512], m![Wins8, Width % 512 / 256, WinKeys / 8], m![Width % 256 / 32, Layers24, Width % 32]);
    Fc11BiasLayersDm = (m![Intermediate / 2048], m![Intermediate % 2048 / 512, Intermediate % 512 / 256, Intermediate % 256 / 128, WinKeys / 8], m![Layers24, Intermediate % 128]);
    Fc12BiasLayersDm = (m![Intermediate / 2048], m![WinPair2, Intermediate % 2048 / 512, Intermediate % 512 / 256, WinKeys / 8], m![Intermediate % 256 / 128, Layers24, Intermediate % 128]);
    Fc21BiasLayersDm = (m![Width / 512], m![Width % 512 / 256, Width % 256 / 32, WinKeys / 8], m![Layers24, Width % 32]);
    Fc22BiasLayersDm = (m![Width / 512], m![WinPair2, Width % 512 / 64, WinKeys / 8], m![Width % 64 / 32, Layers24, Width % 32]);
}
