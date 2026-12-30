//! Mistral NeMo FP8 on two chips: the weights in the layouts its schedule reads, and a launch's
//! operands.

use super::{
    Groups, Head, Heads as KvHeads, Hidden, Intermediate, LAYERS, NORM_EPSILON, Queries,
    SCORE_SCALE, Vocabulary,
};
use crate::functional::attention::full::paged::causal::CausalChunkPages;
use crate::functional::attention::full::paged::{
    Items, ItemsShape, LayerPool, Records, Waves, WideTime128,
};
use crate::functional::linear::Affine;
use crate::functional::linear::argmax::Argmax;
use crate::functional::linear::collective::{Part, Shard};
use crate::functional::normalization::RmsNorm;
use crate::modules::language::Greedy;
use crate::tensor::Parameter;
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

axes![MaxRows = 2048, Wide = 256, QkvHeads = 24, AttnWindows = 16];

pub const DEPTH: usize = LAYERS;
/// The rotary base the host's coefficients take.
pub const THETA: f32 = 1e6;
pub const EPSILON: usize = NORM_EPSILON;
pub const SCALE: usize = SCORE_SCALE;

pub type Chips = m![{ Symbol<Shard<2>> }];
pub type HalfHidden = m![Hidden % 2560];
pub type LocalHidden = Part<Hidden, 2>;
pub type LocalKvHeads = Part<KvHeads, 2>;
pub type LocalIntermediate = Part<Intermediate, 2>;

pub type QkvCluster = m![QkvHeads / 12];
pub type QkvBlocks = m![QkvHeads % 12 / 3];
pub type QkvParts = m![Hidden / 80];
pub type QkvSlices = m![{ QkvBlocks }, { QkvParts }];
pub type QkvElem = Pair<m![QkvHeads % 3, Head / 4], m![Hidden % 80 / 16, Head % 4, Hidden % 16]>;
pub type QkvSlabs = m![{ QkvCluster }, { QkvBlocks }, { QkvParts }, { QkvElem }];
pub type QkvScaleElem = m![{ QkvCluster }, { QkvBlocks }, QkvHeads % 3, Head];

pub type OCluster = m![Hidden % 2560 / 1280];
pub type OBlocks = m![Hidden % 1280 / 320];
pub type OParts = m![Queries, Head / 64];
pub type OSlices = m![{ OBlocks }, { OParts }];
pub type OElem = m![Hidden % 320 / 4, Head % 64 / 16, Hidden % 4, Head % 16];
pub type OSlabs = m![{ OCluster }, { OBlocks }, { OParts }, { OElem }];

pub type MlpCluster = m![{ Symbol<LocalIntermediate> } / 3584];
pub type MlpBlocks = m![{ Symbol<LocalIntermediate> } % 3584 / 896];
pub type MlpParts = m![Hidden / 80];
pub type MlpSlices = m![{ MlpBlocks }, { MlpParts }];

pub type MlpElem = m![
    { Symbol<LocalIntermediate> } % 896 / 4,
    Hidden % 80 / 16,
    { Symbol<LocalIntermediate> } % 4,
    Hidden % 16
];
pub type MlpSlabs = m![{ MlpCluster }, { MlpBlocks }, { MlpParts }, { MlpElem }];

pub type DownOwner = m![Hidden / 2560];
pub type DownBlocks = m![Hidden % 2560 / 640];
pub type DownParts = m![{ Symbol<LocalIntermediate> } / 112];
pub type DownSlices = m![{ DownBlocks }, { DownParts }];

pub type DownElem = m![
    Hidden % 640 / 4,
    { Symbol<LocalIntermediate> } % 112 / 16,
    Hidden % 4,
    { Symbol<LocalIntermediate> } % 16
];
pub type DownSlabs = m![{ DownOwner }, { DownBlocks }, { DownParts }, { DownElem }];

pub type ScaleScalar = m![1 # 8];
pub type HalfRows = HbmTensor<bf16, Chips, m![MaxRows, { HalfHidden }]>;
pub type RotRows = HbmTensor<bf16, Chips, m![MaxRows, Head]>;
pub type SlotTable = HbmTensor<i32, Chips, m![MaxRows]>;

/// APPROX: keys and values are rounded to FP8, which the checkpoint does not ask for.
pub type AttnBlocks = Blocks<LocalKvHeads, Head, Block, f8e4m3, Chips>;
pub type CachePool<'a> = LayerPool<'a, LocalKvHeads, Head, f8e4m3, Chips>;
pub type DecodeItems = Items<LocalKvHeads, Groups, Head, Waves<64>, Chips, WideTime128, f8e4m3>;
#[allow(private_interfaces, reason = "only this crate implements `Records`")]
pub type DecodeShape = ItemsShape<<f8e4m3 as Records>::Shape>;
pub type AttnPages = CausalChunkPages<AttnWindows, Chips>;

/// One layer's TP2 static FP8 parameters in memory `X`, a stack of them in `(Depth<L>, X)`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layers<X: Memory> {
    pub input_norm: X::Tensor<bf16, Chips, HalfHidden>,
    pub qkv_inv: X::Tensor<f32, Chips, ScaleScalar>,
    pub qkv_codes: X::Tensor<f8e4m3, Chips, QkvSlabs>,
    pub qkv_scale: X::Tensor<f32, Chips, QkvScaleElem>,
    pub o_inv: X::Tensor<f32, Chips, ScaleScalar>,
    pub o_codes: X::Tensor<f8e4m3, Chips, OSlabs>,
    pub o_scale: X::Tensor<f32, Chips, ScaleScalar>,
    pub post_norm: X::Tensor<bf16, Chips, HalfHidden>,
    pub mlp_inv: X::Tensor<f32, Chips, ScaleScalar>,
    pub gate_codes: X::Tensor<f8e4m3, Chips, MlpSlabs>,
    pub gate_scale: X::Tensor<f32, Chips, ScaleScalar>,
    pub up_codes: X::Tensor<f8e4m3, Chips, MlpSlabs>,
    pub up_scale: X::Tensor<f32, Chips, ScaleScalar>,
    pub down_inv: X::Tensor<f32, Chips, ScaleScalar>,
    pub down_codes: X::Tensor<f8e4m3, Chips, DownSlabs>,
    pub down_scale: X::Tensor<f32, Chips, ScaleScalar>,
}

/// Mistral NeMo FP8 TP2 causal language model holding 40 distinct stacked layers. A chip embeds
/// its half of the hidden features; both chips hold the final norm and the head whole.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ForCausalLM<X: Memory = Dram, Stack = Layers<(Depth<DEPTH>, X)>> {
    pub embed_tokens: X::Tensor<bf16, Chips, m![Vocabulary, { Symbol<LocalHidden> }]>,
    pub layers: Stack,
    pub norm: RmsNorm<
        Hidden,
        EPSILON,
        Chips,
        Parameter<m![Hidden], Chips, X::Tensor<bf16, Chips, m![Hidden]>>,
    >,
    pub lm_head: Greedy<
        Hidden,
        Vocabulary,
        Affine<
            X::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
            X::Tensor<f32, Chips, m![Vocabulary]>,
        >,
        Argmax<Vocabulary, Chips, X::Tensor<i32, Chips, m![Vocabulary]>>,
    >,
}

/// A launch's next tokens, one for each selected row in order; the tokens past them are unspecified.
pub type Tokens = HbmTensor<i32, Chips, m![MaxRows]>;

/// A launch's operands, a copy on both chips; a row past the live ones holds token 0.
#[derive(DeviceSend)]
pub struct Input {
    /// Each row's token.
    pub tokens: HbmTensor<i32, Chips, m![MaxRows]>,
    /// The live rows.
    pub live: Value<Chips>,
    /// The count of rows whose next token the launch returns, and those rows.
    pub selected: (Value<Chips>, HbmTensor<i32, Chips, m![MaxRows]>),
    /// The cosines and sines of each row's position, as the rotation multiplies them.
    pub rotation: (RotRows, RotRows),
    /// Each row's cache slot, a byte offset in a layer.
    pub slots: SlotTable,
    /// The rows that attend alone over their history.
    pub items: DecodeItems,
    /// The rows of one prompt chunk, or none.
    pub pages: AttnPages,
}

/// Packs row-major `[Chips, Out, In]` FP8 weights into `(Po=4, Pk=16)` single-panel DM slabs.
pub fn pack_slab(
    src: &[f8e4m3],
    chips: usize,
    out_size: usize,
    in_size: usize,
    blocks: usize,
    parts: usize,
) -> Vec<f8e4m3> {
    let half_out = out_size / 2;
    let block = half_out / blocks;
    let chunk = in_size / parts;
    assert_eq!(src.len(), chips * out_size * in_size);
    assert!(block.is_multiple_of(4) && chunk.is_multiple_of(16));
    let mut dst = vec![f8e4m3::from_f32(0.0); src.len()];
    let mut idx = 0usize;
    for c in 0..chips {
        let chip_off = c * out_size * in_size;
        for cl in 0..2 {
            for b in 0..blocks {
                let o_base = cl * half_out + b * block;
                for p in 0..parts {
                    let i_base = p * chunk;
                    for o4 in 0..(block / 4) {
                        for i16 in 0..(chunk / 16) {
                            for om in 0..4 {
                                let row = o_base + o4 * 4 + om;
                                let off = chip_off + row * in_size + i_base + i16 * 16;
                                dst[idx..idx + 16].copy_from_slice(&src[off..off + 16]);
                                idx += 16;
                            }
                        }
                    }
                }
            }
        }
    }
    dst
}

/// Orders the 24 heads of a chip's fused projection: a slice holds two query heads, then a key
/// head on cluster 0 or a value head on cluster 1.
pub const fn fused_head(position: usize) -> usize {
    let (cluster, block, third) = (position / 12, position % 12 / 3, position % 3);
    if third < 2 {
        8 * cluster + 2 * block + third
    } else {
        16 + 4 * cluster + block
    }
}
