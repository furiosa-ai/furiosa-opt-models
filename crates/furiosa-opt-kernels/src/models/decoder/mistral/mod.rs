//! Mistral's dense decoder of separate query, key and value projections, sized by its [`CONFIG`];
//! every default is the served checkpoint, whose projections are independently scaled FP8.

use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::linear::fp8::TensorWeight;
use crate::models::decoder;
use crate::models::decoder::{Config, ProjectedHeads};
use crate::modules::activation::Silu;
use crate::modules::elementwise::Add;
use crate::modules::indexing::Scatter;
use crate::modules::language::Embedding;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

mod schedule;

// --8<-- [start:composition]
/// Mistral's decoder: cache scalar `D`, `N` layers, norm `EPSILON` and score `SCALE` as FP32 bits.
pub type MistralForCausalLM<
    D = bf16,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
> = language::Decoder<
    Embedding<Vocabulary, Hidden>,
    [PreNorm<
        attention::Attention<
            attention::Positioned<Qkv<D>, Rotary<Head, Head, D>>,
            attention::KeyValue<Scatter, ()>,
            decoder::Attend<Heads, Groups, Head, SCALE>,
            Scaled<QueryWidth, Hidden>,
        >,
        decoder::FeedForward<Scaled<Hidden, Intermediate>, Silu, Scaled<Intermediate, Hidden>>,
        Norm<Hidden, EPSILON>,
        Add,
    >; N],
    Norm<Hidden, EPSILON>,
    decoder::Logits<Hidden, Vocabulary>,
>;

/// Token embedding and decoder layers followed by final RMS normalization.
pub type Body<
    D = bf16,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
> = MistralForCausalLM<D, N, EPSILON, SCALE>::Body;
// --8<-- [end:composition]

type Qkv<D> = attention::Projection<
    ProjectedHeads<Scaled<Hidden, QueryWidth>, m![Queries, Head]>,
    KvHeadsOf<bf16>,
    KvHeadsOf<D>,
>;

/// The key or value heads, of scalar `D`.
type KvHeadsOf<D> = ProjectedHeads<Scaled<Hidden, KvWidth, D>, decoder::HeadView<Heads, Head>>;

/// A static per-tensor FP8 projection of `In` inputs to `Out` outputs of scalar `D`,
/// as the served checkpoint stores it.
type Scaled<In, Out, D = bf16> = TensorWeight<In, Out, D>;

type Norm<Hidden, const EPSILON: usize = NORM_EPSILON> = RmsNorm<Hidden, F32<EPSILON>>;

/// The served checkpoint's dimensions.
pub const CONFIG: Config = Config {
    hidden: 5120,
    intermediate: 14336,
    vocabulary: 131072,
    compiled_vocabulary: 131072,
    kv_heads: 8,
    head_dim: 128,
    groups: 4,
    rotated: 128,
    windows: 32,
    layers: 40,
    tempered: false,
};

/// Decoder layer count in checkpoint order.
pub const LAYERS: usize = CONFIG.layers;

/// FP32 bits of the served checkpoint's norm epsilon.
pub const NORM_EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// FP32 bits of the score multiplier of 128-wide heads.
pub const SCORE_SCALE: usize = geometry::scale(CONFIG.head_dim);

/// Hidden feature width.
pub type Hidden = geometry::Hidden<{ CONFIG.hidden }>;

/// SwiGLU intermediate width per gate and up projection.
pub type Intermediate = swiglu::Intermediate<{ CONFIG.intermediate }>;

/// Combined query projection width before head reshaping.
pub type QueryWidth = geometry::QueryWidth<{ CONFIG.query_width() }>;

/// Combined key or value projection width before head reshaping.
pub type KvWidth = geometry::KvWidth<{ CONFIG.kv_width() }>;

/// Scalar coordinates in one attention head.
pub type Head = geometry::Head<{ CONFIG.head_dim }>;

/// Key/value head count.
pub type Heads = geometry::Heads<{ CONFIG.kv_heads }>;

/// Query heads sharing each key/value head.
pub type Groups = geometry::QueryGroups<{ CONFIG.groups }>;

/// Query head count.
pub type Queries = geometry::QueryHeads<{ CONFIG.query_heads() }>;

pub type Vocabulary = geometry::Vocabulary<{ CONFIG.vocabulary }>;

/// The Mistral a launch serves over the paged cache: Llama's binding over a 32768-token vocabulary.
pub mod paged {
    use crate::models::decoder::{Config, llama};

    /// The model's dimensions, Llama's but for the vocabulary.
    pub const CONFIG: Config = Config {
        vocabulary: 32768,
        compiled_vocabulary: 32768,
        ..llama::CONFIG
    };

    /// `rms_norm_eps`, Llama's.
    pub const EPSILON: usize = llama::EPSILON;

    /// The layer of BF16 weights, Llama's.
    pub type Dense<const C: Config> = llama::Dense<C>;

    /// The causal model of dimensions `C` and `N` layers `L`, whose tree is Llama's.
    pub type MistralForCausalLM<const C: Config, L, const N: usize> =
        llama::LlamaForCausalLM<C, L, N>;
}

/// Mistral NeMo FP8 on two chips: the weights in the layouts its schedule reads, and a launch's
/// operands.
pub mod nemo {
    use super::{
        Groups, Head, Heads as KvHeads, Hidden, Intermediate, LAYERS, NORM_EPSILON, Queries,
        SCORE_SCALE, Vocabulary,
    };
    use crate::functional::attention::full::paged::causal::CausalChunkPages;
    use crate::functional::attention::full::paged::{
        Items, ItemsShape, LayerPool, ReachRows, Records, Waves, WideTime128,
    };
    use crate::functional::collective::{Part, Shard};
    use crate::models::decoder::{FIELDS, ItemPacking, Tiling};
    use crate::modules::language::{Argmax, Greedy};
    use crate::modules::linear::Linear;
    use crate::modules::normalization::RmsNorm;
    use crate::tensor::Parameter;
    use crate::tensor::cache::{Block, Blocks};
    use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
    use crate::tensor::scalar::{F32, Index};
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
    pub type QkvElem =
        Pair<m![QkvHeads % 3, Head / 4], m![Hidden % 80 / 16, Head % 4, Hidden % 16]>;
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
            F32<EPSILON>,
            Chips,
            Parameter<m![Hidden], Chips, X::Tensor<bf16, Chips, m![Hidden]>>,
        >,
        pub lm_head: Greedy<
            Hidden,
            Vocabulary,
            Linear<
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
        pub live: Index<Chips>,
        /// The count of rows whose next token the launch returns, and those rows.
        pub selected: (Index<Chips>, HbmTensor<i32, Chips, m![MaxRows]>),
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

    /// The work items of the rows `segments`, whose blocks are among `ids`, that each attend alone.
    pub fn pack(segments: &[[i32; FIELDS]], ids: &[i32], tiling: Tiling) -> ItemPacking<f8e4m3> {
        ItemPacking::new_records::<
            LocalKvHeads,
            Groups,
            Head,
            Waves<64>,
            ReachRows<Wide>,
            WideTime128,
        >(segments, ids, tiling)
    }
}
