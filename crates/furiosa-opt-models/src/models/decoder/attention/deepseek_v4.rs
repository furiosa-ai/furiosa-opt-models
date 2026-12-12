//! DeepSeek-V4: published checkpoint config, catalog composition over generic leaves, and
//! plain-Rust execution order over [`Mapping`] boundaries and [`Method`] environments.
//!
//! - [`Size`] validates `"Flash"` (256 MXFP4 experts) and `"Flash-REAP64"` (3 hash layers of 256
//!   and 40 score layers of 64 NVFP4 experts).
//! - Catalog aliases compose [`HyperMix`], [`OnlinePool`], [`RecordCodec`], [`IndexSelect`],
//!   [`SparseLatentAttend`], [`GroupedMoe`], [`GroupScoreRouter`], [`TableRouter`],
//!   [`GroupedSwiGlu`], and TP4 collectives over [`DeepseekV4ForCausalLM`].
//! - [`step_order`] expresses the 43-layer vertical slice in plain Rust using [`Module::forward`].

use std::io;

use furiosa_opt_core::{
    Context, Mapping, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;

use super::DeepseekV4ForCausalLM;
use crate::models::{
    Class, Family,
    config::{self, Constant, Disabled, Literal},
};
use crate::modules::residual::hyper::{HyperMap, HyperMix};
use crate::ops::{
    attention::{
        compressed::{
            BlockScaled, CodecMap, Fp8Key, OnlinePool, PoolMap, RecordCodec,
            pool::{
                Item as PoolItem, ItemPool, PoolCluster, PoolSlice, State as PoolState, StatePool,
            },
        },
        geometry,
        sparse::{
            IndexMap, IndexQuery, IndexSelect, IndexTable, LatentQuery, LocalWindow, PagedKeys,
            PagedLatent, SparseAttendMap, SparseHistory, SparseLatentAttend,
        },
    },
    collective::{AllReduce, AllToAll, CollectiveMap, ReduceScatter},
    hyper::{
        Coefficients, Dest, HeadWeights, ManifoldMix, MatrixDm, MatrixHbm, RowVecDm, RowVecHbm,
        StreamCollapse, StreamExpand, StreamsDm, StreamsHbm, WeightedCollapse,
    },
    index::convert::Convert,
    linear::grouped_moe::{ExpertProj, GroupedMoe, GroupedSwiGlu, MoeGroupMap},
    routing::{DmRoutes, GroupScoreRouter, RouteSlots, Routes, TableRouter},
};
use crate::tensor::{
    axis::Eight,
    form::{
        BlockScaled as WeightBlockScaled,
        nvfp4::{Late, Scales as Nvfp4Scales, W4A16},
    },
    mapping::BroadcastClusters,
    parallel::{Chip, Parallel, Parallelism, Shard},
    scalar::{F32, Value},
};
use crate::{Module, Then};

#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod chain_dm;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod chain_hbm;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod schedule_dm;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod schedule_hbm;
pub mod tp4;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod tp4_c128_routed_schedule;
pub mod tp4_c4_1n1;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod tp4_c4_routed_schedule;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_full_c128_routed_schedule;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_full_c4_hash_schedule;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_full_c4_routed_schedule;
pub mod tp4_full_step;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_full_step_43l_schedule;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_full_swa_hash_schedule;
pub mod tp4_moe_e4;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_moe_e4_40l_schedule;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod tp4_moe_e4_ep4_schedule;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod tp4_moe_e4_routed_schedule;
#[allow(
    clippy::let_and_return,
    clippy::too_many_arguments,
    clippy::unused_unit
)]
pub mod tp4_step_43l_schedule;
pub mod tp4_strict_43l;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod tp4_swa_hash_schedule;

/// Published DeepSeek-V4 size (`"Flash"` or `"Flash-REAP64"`).
#[derive(Debug)]
pub struct Size<const N: &'static str>;

pub const CLASS: Class = Class {
    family: "deepseek_v4",
    name: "ForCausalLM",
};
pub const LAYERS: usize = 43;
pub const HASH_LAYERS: usize = 3;
pub const POSITIONS: usize = 32768;
pub const WINDOW: usize = 128;
pub const REACH: usize = 16384;
pub const PRUNED: usize = 64;
pub const SINKHORN_ITERS: usize = 20;
pub const INDEX_TOP_K: usize = 512;

/// Per-layer KV compression ratio: `0` for window-only, `4` for even layers, `128` for odd.
pub const COMPRESSION: [usize; LAYERS] = {
    let mut ratios = [0; LAYERS];
    let mut layer = 2;
    while layer < LAYERS {
        ratios[layer] = if layer % 2 == 0 { 4 } else { 128 };
        layer += 1;
    }
    ratios
};

const EPSILON: usize = 1e-6_f32.to_bits() as usize;
pub const ROUTED_SCALE: u32 = 1.5_f32.to_bits();
const ATTN_SCALE: usize = geometry::scale(512);

pub type Placement = Parallel<4>;
pub type Chips = m![{ Symbol<Shard<4>> }];
pub type VocabularyShard = <Placement as Parallelism>::Local<PaddedVocabulary>;

axes![
    Hidden = 4096,
    Intermediate = 2048,
    Heads = 64,
    HeadDim = 512,
    Latent = 448,
    Rotary = 64,
    IndexHeads = 64,
    IndexDim = 128,
    Streams = 4,
    Experts = 256,
    Groups = 8,
    TopGroups = 4,
    Selected = 6,
    Vocabulary = 129280,
    PaddedVocabulary = 131072,
    Prompt = 256,
    Window = 128
];

/// Rotary configuration for windowed or YaRN-scaled compressed attention.
#[derive(Clone, Copy, Debug)]
pub struct Rotation(pub f64, pub f64, pub f64, pub f64, pub usize);

pub const COMPRESSED: Rotation = Rotation(160000.0, 16.0, 32.0, 1.0, 65536);
pub const WINDOWED: Rotation = Rotation(10000.0, 16.0, 32.0, 1.0, 0);
impl Rotation {
    /// Returns `[position][cos 32, sin 32]` FP32 rotary tables for `positions` tokens.
    pub fn turns(self, positions: usize) -> Vec<f32> {
        const DIM: usize = Rotary::SIZE;
        let Self(base, factor, fast, slow, original) = self;
        let mut freqs: Vec<f32> = (0..DIM / 2)
            .map(|i| 1.0 / (base as f32).powf((2 * i) as f32 / DIM as f32))
            .collect();
        if original > 0 {
            let corr = |r: f64| {
                DIM as f64 * (original as f64 / (r * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * base.ln())
            };
            let low = corr(fast).floor().max(0.0) as f32;
            let high = corr(slow).ceil().min((DIM - 1) as f64) as f32;
            for (i, freq) in freqs.iter_mut().enumerate() {
                let s = 1.0 - ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                *freq = *freq / factor as f32 * (1.0 - s) + *freq * s;
            }
        }
        (0..positions)
            .flat_map(|p| {
                let a = freqs.iter().map(move |f| p as f32 * f);
                a.clone().map(f32::cos).chain(a.map(f32::sin))
            })
            .collect()
    }
}

#[allow(dead_code)] // Marker fields validate checkpoint values during deserialization.
#[derive(Deserialize)]
struct RopeScaling {
    #[serde(alias = "type")]
    rope_type: Literal<"yarn">,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    original_max_position_embeddings: Constant<65536>,
}

#[allow(dead_code)] // Marker fields validate checkpoint values during deserialization.
#[derive(Deserialize)]
struct Quantization {
    quant_method: Literal<"fp8">,
    fmt: Literal<"e4m3">,
    activation_scheme: Literal<"dynamic">,
    weight_block_size: [Constant<128>; 2],
    scale_fmt: Literal<"ue8m0">,
    #[serde(default)]
    moe_quant_algo: Option<String>,
    #[serde(default)]
    group_size: Option<usize>,
}

/// Checkpoint configuration schema for published DeepSeek-V4 sizes.
#[allow(dead_code)] // Marker fields validate checkpoint values during deserialization.
#[derive(Deserialize)]
pub struct Config {
    vocab_size: config::Size<Vocabulary>,
    hidden_size: config::Size<Hidden>,
    moe_intermediate_size: config::Size<Intermediate>,
    num_hidden_layers: Constant<LAYERS>,
    num_attention_heads: config::Size<Heads>,
    num_key_value_heads: Constant<1>,
    head_dim: config::Size<HeadDim>,
    qk_rope_head_dim: config::Size<Rotary>,
    q_lora_rank: Constant<1024>,
    o_lora_rank: Constant<1024>,
    o_groups: Constant<8>,
    hidden_act: Literal<"silu">,
    swiglu_limit: f64,
    rms_norm_eps: f64,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(default)]
    tie_word_embeddings: Disabled,
    max_position_embeddings: usize,
    rope_theta: f64,
    rope_scaling: RopeScaling,
    n_routed_experts: config::Size<Experts>,
    #[serde(default)]
    n_routed_experts_per_layer: Option<Vec<usize>>,
    n_shared_experts: Constant<1>,
    num_experts_per_tok: config::Size<Selected>,
    num_hash_layers: Constant<HASH_LAYERS>,
    scoring_func: Literal<"sqrtsoftplus">,
    topk_method: Literal<"noaux_tc">,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
    sliding_window: Constant<WINDOW>,
    compress_ratios: Vec<usize>,
    compress_rope_theta: f64,
    index_n_heads: config::Size<IndexHeads>,
    index_head_dim: config::Size<IndexDim>,
    index_topk: Constant<INDEX_TOP_K>,
    hc_mult: config::Size<Streams>,
    hc_sinkhorn_iters: Constant<SINKHORN_ITERS>,
    hc_eps: f64,
    expert_dtype: Literal<"fp4">,
    quantization_config: Quantization,
}

impl Family for Size<"Flash"> {
    type Hf = Config;
}

impl TryFrom<Config> for Size<"Flash"> {
    type Error = io::Error;
    fn try_from(config: Config) -> io::Result<Self> {
        config.check("Flash", false).map(|()| Self)
    }
}

impl Family for Size<"Flash-REAP64"> {
    type Hf = Config;
}

impl TryFrom<Config> for Size<"Flash-REAP64"> {
    type Error = io::Error;
    fn try_from(config: Config) -> io::Result<Self> {
        config.check("Flash-REAP64", true).map(|()| Self)
    }
}

impl Config {
    fn check(self, size: &str, reap64: bool) -> io::Result<()> {
        let err = |k, msg: String| io::Error::new(k, msg);
        let mut expected = [if reap64 { PRUNED } else { Experts::SIZE }; LAYERS];
        expected[..HASH_LAYERS].fill(Experts::SIZE);
        let counts = self.n_routed_experts_per_layer;
        if counts.as_deref().is_some_and(|c| c != expected) || (counts.is_none() && reap64) {
            return Err(err(io::ErrorKind::InvalidData, format!("experts: {size}")));
        }
        if self.compress_ratios.get(..LAYERS) != Some(&COMPRESSION[..]) {
            return Err(err(io::ErrorKind::InvalidData, format!("ratios: {size}")));
        }
        let r = &self.rope_scaling;
        let floats = [
            ("rms_norm_eps", self.rms_norm_eps, 1e-6),
            ("hc_eps", self.hc_eps, 1e-6),
            ("swiglu_limit", self.swiglu_limit, 10.0),
            ("routed_scaling_factor", self.routed_scaling_factor, 1.5),
            ("rope_theta", self.rope_theta, WINDOWED.0),
            (
                "compress_rope_theta",
                self.compress_rope_theta,
                COMPRESSED.0,
            ),
            ("rope_scaling.factor", r.factor, COMPRESSED.1),
            ("rope_scaling.beta_fast", r.beta_fast, COMPRESSED.2),
            ("rope_scaling.beta_slow", r.beta_slow, COMPRESSED.3),
        ];
        if let Some((k, d, h)) = floats
            .into_iter()
            .find(|(_, d, h)| (*d as f32).to_bits() != (*h as f32).to_bits())
        {
            return Err(err(io::ErrorKind::InvalidData, format!("{k}: {d} != {h}")));
        }
        if self.max_position_embeddings < POSITIONS {
            return Err(err(
                io::ErrorKind::InvalidData,
                format!("ctx < {POSITIONS}"),
            ));
        }
        let want = if reap64 {
            (Some("NVFP4"), Some(16))
        } else {
            (None, None)
        };
        let q = &self.quantization_config;
        if !self.norm_topk_prob || (q.moe_quant_algo.as_deref(), q.group_size) != want {
            return Err(err(io::ErrorKind::Unsupported, format!("config: {size}")));
        }
        Ok(())
    }
}

/// Catalog leaf aliases: hyper-connections, compressed KV, sparse attention, MoE, and collectives.
pub type PreBranch = WeightedCollapse<Streams, HeadWeights<Streams, Hidden, EPSILON, Chips>>;
pub type PostMix =
    ManifoldMix<Streams, Coefficients<Streams, Hidden, SINKHORN_ITERS, EPSILON, Chips>>;
pub type HyperBlock<Body> = HyperMix<{ Streams::SIZE }, 1, PreBranch, Body, PostMix>;
pub type Pool<const RATIO: usize> = OnlinePool<RATIO, HeadDim, Chips, EPSILON>;
pub type IndexCodec = RecordCodec<IndexDim, Rotary, Fp8Key<3>, Chips>;
pub type LatentCodec = RecordCodec<HeadDim, Rotary, BlockScaled<64>, Chips>;
pub type Indexer = IndexSelect<INDEX_TOP_K, IndexHeads, IndexDim>;
pub type Attend = SparseLatentAttend<Heads, Latent, Rotary, INDEX_TOP_K, F32<ATTN_SCALE>>;
pub type HashRouter = TableRouter<Selected, Vocabulary, ROUTED_SCALE, Chips>;
pub type ScoreRouter =
    GroupScoreRouter<Experts, Groups, TopGroups, Selected, true, ROUTED_SCALE, Chips>;
pub type ExpertsMlp<W, const LOCAL: usize = 64> =
    GroupedSwiGlu<W, Hidden, Intermediate, LOCAL, Selected, Chips>;
pub type HashMoe<W, Shared = (), const LOCAL: usize = 64> =
    GroupedMoe<LOCAL, { Selected::SIZE }, HashRouter, ExpertsMlp<W, LOCAL>, Shared>;
pub type ScoreMoe<W, Shared = (), const LOCAL: usize = 64> =
    GroupedMoe<LOCAL, { Selected::SIZE }, ScoreRouter, ExpertsMlp<W, LOCAL>, Shared>;
pub type Reduce = AllReduce<Placement>;
pub type Scatter = ReduceScatter<Placement>;
pub type Exchange = AllToAll<Placement>;
pub type Layer<Attn, Moe> = Then<HyperBlock<Attn>, HyperBlock<Moe>>;

/// Catalog instantiation over [`DeepseekV4ForCausalLM`] using generic sparse and MoE leaves.
pub type Model<E, N, A, Pr, Wr, Po, Ml, W, Sh, Nm, Hd> = DeepseekV4ForCausalLM<
    E,
    N,
    A,
    StreamExpand<Streams>,
    Pr,
    Wr,
    Indexer,
    Attend,
    Po,
    Ml,
    ScoreRouter,
    ExpertsMlp<W>,
    (),
    Sh,
    Nm,
    PostMix,
    Hd,
    LAYERS,
>;

/// Five-level [`Mapping`] placements and zero-sized [`Method`] carriers for DeepSeek-V4 steps.
pub type HbmIo = HbmTensor<bf16, Chips, m![Prompt, Hidden]>;
pub type HyperTile = HyperMap<Prompt, Hidden, Chips>;
pub type PoolTile = PoolMap<Window, HeadDim, Chips>;
pub type CodecTile = CodecMap<Window, HeadDim, Chips>;
pub type IndexTile = IndexMap<Prompt, IndexHeads, IndexDim, Chips>;
pub type AttendTile = SparseAttendMap<Prompt, Heads, Latent, Chips>;
pub type MoeTile = MoeGroupMap<Prompt, Hidden, Chips>;
pub type SyncTile = CollectiveMap<Chips, Prompt, Hidden>;

pub type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
pub type MainNvfp4 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Nvfp4 }>;
pub type SubBf16 = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type Pdma = Method<{ Context::Pdma }, { Transfer::Pdma }>;

pub trait Step<H, E> = for<'s> Module<H, E, &'s mut (), Output = H>;
pub trait Sub<H> = Step<H, SubBf16>;
pub trait Main<H> = Step<H, MainBf16>;
pub trait Fp8<H> = Step<H, MainFp8>;
pub trait Nv4<H> = Step<H, MainNvfp4>;
pub trait Sync<H> = Step<H, Pdma>;

const _: () = {
    assert!(is_legal_mapping::<HbmIo>() && is_legal_mapping::<SyncTile>());
    assert!(fits_sram::<bf16, HyperTile>() && fits_sram::<f32, PoolTile>());
    assert!(fits_sram::<bf16, CodecTile>() && fits_sram::<bf16, IndexTile>());
    assert!(fits_sram::<bf16, AttendTile>() && fits_sram::<bf16, MoeTile>());
    assert!(
        is_legal_convert::<HbmIo, HyperTile>(Transfer::Tdma)
            && is_legal_convert::<HyperTile, PoolTile>(Transfer::Switch)
            && is_legal_convert::<PoolTile, CodecTile>(Transfer::Switch)
            && is_legal_convert::<CodecTile, IndexTile>(Transfer::Switch)
            && is_legal_convert::<IndexTile, AttendTile>(Transfer::Switch)
            && is_legal_convert::<AttendTile, HyperTile>(Transfer::Switch)
            && is_legal_convert::<HyperTile, MoeTile>(Transfer::Switch)
            && is_legal_convert::<MoeTile, SyncTile>(Transfer::Pdma)
            && is_legal_convert::<SyncTile, HyperTile>(Transfer::Pdma)
            && is_legal_convert::<HyperTile, HbmIo>(Transfer::Tdma)
    );
};

axes![
    BlockRows = 256,
    BlockHidden = 1024,
    BlockExperts = 64,
    BlockGroups = 8,
    BlockTopGroups = 4,
    BlockTopK = 6,
    SparseRows = 2,
    SparseIdxHeads = 8,
    SparseIdxDim = 32,
    SparseIdxEntries = 16,
    SparseAttnHeads = 8,
    SparseAttnLatent = 64,
    SparseAttnRotary = 32,
    SparseAttnWin = 16,
    MoeRows = 2,
    MoeHidden = 512,
    MoeInter = 512,
    MoeExperts = 32,
    MoeGroups = 4,
    MoeTopGroups = 2,
    MoeTopK = 2
];

pub const SPARSE_TOP_K: usize = 16;
pub const SPARSE_ATTN_SCALE: usize = geometry::scale(64);
pub const BLOCK_ROUTED_SCALE: u32 = ROUTED_SCALE;

pub type BlockCl = PoolCluster<BlockRows>;
pub type BlockSl = PoolSlice<BlockRows>;
pub type RouterSl = m![BlockRows # 256];

pub type BlockPoolStateHbm = StatePool<BlockRows, BlockHidden, Chip>;
pub type BlockPoolItemHbm = ItemPool<BlockRows, BlockHidden, Chip>;
pub type BlockStreamsHbm = StreamsHbm<Chip, BlockRows, Streams, BlockHidden>;
pub type BlockMatrixHbm = MatrixHbm<Chip, BlockRows, Streams, Dest<Streams>>;
pub type BlockPostHbm = RowVecHbm<Chip, BlockRows, Dest<Streams>>;
pub type BlockPreHbm = RowVecHbm<Chip, BlockRows, Eight>;
pub type RouterStreamsHbm = StreamsHbm<Chip, BlockRows, Streams, BlockExperts>;
pub type BlockRoutesHbm = Routes<BlockRows, BlockTopK, Chip>;

pub type BlockPoolStateDm = PoolState<BlockHidden, Chip, BlockCl, BlockSl>;
pub type BlockPoolItemDm = PoolItem<BlockHidden, Chip, BlockCl, BlockSl>;
pub type BlockStreamsDm = StreamsDm<Chip, BlockCl, BlockSl, Streams, BlockHidden>;
pub type BlockMatrixDm = MatrixDm<Chip, BlockCl, BlockSl, Streams, Dest<Streams>>;
pub type BlockPostDm = RowVecDm<Chip, BlockCl, BlockSl, Eight>;
pub type BlockPreDm = RowVecDm<Chip, BlockCl, BlockSl, Eight>;
pub type RouterStreamsDm = StreamsDm<Chip, BroadcastClusters, RouterSl, Streams, BlockExperts>;
pub type RouterPreDm = RowVecDm<Chip, BroadcastClusters, RouterSl, Eight>;
pub type BlockRoutesDm = DmRoutes<BlockRows, BlockTopK, Chip>;

pub type SparseIdxQuery = IndexQuery<SparseRows, SparseIdxHeads, SparseIdxDim, Chip>;
pub type SparseIdxKeys = PagedKeys<SparseIdxDim, Chip>;
pub type SparseIdxTable = IndexTable<SparseRows, SparseIdxEntries, Chip>;
pub type SparseAttnQuery =
    LatentQuery<SparseRows, SparseAttnHeads, SparseAttnLatent, SparseAttnRotary, Chip>;
pub type SparseAttnCache = PagedLatent<SparseAttnLatent, SparseAttnRotary, Chip>;
pub type SparseAttnWindow = LocalWindow<SparseRows, SparseAttnWin, Chip>;
pub type SparseAttnOutHbm =
    HbmTensor<bf16, Chip, m![SparseRows, SparseAttnHeads, SparseAttnLatent]>;

pub type BlockNvfp4Expert = ExpertProj<
    WeightBlockScaled<
        MoeHidden,
        MoeInter,
        f4e2m1,
        f8e4m3,
        Nvfp4Scales<MoeHidden, MoeInter>,
        Late<W4A16>,
    >,
    WeightBlockScaled<
        MoeHidden,
        MoeInter,
        f4e2m1,
        f8e4m3,
        Nvfp4Scales<MoeHidden, MoeInter>,
        Late<W4A16>,
    >,
    WeightBlockScaled<
        MoeInter,
        MoeHidden,
        f4e2m1,
        f8e4m3,
        Nvfp4Scales<MoeInter, MoeHidden>,
        Late<W4A16>,
    >,
    MoeHidden,
    MoeInter,
    Chip,
>;
pub type BlockMoeRouter =
    GroupScoreRouter<MoeExperts, MoeGroups, MoeTopGroups, MoeTopK, true, ROUTED_SCALE, Chip>;
pub type BlockMoeExperts = GroupedSwiGlu<BlockNvfp4Expert, MoeHidden, MoeInter, 4, MoeTopK, Chip>;
pub type BlockMoeLeaf = GroupedMoe<4, 2, BlockMoeRouter, BlockMoeExperts, ()>;
pub type MoeActsHbm = HbmTensor<bf16, Chip, m![MoeRows, MoeHidden]>;
pub type MoeLogitsHbm = HbmTensor<bf16, Chip, m![MoeRows, MoeExperts]>;
pub type MoeCountHbm = Value<Chip>;
pub type MoeOutHbm = HbmTensor<bf16, Chip, m![MoeRows, MoeHidden]>;

pub type BlockRouterLeaf = GroupScoreRouter<
    BlockExperts,
    BlockGroups,
    BlockTopGroups,
    BlockTopK,
    true,
    ROUTED_SCALE,
    Chip,
>;

/// Real 1-chip DeepSeek-V4 block composed strictly from generic leaves, driven by generated schedules.
#[derive(DeviceSend)]
pub struct NpuBlock {
    pub pool: OnlinePool<4, BlockHidden, Chip>,
    pub collapse: StreamCollapse<Streams>,
    pub mix: ManifoldMix<Streams>,
    pub router: BlockRouterLeaf,
    pub index: IndexSelect<SPARSE_TOP_K, SparseIdxHeads, SparseIdxDim>,
    pub attend: SparseLatentAttend<
        SparseAttnHeads,
        SparseAttnLatent,
        SparseAttnRotary,
        SPARSE_TOP_K,
        F32<SPARSE_ATTN_SCALE>,
    >,
    pub moe: BlockMoeLeaf,
}

/// Shared HBM inputs for Arm A (HBM-boundary) and Arm B (DM-fused) execution.
#[derive(DeviceSend)]
pub struct NpuBlockInput {
    pub pool_state: BlockPoolStateHbm,
    pub pool_item: BlockPoolItemHbm,
    pub streams: BlockStreamsHbm,
    pub res1: BlockMatrixHbm,
    pub post1_hbm: BlockPostHbm,
    pub post1_pad: BlockPreHbm,
    pub pre_w: BlockPreHbm,
    pub res2: BlockMatrixHbm,
    pub post2_hbm: BlockPostHbm,
    pub post2_pad: BlockPreHbm,
    pub router_streams: RouterStreamsHbm,
    pub idx_query: SparseIdxQuery,
    pub idx_keys: SparseIdxKeys,
    pub idx_table: SparseIdxTable,
    pub attn_query: SparseAttnQuery,
    pub attn_cache: SparseAttnCache,
    pub attn_window: SparseAttnWindow,
    pub moe_acts: MoeActsHbm,
    pub moe_logits: MoeLogitsHbm,
    pub moe_count: MoeCountHbm,
}

/// HBM outputs of the full DeepSeek-V4 block (identical across Arm A and Arm B).
pub type NpuBlockOutput = (
    BlockStreamsHbm,
    BlockPoolStateHbm,
    RouteSlots<i32, BlockRows, BlockTopK, Chip>,
    RouteSlots<f32, BlockRows, BlockTopK, Chip>,
    SparseAttnOutHbm,
    MoeOutHbm,
);

/// HBM outputs of the DM-fused vs HBM-boundary hyper+pool chain.
pub type NpuChainOutput = (BlockStreamsHbm, BlockPoolStateHbm);

#[inline(always)]
fn mv<A: Mapping, B: Mapping, const T: Transfer, H>(d: &mut Device, x: H) -> H {
    Convert::<A, B, T>::new().forward(d, (), &mut (), x)
}

/// Plain-Rust 43-layer vertical-slice execution order over [`Mapping`] and [`Method`].
pub fn step_order<H>(
    d: &mut Device,
    x: H,
    (expand, collapse, norm): (&impl Sub<H>, &impl Sub<H>, &impl Sub<H>),
    (hyper, head, sync): (&impl Sub<H>, &impl Fp8<H>, &impl Sync<H>),
    (pool_c4, pool_c128, codec): (&impl Main<H>, &impl Main<H>, &impl Fp8<H>),
    (index, attend): (&impl Main<H>, &impl Main<H>),
    (hash_moe, score_moe): (&impl Nv4<H>, &impl Nv4<H>),
) -> H {
    let (sub, main, fp8, nv4, pdma): (SubBf16, MainBf16, MainFp8, MainNvfp4, Pdma) =
        Default::default();
    let h = mv::<HbmIo, HyperTile, { Transfer::Tdma }, _>(d, x);
    let mut h = expand.forward(d, sub, &mut (), h);
    for (layer, &ratio) in COMPRESSION.iter().enumerate() {
        let q = if ratio == 0 {
            h
        } else {
            let p = mv::<HyperTile, PoolTile, { Transfer::Switch }, _>(d, h);
            let p = if ratio == 4 {
                pool_c4.forward(d, main, &mut (), p)
            } else {
                pool_c128.forward(d, main, &mut (), p)
            };
            let c = mv::<PoolTile, CodecTile, { Transfer::Switch }, _>(d, p);
            let c = codec.forward(d, fp8, &mut (), c);
            if ratio == 128 {
                let i = mv::<CodecTile, IndexTile, { Transfer::Switch }, _>(d, c);
                let i = index.forward(d, main, &mut (), i);
                mv::<IndexTile, AttendTile, { Transfer::Switch }, _>(d, i)
            } else {
                c
            }
        };
        let a = attend.forward(d, main, &mut (), q);
        let a = mv::<AttendTile, HyperTile, { Transfer::Switch }, _>(d, a);
        let a = hyper.forward(d, sub, &mut (), a);
        let e = mv::<HyperTile, MoeTile, { Transfer::Switch }, _>(d, a);
        let e = if layer < HASH_LAYERS {
            hash_moe.forward(d, nv4, &mut (), e)
        } else {
            score_moe.forward(d, nv4, &mut (), e)
        };
        let e = mv::<MoeTile, SyncTile, { Transfer::Pdma }, _>(d, e);
        let e = sync.forward(d, pdma, &mut (), e);
        let e = mv::<SyncTile, HyperTile, { Transfer::Pdma }, _>(d, e);
        h = hyper.forward(d, sub, &mut (), e);
    }
    let h = collapse.forward(d, sub, &mut (), h);
    let h = mv::<HyperTile, HbmIo, { Transfer::Tdma }, _>(d, h);
    let h = norm.forward(d, sub, &mut (), h);
    head.forward(d, fp8, &mut (), h)
}

#[device(chip = 1)]
pub fn dsv4_chain_hbm(
    device: &mut Device,
    block: &NpuBlock,
    input: &NpuBlockInput,
) -> NpuChainOutput {
    chain_hbm::chain_step(
        device,
        block,
        &mut (),
        &input.pool_state,
        &input.pool_item,
        &input.streams,
        &input.res1,
        &input.post1_hbm,
        &input.pre_w,
        &input.res2,
        &input.post2_hbm,
    )
}

#[device(chip = 1)]
pub fn dsv4_chain_dm(
    device: &mut Device,
    block: &NpuBlock,
    input: &NpuBlockInput,
) -> NpuChainOutput {
    let mut pool_state_dm: BlockPoolStateDm = input.pool_state.to_dm(&mut device.tdma);
    let pool_item_dm: BlockPoolItemDm = input.pool_item.to_dm(&mut device.tdma);
    let streams_dm: BlockStreamsDm = input.streams.to_dm(&mut device.tdma);
    let res1_dm: BlockMatrixDm = input.res1.to_dm(&mut device.tdma);
    let post1_dm: BlockPostDm = input.post1_pad.to_dm(&mut device.tdma);
    let pre_w_dm: BlockPreDm = input.pre_w.to_dm(&mut device.tdma);
    let res2_dm: BlockMatrixDm = input.res2.to_dm(&mut device.tdma);
    let post2_dm: BlockPostDm = input.post2_pad.to_dm(&mut device.tdma);
    let streams_out_dm = chain_dm::chain_step(
        device,
        block,
        &mut pool_state_dm,
        &pool_item_dm,
        &streams_dm,
        &res1_dm,
        &post1_dm,
        &pre_w_dm,
        &res2_dm,
        &post2_dm,
    );
    (
        streams_out_dm.to_hbm(&mut device.tdma),
        pool_state_dm.to_hbm(&mut device.tdma),
    )
}

#[device(chip = 1)]
pub fn dsv4_block_hbm(
    device: &mut Device,
    block: &NpuBlock,
    input: &NpuBlockInput,
) -> NpuBlockOutput {
    let (streams, pool_state, routes, attn, moe) = schedule_hbm::block_step(
        device,
        block,
        &mut (),
        &input.pool_state,
        &input.pool_item,
        &input.streams,
        &input.res1,
        &input.post1_hbm,
        &input.pre_w,
        &input.res2,
        &input.post2_hbm,
        &input.router_streams,
        &input.idx_query,
        &input.idx_keys,
        &input.idx_table,
        &input.attn_query,
        &input.attn_cache,
        &input.attn_window,
        &input.moe_acts,
        &input.moe_logits,
        &input.moe_count,
    );
    (
        streams,
        pool_state,
        routes.indices,
        routes.weights,
        attn,
        moe,
    )
}

#[device(chip = 1)]
pub fn dsv4_block_dm(
    device: &mut Device,
    block: &NpuBlock,
    input: &NpuBlockInput,
) -> NpuBlockOutput {
    let mut pool_state_dm: BlockPoolStateDm = input.pool_state.to_dm(&mut device.tdma);
    let pool_item_dm: BlockPoolItemDm = input.pool_item.to_dm(&mut device.tdma);
    let streams_dm: BlockStreamsDm = input.streams.to_dm(&mut device.tdma);
    let res1_dm: BlockMatrixDm = input.res1.to_dm(&mut device.tdma);
    let post1_dm: BlockPostDm = input.post1_pad.to_dm(&mut device.tdma);
    let pre_w_dm: BlockPreDm = input.pre_w.to_dm(&mut device.tdma);
    let res2_dm: BlockMatrixDm = input.res2.to_dm(&mut device.tdma);
    let post2_dm: BlockPostDm = input.post2_pad.to_dm(&mut device.tdma);
    let router_streams_dm: RouterStreamsDm = input.router_streams.to_dm(&mut device.tdma);
    let router_pre_dm: RouterPreDm = input.pre_w.to_dm(&mut device.tdma);
    let (streams_out_dm, routes_dm, attn, moe) = schedule_dm::block_step(
        device,
        block,
        &mut pool_state_dm,
        &pool_item_dm,
        &streams_dm,
        &res1_dm,
        &post1_dm,
        &pre_w_dm,
        &res2_dm,
        &post2_dm,
        &router_streams_dm,
        &router_pre_dm,
        &input.idx_query,
        &input.idx_keys,
        &input.idx_table,
        &input.attn_query,
        &input.attn_cache,
        &input.attn_window,
        &input.moe_acts,
        &input.moe_logits,
        &input.moe_count,
    );
    let routes = routes_dm.to_hbm(device);
    (
        streams_out_dm.to_hbm(&mut device.tdma),
        pool_state_dm.to_hbm(&mut device.tdma),
        routes.indices,
        routes.weights,
        attn,
        moe,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use io::ErrorKind::{InvalidData, Unsupported};

    fn published(reap64: bool) -> serde_json::Value {
        let mut doc: serde_json::Value = serde_json::from_str(
            r#"{"vocab_size":129280,"hidden_size":4096,"moe_intermediate_size":2048,"num_hidden_layers":43,"num_attention_heads":64,"num_key_value_heads":1,"head_dim":512,"qk_rope_head_dim":64,"q_lora_rank":1024,"o_lora_rank":1024,"o_groups":8,"hidden_act":"silu","swiglu_limit":10.0,"rms_norm_eps":1e-6,"max_position_embeddings":131072,"rope_theta":10000.0,"rope_scaling":{"rope_type":"yarn","factor":16.0,"beta_fast":32.0,"beta_slow":1.0,"original_max_position_embeddings":65536},"n_routed_experts":256,"n_shared_experts":1,"num_experts_per_tok":6,"num_hash_layers":3,"scoring_func":"sqrtsoftplus","topk_method":"noaux_tc","norm_topk_prob":true,"routed_scaling_factor":1.5,"sliding_window":128,"compress_rope_theta":160000.0,"index_n_heads":64,"index_head_dim":128,"index_topk":512,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,"expert_dtype":"fp4","quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic","weight_block_size":[128,128],"scale_fmt":"ue8m0"}}"#,
        )
        .unwrap();
        let mut counts = vec![if reap64 { PRUNED } else { Experts::SIZE }; LAYERS];
        counts[..HASH_LAYERS].fill(Experts::SIZE);
        doc["n_routed_experts_per_layer"] = serde_json::json!(counts);
        doc["compress_ratios"] = serde_json::json!(COMPRESSION.to_vec());
        if reap64 {
            doc["quantization_config"]["moe_quant_algo"] = serde_json::json!("NVFP4");
            doc["quantization_config"]["group_size"] = serde_json::json!(16);
        }
        doc
    }

    /// Published Flash and Flash-REAP64 configs parse cleanly while mismatched fields are refused.
    #[test]
    fn config_validates_sizes() {
        let (flash, reap) = (published(false), published(true));
        let kind = |r: io::Result<_>| r.unwrap_err().kind();
        assert!(Size::<"Flash">::parse(&flash).is_ok());
        assert!(Size::<"Flash-REAP64">::parse(&reap).is_ok());
        assert_eq!(kind(Size::<"Flash">::parse(&reap)), InvalidData);
        let mut bad = flash;
        bad["scoring_func"] = serde_json::json!("softmax");
        assert_eq!(kind(Size::<"Flash">::parse(&bad)), Unsupported);
    }

    /// Rotary tables satisfy unit-norm identity and YaRN scales low-frequency bands.
    #[test]
    fn rotation_preserves_norm() {
        let (win, comp, h) = (WINDOWED.turns(4), COMPRESSED.turns(4), Rotary::SIZE / 2);
        assert_eq!(win.len(), 4 * Rotary::SIZE);
        for t in [win.as_slice(), comp.as_slice()] {
            for r in t.chunks_exact(Rotary::SIZE) {
                assert!((0..h).all(|i| (r[i].hypot(r[h + i]) - 1.0).abs() < 1e-5));
            }
            assert!((t[0] - 1.0).abs() < 1e-6 && t[h].abs() < 1e-6);
        }
        assert_ne!(win[Rotary::SIZE..], comp[Rotary::SIZE..]);
    }

    /// Layer schedule partitions 43 layers into 2 window, 21 C4, 20 C128 and 3 hash / 40 score MoE.
    #[test]
    fn order_typechecks_leaves() {
        let c = |r| COMPRESSION.iter().filter(|&&x| x == r).count();
        assert_eq!((c(0), c(4), c(128), HASH_LAYERS), (2, 21, 20, 3));
        struct P;
        impl<E> Module<i32, E, &mut ()> for P {
            type Output = i32;
            fn forward(&self, _: &mut Device, _: E, _: &mut (), x: i32) -> i32 {
                x
            }
        }
        let _w: fn(&mut Device, i32) -> i32 = |d, x| {
            step_order(
                d,
                x,
                (&P, &P, &P),
                (&P, &P, &P),
                (&P, &P, &P),
                (&P, &P),
                (&P, &P),
            )
        };
    }
}
