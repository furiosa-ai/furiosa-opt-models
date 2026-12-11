//! Qwen4-35B-A3B-FP8 (`qwen4_35b`), 40-layer TP2 hybrid catalog over generic leaves and
//! scheduler-emitted plain Rust execution order.
//!
//! - [`Size`] validates the published `"35B-A3B"` checkpoint (`30` GDN + `10` block-paged QSA
//!   layers, `4`-stream low-rank gated residuals, `256` top-`8` block-FP8 experts plus a shared
//!   expert, and Layer-2 host-offloaded PLE n-gram hook).
//! - Schedule submodules are emitted verbatim by `furiosa-opt-core`.

use std::io;
use std::num::NonZeroUsize;

use furiosa_opt_core::{Transfer, fits_sram, is_legal_convert, is_legal_mapping};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use serde_json::Value;

use super::Glm5NextForCausalLM;
use crate::Branch;
use crate::load::Load;
use crate::models::config::{
    self, Absent, Constant, Disabled, Literal, Positive, Quantization, Scheme, compiled,
};
use crate::models::decoder::attention::Geometry;
use crate::models::{Class, Family};
use crate::modules::{
    attention::{self, SelectedMap},
    residual::hyper::{HyperMap, HyperMix},
};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::attention::gqa::Cache;
use crate::ops::collective::{AllReduce, CollectiveMap, Pieces, ReduceScatter};
use crate::ops::convolution::windowed::WindowedConv;
use crate::ops::linear::grouped_moe::{GroupedMoe, MoeGroupMap, StackedSwiGlu};
use crate::ops::linear::{GroupedFp8, Linear};
use crate::ops::normalization::{Centered, Rms};
use crate::ops::recurrent::gated_delta::{GatedDelta, GdnMap};
use crate::ops::rotary::PairFrequencies;
use crate::ops::routing::{SoftmaxTopKRouter, UNIT_SCALE};
use crate::tensor::memory::Memory;
use crate::tensor::parallel::{Parallel, Shard};
use crate::tensor::scalar::F32;

#[allow(
    clippy::let_and_return,
    unused_variables,
    unused_assignments,
    clippy::too_many_arguments
)]
pub mod full_step_40l_r512_schedule;
#[allow(
    clippy::let_and_return,
    unused_variables,
    unused_assignments,
    clippy::too_many_arguments
)]
pub mod full_step_40l_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_block_r512_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_block_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_full_block_r512_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_full_block_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_full_small_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_r512_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod gdn_small_schedule;
pub mod layers;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod qsa_block_r512_schedule;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod qsa_block_schedule;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod qsa_r512_schedule;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod qsa_schedule;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod qsa_small_schedule;
#[allow(clippy::let_and_return, unused_assignments, clippy::too_many_arguments)]
pub mod step_40l_r512_schedule;
#[allow(clippy::let_and_return, unused_assignments, clippy::too_many_arguments)]
pub mod step_40l_schedule;

pub const CLASS: Class = Class {
    family: "qwen4_35b",
    name: "ForConditionalGeneration",
};
pub const LAYERS: usize = 40;
pub const PERIOD: usize = 4;
pub const ATTN_LAYERS: usize = LAYERS / PERIOD;
pub const DELTA_LAYERS: usize = LAYERS - ATTN_LAYERS;
pub const EMBEDDED: usize = 2;
pub const THETA: f32 = 1e7;
pub const SECTIONS: [usize; 3] = [11, 11, 10];
pub const ROTATED: usize = 64;
pub const TRAINED: usize = 262_144;
pub const CONTEXT: usize = 1_000_000;
pub const EOS: usize = 248_044;
pub const CONVERTED: &str = "ple.ple_embedding.ngram_embedding";
pub const INDEXER_BUDGET: usize = 2048;
pub const INDEXER_BLOCK: usize = 4;
pub const PLE_NGRAM_SIZE: usize = 3;
pub const PLE_HEADS_PER_NGRAM: usize = 8;
pub const PLE_CONV_KERNEL: usize = 4;
pub const PLE_VOCAB_BASE: usize = 10_000_000;
pub(super) const EPSILON: usize = 1e-6_f32.to_bits() as usize;

pub const ORDER: &[Branch] = &{
    let mut order = [Branch::First; LAYERS];
    let mut at = PERIOD - 1;
    while at < LAYERS {
        order[at] = Branch::Second;
        at += PERIOD;
    }
    order[EMBEDDED - 1] = Branch::Third;
    order
};

axes![
    Vocabulary = 248320,
    QueryHeads = 16,
    KvHeads = 2,
    Head = 256,
    Rotated = 64,
    Intermediate = 512,
    LocalIntermediate = 256,
    Experts = 256,
    Selected = 8,
    Streams = 4,
    LowRank = 256,
    KeyHeads = 16,
    ValueHeads = 32,
    LocalKeyHeads = 8,
    LocalValHeads = 16,
    DeltaHead = 128,
    IndexerHeads = 4,
    IndexerHeadDim = 128,
    PleEmbed = 2048,
    Prompt = 256,
    ShardRows = 128,
    MoeWave = 8,
    Windows = 1968
];

pub type Hidden = geometry::Hidden<2048>;
pub type Placement = Parallel<2>;
pub type Chips = m![{ Symbol<Shard<2>> }];
pub type LayerRows = HbmTensor<bf16, Chips, m![{ Symbol<Pieces<ShardRows, 2>> }, Hidden]>;
pub type ShardLayerRows = HbmTensor<bf16, Chips, m![ShardRows, Hidden]>;
pub type Fp8Linear<In, Out> = Linear<In, Out, Chips, GroupedFp8<In, Out, Chips>>;

pub type HyperBlock<E, M, C> = HyperMix<{ Streams::SIZE }, { LowRank::SIZE }, E, M, C>;
pub type DeltaMixer<F, R, O> =
    GatedDelta<{ LocalKeyHeads::SIZE }, { LocalValHeads::SIZE }, { DeltaHead::SIZE }, 4, F, R, O>;
pub type SparseAttention<Q, W, S, A, P> = attention::Sparse<Q, W, S, A, P>;
pub type RoutedExperts<R, E, S = ()> = GroupedMoe<{ Experts::SIZE }, { Selected::SIZE }, R, E, S>;
pub type CausalConv<P> = WindowedConv<4, 1, 1, P>;
pub type Reduce = AllReduce<Placement>;
pub type Scatter = ReduceScatter<Placement>;

pub type Q4Router = SoftmaxTopKRouter<Experts, Selected, Hidden, Chips, true, UNIT_SCALE>;
pub type Q4Routed = StackedSwiGlu<
    Pieces<ShardRows, 2>,
    Hidden,
    LocalIntermediate,
    Experts,
    Selected,
    MoeWave,
    Chips,
>;

#[rustfmt::skip]
pub type Model<E, Exp, Pr, W, Sel, Att, Po, Mlp, R, Ex, Wt, Sh, Add, Nm, Mg, InP, Conv, QkN, Rec, Gate, OutP, Hd> =
    Glm5NextForCausalLM<
        E, Exp, Pr, W, Sel, Att, Po, Mlp, R, Ex, Wt, Sh, Add, Nm, Mg, InP, Conv, QkN, Rec, Gate,
        OutP, Hd, ATTN_LAYERS, DELTA_LAYERS, ORDER,
    >;

/// Layer-2 PLE hook weight layout; the 10M-entry n-gram table stays offloaded in host RAM.
#[derive(DeviceSend, Load)]
pub struct PleHook<Proj = Fp8Linear<PleEmbed, Hidden>, Conv = CausalConv<()>> {
    #[load(rename = "ple_proj")]
    pub proj: Proj,
    #[load(rename = "ple_conv")]
    pub conv: Conv,
}

pub type HbmIo = HbmTensor<bf16, Chips, m![Prompt, Hidden]>;
pub type HyperTile = HyperMap<Prompt, Hidden, Chips>;
pub type GdnTile = GdnMap<Prompt, LocalValHeads, DeltaHead, Chips, 32>;
pub type IndexTile = SelectedMap<Prompt, IndexerHeads, IndexerHeadDim, Chips, 32>;
pub type MoeTile = MoeGroupMap<Prompt, Hidden, Chips>;
pub type SyncTile = CollectiveMap<Chips, Prompt, Hidden>;

const _: () = {
    assert!(Windows::SIZE == CONTEXT.div_ceil(16 * Cache::SIZE) * 16);
    assert!(<Chips as M>::SIZE == 2);
    assert!(is_legal_mapping::<HbmIo>() && is_legal_mapping::<SyncTile>());
    assert!(fits_sram::<bf16, HyperTile>() && fits_sram::<bf16, GdnTile>());
    assert!(fits_sram::<bf16, IndexTile>() && fits_sram::<bf16, MoeTile>());
    assert!(
        is_legal_convert::<HbmIo, HyperTile>(Transfer::Tdma)
            && is_legal_convert::<HyperTile, GdnTile>(Transfer::Switch)
            && is_legal_convert::<HyperTile, IndexTile>(Transfer::Switch)
            && is_legal_convert::<GdnTile, HyperTile>(Transfer::Switch)
            && is_legal_convert::<IndexTile, HyperTile>(Transfer::Switch)
            && is_legal_convert::<HyperTile, MoeTile>(Transfer::Switch)
            && is_legal_convert::<MoeTile, SyncTile>(Transfer::Pdma)
            && is_legal_convert::<SyncTile, HyperTile>(Transfer::Pdma)
            && is_legal_convert::<HyperTile, HbmIo>(Transfer::Tdma)
    );
};

/// Published Qwen4-35B-A3B checkpoint size with validated rotary frequencies and context window.
pub struct Size<const N: &'static str> {
    pub frequencies: PairFrequencies<Rotated>,
    pub window: usize,
}

impl Geometry for Size<"35B-A3B"> {
    const SIZE: &'static str = "35B-A3B";
    const FAMILY: &'static str = "qwen4_35b";
    type Queries = QueryWidth<4096>;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<8>;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> =
        Rms<Centered<<X as Memory>::Tensor<bf16, m![1], m![W]>>, F32<EPSILON>>;
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Checkpoint schema for Qwen4-35B-A3B conditional checkpoints.
#[allow(dead_code)] // Refinement fields validate checkpoint values during deserialization.
#[derive(Deserialize)]
pub struct Config {
    #[serde(flatten, deserialize_with = "config::text")]
    text: Text,
    quantization_config: Option<Value>,
    #[serde(default)]
    tie_word_embeddings: Disabled,
}

#[allow(dead_code)] // Refinement fields validate checkpoint values during deserialization.
#[derive(Deserialize)]
struct Text {
    model_type: Literal<"qwen4_exp_text">,
    hidden_size: Constant<{ Hidden::SIZE }>,
    vocab_size: Constant<{ Vocabulary::SIZE }>,
    num_hidden_layers: Constant<LAYERS>,
    layer_types: Vec<Mixer>,
    hidden_act: Literal<"silu">,
    rms_norm_eps: f32,
    #[serde(default)]
    tie_word_embeddings: Disabled,
    max_position_embeddings: NonZeroUsize,
    hc_count: Constant<{ Streams::SIZE }>,
    hc_lowrank: Constant<{ LowRank::SIZE }>,
    num_attention_heads: Constant<{ QueryHeads::SIZE }>,
    num_key_value_heads: Constant<{ KvHeads::SIZE }>,
    head_dim: Constant<{ Head::SIZE }>,
    #[serde(default)]
    attention_bias: Disabled,
    partial_rotary_factor: Option<f32>,
    rope_parameters: Rope,
    #[serde(default)]
    rope_scaling: Absent,
    indexer_n_heads: Constant<{ IndexerHeads::SIZE }>,
    indexer_kv_heads: Constant<1>,
    indexer_head_dim: Constant<{ IndexerHeadDim::SIZE }>,
    indexer_budget: Constant<INDEXER_BUDGET>,
    indexer_compress_ratio: Constant<INDEXER_BLOCK>,
    linear_num_key_heads: Constant<{ KeyHeads::SIZE }>,
    linear_num_value_heads: Constant<{ ValueHeads::SIZE }>,
    linear_key_head_dim: Constant<{ DeltaHead::SIZE }>,
    linear_value_head_dim: Constant<{ DeltaHead::SIZE }>,
    linear_conv_kernel_dim: Constant<4>,
    output_gate_type: Literal<"sigmoid">,
    mamba_ssm_dtype: Literal<"float32">,
    num_experts: Constant<{ Experts::SIZE }>,
    num_experts_per_tok: Constant<{ Selected::SIZE }>,
    moe_intermediate_size: Constant<{ Intermediate::SIZE }>,
    shared_expert_intermediate_size: Constant<{ Intermediate::SIZE }>,
    norm_topk_prob: Option<bool>,
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: Option<Constant<{ PleEmbed::SIZE }>>,
    ple_conv_kernel_size: Constant<PLE_CONV_KERNEL>,
    ngram_size: Constant<PLE_NGRAM_SIZE>,
    heads_per_ngram: Constant<PLE_HEADS_PER_NGRAM>,
    ngram_vocab_size_base: Constant<PLE_VOCAB_BASE>,
    make_ngram_vocab_size_divisible_by: Constant<128>,
    split_ngram_parts: Constant<128>,
    eos_token_id: Constant<EOS>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
enum Mixer {
    #[serde(rename = "linear_attention")]
    Delta,
    #[serde(rename = "full_attention", alias = "indexed_attention")]
    Attention,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: Positive,
    factor: Option<Positive>,
    original_max_position_embeddings: Option<NonZeroUsize>,
    partial_rotary_factor: Option<f32>,
    mrope_interleaved: Option<bool>,
    mrope_section: Option<[usize; 3]>,
}

#[derive(Deserialize)]
struct Converted {
    #[serde(default)]
    modules_to_convert: Vec<String>,
}

impl<const N: &'static str> TryFrom<Config> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let unsupported = |reason: String| io::Error::new(io::ErrorKind::Unsupported, reason);
        let t = config.text;
        let rope = t.rope_parameters;
        let expected: Vec<Mixer> = ORDER
            .iter()
            .map(|&b| match b {
                Branch::Second => Mixer::Attention,
                _ => Mixer::Delta,
            })
            .collect();
        let (theta, rot) = (rope.rope_theta.get(), ROTATED as f32 / Head::SIZE as f32);
        compiled("layer_types", t.layer_types, expected)?;
        compiled("ple_layer_ids", t.ple_layer_ids, vec![EMBEDDED])?;
        compiled("rms_norm_eps", t.rms_norm_eps, 1e-6)?;
        compiled("norm_topk_prob", t.norm_topk_prob.unwrap_or(true), true)?;
        compiled("rope_theta", theta, THETA)?;
        compiled(
            "mrope_interleaved",
            rope.mrope_interleaved.unwrap_or(true),
            true,
        )?;
        compiled(
            "mrope_section",
            rope.mrope_section.unwrap_or(SECTIONS),
            SECTIONS,
        )?;
        compiled(
            "partial_rotary_factor",
            rope.partial_rotary_factor.or(t.partial_rotary_factor),
            Some(rot),
        )?;
        let (window, amplitude, factor) = match rope.rope_type.as_str() {
            "default" => (TRAINED, 1.0, 1.0),
            "yarn" => {
                let orig = rope.original_max_position_embeddings.map(NonZeroUsize::get);
                compiled("factor", rope.factor.map(Positive::get), Some(4.0))?;
                compiled("original_max_position_embeddings", orig, Some(TRAINED))?;
                (CONTEXT, 0.1 * 4.0_f64.ln() + 1.0, 4.0_f32)
            }
            other => return Err(unsupported(format!("rope_type: {other}"))),
        };
        if t.max_position_embeddings.get() > window {
            return Err(unsupported(format!("max_position_embeddings > {window}")));
        }
        let corr = |r: f64| {
            ROTATED as f64 * (TRAINED as f64 / (r * std::f64::consts::TAU)).ln()
                / (2.0 * f64::from(THETA).ln())
        };
        let (low, high) = (corr(32.0).floor() as f32, corr(1.0).ceil() as f32);
        let pairs: Vec<f64> = (0..ROTATED / 2)
            .map(|i| {
                let p = THETA.powf((2 * i) as f32 / ROTATED as f32);
                if factor == 1.0 {
                    return f64::from(1.0 / p);
                }
                let k = 1.0 - ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                f64::from(1.0 / (factor * p) * (1.0 - k) + 1.0 / p * k)
            })
            .collect();
        let frequencies = PairFrequencies::new(&pairs, amplitude)?;
        let blocks = || unsupported("quantization_config: requires 128x128 block E4M3".into());
        let declared = config.quantization_config.ok_or_else(blocks)?;
        let q: Quantization = config::parse(&declared)?;
        if q.scheme != Scheme::Block {
            return Err(blocks());
        }
        compiled("kv_cache_scheme", q.kv_cache, false)?;
        let Converted { modules_to_convert } = config::parse(&declared)?;
        compiled(
            "modules_to_convert",
            modules_to_convert,
            vec![CONVERTED.into()],
        )?;
        Ok(Size {
            frequencies,
            window,
        })
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn published(yarn: bool) -> Value {
        let mut doc: Value = serde_json::from_str(
            r#"{"text_config":{"model_type":"qwen4_exp_text","hidden_size":2048,"vocab_size":248320,"num_hidden_layers":40,"layer_types":[],"hidden_act":"silu","rms_norm_eps":1e-6,"max_position_embeddings":262144,"hc_count":4,"hc_lowrank":256,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"rope_parameters":{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[11,11,10]},"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"output_gate_type":"sigmoid","mamba_ssm_dtype":"float32","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"norm_topk_prob":true,"ple_layer_ids":[2],"ple_embed_dim":2048,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":128,"split_ngram_parts":128,"eos_token_id":248044},"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic","weight_block_size":[128,128],"modules_to_convert":["ple.ple_embedding.ngram_embedding"]}}"#,
        )
        .unwrap();
        let types: Vec<&str> = ORDER
            .iter()
            .map(|&b| {
                if b == Branch::Second {
                    "indexed_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        doc["text_config"]["layer_types"] = serde_json::json!(types);
        if yarn {
            let tc = &mut doc["text_config"];
            tc["max_position_embeddings"] = serde_json::json!(CONTEXT);
            tc["rope_parameters"]["rope_type"] = serde_json::json!("yarn");
            tc["rope_parameters"]["factor"] = serde_json::json!(4.0);
            tc["rope_parameters"]["original_max_position_embeddings"] = serde_json::json!(TRAINED);
        }
        doc
    }

    /// Published Qwen4-35B-A3B configs validate default and 1M YaRN encodings and refuse mismatches.
    #[test]
    fn config_validates_qwen4_35b_and_refuses_mismatch() {
        let parse = |v: &Value| Size::<"35B-A3B">::parse(v);
        assert_eq!(parse(&published(false)).unwrap().window, TRAINED);
        assert_eq!(parse(&published(true)).unwrap().window, CONTEXT);
        let mut bad = published(false);
        bad["text_config"]["hc_lowrank"] = serde_json::json!(320);
        assert_eq!(
            parse(&bad).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }
}
