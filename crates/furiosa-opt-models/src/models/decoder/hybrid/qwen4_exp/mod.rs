//! Qwen3.8-Flash-Next (`qwen4_exp`), 48-layer TP4 hybrid catalog over generic leaves and
//! scheduler-emitted plain Rust execution order.
//!
//! - [`Size`] validates the published `"Flash-Next"` checkpoint (`36` GDN + `12` indexed sparse
//!   attention layers, `4`-stream hyper-connections, `512` top-`10` block-FP8 experts, PLE n-gram
//!   layer at index `1`).
//! - Catalog aliases compose [`HyperMix`], [`GatedDelta`], [`attention::Sparse`], [`GroupedMoe`],
//!   [`WindowedConv`], and TP4 collectives over [`Glm5NextForCausalLM`].
//! - [`schedule`] and [`layer_schedule`] are emitted verbatim by `furiosa-opt-core`.

use std::{io, num::NonZeroUsize};

use furiosa_opt_core::{Module, Transfer, fits_sram, is_legal_convert, is_legal_mapping};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use serde_json::Value;

use super::Glm5NextForCausalLM;
pub use super::{StepLeaf, StepState, StepValue};
use crate::Branch;
use crate::models::{
    Class, Family,
    config::{self, Absent, Constant, Disabled, Literal, Positive, Quantization, Scheme, compiled},
    decoder::attention::Geometry,
};
use crate::modules::{
    attention::{self, SelectedMap},
    residual::hyper::{HyperMap, HyperMix},
};
use crate::ops::{
    attention::{
        geometry::{self, QueryGroups, QueryWidth},
        gqa::Cache,
    },
    collective::{AllGather, AllReduce, AllToAll, CollectiveMap, Pieces, ReduceScatter},
    convolution::windowed::WindowedConv,
    linear::{
        GroupedFp8, Linear,
        grouped_moe::{GroupedMoe, MoeGroupMap},
    },
    normalization::{Centered, Rms, RmsNorm},
    pointwise::SwiGlu,
    recurrent::gated_delta::{GatedDelta, GdnMap},
    rotary::PairFrequencies,
    swiglu::GateUp,
};
use crate::tensor::{
    form::grouped::{self, Grouped},
    memory::Memory,
    parallel::{Parallel, Shard},
    scalar::F32,
};

pub mod full_step;
#[allow(clippy::let_and_return)]
pub mod gdn_block_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_schedule;
pub mod hybrid;
#[allow(clippy::let_and_return)]
pub mod hybrid_schedule;
#[allow(clippy::let_and_return)]
pub mod layer_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod qsa_block_schedule;
#[allow(clippy::let_and_return, unused_variables)]
pub mod qsa_schedule;
#[allow(clippy::let_and_return)]
pub mod schedule;
#[allow(clippy::let_and_return, clippy::too_many_arguments)]
pub mod step_48l_schedule;

pub const CLASS: Class = Class {
    family: "qwen4_exp",
    name: "ForConditionalGeneration",
};
pub const LAYERS: usize = 48;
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

#[rustfmt::skip]
axes![
    Vocabulary = 248320, KvHeads = 2, Head = 256, Rotated = 64, Intermediate = 640, Experts = 512,
    LocalExperts = 128, Selected = 10, Streams = 4, LowRank = 320, KeyHeads = 16, ValueHeads = 48,
    LocalKeyHeads = 4, LocalValHeads = 12, DeltaHead = 128, IndexerHeads = 4, IndexerHeadDim = 128,
    PleEmbed = 2560, Prompt = 256, ShardRows = 32, Windows = 1968
];

pub type Hidden = geometry::Hidden<2560>;
pub type Placement = Parallel<4>;
pub type Chips = m![{ Symbol<Shard<4>> }];
pub type LayerTile = Pieces<ShardRows, 4>;
pub type LayerRows = HbmTensor<bf16, Chips, m![{ Symbol<LayerTile> }, Hidden]>;
pub type ShardLayerRows = HbmTensor<bf16, Chips, m![ShardRows, Hidden]>;
pub type PackedWeight<I, O> =
    Grouped<I, O, Chips, HbmTensor<bf16, Chips, grouped::Layout<I, O, LayerTile>>, LayerTile>;
pub type PackedLinear<I, O> = Linear<I, O, Chips, PackedWeight<I, O>>;
pub type PackedFp8Linear<I, O> = Linear<I, O, Chips, GroupedFp8<I, O, Chips, LayerTile>>;
pub type HyperBlock<E, M, C> = HyperMix<{ Streams::SIZE }, { LowRank::SIZE }, E, M, C>;
pub type DeltaMixer<F, R, O> =
    GatedDelta<{ LocalKeyHeads::SIZE }, { LocalValHeads::SIZE }, { DeltaHead::SIZE }, 4, F, R, O>;
pub type SparseAttention<Q, W, S, A, P> = attention::Sparse<Q, W, S, A, P>;
pub type RoutedExperts<R, E, S = ()> =
    GroupedMoe<{ LocalExperts::SIZE }, { Selected::SIZE }, R, E, S>;
pub type CausalConv<P> = WindowedConv<4, 1, 1, P>;
pub type Reduce = AllReduce<Placement>;
pub type Scatter = ReduceScatter<Placement>;
pub type Exchange = AllToAll<Placement>;
pub type Gather = AllGather<Placement>;

#[rustfmt::skip]
pub type Model<E, Exp, Pr, W, Sel, Att, Po, Mlp, R, Ex, Wt, Sh, Add, Nm, Mg, InP, Conv, QkN, Rec, Gate, OutP, Hd> =
    Glm5NextForCausalLM<
        E, Exp, Pr, W, Sel, Att, Po, Mlp, R, Ex, Wt, Sh, Add, Nm, Mg, InP, Conv, QkN, Rec, Gate,
        OutP, Hd, ATTN_LAYERS, DELTA_LAYERS, ORDER,
    >;

pub type HbmIo = HbmTensor<bf16, Chips, m![Prompt, Hidden]>;
pub type HyperTile = HyperMap<Prompt, Hidden, Chips>;
pub type GdnTile = GdnMap<Prompt, LocalValHeads, DeltaHead, Chips, 32>;
pub type IndexTile = SelectedMap<Prompt, IndexerHeads, IndexerHeadDim, Chips, 32>;
pub type MoeTile = MoeGroupMap<Prompt, Hidden, Chips>;
pub type SyncTile = CollectiveMap<Chips, Prompt, Hidden>;

const _: () = {
    assert!(Windows::SIZE == CONTEXT.div_ceil(16 * Cache::SIZE) * 16);
    assert!(<Chips as M>::SIZE == 4);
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

#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod gdn_prefill_block_schedule;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod qsa_prefill_block_schedule;
#[allow(clippy::let_and_return, unused_variables, clippy::too_many_arguments)]
pub mod step_48l_prefill_schedule;

/// Published Flash-Next checkpoint size, carrying validated rotary frequencies and context window.
pub struct Size<const N: &'static str> {
    pub frequencies: PairFrequencies<Rotated>,
    pub window: usize,
}

impl Geometry for Size<"Flash-Next"> {
    const SIZE: &'static str = "Flash-Next";
    const FAMILY: &'static str = "qwen4_exp";
    type Queries = QueryWidth<6144>;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<12>;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> =
        Rms<Centered<<X as Memory>::Tensor<bf16, m![1], m![W]>>, F32<EPSILON>>;
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Checkpoint schema for Flash-Next conditional checkpoints.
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
    num_attention_heads: Constant<24>,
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
    ple_conv_kernel_size: Constant<4>,
    ngram_size: Constant<3>,
    heads_per_ngram: Constant<8>,
    ngram_vocab_size_base: Constant<20_000_000>,
    make_ngram_vocab_size_divisible_by: Constant<128>,
    split_ngram_parts: Constant<128>,
    seed: Option<Constant<1234>>,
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
        let m_int = rope.mrope_interleaved.unwrap_or(true);
        let m_sec = rope.mrope_section.unwrap_or(SECTIONS);
        let p_rot = rope.partial_rotary_factor.or(t.partial_rotary_factor);
        compiled("layer_types", t.layer_types, expected)?;
        compiled("ple_layer_ids", t.ple_layer_ids, vec![EMBEDDED])?;
        compiled("rms_norm_eps", t.rms_norm_eps, 1e-6)?;
        compiled("norm_topk_prob", t.norm_topk_prob.unwrap_or(true), true)?;
        compiled("rope_theta", theta, THETA)?;
        compiled("mrope_interleaved", m_int, true)?;
        compiled("mrope_section", m_sec, SECTIONS)?;
        compiled("partial_rotary_factor", p_rot, Some(rot))?;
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

/// Real 4-chip NPU layer composed strictly from generic leaves, driven by [`layer_schedule`].
#[derive(DeviceSend)]
pub struct NpuLayer {
    pub norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: PackedLinear<Hidden, QueryWidth<6144>>,
    pub o_proj: PackedLinear<QueryWidth<6144>, Hidden>,
    pub reduce: Reduce,
    pub gate_up: PackedLinear<Hidden, GateUp<Intermediate>>,
    pub swiglu: SwiGlu,
    pub down: PackedLinear<Intermediate, Hidden>,
    pub scatter: Scatter,
}

/// Catalog model struct matching [`schedule::step`]'s emitted `Module::forward` leaf calls.
pub struct StepModel {
    pub expand: StepLeaf,
    pub ple: StepLeaf,
    pub gdn: DeltaMixer<StepLeaf, StepLeaf, StepLeaf>,
    pub attn: attention::Selected<StepLeaf, StepLeaf>,
    pub hyper: HyperBlock<StepLeaf, StepLeaf, StepLeaf>,
    pub moe: RoutedExperts<StepLeaf, StepLeaf>,
    pub sync: StepLeaf,
    pub collapse: StepLeaf,
    pub norm: StepLeaf,
    pub head: StepLeaf,
}

impl Default for StepModel {
    fn default() -> Self {
        let z = StepLeaf(0);
        Self {
            expand: z,
            ple: StepLeaf(3),
            gdn: DeltaMixer::new(z, StepLeaf(1), z),
            attn: attention::Selected {
                write: z,
                selector: StepLeaf(2),
            },
            hyper: HyperBlock::new(z, StepLeaf(4), z),
            moe: RoutedExperts::new(z, StepLeaf(5), ()),
            sync: StepLeaf(6),
            collapse: z,
            norm: z,
            head: z,
        }
    }
}

impl<E: Copy> Module<StepValue, E, &mut StepState> for attention::Selected<StepLeaf, StepLeaf> {
    type Output = StepValue;
    fn forward(&self, d: &mut Device, e: E, s: &mut StepState, x: StepValue) -> StepValue {
        Module::forward(&self.selector, d, e, s, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;

    fn published(yarn: bool) -> Value {
        let mut doc: Value = serde_json::from_str(
            r#"{"text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"vocab_size":248320,"num_hidden_layers":48,"layer_types":[],"hidden_act":"silu","rms_norm_eps":1e-6,"max_position_embeddings":262144,"hc_count":4,"hc_lowrank":320,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,"rope_parameters":{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[11,11,10]},"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"output_gate_type":"sigmoid","mamba_ssm_dtype":"float32","num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"shared_expert_intermediate_size":640,"norm_topk_prob":true,"ple_layer_ids":[2],"ple_embed_dim":2560,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128,"split_ngram_parts":128,"eos_token_id":248044},"quantization_config":{"quant_method":"fp8","activation_scheme":"dynamic","weight_block_size":[128,128],"modules_to_convert":["ple.ple_embedding.ngram_embedding"]}}"#,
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

    /// Published Flash-Next configs validate default and 1M YaRN encodings and refuse mismatches.
    #[test]
    fn config_validates_flash_next_and_refuses_mismatch() {
        let parse = |v: &Value| Size::<"Flash-Next">::parse(v);
        assert_eq!(parse(&published(false)).unwrap().window, TRAINED);
        assert_eq!(parse(&published(true)).unwrap().window, CONTEXT);
        let mut bad = published(false);
        bad["text_config"]["hc_count"] = serde_json::json!(2);
        assert_eq!(
            parse(&bad).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }

    /// Emitted 48-layer schedule traverses 36 GDN, 12 indexed attention, 1 PLE, 96 hyper mixes, and 48 MoE+sync.
    #[test]
    fn generated_schedule_executes_48_layers_over_generic_leaves() {
        let (model, mut state) = (StepModel::default(), StepState::default());
        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let out = schedule::step(&mut device, &model, &mut state, 1);
        assert_eq!(
            state.counts,
            [DELTA_LAYERS, ATTN_LAYERS, 1, 2 * LAYERS, LAYERS, LAYERS]
        );
        assert!(out > 0);
    }
}

/// Four-chip NPU kernel executing the scheduler-emitted Flash-Next layer schedule verbatim.
#[device(chip = 4)]
pub fn flash_next_layer(
    device: &mut Device,
    layer: &NpuLayer,
    input: &LayerRows,
) -> ShardLayerRows {
    layer_schedule::layer_step(device, layer, &mut (), input)
}
