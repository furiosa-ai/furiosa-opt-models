//! Qwen3.6 MoE (`qwen3_6_moe`), 40-layer TP2 hybrid catalog over generic leaves and
//! scheduler-emitted plain Rust execution order.
//!
//! - [`Size`] validates the published `"35B-A3B"` checkpoint (`30` GDN + `10` gated full-attention
//!   layers, `256` top-`8` block-FP8 experts plus a gated shared expert).
//! - Catalog aliases compose [`GatedDelta`], [`attention::Cached`], [`GroupedMoe`], [`Linear`],
//!   [`Rms`], [`prefix::Rotary`], [`WindowedConv`], and TP2 collectives over [`language::Hybrid`].
//! - [`schedule`] and [`layer_schedule`] are emitted verbatim by `furiosa-opt-core`.

#![allow(clippy::let_and_return)]

use std::io;
use std::num::NonZeroUsize;

use furiosa_opt_core::{
    Context, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use serde_json::Value;

pub use super::{StepLeaf, StepState, StepValue};

use crate::Branch;
use crate::models::config::{
    self, Absent, Constant, Disabled, Literal, Positive, Quantization, Scheme, compiled,
};
use crate::models::decoder::attention::Geometry;
use crate::models::{Class, Family};
use crate::modules::{
    attention::{self, SelectedMap},
    language, transformer,
};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::attention::gqa::{Cache, GqaMap};
use crate::ops::collective::{AllReduce, CollectiveMap, Pieces, ReduceScatter};
use crate::ops::convolution::windowed::WindowedConv;
use crate::ops::linear::grouped_moe::{GroupedMoe, MoeGroupMap, StackedSwiGlu};
use crate::ops::linear::{GroupedFp8, Linear, Quantized};
use crate::ops::normalization::{Centered, Rms, RmsNorm};
use crate::ops::pointwise::SwiGlu;
use crate::ops::pointwise::add::Add;
use crate::ops::recurrent::gated_delta::{GatedDelta, GdnMap};
use crate::ops::rotary::prefix;
use crate::ops::routing::{SoftmaxTopKRouter, UNIT_SCALE};
use crate::ops::swiglu::GateUp;
use crate::tensor::memory::Memory;
use crate::tensor::parallel::{Parallel, Shard};
use crate::tensor::scalar::F32;

pub mod attn_moe_fused_r512_schedule;
pub mod attn_moe_fused_schedule;
pub mod attn_moe_r512_schedule;
pub mod attn_moe_schedule;
pub mod gdn_moe_fused_r512_schedule;
pub mod gdn_moe_fused_schedule;
pub mod gdn_moe_r512_schedule;
pub mod gdn_moe_schedule;
pub mod layer_schedule;
pub mod layers;
pub mod moe_schedule;
pub mod schedule;
pub mod step_40l_r512_schedule;
pub mod step_40l_schedule;

pub const CLASS: Class = Class {
    family: "qwen3_5_moe",
    name: "ForConditionalGeneration",
};
pub const LAYERS: usize = 40;
pub const PERIOD: usize = 4;
pub const ATTN_LAYERS: usize = LAYERS / PERIOD;
pub const DELTA_LAYERS: usize = LAYERS - ATTN_LAYERS;
pub const THETA: f32 = 1e7;
pub const SECTIONS: [usize; 3] = [11, 11, 10];
pub const ROTATED: usize = 64;
pub const CONTEXT: usize = 262_144;
pub const EOS: usize = 248_044;
const EPSILON: usize = 1e-6_f32.to_bits() as usize;

pub const ORDER: &[Branch] = &Branch::periodic::<LAYERS>(PERIOD);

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
    KeyHeads = 16,
    ValueHeads = 32,
    LocalKeyHeads = 8,
    LocalValHeads = 16,
    DeltaHead = 128,
    Prompt = 256,
    ShardRows = 128,
    MoeWave = 8,
    Windows = 512
];

pub type Hidden = geometry::Hidden<2048>;
pub type Placement = Parallel<2>;
pub type Chips = m![{ Symbol<Shard<2>> }];
pub type LayerRows = HbmTensor<bf16, Chips, m![{ Symbol<Pieces<ShardRows, 2>> }, Hidden]>;
pub type ShardLayerRows = HbmTensor<bf16, Chips, m![ShardRows, Hidden]>;

pub type DeltaMixer<F, R, O> =
    GatedDelta<{ LocalKeyHeads::SIZE }, { LocalValHeads::SIZE }, { DeltaHead::SIZE }, 4, F, R, O>;
pub type FullAttention<Q, W, R, A, P> =
    attention::Cached<Q, prefix::Rotary<Head, Rotated>, W, R, A, P>;
pub type RoutedExperts<R, E, S = ()> = GroupedMoe<{ Experts::SIZE }, { Selected::SIZE }, R, E, S>;
pub type Proj<In, Out> = Linear<In, Out, Chips>;
pub type CausalConv<P> = WindowedConv<4, 1, 1, P>;
pub type Reduce = AllReduce<Placement>;
pub type Scatter = ReduceScatter<Placement>;

pub type Model<E, Attn, Delta, Moe, Norm, Head> = language::Hybrid<
    E,
    [transformer::PreNorm<Delta, Moe, Norm, Add>; DELTA_LAYERS],
    [transformer::PreNorm<Attn, Moe, Norm, Add>; ATTN_LAYERS],
    Norm,
    Head,
    ORDER,
>;

pub type HbmIo = HbmTensor<bf16, Chips, m![Prompt, Hidden]>;
pub type DmAct = DmTensor<bf16, Chips, m![2], m![256], m![Prompt / 4, Hidden / 256]>;
pub type GdnTile = GdnMap<Prompt, LocalValHeads, DeltaHead, Chips, 32>;
pub type AttnTile = SelectedMap<Prompt, KvHeads, Head, Chips, 32>;
pub type PagedAttnTile = GqaMap<Prompt, KvHeads, Head, Windows, Chips, 32>;
pub type MoeTile = MoeGroupMap<Prompt, Hidden, Chips>;
pub type SyncTile = CollectiveMap<Chips, Prompt, Hidden>;

pub type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
pub type SubBf16 = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type Pdma = Method<{ Context::Pdma }, { Transfer::Pdma }>;

const _: () = {
    assert!(Windows::SIZE * Cache::SIZE == CONTEXT);
    assert!(<Chips as M>::SIZE == 2);
    assert!(is_legal_mapping::<HbmIo>() && is_legal_mapping::<SyncTile>());
    assert!(fits_sram::<bf16, DmAct>() && fits_sram::<bf16, GdnTile>());
    assert!(fits_sram::<bf16, AttnTile>() && is_legal_mapping::<PagedAttnTile>());
    assert!(fits_sram::<bf16, MoeTile>());
    assert!(
        is_legal_convert::<HbmIo, DmAct>(Transfer::Tdma)
            && is_legal_convert::<DmAct, GdnTile>(Transfer::Switch)
            && is_legal_convert::<DmAct, AttnTile>(Transfer::Switch)
            && is_legal_convert::<GdnTile, DmAct>(Transfer::Switch)
            && is_legal_convert::<AttnTile, DmAct>(Transfer::Switch)
            && is_legal_convert::<DmAct, MoeTile>(Transfer::Switch)
            && is_legal_convert::<MoeTile, SyncTile>(Transfer::Pdma)
            && is_legal_convert::<SyncTile, DmAct>(Transfer::Pdma)
            && is_legal_convert::<DmAct, HbmIo>(Transfer::Tdma)
    );
};

/// Published Qwen3.6 MoE checkpoint size, by hub spelling.
pub struct Size<const N: &'static str>;

impl Geometry for Size<"35B-A3B"> {
    const SIZE: &'static str = "35B-A3B";
    const FAMILY: &'static str = "qwen3_5_moe";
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

/// Checkpoint schema for Qwen3.6 MoE conditional checkpoints.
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
    model_type: Literal<"qwen3_5_moe_text">,
    hidden_size: Constant<{ Hidden::SIZE }>,
    vocab_size: Constant<{ Vocabulary::SIZE }>,
    num_hidden_layers: Constant<LAYERS>,
    layer_types: Vec<Mixer>,
    #[serde(default)]
    full_attention_interval: Option<Constant<PERIOD>>,
    hidden_act: Literal<"silu">,
    rms_norm_eps: f32,
    #[serde(default)]
    tie_word_embeddings: Disabled,
    max_position_embeddings: NonZeroUsize,
    num_attention_heads: Constant<{ QueryHeads::SIZE }>,
    num_key_value_heads: Constant<{ KvHeads::SIZE }>,
    head_dim: Constant<{ Head::SIZE }>,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(default)]
    attn_output_gate: Option<bool>,
    partial_rotary_factor: Option<f32>,
    rope_parameters: Rope,
    #[serde(default)]
    rope_scaling: Absent,
    linear_num_key_heads: Constant<{ KeyHeads::SIZE }>,
    linear_num_value_heads: Constant<{ ValueHeads::SIZE }>,
    linear_key_head_dim: Constant<{ DeltaHead::SIZE }>,
    linear_value_head_dim: Constant<{ DeltaHead::SIZE }>,
    linear_conv_kernel_dim: Constant<4>,
    mamba_ssm_dtype: Literal<"float32">,
    num_experts: Constant<{ Experts::SIZE }>,
    num_experts_per_tok: Constant<{ Selected::SIZE }>,
    moe_intermediate_size: Constant<{ Intermediate::SIZE }>,
    shared_expert_intermediate_size: Constant<{ Intermediate::SIZE }>,
    #[serde(default)]
    norm_topk_prob: Option<bool>,
    eos_token_id: Constant<EOS>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
enum Mixer {
    #[serde(rename = "linear_attention")]
    Delta,
    #[serde(rename = "full_attention")]
    Attention,
}

#[allow(dead_code)] // Refinement fields validate checkpoint values during deserialization.
#[derive(Deserialize)]
struct Rope {
    rope_type: Literal<"default">,
    rope_theta: Positive,
    partial_rotary_factor: Option<f32>,
    mrope_interleaved: Option<bool>,
    mrope_section: Option<[usize; 3]>,
}

impl<const N: &'static str> TryFrom<Config> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let unsupported = |reason: String| io::Error::new(io::ErrorKind::Unsupported, reason);
        let t = config.text;
        let expected: Vec<Mixer> = ORDER
            .iter()
            .map(|&b| match b {
                Branch::Second => Mixer::Attention,
                _ => Mixer::Delta,
            })
            .collect();
        compiled("layer_types", t.layer_types, expected)?;
        compiled("rms_norm_eps", t.rms_norm_eps, 1e-6)?;
        compiled("attn_output_gate", t.attn_output_gate.unwrap_or(true), true)?;
        compiled("norm_topk_prob", t.norm_topk_prob.unwrap_or(true), true)?;
        let rope = t.rope_parameters;
        compiled("rope_theta", rope.rope_theta.get(), THETA)?;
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
            Some(ROTATED as f32 / Head::SIZE as f32),
        )?;
        if t.max_position_embeddings.get() > CONTEXT {
            return Err(unsupported(format!(
                "max_position_embeddings: {}, past {CONTEXT}",
                t.max_position_embeddings
            )));
        }
        let blocks = || unsupported("quantization_config: requires 128x128 block E4M3".into());
        let declared = config.quantization_config.ok_or_else(blocks)?;
        let quantization: Quantization = config::parse(&declared)?;
        if quantization.scheme != Scheme::Block {
            return Err(blocks());
        }
        compiled("kv_cache_scheme", quantization.kv_cache, false)?;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config;
}

pub type Fp8Linear<In, Out> = Linear<In, Out, Chips, GroupedFp8<In, Out, Chips>>;

/// Real 2-chip NPU layer composed strictly from generic leaves, driven by [`layer_schedule`].
#[derive(DeviceSend)]
pub struct NpuLayer {
    pub norm1: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: Fp8Linear<Hidden, QueryWidth<2048>>,
    pub o_proj: Fp8Linear<QueryWidth<2048>, Hidden>,
    pub reduce: Reduce,
    pub norm2: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub scatter: Scatter,
}

pub type Q36Router = SoftmaxTopKRouter<Experts, Selected, Hidden, Chips, true, UNIT_SCALE>;
pub type Q36Routed = StackedSwiGlu<
    Pieces<ShardRows, 2>,
    Hidden,
    LocalIntermediate,
    Experts,
    Selected,
    MoeWave,
    Chips,
>;

/// Real 2-chip NPU layer including routed 256-expert top-8 MoE, driven by [`moe_schedule`].
#[derive(DeviceSend)]
pub struct NpuMoeLayer {
    pub norm1: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: Fp8Linear<Hidden, QueryWidth<2048>>,
    pub o_proj: Fp8Linear<QueryWidth<2048>, Hidden>,
    pub reduce: Reduce,
    pub norm2: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe: RoutedExperts<Q36Router, Q36Routed>,
    pub add: Add,
    pub scatter: Scatter,
}

/// Catalog model struct matching [`schedule::step`]'s emitted `Module::forward` leaf calls.
pub struct StepModel {
    pub norm: StepLeaf,
    pub gdn: DeltaMixer<StepLeaf, StepLeaf, StepLeaf>,
    pub attn: StepLeaf,
    pub moe: RoutedExperts<StepLeaf, StepLeaf>,
    pub sync: StepLeaf,
    pub head: StepLeaf,
}

impl Default for StepModel {
    fn default() -> Self {
        Self {
            norm: StepLeaf(0),
            gdn: DeltaMixer::new(StepLeaf(0), StepLeaf(1), StepLeaf(0)),
            attn: StepLeaf(2),
            moe: RoutedExperts::new(StepLeaf(0), StepLeaf(3), ()),
            sync: StepLeaf(4),
            head: StepLeaf(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;

    fn published() -> Value {
        let layer_types: Vec<&str> = ORDER
            .iter()
            .map(|&b| match b {
                Branch::Second => "full_attention",
                _ => "linear_attention",
            })
            .collect();
        serde_json::json!({
            "text_config": {
                "model_type": "qwen3_5_moe_text", "hidden_size": 2048, "vocab_size": 248320,
                "num_hidden_layers": 40, "layer_types": layer_types, "full_attention_interval": 4,
                "hidden_act": "silu", "rms_norm_eps": 1e-6, "max_position_embeddings": CONTEXT,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "attn_output_gate": true,
                "rope_parameters": {
                    "rope_type": "default", "rope_theta": THETA, "partial_rotary_factor": 0.25,
                    "mrope_interleaved": true, "mrope_section": SECTIONS
                },
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32",
                "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512, "norm_topk_prob": true,
                "eos_token_id": EOS
            },
            "quantization_config": {
                "quant_method": "fp8", "activation_scheme": "dynamic",
                "weight_block_size": [128, 128]
            }
        })
    }

    /// Published Qwen3.6 MoE config validates cleanly while mismatched expert counts are refused.
    #[test]
    fn config_validates_qwen36_moe_and_refuses_mismatch() {
        assert!(Size::<"35B-A3B">::parse(&published()).is_ok());
        let mut bad = published();
        bad["text_config"]["num_experts"] = serde_json::json!(128);
        assert_eq!(
            Size::<"35B-A3B">::parse(&bad).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }

    /// Emitted 40-layer schedule traverses 30 GDN, 10 full attention, 40 grouped MoE, and 40 TP2 syncs.
    #[test]
    fn generated_schedule_executes_40_layers_over_generic_leaves() {
        let (model, mut state) = (StepModel::default(), StepState::default());
        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            schedule::step(&mut device, &model, &mut state, 1)
        };
        assert_eq!(
            state.counts[..4],
            [DELTA_LAYERS, ATTN_LAYERS, LAYERS, LAYERS]
        );
        assert!(out > 0);
    }

    /// Generic `GroupedMoe` + `GroupScoreRouter` + `GroupedSwiGlu` typecheck at Qwen3.6 TP2 geometry.
    #[test]
    fn grouped_moe_generic_leaves_typecheck_for_q36_tp2() {
        use crate::Module;
        use crate::ops::linear::grouped_moe::{ExpertProj, GroupedSwiGlu};
        use crate::ops::routing::{GroupScoreRouter, UNIT_SCALE};
        use crate::tensor::form::{BlockScaled, fp8};
        use crate::tensor::scalar::Value;
        axes![OneGroup = 1];
        type Fp8Proj<I, O> = BlockScaled<I, O, f8e4m3, f32, fp8::Scales<I, O>, fp8::Block, Chips>;
        type Fp8Expert = ExpertProj<
            Fp8Proj<Hidden, LocalIntermediate>,
            Fp8Proj<Hidden, LocalIntermediate>,
            Fp8Proj<LocalIntermediate, Hidden>,
            Hidden,
            LocalIntermediate,
            Chips,
        >;
        type Router =
            GroupScoreRouter<Experts, OneGroup, OneGroup, Selected, true, UNIT_SCALE, Chips>;
        type Routed =
            GroupedSwiGlu<Fp8Expert, Hidden, LocalIntermediate, { Experts::SIZE }, Selected, Chips>;
        type MoeBlock = RoutedExperts<Router, Routed, ()>;
        type MoeIn = (
            HbmTensor<bf16, Chips, m![Prompt, Hidden]>,
            HbmTensor<bf16, Chips, m![Prompt, Experts]>,
            Value<Chips>,
        );
        let _audit: fn(
            &mut Device,
            MoeIn,
            &MoeBlock,
        ) -> HbmTensor<bf16, Chips, m![Prompt, Hidden]> =
            |d, x, m| m.forward(d, MainFp8::default(), &mut (), x);
    }
}

/// Two-chip NPU kernel executing the scheduler-emitted Qwen3.6 MoE layer schedule verbatim.
#[device(chip = 2)]
pub fn q36_layer(device: &mut Device, layer: &NpuLayer, input: &LayerRows) -> ShardLayerRows {
    layer_schedule::layer_step(device, layer, &mut (), input)
}

/// Two-chip NPU kernel executing the full routed 256-expert top-8 Qwen3.6 MoE schedule verbatim.
#[device(chip = 2)]
pub fn q36_moe_layer(
    device: &mut Device,
    layer: &NpuMoeLayer,
    input: &LayerRows,
) -> ShardLayerRows {
    moe_schedule::moe_step(device, layer, &mut (), input)
}
