//! Qwen3.5 Dense 27B (`qwen3_5`), 64-layer TP2 hybrid catalog over generic leaves and
//! scheduler-emitted plain Rust execution order.
//!
//! - [`Size`] validates the published `"27B"` checkpoint (`48` GDN + `16` gated full-attention
//!   layers, dense `17408`-wide block-FP8 SwiGLU MLP).
//! - Catalog aliases compose [`GatedDelta`], [`attention::Cached`], [`Glu`], [`Linear`], [`Rms`],
//!   [`prefix::Rotary`], [`WindowedConv`], and TP2 collectives over [`language::Hybrid`].
//! - [`schedule`] and [`layer_schedule`] are emitted verbatim by `furiosa-opt-core`.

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
    feedforward::glu::Glu,
    language, transformer,
};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::attention::gqa::{Cache, GqaMap};
use crate::ops::collective::{AllGather, AllReduce, CollectiveMap, Pieces, ReduceScatter};
use crate::ops::convolution::windowed::WindowedConv;
use crate::ops::linear::{GroupedFp8, Linear};
use crate::ops::normalization::{Centered, Rms, RmsNorm};
use crate::ops::pointwise::{SwiGlu, activation::Silu, add::Add, multiply::Multiply};
use crate::ops::recurrent::gated_delta::{GatedDelta, GdnMap};
use crate::ops::rotary::prefix;
use crate::ops::swiglu::{GateUp, SwiGluMap};
use crate::tensor::memory::{Dm, Memory};
use crate::tensor::parallel::{Parallel, Shard};
use crate::tensor::scalar::F32;

#[allow(clippy::let_and_return)]
pub mod attn_fused_r1024_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_r1024_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_small_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_tail_r1024_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod attn_tail_small_schedule;
#[allow(clippy::let_and_return, unused_assignments)]
pub mod full_step_64l_r1024_schedule;
#[allow(clippy::let_and_return, unused_assignments)]
pub mod full_step_64l_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_fused_r1024_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_r1024_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_schedule;
#[allow(clippy::let_and_return)]
pub mod gdn_small_schedule;
#[allow(clippy::let_and_return)]
pub mod layer_schedule;
pub mod layers;
#[allow(clippy::let_and_return)]
pub mod schedule;
#[allow(clippy::let_and_return, unused_assignments)]
pub mod step_64l_r1024_schedule;
#[allow(clippy::let_and_return, unused_assignments)]
pub mod step_64l_schedule;

pub const CLASS: Class = Class {
    family: "qwen3_5",
    name: "ForConditionalGeneration",
};
pub const LAYERS: usize = 64;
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
    QueryHeads = 24,
    KvHeads = 4,
    Head = 256,
    Rotated = 64,
    Intermediate = 17408,
    LocalIntermediate = 8704,
    KeyHeads = 16,
    ValueHeads = 48,
    LocalKeyHeads = 8,
    LocalValHeads = 24,
    DeltaHead = 128,
    Prompt = 256,
    ShardRows = 128,
    Windows = 512
];

pub type Hidden = geometry::Hidden<5120>;
pub type Placement = Parallel<2>;
pub type Chips = m![{ Symbol<Shard<2>> }];
pub type LayerRows = HbmTensor<bf16, Chips, m![{ Symbol<Pieces<ShardRows, 2>> }, Hidden]>;
pub type ShardLayerRows = HbmTensor<bf16, Chips, m![ShardRows, Hidden]>;

pub type DeltaMixer<F, R, O> =
    GatedDelta<{ LocalKeyHeads::SIZE }, { LocalValHeads::SIZE }, { DeltaHead::SIZE }, 4, F, R, O>;
pub type FullAttention<Q, W, R, A, P> =
    attention::Cached<Q, prefix::Rotary<Head, Rotated>, W, R, A, P>;
pub type DenseMlp = Glu<
    Linear<Hidden, Intermediate, Chips>,
    Silu,
    Linear<Hidden, Intermediate, Chips>,
    Multiply,
    Linear<Intermediate, Hidden, Chips>,
>;
pub type CausalConv<P> = WindowedConv<4, 1, 1, P>;
pub type Reduce = AllReduce<Placement>;
pub type Scatter = ReduceScatter<Placement>;
pub type Gather = AllGather<Placement>;

pub type Model<E, Attn, Delta, Mlp, Norm, Head> = language::Hybrid<
    E,
    [transformer::PreNorm<Delta, Mlp, Norm, Add>; DELTA_LAYERS],
    [transformer::PreNorm<Attn, Mlp, Norm, Add>; ATTN_LAYERS],
    Norm,
    Head,
    ORDER,
>;

pub type HbmIo = HbmTensor<bf16, Chips, m![Prompt, Hidden]>;
pub type DmAct = DmTensor<bf16, Chips, m![2], m![256], m![Prompt / 4, Hidden / 256]>;
pub type GdnTile = GdnMap<Prompt, LocalValHeads, DeltaHead, Chips, 32>;
pub type AttnTile = SelectedMap<Prompt, KvHeads, Head, Chips, 32>;
pub type PagedAttnTile = GqaMap<Prompt, KvHeads, Head, Windows, Chips, 32>;
pub type MlpTile = SwiGluMap<Prompt, Hidden, Chips>;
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
    assert!(is_legal_mapping::<MlpTile>());
    assert!(
        is_legal_convert::<HbmIo, DmAct>(Transfer::Tdma)
            && is_legal_convert::<DmAct, GdnTile>(Transfer::Switch)
            && is_legal_convert::<DmAct, AttnTile>(Transfer::Switch)
            && is_legal_convert::<GdnTile, DmAct>(Transfer::Switch)
            && is_legal_convert::<AttnTile, DmAct>(Transfer::Switch)
            && is_legal_convert::<DmAct, SyncTile>(Transfer::Pdma)
            && is_legal_convert::<SyncTile, DmAct>(Transfer::Pdma)
            && is_legal_convert::<DmAct, HbmIo>(Transfer::Tdma)
    );
};

/// Published Qwen3.5 Dense checkpoint size, by hub spelling.
pub struct Size<const N: &'static str>;

impl Geometry for Size<"27B"> {
    const SIZE: &'static str = "27B";
    const FAMILY: &'static str = "qwen3_5";
    type Queries = QueryWidth<6144>;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<6>;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> =
        Rms<Centered<<X as Memory>::Tensor<bf16, m![1], m![W]>>, F32<EPSILON>>;
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Checkpoint schema for Qwen3.5 Dense conditional checkpoints.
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
    model_type: Literal<"qwen3_5_text">,
    hidden_size: Constant<{ Hidden::SIZE }>,
    intermediate_size: Constant<{ Intermediate::SIZE }>,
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
    #[serde(default)]
    output_gate_type: Option<Literal<"swish">>,
    mamba_ssm_dtype: Literal<"float32">,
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
    pub attn_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: Fp8Linear<Hidden, QueryWidth<3072>>,
    pub o_proj: Fp8Linear<QueryWidth<3072>, Hidden>,
    pub reduce: Reduce,
    pub mlp_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Dm<Fp8Linear<Hidden, GateUp<LocalIntermediate>>>,
    pub swiglu: SwiGlu,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub scatter: Scatter,
}

/// Catalog model struct matching [`schedule::step`]'s emitted `Module::forward` leaf calls.
pub struct StepModel {
    pub norm: StepLeaf,
    pub gdn: DeltaMixer<StepLeaf, StepLeaf, StepLeaf>,
    pub attn: StepLeaf,
    pub mlp: StepLeaf,
    pub sync: StepLeaf,
    pub head: StepLeaf,
}

impl Default for StepModel {
    fn default() -> Self {
        Self {
            norm: StepLeaf(0),
            gdn: DeltaMixer::new(StepLeaf(0), StepLeaf(1), StepLeaf(0)),
            attn: StepLeaf(2),
            mlp: StepLeaf(3),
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
                "model_type": "qwen3_5_text", "hidden_size": 5120, "intermediate_size": 17408,
                "vocab_size": 248320, "num_hidden_layers": 64, "layer_types": layer_types,
                "full_attention_interval": 4, "hidden_act": "silu", "rms_norm_eps": 1e-6,
                "max_position_embeddings": CONTEXT, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "attn_output_gate": true,
                "rope_parameters": {
                    "rope_type": "default", "rope_theta": THETA, "partial_rotary_factor": 0.25,
                    "mrope_interleaved": true, "mrope_section": SECTIONS
                },
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32", "eos_token_id": EOS
            },
            "quantization_config": {
                "quant_method": "fp8", "activation_scheme": "dynamic",
                "weight_block_size": [128, 128]
            }
        })
    }

    /// Published Dense 27B config validates cleanly while mismatched widths or context are refused.
    #[test]
    fn config_validates_dense_27b_and_refuses_mismatch() {
        assert!(Size::<"27B">::parse(&published()).is_ok());
        let mut bad = published();
        bad["text_config"]["intermediate_size"] = serde_json::json!(8192);
        assert_eq!(
            Size::<"27B">::parse(&bad).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }

    /// Emitted 64-layer schedule traverses 48 GDN, 16 full attention, 64 dense MLP, and 64 TP2 syncs.
    #[test]
    fn generated_schedule_executes_64_layers_over_generic_leaves() {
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
}

/// Two-chip NPU kernel executing the scheduler-emitted Dense 27B layer schedule verbatim.
#[device(chip = 2)]
pub fn q27_layer(device: &mut Device, layer: &NpuLayer, input: &LayerRows) -> ShardLayerRows {
    layer_schedule::layer_step(device, layer, &mut (), input)
}
