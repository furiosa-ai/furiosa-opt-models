//! Llama 3.1 8B with NVFP4 weights, BF16 activations and BF16 KV cache.
//!
//! - A weight restores to BF16 in DM a tile at a time, then the shared BF16 schedule multiplies it.
//! - A slice multiplies few inputs for many outputs, so that a row lands in few slices and fills
//!   little of their registers.

#![allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one size and one weight form at a time"
)]

use crate::models::decoder::{
    self,
    catalog::{self, Geometry, Head, KvHeads},
    form, qwen3,
};
use crate::modules::attention::{Attention, KeyValue, Positioned, Projection};
use crate::modules::feedforward::glu::Glu;
use crate::modules::generic::Named;
use crate::modules::language;
use crate::modules::transformer::PreNorm;
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::Multiply;
use crate::ops::functional::attention::full;
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::nvfp4::tiled;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::rotary::Rotary;
use crate::tensor::{
    Weight,
    memory::{Hbm, Layered, Memory, StackedMemory},
    parallel::Chip,
    quant::{BlockScaled, nvfp4::W4A16},
    scalar::F32,
};
use furiosa_opt_std::prelude::*;
pub use stack::DEPTH;
use stack::{EPSILON, SCALE};
use std::marker::PhantomData;

#[path = "../dense/mod.rs"]
pub mod stack;
#[path = "../dense/restored.rs"]
pub mod weights;

/// The served causal model: a native catalog tree and validated, unused cache calibration.
#[derive(DeviceSend)]
pub struct ForCausalLM<X: Memory = Hbm> {
    pub model: catalog::ForCausalLM<
        Size,
        decoder::Over<Size, Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
        qwen3::LmHead<Size, X>,
        form::Nvfp4BlockScaled<W4A16>,
    >,
    pub calibration: Calibration,
}

/// Source: <https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/llama/modeling_llama.py>.
pub type Catalog<Mem = Hbm> = language::Decoder<
    Named<
        "embed_tokens",
        Embedding<
            Vocabulary,
            Hidden,
            Chip,
            Weight<
                m![Vocabulary, Hidden],
                Chip,
                <Mem as Memory>::Tensor<bf16, Chip, m![Vocabulary, Hidden]>,
            >,
        >,
    >,
    Layer<Layered<DEPTH, Mem>>,
    Norm<Mem>,
    qwen3::LmHead<Size, Mem>,
>;
pub type Layer<X = Hbm> = catalog::Qwen2Layer<
    Qkv<X>,
    Rotary<Head, Head, bf16>,
    Scatter,
    Gather,
    full::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
    Named<"o_proj", weights::Output<X>>,
    Glu<weights::Gate<X>, Silu, weights::Gate<X>, Multiply, weights::Down<X>>,
    Norm<X>,
    Add,
>;
pub type Body<Mem = Hbm> = Catalog<Mem>::Body;
pub type Qkv<X = Hbm> = Projection<
    Named<"q_proj", weights::Query<X>>,
    Named<"k_proj", weights::Key<X>>,
    Named<"v_proj", weights::Key<X>>,
>;
pub type Norm<X = Hbm> = RmsNorm<
    Hidden,
    EPSILON,
    Chip,
    Weight<m![Hidden], Chip, <X as Memory>::Tensor<bf16, Chip, m![Hidden]>>,
>;

pub type Size = super::Size31<"NVFP4">;
pub type Hidden = <Size as Geometry>::Hidden;
pub type Intermediate = <Size as Geometry>::Intermediate;
pub type Vocabulary = <Size as Geometry>::Vocabulary;
pub type Groups = <Size as Geometry>::Groups;
pub type QWidth = <Size as Geometry>::Queries;

axes![
    KvWidth = 1024,
    HiddenHalf = 2048,
    OPart = 512,
    DownPart = 512,
    DownTile = 512,
    InterHalf = 7168,
    InterPart = 896,
    InterTile = 448,
    Wide = 64
];
type RowsIn = m![128];
type RowsPad = m![8];
type HeadsIn = m![64];
type KeysIn = m![64];
type OutputIn = m![64];
type MlpIn = m![128];
type DownIn = m![224];
type HeadsPad = m![1];
type KeysPad = m![1];
type OutputPad = m![1];
type GatePad = m![1];

/// Llama's heads have no norm.
type HeadGain<S> = PhantomData<S>;

/// Marker for validated, unused cache calibration. BF16 KV uses neither scale.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Calibration;

#[inline]
fn head_gains<Q: M, K: M>(_: &mut Device, _: &Layer<Hbm>) -> (HeadGain<Q>, HeadGain<K>) {
    (PhantomData, PhantomData)
}

#[inline]
fn normalize_head<T, G>(_: &mut Device, rows: T, _: &G) -> T {
    rows
}

#[inline]
fn slice_weights<
    I: AxisName,
    O: AxisName,
    W: M + 'static,
    B: M + 'static,
    X: StackedMemory,
    const N: usize,
>(
    from: &tiled::Weights<I, O, W, B, Layered<N, X>>,
    index: usize,
) -> tiled::Weights<I, O, W, B, Hbm> {
    BlockScaled::new(
        X::slice(&from.weight, index),
        X::slice(&from.weight_scale, index),
        tiled::Scales {
            output: X::slice(&from.contract.output, index),
        },
    )
}

#[inline]
fn slice_layer<X: StackedMemory, const N: usize>(
    stack: &Layer<Layered<N, X>>,
    index: usize,
) -> Layer<Hbm> {
    let slice_norm = |norm: &Norm<Layered<N, X>>| {
        RmsNorm::new(Weight::new(X::slice(&norm.weight.tensor, index)))
    };
    let attn = &stack.self_attn;
    let qkv = &attn.qkv.projection;
    let projection = Projection {
        query: Named(slice_weights(&qkv.query.0, index)),
        key: Named(slice_weights(&qkv.key.0, index)),
        value: Named(slice_weights(&qkv.value.0, index)),
    };
    let self_attn = Attention {
        qkv: Positioned {
            projection,
            positions: Rotary::new(),
        },
        cache: KeyValue {
            write: Scatter,
            read: Gather,
        },
        attend: full::Attention::default(),
        output: Named(slice_weights(&attn.output.0, index)),
    };
    let mlp = Glu {
        gate_proj: slice_weights(&stack.mlp.gate_proj, index),
        activation: Silu,
        up_proj: slice_weights(&stack.mlp.up_proj, index),
        multiply: Multiply,
        down_proj: slice_weights(&stack.mlp.down_proj, index),
    };
    PreNorm {
        input_layernorm: slice_norm(&stack.input_layernorm),
        self_attn,
        attention_add: Add,
        post_attention_layernorm: slice_norm(&stack.post_attention_layernorm),
        mlp,
        mlp_add: Add,
    }
}
